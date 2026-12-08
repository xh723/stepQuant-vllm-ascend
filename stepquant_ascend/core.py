# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Exact STEPQuant mathematical primitives (Sections 2-4 and Appendix A/C)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

MIN_FP16_SCALE = 2.0**-24
MAX_FP16_SCALE = 65504.0
MIN_ROW_MEAN = 1e-20
MIN_DENOM = 1e-30


@dataclass
class QuantizationPlan:
    """Per-layer STEPQuant bit allocation and normalized row-impact factors."""

    architecture: str  # "gdn" or "kda"
    bits: torch.Tensor  # [H, K] int64 in {2, 4, 6, 8, 16}; GDN is uniform along K
    impact: torch.Tensor  # [H, K] float32 normalized w (geometric mean = 1 per head)
    value_group_size: int = 32  # Qwen INT2 value group size

    def __post_init__(self) -> None:
        if self.architecture not in ("gdn", "kda"):
            raise ValueError(f"architecture must be 'gdn' or 'kda', got {self.architecture!r}")
        if self.bits.ndim != 2 or self.bits.shape != self.impact.shape:
            raise ValueError("bits and impact must have matching shape [heads, key_dim]")
        allowed = torch.tensor([2, 4, 6, 8, 16], device=self.bits.device, dtype=self.bits.dtype)
        if not torch.isin(self.bits, allowed).all():
            raise ValueError("bit widths must be in {2, 4, 6, 8, 16}")
        if self.architecture == "gdn" and not (self.bits == self.bits[:, :1]).all():
            raise ValueError("GDN bit allocation must be uniform across key rows within each head")
        if not torch.isfinite(self.impact).all() or (self.impact <= 0).any():
            raise ValueError("impact factors must be finite and strictly positive")
        if self.value_group_size < 1:
            raise ValueError("value_group_size must be positive")

    def to(self, device: torch.device | str) -> "QuantizationPlan":
        return QuantizationPlan(
            architecture=self.architecture,
            bits=self.bits.to(device),
            impact=self.impact.to(device),
            value_group_size=self.value_group_size,
        )

    def slice_heads(self, start: int, end: int) -> "QuantizationPlan":
        return QuantizationPlan(
            architecture=self.architecture,
            bits=self.bits[start:end].contiguous(),
            impact=self.impact[start:end].contiguous(),
            value_group_size=self.value_group_size,
        )


def delta_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single FP32 Gated Delta-Rule step (Eq. 1).

    state: [B, H, K, V], q/k: [B, H, K], v: [B, H, V],
    log_decay: [B, H] (GDN) or [B, H, K] (KDA), beta: [B, H].
    """
    decay = log_decay.float().exp()
    if decay.ndim == 2:
        decay = decay.unsqueeze(-1)
    retained = state.float() * decay.unsqueeze(-1)
    k_f = k.float()
    v_f = v.float()
    q_f = q.float()
    beta_f = beta.float()
    retrieved = torch.einsum("bhk,bhkv->bhv", k_f, retained)
    residual = v_f - retrieved
    updated = retained + torch.einsum("bhk,bhv->bhkv", k_f, residual * beta_f.unsqueeze(-1))
    readout = torch.einsum("bhk,bhkv->bhv", q_f, updated)
    return updated, readout


def _invert_unit_lower_tri(strict_lower: torch.Tensor) -> torch.Tensor:
    """Invert (I + strict_lower) via numerically stable recursive block-2x2 matmuls.

    Runs 100% on NPU Cube/Vector cores without `linalg.solve_triangular` CPU fallback.
    Requires the last two dims C x C to be a power of 2 (e.g. C = 64 -> 6 levels).
    """
    c = int(strict_lower.shape[-1])
    assert c > 0 and (c & (c - 1)) == 0, f"chunk_size must be a power of two, got {c}"
    prefix = strict_lower.shape[:-2]
    eye = torch.eye(c, dtype=strict_lower.dtype, device=strict_lower.device)
    inv = eye.expand(*prefix, c, c).clone()

    # Build L^{-1} bottom-up for block sizes 2, 4, 8, ..., c:
    # [[L11, 0], [L21, L22]]^{-1} = [[L11^{-1}, 0], [-L22^{-1} @ L21 @ L11^{-1}, L22^{-1}]]
    m = 1
    while m < c:
        num_pairs = c // (2 * m)
        two_m = 2 * m
        # diagonal(dim1=-4, dim2=-2) always appends num_pairs at the last dim -> movedim(-1, -3)
        l_blk = (
            strict_lower.reshape(*prefix, num_pairs, two_m, num_pairs, two_m)
            .diagonal(offset=0, dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )  # [*prefix, num_pairs, 2m, 2m]
        inv_blk = (
            inv.reshape(*prefix, num_pairs, two_m, num_pairs, two_m)
            .diagonal(offset=0, dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )  # [*prefix, num_pairs, 2m, 2m]

        l21 = l_blk[..., m:, :m]      # [*prefix, num_pairs, m, m]
        inv11 = inv_blk[..., :m, :m]  # [*prefix, num_pairs, m, m]
        inv22 = inv_blk[..., m:, m:]  # [*prefix, num_pairs, m, m]
        off = -torch.matmul(torch.matmul(inv22, l21), inv11)  # [*prefix, num_pairs, m, m]

        for p in range(num_pairs):
            r0 = (2 * p + 1) * m
            c0 = (2 * p) * m
            inv[..., r0 : r0 + m, c0 : c0 + m] = off[..., p, :, :]
        m *= 2

    return inv


def chunk_delta_rule_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    collect_chunk_states: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Exact NPU-native Chunkwise WY Gated Delta-Rule forward in FP32.

    Mathematically identical to sequential `delta_step`, replacing 2,048 per-token
    Python iterations with 32 batched Cube matmuls (no `flash-linear-attention` required).

    Args:
        q, k: [B, T, H_k_or_v, K], v: [B, T, H_v, V]
        log_decay, beta: [B, T, H_v]
    Returns:
        (output [B, T, H_v, V] in q.dtype, final_state [B, H_v, K, V] fp32,
         list of chunk-boundary FP32 states if collect_chunk_states else [])
    """
    orig_dtype = q.dtype
    bsz, seq_len, h_v, v_dim = v.shape
    k_dim = k.shape[-1]
    if scale is None:
        scale = k_dim**-0.5

    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    g_f = log_decay.float()
    beta_f = beta.float()

    if q_f.shape[2] != h_v:
        q_f = q_f.repeat_interleave(h_v // q_f.shape[2], dim=2)
    if k_f.shape[2] != h_v:
        k_f = k_f.repeat_interleave(h_v // k_f.shape[2], dim=2)

    if use_qk_l2norm_in_kernel:
        q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
    q_f = q_f * scale

    state = (
        torch.zeros((bsz, h_v, k_dim, v_dim), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float().clone()
    )

    # Single-token fast path
    if seq_len == 1:
        state, out_t = delta_step(state, q_f[:, 0], k_f[:, 0], v_f[:, 0], g_f[:, 0], beta_f[:, 0])
        snaps = [state.clone()] if collect_chunk_states else []
        return out_t.unsqueeze(1).to(orig_dtype), state, snaps

    # Pad seq_len to multiple of chunk_size with zero-op tokens (g=0, beta=0 -> S unchanged)
    c = int(chunk_size)
    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q_f = torch.nn.functional.pad(q_f, (0, 0, 0, 0, 0, pad))
        k_f = torch.nn.functional.pad(k_f, (0, 0, 0, 0, 0, pad))
        v_f = torch.nn.functional.pad(v_f, (0, 0, 0, 0, 0, pad))
        g_f = torch.nn.functional.pad(g_f, (0, 0, 0, pad))
        beta_f = torch.nn.functional.pad(beta_f, (0, 0, 0, pad))

    num_chunks = (seq_len + pad) // c
    # Transpose to [B, H, num_chunks, C, D]
    q_c = q_f.transpose(1, 2).reshape(bsz, h_v, num_chunks, c, k_dim)
    k_c = k_f.transpose(1, 2).reshape(bsz, h_v, num_chunks, c, k_dim)
    v_c = v_f.transpose(1, 2).reshape(bsz, h_v, num_chunks, c, v_dim)
    g_c = g_f.transpose(1, 2).reshape(bsz, h_v, num_chunks, c)
    b_c = beta_f.transpose(1, 2).reshape(bsz, h_v, num_chunks, c)

    # Cumulative log-decay within every chunk
    g_cum = g_c.cumsum(dim=-1)  # [B, H, num_chunks, C]
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, num_chunks, C, C]
    tril_mask = torch.tril(torch.ones((c, c), dtype=torch.bool, device=q.device))
    strict_tril_mask = torch.tril(torch.ones((c, c), dtype=torch.bool, device=q.device), diagonal=-1)
    decay_mat = torch.where(tril_mask, g_diff.clamp_max(0.0).exp(), torch.zeros_like(g_diff))

    k_beta = k_c * b_c.unsqueeze(-1)  # [B, H, num_chunks, C, K]
    v_beta = v_c * b_c.unsqueeze(-1)  # [B, H, num_chunks, C, V]

    # Strictly lower-triangular A_{i,j} = exp(G_i - G_j) * (k_beta_i . k_j) for i > j
    kkt = torch.matmul(k_beta, k_c.transpose(-1, -2))
    a_strict = torch.where(strict_tril_mask, kkt * decay_mat, torch.zeros_like(kkt))
    t_inv = _invert_unit_lower_tri(a_strict)  # (I + A)^{-1}, [B, H, num_chunks, C, C]

    # WY factors across all chunks simultaneously
    w_all = torch.matmul(t_inv, k_beta * g_cum.exp().unsqueeze(-1))  # [B, H, num_chunks, C, K]
    u_all = torch.matmul(t_inv, v_beta)                              # [B, H, num_chunks, C, V]

    # Precompute intra-chunk QK decay matrix and key decay for state update
    qk_decay = torch.where(tril_mask, torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat, torch.zeros_like(decay_mat))
    q_scaled = q_c * g_cum.exp().unsqueeze(-1)                       # [B, H, num_chunks, C, K]
    g_last = g_cum[..., -1:]                                         # [B, H, num_chunks, 1]
    k_decay = k_c * (g_last - g_cum).clamp_max(0.0).exp().unsqueeze(-1)  # [B, H, num_chunks, C, K]
    chunk_decay = g_last.exp().unsqueeze(-1)                         # [B, H, num_chunks, 1, 1]

    out_chunks = torch.empty((bsz, h_v, num_chunks, c, v_dim), dtype=torch.float32, device=q.device)
    chunk_states: list[torch.Tensor] = []

    for ci in range(num_chunks):
        v_new = u_all[:, :, ci] - torch.matmul(w_all[:, :, ci], state)            # [B, H, C, V]
        o_inter = torch.matmul(q_scaled[:, :, ci], state)                         # [B, H, C, V]
        o_intra = torch.matmul(qk_decay[:, :, ci], v_new)                         # [B, H, C, V]
        out_chunks[:, :, ci] = o_inter + o_intra
        state = state * chunk_decay[:, :, ci] + torch.matmul(k_decay[:, :, ci].transpose(-1, -2), v_new)
        if collect_chunk_states:
            chunk_states.append(state)

    out_flat = out_chunks.reshape(bsz, h_v, num_chunks * c, v_dim)[:, :, :seq_len, :].transpose(1, 2).contiguous()
    return out_flat.to(orig_dtype), state, chunk_states


def row_impact(
    q: torch.Tensor,
    k: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """One-step squared transported readout weight g_{t,i}^2 (Eq. 10, Eq. 20)."""
    q_f = q.float()
    k_f = k.float()
    decay = log_decay.float().exp()
    if decay.ndim == 2:
        decay = decay.unsqueeze(-1)
    beta_f = beta.float().unsqueeze(-1)
    kq = (k_f * q_f).sum(dim=-1, keepdim=True)
    transported = decay * (q_f - beta_f * k_f * kq)
    return transported.square()


def impact_factors(
    omega: torch.Tensor,
    gamma: float = 0.25,
    floor: float = 1e-20,
) -> torch.Tensor:
    """Normalize calibrated row-impact scores omega -> w_i (Footnote 1, Eq. 21)."""
    log_w = 0.5 * gamma * torch.log(omega.double().clamp_min(floor))
    log_w = log_w - log_w.mean(dim=-1, keepdim=True)
    return torch.exp(log_w).float()


def lifetime_weight(log_decay: torch.Tensor, horizon: int = 2048) -> torch.Tensor:
    """Lifetime weight L_u = sum_{j=0}^{H-1} exp(2 * j * ell_u) (Eq. 7, Eq. 16)."""
    x = 2.0 * log_decay.double()
    safe_x = torch.where(x < 0.0, x, torch.full_like(x, -1.0))
    ratio = torch.expm1(horizon * safe_x) / torch.expm1(safe_x)
    return torch.where(x < 0.0, ratio, torch.full_like(x, float(horizon)))


def _fp16_scale(x: torch.Tensor) -> torch.Tensor:
    """Exact stored FP16 scale quantization matching STEPQuant/stepquant/quantization.py."""
    return x.clamp(MIN_FP16_SCALE, MAX_FP16_SCALE).half().float()


def fit_state(
    x: torch.Tensor,
    plan: QuantizationPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Key-Row-Aware Dual-Axis Fitting (Eq. 11-14, App. C.1).

    Returns (z [B,H,K,V] int16, r [B,H,K] fp16, c [B,H,V] fp16,
             two_rows [B,H2,K,V//G] fp16 or None, reconstructed [B,H,K,V] fp32).
    """
    x_f = x.float()
    bits = plan.bits.to(x_f.device)
    w = plan.impact.to(x_f.device)[None, :, :, None]
    integer = (bits != 16)[None, :, :, None]
    qmax = ((2.0 ** (bits.clamp_max(8).float() - 1.0)) - 1.0)[None, :, :, None]
    norm = (
        (2.0 ** (8.0 - bits.clamp_max(8).float()))[None, :, :, None]
        if plan.architecture == "kda"
        else torch.ones_like(qmax)
    )

    r = _fp16_scale((x_f.abs().mean(dim=-1, keepdim=True).clamp_min(MIN_ROW_MEAN) / w).sqrt())
    r_full = r.expand_as(x_f).clone()

    two_rows = None
    two_heads = (
        (bits[:, 0] == 2)
        if plan.architecture == "gdn"
        else torch.zeros(bits.shape[0], dtype=torch.bool, device=x_f.device)
    )
    if two_heads.any():
        if x_f.shape[-1] % plan.value_group_size != 0:
            raise ValueError("Qwen INT2 value dimension must be divisible by value_group_size")
        grouped = x_f[:, two_heads].reshape(*x_f[:, two_heads].shape[:-1], -1, plan.value_group_size)
        two_rows = _fp16_scale((grouped.abs().mean(dim=-1).clamp_min(MIN_ROW_MEAN) / w[:, two_heads]).sqrt())
        r_full[:, two_heads] = two_rows.repeat_interleave(plan.value_group_size, dim=-1)
        qmax[:, two_heads] = 3.0

    scaled = x_f / r_full
    c0 = _fp16_scale(torch.where(integer, scaled.abs() / (qmax * norm), 0.0).amax(dim=-2, keepdim=True))

    def _encode(columns: torch.Tensor) -> torch.Tensor:
        y = scaled / columns / norm
        z = torch.round(y).maximum(-qmax).minimum(qmax)
        if two_heads.any():
            y2 = y[:, two_heads]
            z[:, two_heads] = torch.where(y2 >= 0.0, 1.0, -1.0) * torch.where(y2.abs() >= 2.0, 3.0, 1.0)
        return z

    z0 = _encode(c0)
    v = r_full * norm * z0
    weights = w.square() * integer
    num = (weights * v * x_f).sum(dim=-2, keepdim=True)
    den = (weights * v.square()).sum(dim=-2, keepdim=True)
    c1 = _fp16_scale(torch.where(den > 0.0, num / den.clamp_min(MIN_DENOM), c0))
    z1 = _encode(c1)

    reconstructed = r_full * c1 * norm * z1
    reconstructed = torch.where(integer, reconstructed, x_f.half().float())
    return (
        z1.to(torch.int16),
        r.squeeze(-1).half(),
        c1.squeeze(-2).half(),
        two_rows.half() if two_rows is not None else None,
        reconstructed,
    )
