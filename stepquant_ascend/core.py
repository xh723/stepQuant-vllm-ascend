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
