# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""PyTorch dispatchers for Ascend C STEPQuant ops + exact CPU/NPU reference implementations."""

from __future__ import annotations

from typing import Optional

import torch

from .core import MAX_FP16_SCALE, MIN_DENOM, MIN_FP16_SCALE, MIN_ROW_MEAN, _fp16_scale, delta_step
from .layout import AscendPageLayout
from .logging_utils import get_logger

logger = get_logger(__name__)

_ASCENDC_LOADED: bool | None = None


def load_ascendc_extension() -> bool:
    """Lazily load compiled _stepquant_ascend_C PyTorch NPU extension."""
    global _ASCENDC_LOADED
    if _ASCENDC_LOADED is not None:
        return _ASCENDC_LOADED
    try:
        import stepquant_ascend._stepquant_ascend_C  # noqa: F401

        _ASCENDC_LOADED = hasattr(torch.ops, "_stepquant_ascend")
    except Exception as exc:
        logger.warning(
            "[stepquant-ascend] Compiled Ascend C extension unavailable (%s); "
            "falling back to PyTorch reference implementation.",
            exc,
        )
        _ASCENDC_LOADED = False
    return _ASCENDC_LOADED


def has_dual_stream_ops() -> bool:
    """Return True if the compiled extension exposes readout + writeback dual-stream ops."""
    if not load_ascendc_extension():
        return False
    ns = getattr(torch.ops, "_stepquant_ascend", None)
    return (
        ns is not None
        and hasattr(ns, "stepquant_recurrent_readout")
        and hasattr(ns, "stepquant_recurrent_writeback")
    )


def get_device_aiv_num(device_id: int = 0) -> Optional[int]:
    """Query Ascend AIV core count from the compiled C++ binding, if available."""
    if not load_ascendc_extension():
        return None
    try:
        import stepquant_ascend._stepquant_ascend_C as _ext

        fn = getattr(_ext, "get_device_aiv_num", None)
        if fn is not None:
            return int(fn(int(device_id)))
    except Exception:
        pass
    return None


def compute_decay_stride(num_v_heads: int) -> int:
    """Return 32B-aligned FP32 row stride (>= num_v_heads, multiple of 8 floats)."""
    return ((int(num_v_heads) + 7) // 8) * 8


def ref_fused_gdn_gating(
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 GDN gating matching our fused Ascend C kernel (returns ``(g, beta_f32)``)."""
    u = a_raw.float() + dt_bias.float().unsqueeze(0)
    softplus_u = torch.where(u > threshold, u, torch.log1p(torch.exp(u.clamp(max=threshold))))
    g = -torch.exp(a_log.float()).unsqueeze(0) * softplus_u
    beta_f32 = 1.0 / (1.0 + torch.exp((-b_raw.float()).clamp(max=80.0)))
    return g, beta_f32


# ---------------------------------------------------------------------------
# Bit-exact PyTorch reference for Ascend flat-quarter packed layout
# (matches csrc/kernels/stepquant_common.h bit-for-bit!)
# ---------------------------------------------------------------------------
def ref_pack_flat_quarter(z: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed integer levels z [128, 128] (float32) into Ascend flat-quarter uint8 bytes."""
    flat = z.reshape(-1).float()
    assert flat.numel() == 16384
    if bits == 8:
        return (flat + 127.0).round().clamp(0, 255).to(torch.uint8)
    if bits == 6:
        u = (flat + 31.0).round().clamp(0, 62)
        q0, q1, q2, q3 = u.chunk(4)
        b_hi4 = torch.floor(q1 * 0.25)
        b_lo2 = q1 - 4.0 * b_hi4
        c_hi2 = torch.floor(q2 * 0.0625)
        c_lo4 = q2 - 16.0 * c_hi2
        b0 = (q0 + 64.0 * b_lo2).round().to(torch.uint8)
        b1 = (b_hi4 + 16.0 * c_lo4).round().to(torch.uint8)
        b2 = (c_hi2 + 4.0 * q3).round().to(torch.uint8)
        return torch.cat([b0, b1, b2], dim=0)
    if bits == 4:
        u = (flat + 7.0).round().clamp(0, 14)
        h0, h1 = u.chunk(2)
        return (h0 + 16.0 * h1).round().to(torch.uint8)
    if bits == 2:
        u = ((flat + 3.0) * 0.5).round().clamp(0, 3)
        q0, q1, q2, q3 = u.chunk(4)
        return (q0 + 4.0 * q1 + 16.0 * q2 + 64.0 * q3).round().to(torch.uint8)
    raise ValueError(f"Unsupported integer bits: {bits}")


def ref_unpack_flat_quarter(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack Ascend flat-quarter uint8 bytes into signed float32 levels [128, 128]."""
    p = packed.float()
    if bits == 8:
        return (p - 127.0).reshape(128, 128)
    if bits == 6:
        b0, b1, b2 = p[:4096], p[4096:8192], p[8192:12288]
        b_lo2 = torch.floor(b0 * 0.015625)
        q0 = b0 - 64.0 * b_lo2
        c_lo4 = torch.floor(b1 * 0.0625)
        b_hi4 = b1 - 16.0 * c_lo4
        q1 = b_lo2 + 4.0 * b_hi4
        q3 = torch.floor(b2 * 0.25)
        c_hi2 = b2 - 4.0 * q3
        q2 = c_lo4 + 16.0 * c_hi2
        return (torch.cat([q0, q1, q2, q3], dim=0) - 31.0).reshape(128, 128)
    if bits == 4:
        h1 = torch.floor(p * 0.0625)
        h0 = p - 16.0 * h1
        return (torch.cat([h0, h1], dim=0) - 7.0).reshape(128, 128)
    if bits == 2:
        q3 = torch.floor(p * 0.015625)
        rem = p - 64.0 * q3
        q2 = torch.floor(rem * 0.0625)
        rem = rem - 16.0 * q2
        q1 = torch.floor(rem * 0.25)
        q0 = rem - 4.0 * q1
        return (2.0 * torch.cat([q0, q1, q2, q3], dim=0) - 3.0).reshape(128, 128)
    raise ValueError(f"Unsupported integer bits: {bits}")


def _ref_fit_and_pack_one_head(
    x: torch.Tensor,  # [K=128, V=128] fp32
    w: torch.Tensor,  # [K=128] fp32
    bits: int,
    page_row: torch.Tensor,
    code_off: int,
    row_off: int,
    col_off: int,
    value_group_size: int = 32,
) -> None:
    if bits == 16:
        raw = x.transpose(0, 1).half().contiguous().view(torch.uint8).reshape(-1)
        page_row[code_off : code_off + 32768].copy_(raw)
        return

    qmax = float((1 << (bits - 1)) - 1) if bits != 2 else 3.0
    if bits == 2:
        m_ig = x.abs().reshape(128, 4, value_group_size).mean(dim=-1).clamp_min(MIN_ROW_MEAN)
        r_gi = _fp16_scale((m_ig.transpose(0, 1) / w.unsqueeze(0)).sqrt())
        r_full = r_gi.transpose(0, 1).repeat_interleave(value_group_size, dim=-1)
        r_fp16 = r_gi.half().contiguous().view(torch.uint8).reshape(-1)
    else:
        m_i = x.abs().mean(dim=-1).clamp_min(MIN_ROW_MEAN)
        r_i = _fp16_scale((m_i / w).sqrt())
        r_full = r_i.unsqueeze(-1).expand(128, 128)
        r_fp16 = r_i.half().contiguous().view(torch.uint8).reshape(-1)

    x_scaled = x / r_full
    c0 = _fp16_scale(x_scaled.abs().amax(dim=0) / qmax)

    def _quant(col: torch.Tensor) -> torch.Tensor:
        y = x_scaled / col.unsqueeze(0)
        if bits == 2:
            return torch.where(y >= 0.0, 1.0, -1.0) * torch.where(y.abs() >= 2.0, 3.0, 1.0)
        return torch.round(y).clamp(-qmax, qmax)

    z0 = _quant(c0)
    m_weight = (w.square().unsqueeze(-1)) * r_full.square()
    num = (m_weight * z0 * x_scaled).sum(dim=0)
    den = (m_weight * z0.square()).sum(dim=0)
    c1 = _fp16_scale(torch.where(den > 0.0, num / den.clamp_min(MIN_DENOM), c0))
    z1 = _quant(c1)

    packed = ref_pack_flat_quarter(z1.transpose(0, 1).contiguous(), bits)
    c_fp16 = c1.half().contiguous().view(torch.uint8).reshape(-1)

    page_row[code_off : code_off + packed.numel()].copy_(packed)
    page_row[row_off : row_off + r_fp16.numel()].copy_(r_fp16)
    page_row[col_off : col_off + c_fp16.numel()].copy_(c_fp16)


def _ref_load_one_head(
    page_row: torch.Tensor,
    bits: int,
    code_off: int,
    row_off: int,
    col_off: int,
    value_group_size: int = 32,
) -> torch.Tensor:
    if bits == 16:
        t_vk = page_row[code_off : code_off + 32768].contiguous().view(torch.float16).float().reshape(128, 128)
        return t_vk.transpose(0, 1).contiguous()
    code_bytes = (128 * 128 * bits) // 8
    z_vk = ref_unpack_flat_quarter(page_row[code_off : code_off + code_bytes], bits)
    z = z_vk.transpose(0, 1).contiguous()
    c = page_row[col_off : col_off + 256].contiguous().view(torch.float16).float()
    if bits == 2:
        r_gi = page_row[row_off : row_off + 1024].contiguous().view(torch.float16).float().reshape(4, 128)
        r_full = r_gi.transpose(0, 1).repeat_interleave(value_group_size, dim=-1)
        return z * r_full * c.unsqueeze(0)
    r = page_row[row_off : row_off + 256].contiguous().view(torch.float16).float()
    return z * r.unsqueeze(-1) * c.unsqueeze(0)


def ref_encode_state(
    dense_state: torch.Tensor,
    state_pages: torch.Tensor,
    state_indices: torch.Tensor,
    layout: AscendPageLayout,
) -> None:
    """Reference encoder matching stepquant_encode_state Ascend C kernel."""
    dense_f = dense_state.float()
    impact = layout.impact.to(device=dense_f.device, dtype=torch.float32)
    idx_list = state_indices.detach().cpu().tolist()
    num_blocks = state_pages.shape[0]
    for s_i, slot in enumerate(idx_list):
        if slot < 0 or slot >= num_blocks:
            continue
        page_row = state_pages[slot]
        for h_i in range(layout.num_heads):
            _ref_fit_and_pack_one_head(
                dense_f[s_i, h_i],
                impact[h_i],
                layout.head_bits[h_i],
                page_row,
                layout.head_code_offsets[h_i],
                layout.head_row_offsets[h_i],
                layout.head_col_offsets[h_i],
                layout.value_group_size,
            )


def ref_decode_state(
    state_pages: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: Optional[torch.Tensor],
    layout: AscendPageLayout,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference decoder matching stepquant_decode_state Ascend C kernel."""
    idx_list = state_indices.detach().cpu().tolist()
    init_list = has_initial_state.detach().cpu().tolist() if has_initial_state is not None else None
    n = len(idx_list)
    num_blocks = state_pages.shape[0]
    out = torch.zeros((n, layout.num_heads, layout.head_k_dim, layout.head_v_dim), dtype=torch.float32, device=state_pages.device)
    for s_i, slot in enumerate(idx_list):
        if slot < 0 or slot >= num_blocks:
            continue
        if init_list is not None and not bool(init_list[s_i]):
            continue
        page_row = state_pages[slot]
        for h_i in range(layout.num_heads):
            out[s_i, h_i] = _ref_load_one_head(
                page_row,
                layout.head_bits[h_i],
                layout.head_code_offsets[h_i],
                layout.head_row_offsets[h_i],
                layout.head_col_offsets[h_i],
                layout.value_group_size,
            )
    return out.to(out_dtype)


def ref_recurrent_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pages: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: Optional[torch.Tensor],
    layout: AscendPageLayout,
    scale: float,
    use_qk_l2norm: bool = False,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference recurrent GDN step matching stepquant_recurrent_gdn Ascend C kernel."""
    if a_log is not None and dt_bias is not None:
        g, beta = ref_fused_gdn_gating(g, beta, a_log, dt_bias)

    out = torch.zeros_like(value)
    seq_lens = actual_seq_lengths.detach().cpu().tolist()
    state_idx = ssm_state_indices.detach().cpu().tolist()
    acc_list = num_accepted_tokens.detach().cpu().tolist() if num_accepted_tokens is not None else None
    impact = layout.impact.to(device=query.device, dtype=torch.float32)

    h_k = query.shape[1]
    h_v = value.shape[1]
    gqa = h_v // h_k
    num_blocks = state_pages.shape[0]

    seq1 = int(seq_lens[0])
    for b_i in range(len(seq_lens) - 1):
        sl = int(seq_lens[b_i + 1])
        if sl <= 0:
            continue
        seq0 = seq1
        seq1 += sl
        tok_idx = seq0 if acc_list is None else (seq0 + int(acc_list[b_i]) - 1)
        slot = int(state_idx[tok_idx])
        if slot < 0 or slot >= num_blocks:
            continue
        page_row = state_pages[slot]
        for h_i in range(h_v):
            s_mat = _ref_load_one_head(
                page_row,
                layout.head_bits[h_i],
                layout.head_code_offsets[h_i],
                layout.head_row_offsets[h_i],
                layout.head_col_offsets[h_i],
                layout.value_group_size,
            )
            kh_i = h_i // gqa
            for t in range(sl):
                ti = seq0 + t
                q_raw = query[ti, kh_i].float()
                k_raw = key[ti, kh_i].float()
                if use_qk_l2norm:
                    q_raw = q_raw * torch.rsqrt(q_raw.square().sum(dim=-1, keepdim=True) + 1e-6)
                    k_raw = k_raw * torch.rsqrt(k_raw.square().sum(dim=-1, keepdim=True) + 1e-6)
                q_t = (q_raw * scale).view(1, 1, 128)
                k_t = k_raw.view(1, 1, 128)
                v_t = value[ti, h_i].float().view(1, 1, 128)
                g_t = g[ti, h_i].float().view(1, 1)
                b_t = beta[ti, h_i].float().view(1, 1)
                s_mat_4d, y_t = delta_step(s_mat.view(1, 1, 128, 128), q_t, k_t, v_t, g_t, b_t)
                s_mat = s_mat_4d[0, 0]
                out[ti, h_i] = y_t[0, 0].to(out.dtype)
            _ref_fit_and_pack_one_head(
                s_mat,
                impact[h_i],
                layout.head_bits[h_i],
                page_row,
                layout.head_code_offsets[h_i],
                layout.head_row_offsets[h_i],
                layout.head_col_offsets[h_i],
                layout.value_group_size,
            )
    return out


# ---------------------------------------------------------------------------
# High-level dispatchers (Ascend C on NPU, PyTorch reference fallback)
# ---------------------------------------------------------------------------
def stepquant_recurrent_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pages: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    head_bits: torch.Tensor,
    head_code_offsets: torch.Tensor,
    head_row_offsets: torch.Tensor,
    head_col_offsets: torch.Tensor,
    impact: torch.Tensor,
    scale: float,
    value_group_size: int = 32,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    use_ascendc: bool = True,
    layout: Optional[AscendPageLayout] = None,
    use_qk_l2norm: bool = False,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if use_ascendc and query.device.type == "npu" and load_ascendc_extension():
        return torch.ops._stepquant_ascend.stepquant_recurrent_gdn(
            query,
            key,
            value,
            g,
            beta,
            state_pages,
            actual_seq_lengths,
            ssm_state_indices,
            num_accepted_tokens,
            head_bits,
            head_code_offsets,
            head_row_offsets,
            head_col_offsets,
            impact,
            float(scale),
            int(value_group_size),
            bool(use_qk_l2norm),
            a_log,
            dt_bias,
        )
    if layout is None:
        raise RuntimeError("AscendPageLayout required when falling back to reference stepquant_recurrent_gdn")
    return ref_recurrent_gdn(
        query, key, value, g, beta, state_pages, actual_seq_lengths,
        ssm_state_indices, num_accepted_tokens, layout, scale,
        use_qk_l2norm=use_qk_l2norm, a_log=a_log, dt_bias=dt_bias,
    )


def stepquant_recurrent_readout(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pages: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    head_bits: torch.Tensor,
    head_code_offsets: torch.Tensor,
    head_row_offsets: torch.Tensor,
    head_col_offsets: torch.Tensor,
    delta_out: torch.Tensor,
    k_norm_out: torch.Tensor,
    decay_out: torch.Tensor,
    scale: float,
    value_group_size: int = 32,
    use_qk_l2norm: bool = False,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dual-stream Phase 1 (main stream): readout + FP16 pivots + tiny delta/k_norm/decay payload."""
    assert query.device.type == "npu" and has_dual_stream_ops(), (
        "stepquant_recurrent_readout requires compiled Ascend C dual-stream extension on NPU"
    )
    return torch.ops._stepquant_ascend.stepquant_recurrent_readout(
        query,
        key,
        value,
        g,
        beta,
        state_pages,
        actual_seq_lengths,
        ssm_state_indices,
        head_bits,
        head_code_offsets,
        head_row_offsets,
        head_col_offsets,
        delta_out,
        k_norm_out,
        decay_out,
        float(scale),
        int(value_group_size),
        bool(use_qk_l2norm),
        a_log,
        dt_bias,
    )


def stepquant_recurrent_writeback(
    delta_in: torch.Tensor,
    k_norm_in: torch.Tensor,
    decay_in: torch.Tensor,
    state_pages: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    head_bits: torch.Tensor,
    head_code_offsets: torch.Tensor,
    head_row_offsets: torch.Tensor,
    head_col_offsets: torch.Tensor,
    impact: torch.Tensor,
    value_group_size: int = 32,
    max_blocks: int = 0,
) -> None:
    """Dual-stream Phase 2 (background writeback stream): integer-head delta replay + WLS fit + pack."""
    assert delta_in.device.type == "npu" and has_dual_stream_ops(), (
        "stepquant_recurrent_writeback requires compiled Ascend C dual-stream extension on NPU"
    )
    torch.ops._stepquant_ascend.stepquant_recurrent_writeback(
        delta_in,
        k_norm_in,
        decay_in,
        state_pages,
        actual_seq_lengths,
        ssm_state_indices,
        head_bits,
        head_code_offsets,
        head_row_offsets,
        head_col_offsets,
        impact,
        int(value_group_size),
        int(max_blocks),
    )


def stepquant_encode_state(
    dense_state: torch.Tensor,
    state_pages: torch.Tensor,
    state_indices: torch.Tensor,
    head_bits: torch.Tensor,
    head_code_offsets: torch.Tensor,
    head_row_offsets: torch.Tensor,
    head_col_offsets: torch.Tensor,
    impact: torch.Tensor,
    value_group_size: int = 32,
    use_ascendc: bool = True,
    layout: Optional[AscendPageLayout] = None,
) -> None:
    if use_ascendc and dense_state.device.type == "npu" and load_ascendc_extension():
        torch.ops._stepquant_ascend.stepquant_encode_state(
            dense_state,
            state_pages,
            state_indices,
            head_bits,
            head_code_offsets,
            head_row_offsets,
            head_col_offsets,
            impact,
            int(value_group_size),
        )
        return
    if layout is None:
        raise RuntimeError("AscendPageLayout required when falling back to reference stepquant_encode_state")
    ref_encode_state(dense_state, state_pages, state_indices, layout)


def stepquant_decode_state(
    state_pages: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: Optional[torch.Tensor],
    head_bits: torch.Tensor,
    head_code_offsets: torch.Tensor,
    head_row_offsets: torch.Tensor,
    head_col_offsets: torch.Tensor,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    value_group_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
    use_ascendc: bool = True,
    layout: Optional[AscendPageLayout] = None,
) -> torch.Tensor:
    if use_ascendc and state_pages.device.type == "npu" and load_ascendc_extension():
        return torch.ops._stepquant_ascend.stepquant_decode_state(
            state_pages,
            state_indices,
            has_initial_state,
            head_bits,
            head_code_offsets,
            head_row_offsets,
            head_col_offsets,
            int(head_k_dim),
            int(head_v_dim),
            int(value_group_size),
            out_dtype,
        )
    if layout is None:
        raise RuntimeError("AscendPageLayout required when falling back to reference stepquant_decode_state")
    return ref_decode_state(state_pages, state_indices, has_initial_state, layout, out_dtype=out_dtype)
