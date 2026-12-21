# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Unit tests verifying exact STEPQuant math, DP allocation, and flat-quarter bitpacking."""

import pytest
import torch

from stepquant_ascend.allocation import allocate_gdn_with_pivots
from stepquant_ascend.core import (
    QuantizationPlan,
    chunk_delta_rule_wy,
    delta_step,
    fit_state,
    impact_factors,
    lifetime_weight,
)
from stepquant_ascend.layout import build_ascend_page_layout, compute_global_max_page_bytes
from stepquant_ascend.ops import (
    ref_decode_state,
    ref_encode_state,
    ref_pack_flat_quarter,
    ref_recurrent_gdn,
    ref_unpack_flat_quarter,
)


@pytest.mark.parametrize("bits", [2, 4, 6, 8])
def test_flat_quarter_pack_unpack_lossless(bits: int):
    torch.manual_seed(bits)
    if bits == 2:
        levels = torch.tensor([-3.0, -1.0, 1.0, 3.0])
        z = levels[torch.randint(0, 4, (128, 128))]
    else:
        qmax = (1 << (bits - 1)) - 1
        z = torch.randint(-qmax, qmax + 1, (128, 128)).float()

    packed = ref_pack_flat_quarter(z, bits)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (128 * 128 * bits) // 8
    unpacked = ref_unpack_flat_quarter(packed, bits)
    assert torch.equal(unpacked, z)


def test_page_encode_decode_matches_fit_state_all_widths():
    torch.manual_seed(0)
    h_v, k_dim, v_dim = 12, 128, 128
    widths = [2, 2, 4, 4, 6, 6, 6, 6, 8, 8, 8, 16]
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(h_v, k_dim).clone()
    w = impact_factors(torch.rand(h_v, k_dim) + 0.01)
    plan = QuantizationPlan("gdn", bits, w, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=v_dim)

    assert layout.page_bytes % 256 == 0
    # Verify contiguous per-head [code|r|c] 256B-aligned offsets
    for hi, bw in enumerate(widths):
        assert layout.head_code_offsets[hi] % 256 == 0
        c_bytes = (k_dim * v_dim * bw) // 8
        if bw == 16:
            assert layout.head_row_offsets[hi] == -1
            assert layout.head_col_offsets[hi] == -1
        else:
            r_bytes = (k_dim * (v_dim // 32) if bw == 2 else k_dim) * 2
            assert layout.head_row_offsets[hi] == layout.head_code_offsets[hi] + c_bytes
            assert layout.head_col_offsets[hi] == layout.head_row_offsets[hi] + r_bytes
    x = torch.randn(3, h_v, k_dim, v_dim, dtype=torch.float32) * 0.8
    # Inject strong dual-axis row & column outliers mimicking Fig. 2(b)
    x[:, :, 5, :] *= 12.0
    x[:, :, :, 17] *= 18.0

    _, _, _, _, recon_ref = fit_state(x, plan)

    pages = torch.zeros((5, layout.page_bytes), dtype=torch.uint8)
    slots = torch.tensor([1, 3, 4], dtype=torch.int32)
    ref_encode_state(x, pages, slots, layout)
    dec = ref_decode_state(pages, slots, None, layout, out_dtype=torch.float32)

    # FP16 pivot head must match fit_state bit-for-bit (including [V, K] page transpose)
    assert torch.equal(dec[:, [11]], recon_ref[:, [11]])
    # Integer heads: allow rare 1-FP32-ULP FP16 scale midpoint tie between
    # fit_state's (w^2 * r * z0 * x) and kernel's (w^2 * r^2 * z0 * x_scaled)
    ref_mse = (recon_ref - x).square().mean().item()
    disc_mse = (dec - recon_ref).square().mean().item()
    mismatch_rate = ((dec - recon_ref).abs() > 1e-5).float().mean().item()
    assert disc_mse < 1e-3 * ref_mse + 1e-10, f"Flat-quarter page decode diverged from fit_state: disc_mse={disc_mse}"
    assert mismatch_rate < 5e-4, f"Unexpectedly high mismatch rate vs fit_state: {mismatch_rate:.4%}"

    # Zeroed slot 0 must decode to exact zeros
    dec_zero = ref_decode_state(pages, torch.tensor([0], dtype=torch.int32), None, layout)
    assert torch.equal(dec_zero, torch.zeros_like(dec_zero))

    # has_initial_state mask zeroes fresh sequences while keeping cached ones
    mask = torch.tensor([False, True, False], dtype=torch.bool)
    dec_masked = ref_decode_state(pages, slots, mask, layout)
    assert torch.equal(dec_masked[0], torch.zeros_like(dec_masked[0]))
    assert torch.equal(dec_masked[1], dec[1])
    assert torch.equal(dec_masked[2], torch.zeros_like(dec_masked[2]))


def test_recurrent_gdn_step_matches_delta_step_and_handles_padding():
    torch.manual_seed(7)
    h_k, h_v, k_dim, v_dim = 4, 12, 128, 128
    widths = [4, 6, 6, 6, 6, 6, 6, 8, 8, 8, 16, 16]
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(h_v, k_dim).clone()
    w = impact_factors(torch.rand(h_v, k_dim) + 0.05)
    plan = QuantizationPlan("gdn", bits, w, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=v_dim)

    pages = torch.zeros((6, layout.page_bytes), dtype=torch.uint8)
    init_state = torch.randn(2, h_v, k_dim, v_dim) * 0.25
    slots_init = torch.tensor([1, 2], dtype=torch.int32)
    ref_encode_state(init_state, pages, slots_init, layout)
    state_deq = ref_decode_state(pages, slots_init, None, layout)

    # Batch of 4 entries where last 2 are ACLGraph padded (seqLen=0, slot=-1)
    q = torch.nn.functional.normalize(torch.randn(4, h_k, k_dim, dtype=torch.bfloat16), p=2, dim=-1)
    k = torch.nn.functional.normalize(torch.randn(4, h_k, k_dim, dtype=torch.bfloat16), p=2, dim=-1)
    v = torch.randn(4, h_v, v_dim, dtype=torch.bfloat16)
    g = -torch.rand(4, h_v, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn(4, h_v, dtype=torch.bfloat16))
    seq_lens = torch.tensor([0, 1, 1, 0, 0], dtype=torch.int32)
    state_idx = torch.tensor([1, 2, -1, -1], dtype=torch.int32)
    scale = k_dim**-0.5

    out = ref_recurrent_gdn(q, k, v, g, beta, pages, seq_lens, state_idx, None, layout, scale)

    # Compare active sequences [0, 1] with exact delta_step on state_deq
    q_rep = q[:2].float().repeat_interleave(h_v // h_k, dim=1) * scale
    k_rep = k[:2].float().repeat_interleave(h_v // h_k, dim=1)
    _, expected_y = delta_step(state_deq, q_rep, k_rep, v[:2].float(), g[:2], beta[:2].float())
    assert (out[:2].float() - expected_y).abs().max().item() < 2e-2
    assert torch.equal(out[2:], torch.zeros_like(out[2:]))

    # Also verify fused use_qk_l2norm=True on raw unnormalized Q/K matches pre-normalized reference
    pages_raw = torch.zeros((6, layout.page_bytes), dtype=torch.uint8)
    pages_norm = torch.zeros((6, layout.page_bytes), dtype=torch.uint8)
    ref_encode_state(init_state, pages_raw, slots_init, layout)
    ref_encode_state(init_state, pages_norm, slots_init, layout)

    q_raw = torch.randn(4, h_k, k_dim, dtype=torch.bfloat16) * 3.0
    k_raw = torch.randn(4, h_k, k_dim, dtype=torch.bfloat16) * 3.0
    q_l2 = (q_raw.float() * torch.rsqrt(q_raw.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k_l2 = (k_raw.float() * torch.rsqrt(k_raw.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

    out_fused = ref_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_raw, seq_lens, state_idx, None, layout, scale, use_qk_l2norm=True
    )
    out_pre = ref_recurrent_gdn(
        q_l2, k_l2, v, g, beta, pages_norm, seq_lens, state_idx, None, layout, scale, use_qk_l2norm=False
    )
    assert (out_fused[:2].float() - out_pre[:2].float()).abs().max().item() < 1e-2
    assert torch.equal(out_fused[2:], torch.zeros_like(out_fused[2:]))


def test_dp_allocation_and_tp4_compression_ratio():
    torch.manual_seed(123)
    num_layers, num_heads = 48, 48
    n_total = num_layers * num_heads
    # Realistic cross-layer lifetime distribution (shuffled across layers rather than
    # monotonically concentrating all 32 FP16 pivots into Layer 0 Rank 0).
    log_decay = -torch.exp(torch.linspace(-9.0, -0.5, n_total))[torch.randperm(n_total)]
    life = lifetime_weight(log_decay, horizon=2048)
    base_err = torch.rand(n_total, dtype=torch.float64) + 0.1
    cost = torch.stack([base_err * 8.0, base_err * 1.5, base_err * 0.2], dim=-1) * life[:, None]

    assignment, meta = allocate_gdn_with_pivots(cost, [4, 6, 8], nominal_bits=6, num_pivots=32)
    assert int((assignment == 16).sum().item()) == 32
    assert meta["integer_bits_used"] <= meta["integer_budget"]

    layer_plans = {}
    for l_idx in range(num_layers):
        hb = assignment[l_idx * num_heads : (l_idx + 1) * num_heads]
        layer_plans[l_idx] = QuantizationPlan(
            "gdn", hb[:, None].expand(num_heads, 128).clone(), torch.ones(num_heads, 128)
        )
    max_bytes, stats = compute_global_max_page_bytes(layer_plans, tp_size=4, head_v_dim=128)
    assert max_bytes % 256 == 0
    assert stats["compact_compression_ratio"] > 4.9
    assert stats["padded_compression_ratio"] > 3.5

    # Even in the adversarial case where all pivots concentrate into one TP shard,
    # layout alignment and compression still hold cleanly.
    skewed_assignment = torch.full((n_total,), 6, dtype=torch.int64)
    skewed_assignment[:4] = 16
    skewed_assignment[4:12] = 8
    skewed_plans = {
        l_idx: QuantizationPlan(
            "gdn",
            skewed_assignment[l_idx * num_heads : (l_idx + 1) * num_heads, None].expand(num_heads, 128).clone(),
            torch.ones(num_heads, 128),
        )
        for l_idx in range(num_layers)
    }
    skewed_max, skewed_stats = compute_global_max_page_bytes(skewed_plans, tp_size=4, head_v_dim=128)
    assert skewed_max == 266240  # 4*32768 + 8*16896, exact multiple of 256 B
    assert skewed_stats["padded_compression_ratio"] > 2.9


@pytest.mark.parametrize("seq_len", [64, 95, 128])
def test_chunk_delta_rule_wy_matches_sequential_delta_step(seq_len: int):
    torch.manual_seed(seq_len)
    bsz, h_k, h_v, k_dim, v_dim = 1, 2, 4, 32, 32
    q = torch.randn(bsz, seq_len, h_k, k_dim, dtype=torch.float32)
    k = torch.randn(bsz, seq_len, h_k, k_dim, dtype=torch.float32)
    v = torch.randn(bsz, seq_len, h_v, v_dim, dtype=torch.float32)
    g = -torch.rand(bsz, seq_len, h_v, dtype=torch.float32) * 0.15
    beta = torch.sigmoid(torch.randn(bsz, seq_len, h_v, dtype=torch.float32))
    init = torch.randn(bsz, h_v, k_dim, v_dim, dtype=torch.float32) * 0.2
    scale = k_dim**-0.5

    out_wy, final_wy, chunk_states = chunk_delta_rule_wy(
        q, k, v, g, beta,
        initial_state=init,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        chunk_size=64,
        collect_chunk_states=True,
    )

    q_seq = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
    k_seq = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q_seq = q_seq.repeat_interleave(h_v // h_k, dim=2)
    k_seq = k_seq.repeat_interleave(h_v // h_k, dim=2)
    state = init.clone()
    outs = []
    for t in range(seq_len):
        state, yt = delta_step(state, q_seq[:, t], k_seq[:, t], v[:, t], g[:, t], beta[:, t])
        outs.append(yt)
        if t == 63:
            assert (chunk_states[0] - state).abs().max().item() < 1e-4
    out_seq = torch.stack(outs, dim=1)

    assert (out_wy - out_seq).abs().max().item() < 1e-4
    assert (final_wy - state).abs().max().item() < 1e-4
