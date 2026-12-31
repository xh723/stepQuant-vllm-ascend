# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Ascend NPU end-to-end kernel parity and ACLGraph capture/replay tests."""

import pytest
import torch

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

from stepquant_ascend.core import QuantizationPlan, fit_state
from stepquant_ascend.layout import build_ascend_page_layout
from stepquant_ascend.ops import (
    compute_decay_stride,
    has_dual_stream_ops,
    load_ascendc_extension,
    ref_decode_state,
    ref_encode_state,
    ref_recurrent_gdn,
    ref_unpack_flat_quarter,
    stepquant_decode_state,
    stepquant_encode_state,
    stepquant_recurrent_gdn,
    stepquant_recurrent_readout,
    stepquant_recurrent_writeback,
)


pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Requires Ascend NPU with torch_npu")


def _make_mixed_layout(device: torch.device):
    torch.manual_seed(2026)
    widths = [2, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 16]
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(12, 128).clone()
    w = torch.exp(torch.randn(12, 128) * 0.25)
    w = w / w.log().mean(dim=-1, keepdim=True).exp()
    plan = QuantizationPlan("gdn", bits, w, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=128)
    meta = layout.to_device_tensors(device)
    return plan, layout, meta


def test_ascendc_encode_decode_matches_reference():
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    plan, layout, (hb, hco, hro, hcol, imp) = _make_mixed_layout(device)

    dense = torch.randn((4, 12, 128, 128), dtype=torch.float32, device=device) * 0.5
    dense[:, :, 3, :] *= 10.0
    dense[:, :, :, 9] *= 15.0
    slots = torch.tensor([1, 2, 4, 5], dtype=torch.int32, device=device)

    pages_npu = torch.zeros((8, layout.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((8, layout.page_bytes), dtype=torch.uint8, device=device)

    stepquant_encode_state(dense, pages_npu, slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    ref_encode_state(dense, pages_ref, slots, layout)

    dec_npu = stepquant_decode_state(
        pages_npu, slots, None, hb, hco, hro, hcol, out_dtype=torch.float32, use_ascendc=True
    )
    dec_ref = ref_decode_state(pages_ref, slots, None, layout, out_dtype=torch.float32)
    _, _, _, _, fit_recon = fit_state(dense, plan)

    # FP16 pivot heads must match bit-for-bit
    pivot_heads = [i for i, bw in enumerate(layout.head_bits) if bw == 16]
    assert torch.equal(dec_npu[:, pivot_heads], dec_ref[:, pivot_heads])
    assert torch.equal(dec_npu[:, pivot_heads], fit_recon[:, pivot_heads])

    # Integer heads: follow STEPQuant/tests/test_fused_cuda.py parity criteria.
    # Check (1) MSE parity vs ref & fit_state, (2) direct unpacked integer code
    # mismatch rate, and (3) relative+absolute dequantized parity (atol=3e-4, rtol=2e-3)
    # so 1-ULP FP16 scale midpoint ties on 15x outlier columns do not trigger false alarms.
    slots_cpu = slots.detach().cpu().tolist()
    pages_npu_cpu = pages_npu.detach().cpu()
    pages_ref_cpu = pages_ref.detach().cpu()

    for b_val in (2, 4, 6, 8):
        h_idx = [i for i, bw in enumerate(layout.head_bits) if bw == b_val]
        if not h_idx:
            continue
        dn = dec_npu[:, h_idx]
        dr = dec_ref[:, h_idx]
        fr = fit_recon[:, h_idx]
        orig = dense[:, h_idx]

        ref_mse = (dr - orig).square().mean().item()
        npu_mse = (dn - orig).square().mean().item()
        disc_mse = (dn - dr).square().mean().item()
        fit_disc_mse = (dn - fr).square().mean().item()
        deq_mismatch_rate = ((dn - dr).abs() > (3e-4 + 2e-3 * dr.abs())).float().mean().item()

        code_bytes = (128 * 128 * b_val) // 8
        code_mismatches = 0
        code_total = 0
        for s_slot in slots_cpu:
            for hi in h_idx:
                c_off = layout.head_code_offsets[hi]
                z_npu = ref_unpack_flat_quarter(pages_npu_cpu[s_slot, c_off : c_off + code_bytes], b_val)
                z_ref = ref_unpack_flat_quarter(pages_ref_cpu[s_slot, c_off : c_off + code_bytes], b_val)
                code_mismatches += int((z_npu != z_ref).sum().item())
                code_total += z_npu.numel()
        code_mismatch_rate = code_mismatches / max(code_total, 1)

        assert disc_mse < 0.01 * ref_mse + 1e-10, (
            f"bits={b_val}: disc_mse={disc_mse:.3e} >= 0.01 * ref_mse={ref_mse:.3e}"
        )
        assert fit_disc_mse < 0.01 * ref_mse + 1e-10, (
            f"bits={b_val}: fit_disc_mse={fit_disc_mse:.3e} >= 0.01 * ref_mse={ref_mse:.3e}"
        )
        assert npu_mse < 1.02 * ref_mse + 1e-10, (
            f"bits={b_val}: npu_mse={npu_mse:.3e} >= 1.02 * ref_mse={ref_mse:.3e}"
        )
        assert code_mismatch_rate < 1e-3, f"bits={b_val}: code mismatch rate {code_mismatch_rate:.4%} too high"
        assert deq_mismatch_rate < 1e-3, f"bits={b_val}: dequantized mismatch rate {deq_mismatch_rate:.4%} too high"


def test_ascendc_recurrent_gdn_aclgraph_capture_and_replay():
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    _, layout, (hb, hco, hro, hcol, imp) = _make_mixed_layout(device)

    bsz = 16
    num_blocks = 32
    pages_npu = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)

    init_dense = torch.randn((bsz, 12, 128, 128), dtype=torch.float32, device=device) * 0.2
    slots = torch.arange(1, bsz + 1, dtype=torch.int32, device=device)
    stepquant_encode_state(init_dense, pages_npu, slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    ref_encode_state(init_dense, pages_ref, slots, layout)

    q = torch.nn.functional.normalize(torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    k = torch.nn.functional.normalize(torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    v = torch.randn(bsz, 12, 128, dtype=torch.bfloat16, device=device)
    g = -torch.rand(bsz, 12, dtype=torch.float32, device=device) * 0.1
    beta = torch.sigmoid(torch.randn(bsz, 12, dtype=torch.bfloat16, device=device))
    # Simulate FULL_DECODE_ONLY padded graph: 12 real reqs + 4 padded (seqLen=0, slot=-1)
    seq_lens = torch.tensor([0] + [1] * 12 + [0] * 4, dtype=torch.int32, device=device)
    state_idx = torch.tensor(list(range(1, 13)) + [-1] * 4, dtype=torch.int32, device=device)
    scale = 128**-0.5

    # Deliberately poison NPU caching allocator memory so at::empty_like inside
    # stepquant_recurrent_gdn is guaranteed to receive non-zero garbage bytes.
    poison = torch.full((bsz, 12, 128), -1.234e20, dtype=torch.bfloat16, device=device)
    del poison

    # Warmup outside graph (exercises fused Q/K L2 norm + MTE2 code prefetch + async attnOut)
    pages_copy = pages_npu.clone()
    out_eager = stepquant_recurrent_gdn(
        q, k, v, g, beta, pages_copy, seq_lens, state_idx, hb, hco, hro, hcol, imp, scale,
        use_ascendc=True, use_qk_l2norm=True,
    )
    torch.npu.synchronize()
    assert torch.equal(out_eager[12:], torch.zeros_like(out_eager[12:]))

    # Capture ACLGraph (poison allocator again inside/before capture)
    poison2 = torch.full((bsz, 12, 128), 9.876e18, dtype=torch.bfloat16, device=device)
    del poison2
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph = stepquant_recurrent_gdn(
            q, k, v, g, beta, pages_npu, seq_lens, state_idx, hb, hco, hro, hcol, imp, scale,
            use_ascendc=True, use_qk_l2norm=True,
        )
    # Poison out_graph padding rows before replay to verify replay actively zeroes them
    out_graph[12:].fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()

    # Reference 2 steps (1 capture + 1 replay)
    for _ in range(2):
        out_ref = ref_recurrent_gdn(
            q, k, v, g, beta, pages_ref, seq_lens, state_idx, None, layout, scale, use_qk_l2norm=True
        )

    assert (out_graph[:12].float() - out_ref[:12].float()).abs().max().item() < 5e-2
    assert torch.equal(out_graph[12:], torch.zeros_like(out_graph[12:]))


def test_ascendc_recurrent_gdn_fused_l2norm_and_mtp_matches_reference():
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    _, layout, (hb, hco, hro, hcol, imp) = _make_mixed_layout(device)

    # 3 sequences with multi-token MTP lengths [2, 3, 1] -> total 6 tokens
    num_seqs = 3
    total_tokens = 6
    num_blocks = 12
    pages_npu = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)

    init_dense = torch.randn((num_seqs, 12, 128, 128), dtype=torch.float32, device=device) * 0.25
    init_slots = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    stepquant_encode_state(init_dense, pages_npu, init_slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    ref_encode_state(init_dense, pages_ref, init_slots, layout)

    # Deliberately unnormalized Q/K (large magnitude) to test fused FP32 L2 norm
    q_raw = torch.randn(total_tokens, 4, 128, dtype=torch.bfloat16, device=device) * 3.5
    k_raw = torch.randn(total_tokens, 4, 128, dtype=torch.bfloat16, device=device) * 3.5
    v = torch.randn(total_tokens, 12, 128, dtype=torch.bfloat16, device=device)
    g = -torch.rand(total_tokens, 12, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn(total_tokens, 12, dtype=torch.bfloat16, device=device))
    seq_lens = torch.tensor([0, 2, 3, 1], dtype=torch.int32, device=device)
    # Token-level slot indices for speculative decode (accepted tokens pick slot at seq0 + acc - 1)
    state_idx = torch.tensor([9, 1, 9, 2, 9, 3], dtype=torch.int32, device=device)
    accepted = torch.tensor([2, 2, 1], dtype=torch.int32, device=device)
    scale = 128**-0.5

    out_npu = stepquant_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_npu, seq_lens, state_idx,
        hb, hco, hro, hcol, imp, scale,
        num_accepted_tokens=accepted, use_ascendc=True, use_qk_l2norm=True,
    )
    out_ref = ref_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_ref, seq_lens, state_idx,
        accepted, layout, scale, use_qk_l2norm=True,
    )
    torch.npu.synchronize()
    assert (out_npu.float() - out_ref.float()).abs().max().item() < 5e-2

    # Verify updated compressed pages decode close to reference across all 12 mixed heads
    dec_npu = stepquant_decode_state(
        pages_npu, init_slots, None, hb, hco, hro, hcol, out_dtype=torch.float32, use_ascendc=True
    )
    dec_ref = ref_decode_state(pages_ref, init_slots, None, layout, out_dtype=torch.float32)
    rel_err = (dec_npu - dec_ref).square().mean().sqrt().item() / max(dec_ref.square().mean().sqrt().item(), 1e-6)
    assert rel_err < 1e-2, f"Updated state relative RMSE too high: {rel_err:.4e}"


def test_ascendc_recurrent_gdn_multihead_prefetch_and_cross_batch_parity():
    """Stress-test multi-head-per-core & cross-batch MTE2 prefetch (B=64 -> ~20 heads/core on 40 AIVs)."""
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    _, layout, (hb, hco, hro, hcol, imp) = _make_mixed_layout(device)

    bsz = 64
    num_blocks = bsz + 8
    pages_npu = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)

    init_dense = torch.randn((bsz, 12, 128, 128), dtype=torch.float32, device=device) * 0.3
    slots = torch.arange(1, bsz + 1, dtype=torch.int32, device=device)
    stepquant_encode_state(init_dense, pages_npu, slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    ref_encode_state(init_dense, pages_ref, slots, layout)

    q_raw = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device) * 2.5
    k_raw = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device) * 2.5
    q_norm = torch.nn.functional.normalize(q_raw.float(), p=2, dim=-1).to(torch.bfloat16)
    k_norm = torch.nn.functional.normalize(k_raw.float(), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn(bsz, 12, 128, dtype=torch.bfloat16, device=device)
    g = -torch.rand(bsz, 12, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn(bsz, 12, dtype=torch.bfloat16, device=device))
    seq_lens = torch.tensor([0] + [1] * bsz, dtype=torch.int32, device=device)
    scale = 128**-0.5

    # Test both pre-normalized and fused-L2Norm paths across 2 consecutive steps
    for use_l2, q_in, k_in in ((False, q_norm, k_norm), (True, q_raw, k_raw)):
        p_n = pages_npu.clone()
        p_r = pages_ref.clone()
        for _ in range(2):
            out_n = stepquant_recurrent_gdn(
                q_in, k_in, v, g, beta, p_n, seq_lens, slots,
                hb, hco, hro, hcol, imp, scale,
                use_ascendc=True, use_qk_l2norm=use_l2,
            )
            out_r = ref_recurrent_gdn(
                q_in, k_in, v, g, beta, p_r, seq_lens, slots,
                None, layout, scale, use_qk_l2norm=use_l2,
            )
            torch.npu.synchronize()
            max_diff = (out_n.float() - out_r.float()).abs().max().item()
            assert max_diff < 5e-2, f"use_qk_l2norm={use_l2}: multi-head prefetch readout diff={max_diff:.4e}"


def _make_custom_layout(widths, device: torch.device, seed: int = 2026):
    torch.manual_seed(seed)
    h_v = len(widths)
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(h_v, 128).clone()
    w = torch.exp(torch.randn(h_v, 128) * 0.25)
    w = w / w.log().mean(dim=-1, keepdim=True).exp()
    plan = QuantizationPlan("gdn", bits, w, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=128)
    meta = layout.to_device_tensors(device)
    return plan, layout, meta


def test_ascendc_recurrent_gdn_multisize_aclgraph_bs384_capture_and_replay():
    """Reproduce vLLM-Ascend FULL_DECODE_ONLY multi-size ACLGraph capture with bs384 head mixes.

    Specifically exercises the exact patterns that trigger dav_c220 1-bit event-flag races if
    pipe synchronization is violated:
      - Layer-0-like mixed integer->FP16 transitions inside the same batch/GQA group;
      - Alternating int/FP16 pivot layouts;
      - All-integer 6-bit layouts with continuous cross-head & cross-batch prefetch;
      - 9 descending capture sizes (128..1) with aliased dummy stateSlot==0 (40-core HBM
        contention on page[0]) AND padded replay verification.
    """
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    layer_widths = [
        [6, 16, 16, 6, 16, 6, 6, 16, 6, 6, 16, 6],   # bs384 layer-0 rank-2 style (5 FP16 pivots)
        [16, 2, 16, 4, 6, 16, 8, 6, 16, 4, 2, 16],   # alternating int / FP16 across all widths
        [6] * 12,                                     # dense 6-bit (continuous prefetch)
    ]
    layers = [_make_custom_layout(w, device, seed=3000 + i) for i, w in enumerate(layer_widths)]
    max_page_bytes = max(lay.page_bytes for _, lay, _ in layers)
    scale = 128**-0.5

    # Phase 1: vLLM dummy ACLGraph capture (all dummy slots == 0, 9 descending sizes x 3 layers)
    capture_sizes = [128, 112, 108, 64, 32, 16, 8, 4, 1]
    dummy_pages = [
        torch.zeros((4, max_page_bytes), dtype=torch.uint8, device=device) for _ in layers
    ]
    graphs = []
    for bsz in capture_sizes:
        q = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device)
        k = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device)
        v = torch.randn(bsz, 12, 128, dtype=torch.bfloat16, device=device)
        g = -torch.rand(bsz, 12, dtype=torch.float32, device=device) * 0.1
        beta = torch.sigmoid(torch.randn(bsz, 12, dtype=torch.bfloat16, device=device))
        seq_lens = torch.tensor([0] + [1] * bsz, dtype=torch.int32, device=device)
        state_idx = torch.zeros(bsz, dtype=torch.int32, device=device)  # aliased dummy slot 0

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outs = []
            for (_, _, (hb, hco, hro, hcol, imp)), pages in zip(layers, dummy_pages):
                outs.append(
                    stepquant_recurrent_gdn(
                        q, k, v, g, beta, pages, seq_lens, state_idx,
                        hb, hco, hro, hcol, imp, scale,
                        use_ascendc=True, use_qk_l2norm=True,
                    )
                )
        graph.replay()
        graphs.append((graph, outs))
    torch.npu.synchronize()
    for _, outs in graphs:
        for out in outs:
            assert torch.isfinite(out.float()).all(), "Non-finite output during dummy ACLGraph replay"

    # Phase 2: Functional parity & padding-zeroing on bs384 layer-0 layout (bsz=32, 23 real + 9 pad)
    _, lay0, (hb0, hco0, hro0, hcol0, imp0) = layers[0]
    bsz, n_real = 32, 23
    pages_npu = torch.zeros((bsz + 4, lay0.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((bsz + 4, lay0.page_bytes), dtype=torch.uint8, device=device)
    init_dense = torch.randn((n_real, 12, 128, 128), dtype=torch.float32, device=device) * 0.25
    real_slots = torch.arange(1, n_real + 1, dtype=torch.int32, device=device)
    stepquant_encode_state(init_dense, pages_npu, real_slots, hb0, hco0, hro0, hcol0, imp0, use_ascendc=True)
    ref_encode_state(init_dense, pages_ref, real_slots, lay0)

    q = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device) * 2.0
    k = torch.randn(bsz, 4, 128, dtype=torch.bfloat16, device=device) * 2.0
    v = torch.randn(bsz, 12, 128, dtype=torch.bfloat16, device=device)
    g = -torch.rand(bsz, 12, dtype=torch.float32, device=device) * 0.1
    beta = torch.sigmoid(torch.randn(bsz, 12, dtype=torch.bfloat16, device=device))
    seq_lens = torch.tensor([0] + [1] * n_real + [0] * (bsz - n_real), dtype=torch.int32, device=device)
    state_idx = torch.tensor(list(range(1, n_real + 1)) + [-1] * (bsz - n_real), dtype=torch.int32, device=device)

    g_parity = torch.npu.NPUGraph()
    with torch.npu.graph(g_parity):
        out_g = stepquant_recurrent_gdn(
            q, k, v, g, beta, pages_npu, seq_lens, state_idx,
            hb0, hco0, hro0, hcol0, imp0, scale,
            use_ascendc=True, use_qk_l2norm=True,
        )
    out_g[n_real:].fill_(float("nan"))
    g_parity.replay()
    torch.npu.synchronize()

    for _ in range(2):
        out_r = ref_recurrent_gdn(
            q, k, v, g, beta, pages_ref, seq_lens, state_idx, None, lay0, scale, use_qk_l2norm=True
        )
    assert (out_g[:n_real].float() - out_r[:n_real].float()).abs().max().item() < 5e-2
    assert torch.equal(out_g[n_real:], torch.zeros_like(out_g[n_real:]))


def test_ascendc_fused_gating_and_dual_stream_aclgraph_bit_exact_parity():
    """Verify fused GDN gating accuracy AND bit-exact Dual-Stream vs Single-Stream ACLGraph parity."""
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    assert has_dual_stream_ops(), "Rebuild extension via scripts/build.sh for dual-stream ops"
    device = torch.device("npu:0")

    layer_widths = [
        [6, 16, 16, 6, 16, 6, 6, 16, 6, 6, 16, 6],  # bs384 layer-0 mixed pivot/int6
        [2, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 16],       # all widths mixed
        [6] * 12,                                     # all integer 6-bit
    ]
    layers = [_make_custom_layout(w, device, seed=4000 + i) for i, w in enumerate(layer_widths)]
    scale = 128**-0.5

    bsz, n_real = 32, 25
    h_k, h_v = 4, 12
    decay_stride = compute_decay_stride(h_v)

    pages_single = []
    pages_dual = []
    pages_ref = []
    a_logs = []
    dt_biases = []
    real_slots = torch.arange(1, n_real + 1, dtype=torch.int32, device=device)

    for idx, (_, lay, (hb, hco, hro, hcol, imp)) in enumerate(layers):
        torch.manual_seed(5000 + idx)
        init_dense = torch.randn((n_real, h_v, 128, 128), dtype=torch.float32, device=device) * 0.3
        p_s = torch.zeros((bsz + 4, lay.page_bytes), dtype=torch.uint8, device=device)
        stepquant_encode_state(init_dense, p_s, real_slots, hb, hco, hro, hcol, imp, use_ascendc=True)
        pages_single.append(p_s)
        pages_dual.append(p_s.clone())
        pages_ref.append(p_s.clone())
        a_logs.append(torch.randn(h_v, dtype=torch.float32, device=device) * 0.5 - 1.0)
        dt_biases.append(torch.randn(h_v, dtype=torch.float32, device=device) * 0.5)

    q = torch.randn(bsz, h_k, 128, dtype=torch.bfloat16, device=device) * 2.5
    k = torch.randn(bsz, h_k, 128, dtype=torch.bfloat16, device=device) * 2.5
    v = torch.randn(bsz, h_v, 128, dtype=torch.bfloat16, device=device)
    # Include extreme values (>20 and <-80) to verify softplus/sigmoid numerical stability
    a_raw = torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device) * 1.5
    a_raw[0, 0] = 35.0
    a_raw[1, 1] = -35.0
    b_raw = torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device) * 1.5
    b_raw[0, 0] = -100.0
    b_raw[1, 1] = 100.0
    seq_lens = torch.tensor([0] + [1] * n_real + [0] * (bsz - n_real), dtype=torch.int32, device=device)
    state_idx = torch.tensor(list(range(1, n_real + 1)) + [-1] * (bsz - n_real), dtype=torch.int32, device=device)

    # 1. Single-stream fused ACLGraph (3 layers, capture + 1 replay = 2 steps)
    g_single = torch.npu.NPUGraph()
    with torch.npu.graph(g_single):
        outs_single = []
        for i, (_, _, (hb, hco, hro, hcol, imp)) in enumerate(layers):
            outs_single.append(
                stepquant_recurrent_gdn(
                    q, k, v, a_raw, b_raw, pages_single[i], seq_lens, state_idx,
                    hb, hco, hro, hcol, imp, scale,
                    use_ascendc=True, use_qk_l2norm=True,
                    a_log=a_logs[i], dt_bias=dt_biases[i],
                )
            )
    for out_t in outs_single:
        out_t[n_real:].fill_(float("nan"))
    g_single.replay()
    torch.npu.synchronize()

    # 2. Dual-stream ACLGraph (layers 0,1 async writeback overlapped; layer 2 joins & runs fused)
    wb_stream = torch.npu.Stream(device=device)
    delta_buf = torch.empty((bsz, h_v, 128), dtype=torch.float32, device=device)
    k_norm_buf = torch.empty((bsz, h_k, 128), dtype=torch.float32, device=device)
    decay_buf = torch.empty((bsz, decay_stride), dtype=torch.float32, device=device)

    g_dual = torch.npu.NPUGraph()
    with torch.npu.graph(g_dual):
        main_stream = torch.npu.current_stream()
        outs_dual = []
        has_pending = False
        for i, (_, _, (hb, hco, hro, hcol, imp)) in enumerate(layers):
            if has_pending:
                main_stream.wait_stream(wb_stream)
                has_pending = False
            if i < len(layers) - 1:
                out_i = stepquant_recurrent_readout(
                    q, k, v, a_raw, b_raw, pages_dual[i], seq_lens, state_idx,
                    hb, hco, hro, hcol, delta_buf, k_norm_buf, decay_buf,
                    scale=scale, use_qk_l2norm=True,
                    a_log=a_logs[i], dt_bias=dt_biases[i],
                )
                ev = main_stream.record_event()
                with torch.npu.stream(wb_stream):
                    wb_stream.wait_event(ev)
                    stepquant_recurrent_writeback(
                        delta_buf, k_norm_buf, decay_buf, pages_dual[i], seq_lens, state_idx,
                        hb, hco, hro, hcol, imp, max_blocks=28,
                    )
                has_pending = True
            else:
                out_i = stepquant_recurrent_gdn(
                    q, k, v, a_raw, b_raw, pages_dual[i], seq_lens, state_idx,
                    hb, hco, hro, hcol, imp, scale,
                    use_ascendc=True, use_qk_l2norm=True,
                    a_log=a_logs[i], dt_bias=dt_biases[i],
                )
            outs_dual.append(out_i)
    for out_t in outs_dual:
        out_t[n_real:].fill_(float("nan"))
    g_dual.replay()
    torch.npu.synchronize()

    # 3. Verify BIT-FOR-BIT EQUALITY between Dual-Stream and Single-Stream (outputs AND compressed pages!)
    for i, (_, lay, _) in enumerate(layers):
        assert torch.equal(outs_dual[i], outs_single[i]), (
            f"Layer {i}: Dual-Stream output diverged from Single-Stream "
            f"(max diff={(outs_dual[i].float() - outs_single[i].float()).abs().max().item():.3e})"
        )
        assert torch.equal(pages_dual[i], pages_single[i]), (
            f"Layer {i}: Dual-Stream compressed pages differ by "
            f"{int((pages_dual[i] != pages_single[i]).sum().item())} bytes from Single-Stream!"
        )
        assert torch.equal(outs_dual[i][n_real:], torch.zeros_like(outs_dual[i][n_real:]))

        # Also check fused gating parity against PyTorch reference across 2 steps
        for _ in range(2):
            out_r = ref_recurrent_gdn(
                q, k, v, a_raw, b_raw, pages_ref[i], seq_lens, state_idx,
                None, lay, scale, use_qk_l2norm=True,
                a_log=a_logs[i], dt_bias=dt_biases[i],
            )
        ref_diff = (outs_dual[i][:n_real].float() - out_r[:n_real].float()).abs().max().item()
        assert ref_diff < 5e-2, f"Layer {i}: fused gating readout diff vs PyTorch ref={ref_diff:.4e}"


def test_ascendc_strided_mrv2_state_pages_exact_parity():
    """Verify all Ascend C ops handle strided vllm-ascend 0.30.0 MRV2/hybrid state_pages views."""
    assert load_ascendc_extension(), "Build extension first via scripts/build.sh"
    device = torch.device("npu:0")
    widths = [2, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 16]
    _, lay, (hb, hco, hro, hcol, imp) = _make_custom_layout(widths, device, seed=6030)

    num_blocks = 8
    pad_bytes = 4096  # simulates hybrid/MRV2 inter-slot page padding (stride(0) > size(1))
    backing = torch.full((num_blocks, lay.page_bytes + pad_bytes), 0xA5, dtype=torch.uint8, device=device)
    strided_pages = backing[:, : lay.page_bytes]
    assert strided_pages.stride(0) == lay.page_bytes + pad_bytes
    assert strided_pages.stride(1) == 1
    contig_pages = torch.zeros((num_blocks, lay.page_bytes), dtype=torch.uint8, device=device)

    slots = torch.tensor([1, 4, 6], dtype=torch.int32, device=device)
    dense_init = torch.randn((3, 12, 128, 128), dtype=torch.float32, device=device) * 0.3
    stepquant_encode_state(dense_init, strided_pages, slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    stepquant_encode_state(dense_init, contig_pages, slots, hb, hco, hro, hcol, imp, use_ascendc=True)
    torch.npu.synchronize()

    assert torch.equal(strided_pages[slots], contig_pages[slots])
    assert (backing[:, lay.page_bytes :] == 0xA5).all(), "Encode corrupted inter-slot MRV2 padding!"

    has_init = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    dec_s = stepquant_decode_state(strided_pages, slots, has_init, hb, hco, hro, hcol, use_ascendc=True)
    dec_c = stepquant_decode_state(contig_pages, slots, has_init, hb, hco, hro, hcol, use_ascendc=True)
    torch.npu.synchronize()
    assert torch.equal(dec_s, dec_c)

    q = torch.randn(3, 4, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(3, 4, 128, dtype=torch.bfloat16, device=device)
    v = torch.randn(3, 12, 128, dtype=torch.bfloat16, device=device)
    a_raw = torch.randn(3, 12, dtype=torch.bfloat16, device=device)
    b_raw = torch.randn(3, 12, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(12, dtype=torch.float32, device=device) - 1.0
    dt_bias = torch.randn(12, dtype=torch.float32, device=device) * 0.5
    seq_lens = torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=device)
    scale = 128**-0.5

    out_s = stepquant_recurrent_gdn(
        q, k, v, a_raw, b_raw, strided_pages, seq_lens, slots,
        hb, hco, hro, hcol, imp, scale, use_ascendc=True, use_qk_l2norm=True,
        a_log=a_log, dt_bias=dt_bias,
    )
    out_c = stepquant_recurrent_gdn(
        q, k, v, a_raw, b_raw, contig_pages, seq_lens, slots,
        hb, hco, hro, hcol, imp, scale, use_ascendc=True, use_qk_l2norm=True,
        a_log=a_log, dt_bias=dt_bias,
    )
    torch.npu.synchronize()
    assert torch.equal(out_s, out_c)
    assert torch.equal(strided_pages[slots], contig_pages[slots])
    assert (backing[:, lay.page_bytes :] == 0xA5).all(), "Recurrent GDN corrupted inter-slot MRV2 padding!"
