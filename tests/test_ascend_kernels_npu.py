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
    load_ascendc_extension,
    ref_decode_state,
    ref_encode_state,
    ref_recurrent_gdn,
    stepquant_decode_state,
    stepquant_encode_state,
    stepquant_recurrent_gdn,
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
    # Different reduction orders (WholeReduceSum vs tree sum) can move an occasional
    # entry near a half-integer midpoint across a quantization boundary without
    # affecting reconstruction quality.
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
        mismatch_rate = ((dn - dr).abs() > 1e-4).float().mean().item()

        assert disc_mse < 0.01 * ref_mse + 1e-10, (
            f"bits={b_val}: disc_mse={disc_mse:.3e} >= 0.01 * ref_mse={ref_mse:.3e}"
        )
        assert fit_disc_mse < 0.01 * ref_mse + 1e-10, (
            f"bits={b_val}: fit_disc_mse={fit_disc_mse:.3e} >= 0.01 * ref_mse={ref_mse:.3e}"
        )
        assert npu_mse < 1.02 * ref_mse + 1e-10, (
            f"bits={b_val}: npu_mse={npu_mse:.3e} >= 1.02 * ref_mse={ref_mse:.3e}"
        )
        assert mismatch_rate < 1e-3, f"bits={b_val}: code mismatch rate {mismatch_rate:.4%} too high"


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
