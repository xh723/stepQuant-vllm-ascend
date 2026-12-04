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

    assert (dec_npu - dec_ref).abs().max().item() < 1e-3
    assert (dec_npu - fit_recon).abs().max().item() < 1e-3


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

    # Warmup outside graph
    pages_copy = pages_npu.clone()
    _ = stepquant_recurrent_gdn(
        q, k, v, g, beta, pages_copy, seq_lens, state_idx, hb, hco, hro, hcol, imp, scale, use_ascendc=True
    )
    torch.npu.synchronize()

    # Capture ACLGraph
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph = stepquant_recurrent_gdn(
            q, k, v, g, beta, pages_npu, seq_lens, state_idx, hb, hco, hro, hcol, imp, scale, use_ascendc=True
        )
    graph.replay()
    torch.npu.synchronize()

    # Reference 2 steps (1 capture + 1 replay)
    for _ in range(2):
        out_ref = ref_recurrent_gdn(q, k, v, g, beta, pages_ref, seq_lens, state_idx, None, layout, scale)

    assert (out_graph[:12].float() - out_ref[:12].float()).abs().max().item() < 5e-2
    assert torch.equal(out_graph[12:], torch.zeros_like(out_graph[12:]))
