# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Integration tests for config resolution, plan I/O, and hybrid block alignment math."""

import math
from types import SimpleNamespace

import torch

from stepquant_ascend.calibration import build_fallback_uniform_plans, load_plan_artifact, save_plan_artifact
from stepquant_ascend.config import StepQuantAscendConfig
from stepquant_ascend.layout import compute_global_max_page_bytes


def test_plan_roundtrip_and_auto_discovery(tmp_path):
    plans = build_fallback_uniform_plans([0, 1, 2, 4], num_v_heads=48, head_k_dim=128, nominal_bits=6)
    plans_by_name = {f"model.layers.{i}.linear_attn": p for i, p in plans.items()}
    plan_file = tmp_path / "stepquant_plan.pt"
    save_plan_artifact(plan_file, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})

    cfg = StepQuantAscendConfig(enabled=True, plan_path=None)
    resolved = cfg.resolve_plan_path(str(tmp_path))
    assert resolved == str(plan_file)

    loaded, settings = load_plan_artifact(resolved)
    assert sorted(loaded.keys()) == [0, 1, 2, 4]
    assert settings["nominal_bits"] == 6
    assert torch.equal(loaded[0].bits, plans[0].bits)


def test_qwen38_tp4_hybrid_block_alignment_shrinks_block_size():
    # Qwen3.8-27B @ TP=4 parameters
    # 48 GDN layers, 48 V-heads -> 12 local V-heads per rank, K=V=128
    # Full attention: 1 KV head/rank, head_dim=256, BF16 -> attn_token_page_size = 1024 B
    gdn_layers = [i for i in range(64) if i % 4 != 3]
    assert len(gdn_layers) == 48

    plans = build_fallback_uniform_plans(gdn_layers, num_v_heads=48, head_k_dim=128, nominal_bits=6)
    # Upgrade 32 heads to FP16 pivots across layers
    for i in range(32):
        l_idx = gdn_layers[i % 48]
        plans[l_idx].bits[i % 48, :] = 16

    max_ssm_page_bytes, stats = compute_global_max_page_bytes(plans, tp_size=4, head_v_dim=128)
    kernel_block_size = 128
    attn_token_page_size = 1024
    conv_block_page_size = 15360

    attn_block_size = kernel_block_size * math.ceil(max_ssm_page_bytes / (kernel_block_size * attn_token_page_size))
    attn_page_size = attn_block_size * attn_token_page_size
    mamba_page_size_padded = attn_page_size + conv_block_page_size

    # Compare with FP32 baseline (attn_block_size=1536, mamba_page_size_padded=1,588,224 B)
    assert attn_page_size >= max_ssm_page_bytes
    assert attn_block_size <= 384
    assert mamba_page_size_padded < 420_000
    assert stats["compact_compression_ratio"] > 4.9
