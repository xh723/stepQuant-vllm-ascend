# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Integration tests for config resolution, subprocess env mirroring, hook ordering,
TP-shard rebalancing (block_size 768->384), and hybrid/disjoint block alignment."""

import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from stepquant_ascend import config as config_mod
from stepquant_ascend import mamba_config_patch, plugin
from stepquant_ascend.allocation import allocate_gdn_with_pivots, rebalance_plan_shards, shard_page_bytes
from stepquant_ascend.calibration import build_fallback_uniform_plans, load_plan_artifact, save_plan_artifact
from stepquant_ascend.config import StepQuantAscendConfig, get_config, mirror_env_to_vllm_whitelist
from stepquant_ascend.layout import compute_global_max_page_bytes
from stepquant_ascend.mamba_config_patch import (
    _reset_runtime_context_cache,
    compute_hybrid_aligned_ssm_budget,
    ensure_runtime_context,
)


def _clear_stepquant_env(monkeypatch):
    for key in list(os.environ.keys()):
        if "STEPQUANT" in key:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_mod, "_CACHED_CONFIG", None)


def test_plan_roundtrip_and_auto_discovery(tmp_path):
    plans = build_fallback_uniform_plans([0, 1, 2, 4], num_v_heads=48, head_k_dim=128, nominal_bits=6)
    plans_by_name = {f"model.layers.{i}.linear_attn": p for i, p in plans.items()}
    plan_file = tmp_path / "stepquant_plan.pt"
    save_plan_artifact(plan_file, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})

    cfg = StepQuantAscendConfig(enabled=True, plan_path=None)
    resolved = cfg.resolve_plan_path(str(tmp_path))
    assert resolved == str(plan_file.resolve())

    loaded, settings = load_plan_artifact(resolved)
    assert sorted(loaded.keys()) == [0, 1, 2, 4]
    assert settings["nominal_bits"] == 6
    assert torch.equal(loaded[0].bits, plans[0].bits)


def test_custom_plan_paths_env_mirroring_uses_ascend_prefix_no_vllm_warning(tmp_path, monkeypatch):
    _clear_stepquant_env(monkeypatch)

    model_dir = tmp_path / "model"
    custom_dir = tmp_path / "custom_plans"
    model_dir.mkdir()
    custom_dir.mkdir()

    plans = build_fallback_uniform_plans([0, 1], num_v_heads=48, head_k_dim=128, nominal_bits=6)
    plans_by_name = {f"model.layers.{i}.linear_attn": p for i, p in plans.items()}
    model_plan = model_dir / "stepquant_plan.pt"
    custom_file = custom_dir / "qwen38_custom_6bit.pt"
    dir_plan = custom_dir / "stepquant_plan.pt"
    save_plan_artifact(model_plan, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})
    save_plan_artifact(custom_file, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})
    save_plan_artifact(dir_plan, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})

    # 1. Legacy STEPQUANT_PLAN mirrors into ASCEND_STEPQUANT_PLAN (NOT VLLM_* to avoid vllm.envs warning)
    monkeypatch.setenv("STEPQUANT_PLAN", str(custom_file))
    monkeypatch.setenv("STEPQUANT_ASCEND_ENABLE", "1")
    mirrored = mirror_env_to_vllm_whitelist()
    assert os.environ["ASCEND_STEPQUANT_PLAN"] == str(custom_file.resolve())
    assert os.environ["ASCEND_STEPQUANT_ENABLE"] == "1"
    assert "VLLM_ASCEND_STEPQUANT_PLAN" not in os.environ
    assert "ASCEND_STEPQUANT_PLAN" in mirrored

    # Even if vLLM strips STEPQUANT_* in a subprocess, ASCEND_STEPQUANT_* survives!
    monkeypatch.delenv("STEPQUANT_PLAN")
    monkeypatch.delenv("STEPQUANT_ASCEND_ENABLE")
    cfg = get_config(refresh=True)
    assert cfg.enabled is True
    assert cfg.resolve_plan_path(str(model_dir)) == str(custom_file.resolve())

    # 2. Custom directory path resolves DEFAULT_PLAN_FILENAMES inside that directory
    monkeypatch.setenv("ASCEND_STEPQUANT_PLAN", str(custom_dir))
    cfg_dir = get_config(refresh=True)
    assert cfg_dir.resolve_plan_path(str(model_dir)) == str(dir_plan.resolve())

    # 3. additional_config["stepquant_plan"] takes highest priority over env var and model_dir
    resolved_add = cfg_dir.resolve_plan_path(
        str(model_dir),
        additional_config={"stepquant_plan": str(custom_file)},
    )
    assert resolved_add == str(custom_file.resolve())

    # 4. Missing custom path raises clear FileNotFoundError instead of silent fallback
    with pytest.raises(FileNotFoundError):
        cfg_dir.resolve_plan_path(
            str(model_dir),
            additional_config={"stepquant_plan": str(tmp_path / "does_not_exist.pt")},
        )

    # 5. Legacy STEPQUANT_ASCEND_ENABLE=0 mirrors to ASCEND_STEPQUANT_ENABLE=0
    _clear_stepquant_env(monkeypatch)
    monkeypatch.setenv("STEPQUANT_ASCEND_ENABLE", "0")
    mirror_env_to_vllm_whitelist()
    monkeypatch.delenv("STEPQUANT_ASCEND_ENABLE")
    assert get_config(refresh=True).enabled is False
    monkeypatch.setattr(config_mod, "_CACHED_CONFIG", None)


def test_ensure_runtime_context_propagates_custom_plan_via_additional_config_ipc(tmp_path, monkeypatch):
    """Verify EngineCore resolves custom plan and persists aligned stride via additional_config IPC."""
    _clear_stepquant_env(monkeypatch)
    _reset_runtime_context_cache()

    model_dir = tmp_path / "empty_model_dir"
    plan_dir = tmp_path / "external_plan_dir"
    model_dir.mkdir()
    plan_dir.mkdir()

    gdn_layers = [0, 1, 2]
    plans = build_fallback_uniform_plans(gdn_layers, num_v_heads=48, head_k_dim=128, nominal_bits=6)
    plans_by_name = {f"model.layers.{i}.linear_attn": p for i, p in plans.items()}
    custom_plan = plan_dir / "my_custom_plan.pt"
    save_plan_artifact(custom_plan, plans_by_name, {"nominal_bits": 6, "value_group_size": 32})

    class FakeModelConfig:
        model = str(model_dir)
        dtype = torch.bfloat16
        use_mla = False
        hf_text_config = SimpleNamespace(
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )

        def get_num_kv_heads(self, parallel_config):
            return 1

        def get_head_size(self):
            return 256

    shared_additional: dict = {"stepquant_plan": str(custom_plan)}
    fake_vllm_config = SimpleNamespace(
        model_config=FakeModelConfig(),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        additional_config=shared_additional,
    )

    # EngineCore resolves custom plan & writes _stepquant_resolved into additional_config
    ctx_engine = ensure_runtime_context(fake_vllm_config)
    assert ctx_engine is not None
    assert ctx_engine.plan_path == str(custom_plan.resolve())
    assert "_stepquant_resolved" in shared_additional
    assert shared_additional["_stepquant_resolved"]["plan_path"] == str(custom_plan.resolve())
    assert ctx_engine.aligned_block_size == 384
    assert ctx_engine.max_ssm_page_bytes == 384 * 512

    # Simulated Worker subprocess: env vars stripped, only IPC-transferred additional_config remains
    _clear_stepquant_env(monkeypatch)
    _reset_runtime_context_cache()
    worker_vllm_config = SimpleNamespace(
        model_config=FakeModelConfig(),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=384),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        additional_config={"_stepquant_resolved": dict(shared_additional["_stepquant_resolved"])},
    )
    ctx_worker = ensure_runtime_context(worker_vllm_config)
    assert ctx_worker is not None
    assert ctx_worker.plan_path == str(custom_plan.resolve())
    assert ctx_worker.max_ssm_page_bytes == ctx_engine.max_ssm_page_bytes
    _reset_runtime_context_cache()


def test_adapt_patch_hook_survives_patch_mamba_config_overwrite(monkeypatch):
    """Verify plugin hooks vllm_ascend.utils.adapt_patch and defeats patch_mamba_config overwrite."""
    _clear_stepquant_env(monkeypatch)
    monkeypatch.setenv("ASCEND_STEPQUANT_ENABLE", "1")
    monkeypatch.setattr(mamba_config_patch, "_ORIG_VERIFY_AND_UPDATE", None)
    get_config(refresh=True)

    class FakeHybridConfig:
        @classmethod
        def verify_and_update_config(cls, vllm_config):
            return "vllm_base"

    @classmethod
    def fake_ascend_verify(cls, vllm_config):
        return "vllm_ascend_native_1536"

    fake_vllm = types.ModuleType("vllm")
    fake_vllm_me = types.ModuleType("vllm.model_executor")
    fake_vllm_models = types.ModuleType("vllm.model_executor.models")
    fake_vllm_cfg_mod = types.ModuleType("vllm.model_executor.models.config")
    fake_vllm_cfg_mod.HybridAttentionMambaModelConfig = FakeHybridConfig
    fake_vllm.model_executor = fake_vllm_me
    fake_vllm_me.models = fake_vllm_models
    fake_vllm_models.config = fake_vllm_cfg_mod

    fake_patch_mamba_mod = types.ModuleType("vllm_ascend.patch.platform.patch_mamba_config")
    fake_patch_mamba_mod.verify_and_update_config = fake_ascend_verify

    fake_utils_mod = types.ModuleType("vllm_ascend.utils")

    def fake_orig_adapt_patch(is_global_patch: bool = False):
        if is_global_patch:
            FakeHybridConfig.verify_and_update_config = fake_ascend_verify
            monkeypatch.setitem(
                sys.modules,
                "vllm_ascend.patch.platform.patch_mamba_config",
                fake_patch_mamba_mod,
            )

    fake_utils_mod.adapt_patch = fake_orig_adapt_patch

    fake_va_pkg = types.ModuleType("vllm_ascend")
    fake_va_pkg.utils = fake_utils_mod

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", fake_vllm_me)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", fake_vllm_models)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.config", fake_vllm_cfg_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend", fake_va_pkg)
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", fake_utils_mod)
    monkeypatch.delitem(sys.modules, "vllm_ascend.patch.platform.patch_mamba_config", raising=False)

    assert plugin._install_adapt_patch_hook() is True
    assert getattr(fake_utils_mod.adapt_patch, "_stepquant_wrapped", False) is True

    fake_utils_mod.adapt_patch(is_global_patch=True)

    assert (
        FakeHybridConfig.__dict__["verify_and_update_config"]
        is mamba_config_patch._stepquant_verify_and_update_config
    )
    assert (
        fake_patch_mamba_mod.verify_and_update_config
        is mamba_config_patch._stepquant_verify_and_update_config
    )
    assert mamba_config_patch._ORIG_VERIFY_AND_UPDATE is fake_ascend_verify


def test_shard_capped_dp_and_plan_rebalance_shrink_block_size_768_to_384():
    """Simulate extreme pivot clustering (block_size=768) and verify both DP cap & rebalance -> 384."""
    gdn_layers = [i for i in range(64) if i % 4 != 3]  # 48 GDN layers
    num_heads = 48
    tp_size = 4
    local_heads = num_heads // tp_size  # 12
    total_units = len(gdn_layers) * num_heads  # 2304

    # 1. Pathological cost matrix where Layer 0 Rank 0 (units 0..11) has 10x higher risk
    torch.manual_seed(7)
    base_risk = torch.rand(total_units, dtype=torch.float64) * 0.5 + 0.1
    base_risk[:12] *= 100.0  # Force all top pivots into Layer 0 Rank 0!
    cost = torch.stack([base_risk * 16.0, base_risk * 4.0, base_risk * 1.0], dim=-1)

    # Unconstrained DP -> Layer 0 Rank 0 gets flooded with pivots -> block_size = 768!
    uncon_assign, _ = allocate_gdn_with_pivots(cost, [4, 6, 8], nominal_bits=6, num_pivots=32)
    uncon_max = max(
        shard_page_bytes(uncon_assign[s * local_heads : (s + 1) * local_heads].tolist())
        for s in range(total_units // local_heads)
    )
    bs_uncon, _ = compute_hybrid_aligned_ssm_budget(uncon_max, attn_single_token_k_page_size=512)
    assert bs_uncon >= 768

    # Shard-capped DP targeting block_size=384 (<= 196,608 B per shard)
    target_bytes = 384 * 512  # 196,608 B
    capped_assign, meta = allocate_gdn_with_pivots(
        cost,
        [4, 6, 8],
        nominal_bits=6,
        num_pivots=32,
        tp_size=tp_size,
        heads_per_layer=num_heads,
        max_shard_bytes=target_bytes,
    )
    assert meta["actual_max_shard_bytes"] <= target_bytes
    bs_capped, aligned_capped = compute_hybrid_aligned_ssm_budget(
        meta["actual_max_shard_bytes"], attn_single_token_k_page_size=512
    )
    assert bs_capped == 384
    assert aligned_capped == 384 * 512
    assert int((capped_assign == 16).sum().item()) == 32  # All 32 pivots preserved across non-crowded shards!

    # 2. Rebalance an already-calibrated .pt plan with 10 pivots jammed onto Layer 0 Rank 0
    plans = build_fallback_uniform_plans(gdn_layers, num_v_heads=48, head_k_dim=128, nominal_bits=6)
    for l_idx in gdn_layers:
        plans[l_idx].impact = torch.exp(torch.randn(48, 128) * 0.25)
    plans[0].bits[:10, :] = 16  # 10 pivots on rank 0 -> > 345 KiB -> block_size = 768!
    plans[0].bits[10:12, :] = 8
    plans[1].bits[0:4, :] = 8

    before_max, _ = compute_global_max_page_bytes(plans, tp_size=4)
    bs_before, _ = compute_hybrid_aligned_ssm_budget(before_max, attn_single_token_k_page_size=512)
    assert bs_before == 768

    rebalanced, rep = rebalance_plan_shards(plans, tp_size=4, max_shard_bytes=target_bytes)
    after_max, stats_after = compute_global_max_page_bytes(rebalanced, tp_size=4)
    bs_after, aligned_after = compute_hybrid_aligned_ssm_budget(after_max, attn_single_token_k_page_size=512)
    assert after_max <= target_bytes
    assert bs_after == 384
    assert aligned_after == 384 * 512
    assert rep["shards_rebalanced"] == 1  # Only the 1 overloaded shard was touched!
    assert rep["rehomed_pivots"] == rep["displaced_pivots"]  # Displaced pivots re-homed elsewhere!
    assert stats_after["compact_compression_ratio"] > 4.9


def test_qwen38_tp4_hybrid_block_alignment_preserves_shared_k_page_invariant():
    gdn_layers = [i for i in range(64) if i % 4 != 3]
    assert len(gdn_layers) == 48

    plans = build_fallback_uniform_plans(gdn_layers, num_v_heads=48, head_k_dim=128, nominal_bits=6)
    for i in range(32):
        l_idx = gdn_layers[i % 48]
        plans[l_idx].bits[i % 48, :] = 16

    raw_max_ssm_page_bytes, stats = compute_global_max_page_bytes(plans, tp_size=4, head_v_dim=128)
    attn_single_token_k_page_size = 512
    attn_token_page_size = 1024
    conv_block_page_size = 15360

    attn_block_size, aligned_ssm_page_bytes = compute_hybrid_aligned_ssm_budget(
        raw_max_ssm_page_bytes=raw_max_ssm_page_bytes,
        attn_single_token_k_page_size=attn_single_token_k_page_size,
    )
    attn_page_size = attn_block_size * attn_token_page_size
    mamba_page_size_padded = attn_page_size + conv_block_page_size

    assert aligned_ssm_page_bytes == attn_block_size * attn_single_token_k_page_size
    assert aligned_ssm_page_bytes >= raw_max_ssm_page_bytes
    assert aligned_ssm_page_bytes % 256 == 0
    assert attn_page_size >= aligned_ssm_page_bytes

    assert attn_block_size <= 512
    assert mamba_page_size_padded < 600_000
    assert stats["compact_compression_ratio"] > 4.9


def test_vllm_ascend_030_version_decoupling_compat(monkeypatch):
    """Verify plugin, compat ops, and GDN subclass hooking work on a mock vllm-ascend 0.30.0.

    Simulates breaking changes between 0.23.0 and 0.30.0:
      - ``vllm_ascend.utils.adapt_patch`` & ``DeviceOperator`` removed;
      - ``vllm_ascend.ops.gdn`` renamed/moved to a lazily defined subclass;
      - ``chunk_gated_delta_rule`` drops the 0.23.0-specific ``prebuilt_meta`` parameter;
      - Flattened ``GDNAttentionMetadata`` without nested ``causal_conv1d`` wrappers;
      - New upstream ``HybridAttentionMambaModelConfig.verify_and_update_config`` delegated natively.
    """
    from stepquant_ascend import compat, gdn_patch
    from stepquant_ascend.ops import ref_fused_gdn_gating

    _clear_stepquant_env(monkeypatch)
    compat.reset_compat_caches()
    monkeypatch.setenv("ASCEND_STEPQUANT_ENABLE", "1")
    get_config(refresh=True)

    # 1. Mock minimal vLLM 0.30+ hierarchy with NO vllm_ascend.utils.adapt_patch / DeviceOperator
    fake_vllm = types.ModuleType("vllm")
    fake_me = types.ModuleType("vllm.model_executor")
    fake_layers = types.ModuleType("vllm.model_executor.layers")
    fake_mamba = types.ModuleType("vllm.model_executor.layers.mamba")
    fake_gdn_pkg = types.ModuleType("vllm.model_executor.layers.mamba.gdn")
    fake_gdn_base = types.ModuleType("vllm.model_executor.layers.mamba.gdn.base")
    fake_fla_ops = types.ModuleType("vllm.model_executor.layers.fla.ops")
    fake_fla_chunk = types.ModuleType("vllm.model_executor.layers.fla.ops.chunk")

    class FakeBaseGDN:
        def get_state_shape(self):
            return ((15360 // 2,), (12, 128, 128))

        def get_state_dtype(self):
            return (torch.bfloat16, torch.float32)

        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            return "orig"

    # Signature WITHOUT `prebuilt_meta` (simulating 0.30.0 removing 0.23.0 prebuilt_meta arg)
    chunk_calls = []

    def fake_chunk_v030(q, k, v, g, beta, initial_state, output_final_state=True, cu_seqlens=None):
        chunk_calls.append({"q": q.shape, "cu_seqlens": cu_seqlens})
        return torch.zeros_like(v), initial_state

    fake_gdn_base.GatedDeltaNetAttention = FakeBaseGDN
    fake_fla_chunk.chunk_gated_delta_rule = fake_chunk_v030

    for name, mod in (
        ("vllm", fake_vllm),
        ("vllm.model_executor", fake_me),
        ("vllm.model_executor.layers", fake_layers),
        ("vllm.model_executor.layers.mamba", fake_mamba),
        ("vllm.model_executor.layers.mamba.gdn", fake_gdn_pkg),
        ("vllm.model_executor.layers.mamba.gdn.base", fake_gdn_base),
        ("vllm.model_executor.layers.fla.ops", fake_fla_ops),
        ("vllm.model_executor.layers.fla.ops.chunk", fake_fla_chunk),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # Ensure 0.23.0 modules are absent
    for absent in (
        "vllm_ascend.utils",
        "vllm_ascend.ops.gdn",
        "vllm_ascend.device.device_op",
        "vllm_ascend.ops.triton.fla.chunk",
    ):
        monkeypatch.setitem(sys.modules, absent, None)  # blocks import

    # 2. Install worker patch -> attaches __init_subclass__ on FakeBaseGDN
    patched = gdn_patch.install_gdn_worker_patch()
    assert any("FakeBaseGDN" in p for p in patched)

    # 3. Dynamically define a brand-new 0.30.0 subclass AFTER install_gdn_worker_patch()!
    class AscendGDNV030(FakeBaseGDN):
        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            return "v030_native"

    assert getattr(AscendGDNV030, "_stepquant_patched", False) is True
    assert getattr(AscendGDNV030._forward_core, "_is_stepquant_wrapper", False) is True

    # 4. chunk_gated_delta_rule compat filters out unsupported `prebuilt_meta` kwarg cleanly
    q = torch.randn(1, 8, 4, 128)
    k = torch.randn(1, 8, 4, 128)
    v = torch.randn(1, 8, 12, 128)
    g = -torch.rand(1, 8, 12)
    beta = torch.rand(1, 8, 12)
    init_s = torch.zeros(1, 12, 128, 128)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    out, final_s = compat.run_chunk_gated_delta_rule_compat(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=init_s, cu_seqlens=cu, prebuilt_meta="ignored_in_030"
    )
    assert len(chunk_calls) == 1 and out.shape == v.shape and final_s is init_s

    # 5. Gating compat falls back cleanly to exact PyTorch FP32 math without DeviceOperator
    a_log = torch.randn(12, dtype=torch.float32)
    dt_bias = torch.randn(12, dtype=torch.float32)
    a_t = torch.randn(8, 12, dtype=torch.bfloat16)
    b_t = torch.randn(8, 12, dtype=torch.bfloat16)
    g_c, beta_c = compat.fused_gdn_gating_compat(a_log, a_t, b_t, dt_bias)
    g_ref, beta_ref = ref_fused_gdn_gating(a_t, b_t, a_log, dt_bias)
    assert torch.allclose(g_c.squeeze(0), g_ref, atol=1e-6)
    assert torch.allclose(beta_c.squeeze(0).float(), beta_ref, atol=1e-2)

    # 6. Flattened 0.30.0 metadata accessors work without nested causal_conv1d objects
    flat_meta = SimpleNamespace(
        num_decodes=4,
        non_spec_query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
    )
    qsl, cidx = compat.get_decode_conv1d_meta(flat_meta)
    asl = compat.get_actual_seq_lengths(flat_meta, is_spec=False)
    assert torch.equal(qsl, flat_meta.non_spec_query_start_loc)
    assert torch.equal(cidx, flat_meta.non_spec_state_indices_tensor)
    assert asl.tolist() == [0, 1, 1, 1, 1]

    compat.reset_compat_caches()


def test_out_proj_pre_hook_stages_and_flushes_after_norm_under_inference_mode():
    """Verify Dynamo-safe flush_staged_writeback custom op fires AFTER norm and BEFORE out_proj."""
    from stepquant_ascend import gdn_patch

    order: list[str] = []

    class FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = torch.nn.Linear(16, 16, bias=False)

        def forward(self, x):
            order.append("readout_stage")
            # Simulate self.norm (AIV) running BEFORE out_proj
            y = x * 2.0
            order.append("norm_done")
            return self.out_proj(y)

    layer = FakeLayer()
    assert gdn_patch._attach_out_proj_wb_hook(layer) is True
    # Idempotent re-attach
    assert gdn_patch._attach_out_proj_wb_hook(layer) is True

    orig_impl = gdn_patch._flush_staged_writeback_impl

    def spy_flush(t):
        order.append("flush_wb_before_out_proj")
        return orig_impl(t)

    gdn_patch._flush_staged_writeback_impl = spy_flush
    try:
        with torch.inference_mode():
            out = layer(torch.randn(4, 16))
        assert out.shape == (4, 16)
        assert order == ["readout_stage", "norm_done", "flush_wb_before_out_proj"]
    finally:
        gdn_patch._flush_staged_writeback_impl = orig_impl


def test_default_runtime_config_uses_single_stream_fused_gating(monkeypatch):
    """Default config uses single-stream fused + fused gating (async_writeback opt-in)."""
    _clear_stepquant_env(monkeypatch)
    cfg = get_config(refresh=True)
    assert cfg.enabled is True
    assert cfg.use_ascendc is True
    assert cfg.fused_gating is True
    assert cfg.async_writeback is False
    assert cfg.nominal_bits == 6
    assert cfg.wb_cores == 0
