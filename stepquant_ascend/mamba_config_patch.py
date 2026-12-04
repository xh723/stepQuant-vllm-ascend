# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Platform-level Mamba/Hybrid KV cache config patch for STEPQuant on vLLM-Ascend 0.23.0."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch

from .calibration import build_fallback_uniform_plans, load_plan_artifact
from .config import get_config
from .core import QuantizationPlan
from .layout import compute_global_max_page_bytes

logger = logging.getLogger(__name__)


@dataclass
class StepQuantRuntimeContext:
    """Shared resolved STEPQuant metadata for the current vLLM engine / worker process."""

    model_path: str
    plan_path: str | None
    layer_plans: dict[int, QuantizationPlan]
    max_ssm_page_bytes: int
    value_group_size: int
    tp_size: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    stats: dict[str, float]


_ACTIVE_CONTEXT: StepQuantRuntimeContext | None = None
_CONTEXT_BY_MODEL: dict[str, StepQuantRuntimeContext] = {}
_ORIG_VERIFY_AND_UPDATE: Any = None
_PATCHED_MODEL_CLASSES: set[type] = set()


def get_active_context() -> StepQuantRuntimeContext | None:
    return _ACTIVE_CONTEXT


def _extract_gdn_model_dims(vllm_config: Any) -> tuple[list[int], int, int, int] | None:
    """Detect whether vllm_config is a Gated DeltaNet model with K=V=128.

    Returns (gdn_layer_indices, num_v_heads, head_k_dim, head_v_dim) or None.
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    if hf_cfg is None:
        return None

    layer_types = getattr(hf_cfg, "layer_types", None)
    if not layer_types or "linear_attention" not in layer_types:
        return None

    gdn_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    num_v_heads = int(
        getattr(hf_cfg, "linear_num_value_heads", None)
        or getattr(hf_cfg, "num_v_heads", None)
        or getattr(hf_cfg, "linear_num_heads", 0)
    )
    head_k_dim = int(
        getattr(hf_cfg, "linear_key_head_dim", None)
        or getattr(hf_cfg, "head_k_dim", 128)
    )
    head_v_dim = int(
        getattr(hf_cfg, "linear_value_head_dim", None)
        or getattr(hf_cfg, "head_v_dim", 128)
    )
    if num_v_heads <= 0 or head_k_dim != 128 or head_v_dim != 128:
        logger.warning(
            "[stepquant-ascend] Skipping STEPQuant for unsupported GDN dims "
            "(num_v_heads=%d, K=%d, V=%d; Ascend C kernels require K=V=128).",
            num_v_heads,
            head_k_dim,
            head_v_dim,
        )
        return None
    return gdn_indices, num_v_heads, head_k_dim, head_v_dim


def ensure_runtime_context(vllm_config: Any) -> StepQuantRuntimeContext | None:
    """Resolve (or fetch cached) StepQuantRuntimeContext for vllm_config."""
    global _ACTIVE_CONTEXT
    cfg = get_config()
    if not cfg.enabled:
        return None

    dims = _extract_gdn_model_dims(vllm_config)
    if dims is None:
        return None
    gdn_indices, num_v_heads, head_k_dim, head_v_dim = dims

    model_path = str(getattr(vllm_config.model_config, "model", ""))
    tp_size = int(getattr(vllm_config.parallel_config, "tensor_parallel_size", 1))
    cache_key = f"{model_path}::tp={tp_size}"
    if cache_key in _CONTEXT_BY_MODEL:
        _ACTIVE_CONTEXT = _CONTEXT_BY_MODEL[cache_key]
        return _ACTIVE_CONTEXT

    plan_path = cfg.resolve_plan_path(model_path)
    if plan_path is not None:
        layer_plans, settings = load_plan_artifact(plan_path)
        value_group_size = int(settings.get("value_group_size", cfg.value_group_size))
        missing = [idx for idx in gdn_indices if idx not in layer_plans]
        if missing:
            raise ValueError(
                f"[stepquant-ascend] Plan {plan_path} is missing GDN layers: {missing[:8]}..."
            )
        logger.info(
            "[stepquant-ascend] Loaded calibrated STEPQuant plan from %s (%d GDN layers, bits=%s).",
            plan_path,
            len(gdn_indices),
            settings.get("nominal_bits", "custom"),
        )
    else:
        if cfg.strict_plan:
            raise FileNotFoundError(
                "[stepquant-ascend] STEPQUANT_STRICT_PLAN=1 but no calibration plan found. "
                "Run `stepquant-ascend calibrate` or set STEPQUANT_PLAN=/path/to/plan.pt."
            )
        value_group_size = cfg.value_group_size
        layer_plans = build_fallback_uniform_plans(
            layer_indices=gdn_indices,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            nominal_bits=cfg.nominal_bits,
            value_group_size=value_group_size,
        )
        logger.warning(
            "[stepquant-ascend] No calibrated plan found in %s or STEPQUANT_PLAN; "
            "using uniform %d-bit spatial-only STEPQuant fallback. "
            "For lossless paper accuracy, run `stepquant-ascend calibrate --model %s --output %s/stepquant_plan.pt`.",
            model_path,
            cfg.nominal_bits,
            model_path,
            model_path,
        )

    max_page_bytes, stats = compute_global_max_page_bytes(
        layer_plans=layer_plans,
        tp_size=tp_size,
        head_v_dim=head_v_dim,
    )
    logger.info(
        "[stepquant-ascend] Page budget (TP=%d): avg=%.1f KiB, max_aligned=%.1f KiB "
        "vs FP32=%.1f KiB (compact %.2fx, padded %.2fx compression).",
        tp_size,
        stats["avg_page_bytes"] / 1024.0,
        stats["max_page_bytes"] / 1024.0,
        stats["dense_fp32_page_bytes"] / 1024.0,
        stats["compact_compression_ratio"],
        stats["padded_compression_ratio"],
    )

    ctx = StepQuantRuntimeContext(
        model_path=model_path,
        plan_path=plan_path,
        layer_plans=layer_plans,
        max_ssm_page_bytes=max_page_bytes,
        value_group_size=value_group_size,
        tp_size=tp_size,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        stats=stats,
    )
    _CONTEXT_BY_MODEL[cache_key] = ctx
    _ACTIVE_CONTEXT = ctx
    return ctx


def _patch_model_cls_mamba_state_hooks(model_cls: type) -> None:
    """Wrap model_cls.get_mamba_state_{shape,dtype}_from_config for compressed uint8 SSM pages."""
    if model_cls in _PATCHED_MODEL_CLASSES:
        return
    if not hasattr(model_cls, "get_mamba_state_shape_from_config"):
        return

    orig_shape_fn = model_cls.get_mamba_state_shape_from_config
    orig_dtype_fn = getattr(model_cls, "get_mamba_state_dtype_from_config", None)

    def _stepquant_get_mamba_state_shape_from_config(vllm_config: Any):
        shapes = orig_shape_fn(vllm_config)
        ctx = ensure_runtime_context(vllm_config)
        if ctx is None or len(shapes) < 2:
            return shapes
        # Index 0 is conv_state; index 1 is ssm_state -> flat uint8 packed page
        return (shapes[0], (ctx.max_ssm_page_bytes,), *shapes[2:])

    model_cls.get_mamba_state_shape_from_config = staticmethod(_stepquant_get_mamba_state_shape_from_config)

    if orig_dtype_fn is not None:

        def _stepquant_get_mamba_state_dtype_from_config(vllm_config: Any):
            dtypes = orig_dtype_fn(vllm_config)
            ctx = ensure_runtime_context(vllm_config)
            if ctx is None or len(dtypes) < 2:
                return dtypes
            return (dtypes[0], torch.uint8, *dtypes[2:])

        model_cls.get_mamba_state_dtype_from_config = staticmethod(_stepquant_get_mamba_state_dtype_from_config)

    _PATCHED_MODEL_CLASSES.add(model_cls)


def _using_kv_store(vllm_config: Any) -> bool:
    if not getattr(vllm_config, "kv_transfer_config", None):
        return False
    conn = vllm_config.kv_transfer_config.kv_connector
    if conn == "AscendStoreConnector":
        return True
    if conn == "MultiConnector":
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        return any(c.get("kv_connector") == "AscendStoreConnector" for c in extra.get("connectors", []))
    return False


@classmethod
def _stepquant_verify_and_update_config(cls, vllm_config: Any) -> None:
    """STEPQuant-aware replacement for vllm-ascend's HybridAttentionMambaModelConfig.verify_and_update_config.

    Removes the FP32 exact-divisibility assertion (`attn_single_token_k_page_size * attn_block_size == ssm_block_page_size`)
    and computes tight hybrid block alignment so compressed STEPQuant pages shrink unified
    Mamba+Attention blocks (e.g., from 1536 -> 256 tokens on Qwen3.8-27B TP=4), preserving full
    compatibility with `--enable-prefix-caching` and `vllm_ascend/worker/model_runner_v1.py`.
    """
    ctx = ensure_runtime_context(vllm_config)
    if ctx is None:
        assert _ORIG_VERIFY_AND_UPDATE is not None
        return _ORIG_VERIFY_AND_UPDATE.__func__(cls, vllm_config)

    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MambaModelConfig
    from vllm.utils.math_utils import cdiv
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, get_dtype_size

    cfg = get_config()
    using_kv_store_with_hybrid = (
        not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and _using_kv_store(vllm_config)
    )

    MambaModelConfig.verify_and_update_config(vllm_config)

    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config

    if cache_config.cache_dtype == "auto":
        kv_cache_dtype = model_config.dtype
    else:
        kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

    kernel_block_size = 128
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture,
        model_config=model_config,
    )
    _patch_model_cls_mamba_state_hooks(model_cls)

    mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
    mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
    mamba_sizes = [math.prod(s) * get_dtype_size(dt) for s, dt in zip(mamba_shapes, mamba_dtypes)]
    conv_block_page_size = mamba_sizes[0] if len(mamba_sizes) >= 2 else 0
    ssm_block_page_size = mamba_sizes[1] if len(mamba_sizes) >= 2 else mamba_sizes[0]

    if getattr(model_config, "use_mla", False):
        attn_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        kv_lora_rank = model_config.hf_text_config.kv_lora_rank
        qk_rope_head_dim = model_config.hf_text_config.qk_rope_head_dim
        attn_single_token_k_page_size = kv_lora_rank * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_rope_token_page_size = qk_rope_head_dim * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_token_page_size = attn_single_token_k_page_size + attn_rope_token_page_size
    else:
        attn_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        attn_head_size = model_config.get_head_size()
        attn_single_token_k_page_size = attn_head_size * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_token_page_size = 2 * attn_head_size * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)

    # In vllm_ascend/worker/model_runner_v1.py:_reshape_kv_cache_tensors:
    #   raw_tensor size per block = mamba_page_size_padded = attn_page_size + conv_block_page_size
    #   Mamba layers slice [0 : conv] and [conv : conv + ssm].
    # Thus ssm_block_page_size <= attn_page_size is both necessary and sufficient!
    if using_kv_store_with_hybrid or not cfg.tight_hybrid_align:
        denom = kernel_block_size * attn_single_token_k_page_size
    else:
        denom = kernel_block_size * attn_token_page_size

    attn_block_size = kernel_block_size * max(1, cdiv(ssm_block_page_size, denom))

    if cache_config.block_size is None or cache_config.block_size < attn_block_size:
        cache_config.block_size = attn_block_size
    elif cache_config.block_size % kernel_block_size != 0:
        cache_config.block_size = kernel_block_size * cdiv(cache_config.block_size, kernel_block_size)

    attn_page_size = cache_config.block_size * attn_token_page_size
    assert attn_page_size >= ssm_block_page_size, (
        f"[stepquant-ascend] attn_page_size ({attn_page_size}) < ssm_block_page_size ({ssm_block_page_size})"
    )

    cache_config.mamba_page_size_padded = attn_page_size + conv_block_page_size
    logger.info(
        "[stepquant-ascend] Hybrid block config: block_size=%d tokens, "
        "ssm_page=%d B, conv_page=%d B, mamba_page_size_padded=%d B.",
        cache_config.block_size,
        ssm_block_page_size,
        conv_block_page_size,
        cache_config.mamba_page_size_padded,
    )

    spec_config = getattr(vllm_config, "speculative_config", None)
    is_extract_hidden_states = (
        spec_config is not None and getattr(spec_config, "method", None) == "extract_hidden_states"
    )
    if using_kv_store_with_hybrid and not is_extract_hidden_states:
        if cache_config.mamba_cache_mode == "none":
            cache_config.mamba_cache_mode = "align"
        else:
            assert cache_config.mamba_cache_mode == "align", (
                "mamba_cache_mode only supports 'align' when kv_transfer is enabled!"
            )

    if cache_config.enable_prefix_caching and cache_config.mamba_cache_mode == "align":
        cache_config.mamba_block_size = cache_config.block_size
    else:
        cache_config.mamba_block_size = model_config.max_model_len


def install_mamba_config_patch() -> None:
    """Install STEPQuant Mamba/Hybrid KV cache config patch (idempotent)."""
    global _ORIG_VERIFY_AND_UPDATE
    if not get_config().enabled:
        return

    import vllm.model_executor.models.config as vllm_model_config

    target_cls = vllm_model_config.HybridAttentionMambaModelConfig
    current = target_cls.__dict__.get("verify_and_update_config")
    if current is _stepquant_verify_and_update_config:
        return
    _ORIG_VERIFY_AND_UPDATE = current
    target_cls.verify_and_update_config = _stepquant_verify_and_update_config
    logger.debug("[stepquant-ascend] Installed HybridAttentionMambaModelConfig patch.")
