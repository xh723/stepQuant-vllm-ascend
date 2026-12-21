# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Platform-level Mamba/Hybrid KV cache config patch for STEPQuant on vLLM-Ascend 0.23.0."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import torch

from .calibration import build_fallback_uniform_plans, load_plan_artifact
from .config import get_config
from .core import QuantizationPlan
from .layout import compute_global_max_page_bytes
from .logging_utils import get_logger

logger = get_logger(__name__)

_KERNEL_BLOCK_SIZE = 128


@dataclass
class StepQuantRuntimeContext:
    """Shared resolved STEPQuant metadata for the current vLLM engine / worker process."""

    model_path: str
    plan_path: str | None
    layer_plans: dict[int, QuantizationPlan]
    raw_max_ssm_page_bytes: int
    max_ssm_page_bytes: int
    aligned_block_size: int | None
    value_group_size: int
    tp_size: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    stats: dict[str, float]


_ACTIVE_CONTEXT: StepQuantRuntimeContext | None = None
_CONTEXT_BY_KEY: dict[str, StepQuantRuntimeContext] = {}
_ORIG_VERIFY_AND_UPDATE: Any = None
_PATCHED_MODEL_CLASSES: set[type] = set()


def get_active_context() -> StepQuantRuntimeContext | None:
    return _ACTIVE_CONTEXT


def _reset_runtime_context_cache() -> None:
    """Reset cached contexts (intended for unit tests)."""
    global _ACTIVE_CONTEXT
    _ACTIVE_CONTEXT = None
    _CONTEXT_BY_KEY.clear()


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


def _get_kv_cache_dtype_size(vllm_config: Any) -> int:
    cache_config = getattr(vllm_config, "cache_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    cache_dtype_str = getattr(cache_config, "cache_dtype", "auto") if cache_config is not None else "auto"
    if cache_dtype_str == "auto":
        kv_dtype = getattr(model_config, "dtype", torch.bfloat16)
    else:
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

        kv_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_dtype_str]
    return int(torch.empty((), dtype=kv_dtype).element_size())


def compute_attn_token_page_sizes(vllm_config: Any) -> tuple[int, int] | None:
    """Return ``(attn_single_token_k_page_size, attn_token_page_size)`` in bytes."""
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or parallel_config is None:
        return None

    dtype_size = _get_kv_cache_dtype_size(vllm_config)
    if getattr(model_config, "use_mla", False):
        attn_num_kv_heads = int(model_config.get_num_kv_heads(parallel_config))
        kv_lora_rank = int(model_config.hf_text_config.kv_lora_rank)
        qk_rope_head_dim = int(model_config.hf_text_config.qk_rope_head_dim)
        k_page = kv_lora_rank * attn_num_kv_heads * dtype_size
        rope_page = qk_rope_head_dim * attn_num_kv_heads * dtype_size
        return k_page, k_page + rope_page

    if not hasattr(model_config, "get_num_kv_heads") or not hasattr(model_config, "get_head_size"):
        return None
    attn_num_kv_heads = int(model_config.get_num_kv_heads(parallel_config))
    attn_head_size = int(model_config.get_head_size())
    k_page = attn_head_size * attn_num_kv_heads * dtype_size
    return k_page, 2 * k_page


def compute_hybrid_aligned_ssm_budget(
    raw_max_ssm_page_bytes: int,
    attn_single_token_k_page_size: int,
    requested_block_size: int | None = None,
    kernel_block_size: int = _KERNEL_BLOCK_SIZE,
) -> tuple[int, int]:
    """Compute ``(aligned_block_size, aligned_ssm_page_bytes)`` matching vLLM-Ascend's shared KV layout.

    In ``vllm_ascend/worker/model_runner_v1.py:_reshape_kv_cache_tensors``, hybrid Attention
    and Mamba layers share a single flat ``raw_tensor`` laid out as::

        [0 .. N*conv)                     : conv_state (Mamba) / padding (Attention)
        [N*conv .. N*(conv + K_page))     : k_cache (Attention) AND ssm_state (Mamba)
        [N*(conv + K_page) .. end)        : v_cache (Attention)

    Distinct blocks ``b_m != b_a`` in the shared ``BlockPool`` are guaranteed non-overlapping
    if and only if ``ssm_state`` has per-block stride ``aligned_ssm_page_bytes == K_page
    == aligned_block_size * attn_single_token_k_page_size``.
    """
    k_chunk_bytes = kernel_block_size * attn_single_token_k_page_size
    min_blocks = max(1, math.ceil(raw_max_ssm_page_bytes / k_chunk_bytes))
    attn_block_size = kernel_block_size * min_blocks

    if requested_block_size is not None and requested_block_size > attn_block_size:
        attn_block_size = kernel_block_size * math.ceil(requested_block_size / kernel_block_size)

    aligned_ssm_page_bytes = attn_block_size * attn_single_token_k_page_size
    assert aligned_ssm_page_bytes >= raw_max_ssm_page_bytes, (
        f"[stepquant-ascend] aligned_ssm_page_bytes ({aligned_ssm_page_bytes}) < "
        f"raw_max_ssm_page_bytes ({raw_max_ssm_page_bytes})"
    )
    assert aligned_ssm_page_bytes % 32 == 0, (
        f"[stepquant-ascend] aligned_ssm_page_bytes ({aligned_ssm_page_bytes}) must be 32B-aligned"
    )
    return attn_block_size, aligned_ssm_page_bytes


def _persist_resolved_metadata(vllm_config: Any, ctx: StepQuantRuntimeContext) -> None:
    """Store resolved plan & aligned page stride inside ``vllm_config.additional_config``.

    Because vLLM serializes ``vllm_config.additional_config`` via IPC to EngineCore and
    all TP Workers, persisting resolved metadata guarantees custom plan paths and exact
    block-aligned page strides remain identical across processes even if env vars are stripped.
    """
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return
    additional["_stepquant_resolved"] = {
        "enabled": True,
        "plan_path": ctx.plan_path,
        "raw_max_ssm_page_bytes": int(ctx.raw_max_ssm_page_bytes),
        "aligned_ssm_page_bytes": int(ctx.max_ssm_page_bytes),
        "aligned_block_size": ctx.aligned_block_size,
        "value_group_size": int(ctx.value_group_size),
    }


def ensure_runtime_context(vllm_config: Any) -> StepQuantRuntimeContext | None:
    """Resolve (or fetch cached) StepQuantRuntimeContext for ``vllm_config``."""
    global _ACTIVE_CONTEXT
    additional_config = getattr(vllm_config, "additional_config", None)
    cfg = get_config(refresh=True, additional_config=additional_config)
    if not cfg.enabled:
        return None

    dims = _extract_gdn_model_dims(vllm_config)
    if dims is None:
        return None
    gdn_indices, num_v_heads, head_k_dim, head_v_dim = dims

    model_path = str(getattr(vllm_config.model_config, "model", ""))
    tp_size = int(getattr(vllm_config.parallel_config, "tensor_parallel_size", 1))
    cache_config = getattr(vllm_config, "cache_config", None)
    req_block_size = getattr(cache_config, "block_size", None) if cache_config is not None else None
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    disable_hybrid = bool(getattr(scheduler_config, "disable_hybrid_kv_cache_manager", False))

    plan_path = cfg.resolve_plan_path(model_path, additional_config=additional_config)

    resolved_ipc = (
        additional_config.get("_stepquant_resolved")
        if isinstance(additional_config, dict) and isinstance(additional_config.get("_stepquant_resolved"), dict)
        else None
    )
    ipc_stride = resolved_ipc.get("aligned_ssm_page_bytes") if resolved_ipc else None

    cache_key = (
        f"{model_path}::tp={tp_size}::plan={plan_path or f'uniform-{cfg.nominal_bits}'}"
        f"::bs={req_block_size}::hybrid={not disable_hybrid}::ipc={ipc_stride}"
    )
    if cache_key in _CONTEXT_BY_KEY:
        ctx = _CONTEXT_BY_KEY[cache_key]
        _ACTIVE_CONTEXT = ctx
        _persist_resolved_metadata(vllm_config, ctx)
        return ctx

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
                "Run `stepquant-ascend calibrate` or set VLLM_ASCEND_STEPQUANT_PLAN=/path/to/plan.pt "
                "(or --additional-config '{\"stepquant_plan\": \"/path/to/plan.pt\"}')."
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
            "[stepquant-ascend] No calibrated plan found in %s or VLLM_ASCEND_STEPQUANT_PLAN/STEPQUANT_PLAN; "
            "using uniform %d-bit spatial-only STEPQuant fallback. "
            "For lossless paper accuracy, run `stepquant-ascend calibrate --model %s --output %s/stepquant_plan.pt`.",
            model_path,
            cfg.nominal_bits,
            model_path,
            model_path,
        )

    raw_max_page_bytes, stats = compute_global_max_page_bytes(
        layer_plans=layer_plans,
        tp_size=tp_size,
        head_v_dim=head_v_dim,
    )

    aligned_block_size: int | None = None
    max_page_bytes = raw_max_page_bytes
    if not disable_hybrid:
        attn_sizes = compute_attn_token_page_sizes(vllm_config)
        if attn_sizes is not None:
            attn_single_token_k_page_size, _ = attn_sizes
            aligned_block_size, max_page_bytes = compute_hybrid_aligned_ssm_budget(
                raw_max_ssm_page_bytes=raw_max_page_bytes,
                attn_single_token_k_page_size=attn_single_token_k_page_size,
                requested_block_size=req_block_size,
            )
            if ipc_stride is not None and int(ipc_stride) >= raw_max_page_bytes:
                max_page_bytes = int(ipc_stride)
                if resolved_ipc and resolved_ipc.get("aligned_block_size"):
                    aligned_block_size = int(resolved_ipc["aligned_block_size"])

    dense_fp32 = stats["dense_fp32_page_bytes"]
    stats = {
        **stats,
        "raw_max_page_bytes": float(raw_max_page_bytes),
        "aligned_ssm_page_bytes": float(max_page_bytes),
        "aligned_compression_ratio": float(dense_fp32 / max(max_page_bytes, 1)),
    }

    logger.info(
        "[stepquant-ascend] Page budget (TP=%d): avg=%.1f KiB, raw_max=%.1f KiB, "
        "hybrid_aligned_stride=%.1f KiB vs FP32=%.1f KiB "
        "(compact %.2fx, aligned %.2fx compression, target block_size=%s).",
        tp_size,
        stats["avg_page_bytes"] / 1024.0,
        raw_max_page_bytes / 1024.0,
        max_page_bytes / 1024.0,
        dense_fp32 / 1024.0,
        stats["compact_compression_ratio"],
        stats["aligned_compression_ratio"],
        aligned_block_size,
    )

    ctx = StepQuantRuntimeContext(
        model_path=model_path,
        plan_path=plan_path,
        layer_plans=layer_plans,
        raw_max_ssm_page_bytes=raw_max_page_bytes,
        max_ssm_page_bytes=max_page_bytes,
        aligned_block_size=aligned_block_size,
        value_group_size=value_group_size,
        tp_size=tp_size,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        stats=stats,
    )
    _CONTEXT_BY_KEY[cache_key] = ctx
    _ACTIVE_CONTEXT = ctx
    _persist_resolved_metadata(vllm_config, ctx)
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

    Compresses GDN recurrent state pages via STEPQuant while strictly preserving vLLM-Ascend's
    shared hybrid KV buffer invariant (``ssm_block_page_size == attn_single_token_k_page_size * block_size``)
    so Attention and Mamba blocks sharing a physical ``raw_tensor`` never overlap in memory,
    shrinking Qwen3.8-27B TP=4 unified blocks from 1536 tokens down to 384–512 tokens (6-bit)
    or 256–384 tokens (4-bit) with full ``--enable-prefix-caching`` compatibility.
    """
    ctx = ensure_runtime_context(vllm_config)
    if ctx is None:
        assert _ORIG_VERIFY_AND_UPDATE is not None
        if isinstance(_ORIG_VERIFY_AND_UPDATE, classmethod):
            return _ORIG_VERIFY_AND_UPDATE.__func__(cls, vllm_config)
        return _ORIG_VERIFY_AND_UPDATE(vllm_config)

    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MambaModelConfig
    from vllm.utils.torch_utils import get_dtype_size

    using_kv_store_with_hybrid = (
        not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and _using_kv_store(vllm_config)
    )

    MambaModelConfig.verify_and_update_config(vllm_config)

    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config

    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture,
        model_config=model_config,
    )
    _patch_model_cls_mamba_state_hooks(model_cls)

    attn_sizes = compute_attn_token_page_sizes(vllm_config)
    assert attn_sizes is not None, "[stepquant-ascend] Unable to determine attention token page size."
    attn_single_token_k_page_size, attn_token_page_size = attn_sizes
    disable_hybrid = bool(vllm_config.scheduler_config.disable_hybrid_kv_cache_manager)

    if disable_hybrid:
        # Disjoint Mamba & Attention KV pools: Mamba layers need NO V-cache padding, and
        # Attention only needs attn_page_size >= (raw_ssm + conv) so model_runner_v1.py:5033
        # never forces page_size_padded onto separate K/V tensors.
        ctx.max_ssm_page_bytes = ctx.raw_max_ssm_page_bytes
        _persist_resolved_metadata(vllm_config, ctx)

        mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
        mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
        mamba_sizes = [math.prod(s) * get_dtype_size(dt) for s, dt in zip(mamba_shapes, mamba_dtypes)]
        conv_block_page_size = mamba_sizes[0] if len(mamba_sizes) >= 2 else 0
        ssm_block_page_size = mamba_sizes[1] if len(mamba_sizes) >= 2 else mamba_sizes[0]
        mamba_exact_page_size = conv_block_page_size + ssm_block_page_size

        attn_chunk_bytes = _KERNEL_BLOCK_SIZE * attn_token_page_size
        attn_block_size = _KERNEL_BLOCK_SIZE * max(1, math.ceil(mamba_exact_page_size / attn_chunk_bytes))
        if cache_config.block_size is not None and cache_config.block_size > attn_block_size:
            attn_block_size = _KERNEL_BLOCK_SIZE * math.ceil(cache_config.block_size / _KERNEL_BLOCK_SIZE)
        ctx.aligned_block_size = attn_block_size
        _persist_resolved_metadata(vllm_config, ctx)

        cache_config.block_size = attn_block_size
        cache_config.mamba_page_size_padded = None
        logger.info(
            "[stepquant-ascend] Disjoint (non-hybrid) block config: block_size=%d tokens (vs FP32 1536), "
            "mamba_page=%d B (ssm=%d B + conv=%d B, zero V-cache padding!), attn_page=%d B, plan=%s.",
            cache_config.block_size,
            mamba_exact_page_size,
            ssm_block_page_size,
            conv_block_page_size,
            cache_config.block_size * attn_token_page_size,
            ctx.plan_path or "uniform-fallback",
        )
    else:
        attn_block_size, aligned_ssm_page_bytes = compute_hybrid_aligned_ssm_budget(
            raw_max_ssm_page_bytes=ctx.raw_max_ssm_page_bytes,
            attn_single_token_k_page_size=attn_single_token_k_page_size,
            requested_block_size=cache_config.block_size,
            kernel_block_size=_KERNEL_BLOCK_SIZE,
        )

        # Keep runtime context and IPC metadata synchronized with the finalized block size
        # so model_cls.get_mamba_state_shape_from_config and all workers see the exact same stride.
        ctx.aligned_block_size = attn_block_size
        ctx.max_ssm_page_bytes = aligned_ssm_page_bytes
        _persist_resolved_metadata(vllm_config, ctx)

        mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
        mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
        mamba_sizes = [math.prod(s) * get_dtype_size(dt) for s, dt in zip(mamba_shapes, mamba_dtypes)]
        conv_block_page_size = mamba_sizes[0] if len(mamba_sizes) >= 2 else 0
        ssm_block_page_size = mamba_sizes[1] if len(mamba_sizes) >= 2 else mamba_sizes[0]

        cache_config.block_size = attn_block_size
        attn_page_size = cache_config.block_size * attn_token_page_size

        expected_k_page = cache_config.block_size * attn_single_token_k_page_size
        assert ssm_block_page_size == expected_k_page, (
            f"[stepquant-ascend] Shared hybrid block invariant violated: "
            f"ssm_block_page_size ({ssm_block_page_size}) != K_page ({expected_k_page})"
        )
        assert attn_page_size >= ssm_block_page_size, (
            f"[stepquant-ascend] attn_page_size ({attn_page_size}) < ssm_block_page_size ({ssm_block_page_size})"
        )

        cache_config.mamba_page_size_padded = attn_page_size + conv_block_page_size
        logger.info(
            "[stepquant-ascend] Hybrid block config: block_size=%d tokens (vs FP32 1536), "
            "raw_ssm_page=%d B, aligned_ssm_stride=%d B, conv_page=%d B, "
            "mamba_page_size_padded=%d B, plan=%s.",
            cache_config.block_size,
            ctx.raw_max_ssm_page_bytes,
            ssm_block_page_size,
            conv_block_page_size,
            cache_config.mamba_page_size_padded,
            ctx.plan_path or "uniform-fallback",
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


def install_mamba_config_patch() -> bool:
    """Install STEPQuant Mamba/Hybrid KV cache config patch (idempotent, overwrite-safe)."""
    global _ORIG_VERIFY_AND_UPDATE
    if not get_config(refresh=True).enabled:
        return False

    import vllm.model_executor.models.config as vllm_model_config

    target_cls = vllm_model_config.HybridAttentionMambaModelConfig
    current = target_cls.__dict__.get("verify_and_update_config")
    if current is not _stepquant_verify_and_update_config:
        if current is not None:
            _ORIG_VERIFY_AND_UPDATE = current
        target_cls.verify_and_update_config = _stepquant_verify_and_update_config
        logger.info("[stepquant-ascend] Installed HybridAttentionMambaModelConfig.verify_and_update_config patch.")

    # Also keep vllm_ascend's patch module symbol aligned in case anything references it directly.
    patch_mod = sys.modules.get("vllm_ascend.patch.platform.patch_mamba_config")
    if patch_mod is not None and getattr(patch_mod, "verify_and_update_config", None) is not _stepquant_verify_and_update_config:
        patch_mod.verify_and_update_config = _stepquant_verify_and_update_config
    return True
