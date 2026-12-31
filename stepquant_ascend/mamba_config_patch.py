# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Version-agnostic Mamba/Hybrid KV cache config patch for STEPQuant on vLLM-Ascend."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .calibration import build_fallback_uniform_plans, load_plan_artifact
from .compat import (
    get_dtype_size_bytes,
    iter_mamba_config_patch_modules,
    resolve_kernel_block_size,
    resolve_model_cls_compat,
    str_to_torch_dtype,
)
from .config import get_config
from .core import QuantizationPlan
from .layout import compute_global_max_page_bytes
from .logging_utils import get_logger

logger = get_logger(__name__)

_DEFAULT_KERNEL_BLOCK_SIZE = 128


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
    default_dtype = getattr(model_config, "dtype", torch.bfloat16)
    kv_dtype = str_to_torch_dtype(str(cache_dtype_str), fallback=default_dtype)
    return get_dtype_size_bytes(kv_dtype)


def compute_attn_token_page_sizes(vllm_config: Any) -> tuple[int, int] | None:
    """Return ``(attn_single_token_k_page_size, attn_token_page_size)`` in bytes."""
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or parallel_config is None:
        return None

    dtype_size = _get_kv_cache_dtype_size(vllm_config)
    if getattr(model_config, "use_mla", False):
        attn_num_kv_heads = int(model_config.get_num_kv_heads(parallel_config))
        hf_text = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
        kv_lora_rank = int(hf_text.kv_lora_rank)
        qk_rope_head_dim = int(hf_text.qk_rope_head_dim)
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
    kernel_block_size: int = _DEFAULT_KERNEL_BLOCK_SIZE,
) -> tuple[int, int]:
    """Compute ``(aligned_block_size, aligned_ssm_page_bytes)`` for hybrid KV pools.

    Ensures ``aligned_ssm_page_bytes == aligned_block_size * attn_single_token_k_page_size``
    is both >= ``raw_max_ssm_page_bytes`` and 32B-aligned, satisfying vLLM-Ascend's
    shared hybrid KV layout invariant without hardcoding a specific release.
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
    kernel_block_size = resolve_kernel_block_size(vllm_config, override=cfg.kernel_block_size)

    plan_path = cfg.resolve_plan_path(model_path, additional_config=additional_config)

    resolved_ipc = (
        additional_config.get("_stepquant_resolved")
        if isinstance(additional_config, dict) and isinstance(additional_config.get("_stepquant_resolved"), dict)
        else None
    )
    ipc_stride = resolved_ipc.get("aligned_ssm_page_bytes") if resolved_ipc else None

    cache_key = (
        f"{model_path}::tp={tp_size}::plan={plan_path or f'uniform-{cfg.nominal_bits}'}"
        f"::bs={req_block_size}::kbs={kernel_block_size}::hybrid={not disable_hybrid}::ipc={ipc_stride}"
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
                "Run `stepquant-ascend calibrate` or set ASCEND_STEPQUANT_PLAN=/path/to/plan.pt "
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
            "[stepquant-ascend] No calibrated plan found in %s or ASCEND_STEPQUANT_PLAN/STEPQUANT_PLAN; "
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
                kernel_block_size=kernel_block_size,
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


def _call_orig_verify(cls: Any, vllm_config: Any) -> Any:
    if _ORIG_VERIFY_AND_UPDATE is None:
        raise RuntimeError("No original verify_and_update_config available")
    if isinstance(_ORIG_VERIFY_AND_UPDATE, classmethod):
        return _ORIG_VERIFY_AND_UPDATE.__func__(cls, vllm_config)
    return _ORIG_VERIFY_AND_UPDATE(vllm_config)


def _fallback_verify_and_update(vllm_config: Any, ctx: StepQuantRuntimeContext, model_cls: type) -> None:
    """Fallback alignment when upstream verify_and_update_config rejects uint8/compressed pages."""
    from vllm.model_executor.models.config import MambaModelConfig

    MambaModelConfig.verify_and_update_config(vllm_config)
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    cfg = get_config(refresh=False, additional_config=getattr(vllm_config, "additional_config", None))
    kernel_block_size = resolve_kernel_block_size(vllm_config, override=cfg.kernel_block_size)

    attn_sizes = compute_attn_token_page_sizes(vllm_config)
    assert attn_sizes is not None, "[stepquant-ascend] Unable to determine attention token page size."
    attn_single_token_k_page_size, attn_token_page_size = attn_sizes
    disable_hybrid = bool(getattr(vllm_config.scheduler_config, "disable_hybrid_kv_cache_manager", False))

    if disable_hybrid:
        ctx.max_ssm_page_bytes = ctx.raw_max_ssm_page_bytes
        _persist_resolved_metadata(vllm_config, ctx)
        mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
        mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
        mamba_sizes = [math.prod(s) * get_dtype_size_bytes(dt) for s, dt in zip(mamba_shapes, mamba_dtypes)]
        conv_block_page_size = mamba_sizes[0] if len(mamba_sizes) >= 2 else 0
        ssm_block_page_size = mamba_sizes[1] if len(mamba_sizes) >= 2 else mamba_sizes[0]
        mamba_exact_page_size = conv_block_page_size + ssm_block_page_size

        attn_chunk_bytes = kernel_block_size * attn_token_page_size
        attn_block_size = kernel_block_size * max(1, math.ceil(mamba_exact_page_size / attn_chunk_bytes))
        if cache_config.block_size is not None and cache_config.block_size > attn_block_size:
            attn_block_size = kernel_block_size * math.ceil(cache_config.block_size / kernel_block_size)
        ctx.aligned_block_size = attn_block_size
        _persist_resolved_metadata(vllm_config, ctx)

        cache_config.block_size = attn_block_size
        cache_config.mamba_page_size_padded = None
    else:
        attn_block_size, aligned_ssm_page_bytes = compute_hybrid_aligned_ssm_budget(
            raw_max_ssm_page_bytes=ctx.raw_max_ssm_page_bytes,
            attn_single_token_k_page_size=attn_single_token_k_page_size,
            requested_block_size=cache_config.block_size,
            kernel_block_size=kernel_block_size,
        )
        ctx.aligned_block_size = attn_block_size
        ctx.max_ssm_page_bytes = aligned_ssm_page_bytes
        _persist_resolved_metadata(vllm_config, ctx)

        mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
        mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
        mamba_sizes = [math.prod(s) * get_dtype_size_bytes(dt) for s, dt in zip(mamba_shapes, mamba_dtypes)]
        conv_block_page_size = mamba_sizes[0] if len(mamba_sizes) >= 2 else 0
        cache_config.block_size = attn_block_size
        attn_page_size = cache_config.block_size * attn_token_page_size
        cache_config.mamba_page_size_padded = attn_page_size + conv_block_page_size

    if getattr(cache_config, "enable_prefix_caching", False) and getattr(cache_config, "mamba_cache_mode", None) == "align":
        cache_config.mamba_block_size = cache_config.block_size
    else:
        cache_config.mamba_block_size = model_config.max_model_len


@classmethod
def _stepquant_verify_and_update_config(cls, vllm_config: Any) -> None:
    """Version-agnostic STEPQuant wrapper around HybridAttentionMambaModelConfig.verify_and_update_config.

    1. Patches ``model_cls.get_mamba_state_{shape,dtype}_from_config`` to expose STEPQuant's
       compressed ``uint8`` page shape (pre-aligned to the attention K-page stride in hybrid mode).
    2. Delegates directly to the installed vLLM / vLLM-Ascend ``_ORIG_VERIFY_AND_UPDATE`` so all
       release-specific logic (0.23.0 .. 0.30.0+ KV connectors, mamba_cache_mode, page padding,
       extract_hidden_states, non-hybrid KV pools) is preserved natively without version coupling.
    3. Falls back cleanly to STEPQuant's own alignment logic only if upstream raises an
       incompatible assertion (e.g. a different kernel_block_size or FP32-only check).
    """
    ctx = ensure_runtime_context(vllm_config)
    if ctx is None:
        return _call_orig_verify(cls, vllm_config)

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    model_cls = resolve_model_cls_compat(model_config)
    if model_cls is None:
        return _call_orig_verify(cls, vllm_config)

    _patch_model_cls_mamba_state_hooks(model_cls)

    disable_hybrid = bool(getattr(vllm_config.scheduler_config, "disable_hybrid_kv_cache_manager", False))
    if disable_hybrid:
        ctx.max_ssm_page_bytes = ctx.raw_max_ssm_page_bytes
        _persist_resolved_metadata(vllm_config, ctx)

    # Delegate to native upstream verify_and_update_config first (version-agnostic across 0.23..0.30+):
    #   - On vllm-ascend 0.30.0+, patch_mamba_config no longer forces ssm_page == attn_k_page for
    #     non-index-kpool hybrid models (like Qwen3.8-27B), so passing compact 256B-aligned
    #     raw_max_ssm_page_bytes succeeds immediately with zero wasted page padding!
    #   - On vllm-ascend 0.23.0, patch_mamba_config asserts attn_k_page * block_size == ssm_page;
    #     catching that AssertionError promotes max_ssm_page_bytes to the K-page-aligned stride
    #     and retries upstream delegation cleanly.
    delegated_ok = False
    if _ORIG_VERIFY_AND_UPDATE is not None:
        compact_tried = False
        if not disable_hybrid and ctx.max_ssm_page_bytes != ctx.raw_max_ssm_page_bytes:
            prev_aligned_bytes = ctx.max_ssm_page_bytes
            prev_aligned_bs = ctx.aligned_block_size
            ctx.max_ssm_page_bytes = ctx.raw_max_ssm_page_bytes
            _persist_resolved_metadata(vllm_config, ctx)
            compact_tried = True
        else:
            prev_aligned_bytes = ctx.max_ssm_page_bytes
            prev_aligned_bs = ctx.aligned_block_size

        try:
            _call_orig_verify(cls, vllm_config)
            delegated_ok = True
        except (AssertionError, ValueError) as exc:
            if compact_tried and prev_aligned_bytes != ctx.raw_max_ssm_page_bytes:
                ctx.max_ssm_page_bytes = prev_aligned_bytes
                ctx.aligned_block_size = prev_aligned_bs
                _persist_resolved_metadata(vllm_config, ctx)
                try:
                    _call_orig_verify(cls, vllm_config)
                    delegated_ok = True
                except (AssertionError, ValueError) as exc2:
                    logger.info(
                        "[stepquant-ascend] Upstream verify_and_update_config rejected aligned page (%s); "
                        "using STEPQuant fallback hybrid alignment.",
                        exc2,
                    )
            else:
                logger.info(
                    "[stepquant-ascend] Upstream verify_and_update_config rejected compressed page (%s); "
                    "using STEPQuant fallback hybrid alignment.",
                    exc,
                )

    if not delegated_ok:
        _fallback_verify_and_update(vllm_config, ctx, model_cls)

    # Keep runtime context & IPC metadata synchronized with the finalized block_size.
    # Only expand max_ssm_page_bytes to the shared K-page multiple when upstream explicitly
    # enabled 0.23.0-style K-page-coupled padding (mamba_page_size_padded is set and >= k_page).
    final_bs = getattr(cache_config, "block_size", None)
    if final_bs is not None:
        ctx.aligned_block_size = int(final_bs)
        if not disable_hybrid and getattr(cache_config, "mamba_page_size_padded", None) is not None:
            attn_sizes = compute_attn_token_page_sizes(vllm_config)
            if attn_sizes is not None:
                k_page_aligned = int(final_bs) * attn_sizes[0]
                if (
                    ctx.max_ssm_page_bytes > ctx.raw_max_ssm_page_bytes
                    and k_page_aligned >= ctx.raw_max_ssm_page_bytes
                    and k_page_aligned % 32 == 0
                ):
                    ctx.max_ssm_page_bytes = k_page_aligned
    _persist_resolved_metadata(vllm_config, ctx)

    logger.info(
        "[stepquant-ascend] Hybrid block config (delegated=%s): block_size=%s tokens (vs FP32 1536), "
        "raw_ssm_page=%d B, aligned_ssm_stride=%d B, mamba_page_size_padded=%s, plan=%s.",
        delegated_ok,
        getattr(cache_config, "block_size", None),
        ctx.raw_max_ssm_page_bytes,
        ctx.max_ssm_page_bytes,
        getattr(cache_config, "mamba_page_size_padded", None),
        ctx.plan_path or "uniform-fallback",
    )


def install_mamba_config_patch() -> bool:
    """Install STEPQuant Mamba/Hybrid KV cache config patch (idempotent, overwrite-safe)."""
    global _ORIG_VERIFY_AND_UPDATE
    if not get_config(refresh=True).enabled:
        return False

    import vllm.model_executor.models.config as vllm_model_config

    target_cls = getattr(vllm_model_config, "HybridAttentionMambaModelConfig", None)
    if target_cls is None:
        logger.warning("[stepquant-ascend] HybridAttentionMambaModelConfig not found in vllm.")
        return False

    current = target_cls.__dict__.get("verify_and_update_config")
    if current is not _stepquant_verify_and_update_config:
        if current is not None:
            _ORIG_VERIFY_AND_UPDATE = current
        target_cls.verify_and_update_config = _stepquant_verify_and_update_config
        logger.info("[stepquant-ascend] Installed HybridAttentionMambaModelConfig.verify_and_update_config patch.")

    # Keep any loaded vllm_ascend mamba-config patch module symbol aligned (version-agnostic)
    for patch_mod in iter_mamba_config_patch_modules():
        if getattr(patch_mod, "verify_and_update_config", None) is not _stepquant_verify_and_update_config:
            patch_mod.verify_and_update_config = _stepquant_verify_and_update_config
    return True
