# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""vLLM general_plugins entry point for automatic STEPQuant activation on vLLM-Ascend.

Version-agnostic across vLLM-Ascend releases (0.23.0 .. 0.30.0+):
  - Mirrors legacy ``STEPQUANT_*`` env vars into ``ASCEND_STEPQUANT_*`` (subprocess-safe
    without triggering ``Unknown vLLM environment variable`` warnings).
  - Dynamically discovers and wraps ``adapt_patch``, custom-op registrars, and the active
    vLLM platform class via ``stepquant_ascend.compat`` without hardcoding module paths.
  - Installs a base-class ``__init_subclass__`` hook on ``GatedDeltaNetAttention`` so even
    if a future vLLM-Ascend release removes ``adapt_patch`` or renames its GDN class,
    STEPQuant's worker patch still activates automatically.
"""

from __future__ import annotations

import sys

from .compat import (
    detect_vllm_ascend_version,
    rebind_loaded_symbol_references,
    resolve_adapt_patch_targets,
    resolve_customop_register_targets,
    resolve_platform_class,
)
from .config import get_config, mirror_env_to_vllm_whitelist
from .gdn_patch import install_gdn_worker_patch
from .logging_utils import get_logger
from .mamba_config_patch import ensure_runtime_context, install_mamba_config_patch

logger = get_logger(__name__)

_REGISTERED = False


def _install_adapt_patch_hook() -> bool:
    """Wrap ``adapt_patch`` wherever the installed vllm-ascend version defines it."""
    targets = resolve_adapt_patch_targets()
    if not targets:
        logger.info(
            "[stepquant-ascend] adapt_patch not present in this vllm-ascend build; "
            "relying on platform & GDN subclass hooks."
        )
        return False

    hooked_any = False
    for mod, attr, orig_adapt_patch in targets:
        if getattr(orig_adapt_patch, "_stepquant_wrapped", False):
            hooked_any = True
            continue

        def _make_wrapper(orig_fn):
            def _wrapped_adapt_patch(*args, **kwargs):
                res = orig_fn(*args, **kwargs)
                is_global = bool(kwargs.get("is_global_patch", args[0] if args else False))
                install_mamba_config_patch()
                if not is_global:
                    install_gdn_worker_patch()
                return res

            _wrapped_adapt_patch._stepquant_wrapped = True  # type: ignore[attr-defined]
            _wrapped_adapt_patch._stepquant_orig = orig_fn  # type: ignore[attr-defined]
            return _wrapped_adapt_patch

        wrapped = _make_wrapper(orig_adapt_patch)
        setattr(mod, attr, wrapped)
        rebind_loaded_symbol_references(("vllm_ascend",), attr, orig_adapt_patch, wrapped)
        hooked_any = True

    return hooked_any


def _install_platform_hooks() -> bool:
    """Version-agnostic hooks on the active vLLM platform class (e.g. NPUPlatform)."""
    platform_cls = resolve_platform_class()
    if platform_cls is None:
        logger.warning("[stepquant-ascend] Could not locate active NPU platform class for lifecycle hooks.")
        return False

    raw_pre = platform_cls.__dict__.get("pre_register_and_update")
    if isinstance(raw_pre, classmethod) and not getattr(raw_pre.__func__, "_stepquant_wrapped", False):
        orig_pre_func = raw_pre.__func__

        def _pre_register_and_update(cls, *args, **kwargs):
            res = orig_pre_func(cls, *args, **kwargs)
            install_mamba_config_patch()
            return res

        _pre_register_and_update._stepquant_wrapped = True  # type: ignore[attr-defined]
        platform_cls.pre_register_and_update = classmethod(_pre_register_and_update)

    raw_check = platform_cls.__dict__.get("check_and_update_config")
    if isinstance(raw_check, classmethod) and not getattr(raw_check.__func__, "_stepquant_wrapped", False):
        orig_check_func = raw_check.__func__

        def _check_and_update_config(cls, vllm_config, *args, **kwargs):
            install_mamba_config_patch()
            try:
                ensure_runtime_context(vllm_config)
            except Exception as exc:
                logger.warning("[stepquant-ascend] Early context check failed: %s", exc)
                raise
            res = orig_check_func(cls, vllm_config, *args, **kwargs)
            install_mamba_config_patch()
            return res

        _check_and_update_config._stepquant_wrapped = True  # type: ignore[attr-defined]
        platform_cls.check_and_update_config = classmethod(_check_and_update_config)

    return True


def _install_customop_hook() -> bool:
    """Wrap worker custom-op registration hooks across vllm-ascend releases."""
    targets = resolve_customop_register_targets()
    if not targets:
        return False

    hooked_any = False
    for mod, attr, orig_reg in targets:
        if getattr(orig_reg, "_stepquant_wrapped", False):
            hooked_any = True
            continue

        def _make_wrapper(orig_fn):
            def _wrapped_register(*args, **kwargs):
                vllm_config = kwargs.get("vllm_config", args[0] if args else None)
                if vllm_config is not None:
                    ensure_runtime_context(vllm_config)
                res = orig_fn(*args, **kwargs)
                install_gdn_worker_patch()
                return res

            _wrapped_register._stepquant_wrapped = True  # type: ignore[attr-defined]
            _wrapped_register._stepquant_orig = orig_fn  # type: ignore[attr-defined]
            return _wrapped_register

        wrapped = _make_wrapper(orig_reg)
        setattr(mod, attr, wrapped)
        rebind_loaded_symbol_references(("vllm_ascend",), attr, orig_reg, wrapped)
        hooked_any = True

    return hooked_any


def register() -> None:
    """Entry point invoked automatically by vLLM's plugin loader in API server, EngineCore & workers."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    # Mirror STEPQUANT_* -> ASCEND_STEPQUANT_* FIRST (including ENABLE=0 and custom PLAN)
    # so child EngineCore / Worker processes inherit them through vLLM's ASCEND_* whitelist
    # without triggering "Unknown vLLM environment variable" warnings.
    mirrored = mirror_env_to_vllm_whitelist()

    cfg = get_config(refresh=True)
    if not cfg.enabled:
        logger.info(
            "[stepquant-ascend] Disabled via ASCEND_STEPQUANT_ENABLE / STEPQUANT_ASCEND_ENABLE=0 "
            "(no platform or worker patches installed)."
        )
        return

    adapt_ok = _install_adapt_patch_hook()
    platform_ok = _install_platform_hooks()
    customop_ok = _install_customop_hook()

    # Apply platform patch immediately in case global patches already ran.
    try:
        install_mamba_config_patch()
    except Exception as exc:
        logger.warning("[stepquant-ascend] Deferred initial mamba config patch (%s).", exc)

    # Install version-agnostic GDN base/subclass hook immediately (safe if GDN module is loaded,
    # or re-invoked inside worker hooks once GDN modules are imported).
    try:
        if (
            any(m.startswith("vllm_ascend.ops") or m.startswith("vllm_ascend.patch.worker") for m in sys.modules)
            or any("mamba.gdn" in m for m in sys.modules)
        ):
            install_gdn_worker_patch()
    except Exception as exc:
        logger.warning("[stepquant-ascend] Deferred initial GDN worker patch (%s).", exc)

    logger.info(
        "[stepquant-ascend] Plugin registered (vllm_ascend=%s, bits=%d, ascendc=%s, "
        "async_wb=%s, fused_gating=%s, plan=%s, adapt_hook=%s, platform_hook=%s, "
        "customop_hook=%s, mirrored_env=%s).",
        detect_vllm_ascend_version(),
        cfg.nominal_bits,
        cfg.use_ascendc,
        cfg.async_writeback,
        cfg.fused_gating,
        cfg.plan_path or "auto-discover",
        adapt_ok,
        platform_ok,
        customop_ok,
        sorted(mirrored.keys()) if mirrored else "none",
    )
