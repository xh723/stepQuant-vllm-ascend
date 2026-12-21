# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""vLLM general_plugins entry point for automatic STEPQuant activation on vLLM-Ascend 0.23.0.

Registered in pyproject.toml under ``[project.entry-points."vllm.general_plugins"]``.
Mirrors legacy ``STEPQUANT_*`` env vars into vLLM's ``VLLM_*`` subprocess whitelist,
hooks ``vllm_ascend.utils.adapt_patch`` (plus ``NPUPlatform`` and
``register_ascend_customop`` as defense-in-depth), and ensures STEPQuant's platform
and worker patches ALWAYS execute immediately AFTER vllm-ascend's module-level patches
(such as ``patch_mamba_config.py`` and ``patch_qwen3_5.py``).
"""

from __future__ import annotations

import sys

from .config import get_config, mirror_env_to_vllm_whitelist
from .gdn_patch import install_gdn_worker_patch
from .logging_utils import get_logger
from .mamba_config_patch import ensure_runtime_context, install_mamba_config_patch

logger = get_logger(__name__)

_REGISTERED = False


def _install_adapt_patch_hook() -> bool:
    """Wrap ``vllm_ascend.utils.adapt_patch`` so STEPQuant re-applies after vllm-ascend patches."""
    try:
        import vllm_ascend.utils as va_utils
    except Exception as exc:
        logger.warning("[stepquant-ascend] Cannot import vllm_ascend.utils to hook adapt_patch: %s", exc)
        return False

    orig_adapt_patch = getattr(va_utils, "adapt_patch", None)
    if orig_adapt_patch is None:
        logger.warning("[stepquant-ascend] vllm_ascend.utils.adapt_patch not found; platform hook skipped.")
        return False

    if getattr(orig_adapt_patch, "_stepquant_wrapped", False):
        return True

    def _wrapped_adapt_patch(is_global_patch: bool = False):
        res = orig_adapt_patch(is_global_patch=is_global_patch)
        if is_global_patch:
            install_mamba_config_patch()
        else:
            install_mamba_config_patch()
            install_gdn_worker_patch()
        return res

    _wrapped_adapt_patch._stepquant_wrapped = True  # type: ignore[attr-defined]
    _wrapped_adapt_patch._stepquant_orig = orig_adapt_patch  # type: ignore[attr-defined]
    va_utils.adapt_patch = _wrapped_adapt_patch

    # Synchronize any already-loaded module that imported adapt_patch by value.
    for mod_name in ("vllm_ascend.platform", "vllm_ascend.worker.worker", "vllm_ascend.patch"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "adapt_patch"):
            mod.adapt_patch = _wrapped_adapt_patch
    return True


def _install_platform_hooks() -> None:
    """Defense-in-depth hooks on ``NPUPlatform`` lifecycle methods."""
    try:
        from vllm_ascend.platform import NPUPlatform
    except Exception as exc:
        logger.warning("[stepquant-ascend] Could not import NPUPlatform for lifecycle hooks: %s", exc)
        return

    raw_pre = NPUPlatform.__dict__.get("pre_register_and_update")
    if isinstance(raw_pre, classmethod) and not getattr(raw_pre.__func__, "_stepquant_wrapped", False):
        orig_pre_func = raw_pre.__func__

        def _pre_register_and_update(cls, *args, **kwargs):
            res = orig_pre_func(cls, *args, **kwargs)
            install_mamba_config_patch()
            return res

        _pre_register_and_update._stepquant_wrapped = True  # type: ignore[attr-defined]
        NPUPlatform.pre_register_and_update = classmethod(_pre_register_and_update)

    raw_check = NPUPlatform.__dict__.get("check_and_update_config")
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
        NPUPlatform.check_and_update_config = classmethod(_check_and_update_config)


def _install_customop_hook() -> bool:
    """Wrap ``vllm_ascend.utils.register_ascend_customop`` for worker-side GDN patching."""
    try:
        import vllm_ascend.utils as va_utils
    except Exception as exc:
        logger.warning(
            "[stepquant-ascend] Cannot import vllm_ascend.utils to hook register_ascend_customop: %s",
            exc,
        )
        return False

    orig_reg = getattr(va_utils, "register_ascend_customop", None)
    if orig_reg is None:
        logger.warning("[stepquant-ascend] vllm_ascend.utils.register_ascend_customop not found.")
        return False

    if getattr(orig_reg, "_stepquant_wrapped", False):
        return True

    def _wrapped_register_ascend_customop(vllm_config=None):
        if vllm_config is not None:
            ensure_runtime_context(vllm_config)
        res = orig_reg(vllm_config)
        install_gdn_worker_patch()
        return res

    _wrapped_register_ascend_customop._stepquant_wrapped = True  # type: ignore[attr-defined]
    _wrapped_register_ascend_customop._stepquant_orig = orig_reg  # type: ignore[attr-defined]
    va_utils.register_ascend_customop = _wrapped_register_ascend_customop

    worker_mod = sys.modules.get("vllm_ascend.worker.worker")
    if worker_mod is not None and hasattr(worker_mod, "register_ascend_customop"):
        worker_mod.register_ascend_customop = _wrapped_register_ascend_customop
    return True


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
    _install_platform_hooks()
    customop_ok = _install_customop_hook()

    # Apply platform patch immediately in case adapt_patch(is_global_patch=True) already ran.
    try:
        install_mamba_config_patch()
    except Exception as exc:
        logger.warning("[stepquant-ascend] Deferred initial mamba config patch (%s).", exc)

    # Only apply worker GDN patch eagerly if worker modules are already loaded in this process;
    # otherwise wait for adapt_patch(False) / register_ascend_customop inside NPUWorker.__init__.
    if "vllm_ascend.patch.worker" in sys.modules or "vllm_ascend.ops.gdn" in sys.modules:
        try:
            install_gdn_worker_patch()
        except Exception as exc:
            logger.warning("[stepquant-ascend] Deferred initial GDN worker patch (%s).", exc)

    logger.info(
        "[stepquant-ascend] Plugin registered (bits=%d, ascendc=%s, plan=%s, "
        "adapt_patch_hook=%s, customop_hook=%s, mirrored_env=%s).",
        cfg.nominal_bits,
        cfg.use_ascendc,
        cfg.plan_path or "auto-discover",
        adapt_ok,
        customop_ok,
        sorted(mirrored.keys()) if mirrored else "none",
    )
