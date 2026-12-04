# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""vLLM general_plugins entry point for automatic STEPQuant activation on vLLM-Ascend 0.23.0.

Registered in pyproject.toml under `[project.entry-points."vllm.general_plugins"]`.
Wraps `vllm_ascend.patch.adapt_patch` so STEPQuant patches always execute immediately
AFTER vllm-ascend's own platform and worker patches, guaranteeing order-independent
activation under the user's exact `vllm serve` command with zero extra CLI flags.
"""

from __future__ import annotations

import logging

from .config import get_config
from .gdn_patch import install_gdn_worker_patch
from .mamba_config_patch import ensure_runtime_context, install_mamba_config_patch

logger = logging.getLogger(__name__)

_REGISTERED = False


def register() -> None:
    """Entry point invoked automatically by vLLM's plugin loader in API server & worker processes."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    cfg = get_config()
    if not cfg.enabled:
        logger.info("[stepquant-ascend] Disabled via STEPQUANT_ASCEND_ENABLE=0.")
        return

    # 1. Wrap vllm_ascend.patch.adapt_patch so our patches always re-apply right after vllm_ascend's patches
    try:
        import vllm_ascend.patch as va_patch

        if not getattr(va_patch.adapt_patch, "_stepquant_wrapped", False):
            orig_adapt_patch = va_patch.adapt_patch

            def _wrapped_adapt_patch(is_global_patch: bool = False):
                res = orig_adapt_patch(is_global_patch=is_global_patch)
                if is_global_patch:
                    install_mamba_config_patch()
                else:
                    install_mamba_config_patch()
                    install_gdn_worker_patch()
                return res

            _wrapped_adapt_patch._stepquant_wrapped = True  # type: ignore[attr-defined]
            va_patch.adapt_patch = _wrapped_adapt_patch

            # Also update already-imported references in platform.py and worker.py if loaded
            for mod_name in ("vllm_ascend.platform", "vllm_ascend.worker.worker"):
                try:
                    import sys

                    mod = sys.modules.get(mod_name)
                    if mod is not None and hasattr(mod, "adapt_patch"):
                        mod.adapt_patch = _wrapped_adapt_patch
                except Exception:
                    pass
    except Exception as exc:
        logger.debug("[stepquant-ascend] vllm_ascend.patch hook deferred (%s).", exc)

    # 2. Wrap vllm_ascend.utils.register_ascend_customop so GDN custom op keeps STEPQuant hooks
    try:
        import vllm_ascend.utils as va_utils

        if hasattr(va_utils, "register_ascend_customop") and not getattr(
            va_utils.register_ascend_customop, "_stepquant_wrapped", False
        ):
            orig_reg = va_utils.register_ascend_customop

            def _wrapped_register_ascend_customop(vllm_config):
                ensure_runtime_context(vllm_config)
                res = orig_reg(vllm_config)
                install_gdn_worker_patch()
                return res

            _wrapped_register_ascend_customop._stepquant_wrapped = True  # type: ignore[attr-defined]
            va_utils.register_ascend_customop = _wrapped_register_ascend_customop

            import sys

            worker_mod = sys.modules.get("vllm_ascend.worker.worker")
            if worker_mod is not None and hasattr(worker_mod, "register_ascend_customop"):
                worker_mod.register_ascend_customop = _wrapped_register_ascend_customop
    except Exception as exc:
        logger.debug("[stepquant-ascend] register_ascend_customop hook deferred (%s).", exc)

    # 3. Also apply idempotently right now in case adapt_patch already executed before plugin load
    try:
        install_mamba_config_patch()
    except Exception:
        pass
    try:
        install_gdn_worker_patch()
    except Exception:
        pass

    logger.info(
        "[stepquant-ascend] Plugin registered (bits=%d, ascendc=%s, plan=%s).",
        cfg.nominal_bits,
        cfg.use_ascendc,
        cfg.plan_path or "auto-discover",
    )
