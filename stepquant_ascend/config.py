# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Runtime configuration, subprocess-safe env mirroring, and custom plan resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PLAN_FILENAMES = (
    "stepquant_plan.pt",
    "qwen-stepquant6.pt",
    "stepquant6.pt",
    "qwen-stepquant4.pt",
    "stepquant4.pt",
)

# Canonical env-var mapping:
# vLLM's EngineCore / Worker subprocess launcher preserves ASCEND_* / VLLM_* env vars
# while stripping unknown prefixes such as STEPQUANT_*. Using ASCEND_STEPQUANT_* as the
# canonical mirrored prefix survives vLLM's subprocess whitelist WITHOUT triggering
# vllm/envs.py's "Unknown vLLM environment variable detected: VLLM_*" warning!
_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "enabled": (
        "ASCEND_STEPQUANT_ENABLE",
        "VLLM_ASCEND_STEPQUANT_ENABLE",
        "STEPQUANT_ASCEND_ENABLE",
    ),
    "plan_path": (
        "ASCEND_STEPQUANT_PLAN",
        "VLLM_ASCEND_STEPQUANT_PLAN",
        "STEPQUANT_PLAN",
    ),
    "nominal_bits": (
        "ASCEND_STEPQUANT_BITS",
        "VLLM_ASCEND_STEPQUANT_BITS",
        "STEPQUANT_BITS",
    ),
    "value_group_size": (
        "ASCEND_STEPQUANT_VALUE_GROUP_SIZE",
        "VLLM_ASCEND_STEPQUANT_VALUE_GROUP_SIZE",
        "STEPQUANT_VALUE_GROUP_SIZE",
    ),
    "use_ascendc": (
        "ASCEND_STEPQUANT_USE_ASCENDC",
        "VLLM_ASCEND_STEPQUANT_USE_ASCENDC",
        "STEPQUANT_USE_ASCENDC",
    ),
    "strict_plan": (
        "ASCEND_STEPQUANT_STRICT_PLAN",
        "VLLM_ASCEND_STEPQUANT_STRICT_PLAN",
        "STEPQUANT_STRICT_PLAN",
    ),
    "tight_hybrid_align": (
        "ASCEND_STEPQUANT_TIGHT_HYBRID_ALIGN",
        "VLLM_ASCEND_STEPQUANT_TIGHT_HYBRID_ALIGN",
        "STEPQUANT_TIGHT_HYBRID_ALIGN",
    ),
    "async_writeback": (
        "ASCEND_STEPQUANT_ASYNC_WRITEBACK",
        "VLLM_ASCEND_STEPQUANT_ASYNC_WRITEBACK",
        "STEPQUANT_ASYNC_WRITEBACK",
    ),
    "fused_gating": (
        "ASCEND_STEPQUANT_FUSED_GATING",
        "VLLM_ASCEND_STEPQUANT_FUSED_GATING",
        "STEPQUANT_FUSED_GATING",
    ),
    "kernel_block_size": (
        "ASCEND_STEPQUANT_KERNEL_BLOCK_SIZE",
        "VLLM_ASCEND_STEPQUANT_KERNEL_BLOCK_SIZE",
        "STEPQUANT_KERNEL_BLOCK_SIZE",
    ),
    "wb_cores": (
        "ASCEND_STEPQUANT_WB_CORES",
        "VLLM_ASCEND_STEPQUANT_WB_CORES",
        "STEPQUANT_WB_CORES",
    ),
}


def _first_env(names: tuple[str, ...]) -> str | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip() != "":
            return raw.strip()
    return None


def _parse_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    if s == "":
        return default
    return s in ("1", "true", "yes", "on")


def _parse_int(raw: Any, default: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return int(raw)
    s = str(raw).strip()
    if s == "":
        return default
    return int(s)


def _normalize_path_str(raw: str) -> str:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path(os.path.abspath(str(p)))
    return str(p)


def mirror_env_to_vllm_whitelist() -> dict[str, str]:
    """Mirror STEPQUANT_* / VLLM_ASCEND_STEPQUANT_* env vars into ASCEND_STEPQUANT_*.

    Must be called early (e.g. inside ``plugin.register()``) before vLLM spawns
    EngineCore and TP Worker subprocesses, so custom plan paths and toggles survive
    vLLM's ``ASCEND_*`` subprocess environment whitelist without triggering
    ``Unknown vLLM environment variable`` warnings from ``vllm.envs``.
    """
    mirrored: dict[str, str] = {}
    for key, aliases in _ENV_ALIASES.items():
        canonical = aliases[0]
        val = _first_env(aliases)
        if val is None:
            continue
        if key == "plan_path":
            val = _normalize_path_str(val)
        if os.environ.get(canonical) != val:
            os.environ[canonical] = val
            mirrored[canonical] = val
    return mirrored


def _extract_additional_stepquant_overrides(
    additional_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Extract STEPQuant overrides from vllm_config.additional_config (if present)."""
    if not isinstance(additional_config, Mapping):
        return {}
    out: dict[str, Any] = {}
    nested = additional_config.get("stepquant")
    if isinstance(nested, Mapping):
        out.update(nested)
    resolved = additional_config.get("_stepquant_resolved")
    if isinstance(resolved, Mapping):
        if resolved.get("plan_path"):
            out.setdefault("plan_path", resolved["plan_path"])
        if "enabled" in resolved:
            out.setdefault("enabled", resolved["enabled"])

    key_map = {
        "stepquant_enable": "enabled",
        "stepquant_enabled": "enabled",
        "stepquant_plan": "plan_path",
        "stepquant_plan_path": "plan_path",
        "stepquant_bits": "nominal_bits",
        "stepquant_value_group_size": "value_group_size",
        "stepquant_use_ascendc": "use_ascendc",
        "stepquant_strict_plan": "strict_plan",
        "stepquant_tight_hybrid_align": "tight_hybrid_align",
        "stepquant_async_writeback": "async_writeback",
        "stepquant_fused_gating": "fused_gating",
        "stepquant_kernel_block_size": "kernel_block_size",
        "stepquant_wb_cores": "wb_cores",
    }
    for src_key, dst_key in key_map.items():
        if src_key in additional_config and additional_config[src_key] is not None:
            out[dst_key] = additional_config[src_key]
    return out


def _resolve_explicit_plan_path(raw_path: str, source_label: str) -> str:
    p = Path(raw_path).expanduser()
    if p.is_file():
        return str(p.resolve())
    if p.is_dir():
        for fname in DEFAULT_PLAN_FILENAMES:
            candidate = p / fname
            if candidate.is_file():
                return str(candidate.resolve())
        raise FileNotFoundError(
            f"{source_label} points to directory {raw_path!r}, "
            f"which contains none of {DEFAULT_PLAN_FILENAMES}."
        )
    raise FileNotFoundError(f"{source_label} does not exist: {raw_path!r}")


@dataclass(frozen=True)
class StepQuantAscendConfig:
    enabled: bool = True
    plan_path: str | None = None
    nominal_bits: int = 6
    value_group_size: int = 32
    use_ascendc: bool = True
    strict_plan: bool = False
    tight_hybrid_align: bool = True
    # Single-stream fused + fused gating is empirically faster on Ascend 910B4 (dav_c220) BF16
    # because BF16 MatMul (MIX AIC+AIV) contends with background AIV writeback; keep dual-stream
    # opt-in (ASCEND_STEPQUANT_ASYNC_WRITEBACK=1) for future 910C/A5 or W8A8 AIC-only workloads.
    async_writeback: bool = False
    fused_gating: bool = True
    kernel_block_size: int | None = None
    # Background writeback AIV core cap (only used when async_writeback=True):
    #   0  = auto (~70% of device AIV cores, e.g. 28/40 on 910B4, 33/48 on 910C)
    #  >0  = explicit AIV core cap (e.g. 24, 28, 32)
    #  <0  = uncapped (use all device AIV cores)
    wb_cores: int = 0

    def resolve_plan_path(
        self,
        model_path: str | None,
        additional_config: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Resolve STEPQuant plan path with explicit custom path priority.

        Resolution order:
          1. ``additional_config`` (``--additional-config '{"stepquant_plan": ...}'``
             or EngineCore IPC ``_stepquant_resolved.plan_path``)
          2. Environment variable (``VLLM_ASCEND_STEPQUANT_PLAN`` /
             ``ASCEND_STEPQUANT_PLAN`` / ``STEPQUANT_PLAN``)
          3. Auto-discovery inside ``model_path`` (``stepquant_plan.pt``, etc.)

        Explicit custom paths may point either to a ``.pt`` file directly or to
        a directory containing one of ``DEFAULT_PLAN_FILENAMES``.
        """
        overrides = _extract_additional_stepquant_overrides(additional_config)
        add_plan = overrides.get("plan_path")
        if isinstance(add_plan, str) and add_plan.strip():
            return _resolve_explicit_plan_path(add_plan.strip(), "additional_config.stepquant_plan")

        if self.plan_path:
            return _resolve_explicit_plan_path(
                self.plan_path,
                "ASCEND_STEPQUANT_PLAN / STEPQUANT_PLAN",
            )

        if model_path:
            model_dir = Path(model_path).expanduser()
            if model_dir.is_dir():
                for fname in DEFAULT_PLAN_FILENAMES:
                    candidate = model_dir / fname
                    if candidate.is_file():
                        return str(candidate.resolve())
        return None


_CACHED_CONFIG: StepQuantAscendConfig | None = None


def get_config(
    refresh: bool = False,
    additional_config: Mapping[str, Any] | None = None,
) -> StepQuantAscendConfig:
    global _CACHED_CONFIG
    overrides = _extract_additional_stepquant_overrides(additional_config)
    if _CACHED_CONFIG is None or refresh or overrides:
        env_plan = _first_env(_ENV_ALIASES["plan_path"])
        raw_plan = overrides.get("plan_path", env_plan)
        plan_path = str(raw_plan).strip() if isinstance(raw_plan, str) and raw_plan.strip() else None

        bits = _parse_int(overrides.get("nominal_bits", _first_env(_ENV_ALIASES["nominal_bits"])), 6)
        if bits not in (4, 6):
            raise ValueError(f"STEPQUANT_BITS must be 4 or 6, got {bits}")

        cfg = StepQuantAscendConfig(
            enabled=_parse_bool(overrides.get("enabled", _first_env(_ENV_ALIASES["enabled"])), True),
            plan_path=plan_path,
            nominal_bits=bits,
            value_group_size=_parse_int(
                overrides.get("value_group_size", _first_env(_ENV_ALIASES["value_group_size"])),
                32,
            ),
            use_ascendc=_parse_bool(
                overrides.get("use_ascendc", _first_env(_ENV_ALIASES["use_ascendc"])),
                True,
            ),
            strict_plan=_parse_bool(
                overrides.get("strict_plan", _first_env(_ENV_ALIASES["strict_plan"])),
                False,
            ),
            tight_hybrid_align=_parse_bool(
                overrides.get("tight_hybrid_align", _first_env(_ENV_ALIASES["tight_hybrid_align"])),
                True,
            ),
            async_writeback=_parse_bool(
                overrides.get("async_writeback", _first_env(_ENV_ALIASES["async_writeback"])),
                False,
            ),
            fused_gating=_parse_bool(
                overrides.get("fused_gating", _first_env(_ENV_ALIASES["fused_gating"])),
                True,
            ),
            kernel_block_size=(
                _parse_int(overrides.get("kernel_block_size", _first_env(_ENV_ALIASES["kernel_block_size"])), 0)
                or None
            ),
            wb_cores=_parse_int(
                overrides.get("wb_cores", _first_env(_ENV_ALIASES["wb_cores"])),
                0,
            ),
        )
        if not overrides:
            _CACHED_CONFIG = cfg
        return cfg
    return _CACHED_CONFIG
