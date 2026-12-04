# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Runtime configuration and automatic plan discovery for STEPQuant on vLLM-Ascend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PLAN_FILENAMES = (
    "stepquant_plan.pt",
    "qwen-stepquant6.pt",
    "stepquant6.pt",
    "qwen-stepquant4.pt",
    "stepquant4.pt",
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


@dataclass(frozen=True)
class StepQuantAscendConfig:
    enabled: bool = True
    plan_path: str | None = None
    nominal_bits: int = 6
    value_group_size: int = 32
    use_ascendc: bool = True
    strict_plan: bool = False
    tight_hybrid_align: bool = True

    def resolve_plan_path(self, model_path: str | None) -> str | None:
        if self.plan_path:
            p = Path(self.plan_path)
            if p.is_file():
                return str(p)
            raise FileNotFoundError(f"STEPQUANT_PLAN does not exist: {self.plan_path}")

        if model_path:
            model_dir = Path(model_path)
            if model_dir.is_dir():
                for fname in DEFAULT_PLAN_FILENAMES:
                    candidate = model_dir / fname
                    if candidate.is_file():
                        return str(candidate)
        return None


_CACHED_CONFIG: StepQuantAscendConfig | None = None


def get_config(refresh: bool = False) -> StepQuantAscendConfig:
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None or refresh:
        plan_env = os.environ.get("STEPQUANT_PLAN", "").strip() or None
        bits = _env_int("STEPQUANT_BITS", 6)
        if bits not in (4, 6):
            raise ValueError(f"STEPQUANT_BITS must be 4 or 6, got {bits}")
        _CACHED_CONFIG = StepQuantAscendConfig(
            enabled=_env_bool("STEPQUANT_ASCEND_ENABLE", True),
            plan_path=plan_env,
            nominal_bits=bits,
            value_group_size=_env_int("STEPQUANT_VALUE_GROUP_SIZE", 32),
            use_ascendc=_env_bool("STEPQUANT_USE_ASCENDC", True),
            strict_plan=_env_bool("STEPQUANT_STRICT_PLAN", False),
            tight_hybrid_align=_env_bool("STEPQUANT_TIGHT_HYBRID_ALIGN", True),
        )
    return _CACHED_CONFIG
