# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Logging helper that binds into vLLM's logger hierarchy when running under vLLM."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger visible under vLLM's logging configuration.

    vLLM configures handlers on the ``vllm`` root logger; loggers outside that
    hierarchy have INFO messages filtered out during ``vllm serve``. Using
    ``vllm.logger.init_logger("vllm.<name>")`` makes STEPQuant INFO/WARNING
    diagnostics show up consistently in API server, EngineCore, and Worker logs.
    """
    try:
        from vllm.logger import init_logger

        vllm_name = name if name.startswith("vllm.") else f"vllm.{name}"
        return init_logger(vllm_name)
    except Exception:
        return logging.getLogger(name)
