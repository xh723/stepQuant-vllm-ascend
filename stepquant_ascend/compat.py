# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Version-agnostic compatibility layer for vLLM and vLLM-Ascend (0.23.0 .. 0.30.0+).

All interactions with vLLM / vLLM-Ascend internal modules, custom ops, and metadata
structures are isolated here behind cached capability probing and signature inspection.
No module path or operator signature is pinned to a single vllm-ascend release.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F

from .logging_utils import get_logger

logger = get_logger(__name__)

# Cached runtime resolutions (populated once outside ACLGraph capture -> zero replay overhead)
_CACHED_GATING_FN: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_CACHED_CHUNK_FN: tuple[Callable[..., Any], frozenset[str], bool] | None = None
_CACHED_CONV1D_BACKEND: str | None = None
_CACHED_EXTRACT_LAST_WIDTH: Callable[..., torch.Tensor] | None = None
_CACHED_PAD_SLOT_ID: int | None = None


def reset_compat_caches() -> None:
    """Reset cached capability probes (for unit tests simulating different vllm-ascend versions)."""
    global _CACHED_GATING_FN, _CACHED_CHUNK_FN, _CACHED_CONV1D_BACKEND
    global _CACHED_EXTRACT_LAST_WIDTH, _CACHED_PAD_SLOT_ID
    _CACHED_GATING_FN = None
    _CACHED_CHUNK_FN = None
    _CACHED_CONV1D_BACKEND = None
    _CACHED_EXTRACT_LAST_WIDTH = None
    _CACHED_PAD_SLOT_ID = None


def detect_vllm_ascend_version() -> str:
    """Return installed vllm-ascend version string for diagnostics only (never version-gated)."""
    try:
        import vllm_ascend

        ver = getattr(vllm_ascend, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version("vllm-ascend")
    except Exception:
        return "unknown"


def _try_import(mod_name: str) -> ModuleType | None:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def find_first_attr(
    candidates: Sequence[tuple[str, str]],
) -> tuple[ModuleType, str, Any] | None:
    """Locate the first importable ``(module, attr_name, value)`` from candidate pairs."""
    for mod_name, attr_name in candidates:
        mod = _try_import(mod_name)
        if mod is not None and hasattr(mod, attr_name):
            return mod, attr_name, getattr(mod, attr_name)
    return None


def rebind_loaded_symbol_references(
    prefixes: Sequence[str],
    attr_name: str,
    old_obj: Any,
    new_obj: Any,
) -> list[str]:
    """Update modules already loaded under ``prefixes`` that imported ``old_obj`` by value."""
    rebound: list[str] = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if not any(mod_name == p or mod_name.startswith(f"{p}.") for p in prefixes):
            continue
        try:
            cur = getattr(mod, attr_name, None)
        except Exception:
            continue
        if cur is old_obj:
            try:
                setattr(mod, attr_name, new_obj)
                rebound.append(mod_name)
            except Exception:
                pass
    return rebound


def resolve_platform_class() -> type | None:
    """Resolve active NPU platform class without pinning ``vllm_ascend.platform.NPUPlatform``."""
    try:
        from vllm.platforms import current_platform

        if current_platform is not None:
            return type(current_platform)
    except Exception:
        pass

    found = find_first_attr(
        (
            ("vllm_ascend.platform", "NPUPlatform"),
            ("vllm_ascend.platforms.npu", "NPUPlatform"),
        )
    )
    return found[2] if found is not None else None


def resolve_adapt_patch_targets() -> list[tuple[ModuleType, str, Callable[..., Any]]]:
    """Find all candidate ``adapt_patch`` functions across vllm-ascend releases."""
    targets: list[tuple[ModuleType, str, Callable[..., Any]]] = []
    seen_ids: set[int] = set()
    for mod_name, attr in (
        ("vllm_ascend.utils", "adapt_patch"),
        ("vllm_ascend.patch", "adapt_patch"),
        ("vllm_ascend.patch.platform", "adapt_patch"),
        ("vllm_ascend.patch.worker", "adapt_patch"),
    ):
        mod = _try_import(mod_name)
        if mod is None:
            continue
        fn = getattr(mod, attr, None)
        if callable(fn) and id(fn) not in seen_ids:
            seen_ids.add(id(fn))
            targets.append((mod, attr, fn))
    return targets


def resolve_customop_register_targets() -> list[tuple[ModuleType, str, Callable[..., Any]]]:
    """Find worker custom-op registration hooks across vllm-ascend releases."""
    targets: list[tuple[ModuleType, str, Callable[..., Any]]] = []
    seen_ids: set[int] = set()
    for mod_name, attr in (
        ("vllm_ascend.utils", "register_ascend_customop"),
        ("vllm_ascend.ops", "register_ascend_customop"),
        ("vllm_ascend.ops.register_custom_ops", "register_ascend_customop"),
        ("vllm_ascend.ops.register_custom_ops", "register_dummy_fusion_op"),
    ):
        mod = _try_import(mod_name)
        if mod is None:
            continue
        fn = getattr(mod, attr, None)
        if callable(fn) and id(fn) not in seen_ids:
            seen_ids.add(id(fn))
            targets.append((mod, attr, fn))
    return targets


def resolve_gdn_base_class() -> type | None:
    """Locate vLLM's base GatedDeltaNetAttention class across vLLM versions."""
    found = find_first_attr(
        (
            ("vllm.model_executor.layers.mamba.gdn.base", "GatedDeltaNetAttention"),
            ("vllm.model_executor.layers.mamba.gdn", "GatedDeltaNetAttention"),
            ("vllm.model_executor.layers.mamba.gated_delta_net", "GatedDeltaNetAttention"),
            ("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", "GatedDeltaNetAttention"),
        )
    )
    return found[2] if found is not None else None


def _walk_subclasses(cls: type) -> list[type]:
    out: list[type] = []
    stack = list(cls.__subclasses__())
    seen: set[type] = set()
    while stack:
        sub = stack.pop()
        if sub in seen:
            continue
        seen.add(sub)
        out.append(sub)
        stack.extend(sub.__subclasses__())
    return out


def discover_gdn_attention_classes() -> tuple[type | None, list[type]]:
    """Discover base and all concrete GDN attention classes (version-agnostic).

    Walks ``GatedDeltaNetAttention.__subclasses__()`` recursively AND probes known
    module paths across vLLM / vLLM-Ascend releases so renamed 0.30.0+ subclasses
    are discovered automatically.
    """
    base_cls = resolve_gdn_base_class()
    classes: list[type] = []
    seen: set[type] = set()

    def _add(c: Any) -> None:
        if isinstance(c, type) and c not in seen:
            seen.add(c)
            classes.append(c)

    # Probe known modules across 0.23.0 .. 0.30.0+ (silently ignore missing ones)
    for mod_name, attr_name in (
        ("vllm_ascend.ops.gdn", "AscendGatedDeltaNetAttention"),
        ("vllm_ascend.ops.mamba.gdn", "AscendGatedDeltaNetAttention"),
        ("vllm_ascend.ops.fla.gdn", "AscendGatedDeltaNetAttention"),
        ("vllm_ascend.models.layers.gdn", "AscendGatedDeltaNetAttention"),
        ("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", "QwenGatedDeltaNetAttention"),
        ("vllm.model_executor.layers.mamba.gdn", "QwenGatedDeltaNetAttention"),
    ):
        mod = _try_import(mod_name)
        if mod is not None and hasattr(mod, attr_name):
            _add(getattr(mod, attr_name))

    if base_cls is not None:
        for sub in _walk_subclasses(base_cls):
            _add(sub)

    return base_cls, classes


def get_dtype_size_bytes(dtype: torch.dtype) -> int:
    """Return byte size of a torch.dtype without depending on vllm.utils.torch_utils."""
    return int(torch.empty((), dtype=dtype).element_size())


def str_to_torch_dtype(name: str, fallback: torch.dtype = torch.bfloat16) -> torch.dtype:
    """Resolve a vLLM cache_dtype string to a torch.dtype without version pinning."""
    key = str(name).strip().lower()
    if key == "auto":
        return fallback
    table = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
        "int8": torch.int8,
        "uint8": torch.uint8,
    }
    if key in table:
        return table[key]
    for fp8_name in ("float8_e4m3fn", "float8_e5m2"):
        if hasattr(torch, fp8_name) and key in (fp8_name, "fp8", "fp8_e4m3", "fp8_e5m2"):
            if key in ("fp8", "fp8_e4m3", "float8_e4m3fn") and hasattr(torch, "float8_e4m3fn"):
                return torch.float8_e4m3fn
            if key in ("fp8_e5m2", "float8_e5m2") and hasattr(torch, "float8_e5m2"):
                return torch.float8_e5m2
    try:
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

        if name in STR_DTYPE_TO_TORCH_DTYPE:
            return STR_DTYPE_TO_TORCH_DTYPE[name]
    except Exception:
        pass
    raise ValueError(f"[stepquant-ascend] Unsupported cache_dtype string: {name!r}")


def get_pad_slot_id() -> int:
    global _CACHED_PAD_SLOT_ID
    if _CACHED_PAD_SLOT_ID is not None:
        return _CACHED_PAD_SLOT_ID
    found = find_first_attr(
        (
            ("vllm.v1.attention.backends.utils", "PAD_SLOT_ID"),
            ("vllm.attention.backends.utils", "PAD_SLOT_ID"),
        )
    )
    _CACHED_PAD_SLOT_ID = int(found[2]) if found is not None else -1
    return _CACHED_PAD_SLOT_ID


def get_pcp_group_compat() -> tuple[int, Any]:
    """Return ``(pcp_world_size, pcp_group)`` safely even if PCP is absent in future vLLM."""
    try:
        from vllm.distributed import get_pcp_group

        grp = get_pcp_group()
        return int(getattr(grp, "world_size", 1)), grp
    except Exception:
        return 1, None


def resolve_kernel_block_size(vllm_config: Any, override: int | None = None) -> int:
    """Determine Ascend attention kernel block granularity (default 128, version-agnostic)."""
    if override is not None and override > 0:
        return int(override)
    # Check if platform exposes a preferred block size (e.g. future 0.30.0 API)
    try:
        from vllm.platforms import current_platform

        for attr in ("get_default_block_size", "default_block_size", "kernel_block_size"):
            val = getattr(current_platform, attr, None)
            if callable(val):
                try:
                    res = val(vllm_config) if len(inspect.signature(val).parameters) >= 1 else val()
                    if isinstance(res, int) and res > 0:
                        return res
                except Exception:
                    pass
            elif isinstance(val, int) and val > 0:
                return val
    except Exception:
        pass
    return 128


def resolve_model_cls_compat(model_config: Any) -> type | None:
    """Resolve model class via vLLM ModelRegistry across API variants."""
    try:
        from vllm.model_executor.models import ModelRegistry

        sig = inspect.signature(ModelRegistry.resolve_model_cls)
        if "model_config" in sig.parameters:
            cls, _ = ModelRegistry.resolve_model_cls(
                model_config.architecture,
                model_config=model_config,
            )
            return cls
        cls, _ = ModelRegistry.resolve_model_cls(model_config.architecture)
        return cls
    except Exception:
        return None


# ---------------------------------------------------------------------------
# GDN Gating compatibility (Prefill / non-fused fallback)
# ---------------------------------------------------------------------------
def fused_gdn_gating_pytorch(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 GDN gating (zero external op dependency, matches CANN/Triton bit-for-bit)."""
    a_f = a.float()
    b_f = b.float()
    A_log_f = A_log.float()
    dt_bias_f = dt_bias.float()
    x = a_f + dt_bias_f.unsqueeze(0)
    beta_x = beta * x
    softplus_x = torch.where(
        beta_x <= threshold,
        (1.0 / beta) * torch.log1p(torch.exp(beta_x.clamp(max=threshold))),
        x,
    )
    g = (-torch.exp(A_log_f).unsqueeze(0) * softplus_x).unsqueeze(0)
    beta_out = torch.sigmoid(b_f).to(b.dtype).unsqueeze(0)
    return g, beta_out


def fused_gdn_gating_compat(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch GDN gating using whichever backend is installed (cached on first call)."""
    global _CACHED_GATING_FN
    if _CACHED_GATING_FN is None:
        # 1. vllm_ascend DeviceOperator.fused_gdn_gating (0.23.0 ..)
        found = find_first_attr((("vllm_ascend.device.device_op", "DeviceOperator"),))
        if found is not None and hasattr(found[2], "fused_gdn_gating"):
            _CACHED_GATING_FN = found[2].fused_gdn_gating
        # 2. Direct _C_ascend op
        elif hasattr(torch.ops, "_C_ascend") and hasattr(torch.ops._C_ascend, "npu_fused_gdn_gating"):
            def _op_gating(A_l, a_t, b_t, dt_b):
                return torch.ops._C_ascend.npu_fused_gdn_gating(A_l, a_t, b_t, dt_b.to(A_l.dtype))

            _CACHED_GATING_FN = _op_gating
        # 3. Upstream vLLM fused_gdn_gating
        else:
            up = find_first_attr(
                (
                    ("vllm.model_executor.layers.mamba.gdn.fused_gdn_gating", "fused_gdn_gating"),
                    ("vllm.model_executor.models.qwen3_next", "fused_gdn_gating"),
                )
            )
            _CACHED_GATING_FN = up[2] if up is not None else fused_gdn_gating_pytorch

    try:
        return _CACHED_GATING_FN(A_log, a, b, dt_bias)
    except Exception:
        # Safe fallback if a new version changes signature or tensor dtype expectations
        _CACHED_GATING_FN = fused_gdn_gating_pytorch
        return fused_gdn_gating_pytorch(A_log, a, b, dt_bias)


# ---------------------------------------------------------------------------
# Causal Conv1d compatibility (0.23.0 _C_ascend, torch_npu native, vLLM, PyTorch)
# ---------------------------------------------------------------------------
def _causal_conv1d_pytorch_fallback(
    x: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    initial_state_mode: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    activation: bool,
    pad_slot_id: int,
    is_prefill: bool,
) -> torch.Tensor:
    """Exact PyTorch fallback for causal conv1d (used when custom ops are absent or in CPU tests)."""
    # x: [T, D], conv_weights: [D, W], conv_state: [num_blocks, W-1, D] (or [num_blocks, D, W-1])
    t_len, dim = x.shape
    width = conv_weights.shape[1]
    state_len = width - 1
    out = torch.empty_like(x)
    w_f = conv_weights.float()
    b_f = bias.float() if bias is not None else None
    state_is_len_first = (conv_state.ndim == 3 and conv_state.shape[1] == state_len and conv_state.shape[2] == dim)

    if query_start_loc is not None and query_start_loc.numel() >= 2:
        qsl = query_start_loc.detach().cpu().tolist()
        num_seqs = len(qsl) - 1
    else:
        qsl = list(range(t_len + 1))
        num_seqs = t_len

    idx_list = cache_indices.detach().cpu().tolist() if cache_indices is not None else list(range(num_seqs))
    init_list = initial_state_mode.detach().cpu().tolist() if initial_state_mode is not None else None
    acc_list = num_accepted_tokens.detach().cpu().tolist() if num_accepted_tokens is not None else None

    for s_i in range(num_seqs):
        s0, s1 = int(qsl[s_i]), int(qsl[s_i + 1])
        if s1 <= s0:
            continue
        if s0 >= t_len:
            break
        s1 = min(s1, t_len)
        slot_idx = s_i if len(idx_list) == num_seqs else (s0 if acc_list is None else s0 + int(acc_list[s_i]) - 1)
        slot = int(idx_list[slot_idx]) if slot_idx < len(idx_list) else pad_slot_id
        x_seq = x[s0:s1].float()  # [L, D]
        if slot == pad_slot_id or slot < 0 or slot >= conv_state.shape[0]:
            out[s0:s1] = 0
            continue

        use_init = (not is_prefill) or (init_list is not None and bool(init_list[s_i]))
        if use_init:
            st = conv_state[slot].float()
            prev = st if state_is_len_first else st.transpose(0, 1)  # [W-1, D]
        else:
            prev = torch.zeros((state_len, dim), dtype=torch.float32, device=x.device)

        cat = torch.cat([prev, x_seq], dim=0)  # [L + W - 1, D]
        # Depthwise 1D conv along sequence axis
        y = torch.zeros_like(x_seq)
        for k in range(width):
            y = y + cat[k : k + (s1 - s0)] * w_f[:, k].unsqueeze(0)
        if b_f is not None:
            y = y + b_f.unsqueeze(0)
        if activation:
            y = F.silu(y)
        out[s0:s1] = y.to(x.dtype)

        new_prev = cat[-state_len:].to(conv_state.dtype)
        if state_is_len_first:
            conv_state[slot].copy_(new_prev)
        else:
            conv_state[slot].copy_(new_prev.transpose(0, 1))
    return out


def _detect_conv1d_backend() -> str:
    global _CACHED_CONV1D_BACKEND
    if _CACHED_CONV1D_BACKEND is not None:
        return _CACHED_CONV1D_BACKEND
    if hasattr(torch.ops, "_C_ascend") and hasattr(torch.ops._C_ascend, "npu_causal_conv1d_custom"):
        _CACHED_CONV1D_BACKEND = "c_ascend_custom"
    else:
        _CACHED_CONV1D_BACKEND = "pytorch_fallback"
    return _CACHED_CONV1D_BACKEND


def run_causal_conv1d_compat(
    x: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    initial_state_mode: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    activation: bool,
    pad_slot_id: int,
    is_prefill: bool,
) -> torch.Tensor:
    """Run causal conv1d using the best available backend (0.23.0 custom op -> fallback)."""
    backend = _detect_conv1d_backend()
    if backend == "c_ascend_custom" and x.device.type == "npu":
        out = torch.empty_like(x)
        torch.ops._C_ascend.npu_causal_conv1d_custom(
            out,
            x,
            conv_weights.transpose(0, 1),
            conv_state=conv_state,
            bias_opt=bias,
            query_start_loc_opt=query_start_loc,
            cache_indices_opt=cache_indices,
            initial_state_mode_opt=initial_state_mode if is_prefill else None,
            num_accepted_tokens_opt=num_accepted_tokens,
            activation_mode=1 if activation else 0,
            pad_slot_id=pad_slot_id,
            run_mode=0 if is_prefill else 1,
        )
        return out
    return _causal_conv1d_pytorch_fallback(
        x=x,
        conv_weights=conv_weights,
        conv_state=conv_state,
        bias=bias,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        initial_state_mode=initial_state_mode,
        num_accepted_tokens=num_accepted_tokens,
        activation=activation,
        pad_slot_id=pad_slot_id,
        is_prefill=is_prefill,
    )


def extract_last_width_compat(
    x_t: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_len: int,
) -> torch.Tensor:
    """Extract trailing ``state_len`` columns per sequence for PCP conv-state exchange."""
    global _CACHED_EXTRACT_LAST_WIDTH
    if _CACHED_EXTRACT_LAST_WIDTH is None:
        found = find_first_attr(
            (
                ("vllm_ascend.ops.triton.mamba.causal_conv1d", "extract_last_width"),
                ("vllm_ascend.ops.mamba.causal_conv1d", "extract_last_width"),
                ("vllm.model_executor.layers.mamba.ops.causal_conv1d", "extract_last_width"),
            )
        )
        if found is not None and callable(found[2]):
            _CACHED_EXTRACT_LAST_WIDTH = found[2]
        else:
            def _fallback_extract(xt: torch.Tensor, qsl: torch.Tensor, slen: int) -> torch.Tensor:
                qsl_cpu = qsl.detach().cpu().tolist()
                num_seqs = max(0, len(qsl_cpu) - 1)
                dim = xt.shape[0]
                res = torch.zeros((num_seqs, dim, slen), dtype=xt.dtype, device=xt.device)
                for i in range(num_seqs):
                    s0, s1 = int(qsl_cpu[i]), int(qsl_cpu[i + 1])
                    take = min(slen, max(0, s1 - s0))
                    if take > 0:
                        res[i, :, slen - take :] = xt[:, s1 - take : s1]
                return res

            _CACHED_EXTRACT_LAST_WIDTH = _fallback_extract
    return _CACHED_EXTRACT_LAST_WIDTH(x_t, query_start_loc, state_len)


# ---------------------------------------------------------------------------
# Prefill chunk_gated_delta_rule compatibility (signature-filtered across 0.23..0.30+)
# ---------------------------------------------------------------------------
def run_chunk_gated_delta_rule_compat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    prebuilt_meta: Any = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke chunk_gated_delta_rule with signature-filtered kwargs across vLLM/vllm-ascend releases."""
    global _CACHED_CHUNK_FN
    if _CACHED_CHUNK_FN is None:
        found = find_first_attr(
            (
                ("vllm_ascend.ops.triton.fla.chunk", "chunk_gated_delta_rule"),
                ("vllm_ascend.ops.fla.chunk", "chunk_gated_delta_rule"),
                ("vllm.model_executor.layers.fla.ops.chunk", "chunk_gated_delta_rule"),
                ("vllm.model_executor.layers.fla.ops", "chunk_gated_delta_rule"),
                ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
            )
        )
        if found is None or not callable(found[2]):
            raise ImportError(
                "[stepquant-ascend] Could not locate chunk_gated_delta_rule in vllm_ascend, vllm, or fla."
            )
        fn = found[2]
        sig = inspect.signature(fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        _CACHED_CHUNK_FN = (fn, frozenset(sig.parameters.keys()), has_varkw)

    fn, param_names, has_varkw = _CACHED_CHUNK_FN
    kwargs: dict[str, Any] = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": initial_state,
        "output_final_state": True,
        "cu_seqlens": cu_seqlens,
    }
    optional_kwargs = {
        "prebuilt_meta": prebuilt_meta,
        "head_first": False,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
    }
    for key, val in optional_kwargs.items():
        if has_varkw or key in param_names:
            kwargs[key] = val
    return fn(**kwargs)


# ---------------------------------------------------------------------------
# Metadata accessors (resilient across nested 0.23.0 & flattened 0.30.0+ metadata)
# ---------------------------------------------------------------------------
def get_decode_conv1d_meta(attn_metadata: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(query_start_loc, cache_indices)`` for non-spec decode conv1d."""
    dec_meta = getattr(attn_metadata, "non_spec_decode_metadata", None)
    conv_meta = getattr(dec_meta, "causal_conv1d", None) if dec_meta is not None else None
    if conv_meta is not None:
        return getattr(conv_meta, "query_start_loc", None), getattr(conv_meta, "cache_indices", None)
    return (
        getattr(attn_metadata, "non_spec_query_start_loc", None),
        getattr(attn_metadata, "non_spec_state_indices_tensor", None),
    )


def get_prefill_conv1d_meta(
    attn_metadata: Any,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(query_start_loc, cache_indices, initial_state_mode)`` for non-spec prefill conv1d."""
    pf_meta = getattr(attn_metadata, "non_spec_prefill_metadata", None)
    conv_meta = getattr(pf_meta, "causal_conv1d", None) if pf_meta is not None else None
    if conv_meta is not None:
        return (
            getattr(conv_meta, "query_start_loc", None),
            getattr(conv_meta, "cache_indices", None),
            getattr(conv_meta, "initial_state_mode", None),
        )
    return (
        getattr(attn_metadata, "non_spec_query_start_loc", None)
        or getattr(attn_metadata, "prefill_query_start_loc", None),
        getattr(attn_metadata, "non_spec_state_indices_tensor", None)
        or getattr(attn_metadata, "prefill_state_indices", None),
        getattr(attn_metadata, "has_initial_state", None)
        or getattr(attn_metadata, "prefill_has_initial_state", None),
    )


def get_spec_conv1d_meta(
    attn_metadata: Any,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(query_start_loc, cache_indices, num_accepted_tokens)`` for spec decode conv1d."""
    spec_meta = getattr(attn_metadata, "spec_decode_metadata", None)
    conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
    if conv_meta is not None:
        return (
            getattr(conv_meta, "query_start_loc", None),
            getattr(conv_meta, "cache_indices", None),
            getattr(conv_meta, "num_accepted_tokens", None),
        )
    return (
        getattr(attn_metadata, "spec_query_start_loc", None),
        getattr(attn_metadata, "spec_state_indices_tensor", None),
        getattr(attn_metadata, "num_accepted_tokens", None),
    )


def get_actual_seq_lengths(attn_metadata: Any, is_spec: bool = False) -> torch.Tensor:
    """Retrieve ``actual_seq_lengths`` for decode or spec-decode across metadata layouts."""
    if is_spec:
        spec_meta = getattr(attn_metadata, "spec_decode_metadata", None)
        asl = getattr(spec_meta, "actual_seq_lengths", None) if spec_meta is not None else None
        if asl is not None:
            return asl
        asl = getattr(attn_metadata, "spec_actual_seq_lengths", None)
        if asl is not None:
            return asl
    else:
        dec_meta = getattr(attn_metadata, "non_spec_decode_metadata", None)
        asl = getattr(dec_meta, "actual_seq_lengths", None) if dec_meta is not None else None
        if asl is not None:
            return asl
        asl = getattr(attn_metadata, "non_spec_actual_seq_lengths", None)
        if asl is not None:
            return asl

    # Universal fallback: synthesize [0, 1, 1, ..., 1] from num_decodes if a future version drops it
    num_dec = int(getattr(attn_metadata, "num_decodes", 0))
    ref_t = getattr(attn_metadata, "non_spec_state_indices_tensor", None)
    dev = ref_t.device if isinstance(ref_t, torch.Tensor) else torch.device("cpu")
    res = torch.ones((num_dec + 1,), dtype=torch.int32, device=dev)
    res[0] = 0
    return res


def get_prefill_chunk_meta(attn_metadata: Any) -> Any:
    pf_meta = getattr(attn_metadata, "non_spec_prefill_metadata", None)
    return getattr(pf_meta, "chunk", None) if pf_meta is not None else None


def iter_mamba_config_patch_modules() -> Iterable[ModuleType]:
    """Yield any loaded vllm_ascend module that defines ``verify_and_update_config``."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("vllm_ascend"):
            continue
        if "mamba" in mod_name and hasattr(mod, "verify_and_update_config"):
            yield mod
