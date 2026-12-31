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
_CACHED_FLA_CONV1D: tuple[
    Callable[..., torch.Tensor],
    frozenset[str],
    bool,
    Callable[..., torch.Tensor],
    frozenset[str],
    bool,
] | None = None
_CACHED_FLA_PREFILL_OP: Any = False  # False = unprobed, None = unavailable
_CACHED_NPU_CHUNK_AVAILABLE: bool | None = None
_CACHED_EXTRACT_LAST_WIDTH: Callable[..., torch.Tensor] | None = None
_CACHED_PAD_SLOT_ID: int | None = None
_CACHED_NULL_BLOCK_ID: int | None = None
_CACHED_KV_CONNECTOR_HOOKS: tuple[
    Callable[[str], None] | None,
    Callable[[], None] | None,
    Callable[[str, list[Any]], None] | None,
] | None = None


def reset_compat_caches() -> None:
    """Reset cached capability probes (for unit tests simulating different vllm-ascend versions)."""
    global _CACHED_GATING_FN, _CACHED_CHUNK_FN, _CACHED_CONV1D_BACKEND, _CACHED_FLA_CONV1D
    global _CACHED_FLA_PREFILL_OP, _CACHED_NPU_CHUNK_AVAILABLE
    global _CACHED_EXTRACT_LAST_WIDTH, _CACHED_PAD_SLOT_ID, _CACHED_NULL_BLOCK_ID
    global _CACHED_KV_CONNECTOR_HOOKS
    _CACHED_GATING_FN = None
    _CACHED_CHUNK_FN = None
    _CACHED_CONV1D_BACKEND = None
    _CACHED_FLA_CONV1D = None
    _CACHED_FLA_PREFILL_OP = False
    _CACHED_NPU_CHUNK_AVAILABLE = None
    _CACHED_EXTRACT_LAST_WIDTH = None
    _CACHED_PAD_SLOT_ID = None
    _CACHED_NULL_BLOCK_ID = None
    _CACHED_KV_CONNECTOR_HOOKS = None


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


def get_null_block_id() -> int:
    global _CACHED_NULL_BLOCK_ID
    if _CACHED_NULL_BLOCK_ID is not None:
        return _CACHED_NULL_BLOCK_ID
    found = find_first_attr(
        (
            ("vllm.v1.attention.backends.utils", "NULL_BLOCK_ID"),
            ("vllm.attention.backends.utils", "NULL_BLOCK_ID"),
        )
    )
    _CACHED_NULL_BLOCK_ID = int(found[2]) if found is not None else 0
    return _CACHED_NULL_BLOCK_ID


def normalize_causal_cache_indices(cache_indices: torch.Tensor | None) -> torch.Tensor | None:
    """Normalize 1D or 2D GDN cache indices to one index per request (matches vllm-ascend 0.30.0)."""
    if cache_indices is None:
        return None
    if cache_indices.dim() == 1:
        return cache_indices.contiguous()
    if cache_indices.dim() == 2:
        return cache_indices[:, 0].contiguous()
    raise ValueError(f"GDN causal cache_indices must be 1D or 2D, got shape={tuple(cache_indices.shape)}")


def flatten_recurrent_state_indices(
    state_indices: torch.Tensor,
    total_tokens: int,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce 1D or 2D state indices to 1D per-token indices without CPU sync (vllm-ascend 0.30.0+).

    Handles MRV2 strided 1D views, graph-padded request rows, and 2D speculative
    ``[num_seqs, num_slots]`` state index tensors safely inside ACLGraph capture.
    """
    if state_indices.ndim == 1:
        if total_tokens > 0 and state_indices.size(0) >= total_tokens:
            return state_indices[:total_tokens]
        return state_indices
    if state_indices.ndim != 2:
        raise ValueError(f"GDN recurrent state_indices must be 1D or 2D, got shape={tuple(state_indices.shape)}")
    num_seqs, num_slots = state_indices.shape
    if total_tokens == num_seqs * num_slots:
        return state_indices.reshape(-1).contiguous()
    if query_start_loc is None:
        return state_indices.reshape(-1)[:total_tokens].contiguous()
    qsl = query_start_loc[: num_seqs + 1]
    lens = (qsl[1:] - qsl[:-1]).clamp_(min=0, max=num_slots)
    bounds = lens.cumsum(0)
    starts = bounds - lens
    token_ids = torch.arange(total_tokens, device=state_indices.device, dtype=qsl.dtype)
    seq_ids = torch.searchsorted(bounds, token_ids, right=True).clamp_(max=max(num_seqs - 1, 0))
    slot_ids = (token_ids - starts[seq_ids]).clamp_(min=0, max=max(num_slots - 1, 0))
    return state_indices[seq_ids, slot_ids].contiguous()


def get_packed_conv_weights_compat(layer: Any) -> torch.Tensor:
    """Return kernel-layout ``[W, D]`` conv1d weight, reusing 0.30.0's pre-packed parameter when present."""
    conv1d = layer.conv1d
    base_conv = getattr(conv1d, "base_layer", conv1d)
    params = getattr(base_conv, "_parameters", None)
    if isinstance(params, dict) and "ascend_conv1d_weight" in params and params["ascend_conv1d_weight"] is not None:
        return base_conv.get_parameter("ascend_conv1d_weight")
    w = conv1d.weight
    if w.ndim == 3:
        w = w.view(w.size(0), w.size(2))
    return w.transpose(0, 1).contiguous()


def split_head_first_conv_output(
    output: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert FLA head-first ``[H, T, D]`` conv1d output to sequence-major ``[1, T, H_*, D]`` views."""
    q, k, v = output.split((num_k_heads, num_k_heads, num_v_heads), dim=0)
    return (
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
    )


def rearrange_decode_qkv_compat(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split token-major ``[T, 2*K_all + V_all]`` into contiguous ``[1, T, H_*, D]`` views (0.30.0 fast path)."""
    num_tokens = mixed_qkv.shape[0]
    query, key, value = mixed_qkv.split((key_dim, key_dim, value_dim), dim=-1)
    return (
        query.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        key.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        value.contiguous().view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
    )


def _resolve_kv_connector_hooks():
    global _CACHED_KV_CONNECTOR_HOOKS
    if _CACHED_KV_CONNECTOR_HOOKS is None:
        wait_found = find_first_attr((("vllm_ascend.attention.utils", "wait_for_kv_layer_from_connector"),))
        fence_found = find_first_attr(
            (("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence", "record_attention_compute_start"),)
        )
        save_found = find_first_attr((("vllm_ascend.attention.utils", "maybe_save_kv_layer_to_connector"),))
        _CACHED_KV_CONNECTOR_HOOKS = (
            wait_found[2] if (wait_found is not None and callable(wait_found[2])) else None,
            fence_found[2] if (fence_found is not None and callable(fence_found[2])) else None,
            save_found[2] if (save_found is not None and callable(save_found[2])) else None,
        )
    return _CACHED_KV_CONNECTOR_HOOKS


def wait_for_kv_layer_from_connector_compat(prefix: str) -> None:
    wait_fn, fence_fn, _ = _resolve_kv_connector_hooks()
    if wait_fn is not None:
        wait_fn(prefix)
    if fence_fn is not None:
        fence_fn()


def maybe_save_kv_layer_to_connector_compat() -> None:
    _, _, save_fn = _resolve_kv_connector_hooks()
    if save_fn is not None:
        save_fn("", [])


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


def _filter_kwargs(
    kwargs: dict[str, Any],
    param_names: frozenset[str],
    has_varkw: bool,
) -> dict[str, Any]:
    if has_varkw:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in param_names}


def _inspect_callable_params(fn: Callable[..., Any]) -> tuple[frozenset[str], bool]:
    try:
        sig = inspect.signature(fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        return frozenset(sig.parameters.keys()), has_varkw
    except Exception:
        return frozenset(), True


def detect_conv1d_backend() -> str:
    """Detect fastest available NPU causal conv1d backend (0.30.0 fla_npu -> 0.23.0 _C_ascend -> PyTorch)."""
    global _CACHED_CONV1D_BACKEND, _CACHED_FLA_CONV1D
    if _CACHED_CONV1D_BACKEND is not None:
        return _CACHED_CONV1D_BACKEND

    # 1. vllm-ascend 0.30.0+ native Ascend C FLA conv1d (CANN 9.2.1 / fla_npu)
    fla_mod = _try_import("fla_npu.ops.ascendc")
    if fla_mod is not None:
        fn = getattr(fla_mod, "causal_conv1d_fn", None)
        upd = getattr(fla_mod, "causal_conv1d_update", None)
        if callable(fn) and callable(upd):
            fn_p, fn_vk = _inspect_callable_params(fn)
            upd_p, upd_vk = _inspect_callable_params(upd)
            _CACHED_FLA_CONV1D = (fn, fn_p, fn_vk, upd, upd_p, upd_vk)
            _CACHED_CONV1D_BACKEND = "fla_npu_ascendc"
            return _CACHED_CONV1D_BACKEND

    # 2. vllm-ascend 0.23.0 custom C++ op
    if hasattr(torch.ops, "_C_ascend") and hasattr(torch.ops._C_ascend, "npu_causal_conv1d_custom"):
        _CACHED_CONV1D_BACKEND = "c_ascend_custom"
        return _CACHED_CONV1D_BACKEND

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
    *,
    weights_transposed: bool = False,
    max_query_len: int = 1,
    head_num: int = 0,
    null_block_id: int | None = None,
) -> torch.Tensor:
    """Run causal conv1d using the best available backend (0.30.0 fla_npu -> 0.23.0 custom op -> fallback)."""
    backend = detect_conv1d_backend()
    cache_idx_1d = normalize_causal_cache_indices(cache_indices)
    null_bid = get_null_block_id() if null_block_id is None else int(null_block_id)

    if backend == "fla_npu_ascendc" and x.device.type == "npu":
        assert _CACHED_FLA_CONV1D is not None
        fn, fn_p, fn_vk, upd, upd_p, upd_vk = _CACHED_FLA_CONV1D
        w_t = conv_weights if weights_transposed else conv_weights.transpose(0, 1).contiguous()
        act_str = "silu" if activation else None
        if is_prefill:
            kw = _filter_kwargs(
                {
                    "conv_states": conv_state,
                    "query_start_loc": query_start_loc,
                    "cache_indices": cache_idx_1d,
                    "has_initial_state": initial_state_mode,
                    "activation": act_str,
                    "pad_slot_id": pad_slot_id,
                    "null_block_id": null_bid,
                    "head_num": head_num,
                },
                fn_p,
                fn_vk,
            )
            return fn(x, w_t, bias, **kw)
        out = torch.empty_like(x)
        kw = _filter_kwargs(
            {
                "bias": bias,
                "activation": act_str,
                "conv_state_indices": cache_idx_1d,
                "num_accepted_tokens": num_accepted_tokens,
                "query_start_loc": query_start_loc,
                "max_query_len": max_query_len,
                "null_block_id": null_bid,
                "out": out,
            },
            upd_p,
            upd_vk,
        )
        return upd(x, conv_state, w_t, **kw)

    if backend == "c_ascend_custom" and x.device.type == "npu":
        w_t = conv_weights if weights_transposed else conv_weights.transpose(0, 1)
        out = torch.empty_like(x)
        torch.ops._C_ascend.npu_causal_conv1d_custom(
            out,
            x,
            w_t,
            conv_state=conv_state,
            bias_opt=bias,
            query_start_loc_opt=query_start_loc,
            cache_indices_opt=cache_idx_1d,
            initial_state_mode_opt=initial_state_mode if is_prefill else None,
            num_accepted_tokens_opt=num_accepted_tokens,
            activation_mode=1 if activation else 0,
            pad_slot_id=pad_slot_id,
            run_mode=0 if is_prefill else 1,
        )
        return out

    w_dw = conv_weights.transpose(0, 1).contiguous() if weights_transposed else conv_weights
    return _causal_conv1d_pytorch_fallback(
        x=x,
        conv_weights=w_dw,
        conv_state=conv_state,
        bias=bias,
        query_start_loc=query_start_loc,
        cache_indices=cache_idx_1d,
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
# Prefill chunk_gated_delta_rule compatibility (0.30.0 FLA / CANN 9.2.1 fused
# + 0.23.0 Triton fallback; ALWAYS uses [N, H_v, K, V] state contract!)
# ---------------------------------------------------------------------------
def _get_fla_gdn_prefill_op_compat() -> Any:
    global _CACHED_FLA_PREFILL_OP
    if _CACHED_FLA_PREFILL_OP is not False:
        return _CACHED_FLA_PREFILL_OP
    fla_mod = _try_import("fla_npu.ops.ascendc")
    op = getattr(fla_mod, "chunk_gated_delta_rule_fwd", None) if fla_mod is not None else None
    _CACHED_FLA_PREFILL_OP = op if callable(op) else None
    return _CACHED_FLA_PREFILL_OP


def _supports_fla_gdn_prefill_hw() -> bool:
    hp = find_first_attr((("vllm_ascend.device.hardware_profile", "get_current_hardware_profile"),))
    hc = find_first_attr((("vllm_ascend.device.hardware_profile", "HardwareCapability"),))
    if hp is None or hc is None:
        return True
    cap = getattr(hc[2], "FLA_GDN_PREFILL", None)
    if cap is None:
        return True
    try:
        return bool(hp[2]().supports(cap))
    except Exception:
        return False


def _probe_npu_fused_chunk_compat() -> bool:
    global _CACHED_NPU_CHUNK_AVAILABLE
    if _CACHED_NPU_CHUNK_AVAILABLE is not None:
        return _CACHED_NPU_CHUNK_AVAILABLE
    gdn_cls_found = find_first_attr((("vllm_ascend.ops.gdn", "AscendGatedDeltaNetAttention"),))
    if gdn_cls_found is not None and hasattr(gdn_cls_found[2], "_probe_fused_chunk"):
        try:
            _CACHED_NPU_CHUNK_AVAILABLE = bool(gdn_cls_found[2]._probe_fused_chunk())
            return _CACHED_NPU_CHUNK_AVAILABLE
        except Exception:
            pass
    _CACHED_NPU_CHUNK_AVAILABLE = False
    return False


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
    pcp_world_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run GDN prefill across 0.30.0 fused AscendC/CANN 9.2.1 & 0.23.0 Triton backends.

    Layout contract (invariant across all backends):
      - ``initial_state``: ``[N, H_v, K, V]`` FP32 (from ``stepquant_decode_state``)
      - returns ``(out [1, T, H_v, V], final_state [N, H_v, K, V])``.
    """
    scale = float(k.shape[-1] ** -0.5)

    # Tier 1: vllm-ascend 0.30.0 FLA NPU Ascend C prefill (FP32 state, host metadata)
    if (
        pcp_world_size == 1
        and q.device.type == "npu"
        and prebuilt_meta is not None
        and getattr(prebuilt_meta, "cu_seqlens_host", None) is not None
        and getattr(prebuilt_meta, "chunk_indices_chunk64_host", None) is not None
        and _supports_fla_gdn_prefill_hw()
    ):
        fla_op = _get_fla_gdn_prefill_op_compat()
        dev_op_found = find_first_attr((("vllm_ascend.device.device_op", "DeviceOperator"),))
        if (
            fla_op is not None
            and dev_op_found is not None
            and hasattr(dev_op_found[2], "fla_gdn_prefill")
        ):
            # DeviceOperator.fla_gdn_prefill expects & returns [N, H_v, V, K] (ssm_state layout)
            init_vk = initial_state.transpose(-1, -2).contiguous()
            out, final_vk = dev_op_found[2].fla_gdn_prefill(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=init_vk,
                scale=scale,
                prebuilt_meta=prebuilt_meta,
                fused_fwd=fla_op,
            )
            return out, final_vk.transpose(-1, -2).contiguous()

    # Tier 2: vllm-ascend 0.30.0 CANN 9.2.1 fused npu_chunk_gated_delta_rule
    if pcp_world_size == 1 and q.device.type == "npu" and _probe_npu_fused_chunk_compat():
        gdn_cls_found = find_first_attr((("vllm_ascend.ops.gdn", "AscendGatedDeltaNetAttention"),))
        if gdn_cls_found is not None and hasattr(gdn_cls_found[2], "_chunk_gated_delta_rule_fused"):
            init_vk = initial_state.transpose(-1, -2).contiguous()
            out, final_vk = gdn_cls_found[2]._chunk_gated_delta_rule_fused(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=init_vk,
                cu_seqlens=cu_seqlens,
                scale=scale,
            )
            return out, final_vk.transpose(-1, -2).contiguous()

    # Tier 3: Triton chunk_gated_delta_rule (0.23.0 default, PCP > 1, CPU / fallback)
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
        param_names, has_varkw = _inspect_callable_params(fn)
        _CACHED_CHUNK_FN = (fn, param_names, has_varkw)

    fn, param_names, has_varkw = _CACHED_CHUNK_FN
    # Guard against 0.30.0 AscendGDNHostMetadataBuilder leaving device chunk tensors as None!
    effective_prebuilt_meta = prebuilt_meta
    if (
        effective_prebuilt_meta is not None
        and hasattr(effective_prebuilt_meta, "chunk_indices_chunk64")
        and getattr(effective_prebuilt_meta, "chunk_indices_chunk64", None) is None
    ):
        effective_prebuilt_meta = None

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
        "prebuilt_meta": effective_prebuilt_meta,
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
