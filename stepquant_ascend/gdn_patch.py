# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Version-agnostic worker-level Gated DeltaNet attention patch for STEPQuant on vLLM-Ascend.

Supports vLLM-Ascend 0.23.0 .. 0.30.0+ without hardcoded version dependencies:
  - All vLLM / vLLM-Ascend operator & metadata interactions route through ``compat.py``.
  - Automatically patches all existing and future subclasses of ``GatedDeltaNetAttention``
    via recursive ``__subclasses__()`` discovery + ``__init_subclass__`` hook.
  - Fuses GDN gating (``A_log``, ``a``, ``b``, ``dt_bias``) and Q/K L2 normalization
    directly into our Ascend C decode kernels (eliminates 48 gating launches/step).
  - Dual-stream asynchronous writeback (``ASCEND_STEPQUANT_ASYNC_WRITEBACK=1``):
    runs ``stepquant_recurrent_readout`` on the main stream and overlaps integer-head
    ``stepquant_recurrent_writeback`` on a dedicated NPU stream with ``out_proj`` / ``MLP``
    AIC Cube GEMMs, strictly joining before the next GDN layer and before graph exit.
"""

from __future__ import annotations

from typing import Any

import torch

from .calibration import extract_layer_index
from .compat import (
    detect_conv1d_backend,
    discover_gdn_attention_classes,
    extract_last_width_compat,
    flatten_recurrent_state_indices,
    fused_gdn_gating_compat,
    get_actual_seq_lengths,
    get_decode_conv1d_meta,
    get_null_block_id,
    get_packed_conv_weights_compat,
    get_pad_slot_id,
    get_pcp_group_compat,
    get_prefill_chunk_meta,
    get_prefill_conv1d_meta,
    get_spec_conv1d_meta,
    maybe_save_kv_layer_to_connector_compat,
    normalize_causal_cache_indices,
    rearrange_decode_qkv_compat,
    run_causal_conv1d_compat,
    run_chunk_gated_delta_rule_compat,
    split_head_first_conv_output,
    wait_for_kv_layer_from_connector_compat,
)
from .config import get_config
from .layout import AscendPageLayout, build_ascend_page_layout
from .logging_utils import get_logger
from .mamba_config_patch import StepQuantRuntimeContext, ensure_runtime_context, get_active_context
from .ops import (
    compute_decay_stride,
    get_device_aiv_num,
    has_dual_stream_ops,
    load_ascendc_extension,
    stepquant_decode_state,
    stepquant_encode_state,
    stepquant_recurrent_gdn,
    stepquant_recurrent_readout,
    stepquant_recurrent_writeback,
)

logger = get_logger(__name__)

_INSTALLED = False
_LOGGED_ACTIVE_WORKER = False
_LOGGED_NON_UINT8_FALLBACK = False
_SEEN_LOCAL_GDN_LAYERS: set[int] = set()


class _AsyncWritebackCoordinator:
    """Per-device single auxiliary NPU stream + 4 MiB static scratch for dual-stream overlap.

    Allocated once outside ACLGraph capture (during profile run) so capture & replay
    perform ZERO stream creation and ZERO dynamic scratch allocations.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream: Any = torch.npu.Stream(device=device) if device.type == "npu" else None
        self.cap: int = 0
        self.h_k: int = 0
        self.h_v: int = 0
        self.decay_stride: int = 0
        self.delta_buf: torch.Tensor | None = None
        self.k_norm_buf: torch.Tensor | None = None
        self.decay_buf: torch.Tensor | None = None
        self.has_pending: bool = False
        self.pending_keepalive: tuple[torch.Tensor, ...] | None = None
        self.staged_wb: dict[str, Any] | None = None
        self._resolved_wb_cores: int | None = None

    def resolve_wb_cores(self, cfg_wb_cores: int) -> int:
        """Resolve effective AIV core cap for background writeback.

        - ``cfg_wb_cores < 0``: uncapped (0 -> all device AIV cores)
        - ``cfg_wb_cores > 0``: explicit cap (e.g. 24, 28, 32)
        - ``cfg_wb_cores == 0`` (auto): ~70% of device AIV cores (e.g. 28/40 on 910B4,
          33/48 on 910C), leaving ~30% free AIV cores so main-stream RMSNorm/SwiGLU never stall!
        """
        if cfg_wb_cores < 0:
            return 0
        if cfg_wb_cores > 0:
            return int(cfg_wb_cores)
        if self._resolved_wb_cores is None:
            dev_idx = self.device.index if self.device.index is not None else 0
            aiv = get_device_aiv_num(dev_idx) or 40
            self._resolved_wb_cores = max(1, (int(aiv) * 7) // 10)
        return self._resolved_wb_cores

    def ensure_buffers(self, min_tokens: int, h_k: int, h_v: int) -> bool:
        """Allocate static scratch buffers outside ACLGraph capture; returns False if unavailable."""
        if self.stream is None or h_v > 64:
            return False
        decay_stride = compute_decay_stride(h_v)
        if (
            self.delta_buf is not None
            and self.cap >= min_tokens
            and self.h_k == h_k
            and self.h_v == h_v
            and self.decay_stride == decay_stride
        ):
            return True

        # Never allocate new persistent buffers while an ACLGraph capture is active
        is_capturing_fn = getattr(torch.npu, "is_current_stream_capturing", None)
        if callable(is_capturing_fn):
            try:
                if is_capturing_fn():
                    return False
            except Exception:
                pass

        cap = max(512, int(min_tokens))
        self.cap = cap
        self.h_k = h_k
        self.h_v = h_v
        self.decay_stride = decay_stride
        self.delta_buf = torch.empty((cap, h_v, 128), dtype=torch.float32, device=self.device)
        self.k_norm_buf = torch.empty((cap, h_k, 128), dtype=torch.float32, device=self.device)
        self.decay_buf = torch.empty((cap, decay_stride), dtype=torch.float32, device=self.device)
        return True

    def stage_writeback(self, **kwargs: Any) -> None:
        """Stage Phase-2 writeback to fire AFTER ``self.norm`` right before ``self.out_proj``."""
        self.staged_wb = kwargs

    def flush_staged(self, main_stream: Any) -> bool:
        """Launch any staged Phase-2 writeback onto ``wb_stream`` (called right before ``out_proj``)."""
        payload = self.staged_wb
        if payload is None:
            return False
        self.staged_wb = None
        self.launch_writeback(main_stream=main_stream, **payload)
        return True

    def join_if_pending(self, main_stream: Any) -> None:
        """Ensure any staged writeback is flushed and joined onto ``main_stream`` before reusing scratch."""
        if self.staged_wb is not None:
            self.flush_staged(main_stream)
        if self.has_pending and self.stream is not None:
            main_stream.wait_stream(self.stream)
            self.has_pending = False
            self.pending_keepalive = None

    def launch_writeback(
        self,
        main_stream: Any,
        delta_slice: torch.Tensor,
        k_norm_slice: torch.Tensor,
        decay_slice: torch.Tensor,
        state_pages: torch.Tensor,
        seq_i32: torch.Tensor,
        idx_i32: torch.Tensor,
        head_bits: torch.Tensor,
        head_code_off: torch.Tensor,
        head_row_off: torch.Tensor,
        head_col_off: torch.Tensor,
        impact: torch.Tensor,
        value_group_size: int,
        max_blocks: int = 0,
    ) -> None:
        ready_ev = main_stream.record_event()
        with torch.npu.stream(self.stream):
            self.stream.wait_event(ready_ev)
            stepquant_recurrent_writeback(
                delta_in=delta_slice,
                k_norm_in=k_norm_slice,
                decay_in=decay_slice,
                state_pages=state_pages,
                actual_seq_lengths=seq_i32,
                ssm_state_indices=idx_i32,
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                value_group_size=value_group_size,
                max_blocks=max_blocks,
            )
        self.has_pending = True
        self.pending_keepalive = (seq_i32, idx_i32)


_WB_COORDINATORS: dict[int, _AsyncWritebackCoordinator] = {}


def _flush_staged_writeback_impl(x: torch.Tensor) -> None:
    """Opaque trigger called right before ``out_proj`` (after ``self.norm`` AIV finishes)."""
    if x.device.type != "npu":
        return
    idx = x.device.index if x.device.index is not None else 0
    coord = _WB_COORDINATORS.get(idx)
    if coord is not None and coord.staged_wb is not None:
        coord.flush_staged(torch.npu.current_stream())


_HAS_FLUSH_CUSTOM_OP = False
if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    try:

        @torch.library.custom_op("_stepquant_ascend_py::flush_staged_writeback", mutates_args=("x",))
        def _flush_staged_writeback_op(x: torch.Tensor) -> None:
            _flush_staged_writeback_impl(x)

        @_flush_staged_writeback_op.register_fake
        def _flush_staged_writeback_fake(x: torch.Tensor) -> None:
            return None

        _HAS_FLUSH_CUSTOM_OP = True
    except Exception:
        _HAS_FLUSH_CUSTOM_OP = False


def _trigger_flush_staged_writeback(x: torch.Tensor) -> None:
    """Emit a Dynamo/torch.compile-safe ordering barrier that launches staged writeback before out_proj."""
    if _HAS_FLUSH_CUSTOM_OP:
        torch.ops._stepquant_ascend_py.flush_staged_writeback(x)
    else:
        _flush_staged_writeback_impl(x)


def _attach_out_proj_wb_hook(layer: Any) -> bool:
    """Attach a version-agnostic pre-hook on ``layer.out_proj`` so writeback fires AFTER ``self.norm``."""
    out_proj = getattr(layer, "out_proj", None)
    if not isinstance(out_proj, torch.nn.Module):
        return False
    if getattr(out_proj, "_stepquant_wb_hook_installed", False):
        return True

    def _out_proj_pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
        if args and isinstance(args[0], torch.Tensor):
            _trigger_flush_staged_writeback(args[0])
        return None

    out_proj.register_forward_pre_hook(_out_proj_pre_hook)
    out_proj._stepquant_wb_hook_installed = True  # type: ignore[attr-defined]
    return True


def _get_wb_coordinator(device: torch.device) -> _AsyncWritebackCoordinator | None:
    if device.type != "npu":
        return None
    idx = device.index if device.index is not None else 0
    coord = _WB_COORDINATORS.get(idx)
    if coord is None:
        coord = _AsyncWritebackCoordinator(device)
        _WB_COORDINATORS[idx] = coord
    return coord


def _infer_scratch_token_cap() -> int:
    """Query max decode capture tokens from vLLM config (outside capture) for 4 MiB static scratch."""
    cap = 512
    try:
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        comp = getattr(vcfg, "compilation_config", None)
        sizes = getattr(comp, "cudagraph_capture_sizes", None) if comp is not None else None
        if sizes:
            cap = max(cap, int(max(sizes)))
        sched = getattr(vcfg, "scheduler_config", None)
        if sched is not None:
            cap = max(cap, int(getattr(sched, "max_num_seqs", 0) or 0))
    except Exception:
        pass
    return cap


def _ensure_int32(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.int32 else t.to(torch.int32)


def _get_or_init_layer_stepquant(layer: Any, device: torch.device) -> tuple[
    int,
    AscendPageLayout,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
    bool,
]:
    """Lazily initialize & cache static device-resident STEPQuant metadata on a GDN layer.

    Allocated once outside ACLGraph capture (during V1 profile run) so device pointers
    remain invariant across all ACLGraph capture sizes and replays.
    """
    cached = getattr(layer, "_stepquant_cached", None)
    if cached is not None and cached[2].device == device:
        return cached

    ctx: StepQuantRuntimeContext | None = get_active_context()
    if ctx is None:
        try:
            from vllm.config import get_current_vllm_config

            ctx = ensure_runtime_context(get_current_vllm_config())
        except Exception:
            ctx = None
    if ctx is None:
        raise RuntimeError(
            "[stepquant-ascend] StepQuantRuntimeContext is not initialized before GDN forward."
        )

    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    tp_rank = get_tensor_model_parallel_rank()
    tp_world = get_tensor_model_parallel_world_size()
    local_v_heads = int(layer.num_v_heads // tp_world)
    local_k_heads = int(getattr(layer, "num_k_heads", local_v_heads) // tp_world)

    layer_idx = extract_layer_index(layer.prefix)
    _SEEN_LOCAL_GDN_LAYERS.add(layer_idx)

    full_plan = ctx.layer_plans[layer_idx]
    if full_plan.bits.shape[0] != local_v_heads * tp_world:
        raise ValueError(
            f"[stepquant-ascend] Layer {layer_idx} plan heads ({full_plan.bits.shape[0]}) "
            f"!= local_v_heads ({local_v_heads}) * tp_world ({tp_world})"
        )

    shard_plan = full_plan.slice_heads(tp_rank * local_v_heads, (tp_rank + 1) * local_v_heads)
    layout = build_ascend_page_layout(shard_plan, head_v_dim=int(layer.head_v_dim))
    head_bits, head_code_off, head_row_off, head_col_off, impact = layout.to_device_tensors(device)

    # Pre-cache static FP32 A_log / dt_bias outside ACLGraph capture for zero-overhead fused gating
    a_log_raw = getattr(layer, "A_log", None)
    dt_bias_raw = getattr(layer, "dt_bias", None)
    a_log_f32: torch.Tensor | None = None
    dt_bias_f32: torch.Tensor | None = None
    if isinstance(a_log_raw, torch.Tensor) and isinstance(dt_bias_raw, torch.Tensor) and local_v_heads <= 64:
        a_log_f32 = a_log_raw.detach().to(device=device, dtype=torch.float32).contiguous()
        dt_bias_f32 = dt_bias_raw.detach().to(device=device, dtype=torch.float32).contiguous()

    cfg = get_config()
    use_ascendc = cfg.use_ascendc and load_ascendc_extension()

    # Pre-allocate the single 4 MiB dual-stream writeback scratch & NPU stream outside graph capture
    out_proj_hooked = False
    if use_ascendc and cfg.async_writeback and has_dual_stream_ops() and device.type == "npu":
        coord = _get_wb_coordinator(device)
        if coord is not None:
            coord.ensure_buffers(_infer_scratch_token_cap(), max(1, local_k_heads), local_v_heads)
        out_proj_hooked = _attach_out_proj_wb_hook(layer)

    bundle = (
        layer_idx,
        layout,
        head_bits,
        head_code_off,
        head_row_off,
        head_col_off,
        impact,
        a_log_f32,
        dt_bias_f32,
        use_ascendc,
        out_proj_hooked,
    )
    layer._stepquant_cached = bundle
    return bundle


def _resolve_layer_ctx_for_spec(layer: Any) -> StepQuantRuntimeContext | None:
    ctx = get_active_context()
    if ctx is not None:
        return ctx
    try:
        from vllm.config import get_current_vllm_config

        return ensure_runtime_context(get_current_vllm_config())
    except Exception:
        return None


def _make_stepquant_get_state_shape(orig_get_state_shape):
    if getattr(orig_get_state_shape, "_is_stepquant_wrapper", False):
        return orig_get_state_shape

    def get_state_shape(self):
        shapes = orig_get_state_shape(self)
        ctx = _resolve_layer_ctx_for_spec(self)
        if ctx is None or len(shapes) < 2:
            return shapes
        return (shapes[0], (ctx.max_ssm_page_bytes,), *shapes[2:])

    get_state_shape._is_stepquant_wrapper = True  # type: ignore[attr-defined]
    return get_state_shape


def _make_stepquant_get_state_dtype(orig_get_state_dtype):
    if getattr(orig_get_state_dtype, "_is_stepquant_wrapper", False):
        return orig_get_state_dtype

    def get_state_dtype(self):
        dtypes = orig_get_state_dtype(self)
        ctx = _resolve_layer_ctx_for_spec(self)
        if ctx is None or len(dtypes) < 2:
            return dtypes
        return (dtypes[0], torch.uint8, *dtypes[2:])

    get_state_dtype._is_stepquant_wrapper = True  # type: ignore[attr-defined]
    return get_state_dtype


def _make_stepquant_forward_core(orig_forward_core):
    """Build version-agnostic STEPQuant `_forward_core` with fused gating & dual-stream overlap."""
    if getattr(orig_forward_core, "_is_stepquant_wrapper", False):
        return orig_forward_core

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        from vllm.forward_context import get_forward_context

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run: pre-initialize static device metadata & dual-stream scratch
            # outside ACLGraph capture and record every local GDN layer index on this rank!
            if get_active_context() is not None:
                _get_or_init_layer_stepquant(self, mixed_qkv.device)
            return

        # If this layer's SSM state is NOT quantized uint8 (e.g. STEPQuant disabled), delegate cleanly
        ssm_state = self.kv_cache[1]
        if ssm_state.dtype != torch.uint8 or ssm_state.ndim != 2:
            if mixed_qkv.device.type == "npu":
                dev_idx = mixed_qkv.device.index if mixed_qkv.device.index is not None else 0
                coord_fb = _WB_COORDINATORS.get(dev_idx)
                if coord_fb is not None and (coord_fb.has_pending or coord_fb.staged_wb is not None):
                    coord_fb.join_if_pending(torch.npu.current_stream())
            global _LOGGED_NON_UINT8_FALLBACK
            if not _LOGGED_NON_UINT8_FALLBACK and get_config().enabled:
                _LOGGED_NON_UINT8_FALLBACK = True
                logger.warning(
                    "[stepquant-ascend] GDN layer %s received non-uint8 ssm_state "
                    "(dtype=%s, shape=%s); falling back to native FP32 forward!",
                    getattr(self, "prefix", "<unknown>"),
                    ssm_state.dtype,
                    tuple(ssm_state.shape),
                )
            return orig_forward_core(self, mixed_qkv, b, a, core_attn_out)

        # Layerwise KV pool & connector sync hooks (vllm-ascend 0.30.0+; no-op on 0.23.0)
        wait_for_kv_layer_from_connector_compat(self.prefix)

        if isinstance(attn_metadata, dict):
            attn_metadata = attn_metadata[self.prefix]

        (
            layer_idx,
            layout,
            head_bits,
            head_code_off,
            head_row_off,
            head_col_off,
            impact,
            a_log_f32,
            dt_bias_f32,
            use_ascendc,
            out_proj_hooked,
        ) = _get_or_init_layer_stepquant(self, mixed_qkv.device)

        cfg = get_config()
        pad_slot_id = get_pad_slot_id()
        null_block_id = get_null_block_id()
        conv_backend = detect_conv1d_backend()
        coord = _get_wb_coordinator(mixed_qkv.device) if cfg.async_writeback else None
        can_fused_gating = (
            cfg.fused_gating
            and use_ascendc
            and a_log_f32 is not None
            and dt_bias_f32 is not None
            and a.dtype == mixed_qkv.dtype
        )

        global _LOGGED_ACTIVE_WORKER
        if not _LOGGED_ACTIVE_WORKER:
            _LOGGED_ACTIVE_WORKER = True
            ctx_now = get_active_context()
            async_active = bool(cfg.async_writeback and has_dual_stream_ops())
            eff_wb_cores = coord.resolve_wb_cores(cfg.wb_cores) if (async_active and coord is not None) else 0
            logger.info(
                "[stepquant-ascend] STEPQuant GDN active on worker "
                "(layer=%s, ssm_state=%s %s stride=%s, ascendc=%s, conv1d=%s, fused_gating=%s, "
                "async_wb=%s, wb_cores=%d, out_proj_hook=%s, local_gdn_layers=%d, plan=%s).",
                self.prefix,
                ssm_state.dtype,
                tuple(ssm_state.shape),
                tuple(ssm_state.stride()),
                use_ascendc,
                conv_backend,
                can_fused_gating,
                async_active,
                eff_wb_cores,
                out_proj_hooked,
                len(_SEEN_LOCAL_GDN_LAYERS),
                ctx_now.plan_path if ctx_now is not None else "unknown",
            )

        spec_sequence_masks = getattr(attn_metadata, "spec_sequence_masks", None)
        spec_token_indx = getattr(attn_metadata, "spec_token_indx", None)
        non_spec_token_indx = getattr(attn_metadata, "non_spec_token_indx", None)
        spec_state_indices_tensor = getattr(attn_metadata, "spec_state_indices_tensor", None)
        non_spec_state_indices_tensor = getattr(attn_metadata, "non_spec_state_indices_tensor", None)
        self_kv_cache = self.kv_cache
        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        num_prefills = int(getattr(attn_metadata, "num_prefills", 0))
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0))

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # ------------------------------------------------------------------
        # 1. Causal Conv1d (version-agnostic via compat.py:
        #    0.30.0 fla_npu Ascend C / 0.23.0 _C_ascend / PyTorch fallback)
        # ------------------------------------------------------------------
        conv_weights_T = get_packed_conv_weights_compat(self)
        activation_bool = bool(getattr(self, "activation", True))
        pcp_world, pcp_group = get_pcp_group_compat()
        tp_size_layer = max(1, int(getattr(self, "tp_size", 1)))
        head_k_dim_l = int(getattr(self, "head_k_dim", layout.head_k_dim))
        head_v_dim_l = int(getattr(self, "head_v_dim", layout.head_v_dim))
        num_k_heads_l = int(getattr(self, "num_k_heads", getattr(self, "num_v_heads", layout.num_heads * tp_size_layer)))
        num_v_heads_l = int(getattr(self, "num_v_heads", layout.num_heads * tp_size_layer))
        key_dim_local = int(getattr(self, "key_dim", num_k_heads_l * head_k_dim_l)) // tp_size_layer
        value_dim_local = int(getattr(self, "value_dim", num_v_heads_l * head_v_dim_l)) // tp_size_layer

        if spec_sequence_masks is not None:
            if num_prefills == 0 and num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # FLA head-first conv1d output ([H, T, D]) matches vllm-ascend 0.30.0 prefill fast path
        conv_head_num = 0
        if (
            conv_backend == "fla_npu_ascendc"
            and mixed_qkv.device.type == "npu"
            and head_k_dim_l == head_v_dim_l
            and head_k_dim_l % 16 == 0
        ):
            conv_head_num = (2 * num_k_heads_l + num_v_heads_l) // tp_size_layer

        # 1.1: Speculative decode conv1d
        spec_qsl = None
        spec_num_accepted = None
        if spec_sequence_masks is not None:
            spec_qsl, spec_cache_idx, spec_num_accepted = get_spec_conv1d_meta(attn_metadata)
            mixed_qkv_spec = run_causal_conv1d_compat(
                x=mixed_qkv_spec,
                conv_weights=conv_weights_T,
                conv_state=self_kv_cache[0],
                bias=self.conv1d.bias,
                query_start_loc=spec_qsl,
                cache_indices=spec_cache_idx,
                initial_state_mode=None,
                num_accepted_tokens=spec_num_accepted,
                activation=activation_bool,
                pad_slot_id=pad_slot_id,
                is_prefill=False,
                weights_transposed=True,
                max_query_len=int(getattr(self, "num_spec", 0)) + 1,
                null_block_id=null_block_id,
            )

        # In vllm-ascend 0.30.0 fla_npu mixed batches, split decode conv1d_update from prefill conv1d_fn
        split_conv = (
            conv_backend == "fla_npu_ascendc"
            and mixed_qkv.device.type == "npu"
            and spec_sequence_masks is None
            and num_prefills > 0
            and num_decodes > 0
            and pcp_world == 1
        )
        decode_conv_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        # 1.2: Non-spec prefill or decode conv1d
        if num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                pf_qsl, pf_cache_idx, pf_init_mode = get_prefill_conv1d_meta(attn_metadata)
                if pcp_world > 1 and pcp_group is not None:
                    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                    assert non_spec_query_start_loc is not None
                    width = int(getattr(self, "conv_kernel_size", conv_weights_T.shape[0]))
                    state_len = width - 1
                    num_seqs = non_spec_query_start_loc.shape[0] - 1
                    prefill_seq_offset = max(0, num_seqs - num_prefills)
                    prefill_cache_indices = normalize_causal_cache_indices(
                        non_spec_state_indices_tensor[prefill_seq_offset:]
                    )
                    mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                    last_width_prefill_x = extract_last_width_compat(
                        mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                    )
                    pcp_rank = pcp_group.rank_in_group
                    all_last_width_prefill_x = pcp_group.all_gather(
                        last_width_prefill_x.unsqueeze(0).contiguous(), 0
                    )
                    if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            pcp_rank - 1, ...
                        ].transpose(-1, -2)
                    mixed_qkv_non_spec = run_causal_conv1d_compat(
                        x=mixed_qkv_non_spec,
                        conv_weights=conv_weights_T,
                        conv_state=self_kv_cache[0],
                        bias=self.conv1d.bias,
                        query_start_loc=pf_qsl,
                        cache_indices=pf_cache_idx,
                        initial_state_mode=pf_init_mode,
                        num_accepted_tokens=None,
                        activation=activation_bool,
                        pad_slot_id=pad_slot_id,
                        is_prefill=True,
                        weights_transposed=True,
                        head_num=conv_head_num,
                        null_block_id=null_block_id,
                    )
                    if prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            -1, ...
                        ].transpose(-1, -2)
                else:
                    if split_conv:
                        num_decode_tokens_c = int(getattr(attn_metadata, "num_decode_tokens", num_decodes))
                        dec_qsl_s, dec_cache_idx_s = get_decode_conv1d_meta(attn_metadata)
                        decode_input = mixed_qkv_non_spec[:num_decode_tokens_c]
                        decode_output = run_causal_conv1d_compat(
                            x=decode_input,
                            conv_weights=conv_weights_T,
                            conv_state=self_kv_cache[0],
                            bias=self.conv1d.bias,
                            query_start_loc=dec_qsl_s[: num_decodes + 1] if dec_qsl_s is not None else None,
                            cache_indices=dec_cache_idx_s[:num_decodes] if dec_cache_idx_s is not None else None,
                            initial_state_mode=None,
                            num_accepted_tokens=None,
                            activation=activation_bool,
                            pad_slot_id=pad_slot_id,
                            is_prefill=False,
                            weights_transposed=True,
                            max_query_len=1,
                            null_block_id=null_block_id,
                        )
                        decode_conv_qkv = rearrange_decode_qkv_compat(
                            decode_output,
                            key_dim_local,
                            value_dim_local,
                            head_k_dim_l,
                            head_v_dim_l,
                        )
                        mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens_c:]
                        pf_qsl = attn_metadata.prefill_query_start_loc
                        if pf_cache_idx is not None:
                            pf_cache_idx = pf_cache_idx[num_decodes:]
                        if pf_init_mode is not None:
                            pf_init_mode = pf_init_mode[num_decodes:]
                    mixed_qkv_non_spec = run_causal_conv1d_compat(
                        x=mixed_qkv_non_spec,
                        conv_weights=conv_weights_T,
                        conv_state=self_kv_cache[0],
                        bias=self.conv1d.bias,
                        query_start_loc=pf_qsl,
                        cache_indices=pf_cache_idx,
                        initial_state_mode=pf_init_mode,
                        num_accepted_tokens=None,
                        activation=activation_bool,
                        pad_slot_id=pad_slot_id,
                        is_prefill=True,
                        weights_transposed=True,
                        head_num=conv_head_num,
                        null_block_id=null_block_id,
                    )
        elif num_decodes > 0:
            dec_qsl, dec_cache_idx = get_decode_conv1d_meta(attn_metadata)
            mixed_qkv_non_spec = run_causal_conv1d_compat(
                x=mixed_qkv_non_spec,
                conv_weights=conv_weights_T,
                conv_state=self_kv_cache[0],
                bias=self.conv1d.bias,
                query_start_loc=dec_qsl,
                cache_indices=dec_cache_idx,
                initial_state_mode=None,
                num_accepted_tokens=None,
                activation=activation_bool,
                pad_slot_id=pad_slot_id,
                is_prefill=False,
                weights_transposed=True,
                max_query_len=1,
                null_block_id=null_block_id,
            )
        else:
            mixed_qkv_non_spec = None

        if mixed_qkv_spec is not None:
            query_spec, key_spec, value_spec = rearrange_decode_qkv_compat(
                mixed_qkv_spec, key_dim_local, value_dim_local, head_k_dim_l, head_v_dim_l
            )
        else:
            query_spec, key_spec, value_spec = None, None, None

        if num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num > 0 and mixed_qkv_non_spec.ndim == 3:
            query_non_spec, key_non_spec, value_non_spec = split_head_first_conv_output(
                mixed_qkv_non_spec,
                num_k_heads_l // tp_size_layer,
                num_v_heads_l // tp_size_layer,
            )
        elif num_prefills == 0 and mixed_qkv_non_spec is not None:
            query_non_spec, key_non_spec, value_non_spec = rearrange_decode_qkv_compat(
                mixed_qkv_non_spec, key_dim_local, value_dim_local, head_k_dim_l, head_v_dim_l
            )
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # Join previous layer's background writeback right here (after conv1d + rearrange!)
        # so the 4 MiB scratch buffers are guaranteed free before this layer touches them.
        if coord is not None and (coord.has_pending or coord.staged_wb is not None):
            coord.join_if_pending(torch.npu.current_stream())

        # ------------------------------------------------------------------
        # 2. STEPQuant Gated Delta-Rule Recurrent / Chunked Attention
        # ------------------------------------------------------------------
        pure_decode = (spec_sequence_masks is None) and (num_prefills == 0) and (num_decodes > 0)

        # Pure decode fast path: ZERO external gating kernel launch!
        if pure_decode:
            actual_seq_lengths = get_actual_seq_lengths(attn_metadata, is_spec=False)
            seq_i32 = _ensure_int32(actual_seq_lengths)
            q_d = query_non_spec.squeeze(0)
            k_d = key_non_spec.squeeze(0)
            v_d = value_non_spec.squeeze(0)
            idx_i32 = _ensure_int32(
                flatten_recurrent_state_indices(non_spec_state_indices_tensor, int(q_d.shape[0]))
            )
            scale_f = float(key_non_spec.shape[-1] ** -0.5)

            if can_fused_gating:
                g_in, b_in = a, b
                alog_in, dtb_in = a_log_f32, dt_bias_f32
            else:
                g_ext, b_ext = fused_gdn_gating_compat(self.A_log, a, b, self.dt_bias)
                g_in, b_in = g_ext.squeeze(0), b_ext.squeeze(0)
                alog_in, dtb_in = None, None

            # Dual-stream async writeback on all non-last local GDN layers (47/48 layers on Qwen3.8):
            # the last local GDN layer runs single-stream fused, guaranteeing wb_stream is
            # strictly joined onto main_stream BEFORE ACLGraph capture exits!
            t_len = int(q_d.shape[0])
            is_last_local_gdn = (
                len(_SEEN_LOCAL_GDN_LAYERS) < 2 or layer_idx >= max(_SEEN_LOCAL_GDN_LAYERS)
            )
            use_async_wb = (
                cfg.async_writeback
                and use_ascendc
                and not is_last_local_gdn
                and coord is not None
                and has_dual_stream_ops()
                and coord.ensure_buffers(t_len, int(q_d.shape[1]), int(v_d.shape[1]))
            )

            if use_async_wb:
                assert coord is not None
                assert coord.delta_buf is not None
                assert coord.k_norm_buf is not None
                assert coord.decay_buf is not None
                main_stream = torch.npu.current_stream()
                delta_slice = coord.delta_buf[:t_len]
                k_norm_slice = coord.k_norm_buf[:t_len]
                decay_slice = coord.decay_buf[:t_len]

                core_attn_out_d = stepquant_recurrent_readout(
                    query=q_d,
                    key=k_d,
                    value=v_d,
                    g=g_in,
                    beta=b_in,
                    state_pages=ssm_state,
                    actual_seq_lengths=seq_i32,
                    ssm_state_indices=idx_i32,
                    head_bits=head_bits,
                    head_code_offsets=head_code_off,
                    head_row_offsets=head_row_off,
                    head_col_offsets=head_col_off,
                    delta_out=delta_slice,
                    k_norm_out=k_norm_slice,
                    decay_out=decay_slice,
                    scale=scale_f,
                    value_group_size=layout.value_group_size,
                    use_qk_l2norm=True,
                    a_log=alog_in,
                    dt_bias=dtb_in,
                )
                wb_max_blocks = coord.resolve_wb_cores(cfg.wb_cores)
                wb_kwargs = dict(
                    delta_slice=delta_slice,
                    k_norm_slice=k_norm_slice,
                    decay_slice=decay_slice,
                    state_pages=ssm_state,
                    seq_i32=seq_i32,
                    idx_i32=idx_i32,
                    head_bits=head_bits,
                    head_code_off=head_code_off,
                    head_row_off=head_row_off,
                    head_col_off=head_col_off,
                    impact=impact,
                    value_group_size=layout.value_group_size,
                    max_blocks=wb_max_blocks,
                )
                if out_proj_hooked:
                    # Defer wb_stream launch until AFTER self.norm (AIV) finishes, firing
                    # right before self.out_proj (AIC Cube + HCCL AllReduce) to eliminate
                    # dav_c220 AIV head-of-line blocking!
                    coord.stage_writeback(**wb_kwargs)
                else:
                    coord.launch_writeback(main_stream=main_stream, **wb_kwargs)
            else:
                core_attn_out_d = stepquant_recurrent_gdn(
                    query=q_d,
                    key=k_d,
                    value=v_d,
                    g=g_in,
                    beta=b_in,
                    state_pages=ssm_state,
                    actual_seq_lengths=seq_i32,
                    ssm_state_indices=idx_i32,
                    head_bits=head_bits,
                    head_code_offsets=head_code_off,
                    head_row_offsets=head_row_off,
                    head_col_offsets=head_col_off,
                    impact=impact,
                    scale=scale_f,
                    value_group_size=layout.value_group_size,
                    use_ascendc=use_ascendc,
                    layout=layout,
                    use_qk_l2norm=True,
                    a_log=alog_in,
                    dt_bias=dtb_in,
                )

            core_attn_out[:num_actual_tokens] = core_attn_out_d
            maybe_save_kv_layer_to_connector_compat()
            return

        # Non-pure-decode paths (Prefill, Mixed Prefill+Decode, Speculative Decode)
        split_non_spec = (spec_sequence_masks is None) and (num_prefills > 0) and (num_decodes > 0)
        num_decode_tokens = int(getattr(attn_metadata, "num_decode_tokens", 0))

        # In mixed prefill+decode batches, fuse gating for the decode slice so external gating
        # only runs on the prefill tokens.
        if split_non_spec and can_fused_gating:
            g_spec = None
            beta_spec = None
            g_pf, beta_pf = fused_gdn_gating_compat(
                self.A_log, a[num_decode_tokens:], b[num_decode_tokens:], self.dt_bias
            )
            g_non_spec = g_pf
            beta_non_spec = beta_pf
        else:
            g, beta = fused_gdn_gating_compat(self.A_log, a, b, self.dt_bias)
            if spec_sequence_masks is not None:
                if num_prefills == 0 and num_decodes == 0:
                    g_spec = g
                    beta_spec = beta
                    g_non_spec = None
                    beta_non_spec = None
                else:
                    g_spec = g.index_select(1, spec_token_indx)
                    beta_spec = beta.index_select(1, spec_token_indx)
                    g_non_spec = g.index_select(1, non_spec_token_indx)
                    beta_non_spec = beta.index_select(1, non_spec_token_indx)
            else:
                g_spec = None
                beta_spec = None
                g_non_spec = g
                beta_non_spec = beta

        # 2.1: Multi-query speculative decode
        if spec_sequence_masks is not None:
            actual_seq_lengths = get_actual_seq_lengths(attn_metadata, is_spec=True)
            acc_i32 = spec_num_accepted.to(torch.int32) if spec_num_accepted is not None else None
            spec_idx_flat = flatten_recurrent_state_indices(
                spec_state_indices_tensor,
                int(query_spec.shape[1]),
                spec_qsl,
            )
            core_attn_out_spec = stepquant_recurrent_gdn(
                query=query_spec.squeeze(0),
                key=key_spec.squeeze(0),
                value=value_spec.squeeze(0),
                g=g_spec.squeeze(0),
                beta=beta_spec.squeeze(0),
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(spec_idx_flat),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=float(key_spec.shape[-1] ** -0.5),
                value_group_size=layout.value_group_size,
                num_accepted_tokens=acc_i32,
                use_ascendc=use_ascendc,
                layout=layout,
                use_qk_l2norm=True,
            ).unsqueeze(0)
        else:
            core_attn_out_spec = None

        # 2.2: Decode slice inside mixed prefill+decode batches
        if split_non_spec:
            if decode_conv_qkv is not None:
                query_decode, key_decode, value_decode = decode_conv_qkv
            else:
                query_decode = query_non_spec[:, :num_decode_tokens].contiguous()
                key_decode = key_non_spec[:, :num_decode_tokens].contiguous()
                value_decode = value_non_spec[:, :num_decode_tokens].contiguous()
            actual_seq_lengths = get_actual_seq_lengths(attn_metadata, is_spec=False)
            if can_fused_gating:
                g_dec_in = a[:num_decode_tokens]
                b_dec_in = b[:num_decode_tokens]
                alog_dec_in, dtb_dec_in = a_log_f32, dt_bias_f32
            else:
                assert g_non_spec is not None and beta_non_spec is not None
                g_dec_in = g_non_spec[:, :num_decode_tokens].squeeze(0)
                b_dec_in = beta_non_spec[:, :num_decode_tokens].squeeze(0)
                alog_dec_in, dtb_dec_in = None, None
            dec_idx_flat = flatten_recurrent_state_indices(non_spec_state_indices_tensor, num_decode_tokens)
            core_attn_out_decode = stepquant_recurrent_gdn(
                query=query_decode.squeeze(0),
                key=key_decode.squeeze(0),
                value=value_decode.squeeze(0),
                g=g_dec_in,
                beta=b_dec_in,
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(dec_idx_flat),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=float(key_decode.shape[-1] ** -0.5),
                value_group_size=layout.value_group_size,
                use_ascendc=use_ascendc,
                layout=layout,
                use_qk_l2norm=True,
                a_log=alog_dec_in,
                dt_bias=dtb_dec_in,
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        # 2.3: Prefill (unpack boundary -> 0.30.0 FLA/CANN fused or Triton chunk kernel -> pack boundary)
        if num_prefills > 0:
            prefill_query_start_loc = attn_metadata.prefill_query_start_loc
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_query_start_loc is not None
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            assert g_non_spec is not None
            assert beta_non_spec is not None

            if split_non_spec:
                if not split_conv:
                    query_non_spec = query_non_spec[:, num_decode_tokens:]
                    key_non_spec = key_non_spec[:, num_decode_tokens:]
                    value_non_spec = value_non_spec[:, num_decode_tokens:]
                if not can_fused_gating:
                    g_non_spec = g_non_spec[:, num_decode_tokens:]
                    beta_non_spec = beta_non_spec[:, num_decode_tokens:]

            prefill_idx_i32 = _ensure_int32(normalize_causal_cache_indices(prefill_state_indices))
            initial_state = stepquant_decode_state(
                state_pages=ssm_state,
                state_indices=prefill_idx_i32,
                has_initial_state=prefill_has_initial_state,
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                head_k_dim=layout.head_k_dim,
                head_v_dim=layout.head_v_dim,
                value_group_size=layout.value_group_size,
                out_dtype=torch.float32,
                use_ascendc=use_ascendc,
                layout=layout,
            )

            core_attn_out_non_spec, last_recurrent_state = run_chunk_gated_delta_rule_compat(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                cu_seqlens=prefill_query_start_loc,
                prebuilt_meta=get_prefill_chunk_meta(attn_metadata),
                use_qk_l2norm_in_kernel=True,
                pcp_world_size=pcp_world,
            )

            stepquant_encode_state(
                dense_state=last_recurrent_state,
                state_pages=ssm_state,
                state_indices=prefill_idx_i32,
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                value_group_size=layout.value_group_size,
                use_ascendc=use_ascendc,
                layout=layout,
            )

            if split_non_spec:
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec],
                    dim=1,
                )
        elif num_decodes > 0:
            actual_seq_lengths = get_actual_seq_lengths(attn_metadata, is_spec=False)
            dec_idx_flat = flatten_recurrent_state_indices(
                non_spec_state_indices_tensor,
                int(query_non_spec.shape[1]),
            )
            core_attn_out_non_spec = stepquant_recurrent_gdn(
                query=query_non_spec.squeeze(0),
                key=key_non_spec.squeeze(0),
                value=value_non_spec.squeeze(0),
                g=g_non_spec.squeeze(0),
                beta=beta_non_spec.squeeze(0),
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(dec_idx_flat),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=float(key_non_spec.shape[-1] ** -0.5),
                value_group_size=layout.value_group_size,
                use_ascendc=use_ascendc,
                layout=layout,
                use_qk_l2norm=True,
            ).unsqueeze(0)
        else:
            core_attn_out_non_spec = None

        # ------------------------------------------------------------------
        # 3. Merge core attention output & trigger optional KV connector save
        # ------------------------------------------------------------------
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        maybe_save_kv_layer_to_connector_compat()

    _forward_core._is_stepquant_wrapper = True  # type: ignore[attr-defined]
    return _forward_core


def _patch_gdn_class(cls: type) -> None:
    if hasattr(cls, "get_state_shape"):
        cls.get_state_shape = _make_stepquant_get_state_shape(cls.get_state_shape)
    if hasattr(cls, "get_state_dtype"):
        cls.get_state_dtype = _make_stepquant_get_state_dtype(cls.get_state_dtype)
    if hasattr(cls, "_forward_core"):
        cls._forward_core = _make_stepquant_forward_core(cls._forward_core)
    cls._stepquant_patched = True


def _install_gdn_subclass_hook(base_cls: type) -> None:
    """Attach ``__init_subclass__`` hook on base GDN class so future 0.30.0+ subclasses auto-patch."""
    existing = base_cls.__dict__.get("__init_subclass__")
    orig_fn = existing.__func__ if isinstance(existing, classmethod) else existing
    if orig_fn is not None and getattr(orig_fn, "_stepquant_subclass_hook", False):
        return

    def _stepquant_init_subclass(cls, **kwargs):
        if orig_fn is not None:
            orig_fn(cls, **kwargs)
        else:
            super(base_cls, cls).__init_subclass__(**kwargs)
        if get_config().enabled:
            _patch_gdn_class(cls)

    _stepquant_init_subclass._stepquant_subclass_hook = True  # type: ignore[attr-defined]
    base_cls.__init_subclass__ = classmethod(_stepquant_init_subclass)


def install_gdn_worker_patch() -> list[str]:
    """Install version-agnostic STEPQuant GDN patches on all discovered GDN classes."""
    global _INSTALLED
    cfg = get_config(refresh=True)
    if not cfg.enabled:
        return []

    if cfg.use_ascendc:
        load_ascendc_extension()

    base_cls, concrete_classes = discover_gdn_attention_classes()
    patched_names: list[str] = []

    if base_cls is not None:
        if not getattr(base_cls, "_stepquant_dtype_patched", False):
            if hasattr(base_cls, "get_state_dtype"):
                base_cls.get_state_dtype = _make_stepquant_get_state_dtype(base_cls.get_state_dtype)
            if hasattr(base_cls, "get_state_shape"):
                base_cls.get_state_shape = _make_stepquant_get_state_shape(base_cls.get_state_shape)
            base_cls._stepquant_dtype_patched = True
        _install_gdn_subclass_hook(base_cls)
        patched_names.append(f"{base_cls.__module__}.{base_cls.__name__}")

    for cls in concrete_classes:
        _patch_gdn_class(cls)
        patched_names.append(f"{cls.__module__}.{cls.__name__}")

    _INSTALLED = True
    logger.info(
        "[stepquant-ascend] Installed Ascend C STEPQuant GDN worker patches (classes=%s).",
        patched_names,
    )
    return patched_names
