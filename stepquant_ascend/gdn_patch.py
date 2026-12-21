# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Worker-level Gated DeltaNet attention patch for STEPQuant on vLLM-Ascend 0.23.0.

Replaces dense FP32/BF16 recurrent state storage and `npu_recurrent_gated_delta_rule`
with STEPQuant compressed uint8 pages and our fused Ascend C kernels while keeping:
  - `--enable-prefix-caching` (opaque uint8 byte pages copied natively by batch_memcpy & postprocess)
  - `--compilation-config FULL_DECODE_ONLY` (single-stream Ascend C decode op, zero CPU sync, static metadata)
  - `--async-scheduling` & `--tensor-parallel-size 4`
  - Mixed prefill+decode batches (`split_non_spec`) and speculative decoding (`spec_sequence_masks`)
"""

from __future__ import annotations

from typing import Any

import torch

from .calibration import extract_layer_index
from .config import get_config
from .layout import AscendPageLayout, build_ascend_page_layout
from .logging_utils import get_logger
from .mamba_config_patch import StepQuantRuntimeContext, ensure_runtime_context, get_active_context
from .ops import load_ascendc_extension, stepquant_decode_state, stepquant_encode_state, stepquant_recurrent_gdn

logger = get_logger(__name__)

_INSTALLED = False
_LOGGED_ACTIVE_WORKER = False
_LOGGED_NON_UINT8_FALLBACK = False


def _ensure_int32(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.int32 else t.to(torch.int32)


def _get_or_init_layer_stepquant(layer: Any, device: torch.device) -> tuple[
    AscendPageLayout,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
]:
    """Lazily initialize & cache static device-resident STEPQuant metadata on a GDN layer.

    Allocated once outside ACLGraph capture so device pointers remain invariant across
    all 35 cudagraph_capture_sizes replays.
    """
    cached = getattr(layer, "_stepquant_cached", None)
    if cached is not None and cached[1].device == device:
        return cached

    ctx: StepQuantRuntimeContext | None = get_active_context()
    if ctx is None:
        # Fallback: try active vLLM current config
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

    layer_idx = extract_layer_index(layer.prefix)
    full_plan = ctx.layer_plans[layer_idx]
    if full_plan.bits.shape[0] != local_v_heads * tp_world:
        raise ValueError(
            f"[stepquant-ascend] Layer {layer_idx} plan heads ({full_plan.bits.shape[0]}) "
            f"!= local_v_heads ({local_v_heads}) * tp_world ({tp_world})"
        )

    shard_plan = full_plan.slice_heads(tp_rank * local_v_heads, (tp_rank + 1) * local_v_heads)
    layout = build_ascend_page_layout(shard_plan, head_v_dim=int(layer.head_v_dim))
    head_bits, head_code_off, head_row_off, head_col_off, impact = layout.to_device_tensors(device)

    use_ascendc = get_config().use_ascendc and load_ascendc_extension()
    bundle = (layout, head_bits, head_code_off, head_row_off, head_col_off, impact, use_ascendc)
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
    """Build STEPQuant-enabled `_forward_core` mirroring vllm_ascend/ops/gdn.py."""
    if getattr(orig_forward_core, "_is_stepquant_wrapper", False):
        return orig_forward_core

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        from vllm.distributed import get_pcp_group
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
        from vllm.v1.attention.backends.utils import PAD_SLOT_ID
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
        from vllm_ascend.ops.triton.mamba.causal_conv1d import extract_last_width

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run: pre-initialize static device metadata outside ACLGraph capture!
            if get_active_context() is not None:
                _get_or_init_layer_stepquant(self, mixed_qkv.device)
            return

        # If this layer's SSM state is NOT quantized uint8 (e.g. STEPQuant disabled), delegate cleanly
        ssm_state = self.kv_cache[1]
        if ssm_state.dtype != torch.uint8 or ssm_state.ndim != 2:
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

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)

        layout, head_bits, head_code_off, head_row_off, head_col_off, impact, use_ascendc = (
            _get_or_init_layer_stepquant(self, mixed_qkv.device)
        )

        global _LOGGED_ACTIVE_WORKER
        if not _LOGGED_ACTIVE_WORKER:
            _LOGGED_ACTIVE_WORKER = True
            ctx_now = get_active_context()
            logger.info(
                "[stepquant-ascend] STEPQuant GDN active on worker "
                "(layer=%s, ssm_state=%s %s, ascendc=%s, plan=%s).",
                self.prefix,
                ssm_state.dtype,
                tuple(ssm_state.shape),
                use_ascendc,
                ctx_now.plan_path if ctx_now is not None else "unknown",
            )

        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        self_kv_cache = self.kv_cache
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # ------------------------------------------------------------------
        # 1. Causal Conv1d (identical to vllm-ascend-0.23.0 ops/gdn.py)
        # ------------------------------------------------------------------
        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # 1.1: Speculative decode conv1d
        if spec_sequence_masks is not None:
            conv_weights_T = conv_weights.transpose(0, 1)
            activation_num = 1 if self.activation else 0
            spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
            spec_query_start_loc_device = spec_causal_conv1d_meta.query_start_loc
            output_spec = torch.empty_like(mixed_qkv_spec)
            torch.ops._C_ascend.npu_causal_conv1d_custom(
                output_spec,
                mixed_qkv_spec,
                conv_weights_T,
                conv_state=self_kv_cache[0],
                bias_opt=self.conv1d.bias,
                query_start_loc_opt=spec_query_start_loc_device,
                cache_indices_opt=spec_causal_conv1d_meta.cache_indices,
                initial_state_mode_opt=None,
                num_accepted_tokens_opt=spec_causal_conv1d_meta.num_accepted_tokens,
                activation_mode=activation_num,
                pad_slot_id=PAD_SLOT_ID,
                run_mode=1,
            )
            mixed_qkv_spec = output_spec

        # 1.2: Non-spec prefill or decode conv1d
        if attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
                query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
                cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
                initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
                conv_weights_T = conv_weights.transpose(0, 1)
                activation_num = 1 if self.activation else 0

                if get_pcp_group().world_size > 1:
                    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                    assert non_spec_query_start_loc is not None
                    width = conv_weights.shape[1]
                    state_len = width - 1
                    num_seqs = non_spec_query_start_loc.shape[0] - 1
                    prefill_seq_offset = max(0, num_seqs - attn_metadata.num_prefills)
                    prefill_cache_indices = non_spec_state_indices_tensor[prefill_seq_offset:]
                    mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                    last_width_prefill_x = extract_last_width(
                        mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                    )
                    pcp_rank = get_pcp_group().rank_in_group
                    all_last_width_prefill_x = get_pcp_group().all_gather(
                        last_width_prefill_x.unsqueeze(0).contiguous(), 0
                    )
                    if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            pcp_rank - 1, ...
                        ].transpose(-1, -2)
                    mixed_qkv_non_spec_output = torch.empty_like(mixed_qkv_non_spec)
                    torch.ops._C_ascend.npu_causal_conv1d_custom(
                        mixed_qkv_non_spec_output,
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        conv_state=self_kv_cache[0],
                        bias_opt=self.conv1d.bias,
                        query_start_loc_opt=query_start_loc_opt,
                        cache_indices_opt=cache_indices_opt,
                        initial_state_mode_opt=initial_state_mode_opt,
                        num_accepted_tokens_opt=None,
                        activation_mode=activation_num,
                        pad_slot_id=PAD_SLOT_ID,
                        run_mode=0,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
                    if prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            -1, ...
                        ].transpose(-1, -2)
                else:
                    mixed_qkv_non_spec_output = torch.empty_like(mixed_qkv_non_spec)
                    torch.ops._C_ascend.npu_causal_conv1d_custom(
                        mixed_qkv_non_spec_output,
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        conv_state=self_kv_cache[0],
                        bias_opt=self.conv1d.bias,
                        query_start_loc_opt=query_start_loc_opt,
                        cache_indices_opt=cache_indices_opt,
                        initial_state_mode_opt=initial_state_mode_opt,
                        num_accepted_tokens_opt=None,
                        activation_mode=activation_num,
                        pad_slot_id=PAD_SLOT_ID,
                        run_mode=0,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
        elif attn_metadata.num_decodes > 0:
            conv_weights_T = conv_weights.transpose(0, 1)
            activation_num = 1 if self.activation else 0
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
            non_spec_query_start_loc_device = non_spec_causal_conv1d_meta.query_start_loc
            output_non_spec = torch.empty_like(mixed_qkv_non_spec)
            torch.ops._C_ascend.npu_causal_conv1d_custom(
                output_non_spec,
                mixed_qkv_non_spec,
                conv_weights_T,
                conv_state=self_kv_cache[0],
                bias_opt=self.conv1d.bias,
                query_start_loc_opt=non_spec_query_start_loc_device,
                cache_indices_opt=non_spec_causal_conv1d_meta.cache_indices,
                initial_state_mode_opt=None,
                num_accepted_tokens_opt=None,
                activation_mode=activation_num,
                pad_slot_id=PAD_SLOT_ID,
                run_mode=1,
            )
            mixed_qkv_non_spec = output_non_spec
        else:
            mixed_qkv_non_spec = None

        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # ------------------------------------------------------------------
        # 2. STEPQuant Gated Delta-Rule Recurrent / Chunked Attention
        # ------------------------------------------------------------------
        g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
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

        split_non_spec = (
            spec_sequence_masks is None
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
        )
        num_decode_tokens = attn_metadata.num_decode_tokens

        # 2.1: Multi-query speculative decode (Ascend C STEPQuant recurrent)
        if spec_sequence_masks is not None:
            actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
            query_spec = l2norm_fwd(query_spec)
            key_spec = l2norm_fwd(key_spec)
            core_attn_out_spec = stepquant_recurrent_gdn(
                query=query_spec.squeeze(0),
                key=key_spec.squeeze(0),
                value=value_spec.squeeze(0),
                g=g_spec.squeeze(0),
                beta=beta_spec.squeeze(0),
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(spec_state_indices_tensor.flatten()),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=key_spec.shape[-1] ** -0.5,
                value_group_size=layout.value_group_size,
                num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
                use_ascendc=use_ascendc,
                layout=layout,
            ).unsqueeze(0)
        else:
            core_attn_out_spec = None

        # 2.2: Decode slice inside mixed prefill+decode batches
        if split_non_spec:
            assert mixed_qkv_non_spec is not None
            assert g_non_spec is not None
            assert beta_non_spec is not None
            query_decode, key_decode, value_decode = self.rearrange_mixed_qkv(
                mixed_qkv_non_spec[:num_decode_tokens]
            )
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            query_decode = l2norm_fwd(query_decode)
            key_decode = l2norm_fwd(key_decode)
            core_attn_out_decode = stepquant_recurrent_gdn(
                query=query_decode.squeeze(0),
                key=key_decode.squeeze(0),
                value=value_decode.squeeze(0),
                g=g_non_spec[:, :num_decode_tokens].squeeze(0),
                beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(non_spec_state_indices_tensor[: attn_metadata.num_decodes]),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=key_decode.shape[-1] ** -0.5,
                value_group_size=layout.value_group_size,
                use_ascendc=use_ascendc,
                layout=layout,
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        # 2.3: Prefill (unpack boundary -> native FP32/BF16 chunk kernel -> pack boundary) OR pure decode
        if attn_metadata.num_prefills > 0:
            prefill_query_start_loc = attn_metadata.prefill_query_start_loc
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_query_start_loc is not None
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            assert g_non_spec is not None
            assert beta_non_spec is not None

            if split_non_spec:
                query_non_spec = query_non_spec[:, num_decode_tokens:]
                key_non_spec = key_non_spec[:, num_decode_tokens:]
                value_non_spec = value_non_spec[:, num_decode_tokens:]
                g_non_spec = g_non_spec[:, num_decode_tokens:]
                beta_non_spec = beta_non_spec[:, num_decode_tokens:]

            # Decode active prefix/chunk boundary states directly into [N, H_v, K, V] FP32
            # (fresh requests with has_initial_state==False are zeroed inside the Ascend C kernel!)
            initial_state = stepquant_decode_state(
                state_pages=ssm_state,
                state_indices=prefill_state_indices.to(torch.int32),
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

            core_attn_out_non_spec, last_recurrent_state = chunk_gated_delta_rule(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=prefill_query_start_loc,
                prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )

            # Quantize & pack boundary state [N, H_v, K, V] directly into compressed uint8 pages
            stepquant_encode_state(
                dense_state=last_recurrent_state,
                state_pages=ssm_state,
                state_indices=prefill_state_indices.to(torch.int32),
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
        elif attn_metadata.num_decodes > 0:
            # Pure decode fast path (captured in FULL_DECODE_ONLY ACLGraph across all 35 batch sizes!)
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            query_non_spec = l2norm_fwd(query_non_spec)
            key_non_spec = l2norm_fwd(key_non_spec)
            core_attn_out_non_spec = stepquant_recurrent_gdn(
                query=query_non_spec.squeeze(0),
                key=key_non_spec.squeeze(0),
                value=value_non_spec.squeeze(0),
                g=g_non_spec.squeeze(0),
                beta=beta_non_spec.squeeze(0),
                state_pages=ssm_state,
                actual_seq_lengths=_ensure_int32(actual_seq_lengths),
                ssm_state_indices=_ensure_int32(non_spec_state_indices_tensor),
                head_bits=head_bits,
                head_code_offsets=head_code_off,
                head_row_offsets=head_row_off,
                head_col_offsets=head_col_off,
                impact=impact,
                scale=key_non_spec.shape[-1] ** -0.5,
                value_group_size=layout.value_group_size,
                use_ascendc=use_ascendc,
                layout=layout,
            ).unsqueeze(0)
        else:
            core_attn_out_non_spec = None

        # ------------------------------------------------------------------
        # 3. Merge core attention output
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


def install_gdn_worker_patch() -> None:
    """Install STEPQuant GDN layer patches on AscendGatedDeltaNetAttention and QwenGatedDeltaNetAttention."""
    global _INSTALLED
    cfg = get_config(refresh=True)
    if not cfg.enabled:
        return

    # Ensure C++ Ascend C ops are registered before torch.compile / ACLGraph capture
    if cfg.use_ascendc:
        load_ascendc_extension()

    try:
        from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention

        _patch_gdn_class(AscendGatedDeltaNetAttention)
    except Exception as exc:
        logger.warning("[stepquant-ascend] Could not patch AscendGatedDeltaNetAttention: %s", exc)

    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

        _patch_gdn_class(QwenGatedDeltaNetAttention)
    except Exception as exc:
        logger.debug("[stepquant-ascend] QwenGatedDeltaNetAttention not imported yet or unavailable: %s", exc)

    try:
        from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention

        if not getattr(GatedDeltaNetAttention, "_stepquant_dtype_patched", False) and hasattr(
            GatedDeltaNetAttention, "get_state_dtype"
        ):
            GatedDeltaNetAttention.get_state_dtype = _make_stepquant_get_state_dtype(
                GatedDeltaNetAttention.get_state_dtype
            )
            GatedDeltaNetAttention._stepquant_dtype_patched = True
    except Exception:
        pass

    _INSTALLED = True
    logger.info("[stepquant-ascend] Installed Ascend C STEPQuant GatedDeltaNet worker patches.")
