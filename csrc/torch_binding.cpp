/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * PyTorch NPU custom operator bindings (version-agnostic: links ONLY against
 * torch, torch_npu, ascendcl, runtime -- zero compile/link dependency on vllm-ascend).
 *
 * IMPORTANT: Every OpCommand::SetCustomHandler lambda MUST capture ONLY raw
 * data_ptr() void* pointers and POD params -- NEVER at::Tensor objects by value --
 * to prevent the torch_npu async-queue TensorImpl::decref_pyobject GIL deadlock.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include <c10/util/Exception.h>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "stepquant_ops.h"

#include <algorithm>
#include <cstdint>

namespace stepquant_ascend {

namespace {

inline ScalarDType to_scalar_dtype(at::ScalarType st)
{
    if (st == at::kBFloat16) {
        return ScalarDType::BF16;
    }
    if (st == at::kHalf) {
        return ScalarDType::FP16;
    }
    if (st == at::kFloat) {
        return ScalarDType::FP32;
    }
    TORCH_CHECK(false, "stepquant_ascend: unsupported tensor dtype ", st);
}

inline uint32_t query_aiv_core_num(int device_id)
{
    int64_t aiv_num = 0;
    if (aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS
        && aiv_num > 0) {
        return static_cast<uint32_t>(aiv_num);
    }
    return 40U;
}

// Resolve physical byte stride between adjacent state slots.
// Supports both contiguous [num_blocks, page_bytes] tensors AND strided views
// into hybrid / MRV2 padded KV block pools (vLLM-Ascend 0.30.0+) where
// state_pages.stride(0) > state_pages.size(1) while each slot row is contiguous.
inline int32_t resolve_state_page_stride(const at::Tensor& state_pages)
{
    TORCH_CHECK(state_pages.dim() == 2 && state_pages.scalar_type() == at::kByte,
                "state_pages must be uint8 [num_blocks, page_bytes]");
    TORCH_CHECK(state_pages.stride(1) == 1,
                "state_pages inner byte dimension must be contiguous (stride(1) == 1)");
    const int64_t row_bytes = state_pages.size(1);
    const int64_t row_stride = state_pages.stride(0);
    TORCH_CHECK(row_stride >= row_bytes,
                "state_pages stride(0) (", row_stride, ") must be >= size(1) (", row_bytes, ")");
    TORCH_CHECK(row_stride % 32 == 0,
                "state_pages byte stride(0) (", row_stride, ") must be 32-byte aligned");
    return static_cast<int32_t>(row_stride);
}

}  // namespace

at::Tensor stepquant_recurrent_gdn(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& state_pages,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const c10::optional<at::Tensor>& num_accepted_tokens,
    const at::Tensor& head_bits,
    const at::Tensor& head_code_offsets,
    const at::Tensor& head_row_offsets,
    const at::Tensor& head_col_offsets,
    const at::Tensor& impact,
    double scale,
    int64_t value_group_size,
    bool use_qk_l2norm,
    const c10::optional<at::Tensor>& a_log,
    const c10::optional<at::Tensor>& dt_bias)
{
    TORCH_CHECK(query.dim() == 3, "query must be [T, H_k, K]");
    TORCH_CHECK(key.dim() == 3, "key must be [T, H_k, K]");
    TORCH_CHECK(value.dim() == 3, "value must be [T, H_v, V]");
    TORCH_CHECK(g.dim() == 2, "g/a must be [T, H_v]");
    TORCH_CHECK(beta.dim() == 2, "beta/b must be [T, H_v]");
    const int32_t page_stride = resolve_state_page_stride(state_pages);
    TORCH_CHECK(actual_seq_lengths.dim() == 1 && actual_seq_lengths.scalar_type() == at::kInt,
                "actual_seq_lengths must be int32 [B + 1]");
    TORCH_CHECK(ssm_state_indices.dim() == 1 && ssm_state_indices.scalar_type() == at::kInt,
                "ssm_state_indices must be int32 [T or B]");
    TORCH_CHECK(query.size(2) == 128 && value.size(2) == 128,
                "stepquant_recurrent_gdn Ascend C kernel requires head_k_dim == head_v_dim == 128");

    const bool use_fused_gating =
        a_log.has_value() && a_log.value().defined() &&
        dt_bias.has_value() && dt_bias.value().defined();

    if (use_fused_gating) {
        TORCH_CHECK(g.scalar_type() == query.scalar_type(),
                    "fused gating requires raw `a` tensor to match query dtype (BF16/FP16)");
        TORCH_CHECK(value.size(1) <= 64,
                    "fused gating requires local num_v_heads <= 64");
    } else {
        TORCH_CHECK(g.scalar_type() == at::kFloat, "precomputed g must be FP32 [T, H_v]");
    }

    at::Tensor q_c = query.contiguous();
    at::Tensor k_c = key.contiguous();
    at::Tensor v_c = value.contiguous();
    at::Tensor g_c = g.contiguous();
    at::Tensor b_c = beta.contiguous();
    at::Tensor seq_c = actual_seq_lengths.contiguous();
    at::Tensor idx_c = ssm_state_indices.contiguous();
    at::Tensor bits_c = head_bits.contiguous();
    at::Tensor code_c = head_code_offsets.contiguous();
    at::Tensor row_c = head_row_offsets.contiguous();
    at::Tensor col_c = head_col_offsets.contiguous();
    at::Tensor imp_c = impact.contiguous();

    const bool has_accepted = num_accepted_tokens.has_value() && num_accepted_tokens.value().defined();
    at::Tensor acc_c;
    if (has_accepted) {
        acc_c = num_accepted_tokens.value().to(at::kInt).contiguous();
    }

    at::Tensor alog_c;
    at::Tensor dtb_c;
    if (use_fused_gating) {
        alog_c = a_log.value().scalar_type() == at::kFloat
                     ? a_log.value().contiguous()
                     : a_log.value().to(at::kFloat).contiguous();
        dtb_c = dt_bias.value().scalar_type() == at::kFloat
                    ? dt_bias.value().contiguous()
                    : dt_bias.value().to(at::kFloat).contiguous();
    }

    at::Tensor out = at::empty_like(v_c);

    StepQuantRecurrentParams params;
    params.batch_size = static_cast<int32_t>(seq_c.size(0) - 1);
    params.total_tokens = static_cast<int32_t>(q_c.size(0));
    params.num_state_indices = static_cast<int32_t>(idx_c.size(0));
    params.num_k_heads = static_cast<int32_t>(q_c.size(1));
    params.num_v_heads = static_cast<int32_t>(v_c.size(1));
    params.head_k_dim = static_cast<int32_t>(q_c.size(2));
    params.head_v_dim = static_cast<int32_t>(v_c.size(2));
    params.num_blocks = static_cast<int32_t>(state_pages.size(0));
    params.page_stride = page_stride;
    params.value_group_size = static_cast<int32_t>(value_group_size);
    params.has_accepted = has_accepted ? 1 : 0;
    params.io_dtype = static_cast<int32_t>(to_scalar_dtype(q_c.scalar_type()));
    params.beta_dtype = static_cast<int32_t>(to_scalar_dtype(b_c.scalar_type()));
    params.use_qk_l2norm = use_qk_l2norm ? 1 : 0;
    params.use_fused_gating = use_fused_gating ? 1 : 0;
    params.decay_stride = 0;
    params.scale = static_cast<float>(scale);

    if (params.batch_size <= 0 || params.total_tokens <= 0 || params.num_v_heads <= 0) {
        out.zero_();
        return out;
    }

    const int device_id = static_cast<int>(q_c.device().index());
    const uint32_t aiv_num = query_aiv_core_num(device_id >= 0 ? device_id : 0);
    const uint32_t max_tasks = std::max<uint32_t>(
        static_cast<uint32_t>(params.batch_size),
        static_cast<uint32_t>(params.total_tokens)) * static_cast<uint32_t>(params.num_v_heads);
    const uint32_t block_dim = std::max<uint32_t>(1U, std::min<uint32_t>(aiv_num, max_tasks));

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const void* q_ptr = q_c.data_ptr();
    const void* k_ptr = k_c.data_ptr();
    const void* v_ptr = v_c.data_ptr();
    const void* g_ptr = g_c.data_ptr();
    const void* b_ptr = b_c.data_ptr();
    void* pages_ptr = state_pages.data_ptr();
    const void* seq_ptr = seq_c.data_ptr();
    const void* idx_ptr = idx_c.data_ptr();
    const void* acc_ptr = has_accepted ? acc_c.data_ptr() : nullptr;
    const void* bits_ptr = bits_c.data_ptr();
    const void* code_ptr = code_c.data_ptr();
    const void* row_ptr = row_c.data_ptr();
    const void* col_ptr = col_c.data_ptr();
    const void* imp_ptr = imp_c.data_ptr();
    const void* alog_ptr = use_fused_gating ? alog_c.data_ptr() : nullptr;
    const void* dtb_ptr = use_fused_gating ? dtb_c.data_ptr() : nullptr;
    void* out_ptr = out.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("stepquant_recurrent_gdn");
    cmd.SetCustomHandler([stream, block_dim, q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, pages_ptr,
                          seq_ptr, idx_ptr, acc_ptr, bits_ptr, code_ptr, row_ptr, col_ptr,
                          imp_ptr, alog_ptr, dtb_ptr, out_ptr, params]() -> int {
        stepquant_recurrent_gdn_impl(
            stream, block_dim,
            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, pages_ptr, seq_ptr, idx_ptr, acc_ptr,
            bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, alog_ptr, dtb_ptr, out_ptr, params);
        return 0;
    });
    cmd.Run();

    return out;
}

at::Tensor stepquant_recurrent_readout(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& state_pages,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& head_bits,
    const at::Tensor& head_code_offsets,
    const at::Tensor& head_row_offsets,
    const at::Tensor& head_col_offsets,
    at::Tensor& delta_out,
    at::Tensor& k_norm_out,
    at::Tensor& decay_out,
    double scale,
    int64_t value_group_size,
    bool use_qk_l2norm,
    const c10::optional<at::Tensor>& a_log,
    const c10::optional<at::Tensor>& dt_bias)
{
    TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3,
                "query/key/value must be 3D [T, H, 128]");
    TORCH_CHECK(query.size(2) == 128 && value.size(2) == 128,
                "stepquant_recurrent_readout requires K == V == 128");
    TORCH_CHECK(value.size(1) <= 64, "stepquant_recurrent_readout requires local num_v_heads <= 64");
    const int32_t page_stride = resolve_state_page_stride(state_pages);
    TORCH_CHECK(delta_out.scalar_type() == at::kFloat && delta_out.is_contiguous(),
                "delta_out must be contiguous FP32 [T, H_v, 128]");
    TORCH_CHECK(k_norm_out.scalar_type() == at::kFloat && k_norm_out.is_contiguous(),
                "k_norm_out must be contiguous FP32 [T, H_k, 128]");
    TORCH_CHECK(decay_out.dim() == 2 && decay_out.scalar_type() == at::kFloat && decay_out.is_contiguous(),
                "decay_out must be contiguous FP32 [T, decay_stride]");
    TORCH_CHECK(decay_out.size(1) >= value.size(1) && decay_out.size(1) <= 64 && (decay_out.size(1) % 8 == 0),
                "decay_out.size(1) must be 32B-aligned (multiple of 8 floats) in [H_v, 64]");

    const bool use_fused_gating =
        a_log.has_value() && a_log.value().defined() &&
        dt_bias.has_value() && dt_bias.value().defined();

    if (use_fused_gating) {
        TORCH_CHECK(g.scalar_type() == query.scalar_type(),
                    "fused gating requires raw `a` tensor to match query dtype");
    } else {
        TORCH_CHECK(g.scalar_type() == at::kFloat, "precomputed g must be FP32");
    }

    at::Tensor q_c = query.contiguous();
    at::Tensor k_c = key.contiguous();
    at::Tensor v_c = value.contiguous();
    at::Tensor g_c = g.contiguous();
    at::Tensor b_c = beta.contiguous();
    at::Tensor seq_c = actual_seq_lengths.contiguous();
    at::Tensor idx_c = ssm_state_indices.contiguous();
    at::Tensor bits_c = head_bits.contiguous();
    at::Tensor code_c = head_code_offsets.contiguous();
    at::Tensor row_c = head_row_offsets.contiguous();
    at::Tensor col_c = head_col_offsets.contiguous();

    at::Tensor alog_c;
    at::Tensor dtb_c;
    if (use_fused_gating) {
        alog_c = a_log.value().scalar_type() == at::kFloat
                     ? a_log.value().contiguous()
                     : a_log.value().to(at::kFloat).contiguous();
        dtb_c = dt_bias.value().scalar_type() == at::kFloat
                    ? dt_bias.value().contiguous()
                    : dt_bias.value().to(at::kFloat).contiguous();
    }

    at::Tensor out = at::empty_like(v_c);

    StepQuantRecurrentParams params;
    params.batch_size = static_cast<int32_t>(seq_c.size(0) - 1);
    params.total_tokens = static_cast<int32_t>(q_c.size(0));
    params.num_state_indices = static_cast<int32_t>(idx_c.size(0));
    params.num_k_heads = static_cast<int32_t>(q_c.size(1));
    params.num_v_heads = static_cast<int32_t>(v_c.size(1));
    params.head_k_dim = 128;
    params.head_v_dim = 128;
    params.num_blocks = static_cast<int32_t>(state_pages.size(0));
    params.page_stride = page_stride;
    params.value_group_size = static_cast<int32_t>(value_group_size);
    params.has_accepted = 0;
    params.io_dtype = static_cast<int32_t>(to_scalar_dtype(q_c.scalar_type()));
    params.beta_dtype = static_cast<int32_t>(to_scalar_dtype(b_c.scalar_type()));
    params.use_qk_l2norm = use_qk_l2norm ? 1 : 0;
    params.use_fused_gating = use_fused_gating ? 1 : 0;
    params.decay_stride = static_cast<int32_t>(decay_out.size(1));
    params.scale = static_cast<float>(scale);

    if (params.batch_size <= 0 || params.total_tokens <= 0 || params.num_v_heads <= 0) {
        out.zero_();
        return out;
    }

    const int device_id = static_cast<int>(q_c.device().index());
    const uint32_t aiv_num = query_aiv_core_num(device_id >= 0 ? device_id : 0);
    const uint32_t max_tasks = std::max<uint32_t>(
        static_cast<uint32_t>(params.batch_size),
        static_cast<uint32_t>(params.total_tokens)) * static_cast<uint32_t>(params.num_v_heads);
    const uint32_t block_dim = std::max<uint32_t>(1U, std::min<uint32_t>(aiv_num, max_tasks));

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const void* q_ptr = q_c.data_ptr();
    const void* k_ptr = k_c.data_ptr();
    const void* v_ptr = v_c.data_ptr();
    const void* g_ptr = g_c.data_ptr();
    const void* b_ptr = b_c.data_ptr();
    void* pages_ptr = state_pages.data_ptr();
    const void* seq_ptr = seq_c.data_ptr();
    const void* idx_ptr = idx_c.data_ptr();
    const void* bits_ptr = bits_c.data_ptr();
    const void* code_ptr = code_c.data_ptr();
    const void* row_ptr = row_c.data_ptr();
    const void* col_ptr = col_c.data_ptr();
    const void* alog_ptr = use_fused_gating ? alog_c.data_ptr() : nullptr;
    const void* dtb_ptr = use_fused_gating ? dtb_c.data_ptr() : nullptr;
    void* out_ptr = out.data_ptr();
    void* delta_ptr = delta_out.data_ptr();
    void* knorm_ptr = k_norm_out.data_ptr();
    void* decay_ptr = decay_out.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("stepquant_recurrent_readout");
    cmd.SetCustomHandler([stream, block_dim, q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, pages_ptr,
                          seq_ptr, idx_ptr, bits_ptr, code_ptr, row_ptr, col_ptr,
                          alog_ptr, dtb_ptr, out_ptr, delta_ptr, knorm_ptr, decay_ptr, params]() -> int {
        stepquant_recurrent_readout_impl(
            stream, block_dim,
            q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, pages_ptr, seq_ptr, idx_ptr,
            bits_ptr, code_ptr, row_ptr, col_ptr, alog_ptr, dtb_ptr,
            out_ptr, delta_ptr, knorm_ptr, decay_ptr, params);
        return 0;
    });
    cmd.Run();

    return out;
}

void stepquant_recurrent_writeback(
    const at::Tensor& delta_in,
    const at::Tensor& k_norm_in,
    const at::Tensor& decay_in,
    at::Tensor& state_pages,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& head_bits,
    const at::Tensor& head_code_offsets,
    const at::Tensor& head_row_offsets,
    const at::Tensor& head_col_offsets,
    const at::Tensor& impact,
    int64_t value_group_size,
    int64_t max_blocks)
{
    TORCH_CHECK(delta_in.dim() == 3 && delta_in.scalar_type() == at::kFloat,
                "delta_in must be FP32 [T, H_v, 128]");
    TORCH_CHECK(k_norm_in.dim() == 3 && k_norm_in.scalar_type() == at::kFloat,
                "k_norm_in must be FP32 [T, H_k, 128]");
    TORCH_CHECK(decay_in.dim() == 2 && decay_in.scalar_type() == at::kFloat,
                "decay_in must be FP32 [T, decay_stride]");
    const int32_t page_stride = resolve_state_page_stride(state_pages);
    TORCH_CHECK(actual_seq_lengths.dim() == 1 && actual_seq_lengths.scalar_type() == at::kInt,
                "actual_seq_lengths must be int32 [B + 1]");
    TORCH_CHECK(ssm_state_indices.dim() == 1 && ssm_state_indices.scalar_type() == at::kInt,
                "ssm_state_indices must be int32 [T or B]");

    at::Tensor delta_c = delta_in.contiguous();
    at::Tensor knorm_c = k_norm_in.contiguous();
    at::Tensor decay_c = decay_in.contiguous();
    at::Tensor seq_c = actual_seq_lengths.contiguous();
    at::Tensor idx_c = ssm_state_indices.contiguous();
    at::Tensor bits_c = head_bits.contiguous();
    at::Tensor code_c = head_code_offsets.contiguous();
    at::Tensor row_c = head_row_offsets.contiguous();
    at::Tensor col_c = head_col_offsets.contiguous();
    at::Tensor imp_c = impact.contiguous();

    StepQuantRecurrentParams params;
    params.batch_size = static_cast<int32_t>(seq_c.size(0) - 1);
    params.total_tokens = static_cast<int32_t>(delta_c.size(0));
    params.num_state_indices = static_cast<int32_t>(idx_c.size(0));
    params.num_k_heads = static_cast<int32_t>(knorm_c.size(1));
    params.num_v_heads = static_cast<int32_t>(delta_c.size(1));
    params.head_k_dim = 128;
    params.head_v_dim = 128;
    params.num_blocks = static_cast<int32_t>(state_pages.size(0));
    params.page_stride = page_stride;
    params.value_group_size = static_cast<int32_t>(value_group_size);
    params.has_accepted = 0;
    params.io_dtype = 0;
    params.beta_dtype = 0;
    params.use_qk_l2norm = 0;
    params.use_fused_gating = 0;
    params.decay_stride = static_cast<int32_t>(decay_c.size(1));
    params.scale = 1.0f;

    if (params.batch_size <= 0 || params.total_tokens <= 0 || params.num_v_heads <= 0) {
        return;
    }

    const int device_id = static_cast<int>(delta_c.device().index());
    const uint32_t aiv_num = query_aiv_core_num(device_id >= 0 ? device_id : 0);
    const uint32_t core_cap = (max_blocks > 0)
                                  ? std::min<uint32_t>(aiv_num, static_cast<uint32_t>(max_blocks))
                                  : aiv_num;
    const uint32_t max_tasks = std::max<uint32_t>(
        static_cast<uint32_t>(params.batch_size),
        static_cast<uint32_t>(params.total_tokens)) * static_cast<uint32_t>(params.num_v_heads);
    const uint32_t block_dim = std::max<uint32_t>(1U, std::min<uint32_t>(core_cap, max_tasks));

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const void* delta_ptr = delta_c.data_ptr();
    const void* knorm_ptr = knorm_c.data_ptr();
    const void* decay_ptr = decay_c.data_ptr();
    void* pages_ptr = state_pages.data_ptr();
    const void* seq_ptr = seq_c.data_ptr();
    const void* idx_ptr = idx_c.data_ptr();
    const void* bits_ptr = bits_c.data_ptr();
    const void* code_ptr = code_c.data_ptr();
    const void* row_ptr = row_c.data_ptr();
    const void* col_ptr = col_c.data_ptr();
    const void* imp_ptr = imp_c.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("stepquant_recurrent_writeback");
    cmd.SetCustomHandler([stream, block_dim, delta_ptr, knorm_ptr, decay_ptr, pages_ptr,
                          seq_ptr, idx_ptr, bits_ptr, code_ptr, row_ptr, col_ptr,
                          imp_ptr, params]() -> int {
        stepquant_recurrent_writeback_impl(
            stream, block_dim,
            delta_ptr, knorm_ptr, decay_ptr, pages_ptr, seq_ptr, idx_ptr,
            bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, params);
        return 0;
    });
    cmd.Run();
}

void stepquant_encode_state(
    const at::Tensor& dense_state,
    at::Tensor& state_pages,
    const at::Tensor& state_indices,
    const at::Tensor& head_bits,
    const at::Tensor& head_code_offsets,
    const at::Tensor& head_row_offsets,
    const at::Tensor& head_col_offsets,
    const at::Tensor& impact,
    int64_t value_group_size)
{
    TORCH_CHECK(dense_state.dim() == 4, "dense_state must be [N, H_v, K, V]");
    TORCH_CHECK(dense_state.size(2) == 128 && dense_state.size(3) == 128,
                "stepquant_encode_state requires K == V == 128");
    const int32_t page_stride = resolve_state_page_stride(state_pages);
    TORCH_CHECK(state_indices.dim() == 1 && state_indices.scalar_type() == at::kInt,
                "state_indices must be int32 [N]");

    at::Tensor d_vk = dense_state.transpose(-1, -2).contiguous();
    at::Tensor idx_c = state_indices.contiguous();
    at::Tensor bits_c = head_bits.contiguous();
    at::Tensor code_c = head_code_offsets.contiguous();
    at::Tensor row_c = head_row_offsets.contiguous();
    at::Tensor col_c = head_col_offsets.contiguous();
    at::Tensor imp_c = impact.contiguous();

    StepQuantCodecParams params;
    params.num_seqs = static_cast<int32_t>(d_vk.size(0));
    params.num_v_heads = static_cast<int32_t>(d_vk.size(1));
    params.head_k_dim = static_cast<int32_t>(d_vk.size(3));
    params.head_v_dim = static_cast<int32_t>(d_vk.size(2));
    params.num_blocks = static_cast<int32_t>(state_pages.size(0));
    params.page_stride = page_stride;
    params.value_group_size = static_cast<int32_t>(value_group_size);
    params.dense_dtype = static_cast<int32_t>(to_scalar_dtype(d_vk.scalar_type()));
    params.has_init_mask = 0;

    if (params.num_seqs <= 0 || params.num_v_heads <= 0) {
        return;
    }

    const int device_id = static_cast<int>(d_vk.device().index());
    const uint32_t aiv_num = query_aiv_core_num(device_id >= 0 ? device_id : 0);
    const uint32_t total_tasks = static_cast<uint32_t>(params.num_seqs) * static_cast<uint32_t>(params.num_v_heads);
    const uint32_t block_dim = std::max<uint32_t>(1U, std::min<uint32_t>(aiv_num, total_tasks));

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const void* d_vk_ptr = d_vk.data_ptr();
    void* pages_ptr = state_pages.data_ptr();
    const void* idx_ptr = idx_c.data_ptr();
    const void* bits_ptr = bits_c.data_ptr();
    const void* code_ptr = code_c.data_ptr();
    const void* row_ptr = row_c.data_ptr();
    const void* col_ptr = col_c.data_ptr();
    const void* imp_ptr = imp_c.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("stepquant_encode_state");
    cmd.SetCustomHandler([stream, block_dim, d_vk_ptr, pages_ptr, idx_ptr, bits_ptr,
                          code_ptr, row_ptr, col_ptr, imp_ptr, params]() -> int {
        stepquant_encode_state_impl(
            stream, block_dim, d_vk_ptr, pages_ptr, idx_ptr,
            bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, params);
        return 0;
    });
    cmd.Run();
}

at::Tensor stepquant_decode_state(
    const at::Tensor& state_pages,
    const at::Tensor& state_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    const at::Tensor& head_bits,
    const at::Tensor& head_code_offsets,
    const at::Tensor& head_row_offsets,
    const at::Tensor& head_col_offsets,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t value_group_size,
    c10::optional<at::ScalarType> out_dtype)
{
    TORCH_CHECK(head_k_dim == 128 && head_v_dim == 128,
                "stepquant_decode_state requires K == V == 128");
    const int32_t page_stride = resolve_state_page_stride(state_pages);
    TORCH_CHECK(state_indices.dim() == 1 && state_indices.scalar_type() == at::kInt,
                "state_indices must be int32 [N]");

    const int64_t num_seqs = state_indices.size(0);
    const int64_t num_v_heads = head_bits.size(0);
    const at::ScalarType dtype = out_dtype.value_or(at::kFloat);

    if (num_seqs <= 0 || num_v_heads <= 0) {
        return at::empty(
            {num_seqs, num_v_heads, head_k_dim, head_v_dim},
            state_pages.options().dtype(dtype));
    }

    at::Tensor dense_vk = at::empty(
        {num_seqs, num_v_heads, head_v_dim, head_k_dim},
        state_pages.options().dtype(dtype));

    at::Tensor idx_c = state_indices.contiguous();
    at::Tensor bits_c = head_bits.contiguous();
    at::Tensor code_c = head_code_offsets.contiguous();
    at::Tensor row_c = head_row_offsets.contiguous();
    at::Tensor col_c = head_col_offsets.contiguous();

    const bool has_mask = has_initial_state.has_value() && has_initial_state.value().defined();
    at::Tensor mask_c;
    if (has_mask) {
        mask_c = has_initial_state.value().to(at::kByte).contiguous();
    }

    StepQuantCodecParams params;
    params.num_seqs = static_cast<int32_t>(num_seqs);
    params.num_v_heads = static_cast<int32_t>(num_v_heads);
    params.head_k_dim = static_cast<int32_t>(head_k_dim);
    params.head_v_dim = static_cast<int32_t>(head_v_dim);
    params.num_blocks = static_cast<int32_t>(state_pages.size(0));
    params.page_stride = page_stride;
    params.value_group_size = static_cast<int32_t>(value_group_size);
    params.dense_dtype = static_cast<int32_t>(to_scalar_dtype(dtype));
    params.has_init_mask = has_mask ? 1 : 0;

    const int device_id = static_cast<int>(state_pages.device().index());
    const uint32_t aiv_num = query_aiv_core_num(device_id >= 0 ? device_id : 0);
    const uint32_t total_tasks = static_cast<uint32_t>(params.num_seqs) * static_cast<uint32_t>(params.num_v_heads);
    const uint32_t block_dim = std::max<uint32_t>(1U, std::min<uint32_t>(aiv_num, total_tasks));

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const void* pages_ptr = state_pages.data_ptr();
    const void* idx_ptr = idx_c.data_ptr();
    const void* mask_ptr = has_mask ? mask_c.data_ptr() : nullptr;
    const void* bits_ptr = bits_c.data_ptr();
    const void* code_ptr = code_c.data_ptr();
    const void* row_ptr = row_c.data_ptr();
    const void* col_ptr = col_c.data_ptr();
    void* dense_vk_ptr = dense_vk.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("stepquant_decode_state");
    cmd.SetCustomHandler([stream, block_dim, pages_ptr, idx_ptr, mask_ptr, bits_ptr,
                          code_ptr, row_ptr, col_ptr, dense_vk_ptr, params]() -> int {
        stepquant_decode_state_impl(
            stream, block_dim,
            pages_ptr, idx_ptr, mask_ptr,
            bits_ptr, code_ptr, row_ptr, col_ptr, dense_vk_ptr, params);
        return 0;
    });
    cmd.Run();

    return dense_vk.transpose(-1, -2).contiguous();
}

TORCH_LIBRARY(_stepquant_ascend, m)
{
    m.def(
        "stepquant_recurrent_gdn("
        "Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, "
        "Tensor(a!) state_pages, Tensor actual_seq_lengths, Tensor ssm_state_indices, "
        "Tensor? num_accepted_tokens, Tensor head_bits, Tensor head_code_offsets, "
        "Tensor head_row_offsets, Tensor head_col_offsets, Tensor impact, "
        "float scale, int value_group_size=32, bool use_qk_l2norm=False, "
        "Tensor? a_log=None, Tensor? dt_bias=None) -> Tensor");

    m.def(
        "stepquant_recurrent_readout("
        "Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, "
        "Tensor(a!) state_pages, Tensor actual_seq_lengths, Tensor ssm_state_indices, "
        "Tensor head_bits, Tensor head_code_offsets, Tensor head_row_offsets, "
        "Tensor head_col_offsets, Tensor(b!) delta_out, Tensor(c!) k_norm_out, "
        "Tensor(d!) decay_out, float scale, int value_group_size=32, "
        "bool use_qk_l2norm=False, Tensor? a_log=None, Tensor? dt_bias=None) -> Tensor");

    m.def(
        "stepquant_recurrent_writeback("
        "Tensor delta_in, Tensor k_norm_in, Tensor decay_in, "
        "Tensor(a!) state_pages, Tensor actual_seq_lengths, Tensor ssm_state_indices, "
        "Tensor head_bits, Tensor head_code_offsets, Tensor head_row_offsets, "
        "Tensor head_col_offsets, Tensor impact, int value_group_size=32, "
        "int max_blocks=0) -> ()");

    m.def(
        "stepquant_encode_state("
        "Tensor dense_state, Tensor(a!) state_pages, Tensor state_indices, "
        "Tensor head_bits, Tensor head_code_offsets, Tensor head_row_offsets, "
        "Tensor head_col_offsets, Tensor impact, int value_group_size=32) -> ()");

    m.def(
        "stepquant_decode_state("
        "Tensor state_pages, Tensor state_indices, Tensor? has_initial_state, "
        "Tensor head_bits, Tensor head_code_offsets, Tensor head_row_offsets, "
        "Tensor head_col_offsets, int head_k_dim=128, int head_v_dim=128, "
        "int value_group_size=32, ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(_stepquant_ascend, PrivateUse1, m)
{
    m.impl("stepquant_recurrent_gdn", &stepquant_recurrent_gdn);
    m.impl("stepquant_recurrent_readout", &stepquant_recurrent_readout);
    m.impl("stepquant_recurrent_writeback", &stepquant_recurrent_writeback);
    m.impl("stepquant_encode_state", &stepquant_encode_state);
    m.impl("stepquant_decode_state", &stepquant_decode_state);
}

}  // namespace stepquant_ascend

PYBIND11_MODULE(_stepquant_ascend_C, m)
{
    m.doc() = "Ascend C STEPQuant recurrent-state quantization kernels for vLLM-Ascend";
    m.def(
        "get_device_aiv_num",
        [](int device_id) -> int64_t {
            return static_cast<int64_t>(stepquant_ascend::query_aiv_core_num(device_id));
        },
        pybind11::arg("device_id") = 0,
        "Query Ascend vector core count (ACL_DEVICE_INFO_VECTOR_CORE_NUM) for device_id.");
}
