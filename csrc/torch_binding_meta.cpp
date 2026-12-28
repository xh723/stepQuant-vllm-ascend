/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Meta / FakeTensor implementations for torch.compile and ACLGraph capture.
 */

#include <torch/extension.h>
#include <torch/library.h>

namespace stepquant_ascend {
namespace meta {

at::Tensor stepquant_recurrent_gdn_meta(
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
    (void)query;
    (void)key;
    (void)g;
    (void)beta;
    (void)state_pages;
    (void)actual_seq_lengths;
    (void)ssm_state_indices;
    (void)num_accepted_tokens;
    (void)head_bits;
    (void)head_code_offsets;
    (void)head_row_offsets;
    (void)head_col_offsets;
    (void)impact;
    (void)scale;
    (void)value_group_size;
    (void)use_qk_l2norm;
    (void)a_log;
    (void)dt_bias;
    return at::empty_like(value);
}

at::Tensor stepquant_recurrent_readout_meta(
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
    (void)query;
    (void)key;
    (void)g;
    (void)beta;
    (void)state_pages;
    (void)actual_seq_lengths;
    (void)ssm_state_indices;
    (void)head_bits;
    (void)head_code_offsets;
    (void)head_row_offsets;
    (void)head_col_offsets;
    (void)delta_out;
    (void)k_norm_out;
    (void)decay_out;
    (void)scale;
    (void)value_group_size;
    (void)use_qk_l2norm;
    (void)a_log;
    (void)dt_bias;
    return at::empty_like(value);
}

void stepquant_recurrent_writeback_meta(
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
    (void)delta_in;
    (void)k_norm_in;
    (void)decay_in;
    (void)state_pages;
    (void)actual_seq_lengths;
    (void)ssm_state_indices;
    (void)head_bits;
    (void)head_code_offsets;
    (void)head_row_offsets;
    (void)head_col_offsets;
    (void)impact;
    (void)value_group_size;
    (void)max_blocks;
}

void stepquant_encode_state_meta(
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
    (void)dense_state;
    (void)state_pages;
    (void)state_indices;
    (void)head_bits;
    (void)head_code_offsets;
    (void)head_row_offsets;
    (void)head_col_offsets;
    (void)impact;
    (void)value_group_size;
}

at::Tensor stepquant_decode_state_meta(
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
    (void)has_initial_state;
    (void)head_code_offsets;
    (void)head_row_offsets;
    (void)head_col_offsets;
    (void)value_group_size;
    const at::ScalarType dtype = out_dtype.value_or(at::kFloat);
    return at::empty_symint(
        {state_indices.sym_size(0), head_bits.sym_size(0), head_k_dim, head_v_dim},
        state_pages.options().dtype(dtype));
}

TORCH_LIBRARY_IMPL(_stepquant_ascend, Meta, m)
{
    m.impl("stepquant_recurrent_gdn", &stepquant_recurrent_gdn_meta);
    m.impl("stepquant_recurrent_readout", &stepquant_recurrent_readout_meta);
    m.impl("stepquant_recurrent_writeback", &stepquant_recurrent_writeback_meta);
    m.impl("stepquant_encode_state", &stepquant_encode_state_meta);
    m.impl("stepquant_decode_state", &stepquant_decode_state_meta);
}

}  // namespace meta
}  // namespace stepquant_ascend
