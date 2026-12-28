/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 */

#pragma once

#include <cstdint>

namespace stepquant_ascend {

enum class ScalarDType : int32_t {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

struct StepQuantRecurrentParams {
    int32_t batch_size;        // B: number of sequences in actual_seq_lengths (len = B + 1)
    int32_t total_tokens;      // T: total tokens in q, k, v, g/a, beta/b
    int32_t num_state_indices; // Length of ssm_state_indices tensor (T or B)
    int32_t num_k_heads;       // H_k (e.g. 4 per TP rank for Qwen3.8-27B @ TP4)
    int32_t num_v_heads;       // H_v (e.g. 12 per TP rank for Qwen3.8-27B @ TP4)
    int32_t head_k_dim;        // K = 128
    int32_t head_v_dim;        // V = 128
    int32_t num_blocks;        // Total physical slots in state_pages
    int32_t page_stride;       // Bytes per block page (ssm_state.shape[1], 32B aligned)
    int32_t value_group_size;  // G = 32 (for Qwen INT2 row-scale groups)
    int32_t has_accepted;      // 1 if num_accepted_tokens is provided, else 0
    int32_t io_dtype;          // ScalarDType for query/key/value/out (FP16 or BF16)
    int32_t beta_dtype;        // ScalarDType for beta/b (FP16, BF16, or FP32)
    int32_t use_qk_l2norm;     // 1 to fuse FP32 Q/K L2 normalization (eps=1e-6) inside kernel
    int32_t use_fused_gating;  // 1 to fuse GDN gating (A_log, a, b, dt_bias) inside kernel
    int32_t decay_stride;      // 32B-aligned row stride (in floats) for dual-stream decay_buf
    float scale;               // Query scale (default K^-0.5)
};

struct StepQuantCodecParams {
    int32_t num_seqs;          // N: number of sequences to encode/decode
    int32_t num_v_heads;       // H_v
    int32_t head_k_dim;        // K = 128
    int32_t head_v_dim;        // V = 128
    int32_t num_blocks;        // Total physical slots in state_pages
    int32_t page_stride;       // Bytes per block page
    int32_t value_group_size;  // G = 32
    int32_t dense_dtype;       // ScalarDType for dense state tensor (FP32, BF16, FP16)
    int32_t has_init_mask;     // For decode: 1 if has_initial_state mask is provided
};

// Host launch wrappers compiled inside stepquant_ascend_kernels (Ascend C)
void stepquant_recurrent_gdn_impl(
    void* stream,
    uint32_t block_dim,
    const void* query,
    const void* key,
    const void* value,
    const void* g,
    const void* beta,
    void* state_pages,
    const void* actual_seq_lengths,
    const void* ssm_state_indices,
    const void* num_accepted_tokens,
    const void* head_bits,
    const void* head_code_offsets,
    const void* head_row_offsets,
    const void* head_col_offsets,
    const void* impact,
    const void* a_log,
    const void* dt_bias,
    void* attn_out,
    const StepQuantRecurrentParams& params);

// Dual-stream Phase 1 (main stream): dequant + delta update + readout + FP16 pivot writeback
void stepquant_recurrent_readout_impl(
    void* stream,
    uint32_t block_dim,
    const void* query,
    const void* key,
    const void* value,
    const void* g,
    const void* beta,
    void* state_pages,
    const void* actual_seq_lengths,
    const void* ssm_state_indices,
    const void* head_bits,
    const void* head_code_offsets,
    const void* head_row_offsets,
    const void* head_col_offsets,
    const void* a_log,
    const void* dt_bias,
    void* attn_out,
    void* delta_out,
    void* k_norm_out,
    void* decay_out,
    const StepQuantRecurrentParams& params);

// Dual-stream Phase 2 (writeback stream): integer-head delta replay + dual-axis WLS fit + bitpack
void stepquant_recurrent_writeback_impl(
    void* stream,
    uint32_t block_dim,
    const void* delta_in,
    const void* k_norm_in,
    const void* decay_in,
    void* state_pages,
    const void* actual_seq_lengths,
    const void* ssm_state_indices,
    const void* head_bits,
    const void* head_code_offsets,
    const void* head_row_offsets,
    const void* head_col_offsets,
    const void* impact,
    const StepQuantRecurrentParams& params);

void stepquant_encode_state_impl(
    void* stream,
    uint32_t block_dim,
    const void* dense_state,
    void* state_pages,
    const void* state_indices,
    const void* head_bits,
    const void* head_code_offsets,
    const void* head_row_offsets,
    const void* head_col_offsets,
    const void* impact,
    const StepQuantCodecParams& params);

void stepquant_decode_state_impl(
    void* stream,
    uint32_t block_dim,
    const void* state_pages,
    const void* state_indices,
    const void* has_initial_state,
    const void* head_bits,
    const void* head_code_offsets,
    const void* head_row_offsets,
    const void* head_col_offsets,
    void* dense_state,
    const StepQuantCodecParams& params);

}  // namespace stepquant_ascend
