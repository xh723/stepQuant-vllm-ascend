/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Ascend C AIV kernel: Decode STEPQuant contiguous per-head [V, K] packed uint8
 * state pages at state_indices[n] into dense FP32/BF16/FP16 [N, H_v, V, K]
 * (transposed to [N, H_v, K, V] in torch_binding.cpp) with fused has_initial_state zeroing.
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_DECODE_HEAD_SCALAR_CAP = 16;

template <typename DenseT>
class StepQuantDecodeStateKernel {
public:
    __aicore__ inline StepQuantDecodeStateKernel() {}

    __aicore__ inline void Init(
        GM_ADDR statePages,
        GM_ADDR stateIndices,
        GM_ADDR hasInitialState,
        GM_ADDR headBits,
        GM_ADDR headCodeOffsets,
        GM_ADDR headRowOffsets,
        GM_ADDR headColOffsets,
        GM_ADDR denseState,
        const StepQuantCodecParams& params,
        AscendC::TPipe* pipe)
    {
        params_ = params;
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();

        pageGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(statePages));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(stateIndices));
        if (params_.has_init_mask != 0 && hasInitialState != nullptr) {
            hasInitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(hasInitialState));
        }
        headBitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headBits));
        headCodeOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headCodeOffsets));
        headRowOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headRowOffsets));
        headColOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headColOffsets));
        denseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DenseT*>(denseState));

        // Bank-staggered UB layout (148,224 B = 144.75 KiB << 184 KiB):
        //   xBuf_ = 0x00000 (grp 0..7), workBuf_ = 0x10000 (64K+256B),
        //   auxBuf_ = 0x20100 (grp 8..15 -> rF32 in grp 8..15!)
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_WORK_BUF_BYTES);
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        BindAuxViews(auxBuf_, aux_);

        InitAuxConstants(aux_);
        useHeadScalarCache_ = (params_.num_v_heads > 0 &&
                               params_.num_v_heads <= static_cast<int32_t>(SQ_DECODE_HEAD_SCALAR_CAP));
        if (useHeadScalarCache_) {
            for (int32_t h = 0; h < params_.num_v_heads; ++h) {
                headBitsLocal_[h] = headBitsGm_.GetValue(h);
                headCodeOffLocal_[h] = headCodeOffGm_.GetValue(h);
                headRowOffLocal_[h] = headRowOffGm_.GetValue(h);
                headColOffLocal_[h] = headColOffGm_.GetValue(h);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= blockNum_ || params_.num_seqs <= 0 || params_.num_v_heads <= 0) {
            return;
        }
        const uint32_t totalTasks = static_cast<uint32_t>(params_.num_seqs) * static_cast<uint32_t>(params_.num_v_heads);

        for (uint32_t task = blockIdx_; task < totalTasks; task += blockNum_) {
            const int32_t seqIdx = static_cast<int32_t>(task / static_cast<uint32_t>(params_.num_v_heads));
            const int32_t headIdx = static_cast<int32_t>(task % static_cast<uint32_t>(params_.num_v_heads));
            const uint64_t denseBase = static_cast<uint64_t>(task) * SQ_KV;

            const int32_t slot = stateIdxGm_.GetValue(seqIdx);
            bool needZero = (slot < 0 || slot >= params_.num_blocks);
            if (!needZero && params_.has_init_mask != 0) {
                needZero = (hasInitGm_.GetValue(seqIdx) == 0);
            }

            AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();
            if (needZero) {
                AscendC::Duplicate(xF32, 0.0f, static_cast<int32_t>(SQ_KV));
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                const int32_t bits = useHeadScalarCache_ ? headBitsLocal_[headIdx] : headBitsGm_.GetValue(headIdx);
                const int32_t codeOff = useHeadScalarCache_ ? headCodeOffLocal_[headIdx] : headCodeOffGm_.GetValue(headIdx);
                const int32_t rowOff = useHeadScalarCache_ ? headRowOffLocal_[headIdx] : headRowOffGm_.GetValue(headIdx);
                const int32_t colOff = useHeadScalarCache_ ? headColOffLocal_[headIdx] : headColOffGm_.GetValue(headIdx);
                const uint64_t pageBaseByte = static_cast<uint64_t>(slot) * static_cast<uint64_t>(params_.page_stride);

                LoadAndDequantHead(
                    pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff,
                    /*decayScalar=*/1.0f, xBuf_, workBuf_, aux_);
            }

            // Write dense [V=128, K=128] out to GM
            if constexpr (std::is_same<DenseT, float>::value) {
                SyncVToMTE3();
                AscendC::DataCopy(denseGm_[denseBase], xF32, SQ_KV);
                SyncMTE3ToV();
                SyncMTE3ToMTE2();
            } else {
                AscendC::LocalTensor<DenseT> tmpOut = workBuf_.GetWithOffset<DenseT>(SQ_KV, 0);
                AscendC::Cast(tmpOut, xF32, AscendC::RoundMode::CAST_RINT, SQ_KV);
                SyncVToMTE3();
                AscendC::DataCopy(denseGm_[denseBase], tmpOut, SQ_KV);
                SyncMTE3ToV();
                SyncMTE3ToMTE2();
            }
        }
    }

private:
    StepQuantCodecParams params_;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    bool useHeadScalarCache_ = false;

    int32_t headBitsLocal_[SQ_DECODE_HEAD_SCALAR_CAP];
    int32_t headCodeOffLocal_[SQ_DECODE_HEAD_SCALAR_CAP];
    int32_t headRowOffLocal_[SQ_DECODE_HEAD_SCALAR_CAP];
    int32_t headColOffLocal_[SQ_DECODE_HEAD_SCALAR_CAP];

    AscendC::GlobalTensor<uint8_t> pageGm_;
    AscendC::GlobalTensor<int32_t> stateIdxGm_;
    AscendC::GlobalTensor<uint8_t> hasInitGm_;
    AscendC::GlobalTensor<int32_t> headBitsGm_;
    AscendC::GlobalTensor<int32_t> headCodeOffGm_;
    AscendC::GlobalTensor<int32_t> headRowOffGm_;
    AscendC::GlobalTensor<int32_t> headColOffGm_;
    AscendC::GlobalTensor<DenseT> denseGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> auxBuf_;
    StepQuantAuxViews aux_;
};

}  // namespace kernel
}  // namespace stepquant_ascend

#define DEFINE_STEPQUANT_DECODE_KERNEL(NAME, DENSET)                           \
extern "C" __global__ __aicore__ void NAME(                                    \
    __gm__ void* statePages,                                                   \
    __gm__ void* stateIndices,                                                 \
    __gm__ void* hasInitialState,                                              \
    __gm__ void* headBits,                                                     \
    __gm__ void* headCodeOffsets,                                              \
    __gm__ void* headRowOffsets,                                               \
    __gm__ void* headColOffsets,                                               \
    __gm__ void* denseState,                                                   \
    int32_t numSeqs,                                                           \
    int32_t numVHeads,                                                         \
    int32_t numBlocks,                                                         \
    int32_t pageStride,                                                        \
    int32_t valueGroupSize,                                                    \
    int32_t hasInitMask)                                                       \
{                                                                              \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    stepquant_ascend::StepQuantCodecParams params;                             \
    params.num_seqs = numSeqs;                                                 \
    params.num_v_heads = numVHeads;                                            \
    params.head_k_dim = 128;                                                   \
    params.head_v_dim = 128;                                                   \
    params.num_blocks = numBlocks;                                             \
    params.page_stride = pageStride;                                           \
    params.value_group_size = valueGroupSize;                                  \
    params.dense_dtype = 0;                                                    \
    params.has_init_mask = hasInitMask;                                        \
    AscendC::TPipe pipe;                                                       \
    stepquant_ascend::kernel::StepQuantDecodeStateKernel<DENSET> op;           \
    op.Init(reinterpret_cast<GM_ADDR>(statePages),                             \
            reinterpret_cast<GM_ADDR>(stateIndices),                           \
            reinterpret_cast<GM_ADDR>(hasInitialState),                        \
            reinterpret_cast<GM_ADDR>(headBits),                               \
            reinterpret_cast<GM_ADDR>(headCodeOffsets),                        \
            reinterpret_cast<GM_ADDR>(headRowOffsets),                         \
            reinterpret_cast<GM_ADDR>(headColOffsets),                         \
            reinterpret_cast<GM_ADDR>(denseState),                             \
            params, &pipe);                                                    \
    op.Process();                                                              \
}

DEFINE_STEPQUANT_DECODE_KERNEL(stepquant_decode_state_fp32, float)
DEFINE_STEPQUANT_DECODE_KERNEL(stepquant_decode_state_bf16, bfloat16_t)
DEFINE_STEPQUANT_DECODE_KERNEL(stepquant_decode_state_fp16, half)

namespace stepquant_ascend {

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
    const StepQuantCodecParams& params)
{
    auto p_ptr = const_cast<void*>(state_pages);
    auto idx_ptr = const_cast<void*>(state_indices);
    auto init_ptr = const_cast<void*>(has_initial_state);
    auto bits_ptr = const_cast<void*>(head_bits);
    auto code_ptr = const_cast<void*>(head_code_offsets);
    auto row_ptr = const_cast<void*>(head_row_offsets);
    auto col_ptr = const_cast<void*>(head_col_offsets);

    if (params.dense_dtype == static_cast<int32_t>(ScalarDType::FP32)) {
        stepquant_decode_state_fp32<<<block_dim, nullptr, stream>>>(
            p_ptr, idx_ptr, init_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, dense_state,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size, params.has_init_mask);
    } else if (params.dense_dtype == static_cast<int32_t>(ScalarDType::BF16)) {
        stepquant_decode_state_bf16<<<block_dim, nullptr, stream>>>(
            p_ptr, idx_ptr, init_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, dense_state,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size, params.has_init_mask);
    } else {
        stepquant_decode_state_fp16<<<block_dim, nullptr, stream>>>(
            p_ptr, idx_ptr, init_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, dense_state,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size, params.has_init_mask);
    }
}

}  // namespace stepquant_ascend
