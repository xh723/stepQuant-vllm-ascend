/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Ascend C AIV kernel: Encode dense prefill boundary states [N, H_v, V, K]
 * (transposed from [N, H_v, K, V] in torch_binding.cpp) into STEPQuant
 * contiguous per-head [V, K] packed uint8 state pages at state_indices[n].
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

template <typename DenseT>
class StepQuantEncodeStateKernel {
public:
    __aicore__ inline StepQuantEncodeStateKernel() {}

    __aicore__ inline void Init(
        GM_ADDR denseState,
        GM_ADDR statePages,
        GM_ADDR stateIndices,
        GM_ADDR headBits,
        GM_ADDR headCodeOffsets,
        GM_ADDR headRowOffsets,
        GM_ADDR headColOffsets,
        GM_ADDR impact,
        const StepQuantCodecParams& params,
        AscendC::TPipe* pipe)
    {
        params_ = params;
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();

        denseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DenseT*>(denseState));
        pageGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(statePages));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(stateIndices));
        headBitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headBits));
        headCodeOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headCodeOffsets));
        headRowOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headRowOffsets));
        headColOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headColOffsets));
        impactGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(impact));

        // Total UB: 64K + 64K + 17K + 16.5K + 1K = 162.5 KiB < 184 KiB
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(stripeBuf_, SQ_STRIPE_BUF_BYTES);
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        pipe_->InitBuffer(metaBuf_, 1024);
        BindAuxViews(auxBuf_, aux_);

        headBitsCache_ = metaBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, 0);
        headCodeOffCache_ = metaBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, 256);
        headRowOffCache_ = metaBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, 512);
        headColOffCache_ = metaBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, 768);
        useHeadMetaCache_ = (params_.num_v_heads > 0 &&
                             params_.num_v_heads <= static_cast<int32_t>(SQ_BATCH_HEAD_CAP));
        if (useHeadMetaCache_) {
            LoadInt32Pad(headBitsCache_, headBitsGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headCodeOffCache_, headCodeOffGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headRowOffCache_, headRowOffGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headColOffCache_, headColOffGm_, static_cast<uint32_t>(params_.num_v_heads));
        }

        InitAuxConstants(aux_);
        if (useHeadMetaCache_) {
            SyncMTE2ToS();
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

            const int32_t slot = stateIdxGm_.GetValue(seqIdx);
            if (slot < 0 || slot >= params_.num_blocks) {
                continue;
            }

            const int32_t bits = useHeadMetaCache_ ? headBitsCache_.GetValue(headIdx) : headBitsGm_.GetValue(headIdx);
            const int32_t codeOff = useHeadMetaCache_ ? headCodeOffCache_.GetValue(headIdx) : headCodeOffGm_.GetValue(headIdx);
            const int32_t rowOff = useHeadMetaCache_ ? headRowOffCache_.GetValue(headIdx) : headRowOffGm_.GetValue(headIdx);
            const int32_t colOff = useHeadMetaCache_ ? headColOffCache_.GetValue(headIdx) : headColOffGm_.GetValue(headIdx);
            const uint64_t pageBaseByte = static_cast<uint64_t>(slot) * static_cast<uint64_t>(params_.page_stride);
            const uint64_t denseBase = static_cast<uint64_t>(task) * SQ_KV;

            // Load dense [V=128, K=128] into xBuf_ as FP32
            AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();
            if constexpr (std::is_same<DenseT, float>::value) {
                AscendC::DataCopy(xF32, denseGm_[denseBase], SQ_KV);
                if (bits != 16) {
                    AscendC::DataCopy(aux_.wF32, impactGm_[static_cast<uint64_t>(headIdx) * SQ_K], SQ_K);
                }
                SyncMTE2ToV();
            } else {
                AscendC::LocalTensor<DenseT> tmpIn = workBuf_.GetWithOffset<DenseT>(SQ_KV, 0);
                AscendC::DataCopy(tmpIn, denseGm_[denseBase], SQ_KV);
                if (bits != 16) {
                    AscendC::DataCopy(aux_.wF32, impactGm_[static_cast<uint64_t>(headIdx) * SQ_K], SQ_K);
                }
                SyncMTE2ToV();
                AscendC::Cast(xF32[0], tmpIn[0], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
                AscendC::Cast(xF32[SQ_HALF_KV], tmpIn[SQ_HALF_KV], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
                AscendC::PipeBarrier<PIPE_V>();
            }

            FitPackAndStoreHead(
                pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff,
                aux_.wF32, xBuf_, workBuf_, stripeBuf_, aux_);
        }
    }

private:
    __aicore__ inline void LoadInt32Pad(
        const AscendC::LocalTensor<int32_t>& dst,
        const AscendC::GlobalTensor<int32_t>& src,
        uint32_t count)
    {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = count * sizeof(int32_t);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPadExtParams<int32_t> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 0;
        AscendC::DataCopyPad(dst, src, copyParams, padParams);
    }

    StepQuantCodecParams params_;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    bool useHeadMetaCache_ = false;

    AscendC::GlobalTensor<DenseT> denseGm_;
    AscendC::GlobalTensor<uint8_t> pageGm_;
    AscendC::GlobalTensor<int32_t> stateIdxGm_;
    AscendC::GlobalTensor<int32_t> headBitsGm_;
    AscendC::GlobalTensor<int32_t> headCodeOffGm_;
    AscendC::GlobalTensor<int32_t> headRowOffGm_;
    AscendC::GlobalTensor<int32_t> headColOffGm_;
    AscendC::GlobalTensor<float> impactGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stripeBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> auxBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaBuf_;
    StepQuantAuxViews aux_;
    AscendC::LocalTensor<int32_t> headBitsCache_;
    AscendC::LocalTensor<int32_t> headCodeOffCache_;
    AscendC::LocalTensor<int32_t> headRowOffCache_;
    AscendC::LocalTensor<int32_t> headColOffCache_;
};

}  // namespace kernel
}  // namespace stepquant_ascend

#define DEFINE_STEPQUANT_ENCODE_KERNEL(NAME, DENSET)                           \
extern "C" __global__ __aicore__ void NAME(                                    \
    __gm__ void* denseState,                                                   \
    __gm__ void* statePages,                                                   \
    __gm__ void* stateIndices,                                                 \
    __gm__ void* headBits,                                                     \
    __gm__ void* headCodeOffsets,                                              \
    __gm__ void* headRowOffsets,                                               \
    __gm__ void* headColOffsets,                                               \
    __gm__ void* impact,                                                       \
    int32_t numSeqs,                                                           \
    int32_t numVHeads,                                                         \
    int32_t numBlocks,                                                         \
    int32_t pageStride,                                                        \
    int32_t valueGroupSize)                                                    \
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
    params.has_init_mask = 0;                                                  \
    AscendC::TPipe pipe;                                                       \
    stepquant_ascend::kernel::StepQuantEncodeStateKernel<DENSET> op;           \
    op.Init(reinterpret_cast<GM_ADDR>(denseState),                             \
            reinterpret_cast<GM_ADDR>(statePages),                             \
            reinterpret_cast<GM_ADDR>(stateIndices),                           \
            reinterpret_cast<GM_ADDR>(headBits),                               \
            reinterpret_cast<GM_ADDR>(headCodeOffsets),                        \
            reinterpret_cast<GM_ADDR>(headRowOffsets),                         \
            reinterpret_cast<GM_ADDR>(headColOffsets),                         \
            reinterpret_cast<GM_ADDR>(impact),                                 \
            params, &pipe);                                                    \
    op.Process();                                                              \
}

DEFINE_STEPQUANT_ENCODE_KERNEL(stepquant_encode_state_fp32, float)
DEFINE_STEPQUANT_ENCODE_KERNEL(stepquant_encode_state_bf16, bfloat16_t)
DEFINE_STEPQUANT_ENCODE_KERNEL(stepquant_encode_state_fp16, half)

namespace stepquant_ascend {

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
    const StepQuantCodecParams& params)
{
    auto d_ptr = const_cast<void*>(dense_state);
    auto idx_ptr = const_cast<void*>(state_indices);
    auto bits_ptr = const_cast<void*>(head_bits);
    auto code_ptr = const_cast<void*>(head_code_offsets);
    auto row_ptr = const_cast<void*>(head_row_offsets);
    auto col_ptr = const_cast<void*>(head_col_offsets);
    auto imp_ptr = const_cast<void*>(impact);

    if (params.dense_dtype == static_cast<int32_t>(ScalarDType::FP32)) {
        stepquant_encode_state_fp32<<<block_dim, nullptr, stream>>>(
            d_ptr, state_pages, idx_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size);
    } else if (params.dense_dtype == static_cast<int32_t>(ScalarDType::BF16)) {
        stepquant_encode_state_bf16<<<block_dim, nullptr, stream>>>(
            d_ptr, state_pages, idx_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size);
    } else {
        stepquant_encode_state_fp16<<<block_dim, nullptr, stream>>>(
            d_ptr, state_pages, idx_ptr, bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr,
            params.num_seqs, params.num_v_heads, params.num_blocks,
            params.page_stride, params.value_group_size);
    }
}

}  // namespace stepquant_ascend
