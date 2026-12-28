/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Dual-Stream Phase 2 (Background Writeback Stream, overlapped with AIC Cube out_proj/MLP):
 *   Replays the exact rank-1 delta update on integer heads (skipping FP16 pivots already
 *   written by Phase 1), then runs Key-Row-Aware Dual-Axis 3-pass WLS fitting + bitpack
 *   + contiguous MTE3 page writeback.
 *
 *   Load balancing: compacts integer heads (`bits != 16`) in Init() before distributing
 *   `activeBatches * numIntHeads` uniformly across all AIV cores.
 *
 *   Formally verified 1-bit hardware event-flag safety (CANN 9.1.0 dav_c220):
 *     - Dedicated AllocEventIDs: storeToVEv_, prefetchVToMte2Ev_, prefetchMte2ToVEv_.
 *     - Zero MTE3_MTE2 events; strict transitive MTE3 -> V -> MTE2 via WaitPendingStore()
 *       before LoadAndDequantHead() and SyncVToMTE2() before every MTE2 load.
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_WB_IMPACT_CACHE_HEADS = 12;
constexpr uint32_t SQ_WB_HEAD_SCALAR_CAP = 16;
constexpr uint32_t SQ_WB_IMPACT_CACHE_BYTES = SQ_WB_IMPACT_CACHE_HEADS * SQ_K * sizeof(float);  // 6144 B

class StepQuantRecurrentWritebackKernel {
public:
    __aicore__ inline StepQuantRecurrentWritebackKernel() {}

    __aicore__ inline void Init(
        GM_ADDR deltaIn,
        GM_ADDR kNormIn,
        GM_ADDR decayIn,
        GM_ADDR statePages,
        GM_ADDR actualSeqLengths,
        GM_ADDR ssmStateIndices,
        GM_ADDR headBits,
        GM_ADDR headCodeOffsets,
        GM_ADDR headRowOffsets,
        GM_ADDR headColOffsets,
        GM_ADDR impact,
        const StepQuantRecurrentParams& params,
        AscendC::TPipe* pipe)
    {
        params_ = params;
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();

        deltaInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(deltaIn));
        kNormInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kNormIn));
        decayInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(decayIn));
        pageGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(statePages));
        seqLenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqLengths));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ssmStateIndices));
        headBitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headBits));
        headCodeOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headCodeOffsets));
        headRowOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headRowOffsets));
        headColOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headColOffsets));
        impactGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(impact));

        // Bank-staggered UB allocation (total = 172,544 B = 168.50 KiB << 184 KiB)
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_WORK_BUF_BYTES);
        pipe_->InitBuffer(stripeBuf_, SQ_STRIPE_BUF_BYTES);
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        pipe_->InitBuffer(impactCacheBuf_, SQ_WB_IMPACT_CACHE_BYTES);
        BindAuxViews(auxBuf_, aux_);
        impactCache_ = impactCacheBuf_.Get<float>();

        storeToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
        prefetchVToMte2Ev_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        prefetchMte2ToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
        hasPendingStore_ = false;
        hasPrefetchedHead_ = false;
        cachedQkTok_ = -1;
        cachedKHead_ = -1;
        impactLoadedMask_ = 0U;

        useHeadScalarCache_ = (params_.num_v_heads > 0 &&
                               params_.num_v_heads <= static_cast<int32_t>(SQ_WB_HEAD_SCALAR_CAP));
        useImpactCache_ = (params_.num_v_heads > 0 &&
                           params_.num_v_heads <= static_cast<int32_t>(SQ_WB_IMPACT_CACHE_HEADS));

        InitAuxConstants(aux_);

        // Compact integer heads (`bits != 16`) for balanced load distribution across AIV cores.
        numIntHeads_ = 0;
        if (useHeadScalarCache_) {
            for (int32_t h = 0; h < params_.num_v_heads; ++h) {
                const int32_t bw = headBitsGm_.GetValue(h);
                headBitsLocal_[h] = bw;
                headCodeOffLocal_[h] = headCodeOffGm_.GetValue(h);
                headRowOffLocal_[h] = headRowOffGm_.GetValue(h);
                headColOffLocal_[h] = headColOffGm_.GetValue(h);
                if (bw != 16) {
                    intHeadList_[numIntHeads_++] = h;
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= blockNum_ || params_.batch_size <= 0 || params_.num_v_heads <= 0) {
            Cleanup();
            return;
        }
        const uint32_t headsPerBatch = useHeadScalarCache_
                                           ? static_cast<uint32_t>(numIntHeads_)
                                           : static_cast<uint32_t>(params_.num_v_heads);
        if (headsPerBatch == 0U) {
            Cleanup();
            return;
        }
        const int32_t gqaRatio = (params_.num_k_heads > 0) ? (params_.num_v_heads / params_.num_k_heads) : 1;

        uint32_t activeBatches = 0;
        for (int32_t b = 0; b < params_.batch_size; ++b) {
            if (seqLenGm_.GetValue(b + 1) == 1) {
                ++activeBatches;
            }
        }

        const uint32_t totalTasks = activeBatches * headsPerBatch;
        const uint32_t basePerCore = totalTasks / blockNum_;
        const uint32_t extra = totalTasks % blockNum_;
        const uint32_t myStart = blockIdx_ * basePerCore + ((blockIdx_ < extra) ? blockIdx_ : extra);
        const uint32_t myCount = basePerCore + ((blockIdx_ < extra) ? 1U : 0U);
        const uint32_t myEnd = myStart + myCount;

        int32_t seq1 = seqLenGm_.GetValue(0);
        uint32_t taskIdx = 0;

        for (int32_t batchIdx = 0; batchIdx < params_.batch_size; ++batchIdx) {
            int32_t seqLen = seqLenGm_.GetValue(batchIdx + 1);
            if (seqLen <= 0) {
                continue;
            }
            if (seqLen != 1 || seq1 < 0 || (seq1 + seqLen) > params_.total_tokens) {
                Cleanup();
                return;
            }

            const int32_t seq0 = seq1;
            seq1 += seqLen;

            const uint32_t batchTaskStart = taskIdx;
            const uint32_t batchTaskEnd = taskIdx + headsPerBatch;
            taskIdx = batchTaskEnd;

            if (batchTaskEnd <= myStart || batchTaskStart >= myEnd) {
                continue;
            }

            const int32_t stateSlot = stateIdxGm_.GetValue(seq0);
            if (stateSlot < 0 || stateSlot >= params_.num_blocks) {
                WaitPendingStore();
                DiscardPendingPrefetch();
                continue;
            }

            const uint32_t iStart = (myStart > batchTaskStart) ? (myStart - batchTaskStart) : 0U;
            const uint32_t iEnd = (myEnd < batchTaskEnd) ? (myEnd - batchTaskStart) : headsPerBatch;

            int32_t nextBatchSlot = -1;
            if (batchTaskEnd < myEnd) {
                int32_t peekSeq0 = seq1;
                for (int32_t nb = batchIdx + 1; nb < params_.batch_size; ++nb) {
                    int32_t nsl = seqLenGm_.GetValue(nb + 1);
                    if (nsl > 0) {
                        if (nsl == 1 && peekSeq0 >= 0 && (peekSeq0 + 1) <= params_.total_tokens) {
                            int32_t nslot = stateIdxGm_.GetValue(peekSeq0);
                            if (nslot >= 0 && nslot < params_.num_blocks && nslot != stateSlot) {
                                nextBatchSlot = nslot;
                            }
                        }
                        break;
                    }
                }
            }

            for (uint32_t idx = iStart; idx < iEnd; ++idx) {
                const int32_t headIdx = useHeadScalarCache_ ? intHeadList_[idx] : static_cast<int32_t>(idx);
                const int32_t bits = GetHeadBits(headIdx);
                if (bits == 16) {
                    continue;
                }
                int32_t nextSlot = -1;
                int32_t nextHeadIdx = -1;
                if (idx + 1 < iEnd) {
                    nextSlot = stateSlot;
                    nextHeadIdx = useHeadScalarCache_ ? intHeadList_[idx + 1] : static_cast<int32_t>(idx + 1);
                } else if (nextBatchSlot >= 0) {
                    nextSlot = nextBatchSlot;
                    nextHeadIdx = useHeadScalarCache_ ? intHeadList_[0] : 0;
                }
                ProcessOneHead(seq0, headIdx, headIdx / gqaRatio, stateSlot, nextSlot, nextHeadIdx);
            }
        }

        Cleanup();
    }

private:
    __aicore__ inline int32_t GetHeadBits(int32_t h) const
    {
        return useHeadScalarCache_ ? headBitsLocal_[h] : headBitsGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadCodeOff(int32_t h) const
    {
        return useHeadScalarCache_ ? headCodeOffLocal_[h] : headCodeOffGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadRowOff(int32_t h) const
    {
        return useHeadScalarCache_ ? headRowOffLocal_[h] : headRowOffGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadColOff(int32_t h) const
    {
        return useHeadScalarCache_ ? headColOffLocal_[h] : headColOffGm_.GetValue(h);
    }

    __aicore__ inline void MarkPendingStore()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(storeToVEv_);
        hasPendingStore_ = true;
    }

    __aicore__ inline void WaitPendingStore()
    {
        if (hasPendingStore_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(storeToVEv_);
            hasPendingStore_ = false;
        }
    }

    __aicore__ inline void DiscardPendingPrefetch()
    {
        if (hasPrefetchedHead_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv_);
            hasPrefetchedHead_ = false;
        }
    }

    __aicore__ inline void Cleanup()
    {
        WaitPendingStore();
        DiscardPendingPrefetch();
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(storeToVEv_);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(prefetchVToMte2Ev_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv_);
    }

    __aicore__ inline void ProcessOneHead(
        int32_t seq0,
        int32_t headIdx,
        int32_t kHeadIdx,
        int32_t stateSlot,
        int32_t nextSlot,
        int32_t nextHeadIdx)
    {
        const int32_t bits = GetHeadBits(headIdx);
        const int32_t codeOff = GetHeadCodeOff(headIdx);
        const int32_t rowOff = GetHeadRowOff(headIdx);
        const int32_t colOff = GetHeadColOff(headIdx);
        const uint64_t pageBaseByte = static_cast<uint64_t>(stateSlot) * static_cast<uint64_t>(params_.page_stride);

        // Read scalar decay & load delta[128] (+ cached k_norm[128]) while prior MTE3 store runs!
        // Note: aux_.deltaF32 and aux_.kF32 are disjoint from xBuf_ (source of prior MTE3 store).
        const uint64_t decOff = static_cast<uint64_t>(seq0) * static_cast<uint64_t>(params_.decay_stride) + headIdx;
        const float decay0 = decayInGm_.GetValue(decOff);

        const bool needK = (cachedQkTok_ != seq0 || cachedKHead_ != kHeadIdx);
        const uint64_t deltaOff = (static_cast<uint64_t>(seq0) * params_.num_v_heads + headIdx) * SQ_V;
        SyncVToMTE2();
        AscendC::DataCopy(aux_.deltaF32, deltaInGm_[deltaOff], SQ_V);
        if (needK) {
            const uint64_t kOff = (static_cast<uint64_t>(seq0) * params_.num_k_heads + kHeadIdx) * SQ_K;
            AscendC::DataCopy(aux_.kF32, kNormInGm_[kOff], SQ_K);
            cachedQkTok_ = seq0;
            cachedKHead_ = kHeadIdx;
        }
        SyncMTE2ToV();

        // Fence prior head's MTE3 writeback on PIPE_V before LoadAndDequantHead
        // (strict MTE3 -> V -> MTE2 transitivity; zero GM RAW / UB WAR races!).
        WaitPendingStore();

        const bool usePrefetch = hasPrefetchedHead_;
        hasPrefetchedHead_ = false;

        bool needLoadImpact = false;
        AscendC::LocalTensor<float> impactTarget = aux_.wF32;
        if (useImpactCache_) {
            impactTarget = impactCache_[static_cast<uint32_t>(headIdx) * SQ_K];
            const uint32_t bitMask = 1U << static_cast<uint32_t>(headIdx);
            if ((impactLoadedMask_ & bitMask) == 0U) {
                needLoadImpact = true;
                impactLoadedMask_ |= bitMask;
            }
        } else {
            needLoadImpact = true;
        }

        // Bit-exact reconstruction of D_t * S_{t-1}
        LoadAndDequantHead(
            pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff, decay0,
            xBuf_, workBuf_, aux_,
            /*loadImpact=*/needLoadImpact,
            &impactGm_,
            static_cast<uint64_t>(headIdx) * SQ_K,
            &impactTarget,
            /*prefetchedHead=*/usePrefetch,
            &stripeBuf_,
            prefetchMte2ToVEv_);

        // Bit-exact rank-1 replay: X_t = D_t * S_{t-1} + outer(delta, k_norm)
        AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();
        BrcbRowVec128(aux_.brcbRow, aux_.deltaF32);
        AscendC::PipeBarrier<PIPE_V>();
        Rank1AddOuterVK128(xF32, aux_.kF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();

        bool prefetchNext = false;
        uint64_t nextHeadGmByte = 0;
        uint32_t nextHeadFetchBytes = 0;
        if (nextSlot >= 0 && nextHeadIdx >= 0) {
            const int32_t nextBits = GetHeadBits(nextHeadIdx);
            if (nextBits != 16) {
                const int32_t nextCodeOff = GetHeadCodeOff(nextHeadIdx);
                const int32_t nextRowOff = GetHeadRowOff(nextHeadIdx);
                const int32_t nextColOff = GetHeadColOff(nextHeadIdx);
                const bool nextContig = IsContiguousHeadLayout(nextBits, nextCodeOff, nextRowOff, nextColOff);
                nextHeadGmByte = static_cast<uint64_t>(nextSlot) * static_cast<uint64_t>(params_.page_stride) +
                                 static_cast<uint64_t>(nextCodeOff);
                nextHeadFetchBytes = nextContig ? HeadTotalBytesForBits(nextBits) : CodeBytesForBits(nextBits);
                prefetchNext = true;
            }
        }

        FitPackAndStoreHead(
            pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff,
            impactTarget, xBuf_, workBuf_, stripeBuf_, aux_,
            /*deferStoreSync=*/true,
            prefetchNext,
            nextHeadGmByte,
            nextHeadFetchBytes,
            prefetchMte2ToVEv_,
            prefetchVToMte2Ev_);
        if (prefetchNext) {
            hasPrefetchedHead_ = true;
        }
        MarkPendingStore();
    }

private:
    StepQuantRecurrentParams params_;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    AscendC::TEventID storeToVEv_ = 0;
    AscendC::TEventID prefetchVToMte2Ev_ = 0;
    AscendC::TEventID prefetchMte2ToVEv_ = 0;
    bool hasPendingStore_ = false;
    bool hasPrefetchedHead_ = false;
    bool useHeadScalarCache_ = false;
    bool useImpactCache_ = false;
    uint32_t impactLoadedMask_ = 0U;
    int32_t cachedQkTok_ = -1;
    int32_t cachedKHead_ = -1;
    int32_t numIntHeads_ = 0;

    int32_t headBitsLocal_[SQ_WB_HEAD_SCALAR_CAP];
    int32_t headCodeOffLocal_[SQ_WB_HEAD_SCALAR_CAP];
    int32_t headRowOffLocal_[SQ_WB_HEAD_SCALAR_CAP];
    int32_t headColOffLocal_[SQ_WB_HEAD_SCALAR_CAP];
    int32_t intHeadList_[SQ_WB_HEAD_SCALAR_CAP];

    AscendC::GlobalTensor<float> deltaInGm_;
    AscendC::GlobalTensor<float> kNormInGm_;
    AscendC::GlobalTensor<float> decayInGm_;
    AscendC::GlobalTensor<uint8_t> pageGm_;
    AscendC::GlobalTensor<int32_t> seqLenGm_;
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> impactCacheBuf_;
    StepQuantAuxViews aux_;
    AscendC::LocalTensor<float> impactCache_;
};

}  // namespace kernel
}  // namespace stepquant_ascend

extern "C" __global__ __aicore__ void stepquant_recurrent_writeback_kernel(
    __gm__ void* deltaIn,
    __gm__ void* kNormIn,
    __gm__ void* decayIn,
    __gm__ void* statePages,
    __gm__ void* actualSeqLengths,
    __gm__ void* ssmStateIndices,
    __gm__ void* headBits,
    __gm__ void* headCodeOffsets,
    __gm__ void* headRowOffsets,
    __gm__ void* headColOffsets,
    __gm__ void* impact,
    int32_t batchSize,
    int32_t totalTokens,
    int32_t numStateIndices,
    int32_t numKHeads,
    int32_t numVHeads,
    int32_t numBlocks,
    int32_t pageStride,
    int32_t valueGroupSize,
    int32_t decayStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    stepquant_ascend::StepQuantRecurrentParams params;
    params.batch_size = batchSize;
    params.total_tokens = totalTokens;
    params.num_state_indices = numStateIndices;
    params.num_k_heads = numKHeads;
    params.num_v_heads = numVHeads;
    params.head_k_dim = 128;
    params.head_v_dim = 128;
    params.num_blocks = numBlocks;
    params.page_stride = pageStride;
    params.value_group_size = valueGroupSize;
    params.has_accepted = 0;
    params.io_dtype = 0;
    params.beta_dtype = 0;
    params.use_qk_l2norm = 0;
    params.use_fused_gating = 0;
    params.decay_stride = decayStride;
    params.scale = 1.0f;
    AscendC::TPipe pipe;
    stepquant_ascend::kernel::StepQuantRecurrentWritebackKernel op;
    op.Init(reinterpret_cast<GM_ADDR>(deltaIn),
            reinterpret_cast<GM_ADDR>(kNormIn),
            reinterpret_cast<GM_ADDR>(decayIn),
            reinterpret_cast<GM_ADDR>(statePages),
            reinterpret_cast<GM_ADDR>(actualSeqLengths),
            reinterpret_cast<GM_ADDR>(ssmStateIndices),
            reinterpret_cast<GM_ADDR>(headBits),
            reinterpret_cast<GM_ADDR>(headCodeOffsets),
            reinterpret_cast<GM_ADDR>(headRowOffsets),
            reinterpret_cast<GM_ADDR>(headColOffsets),
            reinterpret_cast<GM_ADDR>(impact),
            params, &pipe);
    op.Process();
}

namespace stepquant_ascend {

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
    const StepQuantRecurrentParams& params)
{
    stepquant_recurrent_writeback_kernel<<<block_dim, nullptr, stream>>>(
        const_cast<void*>(delta_in),
        const_cast<void*>(k_norm_in),
        const_cast<void*>(decay_in),
        state_pages,
        const_cast<void*>(actual_seq_lengths),
        const_cast<void*>(ssm_state_indices),
        const_cast<void*>(head_bits),
        const_cast<void*>(head_code_offsets),
        const_cast<void*>(head_row_offsets),
        const_cast<void*>(head_col_offsets),
        const_cast<void*>(impact),
        params.batch_size,
        params.total_tokens,
        params.num_state_indices,
        params.num_k_heads,
        params.num_v_heads,
        params.num_blocks,
        params.page_stride,
        params.value_group_size,
        params.decay_stride);
}

}  // namespace stepquant_ascend
