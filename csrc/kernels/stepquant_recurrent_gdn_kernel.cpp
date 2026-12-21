/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Fused single-pass Ascend C AIV kernel for STEPQuant Gated DeltaNet decode:
 *   1. Contiguous core partitioning with GQA Q/K vector reuse and batched
 *      vectorized Exp(g) + beta loading per token.
 *   2. Single compressed HBM read + pipelined flat-quarter unpack + Brcb row scale.
 *   3. Fully vectorized FP32 Gated Delta-Rule recurrence & readout via Brcb +
 *      multi-repeat Mul / MulAddDst + 7-step binary tree reduction (zero 128-iter
 *      scalar Axpy loops).
 *   4. Vectorized Key-Row-Aware Dual-Axis Fitting (128-elem IEEE Div reciprocal +
 *      Brcb row scaling + striped WLS tree reduction) & deferred MTE3 writeback
 *      overlapped with the next head's scalar/QKV setup.
 *   5. ACLGraph FULL_DECODE_ONLY safe: actively zeroes padded trailing output
 *      rows [seq1, total_tokens) and NULL/PAD slots.
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

template <typename IoT, typename BetaT>
class StepQuantRecurrentGDNKernel {
public:
    __aicore__ inline StepQuantRecurrentGDNKernel() {}

    __aicore__ inline void Init(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR value,
        GM_ADDR g,
        GM_ADDR beta,
        GM_ADDR statePages,
        GM_ADDR actualSeqLengths,
        GM_ADDR ssmStateIndices,
        GM_ADDR numAcceptedTokens,
        GM_ADDR headBits,
        GM_ADDR headCodeOffsets,
        GM_ADDR headRowOffsets,
        GM_ADDR headColOffsets,
        GM_ADDR impact,
        GM_ADDR attnOut,
        const StepQuantRecurrentParams& params,
        AscendC::TPipe* pipe)
    {
        params_ = params;
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();

        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(query));
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(key));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(value));
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT*>(beta));
        pageGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(statePages));
        seqLenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqLengths));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ssmStateIndices));
        if (params_.has_accepted != 0 && numAcceptedTokens != nullptr) {
            acceptedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numAcceptedTokens));
        }
        headBitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headBits));
        headCodeOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headCodeOffsets));
        headRowOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headRowOffsets));
        headColOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headColOffsets));
        impactGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(impact));
        attnOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(attnOut));

        // Total UB: 64 KiB (xBuf) + 64 KiB (workBuf) + 16 KiB (stripeBuf) + 24 KiB (auxBuf) = 168 KiB < 184 KiB
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(stripeBuf_, SQ_STRIPE_ELEMS * sizeof(float));
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        BindAuxViews(auxBuf_, aux_);

        // Persistent event IDs for overlapping MTE3 compressed-page writeback with next head's QKV/g/beta load
        storeToVEv_ = pipe_->FetchEventID(AscendC::HardEvent::MTE3_V);
        storeToMte2Ev_ = pipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        hasPendingStore_ = false;
        cachedGbTok_ = -1;
        cachedQkTok_ = -1;
        cachedKHead_ = -1;

        // Initialize constant helper vectors once per core
        AscendC::Duplicate(aux_.onesF32, 1.0f, SQ_SEL_CHUNK);
        AscendC::Duplicate(aux_.threesF32, 3.0f, SQ_SEL_CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= blockNum_ || params_.batch_size <= 0 || params_.num_v_heads <= 0) {
            return;
        }
        const int32_t gqaRatio = (params_.num_k_heads > 0) ? (params_.num_v_heads / params_.num_k_heads) : 1;

        // Count active (non-padded) batch rows so work partitions contiguously and evenly
        // across all AIV cores even under ACLGraph batch padding.
        uint32_t activeBatches = 0;
        for (int32_t b = 0; b < params_.batch_size; ++b) {
            if (seqLenGm_.GetValue(b + 1) > 0) {
                ++activeBatches;
            }
        }

        const uint32_t totalTasks = activeBatches * static_cast<uint32_t>(params_.num_v_heads);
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
            if (seqLen > static_cast<int32_t>(SQ_MAX_MTP)) {
                WaitPendingStore();
                return;
            }
            if (seq1 < 0 || seq1 > params_.total_tokens || (seq1 + seqLen) > params_.total_tokens) {
                WaitPendingStore();
                return;
            }

            int32_t seq0 = seq1;
            seq1 += seqLen;

            const uint32_t batchTaskStart = taskIdx;
            const uint32_t batchTaskEnd = taskIdx + static_cast<uint32_t>(params_.num_v_heads);
            taskIdx = batchTaskEnd;

            // Skip entire batch item if none of its heads belong to this core
            if (batchTaskEnd <= myStart || batchTaskStart >= myEnd) {
                continue;
            }

            int32_t stateTokenIdx = seq0;
            if (params_.has_accepted != 0) {
                int32_t accepted = acceptedGm_.GetValue(batchIdx);
                if (accepted <= 0 || accepted > seqLen) {
                    WaitPendingStore();
                    return;
                }
                stateTokenIdx = seq0 + accepted - 1;
            }
            int32_t stateSlot = stateIdxGm_.GetValue(stateTokenIdx);

            const uint32_t hStart = (myStart > batchTaskStart) ? (myStart - batchTaskStart) : 0U;
            const uint32_t hEnd = (myEnd < batchTaskEnd) ? (myEnd - batchTaskStart)
                                                         : static_cast<uint32_t>(params_.num_v_heads);

            for (uint32_t h = hStart; h < hEnd; ++h) {
                int32_t headIdx = static_cast<int32_t>(h);
                if (stateSlot < 0 || stateSlot >= params_.num_blocks) {
                    ZeroOutputsForHead(seq0, seqLen, headIdx);
                    continue;
                }
                ProcessOneHead(seq0, seqLen, headIdx, headIdx / gqaRatio, stateSlot);
            }
        }

        // Flush any deferred MTE3 compressed-page writeback before exiting or zeroing tail rows
        WaitPendingStore();

        // Zero any trailing padded output rows [seq1, total_tokens) produced by
        // FULL_DECODE_ONLY ACLGraph padding (where seqLen == 0 skipped them above).
        int32_t tailStart = (seq1 < 0) ? 0 : seq1;
        if (tailStart < params_.total_tokens) {
            uint32_t tailTask = 0;
            for (int32_t tokIdx = tailStart; tokIdx < params_.total_tokens; ++tokIdx) {
                for (int32_t headIdx = 0; headIdx < params_.num_v_heads; ++headIdx) {
                    uint32_t myTail = tailTask++;
                    if ((myTail % blockNum_) == blockIdx_) {
                        ZeroOutputsForHead(tokIdx, 1, headIdx);
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void MarkPendingStore()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(storeToVEv_);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(storeToMte2Ev_);
        hasPendingStore_ = true;
    }

    __aicore__ inline void WaitPendingStore()
    {
        if (hasPendingStore_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(storeToVEv_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(storeToMte2Ev_);
            hasPendingStore_ = false;
        }
    }

    __aicore__ inline void ZeroOutputsForHead(int32_t seq0, int32_t seqLen, int32_t headIdx)
    {
        AscendC::LocalTensor<IoT> outIo = aux_.ioStaging.ReinterpretCast<IoT>();
        AscendC::Duplicate(aux_.outF32, 0.0f, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outIo, aux_.outF32, AscendC::RoundMode::CAST_RINT, SQ_V);
        SyncVToMTE3();
        for (int32_t t = 0; t < seqLen; ++t) {
            uint64_t outOff = (static_cast<uint64_t>(seq0 + t) * params_.num_v_heads + headIdx) * SQ_V;
            AscendC::DataCopy(attnOutGm_[outOff], outIo, SQ_V);
        }
        SyncMTE3ToV();
        SyncMTE3ToMTE2();
    }

    // Batched vectorized Exp(g) and beta load for ALL local V-heads of `tokIdx` at once
    // (cached across heads of the same token owned by this core!).
    __aicore__ inline void EnsureTokenDecayAndBeta(
        int32_t tokIdx,
        int32_t headIdx,
        float& outDecay,
        float& outBeta)
    {
        if (params_.num_v_heads <= static_cast<int32_t>(SQ_BATCH_HEAD_CAP)) {
            if (cachedGbTok_ != tokIdx) {
                const uint64_t rowBase = static_cast<uint64_t>(tokIdx) * static_cast<uint64_t>(params_.num_v_heads);

                // Zero decayBatch tail so Exp never sees uninitialized values
                AscendC::Duplicate(aux_.decayBatch, 0.0f, SQ_BATCH_HEAD_CAP);
                SyncVToMTE2();

                AscendC::DataCopyExtParams gCopyParams;
                gCopyParams.blockCount = 1;
                gCopyParams.blockLen = static_cast<uint32_t>(params_.num_v_heads) * sizeof(float);
                gCopyParams.srcStride = 0;
                gCopyParams.dstStride = 0;
                gCopyParams.rsv = 0;
                AscendC::DataCopyPadExtParams<float> gPadParams;
                gPadParams.isPad = false;
                gPadParams.leftPadding = 0;
                gPadParams.rightPadding = 0;
                gPadParams.paddingValue = 0;
                AscendC::DataCopyPad(aux_.decayBatch, gGm_[rowBase], gCopyParams, gPadParams);

                AscendC::DataCopyExtParams bCopyParams;
                bCopyParams.blockCount = 1;
                bCopyParams.blockLen = static_cast<uint32_t>(params_.num_v_heads) * sizeof(BetaT);
                bCopyParams.srcStride = 0;
                bCopyParams.dstStride = 0;
                bCopyParams.rsv = 0;
                AscendC::DataCopyPadExtParams<BetaT> bPadParams;
                bPadParams.isPad = false;
                bPadParams.leftPadding = 0;
                bPadParams.rightPadding = 0;
                bPadParams.paddingValue = 0;
                if constexpr (std::is_same<BetaT, float>::value) {
                    AscendC::DataCopyPad(aux_.betaBatch, betaGm_[rowBase], bCopyParams, bPadParams);
                } else {
                    AscendC::LocalTensor<BetaT> bIo = aux_.betaBatchIo.ReinterpretCast<BetaT>();
                    AscendC::DataCopyPad(bIo, betaGm_[rowBase], bCopyParams, bPadParams);
                }
                SyncMTE2ToV();

                AscendC::Exp(aux_.decayBatch, aux_.decayBatch, SQ_BATCH_HEAD_CAP);
                if constexpr (!std::is_same<BetaT, float>::value) {
                    AscendC::LocalTensor<BetaT> bIo = aux_.betaBatchIo.ReinterpretCast<BetaT>();
                    AscendC::Cast(aux_.betaBatch, bIo, AscendC::RoundMode::CAST_NONE, SQ_BATCH_HEAD_CAP);
                }
                SyncVToS();
                cachedGbTok_ = tokIdx;
            }
            outDecay = aux_.decayBatch.GetValue(headIdx);
            outBeta = aux_.betaBatch.GetValue(headIdx);
            return;
        }

        // General fallback when local num_v_heads > 64
        uint64_t gbIdx = static_cast<uint64_t>(tokIdx) * params_.num_v_heads + headIdx;
        float gVal = gGm_.GetValue(gbIdx);
        aux_.rowTmp0.SetValue(0, gVal);
        SyncSToV();
        AscendC::Exp(aux_.rowTmp0, aux_.rowTmp0, 8);
        SyncVToS();
        outDecay = aux_.rowTmp0.GetValue(0);

        if constexpr (std::is_same<BetaT, float>::value) {
            outBeta = betaGm_.GetValue(gbIdx);
        } else {
            AscendC::LocalTensor<BetaT> betaIo = aux_.ioStaging.ReinterpretCast<BetaT>();
            AscendC::DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = sizeof(BetaT);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            copyParams.rsv = 0;
            AscendC::DataCopyPadExtParams<BetaT> padParams;
            padParams.isPad = true;
            padParams.leftPadding = 0;
            padParams.rightPadding = 15;
            padParams.paddingValue = 0;
            AscendC::DataCopyPad(betaIo, betaGm_[gbIdx], copyParams, padParams);
            SyncMTE2ToV();
            AscendC::Cast(aux_.rowTmp1, betaIo, AscendC::RoundMode::CAST_NONE, 16);
            SyncVToS();
            outBeta = aux_.rowTmp1.GetValue(0);
        }
    }

    // Load Q, K (cached across GQA V-heads sharing the same kHeadIdx!) and V for `tokIdx`.
    // Touches ONLY aux_.ioStaging, aux_.qF32, aux_.kF32, aux_.vF32 — 100% disjoint from
    // pending MTE3 compressed-page writeback buffers (xBuf_, workBuf_, aux_.rF16, aux_.cF16)!
    __aicore__ inline void LoadTokenQKV(int32_t tokIdx, int32_t kHeadIdx, int32_t vHeadIdx)
    {
        uint64_t vOff = (static_cast<uint64_t>(tokIdx) * params_.num_v_heads + vHeadIdx) * SQ_V;
        AscendC::LocalTensor<IoT> io0 = aux_.ioStaging.ReinterpretCast<IoT>();

        if (cachedQkTok_ != tokIdx || cachedKHead_ != kHeadIdx) {
            uint64_t qkOff = (static_cast<uint64_t>(tokIdx) * params_.num_k_heads + kHeadIdx) * SQ_K;

            SyncVToMTE2();
            AscendC::DataCopy(io0, queryGm_[qkOff], SQ_K);
            SyncMTE2ToV();
            AscendC::Cast(aux_.qF32, io0, AscendC::RoundMode::CAST_NONE, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(aux_.qF32, aux_.qF32, params_.scale, SQ_K);
            SyncVToMTE2();

            AscendC::DataCopy(io0, keyGm_[qkOff], SQ_K);
            SyncMTE2ToV();
            AscendC::Cast(aux_.kF32, io0, AscendC::RoundMode::CAST_NONE, SQ_K);
            cachedQkTok_ = tokIdx;
            cachedKHead_ = kHeadIdx;
        }

        SyncVToMTE2();
        AscendC::DataCopy(io0, valueGm_[vOff], SQ_V);
        SyncMTE2ToV();
        AscendC::Cast(aux_.vF32, io0, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Fully vectorized Gated Delta-Rule update & readout (ZERO 128-iteration scalar loops!):
    //   1. kv_mem[j] = sum_i k[i] * X[i, j]     via Brcb(k) + 2-op Mul + 7-step tree Add
    //   2. delta[j]  = beta * (v[j] - kv_mem[j])
    //   3. X[i, j]  += delta[j] * k[i]          via 2-op MulAddDst reusing Brcb(k)!
    //   4. out[j]    = sum_i q[i] * X[i, j]     via Brcb(q) + 2-op Mul + 7-step tree Add
    __aicore__ inline void DeltaUpdateAndReadout(
        int32_t tokIdx,
        int32_t headIdx,
        float betaVal,
        bool applyDecayInPlace,
        float decayVal)
    {
        AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();
        AscendC::LocalTensor<float> workF32 = workBuf_.Get<float>();

        if (applyDecayInPlace) {
            VecMuls16K(xF32, xF32, decayVal);
        }
        BrcbRowVec128(aux_.brcbRow, aux_.kF32);
        AscendC::PipeBarrier<PIPE_V>();

        // 1. kv_mem = k^T X -> aux_.numAcc (10 vector ops instead of 128 scalar Axpys!)
        MulMatByBrcbRow128(workF32, xF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceColsSum128(aux_.numAcc, workF32);

        // 2. delta = beta * (v - kv_mem)
        AscendC::Sub(aux_.deltaF32, aux_.vF32, aux_.numAcc, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux_.deltaF32, aux_.deltaF32, betaVal, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. Rank-1 state update: X[i, j] += delta[j] * k[i] in 2 vector instructions!
        Rank1AddOuter128(xF32, aux_.deltaF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Readout BEFORE requantization: out = q_scaled^T X -> aux_.outF32
        BrcbRowVec128(aux_.brcbRow, aux_.qF32);
        AscendC::PipeBarrier<PIPE_V>();
        MulMatByBrcbRow128(workF32, xF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceColsSum128(aux_.outF32, workF32);

        // 5. Cast output to IoT (BF16/FP16) and DMA out
        AscendC::LocalTensor<IoT> outIo = aux_.ioStaging.ReinterpretCast<IoT>();
        AscendC::Cast(outIo, aux_.outF32, AscendC::RoundMode::CAST_RINT, SQ_V);
        SyncVToMTE3();
        uint64_t outOff = (static_cast<uint64_t>(tokIdx) * params_.num_v_heads + headIdx) * SQ_V;
        AscendC::DataCopy(attnOutGm_[outOff], outIo, SQ_V);
        SyncMTE3ToV();
        SyncMTE3ToMTE2();
    }

    __aicore__ inline void ProcessOneHead(
        int32_t seq0,
        int32_t seqLen,
        int32_t headIdx,
        int32_t kHeadIdx,
        int32_t stateSlot)
    {
        const int32_t bits = headBitsGm_.GetValue(headIdx);
        const int32_t codeOff = headCodeOffGm_.GetValue(headIdx);
        const int32_t rowOff = headRowOffGm_.GetValue(headIdx);
        const int32_t colOff = headColOffGm_.GetValue(headIdx);
        const uint64_t pageBaseByte = static_cast<uint64_t>(stateSlot) * static_cast<uint64_t>(params_.page_stride);

        // Overlap previous head's MTE3 compressed-page writeback with this head's
        // g/beta & Q/K/V loads (completely disjoint UB buffers!).
        float decay0 = 1.0f;
        float beta0 = 0.0f;
        EnsureTokenDecayAndBeta(seq0, headIdx, decay0, beta0);
        LoadTokenQKV(seq0, kHeadIdx, headIdx);

        // Fence previous head's MTE3 writeback right before reusing workBuf/xBuf/rF16/cF16
        WaitPendingStore();

        // Single MTE2 burst loads packed codes + row/col scales + impact w[128] together
        LoadAndDequantHead(
            pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff, decay0,
            xBuf_, workBuf_, aux_,
            /*loadImpact=*/(bits != 16),
            &impactGm_,
            static_cast<uint64_t>(headIdx) * SQ_K);

        DeltaUpdateAndReadout(seq0, headIdx, beta0, /*applyDecayInPlace=*/false, 1.0f);

        // Multi-token decode (MTP / speculative decode): keep state in UB across tokens
        for (int32_t t = 1; t < seqLen; ++t) {
            float decayT = 1.0f;
            float betaT = 0.0f;
            EnsureTokenDecayAndBeta(seq0 + t, headIdx, decayT, betaT);
            LoadTokenQKV(seq0 + t, kHeadIdx, headIdx);
            DeltaUpdateAndReadout(seq0 + t, headIdx, betaT, /*applyDecayInPlace=*/true, decayT);
        }

        // Vectorized Dual-Axis Fit + Pipelined Bitpack + Deferred MTE3 Page Writeback
        FitPackAndStoreHead(
            pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff,
            xBuf_, workBuf_, stripeBuf_, aux_, /*deferStoreSync=*/true);
        MarkPendingStore();
    }

private:
    StepQuantRecurrentParams params_;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    AscendC::TEventID storeToVEv_ = 0;
    AscendC::TEventID storeToMte2Ev_ = 0;
    bool hasPendingStore_ = false;
    int32_t cachedGbTok_ = -1;
    int32_t cachedQkTok_ = -1;
    int32_t cachedKHead_ = -1;

    AscendC::GlobalTensor<IoT> queryGm_;
    AscendC::GlobalTensor<IoT> keyGm_;
    AscendC::GlobalTensor<IoT> valueGm_;
    AscendC::GlobalTensor<float> gGm_;
    AscendC::GlobalTensor<BetaT> betaGm_;
    AscendC::GlobalTensor<uint8_t> pageGm_;
    AscendC::GlobalTensor<int32_t> seqLenGm_;
    AscendC::GlobalTensor<int32_t> stateIdxGm_;
    AscendC::GlobalTensor<int32_t> acceptedGm_;
    AscendC::GlobalTensor<int32_t> headBitsGm_;
    AscendC::GlobalTensor<int32_t> headCodeOffGm_;
    AscendC::GlobalTensor<int32_t> headRowOffGm_;
    AscendC::GlobalTensor<int32_t> headColOffGm_;
    AscendC::GlobalTensor<float> impactGm_;
    AscendC::GlobalTensor<IoT> attnOutGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stripeBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> auxBuf_;
    StepQuantAuxViews aux_;
};

}  // namespace kernel
}  // namespace stepquant_ascend

// ---------------------------------------------------------------------------
// Ascend C Global Kernel Entries (BF16/FP16 I/O x BF16/FP16/FP32 beta)
// ---------------------------------------------------------------------------
#define DEFINE_STEPQUANT_RECURRENT_KERNEL(NAME, IOT, BETAT)                    \
extern "C" __global__ __aicore__ void NAME(                                    \
    __gm__ void* query,                                                        \
    __gm__ void* key,                                                          \
    __gm__ void* value,                                                        \
    __gm__ void* g,                                                            \
    __gm__ void* beta,                                                         \
    __gm__ void* statePages,                                                   \
    __gm__ void* actualSeqLengths,                                             \
    __gm__ void* ssmStateIndices,                                              \
    __gm__ void* numAcceptedTokens,                                            \
    __gm__ void* headBits,                                                     \
    __gm__ void* headCodeOffsets,                                              \
    __gm__ void* headRowOffsets,                                               \
    __gm__ void* headColOffsets,                                               \
    __gm__ void* impact,                                                       \
    __gm__ void* attnOut,                                                      \
    int32_t batchSize,                                                         \
    int32_t totalTokens,                                                       \
    int32_t numKHeads,                                                         \
    int32_t numVHeads,                                                         \
    int32_t numBlocks,                                                         \
    int32_t pageStride,                                                        \
    int32_t valueGroupSize,                                                    \
    int32_t hasAccepted,                                                       \
    float scale)                                                               \
{                                                                              \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    stepquant_ascend::StepQuantRecurrentParams params;                         \
    params.batch_size = batchSize;                                             \
    params.total_tokens = totalTokens;                                         \
    params.num_k_heads = numKHeads;                                            \
    params.num_v_heads = numVHeads;                                            \
    params.head_k_dim = 128;                                                   \
    params.head_v_dim = 128;                                                   \
    params.num_blocks = numBlocks;                                             \
    params.page_stride = pageStride;                                           \
    params.value_group_size = valueGroupSize;                                  \
    params.has_accepted = hasAccepted;                                         \
    params.io_dtype = 0;                                                       \
    params.beta_dtype = 0;                                                     \
    params.scale = scale;                                                      \
    AscendC::TPipe pipe;                                                       \
    stepquant_ascend::kernel::StepQuantRecurrentGDNKernel<IOT, BETAT> op;      \
    op.Init(reinterpret_cast<GM_ADDR>(query),                                  \
            reinterpret_cast<GM_ADDR>(key),                                    \
            reinterpret_cast<GM_ADDR>(value),                                  \
            reinterpret_cast<GM_ADDR>(g),                                      \
            reinterpret_cast<GM_ADDR>(beta),                                   \
            reinterpret_cast<GM_ADDR>(statePages),                             \
            reinterpret_cast<GM_ADDR>(actualSeqLengths),                       \
            reinterpret_cast<GM_ADDR>(ssmStateIndices),                        \
            reinterpret_cast<GM_ADDR>(numAcceptedTokens),                      \
            reinterpret_cast<GM_ADDR>(headBits),                               \
            reinterpret_cast<GM_ADDR>(headCodeOffsets),                        \
            reinterpret_cast<GM_ADDR>(headRowOffsets),                         \
            reinterpret_cast<GM_ADDR>(headColOffsets),                         \
            reinterpret_cast<GM_ADDR>(impact),                                 \
            reinterpret_cast<GM_ADDR>(attnOut),                                \
            params, &pipe);                                                    \
    op.Process();                                                              \
}

DEFINE_STEPQUANT_RECURRENT_KERNEL(stepquant_recurrent_gdn_bf16_bf16, bfloat16_t, bfloat16_t)
DEFINE_STEPQUANT_RECURRENT_KERNEL(stepquant_recurrent_gdn_bf16_fp32, bfloat16_t, float)
DEFINE_STEPQUANT_RECURRENT_KERNEL(stepquant_recurrent_gdn_fp16_fp16, half, half)
DEFINE_STEPQUANT_RECURRENT_KERNEL(stepquant_recurrent_gdn_fp16_fp32, half, float)

namespace stepquant_ascend {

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
    void* attn_out,
    const StepQuantRecurrentParams& params)
{
    auto q_ptr = const_cast<void*>(query);
    auto k_ptr = const_cast<void*>(key);
    auto v_ptr = const_cast<void*>(value);
    auto g_ptr = const_cast<void*>(g);
    auto b_ptr = const_cast<void*>(beta);
    auto seq_ptr = const_cast<void*>(actual_seq_lengths);
    auto idx_ptr = const_cast<void*>(ssm_state_indices);
    auto acc_ptr = const_cast<void*>(num_accepted_tokens);
    auto bits_ptr = const_cast<void*>(head_bits);
    auto code_ptr = const_cast<void*>(head_code_offsets);
    auto row_ptr = const_cast<void*>(head_row_offsets);
    auto col_ptr = const_cast<void*>(head_col_offsets);
    auto imp_ptr = const_cast<void*>(impact);

    if (params.io_dtype == static_cast<int32_t>(ScalarDType::BF16)) {
        if (params.beta_dtype == static_cast<int32_t>(ScalarDType::FP32)) {
            stepquant_recurrent_gdn_bf16_fp32<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.scale);
        } else {
            stepquant_recurrent_gdn_bf16_bf16<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.scale);
        }
    } else {
        if (params.beta_dtype == static_cast<int32_t>(ScalarDType::FP32)) {
            stepquant_recurrent_gdn_fp16_fp32<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.scale);
        } else {
            stepquant_recurrent_gdn_fp16_fp16<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.scale);
        }
    }
}

}  // namespace stepquant_ascend
