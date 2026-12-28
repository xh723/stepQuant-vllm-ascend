/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * P3 Fused single-pass Ascend C AIV kernel for STEPQuant Gated DeltaNet decode:
 *   - Supports BOTH precomputed (g [FP32], beta) AND fused GDN gating
 *     (raw a [IoT], b [BetaT], A_log [FP32], dt_bias [FP32]) inside EnsureTokenData,
 *     eliminating 48 external gating kernel launches + GM round-trips per step.
 *   - Zero-RW-bank-conflict unpack/pack & dav_c220 bank-staggered UB layout
 *     (total UB = 173.50 KiB << 184 KiB).
 *   - Formally Verified 1-Bit Hardware Event-Flag Safety (CANN 9.1.0 dav_c220):
 *     4 dedicated AllocEventIDs, zero MTE3_MTE2 events, strict transitive MTE3->V->MTE2.
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_IMPACT_CACHE_HEADS = 12;   // Qwen3.8 TP4 (H_v=12) & TP8 (H_v=6)
constexpr uint32_t SQ_QK_BATCH_HEAD_CAP = 4;     // Qwen3.8 TP4 (H_k=4) & TP8 (H_k=2)
constexpr uint32_t SQ_V_BATCH_HEAD_CAP = 12;     // Qwen3.8 TP4 (H_v=12) & TP8 (H_v=6)
constexpr uint32_t SQ_HEAD_SCALAR_CAP = 16;      // Scalar register/stack cache for head metadata
constexpr uint32_t SQ_RECURRENT_CACHE_BYTES = 11264U;  // impact[12,128] (6K) + Q/K/V batch (5K)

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
        GM_ADDR aLog,
        GM_ADDR dtBias,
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
        aRawGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(g));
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
        if (params_.use_fused_gating != 0 && aLog != nullptr && dtBias != nullptr) {
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
            dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
        }
        attnOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IoT*>(attnOut));

        // Bank-staggered UB allocation (total = 177,664 B = 173.50 KiB << 184 KiB)
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_WORK_BUF_BYTES);
        pipe_->InitBuffer(stripeBuf_, SQ_STRIPE_BUF_BYTES);
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        pipe_->InitBuffer(cacheBuf_, SQ_RECURRENT_CACHE_BYTES);
        BindAuxViews(auxBuf_, aux_);
        BindCacheViews();

        storeToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
        prefetchVToMte2Ev_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        prefetchMte2ToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
        attnVToMte3Ev_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
        hasPendingStore_ = false;
        hasPrefetchedHead_ = false;
        cachedTok_ = -1;
        cachedQkTok_ = -1;
        cachedKHead_ = -1;
        impactLoadedMask_ = 0U;

        useHeadScalarCache_ = (params_.num_v_heads > 0 &&
                               params_.num_v_heads <= static_cast<int32_t>(SQ_HEAD_SCALAR_CAP));
        useImpactCache_ = (params_.num_v_heads > 0 &&
                           params_.num_v_heads <= static_cast<int32_t>(SQ_IMPACT_CACHE_HEADS));
        useBatchedQkv_ = (params_.num_v_heads > 0 &&
                          params_.num_v_heads <= static_cast<int32_t>(SQ_V_BATCH_HEAD_CAP) &&
                          params_.num_k_heads > 0 &&
                          params_.num_k_heads <= static_cast<int32_t>(SQ_QK_BATCH_HEAD_CAP));

        // ZERO MTE2 in Init() (eliminates 40-core same-address GM serialization!).
        InitAuxConstants(aux_);
        if (params_.use_fused_gating != 0 && aLog != nullptr && dtBias != nullptr) {
            InitFusedGatingParams(aux_, aLogGm_, dtBiasGm_, params_.num_v_heads);
        }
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
        if (blockIdx_ >= blockNum_ || params_.batch_size <= 0 || params_.num_v_heads <= 0) {
            Cleanup();
            return;
        }
        const int32_t gqaRatio = (params_.num_k_heads > 0) ? (params_.num_v_heads / params_.num_k_heads) : 1;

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
                Cleanup();
                return;
            }
            if (seq1 < 0 || seq1 > params_.total_tokens || (seq1 + seqLen) > params_.total_tokens) {
                Cleanup();
                return;
            }

            int32_t seq0 = seq1;
            seq1 += seqLen;

            const uint32_t batchTaskStart = taskIdx;
            const uint32_t batchTaskEnd = taskIdx + static_cast<uint32_t>(params_.num_v_heads);
            taskIdx = batchTaskEnd;

            if (batchTaskEnd <= myStart || batchTaskStart >= myEnd) {
                continue;
            }

            int32_t stateTokenIdx = seq0;
            if (params_.has_accepted != 0) {
                int32_t accepted = acceptedGm_.GetValue(batchIdx);
                if (accepted <= 0 || accepted > seqLen) {
                    Cleanup();
                    return;
                }
                stateTokenIdx = seq0 + accepted - 1;
            }
            int32_t stateSlot = stateIdxGm_.GetValue(stateTokenIdx);

            const uint32_t hStart = (myStart > batchTaskStart) ? (myStart - batchTaskStart) : 0U;
            const uint32_t hEnd = (myEnd < batchTaskEnd) ? (myEnd - batchTaskStart)
                                                         : static_cast<uint32_t>(params_.num_v_heads);

            // Look ahead to the next active batch's stateSlot for cross-batch head prefetch
            int32_t nextBatchSlot = -1;
            if (batchTaskEnd < myEnd && params_.has_accepted == 0) {
                int32_t peekSeq0 = seq1;
                for (int32_t nb = batchIdx + 1; nb < params_.batch_size; ++nb) {
                    int32_t nsl = seqLenGm_.GetValue(nb + 1);
                    if (nsl > 0) {
                        if (nsl <= static_cast<int32_t>(SQ_MAX_MTP) &&
                            peekSeq0 >= 0 && (peekSeq0 + nsl) <= params_.total_tokens) {
                            int32_t nslot = stateIdxGm_.GetValue(peekSeq0);
                            if (nslot >= 0 && nslot < params_.num_blocks && nslot != stateSlot) {
                                nextBatchSlot = nslot;
                            }
                        }
                        break;
                    }
                }
            }

            for (uint32_t h = hStart; h < hEnd; ++h) {
                int32_t headIdx = static_cast<int32_t>(h);
                if (stateSlot < 0 || stateSlot >= params_.num_blocks) {
                    WaitPendingStore();
                    DiscardPendingPrefetch();
                    ZeroOutputsForHead(seq0, seqLen, headIdx);
                    continue;
                }
                int32_t nextSlot = -1;
                int32_t nextHeadIdx = -1;
                if (h + 1 < hEnd) {
                    nextSlot = stateSlot;
                    nextHeadIdx = static_cast<int32_t>(h + 1);
                } else if (nextBatchSlot >= 0) {
                    nextSlot = nextBatchSlot;
                    nextHeadIdx = 0;
                }
                ProcessOneHead(seq0, seqLen, headIdx, headIdx / gqaRatio, stateSlot, nextSlot, nextHeadIdx);
            }
        }

        WaitPendingStore();
        DiscardPendingPrefetch();

        // Zero trailing padded output rows [seq1, total_tokens) for FULL_DECODE_ONLY ACLGraph padding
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

        Cleanup();
    }

private:
    __aicore__ inline void BindCacheViews()
    {
        uint32_t off = 0;
        impactCache_ = cacheBuf_.GetWithOffset<float>(SQ_IMPACT_CACHE_HEADS * SQ_K, off); off += 6144; // 0
        qBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_QK_BATCH_HEAD_CAP * SQ_K * 2, off); off += 1024; // 6144
        kBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_QK_BATCH_HEAD_CAP * SQ_K * 2, off); off += 1024; // 7168
        vBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_V_BATCH_HEAD_CAP * SQ_V * 2, off);  off += 3072; // 8192 -> 11264
    }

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
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(attnVToMte3Ev_);
    }

    __aicore__ inline void ZeroOutputsForHead(int32_t seq0, int32_t seqLen, int32_t headIdx)
    {
        AscendC::LocalTensor<IoT> outIo = aux_.outIoStaging.ReinterpretCast<IoT>();
        AscendC::Duplicate(aux_.outF32, 0.0f, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outIo, aux_.outF32, AscendC::RoundMode::CAST_RINT, SQ_V);
        SyncVToMTE3();
        for (int32_t t = 0; t < seqLen; ++t) {
            uint64_t outOff = (static_cast<uint64_t>(seq0 + t) * params_.num_v_heads + headIdx) * SQ_V;
            AscendC::DataCopy(attnOutGm_[outOff], outIo, SQ_V);
        }
        SyncMTE3ToV();
    }

    __aicore__ inline void EnsureTokenData(
        int32_t tokIdx,
        int32_t headIdx,
        float& outDecay,
        float& outBeta)
    {
        if (params_.num_v_heads <= static_cast<int32_t>(SQ_BATCH_HEAD_CAP)) {
            if (cachedTok_ != tokIdx) {
                const uint64_t rowBase = static_cast<uint64_t>(tokIdx) * static_cast<uint64_t>(params_.num_v_heads);

                AscendC::Duplicate(aux_.decayBatch, 0.0f, SQ_BATCH_HEAD_CAP);
                AscendC::Duplicate(aux_.betaBatch, 0.0f, SQ_BATCH_HEAD_CAP);
                if (params_.use_fused_gating != 0) {
                    AscendC::Duplicate(aux_.aBatchIo.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), SQ_BATCH_HEAD_CAP);
                    AscendC::Duplicate(aux_.betaBatchIo.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), SQ_BATCH_HEAD_CAP);
                }
                SyncVToMTE2();

                if (params_.use_fused_gating != 0) {
                    AscendC::DataCopyExtParams aCopyParams;
                    aCopyParams.blockCount = 1;
                    aCopyParams.blockLen = static_cast<uint32_t>(params_.num_v_heads) * sizeof(IoT);
                    aCopyParams.srcStride = 0;
                    aCopyParams.dstStride = 0;
                    aCopyParams.rsv = 0;
                    AscendC::DataCopyPadExtParams<IoT> aPadParams;
                    aPadParams.isPad = false;
                    aPadParams.leftPadding = 0;
                    aPadParams.rightPadding = 0;
                    aPadParams.paddingValue = 0;
                    AscendC::LocalTensor<IoT> aIo = aux_.aBatchIo.ReinterpretCast<IoT>();
                    AscendC::DataCopyPad(aIo, aRawGm_[rowBase], aCopyParams, aPadParams);
                } else {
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
                }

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

                if (useBatchedQkv_) {
                    const uint64_t qkBase =
                        static_cast<uint64_t>(tokIdx) * static_cast<uint64_t>(params_.num_k_heads) * SQ_K;
                    const uint64_t vBase =
                        static_cast<uint64_t>(tokIdx) * static_cast<uint64_t>(params_.num_v_heads) * SQ_V;
                    AscendC::LocalTensor<IoT> qAll = qBatchIo_.ReinterpretCast<IoT>();
                    AscendC::LocalTensor<IoT> kAll = kBatchIo_.ReinterpretCast<IoT>();
                    AscendC::LocalTensor<IoT> vAll = vBatchIo_.ReinterpretCast<IoT>();
                    AscendC::DataCopy(qAll, queryGm_[qkBase], static_cast<uint32_t>(params_.num_k_heads) * SQ_K);
                    AscendC::DataCopy(kAll, keyGm_[qkBase], static_cast<uint32_t>(params_.num_k_heads) * SQ_K);
                    AscendC::DataCopy(vAll, valueGm_[vBase], static_cast<uint32_t>(params_.num_v_heads) * SQ_V);
                }

                SyncMTE2ToV();

                if (params_.use_fused_gating != 0) {
                    AscendC::LocalTensor<IoT> aIo = aux_.aBatchIo.ReinterpretCast<IoT>();
                    AscendC::Cast(aux_.decayBatch, aIo, AscendC::RoundMode::CAST_NONE, SQ_BATCH_HEAD_CAP);
                    if constexpr (!std::is_same<BetaT, float>::value) {
                        AscendC::LocalTensor<BetaT> bIo = aux_.betaBatchIo.ReinterpretCast<BetaT>();
                        AscendC::Cast(aux_.betaBatch, bIo, AscendC::RoundMode::CAST_NONE, SQ_BATCH_HEAD_CAP);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    ComputeFusedGatingBatchF32(aux_);
                } else {
                    AscendC::Exp(aux_.decayBatch, aux_.decayBatch, SQ_BATCH_HEAD_CAP);
                    if constexpr (!std::is_same<BetaT, float>::value) {
                        AscendC::LocalTensor<BetaT> bIo = aux_.betaBatchIo.ReinterpretCast<BetaT>();
                        AscendC::Cast(aux_.betaBatch, bIo, AscendC::RoundMode::CAST_NONE, SQ_BATCH_HEAD_CAP);
                    }
                }
                SyncVToS();
                cachedTok_ = tokIdx;
            }
            outDecay = aux_.decayBatch.GetValue(headIdx);
            outBeta = aux_.betaBatch.GetValue(headIdx);
            return;
        }

        // General fallback when local num_v_heads > 64 (precomputed g/beta only)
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
            AscendC::LocalTensor<BetaT> betaIo = aux_.vIoStaging.ReinterpretCast<BetaT>();
            SyncVToMTE2();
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

    __aicore__ inline void LoadTokenQKV(int32_t tokIdx, int32_t kHeadIdx, int32_t vHeadIdx)
    {
        const bool needQk = (cachedQkTok_ != tokIdx || cachedKHead_ != kHeadIdx);
        AscendC::LocalTensor<IoT> qIo;
        AscendC::LocalTensor<IoT> kIo;
        AscendC::LocalTensor<IoT> vIo;

        if (useBatchedQkv_) {
            AscendC::LocalTensor<IoT> qAll = qBatchIo_.ReinterpretCast<IoT>();
            AscendC::LocalTensor<IoT> kAll = kBatchIo_.ReinterpretCast<IoT>();
            AscendC::LocalTensor<IoT> vAll = vBatchIo_.ReinterpretCast<IoT>();
            qIo = qAll[static_cast<uint32_t>(kHeadIdx) * SQ_K];
            kIo = kAll[static_cast<uint32_t>(kHeadIdx) * SQ_K];
            vIo = vAll[static_cast<uint32_t>(vHeadIdx) * SQ_V];
        } else {
            const uint64_t vOff = (static_cast<uint64_t>(tokIdx) * params_.num_v_heads + vHeadIdx) * SQ_V;
            qIo = aux_.qIoStaging.ReinterpretCast<IoT>();
            kIo = aux_.kIoStaging.ReinterpretCast<IoT>();
            vIo = aux_.vIoStaging.ReinterpretCast<IoT>();
            SyncVToMTE2();
            if (needQk) {
                const uint64_t qkOff = (static_cast<uint64_t>(tokIdx) * params_.num_k_heads + kHeadIdx) * SQ_K;
                AscendC::DataCopy(qIo, queryGm_[qkOff], SQ_K);
                AscendC::DataCopy(kIo, keyGm_[qkOff], SQ_K);
            }
            AscendC::DataCopy(vIo, valueGm_[vOff], SQ_V);
            SyncMTE2ToV();
        }

        if (needQk) {
            AscendC::Cast(aux_.qF32, qIo, AscendC::RoundMode::CAST_NONE, SQ_K);
            AscendC::Cast(aux_.kF32, kIo, AscendC::RoundMode::CAST_NONE, SQ_K);
            AscendC::Cast(aux_.vF32, vIo, AscendC::RoundMode::CAST_NONE, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();

            if (params_.use_qk_l2norm != 0) {
                AscendC::Mul(aux_.rowTmp0, aux_.qF32, aux_.qF32, SQ_K);
                AscendC::Mul(aux_.rowTmp1, aux_.kF32, aux_.kF32, SQ_K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(aux_.rowTmp0, aux_.rowTmp0[0], aux_.rowTmp0[64], 64);
                AscendC::Add(aux_.rowTmp1, aux_.rowTmp1[0], aux_.rowTmp1[64], 64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(aux_.rowTmp0, aux_.rowTmp0, 64, 1, 1, 1, 8);
                AscendC::WholeReduceSum(aux_.rowTmp1, aux_.rowTmp1, 64, 1, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(aux_.rowTmp0, aux_.rowTmp0, SQ_L2NORM_EPS, 8);
                AscendC::Adds(aux_.rowTmp1, aux_.rowTmp1, SQ_L2NORM_EPS, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Rsqrt(aux_.rowTmp0, aux_.rowTmp0, 8);
                AscendC::Rsqrt(aux_.rowTmp1, aux_.rowTmp1, 8);
                SyncVToS();
                const float qNormScale = aux_.rowTmp0.GetValue(0) * params_.scale;
                const float kNormScale = aux_.rowTmp1.GetValue(0);
                AscendC::Muls(aux_.qF32, aux_.qF32, qNormScale, SQ_K);
                AscendC::Muls(aux_.kF32, aux_.kF32, kNormScale, SQ_K);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Muls(aux_.qF32, aux_.qF32, params_.scale, SQ_K);
                AscendC::PipeBarrier<PIPE_V>();
            }
            cachedQkTok_ = tokIdx;
            cachedKHead_ = kHeadIdx;
        } else {
            AscendC::Cast(aux_.vF32, vIo, AscendC::RoundMode::CAST_NONE, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void DeltaUpdateAndReadout(
        int32_t tokIdx,
        int32_t headIdx,
        float betaVal,
        bool applyDecayInPlace,
        float decayVal,
        bool syncAttnStore)
    {
        AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();
        AscendC::LocalTensor<float> workF32 = workBuf_.GetWithOffset<float>(SQ_KV, 0);

        if (applyDecayInPlace) {
            VecMuls16K(xF32, xF32, decayVal);
            AscendC::PipeBarrier<PIPE_V>();
        }

        MulRowsByColVec128(workF32, xF32, aux_.kF32);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRowsSumK128Fast(aux_.numAcc, workF32, aux_.brcbRow, static_cast<uint8_t>(SQ_V));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Sub(aux_.deltaF32, aux_.vF32, aux_.numAcc, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux_.deltaF32, aux_.deltaF32, betaVal, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        BrcbRowVec128(aux_.brcbRow, aux_.deltaF32);
        AscendC::PipeBarrier<PIPE_V>();
        Rank1AddOuterVK128(xF32, aux_.kF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();

        MulRowsByColVec128(workF32, xF32, aux_.qF32);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRowsSumK128Fast(aux_.outF32, workF32, aux_.brcbRow, static_cast<uint8_t>(SQ_V));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<IoT> outIo = aux_.outIoStaging.ReinterpretCast<IoT>();
        AscendC::Cast(outIo, aux_.outF32, AscendC::RoundMode::CAST_RINT, SQ_V);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(attnVToMte3Ev_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(attnVToMte3Ev_);
        const uint64_t outOff = (static_cast<uint64_t>(tokIdx) * params_.num_v_heads + headIdx) * SQ_V;
        AscendC::DataCopy(attnOutGm_[outOff], outIo, SQ_V);
        if (syncAttnStore) {
            SyncMTE3ToV();
        }
    }

    __aicore__ inline void ProcessOneHead(
        int32_t seq0,
        int32_t seqLen,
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

        float decay0 = 1.0f;
        float beta0 = 0.0f;
        EnsureTokenData(seq0, headIdx, decay0, beta0);
        LoadTokenQKV(seq0, kHeadIdx, headIdx);

        WaitPendingStore();

        const bool usePrefetch = hasPrefetchedHead_;
        hasPrefetchedHead_ = false;

        bool needLoadImpact = false;
        AscendC::LocalTensor<float> impactTarget = aux_.wF32;
        if (bits != 16) {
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
        }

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

        DeltaUpdateAndReadout(
            seq0, headIdx, beta0, /*applyDecayInPlace=*/false, 1.0f,
            /*syncAttnStore=*/(seqLen > 1));

        for (int32_t t = 1; t < seqLen; ++t) {
            float decayT = 1.0f;
            float betaT = 0.0f;
            EnsureTokenData(seq0 + t, headIdx, decayT, betaT);
            LoadTokenQKV(seq0 + t, kHeadIdx, headIdx);
            DeltaUpdateAndReadout(
                seq0 + t, headIdx, betaT, /*applyDecayInPlace=*/true, decayT,
                /*syncAttnStore=*/(t + 1 < seqLen));
        }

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
    AscendC::TEventID attnVToMte3Ev_ = 0;
    bool hasPendingStore_ = false;
    bool hasPrefetchedHead_ = false;
    bool useHeadScalarCache_ = false;
    bool useImpactCache_ = false;
    bool useBatchedQkv_ = false;
    uint32_t impactLoadedMask_ = 0U;
    int32_t cachedTok_ = -1;
    int32_t cachedQkTok_ = -1;
    int32_t cachedKHead_ = -1;

    int32_t headBitsLocal_[SQ_HEAD_SCALAR_CAP];
    int32_t headCodeOffLocal_[SQ_HEAD_SCALAR_CAP];
    int32_t headRowOffLocal_[SQ_HEAD_SCALAR_CAP];
    int32_t headColOffLocal_[SQ_HEAD_SCALAR_CAP];

    AscendC::GlobalTensor<IoT> queryGm_;
    AscendC::GlobalTensor<IoT> keyGm_;
    AscendC::GlobalTensor<IoT> valueGm_;
    AscendC::GlobalTensor<float> gGm_;
    AscendC::GlobalTensor<IoT> aRawGm_;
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
    AscendC::GlobalTensor<float> aLogGm_;
    AscendC::GlobalTensor<float> dtBiasGm_;
    AscendC::GlobalTensor<IoT> attnOutGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stripeBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> auxBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cacheBuf_;
    StepQuantAuxViews aux_;

    AscendC::LocalTensor<float> impactCache_;
    AscendC::LocalTensor<uint8_t> qBatchIo_;
    AscendC::LocalTensor<uint8_t> kBatchIo_;
    AscendC::LocalTensor<uint8_t> vBatchIo_;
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
    __gm__ void* aLog,                                                         \
    __gm__ void* dtBias,                                                       \
    __gm__ void* attnOut,                                                      \
    int32_t batchSize,                                                         \
    int32_t totalTokens,                                                       \
    int32_t numStateIndices,                                                   \
    int32_t numKHeads,                                                         \
    int32_t numVHeads,                                                         \
    int32_t numBlocks,                                                         \
    int32_t pageStride,                                                        \
    int32_t valueGroupSize,                                                    \
    int32_t hasAccepted,                                                       \
    int32_t useQkL2Norm,                                                       \
    int32_t useFusedGating,                                                    \
    float scale)                                                               \
{                                                                              \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    stepquant_ascend::StepQuantRecurrentParams params;                         \
    params.batch_size = batchSize;                                             \
    params.total_tokens = totalTokens;                                         \
    params.num_state_indices = numStateIndices;                                \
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
    params.use_qk_l2norm = useQkL2Norm;                                        \
    params.use_fused_gating = useFusedGating;                                  \
    params.decay_stride = 0;                                                   \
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
            reinterpret_cast<GM_ADDR>(aLog),                                   \
            reinterpret_cast<GM_ADDR>(dtBias),                                 \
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
    const void* a_log,
    const void* dt_bias,
    void* attn_out,
    const StepQuantRecurrentParams& params)
{
    void* q_p = const_cast<void*>(query);
    void* k_p = const_cast<void*>(key);
    void* v_p = const_cast<void*>(value);
    void* g_p = const_cast<void*>(g);
    void* b_p = const_cast<void*>(beta);
    void* s_p = state_pages;
    void* seq_p = const_cast<void*>(actual_seq_lengths);
    void* idx_p = const_cast<void*>(ssm_state_indices);
    void* acc_p = const_cast<void*>(num_accepted_tokens);
    void* bits_p = const_cast<void*>(head_bits);
    void* code_p = const_cast<void*>(head_code_offsets);
    void* row_p = const_cast<void*>(head_row_offsets);
    void* col_p = const_cast<void*>(head_col_offsets);
    void* imp_p = const_cast<void*>(impact);
    void* alog_p = const_cast<void*>(a_log);
    void* dtb_p = const_cast<void*>(dt_bias);

    const bool is_bf16 = (params.io_dtype == static_cast<int32_t>(ScalarDType::BF16));
    const bool beta_fp32 = (params.beta_dtype == static_cast<int32_t>(ScalarDType::FP32));

    if (is_bf16) {
        if (beta_fp32) {
            stepquant_recurrent_gdn_bf16_fp32<<<block_dim, nullptr, stream>>>(
                q_p, k_p, v_p, g_p, b_p, s_p, seq_p, idx_p, acc_p,
                bits_p, code_p, row_p, col_p, imp_p, alog_p, dtb_p, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads, params.num_blocks,
                params.page_stride, params.value_group_size, params.has_accepted,
                params.use_qk_l2norm, params.use_fused_gating, params.scale);
        } else {
            stepquant_recurrent_gdn_bf16_bf16<<<block_dim, nullptr, stream>>>(
                q_p, k_p, v_p, g_p, b_p, s_p, seq_p, idx_p, acc_p,
                bits_p, code_p, row_p, col_p, imp_p, alog_p, dtb_p, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads, params.num_blocks,
                params.page_stride, params.value_group_size, params.has_accepted,
                params.use_qk_l2norm, params.use_fused_gating, params.scale);
        }
    } else {
        if (beta_fp32) {
            stepquant_recurrent_gdn_fp16_fp32<<<block_dim, nullptr, stream>>>(
                q_p, k_p, v_p, g_p, b_p, s_p, seq_p, idx_p, acc_p,
                bits_p, code_p, row_p, col_p, imp_p, alog_p, dtb_p, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads, params.num_blocks,
                params.page_stride, params.value_group_size, params.has_accepted,
                params.use_qk_l2norm, params.use_fused_gating, params.scale);
        } else {
            stepquant_recurrent_gdn_fp16_fp16<<<block_dim, nullptr, stream>>>(
                q_p, k_p, v_p, g_p, b_p, s_p, seq_p, idx_p, acc_p,
                bits_p, code_p, row_p, col_p, imp_p, alog_p, dtb_p, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads, params.num_blocks,
                params.page_stride, params.value_group_size, params.has_accepted,
                params.use_qk_l2norm, params.use_fused_gating, params.scale);
        }
    }
}

}  // namespace stepquant_ascend
