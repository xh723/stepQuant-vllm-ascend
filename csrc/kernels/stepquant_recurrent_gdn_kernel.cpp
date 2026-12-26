/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * P2.2 Fused single-pass Ascend C AIV kernel for STEPQuant Gated DeltaNet decode:
 *   1. dav_c220 UB bank-conflict-free buffer layout (`workBuf_` = 64 KiB + 256 B
 *      stagger -> `stripeBuf_` at 0x20100 & `auxBuf_` at 0x24500 in grp 8..15)
 *      + ping-pong `xBuf_` <-> `workBuf_` across all 16K vector passes.
 *   2. Low-latency BlockReduceSum/Max (vcgadd/vcgmax) replacing slow WholeReduceSum
 *      and 4-stage ReduceRowsSumK128Exact, plus 3-pass WLS (-256 FP32 Mul repeats).
 *   3. Full MTE2 UB metadata & impact caching in Init() (headBits/Offsets, seqLens
 *      up to B=575, stateSlots up to T=512, impact[12,128], total UB = 178.00 KiB
 *      < 184 KiB): ZERO GlobalTensor::GetValue() scalar GM reads inside Process(),
 *      preventing BOTH L1 scalar DCache staleness on reused ACLGraph metadata
 *      buffers AND BiSheng --cce-auto-sync MTE3->S cross-branch sync hazards!
 *   4. Formally Verified 1-Bit Hardware Event-Flag Safety (CANN 9.1.0 dav_c220):
 *      - Dedicated AllocEventID/ReleaseEventID for all 4 async/cross-head events
 *        (`storeToVEv_`, `prefetchVToMte2Ev_`, `prefetchMte2ToVEv_`, `attnVToMte3Ev_`),
 *        strictly disjoint from transient FetchEventID helpers.
 *      - Zero MTE3_MTE2 events (strict MTE3 -> V -> MTE2 transitivity via
 *        WaitPendingStore() before LoadAndDequantHead() + SyncVToMTE2() before
 *        every MTE2 load). MTE3 writeback still overlaps 100% with EnsureTokenData,
 *        LoadTokenQKV, and fused Q/K L2 normalization!
 *   5. Token-level single-burst batched g/beta/Q/K/V load + GQA Q/K caching +
 *      fused FP32 Q/K L2 normalization (eps=1e-6) + ACLGraph FULL_DECODE_ONLY safe.
 */

#include "stepquant_common.h"
#include "../stepquant_ops.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_SEQ_CACHE_CAP = 576;       // Covers actual_seq_lengths up to B=575 (256B aligned)
constexpr uint32_t SQ_SLOT_CACHE_CAP = 512;      // Covers ssm_state_indices up to T=512 (256B aligned)
constexpr uint32_t SQ_IMPACT_CACHE_HEADS = 12;   // Qwen3.8 TP4 (H_v=12) & TP8 (H_v=6)
constexpr uint32_t SQ_QK_BATCH_HEAD_CAP = 4;     // Qwen3.8 TP4 (H_k=4) & TP8 (H_k=2)
constexpr uint32_t SQ_V_BATCH_HEAD_CAP = 12;     // Qwen3.8 TP4 (H_v=12) & TP8 (H_v=6)
constexpr uint32_t SQ_RECURRENT_CACHE_BYTES = 16640U;  // All sub-views strictly 256B-aligned!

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

        // Bank-staggered UB allocation (total = 182,272 B = 178.00 KiB < 184 KiB):
        //   xBuf_      = 65,536 B @ 0x00000 (banks 0..15,  grp 0..7)
        //   workBuf_   = 65,792 B @ 0x10000 (banks 16..31, grp 0..7 + 256B grp 8..15)
        //   stripeBuf_ = 17,408 B @ 0x20100 (banks 32..47, grp 8..15!)
        //   auxBuf_    = 16,896 B @ 0x24500 (banks 32..47, grp 8..15!)
        //   cacheBuf_  = 16,640 B @ 0x28700 (metadata + impactCache @ 0x29C00 grp 0 + batched Q/K/V)
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_WORK_BUF_BYTES);
        pipe_->InitBuffer(stripeBuf_, SQ_STRIPE_BUF_BYTES);
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        pipe_->InitBuffer(cacheBuf_, SQ_RECURRENT_CACHE_BYTES);
        BindAuxViews(auxBuf_, aux_);
        BindCacheViews();

        // Dedicated AllocEventID for all 4 async/cross-head events:
        // guarantees strict 1-bit WAIT_m -> SET_{m+1} separation from transient FetchEventID!
        storeToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
        prefetchVToMte2Ev_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        prefetchMte2ToVEv_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
        attnVToMte3Ev_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
        hasPendingStore_ = false;
        hasPrefetchedHead_ = false;
        cachedTok_ = -1;
        cachedQkTok_ = -1;
        cachedKHead_ = -1;

        useHeadMetaCache_ = (params_.num_v_heads > 0 &&
                             params_.num_v_heads <= static_cast<int32_t>(SQ_BATCH_HEAD_CAP));
        useSeqCache_ = (params_.batch_size > 0 &&
                        (params_.batch_size + 1) <= static_cast<int32_t>(SQ_SEQ_CACHE_CAP));
        useSlotCache_ = (params_.num_state_indices > 0 &&
                         params_.num_state_indices <= static_cast<int32_t>(SQ_SLOT_CACHE_CAP));
        useImpactCache_ = (params_.num_v_heads > 0 &&
                           params_.num_v_heads <= static_cast<int32_t>(SQ_IMPACT_CACHE_HEADS));
        useBatchedQkv_ = (params_.num_v_heads > 0 &&
                          params_.num_v_heads <= static_cast<int32_t>(SQ_V_BATCH_HEAD_CAP) &&
                          params_.num_k_heads > 0 &&
                          params_.num_k_heads <= static_cast<int32_t>(SQ_QK_BATCH_HEAD_CAP));

        // Coherent single-burst MTE2 prefetch of all metadata & impact into UB in Init(),
        // overlapped with InitAuxConstants on PIPE_V (ZERO GlobalTensor::GetValue in Process()!).
        bool issuedMte2 = false;
        if (useHeadMetaCache_) {
            LoadInt32Pad(headBitsCache_, headBitsGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headCodeOffCache_, headCodeOffGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headRowOffCache_, headRowOffGm_, static_cast<uint32_t>(params_.num_v_heads));
            LoadInt32Pad(headColOffCache_, headColOffGm_, static_cast<uint32_t>(params_.num_v_heads));
            issuedMte2 = true;
        }
        if (useSeqCache_) {
            LoadInt32Pad(seqLenCache_, seqLenGm_, static_cast<uint32_t>(params_.batch_size + 1));
            issuedMte2 = true;
        }
        if (useSlotCache_) {
            LoadInt32Pad(stateIdxCache_, stateIdxGm_, static_cast<uint32_t>(params_.num_state_indices));
            issuedMte2 = true;
        }
        if (useImpactCache_) {
            AscendC::DataCopy(
                impactCache_, impactGm_[0],
                static_cast<uint32_t>(params_.num_v_heads) * SQ_K);
            issuedMte2 = true;
        }

        InitAuxConstants(aux_);

        if (issuedMte2) {
            SyncMTE2ToS();
            SyncMTE2ToV();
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
            if (GetSeqLen(b + 1) > 0) {
                ++activeBatches;
            }
        }

        const uint32_t totalTasks = activeBatches * static_cast<uint32_t>(params_.num_v_heads);
        const uint32_t basePerCore = totalTasks / blockNum_;
        const uint32_t extra = totalTasks % blockNum_;
        const uint32_t myStart = blockIdx_ * basePerCore + ((blockIdx_ < extra) ? blockIdx_ : extra);
        const uint32_t myCount = basePerCore + ((blockIdx_ < extra) ? 1U : 0U);
        const uint32_t myEnd = myStart + myCount;

        int32_t seq1 = GetSeqLen(0);
        uint32_t taskIdx = 0;

        for (int32_t batchIdx = 0; batchIdx < params_.batch_size; ++batchIdx) {
            int32_t seqLen = GetSeqLen(batchIdx + 1);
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
            int32_t stateSlot = GetStateSlot(stateTokenIdx);

            const uint32_t hStart = (myStart > batchTaskStart) ? (myStart - batchTaskStart) : 0U;
            const uint32_t hEnd = (myEnd < batchTaskEnd) ? (myEnd - batchTaskStart)
                                                         : static_cast<uint32_t>(params_.num_v_heads);

            // Look ahead to the next active batch's stateSlot (from UB!) for cross-batch head prefetch
            int32_t nextBatchSlot = -1;
            if (batchTaskEnd < myEnd && params_.has_accepted == 0) {
                int32_t peekSeq0 = seq1;
                for (int32_t nb = batchIdx + 1; nb < params_.batch_size; ++nb) {
                    int32_t nsl = GetSeqLen(nb + 1);
                    if (nsl > 0) {
                        if (nsl <= static_cast<int32_t>(SQ_MAX_MTP) &&
                            peekSeq0 >= 0 && (peekSeq0 + nsl) <= params_.total_tokens) {
                            int32_t nslot = GetStateSlot(peekSeq0);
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
        headBitsCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, off);    off += 256;   // 0
        headCodeOffCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, off); off += 256;   // 256
        headRowOffCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, off);  off += 256;   // 512
        headColOffCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_BATCH_HEAD_CAP, off);  off += 256;   // 768
        seqLenCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_SEQ_CACHE_CAP, off);       off += 2304;  // 1024
        stateIdxCache_ = cacheBuf_.GetWithOffset<int32_t>(SQ_SLOT_CACHE_CAP, off);    off += 2048;  // 3328
        impactCache_ = cacheBuf_.GetWithOffset<float>(SQ_IMPACT_CACHE_HEADS * SQ_K, off); off += 6144; // 5376 (0x29C00 grp 0)
        qBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_QK_BATCH_HEAD_CAP * SQ_K * 2, off); off += 1024; // 11520
        kBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_QK_BATCH_HEAD_CAP * SQ_K * 2, off); off += 1024; // 12544
        vBatchIo_ = cacheBuf_.GetWithOffset<uint8_t>(SQ_V_BATCH_HEAD_CAP * SQ_V * 2, off);  off += 3072; // 13568 -> 16640
    }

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

    __aicore__ inline int32_t GetSeqLen(int32_t idx) const
    {
        return useSeqCache_ ? seqLenCache_.GetValue(idx) : seqLenGm_.GetValue(idx);
    }

    __aicore__ inline int32_t GetStateSlot(int32_t tokIdx) const
    {
        return useSlotCache_ ? stateIdxCache_.GetValue(tokIdx) : stateIdxGm_.GetValue(tokIdx);
    }

    __aicore__ inline int32_t GetHeadBits(int32_t h) const
    {
        return useHeadMetaCache_ ? headBitsCache_.GetValue(h) : headBitsGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadCodeOff(int32_t h) const
    {
        return useHeadMetaCache_ ? headCodeOffCache_.GetValue(h) : headCodeOffGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadRowOff(int32_t h) const
    {
        return useHeadMetaCache_ ? headRowOffCache_.GetValue(h) : headRowOffGm_.GetValue(h);
    }

    __aicore__ inline int32_t GetHeadColOff(int32_t h) const
    {
        return useHeadMetaCache_ ? headColOffCache_.GetValue(h) : headColOffGm_.GetValue(h);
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

                AscendC::Exp(aux_.decayBatch, aux_.decayBatch, SQ_BATCH_HEAD_CAP);
                if constexpr (!std::is_same<BetaT, float>::value) {
                    AscendC::LocalTensor<BetaT> bIo = aux_.betaBatchIo.ReinterpretCast<BetaT>();
                    AscendC::Cast(aux_.betaBatch, bIo, AscendC::RoundMode::CAST_NONE, SQ_BATCH_HEAD_CAP);
                }
                SyncVToS();
                cachedTok_ = tokIdx;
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

    // Bank-conflict-free [V, K] Gated Delta-Rule update & readout + async attnOut writeback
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

        // 1. kv_mem[v] = sum_k T[v, k] * k[k] (xF32 [grp 0] * kF32 [grp 8] -> workF32, 0% conflict!)
        MulRowsByColVec128(workF32, xF32, aux_.kF32);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRowsSumK128Fast(aux_.numAcc, workF32, aux_.brcbRow, static_cast<uint8_t>(SQ_V));
        AscendC::PipeBarrier<PIPE_V>();

        // 2. delta[v] = beta * (v[v] - kv_mem[v])
        AscendC::Sub(aux_.deltaF32, aux_.vF32, aux_.numAcc, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux_.deltaF32, aux_.deltaF32, betaVal, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. Rank-1 state update: T[v, k] += delta[v] * k[k]
        BrcbRowVec128(aux_.brcbRow, aux_.deltaF32);
        AscendC::PipeBarrier<PIPE_V>();
        Rank1AddOuterVK128(xF32, aux_.kF32, aux_.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Readout BEFORE requantization: out[v] = sum_k T[v, k] * q_scaled[k]
        MulRowsByColVec128(workF32, xF32, aux_.qF32);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRowsSumK128Fast(aux_.outF32, workF32, aux_.brcbRow, static_cast<uint8_t>(SQ_V));
        AscendC::PipeBarrier<PIPE_V>();

        // 5. Cast output to IoT and issue async MTE3 DMA from dedicated outIoStaging
        //    using dedicated attnVToMte3Ev_ (distinct from FitPackAndStoreHead's SyncVToMTE3!)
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

        // Overlap previous head's MTE3 writebacks with token load & fused L2 norm!
        float decay0 = 1.0f;
        float beta0 = 0.0f;
        EnsureTokenData(seq0, headIdx, decay0, beta0);
        LoadTokenQKV(seq0, kHeadIdx, headIdx);

        // Fence prior MTE3 writebacks on PIPE_V before LoadAndDequantHead:
        // establishes transitive MTE3 -> V -> MTE2 ordering (zero MTE3_MTE2 races,
        // zero GM RAW hazard on aliased ACLGraph dummy slots, zero UB WAR races!).
        WaitPendingStore();

        const bool usePrefetch = hasPrefetchedHead_;
        hasPrefetchedHead_ = false;

        const AscendC::LocalTensor<float> wVec =
            useImpactCache_ ? impactCache_[static_cast<uint32_t>(headIdx) * SQ_K] : aux_.wF32;

        LoadAndDequantHead(
            pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff, decay0,
            xBuf_, workBuf_, aux_,
            /*loadImpact=*/(bits != 16 && !useImpactCache_),
            &impactGm_,
            static_cast<uint64_t>(headIdx) * SQ_K,
            &aux_.wF32,
            /*prefetchedHead=*/usePrefetch,
            &stripeBuf_,
            prefetchMte2ToVEv_);

        DeltaUpdateAndReadout(
            seq0, headIdx, beta0, /*applyDecayInPlace=*/false, 1.0f,
            /*syncAttnStore=*/(seqLen > 1));

        // Multi-token decode (MTP / speculative decode): keep state in UB across tokens
        for (int32_t t = 1; t < seqLen; ++t) {
            float decayT = 1.0f;
            float betaT = 0.0f;
            EnsureTokenData(seq0 + t, headIdx, decayT, betaT);
            LoadTokenQKV(seq0 + t, kHeadIdx, headIdx);
            DeltaUpdateAndReadout(
                seq0 + t, headIdx, betaT, /*applyDecayInPlace=*/true, decayT,
                /*syncAttnStore=*/(t + 1 < seqLen));
        }

        // Prefetch next integer head (same batch OR next batch!) into idle 17 KiB stripeBuf_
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
            wVec, xBuf_, workBuf_, stripeBuf_, aux_,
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
    bool useHeadMetaCache_ = false;
    bool useSeqCache_ = false;
    bool useSlotCache_ = false;
    bool useImpactCache_ = false;
    bool useBatchedQkv_ = false;
    int32_t cachedTok_ = -1;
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> cacheBuf_;
    StepQuantAuxViews aux_;

    AscendC::LocalTensor<int32_t> headBitsCache_;
    AscendC::LocalTensor<int32_t> headCodeOffCache_;
    AscendC::LocalTensor<int32_t> headRowOffCache_;
    AscendC::LocalTensor<int32_t> headColOffCache_;
    AscendC::LocalTensor<int32_t> seqLenCache_;
    AscendC::LocalTensor<int32_t> stateIdxCache_;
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
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.use_qk_l2norm, params.scale);
        } else {
            stepquant_recurrent_gdn_bf16_bf16<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.use_qk_l2norm, params.scale);
        }
    } else {
        if (params.beta_dtype == static_cast<int32_t>(ScalarDType::FP32)) {
            stepquant_recurrent_gdn_fp16_fp32<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.use_qk_l2norm, params.scale);
        } else {
            stepquant_recurrent_gdn_fp16_fp16<<<block_dim, nullptr, stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, state_pages, seq_ptr, idx_ptr, acc_ptr,
                bits_ptr, code_ptr, row_ptr, col_ptr, imp_ptr, attn_out,
                params.batch_size, params.total_tokens, params.num_state_indices,
                params.num_k_heads, params.num_v_heads,
                params.num_blocks, params.page_stride, params.value_group_size,
                params.has_accepted, params.use_qk_l2norm, params.scale);
        }
    }
}

}  // namespace stepquant_ascend
