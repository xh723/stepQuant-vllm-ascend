/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Fused single-pass Ascend C AIV kernel for STEPQuant Gated DeltaNet decode:
 *   1. Loads compressed head state (INT2/4/6/8 + FP16 scales, or FP16 pivot)
 *      from HBM directly into on-chip UB (1 read, ~5x smaller than FP32).
 *   2. Unpacks & dequantizes into FP32 X[128, 128] in UB (folding exp(g)).
 *   3. Executes exact FP32 Gated Delta-Rule recurrence & readout y = X^T (scale * q)
 *      before requantization (Eq. 1, Eq. 4 of STEPQuant paper).
 *   4. Runs exact Key-Row-Aware Dual-Axis Fitting (Eq. 11-14, App. C.1/C.3)
 *      and flat-quarter bitpacking completely in UB.
 *   5. Writes compressed updated state back in-place to HBM (1 write, zero
 *      intermediate HBM scratch, single-stream ACLGraph-safe).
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

        // Total UB: 64 KiB (xBuf) + 64 KiB (workBuf) + 24 KiB (auxBuf) = 152 KiB < 184 KiB
        pipe_->InitBuffer(xBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(workBuf_, SQ_KV * sizeof(float));
        pipe_->InitBuffer(auxBuf_, SQ_AUX_BYTES);
        BindAuxViews(auxBuf_, aux_);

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

        int32_t seq1 = seqLenGm_.GetValue(0);
        uint32_t taskIdx = 0;

        for (int32_t batchIdx = 0; batchIdx < params_.batch_size; ++batchIdx) {
            int32_t seqLen = seqLenGm_.GetValue(batchIdx + 1);
            if (seqLen <= 0) {
                continue;
            }
            if (seqLen > static_cast<int32_t>(SQ_MAX_MTP)) {
                return;
            }
            if (seq1 < 0 || seq1 > params_.total_tokens || (seq1 + seqLen) > params_.total_tokens) {
                return;
            }

            int32_t seq0 = seq1;
            seq1 += seqLen;

            int32_t stateTokenIdx = seq0;
            if (params_.has_accepted != 0) {
                int32_t accepted = acceptedGm_.GetValue(batchIdx);
                if (accepted <= 0 || accepted > seqLen) {
                    return;
                }
                stateTokenIdx = seq0 + accepted - 1;
            }
            int32_t stateSlot = stateIdxGm_.GetValue(stateTokenIdx);

            for (int32_t headIdx = 0; headIdx < params_.num_v_heads; ++headIdx) {
                uint32_t myTask = taskIdx++;
                if ((myTask % blockNum_) != blockIdx_) {
                    continue;
                }
                if (stateSlot < 0 || stateSlot >= params_.num_blocks) {
                    // NULL_BLOCK_ID / padded slot: zero attention output without touching state
                    ZeroOutputsForHead(seq0, seqLen, headIdx);
                    continue;
                }
                ProcessOneHead(seq0, seqLen, headIdx, headIdx / gqaRatio, stateSlot);
            }
        }

        // Zero any trailing padded output rows [seq1, total_tokens) produced by
        // FULL_DECODE_ONLY ACLGraph padding (where seqLen == 0 skipped them above).
        // Because out is allocated via at::empty_like, failing to zero trailing rows
        // leaves uninitialized memory across graph capture/replay.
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
    }

    __aicore__ inline float ReadDecayAndBeta(
        int32_t tokIdx,
        int32_t headIdx,
        float& outBeta)
    {
        uint64_t gbIdx = static_cast<uint64_t>(tokIdx) * params_.num_v_heads + headIdx;

        // Compute decay = exp(g) on PIPE_V (no scalar expf on DaVinci AI Core)
        float gVal = gGm_.GetValue(gbIdx);
        aux_.rowTmp0.SetValue(0, gVal);
        SyncSToV();
        AscendC::Exp(aux_.rowTmp0, aux_.rowTmp0, 8);
        SyncVToS();
        float decay = aux_.rowTmp0.GetValue(0);

        // Load beta scalar safely via DataCopyPad + vector Cast to FP32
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
        return decay;
    }

    __aicore__ inline void LoadTokenQKV(int32_t tokIdx, int32_t kHeadIdx, int32_t vHeadIdx)
    {
        uint64_t qkOff = (static_cast<uint64_t>(tokIdx) * params_.num_k_heads + kHeadIdx) * SQ_K;
        uint64_t vOff = (static_cast<uint64_t>(tokIdx) * params_.num_v_heads + vHeadIdx) * SQ_V;

        SyncVToMTE2();
        AscendC::LocalTensor<IoT> io0 = aux_.ioStaging.ReinterpretCast<IoT>();
        // Load q -> qF32 (scaled by params_.scale)
        AscendC::DataCopy(io0, queryGm_[qkOff], SQ_K);
        SyncMTE2ToV();
        AscendC::Cast(aux_.qF32, io0, AscendC::RoundMode::CAST_NONE, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux_.qF32, aux_.qF32, params_.scale, SQ_K);
        SyncVToMTE2();

        // Load k -> kF32
        AscendC::DataCopy(io0, keyGm_[qkOff], SQ_K);
        SyncMTE2ToV();
        AscendC::Cast(aux_.kF32, io0, AscendC::RoundMode::CAST_NONE, SQ_K);
        SyncVToMTE2();

        // Load v -> vF32
        AscendC::DataCopy(io0, valueGm_[vOff], SQ_V);
        SyncMTE2ToV();
        AscendC::Cast(aux_.vF32, io0, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DeltaUpdateAndReadout(
        int32_t tokIdx,
        int32_t headIdx,
        float betaVal,
        bool applyDecayInPlace,
        float decayVal)
    {
        AscendC::LocalTensor<float> xF32 = xBuf_.Get<float>();

        if (applyDecayInPlace) {
            VecMuls16K(xF32, xF32, decayVal);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 1. kv_mem[j] = sum_{i=0..127} k[i] * X[i, j] (4-way unrolled Axpy)
        AscendC::Duplicate(aux_.numAcc, 0.0f, 4 * SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        SyncVToS();

        for (uint32_t i = 0; i < SQ_K; ++i) {
            float ki = aux_.kF32.GetValue(i);
            uint32_t accOff = (i & 3U) * SQ_V;
            AscendC::Axpy(aux_.numAcc[accOff], xF32[i * SQ_V], ki, SQ_V);
            if ((i & 3U) == 3U) {
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        AscendC::Add(aux_.numAcc[0], aux_.numAcc[0], aux_.numAcc[2 * SQ_V], 2 * SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(aux_.numAcc[0], aux_.numAcc[0], aux_.numAcc[SQ_V], SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. delta[j] = beta * (v[j] - kv_mem[j])
        AscendC::Sub(aux_.deltaF32, aux_.vF32, aux_.numAcc[0], SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux_.deltaF32, aux_.deltaF32, betaVal, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. Rank-1 state update: X[i, j] += k[i] * delta[j]
        for (uint32_t i = 0; i < SQ_K; ++i) {
            float ki = aux_.kF32.GetValue(i);
            AscendC::Axpy(xF32[i * SQ_V], aux_.deltaF32, ki, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Readout BEFORE requantization: out[j] = sum_{i=0..127} q_scaled[i] * X[i, j]
        AscendC::Duplicate(aux_.numAcc, 0.0f, 4 * SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < SQ_K; ++i) {
            float qi = aux_.qF32.GetValue(i);
            uint32_t accOff = (i & 3U) * SQ_V;
            AscendC::Axpy(aux_.numAcc[accOff], xF32[i * SQ_V], qi, SQ_V);
            if ((i & 3U) == 3U) {
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        AscendC::Add(aux_.numAcc[0], aux_.numAcc[0], aux_.numAcc[2 * SQ_V], 2 * SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(aux_.outF32, aux_.numAcc[0], aux_.numAcc[SQ_V], SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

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

        // Load normalized row-impact factors w[128] for integer heads
        if (bits != 16) {
            AscendC::DataCopy(aux_.wF32, impactGm_[static_cast<uint64_t>(headIdx) * SQ_K], SQ_K);
            SyncMTE2ToV();
        }

        // Token 0: fuse scalar decay directly into column-scale dequantization (zero extra 64KB pass!)
        float beta0 = 0.0f;
        float decay0 = ReadDecayAndBeta(seq0, headIdx, beta0);
        LoadAndDequantHead(pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff, decay0, xBuf_, workBuf_, aux_);
        LoadTokenQKV(seq0, kHeadIdx, headIdx);
        DeltaUpdateAndReadout(seq0, headIdx, beta0, /*applyDecayInPlace=*/false, 1.0f);

        // Multi-token decode (MTP / speculative decode): keep state in UB across tokens
        for (int32_t t = 1; t < seqLen; ++t) {
            float betaT = 0.0f;
            float decayT = ReadDecayAndBeta(seq0 + t, headIdx, betaT);
            LoadTokenQKV(seq0 + t, kHeadIdx, headIdx);
            DeltaUpdateAndReadout(seq0 + t, headIdx, betaT, /*applyDecayInPlace=*/true, decayT);
        }

        // Exact Key-Row-Aware Dual-Axis Fit + Flat-Quarter Bitpack + In-Place Page Writeback
        FitPackAndStoreHead(pageGm_, pageBaseByte, bits, codeOff, rowOff, colOff, xBuf_, workBuf_, aux_);
    }

private:
    StepQuantRecurrentParams params_;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;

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
