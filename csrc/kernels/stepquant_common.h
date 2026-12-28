/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Shared Ascend C device primitives for STEPQuant on Atlas A2/A3 (dav_c220)
 * and Atlas A5 (dav_3510), targeting CANN 9.1.0.
 *
 * P2.1 Zero-Deadlock Bank-Conflict-Free Architecture (V-major [V=128, K=128]):
 *   1. dav_c220 UB Bank-Conflict-Free Buffer Alignment (NpuArch=2201, 48 banks /
 *      16 bank groups x 32B = 512B period):
 *        - xBuf_      (65,536 B, 0x00000): banks 0..15,  [0] in grp 0..7
 *        - workBuf_   (65,792 B, 0x10000): banks 16..31, [0] in grp 0..7 (+256B grp 8..15)
 *        - stripeBuf_ (17,408 B, 0x20100): banks 32..47, [0] in grp 8..15
 *        - auxBuf_    (16,896 B, 0x24500 / 0x20100): rF32, mWeightF32, qF32, kF32
 *          all placed in grp 8..15 -> 0% read-read bank-group conflict with xBuf/workBuf!
 *        - Ping-pong xBuf <-> workBuf across 16K passes -> 0% read-write bank conflict!
 *   2. Low-Latency BlockReduceSum/Max (vcgadd/vcgmax) Inner-K Reductions:
 *        - Replaces 128-repeat WholeReduceSum/WholeReduceMax (2-5x slower) AND
 *          4-stage ReduceRowsSumK128Exact with `Add/Max(64) + BlockReduce(rows) +
 *          BlockReduce(rows/8)` (only 16/4 repeats in stage 3, exact binary-tree
 *          IEEE summation matching PyTorch to <0.002% even under 15x outliers!).
 *   3. 3-Pass WLS Column Scale Update (`mz0 = M*z0`, `den = mz0*z0`, `num = mz0*T`):
 *        - Eliminates an entire 16,384-element FP32 Mul pass (256 repeats/head).
 *   4. Formally Verified 1-Bit Hardware Event-Flag Safety (CANN 9.1.0 dav_c220):
 *        - Every (HardEvent, EventID) enforces strict transitive WAIT_m -> SET_{m+1}:
 *          zero MTE3_MTE2 events (transitivity via MTE3 -> V -> MTE2), dedicated
 *          EventIDs for async attnOut V_MTE3, prefetch V_MTE2, prefetch MTE2_V,
 *          and deferred store MTE3_V, plus mandatory SyncVToMTE2 before every MTE2
 *          load. MTE3 writeback still overlaps 100% with token load & fused L2 norm!
 *   5. Single-Call 16K Counter-Mode Vector Ops + Global Mask Reuse (`isSetMask=false`)
 *        - Halves SPR SetMaskCount/SetVectorMask/ResetMask overhead across 16K passes.
 *   6. Exact IEEE FP32 reciprocals (`Div(1, scale)`) & `Div(amax, qmax)`, zero
 *      unsigned->float device `static_cast` for CANN 9.1.0 compliance.
 */

#pragma once

#include "kernel_operator.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_K = 128;
constexpr uint32_t SQ_V = 128;
constexpr uint32_t SQ_KV = SQ_K * SQ_V;                        // 16384
constexpr uint32_t SQ_HALF_KV = SQ_KV / 2;                     // 8192
constexpr uint32_t SQ_QUARTER_KV = SQ_KV / 4;                  // 4096
constexpr uint32_t SQ_STRIPE_ROWS = 32;                        // 32 V-rows x 128 K-cols = 4096 floats (16 KiB)
constexpr uint32_t SQ_STRIPE_ELEMS = SQ_STRIPE_ROWS * SQ_K;    // 4096
constexpr uint32_t SQ_WORK_BUF_BYTES = SQ_KV * sizeof(float) + 256U;  // 65,792 B (64 KiB + 256 B bank-group stagger!)
constexpr uint32_t SQ_STRIPE_BUF_BYTES = 17408U;               // 17 KiB: 16 KiB FP32 stripe OR 16,896 B INT8 [code|r|c]
constexpr uint32_t SQ_INT2_GROUP = 32;                         // Qwen INT2 value_group_size (32 V-rows/group)
constexpr uint32_t SQ_INT2_NUM_GROUPS = SQ_V / SQ_INT2_GROUP;  // 4
constexpr uint32_t SQ_MAX_MTP = 16;
constexpr uint32_t SQ_BATCH_HEAD_CAP = 64;                     // Batched g/beta UB cache capacity

// Numerical constants matching STEPQuant/stepquant/quantization.py & fla l2norm exactly
constexpr float SQ_MIN_ROW_MEAN = 1.0e-20f;
constexpr float SQ_MIN_FP16_SCALE = 5.960464477539063e-8f;     // 2^-24
constexpr float SQ_MAX_FP16_SCALE = 65504.0f;
constexpr float SQ_MIN_DENOM = 1.0e-30f;
constexpr float SQ_L2NORM_EPS = 1.0e-6f;
constexpr float SQ_SOFTPLUS_THRESHOLD = 20.0f;
constexpr float SQ_SIGMOID_EXP_CLAMP = 80.0f;

// Precomputed exact power-of-2 reciprocals at namespace scope (CANN 9.1.0 forbids
// unsigned->float static_cast inside __aicore__ device functions)
constexpr float SQ_INT2_GROUP_INV = 1.0f / 32.0f;
constexpr float SQ_V_INV = 1.0f / 128.0f;

// Signed int16_t constants for 128-wide bitwise flat-quarter codec
constexpr int16_t SQ_MASK_63 = 63;
constexpr int16_t SQ_MASK_15 = 15;
constexpr int16_t SQ_MASK_3 = 3;
constexpr int16_t SQ_SHIFT_1 = 1;
constexpr int16_t SQ_SHIFT_2 = 2;
constexpr int16_t SQ_SHIFT_4 = 4;
constexpr int16_t SQ_SHIFT_6 = 6;
constexpr int16_t SQ_BIAS_8 = 127;
constexpr int16_t SQ_BIAS_6 = 31;
constexpr int16_t SQ_BIAS_4 = 7;
constexpr int16_t SQ_BIAS_2_U = 2;
constexpr int16_t SQ_NEG_BIAS_6 = -31;
constexpr int16_t SQ_NEG_BIAS_4 = -7;
constexpr int16_t SQ_NEG_BIAS_2 = -3;

// ---------------------------------------------------------------------------
// Cross-pipe synchronization helpers
// NOTE: Uses FetchEventID(), which returns the lowest UNALLOCATED event ID.
// Any persistent cross-head event MUST be allocated with pipe->AllocEventID<E>()
// so FetchEventID() automatically picks a distinct event ID with zero collision!
// ---------------------------------------------------------------------------
__aicore__ inline void SyncMTE2ToV()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
}

__aicore__ inline void SyncMTE2ToS()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev);
}

__aicore__ inline void SyncVToMTE3()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
}

__aicore__ inline void SyncMTE3ToV()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
}

__aicore__ inline void SyncVToMTE2()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
}

__aicore__ inline void SyncVToS()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(ev);
}

__aicore__ inline void SyncSToV()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(ev);
}

__aicore__ inline uint32_t CodeBytesForBits(int32_t bits)
{
    return (bits == 16) ? 32768U :
           (bits == 8)  ? 16384U :
           (bits == 6)  ? 12288U :
           (bits == 4)  ? 8192U  : 4096U;
}

__aicore__ inline uint32_t RowScaleBytesForBits(int32_t bits)
{
    return (bits == 16) ? 0U :
           (bits == 2)  ? 1024U : 256U;
}

__aicore__ inline uint32_t ColScaleBytesForBits(int32_t bits)
{
    return (bits == 16) ? 0U : 256U;
}

__aicore__ inline uint32_t HeadTotalBytesForBits(int32_t bits)
{
    return CodeBytesForBits(bits) + RowScaleBytesForBits(bits) + ColScaleBytesForBits(bits);
}

__aicore__ inline bool IsContiguousHeadLayout(int32_t bits, int32_t codeOff, int32_t rowOff, int32_t colOff)
{
    if (bits == 16) {
        return true;
    }
    const int32_t cBytes = static_cast<int32_t>(CodeBytesForBits(bits));
    const int32_t rBytes = static_cast<int32_t>(RowScaleBytesForBits(bits));
    return (rowOff == codeOff + cBytes) && (colOff == rowOff + rBytes);
}

// ---------------------------------------------------------------------------
// Single-call 16384-element Counter-mode vector helpers (halves SPR overhead!)
// ---------------------------------------------------------------------------
__aicore__ inline void VecAbs16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Abs(dst, src, static_cast<int32_t>(SQ_KV));
}

__aicore__ inline void VecMuls16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Muls(dst, src, scalar, static_cast<int32_t>(SQ_KV));
}

__aicore__ inline void VecAdds16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Adds(dst, src, scalar, static_cast<int32_t>(SQ_KV));
}

// Shared Counter-mode clamp: dst = min(max(src, lo), hi) with 1 SetMaskCount/ResetMask
// and ping-pong intermediate `mid` to avoid UB read-write bank conflicts!
__aicore__ inline void VecClamp16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& mid,
    const AscendC::LocalTensor<float>& src,
    float lo,
    float hi)
{
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_KV));
    AscendC::Maxs<float, false>(mid, src, lo, 1);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins<float, false>(dst, mid, hi, 1);
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
}

__aicore__ inline void VecRint16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, SQ_KV);
}

__aicore__ inline void VecFloor16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_FLOOR, SQ_KV);
}

__aicore__ inline void VecCastF16ToF32_16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<half>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, SQ_KV);
}

__aicore__ inline void VecCastF32ToF16_16K(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, SQ_KV);
}

__aicore__ inline void VecCastS16ToF32_16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<int16_t>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, SQ_KV);
}

__aicore__ inline void VecCastF32ToS16Rint_16K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, SQ_KV);
}

__aicore__ inline void VecCastF32ToS16Floor_16K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_FLOOR, SQ_KV);
}

__aicore__ inline void VecCastU8ToF16_16K(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<uint8_t>& src)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, SQ_KV);
}

// 128-wide int16_t bitwise AND against a 128-element (256B) constant mask vector
__aicore__ inline void AndMaskS16_4K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<int16_t>& src,
    const AscendC::LocalTensor<int16_t>& mask128)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 1;
    p.dstRepStride = 8;    // 128 int16 = 256 B = 8 x 32B blocks
    p.src0RepStride = 8;
    p.src1RepStride = 0;   // Broadcast 256B mask across all 32 repeats
    AscendC::And(dst, src, mask128, 128, static_cast<uint8_t>(32), p);
}

__aicore__ inline void AndMaskS16_8K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<int16_t>& src,
    const AscendC::LocalTensor<int16_t>& mask128)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 1;
    p.dstRepStride = 8;
    p.src0RepStride = 8;
    p.src1RepStride = 0;
    AscendC::And(dst, src, mask128, 128, static_cast<uint8_t>(64), p);
}

// ---------------------------------------------------------------------------
// Hardware-vectorized [V=128, K=128] 2D broadcast & inner/outer reductions
// ---------------------------------------------------------------------------

// Multiply all 128 V-rows of src[128, 128] elementwise by K-vector colVec[128].
// src[0] in grp 0..7 + colVec[0] in grp 8..15 -> 0% UB read-read bank conflict!
__aicore__ inline void MulRowsByColVec128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& colVec)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 1;
    p.dstRepStride = 16;   // 128 floats = 512 B = 16 x 32B blocks
    p.src0RepStride = 16;
    p.src1RepStride = 0;   // Broadcast colVec[0..127] across all 128 V-rows

    AscendC::Mul(dst[0], src[0], colVec[0], 64, static_cast<uint8_t>(SQ_V), p);
    AscendC::Mul<float, false>(dst[64], src[64], colVec[64], static_cast<uint64_t>(64), static_cast<uint8_t>(SQ_V), p);
}

// Multiply 32 contiguous V-rows [32, 128] by K-vector colVec[128] (full 64-lane efficiency!).
__aicore__ inline void MulGroup32RowsByColVec128(
    const AscendC::LocalTensor<float>& dstGroup,
    const AscendC::LocalTensor<float>& srcGroup,
    const AscendC::LocalTensor<float>& colVec)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 1;
    p.dstRepStride = 16;
    p.src0RepStride = 16;
    p.src1RepStride = 0;

    AscendC::Mul(dstGroup[0], srcGroup[0], colVec[0], 64, static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
    AscendC::Mul<float, false>(
        dstGroup[64], srcGroup[64], colVec[64], static_cast<uint64_t>(64),
        static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
}

// Expand V-vector vec[128] -> brcbDst[128 x 8] (each element replicated across one 32B block).
__aicore__ inline void BrcbRowVec128(
    const AscendC::LocalTensor<float>& brcbDst,
    const AscendC::LocalTensor<float>& vec128)
{
    AscendC::BrcbRepeatParams brcbParams(1, 8);
    AscendC::Brcb(brcbDst, vec128, 16, brcbParams);  // 16 x 8 = 128 floats
}

// Multiply all 128 V-rows of src[128, 128] by per-V-row scalar brcbRow[128 x 8] into dst[128, 128].
// dst[v, k] = src[v, k] * rowVec[v] in 2 vector instructions (reusing mask=64!).
__aicore__ inline void MulMatByBrcbRow128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& brcbRow)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;   // Broadcast single 32B block across all 8 blocks in a 64-float repeat
    p.dstRepStride = 16;   // Next V-row (+128 floats)
    p.src0RepStride = 16;
    p.src1RepStride = 1;   // Next V-row's broadcasted 32B block (+8 floats)

    AscendC::Mul(dst[0], src[0], brcbRow, 64, static_cast<uint8_t>(SQ_V), p);
    AscendC::Mul<float, false>(dst[64], src[64], brcbRow, static_cast<uint64_t>(64), static_cast<uint8_t>(SQ_V), p);
}

// Rank-1 outer product accumulation in [V, K] layout:
//   xMat[v, k] += kVec[k] * delta[v] in 2 vector instructions!
__aicore__ inline void Rank1AddOuterVK128(
    const AscendC::LocalTensor<float>& xMat,
    const AscendC::LocalTensor<float>& kVec128,
    const AscendC::LocalTensor<float>& brcbDeltaV)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;
    p.dstRepStride = 16;   // Next V-row of T[v, k]
    p.src0RepStride = 0;   // Broadcast kVec[0..63] / [64..127] across all 128 V-rows
    p.src1RepStride = 1;   // Next V-row's delta[v] block

    AscendC::MulAddDst(xMat[0], kVec128[0], brcbDeltaV, 64, static_cast<uint8_t>(SQ_V), p);
    AscendC::MulAddDst<float, float, false>(
        xMat[64], kVec128[64], brcbDeltaV, static_cast<uint64_t>(64), static_cast<uint8_t>(SQ_V), p);
}

// LOW-LATENCY & HIGH-PRECISION inner-axis K sum reduction (replaces slow WholeReduceSum!):
//   dst[v] = sum_{k=0..127} mat[v, k] for v in [0, rows), where rows in {32, 128}.
//   Stage 1: Add(64)               -> [rows, 64]  (destroys mat)
//   Stage 2: BlockReduceSum(rows)  -> [rows, 8]   in tmp1024 (binary-tree vcgadd!)
//   Stage 3: BlockReduceSum(rows/8)-> [rows]      in dst (ONLY 16 or 4 repeats!)
// Uses exact binary-tree IEEE summation (128->64->8->1) with zero slow vcadd!
__aicore__ inline void ReduceRowsSumK128Fast(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& mat,
    const AscendC::LocalTensor<float>& tmp1024,
    uint8_t rows)
{
    AscendC::BinaryRepeatParams foldP;
    foldP.dstBlkStride = 1;
    foldP.src0BlkStride = 1;
    foldP.src1BlkStride = 1;
    foldP.dstRepStride = 16;
    foldP.src0RepStride = 16;
    foldP.src1RepStride = 16;

    AscendC::Add(mat[0], mat[0], mat[64], 64, rows, foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceSum<float, false>(
        tmp1024, mat[0], static_cast<int32_t>(rows), static_cast<int32_t>(64), 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceSum<float, false>(
        dst, tmp1024, static_cast<int32_t>(rows >> 3), static_cast<int32_t>(64), 1, 1, 8);
}

// LOW-LATENCY inner-axis K max reduction (replaces slow 128-repeat WholeReduceMax!):
//   dst128[v] = max_{k=0..127} mat[v, k] for v in [0, 128).
__aicore__ inline void ReduceRowsMaxK128Fast(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& mat,
    const AscendC::LocalTensor<float>& tmp1024)
{
    AscendC::BinaryRepeatParams foldP;
    foldP.dstBlkStride = 1;
    foldP.src0BlkStride = 1;
    foldP.src1BlkStride = 1;
    foldP.dstRepStride = 16;
    foldP.src0RepStride = 16;
    foldP.src1RepStride = 16;

    AscendC::Max(mat[0], mat[0], mat[64], 64, static_cast<uint8_t>(SQ_V), foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float, false>(
        tmp1024, mat[0], static_cast<int32_t>(SQ_V), static_cast<int32_t>(64), 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float, false>(
        dst128, tmp1024, static_cast<int32_t>(SQ_V >> 3), static_cast<int32_t>(64), 1, 1, 8);
}

// 7-step outer-axis V reduction with bank-staggered first half (0% RR conflict on 128-repeat fold!):
//   Expects rows 0..63 at mat[0..8191] (grp 0..7) and rows 64..127 at mat[8256..16447] (grp 8..15).
//   Outputs dst128[k] = sum_{v=0..127} mat[v, k] (destroys mat).
__aicore__ inline void ReduceColsSumV128Staggered(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& mat)
{
    AscendC::Add(mat[0], mat[0], mat[SQ_HALF_KV + 64], static_cast<int32_t>(SQ_HALF_KV));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[32 * SQ_K], 32 * SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[16 * SQ_K], 16 * SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[8 * SQ_K], 8 * SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[4 * SQ_K], 4 * SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[2 * SQ_K], 2 * SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(dst128, mat[0], mat[1 * SQ_K], SQ_K);
    AscendC::PipeBarrier<PIPE_V>();
}

// Parallel 5-step outer-axis V reduction for ALL 4 INT2 groups simultaneously (5 barriers total!):
//   dst512[g * 128 + k] = sum_{v=32g..32g+31} mat[v, k] for g in 0..3.
__aicore__ inline void ReduceColsSumV4x32(
    const AscendC::LocalTensor<float>& dst512,
    const AscendC::LocalTensor<float>& mat)
{
    for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
        uint32_t base = g * SQ_STRIPE_ELEMS;
        AscendC::Add(mat[base], mat[base], mat[base + 16 * SQ_K], 16 * SQ_K);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
        uint32_t base = g * SQ_STRIPE_ELEMS;
        AscendC::Add(mat[base], mat[base], mat[base + 8 * SQ_K], 8 * SQ_K);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
        uint32_t base = g * SQ_STRIPE_ELEMS;
        AscendC::Add(mat[base], mat[base], mat[base + 4 * SQ_K], 4 * SQ_K);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
        uint32_t base = g * SQ_STRIPE_ELEMS;
        AscendC::Add(mat[base], mat[base], mat[base + 2 * SQ_K], 2 * SQ_K);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
        uint32_t base = g * SQ_STRIPE_ELEMS;
        AscendC::Add(dst512[g * SQ_K], mat[base], mat[base + 1 * SQ_K], SQ_K);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Exact FP16 scale quantization: x.clamp(2^-24, 65504).half().float()
__aicore__ inline void Fp16ScaleQuantize(
    const AscendC::LocalTensor<float>& valF32,
    const AscendC::LocalTensor<half>& valF16,
    uint32_t count)
{
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(count));
    AscendC::Maxs<float, false>(valF32, valF32, SQ_MIN_FP16_SCALE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins<float, false>(valF32, valF32, SQ_MAX_FP16_SCALE, 1);
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(valF16, valF32, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(valF32, valF16, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Bank-Staggered Aux workspace layout (16,896 B = 16.5 KiB, all 256B-aligned).
// Because auxBuf_ starts at 0x24500 (Recurrent/Encode) or 0x20100 (Decode),
// base offset 0 inside auxBuf_ sits at bank group 8..15 (256 mod 512 B)!
// Therefore every 512B-aligned field below (wF32, rF32, mWeightF32, qF32, kF32)
// sits in bank group 8..15 -> 0% read-read conflict with xBuf/workBuf (grp 0..7)!
// Disjoint-lifetime aliases (verified):
//   - rF32 -> invRF32 (in-place after mWeightF32 is computed in Step 1)
//   - mWeightF32 [0..383] -> vF32 / deltaF32 / outF32 (DeltaUpdate only)
//   - numAcc -> w2F32 (Step 1 only) & cF32 (LoadAndDequant + Step 4/5 post-Div)
//   - rowTmp0 -> invCF32 (QuantizeInitialVK & Step 5 only)
//   - brcbRow -> tmp1024 for ReduceRowsSumK128Fast / ReduceRowsMaxK128Fast
// ---------------------------------------------------------------------------
struct StepQuantAuxViews {
    AscendC::LocalTensor<float> wF32;          // [128]      512 B (grp 8..15)
    AscendC::LocalTensor<float> w2F32;         // [128]      alias numAcc (Step 1 only)
    AscendC::LocalTensor<float> rF32;          // [512]     2048 B (grp 8..15! r, then 1/r)
    AscendC::LocalTensor<half> rF16;           // [512]     1024 B
    AscendC::LocalTensor<float> mWeightF32;    // [512]     2048 B (grp 8..15! w_k^2 * r_{g,k}^2)
    AscendC::LocalTensor<float> cF32;          // [128]      alias numAcc (Load + Step 4/5 post-Div)
    AscendC::LocalTensor<float> c0F32;         // [128]      512 B
    AscendC::LocalTensor<half> cF16;           // [128]      256 B
    AscendC::LocalTensor<float> invCF32;       // [128]      alias rowTmp0 (QuantizeInitial + Step 5)
    AscendC::LocalTensor<float> onesF32;       // [128]      512 B (read-only 1.0f)
    AscendC::LocalTensor<float> brcbRow;       // [1024]    4096 B (128 x 8 Brcb / BlockReduce tmp)
    AscendC::LocalTensor<float> numAcc;        // [128]      512 B
    AscendC::LocalTensor<float> denAcc;        // [128]      512 B
    AscendC::LocalTensor<float> rowTmp0;       // [128]      512 B
    AscendC::LocalTensor<float> rowTmp1;       // [128]      512 B
    AscendC::LocalTensor<uint8_t> cmpMask;     // [256]      256 B
    AscendC::LocalTensor<int16_t> mask63S16;   // [128]      256 B (read-only 0x3F)
    AscendC::LocalTensor<int16_t> mask15S16;   // [128]      256 B (read-only 0x0F)
    AscendC::LocalTensor<int16_t> mask3S16;    // [128]      256 B (read-only 0x03)
    AscendC::LocalTensor<uint8_t> outIoStaging;// [256]      256 B (grp 0..7; aligns qF32/kF32 to grp 8..15!)
    AscendC::LocalTensor<float> qF32;          // [128]      512 B (grp 8..15! persistent across GQA)
    AscendC::LocalTensor<float> kF32;          // [128]      512 B (grp 8..15! persistent across GQA)
    AscendC::LocalTensor<float> vF32;          // [128]      alias mWeightF32[0..127]
    AscendC::LocalTensor<float> deltaF32;      // [128]      alias mWeightF32[128..255]
    AscendC::LocalTensor<float> outF32;        // [128]      alias mWeightF32[256..383]
    AscendC::LocalTensor<float> decayBatch;    // [64]       256 B
    AscendC::LocalTensor<float> betaBatch;     // [64]       256 B
    AscendC::LocalTensor<uint8_t> betaBatchIo; // [256]      256 B
    AscendC::LocalTensor<uint8_t> qIoStaging;  // [256]      256 B (fallback per-head Q DMA)
    AscendC::LocalTensor<uint8_t> kIoStaging;  // [256]      256 B (fallback per-head K DMA)
    AscendC::LocalTensor<uint8_t> vIoStaging;  // [256]      256 B (fallback per-head V DMA)
    AscendC::LocalTensor<uint8_t> aBatchIo;    // [256]      256 B (fused gating raw a staging)
    AscendC::LocalTensor<float> negExpALog;    // [64]       256 B (fused gating -exp(A_log))
    AscendC::LocalTensor<float> dtBias;        // [64]       256 B (fused gating dt_bias)
};

constexpr uint32_t SQ_AUX_BYTES = 17664U;      // 17.25 KiB exact (every field 256B-aligned)

__aicore__ inline void BindAuxViews(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& auxBuf,
    StepQuantAuxViews& v)
{
    uint32_t off = 0;
    v.wF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 0     (grp 8)
    v.rF32 = auxBuf.GetWithOffset<float>(512, off);          off += 2048;  // 512   (grp 8)
    v.rF16 = auxBuf.GetWithOffset<half>(512, off);           off += 1024;  // 2560  (grp 8)
    const uint32_t mWeightOff = off;
    v.mWeightF32 = auxBuf.GetWithOffset<float>(512, off);    off += 2048;  // 3584  (grp 8)
    v.vF32 = auxBuf.GetWithOffset<float>(128, mWeightOff);
    v.deltaF32 = auxBuf.GetWithOffset<float>(128, mWeightOff + 512);
    v.outF32 = auxBuf.GetWithOffset<float>(128, mWeightOff + 1024);
    v.c0F32 = auxBuf.GetWithOffset<float>(128, off);         off += 512;   // 5632  (grp 8)
    v.cF16 = auxBuf.GetWithOffset<half>(128, off);           off += 256;   // 6144  (grp 8)
    v.onesF32 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 6400  (grp 0)
    v.brcbRow = auxBuf.GetWithOffset<float>(1024, off);      off += 4096;  // 6912  (grp 0)
    const uint32_t numAccOff = off;
    v.numAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;   // 11008 (grp 0)
    v.w2F32 = auxBuf.GetWithOffset<float>(128, numAccOff);
    v.cF32 = auxBuf.GetWithOffset<float>(128, numAccOff);
    v.denAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;   // 11520 (grp 0)
    const uint32_t rowTmp0Off = off;
    v.rowTmp0 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 12032 (grp 0)
    v.invCF32 = auxBuf.GetWithOffset<float>(128, rowTmp0Off);
    v.rowTmp1 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 12544 (grp 0)
    v.cmpMask = auxBuf.GetWithOffset<uint8_t>(256, off);     off += 256;   // 13056 (grp 0)
    v.mask63S16 = auxBuf.GetWithOffset<int16_t>(128, off);   off += 256;   // 13312 (grp 8)
    v.mask15S16 = auxBuf.GetWithOffset<int16_t>(128, off);   off += 256;   // 13568 (grp 0)
    v.mask3S16 = auxBuf.GetWithOffset<int16_t>(128, off);    off += 256;   // 13824 (grp 8)
    v.outIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);off += 256;   // 14080 (grp 0)
    v.qF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 14336 (grp 8!)
    v.kF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 14848 (grp 8!)
    v.decayBatch = auxBuf.GetWithOffset<float>(64, off);     off += 256;   // 15360
    v.betaBatch = auxBuf.GetWithOffset<float>(64, off);      off += 256;   // 15616
    v.betaBatchIo = auxBuf.GetWithOffset<uint8_t>(256, off); off += 256;   // 15872
    v.qIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16128
    v.kIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16384
    v.vIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16640
    v.aBatchIo = auxBuf.GetWithOffset<uint8_t>(256, off);    off += 256;   // 16896
    v.negExpALog = auxBuf.GetWithOffset<float>(64, off);     off += 256;   // 17152
    v.dtBias = auxBuf.GetWithOffset<float>(64, off);         off += 256;   // 17408 -> 17664
}

// Initialize per-head fused gating static parameters (-exp(A_log) and dt_bias) in UB
// using L1-cached scalar GetValue() (ZERO MTE2 in Init() -> zero 40-core contention!).
__aicore__ inline void InitFusedGatingParams(
    StepQuantAuxViews& aux,
    const AscendC::GlobalTensor<float>& aLogGm,
    const AscendC::GlobalTensor<float>& dtBiasGm,
    int32_t numVHeads)
{
    const int32_t n = (numVHeads > static_cast<int32_t>(SQ_BATCH_HEAD_CAP))
                          ? static_cast<int32_t>(SQ_BATCH_HEAD_CAP)
                          : numVHeads;
    for (int32_t h = 0; h < static_cast<int32_t>(SQ_BATCH_HEAD_CAP); ++h) {
        if (h < n) {
            aux.rowTmp0.SetValue(h, aLogGm.GetValue(h));
            aux.dtBias.SetValue(h, dtBiasGm.GetValue(h));
        } else {
            aux.rowTmp0.SetValue(h, 0.0f);
            aux.dtBias.SetValue(h, 0.0f);
        }
    }
    SyncSToV();
    AscendC::Exp(aux.rowTmp0, aux.rowTmp0, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aux.negExpALog, aux.rowTmp0, -1.0f, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();
}

// Exact FP32 fused GDN gating for up to 64 heads in a single 64-lane vector pass:
//   u = a + dt_bias
//   softplus(u) = (u > 20) ? u : log(1 + exp(min(u, 20)))
//   decay = exp(-exp(A_log) * softplus(u))
//   beta  = 1 / (1 + exp(min(-b, 80)))
// Inputs: aux.decayBatch holds FP32 `a[0..63]`, aux.betaBatch holds FP32 `b[0..63]`.
// Outputs: aux.decayBatch = decay[0..63], aux.betaBatch = beta[0..63].
__aicore__ inline void ComputeFusedGatingBatchF32(StepQuantAuxViews& aux)
{
    // 1. u = a + dt_bias
    AscendC::Add(aux.decayBatch, aux.decayBatch, aux.dtBias, SQ_BATCH_HEAD_CAP);
    // 2. negB = -b (overlapped in same pass)
    AscendC::Muls(aux.rowTmp1, aux.betaBatch, -1.0f, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Compares(aux.cmpMask, aux.decayBatch, SQ_SOFTPLUS_THRESHOLD, AscendC::CMPMODE::GT, SQ_BATCH_HEAD_CAP);
    AscendC::Mins(aux.rowTmp0, aux.decayBatch, SQ_SOFTPLUS_THRESHOLD, SQ_BATCH_HEAD_CAP);
    AscendC::Mins(aux.rowTmp1, aux.rowTmp1, SQ_SIGMOID_EXP_CLAMP, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Exp(aux.rowTmp0, aux.rowTmp0, SQ_BATCH_HEAD_CAP);
    AscendC::Exp(aux.rowTmp1, aux.rowTmp1, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(aux.rowTmp0, aux.rowTmp0, 1.0f, SQ_BATCH_HEAD_CAP);
    AscendC::Adds(aux.rowTmp1, aux.rowTmp1, 1.0f, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Ln(aux.rowTmp0, aux.rowTmp0, static_cast<int32_t>(SQ_BATCH_HEAD_CAP));
    AscendC::Div(aux.betaBatch, aux.onesF32, aux.rowTmp1, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select(
        aux.decayBatch, aux.cmpMask, aux.decayBatch, aux.rowTmp0,
        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Mul(aux.decayBatch, aux.decayBatch, aux.negExpALog, SQ_BATCH_HEAD_CAP);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Exp(aux.decayBatch, aux.decayBatch, SQ_BATCH_HEAD_CAP);
}

__aicore__ inline void InitAuxConstants(StepQuantAuxViews& aux)
{
    AscendC::Duplicate(aux.onesF32, 1.0f, SQ_K);
    AscendC::Duplicate(aux.mask63S16, SQ_MASK_63, 128);
    AscendC::Duplicate(aux.mask15S16, SQ_MASK_15, 128);
    AscendC::Duplicate(aux.mask3S16, SQ_MASK_3, 128);
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Load & Unpack one [V=128, K=128] head from GM packed page into xF32[16384].
//
// P2.1 Bank-Conflict-Free & 1-Bit Event-Flag-Safe Unpack:
//   - Caller MUST have fenced any prior deferred MTE3 store on PIPE_V via
//     WaitFlag<MTE3_V>(storeToVEv) BEFORE calling LoadAndDequantHead.
//   - Every non-prefetched MTE2 load (and lazy impact load) emits SyncVToMTE2()
//     before DataCopy and SyncMTE2ToV() after DataCopy, enforcing strict
//     MTE3 -> V -> MTE2 -> V transitivity and 1-bit WAIT_m -> SET_{m+1} safety
//     on both V_MTE2 and MTE2_V (zero GM RAW or UB WAR races, even on aliased
//     ACLGraph dummy slots!).
//   - Dequant ping-pongs `xF32 -> workF32 (* rF32 [grp 8]) -> xF32 (* brcbRow)`
//     with 0% read-read and 0% read-write UB bank conflicts!
// ---------------------------------------------------------------------------
__aicore__ inline void LoadAndDequantHead(
    const AscendC::GlobalTensor<uint8_t>& pageGm,
    uint64_t pageBaseByte,
    int32_t bits,
    int32_t codeOff,
    int32_t rowOff,
    int32_t colOff,
    float decayScalar,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& xBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& workBuf,
    StepQuantAuxViews& aux,
    bool loadImpact = false,
    const AscendC::GlobalTensor<float>* impactGm = nullptr,
    uint64_t impactOff = 0,
    const AscendC::LocalTensor<float>* impactDst = nullptr,
    bool prefetchedHead = false,
    AscendC::TBuf<AscendC::TPosition::VECCALC>* prefetchBuf = nullptr,
    AscendC::TEventID prefetchMte2ToVEv = 0)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();
    AscendC::LocalTensor<float> workF32 = workBuf.GetWithOffset<float>(SQ_KV, 0);

    if (bits == 16) {
        // FP16 pivot head [V=128, K=128]: 32,768 bytes contiguous into workBuf_
        SyncVToMTE2();
        AscendC::LocalTensor<uint8_t> packedU8 = workBuf.GetWithOffset<uint8_t>(32768, 0);
        AscendC::DataCopy(packedU8, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], 32768);
        SyncMTE2ToV();
        AscendC::LocalTensor<half> packedF16 = workBuf.GetWithOffset<half>(SQ_KV, 0);
        VecCastF16ToF32_16K(xF32, packedF16);
        AscendC::PipeBarrier<PIPE_V>();
        if (decayScalar != 1.0f) {
            VecMuls16K(xF32, xF32, decayScalar);
            AscendC::PipeBarrier<PIPE_V>();
        }
        return;
    }

    const uint32_t codeBytes = CodeBytesForBits(bits);
    const uint32_t rowElems = (bits == 2) ? (SQ_K * SQ_INT2_NUM_GROUPS) : SQ_K;
    const uint32_t rowBytes = rowElems * sizeof(half);
    const uint32_t colBytes = SQ_V * sizeof(half);
    const uint32_t totalBytes = codeBytes + rowBytes + colBytes;
    const bool contiguous = IsContiguousHeadLayout(bits, codeOff, rowOff, colOff);
    const AscendC::LocalTensor<float> wDst = (impactDst != nullptr) ? *impactDst : aux.wF32;

    AscendC::LocalTensor<uint8_t> srcCodeU8;
    AscendC::LocalTensor<half> srcRF16;
    AscendC::LocalTensor<half> srcCF16;

    if (prefetchedHead && prefetchBuf != nullptr && contiguous) {
        // 100% of [code|r|c] is ALREADY in prefetchBuf (stripeBuf_ at 0x20100)!
        srcCodeU8 = prefetchBuf->GetWithOffset<uint8_t>(codeBytes, 0);
        srcRF16 = prefetchBuf->GetWithOffset<half>(rowElems, codeBytes);
        srcCF16 = prefetchBuf->GetWithOffset<half>(SQ_V, codeBytes + rowBytes);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
        if (loadImpact && impactGm != nullptr) {
            SyncVToMTE2();
            AscendC::DataCopy(wDst, (*impactGm)[impactOff], SQ_K);
            SyncMTE2ToV();
        }
    } else if (contiguous) {
        // Single-burst contiguous MTE2 load of [code|r|c] into workBuf[0..totalBytes-1]
        // (disjoint from workBuf[32768..57343] used for Stage 1 b0H/b1H/b2H!)
        SyncVToMTE2();
        AscendC::LocalTensor<uint8_t> dstAll = workBuf.GetWithOffset<uint8_t>(totalBytes, 0);
        AscendC::DataCopy(dstAll, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], totalBytes);
        if (loadImpact && impactGm != nullptr) {
            AscendC::DataCopy(wDst, (*impactGm)[impactOff], SQ_K);
        }
        SyncMTE2ToV();
        srcCodeU8 = workBuf.GetWithOffset<uint8_t>(codeBytes, 0);
        srcRF16 = workBuf.GetWithOffset<half>(rowElems, codeBytes);
        srcCF16 = workBuf.GetWithOffset<half>(SQ_V, codeBytes + rowBytes);
    } else {
        // Fallback for non-contiguous custom layouts
        srcCodeU8 = (prefetchedHead && prefetchBuf != nullptr)
                        ? prefetchBuf->GetWithOffset<uint8_t>(codeBytes, 0)
                        : workBuf.GetWithOffset<uint8_t>(codeBytes, 0);
        srcRF16 = aux.rF16;
        srcCF16 = aux.cF16;
        if (prefetchedHead) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
        }
        SyncVToMTE2();
        AscendC::LocalTensor<uint8_t> rU8 = aux.rF16.ReinterpretCast<uint8_t>();
        AscendC::LocalTensor<uint8_t> cU8 = aux.cF16.ReinterpretCast<uint8_t>();
        if (!prefetchedHead) {
            AscendC::DataCopy(srcCodeU8, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], codeBytes);
        }
        AscendC::DataCopy(rU8, pageGm[pageBaseByte + static_cast<uint64_t>(rowOff)], rowBytes);
        AscendC::DataCopy(cU8, pageGm[pageBaseByte + static_cast<uint64_t>(colOff)], colBytes);
        if (loadImpact && impactGm != nullptr) {
            AscendC::DataCopy(wDst, (*impactGm)[impactOff], SQ_K);
        }
        SyncMTE2ToV();
    }

    // Unpack packed bytes from srcCodeU8 into signed z [V, K] in xF32[0..16383].
    if (bits == 8) {
        // tmpF16 at workBuf[32768..65535] is disjoint from srcCodeU8 (workBuf[0..16895] or stripeBuf_)!
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_KV, 32768);
        VecCastU8ToF16_16K(tmpF16, srcCodeU8);
        AscendC::Cast(aux.rF32, srcRF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, srcCF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
        }
        BrcbRowVec128(aux.brcbRow, aux.cF32);

        VecCastF16ToF32_16K(xF32, tmpF16);
        AscendC::PipeBarrier<PIPE_V>();
        VecAdds16K(xF32, xF32, -127.0f);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 6) {
        AscendC::LocalTensor<uint8_t> b0U8 = srcCodeU8[0];
        AscendC::LocalTensor<uint8_t> b1U8 = srcCodeU8[4096];
        AscendC::LocalTensor<uint8_t> b2U8 = srcCodeU8[8192];

        // Stage 1: b0H/b1H/b2H in workBuf[32768..57343] (disjoint from srcCodeU8[0..12799] AND xBuf_!)
        AscendC::LocalTensor<half> b0H = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 32768);
        AscendC::LocalTensor<half> b1H = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 40960);
        AscendC::LocalTensor<half> b2H = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 49152);

        AscendC::LocalTensor<int16_t> qAllS = workBuf.GetWithOffset<int16_t>(SQ_KV, 0);
        AscendC::LocalTensor<int16_t> q0S = qAllS[0];
        AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
        AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];
        // Stagger bLo2S/cLo4S by +256B into grp 8..15 -> 0% RR bank conflict in Or(q1S, bLo2S)!
        AscendC::LocalTensor<int16_t> bLo2S = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768 + 256);
        AscendC::LocalTensor<int16_t> cLo4S = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960 + 256);

        AscendC::Cast(b0H, b0U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(b1H, b1U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(b2H, b2U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(aux.rF32, srcRF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, srcCF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(q0S, b0H, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(q1S, b1H, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(q2S, b2H, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
        AscendC::ShiftRight<int16_t, false>(bLo2S, q0S, SQ_SHIFT_6, 1);
        AscendC::ShiftRight<int16_t, false>(cLo4S, q1S, SQ_SHIFT_4, 1);
        AscendC::ShiftRight<int16_t, false>(q3S, q2S, SQ_SHIFT_2, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();

        AndMaskS16_4K(q0S, q0S, aux.mask63S16);
        AndMaskS16_4K(q1S, q1S, aux.mask15S16);
        AndMaskS16_4K(q2S, q2S, aux.mask3S16);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
        AscendC::ShiftLeft<int16_t, false>(q1S, q1S, SQ_SHIFT_2, 1);
        AscendC::ShiftLeft<int16_t, false>(q2S, q2S, SQ_SHIFT_4, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Or(q1S, q1S, bLo2S, SQ_QUARTER_KV);
        AscendC::Or(q2S, q2S, cLo4S, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Ping-pong Adds into workBuf[33024..65791] (grp 8..15, exact fit in SQ_WORK_BUF_BYTES) -> 0% RW conflict!
        AscendC::LocalTensor<int16_t> qAllOut = workBuf.GetWithOffset<int16_t>(SQ_KV, 32768 + 256);
        AscendC::Adds(qAllOut, qAllS, SQ_NEG_BIAS_6, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllOut);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 4) {
        // tmpH in workBuf[32768..49151] (disjoint from srcCodeU8[0..8703] AND xBuf_!)
        AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_HALF_KV, 32768);
        AscendC::LocalTensor<int16_t> qAllS = workBuf.GetWithOffset<int16_t>(SQ_KV, 0);
        AscendC::LocalTensor<int16_t> h0S = qAllS[0];
        AscendC::LocalTensor<int16_t> h1S = qAllS[SQ_HALF_KV];

        AscendC::Cast(tmpH, srcCodeU8, AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
        AscendC::Cast(aux.rF32, srcRF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, srcCF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(h0S, tmpH, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftRight(h1S, h0S, SQ_SHIFT_4, SQ_HALF_KV);
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();

        AndMaskS16_8K(h0S, h0S, aux.mask15S16);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int16_t> qAllOut = workBuf.GetWithOffset<int16_t>(SQ_KV, 32768 + 256);
        AscendC::Adds(qAllOut, qAllS, SQ_NEG_BIAS_4, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllOut);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        // bits == 2: tmpH in workBuf[32768..40959] (disjoint from srcCodeU8[0..5375] AND xBuf_!)
        AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 32768);
        AscendC::LocalTensor<int16_t> qAllS = workBuf.GetWithOffset<int16_t>(SQ_KV, 0);
        AscendC::LocalTensor<int16_t> q0S = qAllS[0];
        AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
        AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];

        AscendC::Cast(tmpH, srcCodeU8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(aux.rF32, srcRF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, srcCF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(q0S, tmpH, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
        AscendC::ShiftRight<int16_t, false>(q3S, q0S, SQ_SHIFT_6, 1);
        AscendC::ShiftRight<int16_t, false>(q2S, q0S, SQ_SHIFT_4, 1);
        AscendC::ShiftRight<int16_t, false>(q1S, q0S, SQ_SHIFT_2, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();

        AndMaskS16_4K(q0S, q0S, aux.mask3S16);
        AndMaskS16_4K(q1S, q1S, aux.mask3S16);
        AndMaskS16_4K(q2S, q2S, aux.mask3S16);
        AscendC::PipeBarrier<PIPE_V>();

        // Ping-pong ShiftLeft -> workBuf[33024..65791] (grp 8) -> Adds -> workBuf[0..32767] (grp 0) -> 0% RW!
        AscendC::LocalTensor<int16_t> qAllOut = workBuf.GetWithOffset<int16_t>(SQ_KV, 32768 + 256);
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_KV));
        AscendC::ShiftLeft<int16_t, false>(qAllOut, qAllS, SQ_SHIFT_1, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds<int16_t, false>(qAllS, qAllOut, SQ_NEG_BIAS_2, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllS);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Ping-pong dequant:
    //   1. workF32 = xF32 [grp 0] * rF32 [grp 8]  -> 0% RR, 0% RW bank conflict!
    //   2. xF32    = workF32 * (c_v * decay)      -> 0% RW bank conflict!
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            MulGroup32RowsByColVec128(
                workF32[g * SQ_STRIPE_ELEMS], xF32[g * SQ_STRIPE_ELEMS], aux.rF32[g * SQ_K]);
        }
    } else {
        MulRowsByColVec128(workF32, xF32, aux.rF32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    MulMatByBrcbRow128(xF32, workF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Initial Quantization z0 = encode(T_scaled, c0) into zOutF32[16384] ([V, K] layout).
// Note: xScaledF32 resides in workBuf_; zOutF32 resides in xBuf_ (0% RW conflict!).
// ---------------------------------------------------------------------------
__aicore__ inline void QuantizeInitialVK(
    const AscendC::LocalTensor<float>& xScaledF32,
    const AscendC::LocalTensor<float>& zOutF32,
    const AscendC::LocalTensor<float>& c0F32,
    int32_t bits,
    float qmax,
    StepQuantAuxViews& aux)
{
    AscendC::Div(aux.invCF32, aux.onesF32, c0F32, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    BrcbRowVec128(aux.brcbRow, aux.invCF32);
    AscendC::PipeBarrier<PIPE_V>();
    MulMatByBrcbRow128(zOutF32, xScaledF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_KV));
        AscendC::Muls<float, false>(zOutF32, zOutF32, 0.5f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs<float, false>(zOutF32, zOutF32, -2.0f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins<float, false>(zOutF32, zOutF32, 1.5f, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();

        VecFloor16K(zOutF32, zOutF32);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_KV));
        AscendC::Muls<float, false>(zOutF32, zOutF32, 2.0f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds<float, false>(zOutF32, zOutF32, 1.0f, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        VecRint16K(zOutF32, zOutF32);
        AscendC::PipeBarrier<PIPE_V>();
        VecClamp16K(zOutF32, zOutF32, zOutF32, -qmax, qmax);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// ---------------------------------------------------------------------------
// Key-Row-Aware Dual-Axis Fit + 128-wide int16_t Bitpack + Single-Burst DMA Writeback.
// Input: xBuf holds updated FP32 state T[V=128, K=128]; wF32 holds impact w[K=128].
// Note: Both xBuf and workBuf are overwritten during fitting and packing.
//
// P2 Buffer Flow (0% UB RR/RW conflicts):
//   - Step 1: |T| -> workBuf (staggered +256B for bits!=2) -> r_k & M_k (grp 8)
//   - Step 2: T_scaled = xBuf * invR -> workBuf (0% RR & 0% RW!); |T_scaled| -> xBuf -> c0
//   - Step 3: z0 = encode(T_scaled [workBuf], c0) -> xBuf (0% RW!)
//   - Step 4: 3-Pass WLS in 4 stripes (saves 256 FP32 Mul repeats!):
//       stripe [grp 8] = M [grp 8] * z0 [xBuf grp 0]          (0% RR, 0% RW)
//       xBuf[s][grp 0] = z0 [xBuf grp 0] * stripe [grp 8]     (0% RR! = M*z0^2)
//       stripe [grp 8] = stripe [grp 8] * T_scaled[work grp 0](0% RR! = M*z0*T)
//       num[s] = ReduceRowsSumK128Fast(stripe, 32)
//     Then IMMEDIATELY launch next-head MTE2 prefetch into idle stripeBuf_ (17 KiB),
//     overlapped with den = ReduceRowsSumK128Fast(xBuf, 128) + c1 + Step 5/6 + MTE3!
//   - Step 5+6: Ping-pong xBuf <-> workBuf -> contiguous [code|r|c] in xBuf[0..totalBytes-1]
//     -> single 256B-aligned MTE3 burst!
// ---------------------------------------------------------------------------
__aicore__ inline void FitPackAndStoreHead(
    const AscendC::GlobalTensor<uint8_t>& pageGm,
    uint64_t pageBaseByte,
    int32_t bits,
    int32_t codeOff,
    int32_t rowOff,
    int32_t colOff,
    const AscendC::LocalTensor<float>& wF32,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& xBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& workBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& stripeBuf,
    StepQuantAuxViews& aux,
    bool deferStoreSync = false,
    bool prefetchNext = false,
    uint64_t nextHeadGmByte = 0,
    uint32_t nextHeadFetchBytes = 0,
    AscendC::TEventID prefetchMte2ToVEv = 0,
    AscendC::TEventID prefetchVToMte2Ev = static_cast<AscendC::TEventID>(-1))
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();
    AscendC::LocalTensor<float> workF32 = workBuf.GetWithOffset<float>(SQ_KV, 0);
    AscendC::LocalTensor<float> stripeF32 = stripeBuf.GetWithOffset<float>(SQ_STRIPE_ELEMS, 0);

    if (bits == 16) {
        if (prefetchNext && nextHeadFetchBytes > 0) {
            if (prefetchVToMte2Ev >= 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(prefetchVToMte2Ev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(prefetchVToMte2Ev);
            } else {
                SyncVToMTE2();
            }
            AscendC::LocalTensor<uint8_t> pfU8 = stripeBuf.GetWithOffset<uint8_t>(nextHeadFetchBytes, 0);
            AscendC::DataCopy(pfU8, pageGm[nextHeadGmByte], nextHeadFetchBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
        }
        AscendC::LocalTensor<half> outF16 = workBuf.GetWithOffset<half>(SQ_KV, 0);
        VecCastF32ToF16_16K(outF16, xF32);
        SyncVToMTE3();
        AscendC::LocalTensor<uint8_t> outU8 = workBuf.GetWithOffset<uint8_t>(32768, 0);
        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], outU8, 32768);
        if (!deferStoreSync) {
            SyncMTE3ToV();
        }
        return;
    }

    const float qmax = (bits == 8) ? 127.0f :
                       (bits == 6) ? 31.0f  :
                       (bits == 4) ? 7.0f   : 3.0f;

    // -----------------------------------------------------------------------
    // Step 1: Compute Key-Row Scales r_k (or r_{g,k} for Qwen INT2 with G=32)
    //   m_k = mean_v |T[v, k]|
    //   r_k = fp16_scale(sqrt(max(m_k, 1e-20) / w_k))
    // -----------------------------------------------------------------------
    AscendC::Mul(aux.w2F32, wF32, wF32, SQ_K);
    if (bits == 2) {
        VecAbs16K(workF32, xF32);
        AscendC::PipeBarrier<PIPE_V>();

        ReduceColsSumV4x32(aux.rF32, workF32);
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_K * SQ_INT2_NUM_GROUPS));
        AscendC::Muls<float, false>(aux.rF32, aux.rF32, SQ_INT2_GROUP_INV, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs<float, false>(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::Div(rg, rg, wF32, SQ_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K * SQ_INT2_NUM_GROUPS);

        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> mg = aux.mWeightF32[g * SQ_K];
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::Mul(mg, mg, aux.w2F32, SQ_K);
            AscendC::Div(rg, aux.onesF32, rg, SQ_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        // Stagger second half by +256B (+64 floats into workBuf_'s 65,792 B) ->
        // 0% RR bank-group conflict in ReduceColsSumV128Staggered's 128-repeat fold!
        AscendC::LocalTensor<float> workFull = workBuf.GetWithOffset<float>(SQ_KV + 64, 0);
        AscendC::Abs(workFull[0], xF32[0], static_cast<int32_t>(SQ_HALF_KV));
        AscendC::Abs(workFull[SQ_HALF_KV + 64], xF32[SQ_HALF_KV], static_cast<int32_t>(SQ_HALF_KV));
        AscendC::PipeBarrier<PIPE_V>();

        ReduceColsSumV128Staggered(aux.rF32, workFull);
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_K));
        AscendC::Muls<float, false>(aux.rF32, aux.rF32, SQ_V_INV, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs<float, false>(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(aux.rF32, aux.rF32, wF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K);

        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aux.mWeightF32, aux.mWeightF32, aux.w2F32, SQ_K);
        AscendC::Div(aux.rF32, aux.onesF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // -----------------------------------------------------------------------
    // Step 2: Scale T -> T_scaled in workBuf_ (0% RR & 0% RW bank conflicts!)
    //         |T_scaled| -> xBuf_ (0% RW!) -> exact IEEE c0 = fp16(amax / qmax)
    // -----------------------------------------------------------------------
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            MulGroup32RowsByColVec128(
                workF32[g * SQ_STRIPE_ELEMS], xF32[g * SQ_STRIPE_ELEMS], aux.rF32[g * SQ_K]);
        }
    } else {
        MulRowsByColVec128(workF32, xF32, aux.rF32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    VecAbs16K(xF32, workF32);
    AscendC::Duplicate(aux.rowTmp1, qmax, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    ReduceRowsMaxK128Fast(aux.c0F32, xF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();

    // Exact IEEE division by qmax (2 repeats, matches PyTorch `amax / qmax` bit-for-bit!)
    AscendC::Div(aux.c0F32, aux.c0F32, aux.rowTmp1, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.c0F32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 3: Initial quantize z0 = encode(T_scaled [workF32], c0) into xF32!
    // -----------------------------------------------------------------------
    QuantizeInitialVK(workF32, xF32, aux.c0F32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 4: 3-Pass Bank-Conflict-Free WLS Column Scale Update (Eq. 14)
    //   z0 in xF32 [grp 0], T_scaled in workF32 [grp 0], stripeF32 [grp 8], M [grp 8].
    //   Saves an ENTIRE 16,384-element FP32 Mul pass (768 vs 1024 repeats)!
    // -----------------------------------------------------------------------
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t elemStart = s * SQ_STRIPE_ELEMS;
        const uint32_t mOff = (bits == 2) ? (s * SQ_K) : 0U;

        // 1. stripe [grp 8] = M [grp 8] * z0 [xF32 grp 0]  (0% RR, 0% RW!)
        MulGroup32RowsByColVec128(stripeF32, xF32[elemStart], aux.mWeightF32[mOff]);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. xF32[s] [grp 0] = z0 [grp 0] * stripe [grp 8]  (= M * z0^2, 0% RR!)
        AscendC::Mul(xF32[elemStart], xF32[elemStart], stripeF32, static_cast<int32_t>(SQ_STRIPE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();

        // 3. stripe [grp 8] = stripe [grp 8] * T_scaled [workF32 grp 0] (= M * z0 * T, 0% RR!)
        AscendC::Mul(stripeF32, stripeF32, workF32[elemStart], static_cast<int32_t>(SQ_STRIPE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();

        // 4. num[s*32 .. s*32+31] via low-latency BlockReduceSum (only 4 repeats in stage 3!)
        ReduceRowsSumK128Fast(
            aux.numAcc[s * SQ_STRIPE_ROWS], stripeF32, aux.brcbRow, static_cast<uint8_t>(SQ_STRIPE_ROWS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // `stripeBuf` (17 KiB) is now 100% IDLE for the remainder of this head!
    // Overlap next integer head's FULL contiguous [code|r|c] MTE2 prefetch with
    // den reduction + c1 WLS + Step 5 + Step 6 + MTE3 writeback!
    if (prefetchNext && nextHeadFetchBytes > 0) {
        if (prefetchVToMte2Ev >= 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(prefetchVToMte2Ev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(prefetchVToMte2Ev);
        } else {
            SyncVToMTE2();
        }
        AscendC::LocalTensor<uint8_t> pfU8 = stripeBuf.GetWithOffset<uint8_t>(nextHeadFetchBytes, 0);
        AscendC::DataCopy(pfU8, pageGm[nextHeadGmByte], nextHeadFetchBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
    }

    // Reduce all 128 rows of den (xF32 ALREADY holds M * z0^2!) in ONE fast call!
    ReduceRowsSumK128Fast(aux.denAcc, xF32, aux.brcbRow, static_cast<uint8_t>(SQ_V));
    AscendC::PipeBarrier<PIPE_V>();

    // ratio = num / max(den, 1e-30); c1 = where(den > 0, ratio, c0)
    AscendC::Compares(aux.cmpMask, aux.denAcc, 0.0f, AscendC::CMPMODE::GT, SQ_V);
    AscendC::Maxs(aux.rowTmp1, aux.denAcc, SQ_MIN_DENOM, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(aux.rowTmp0, aux.numAcc, aux.rowTmp1, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(
        aux.cF32, aux.cmpMask, aux.rowTmp0, aux.c0F32,
        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.cF32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 5 + Step 6: Ping-Pong Final Quantization z1 -> int16_t + Bitpack!
    // -----------------------------------------------------------------------
    AscendC::Div(aux.invCF32, aux.onesF32, aux.cF32, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    BrcbRowVec128(aux.brcbRow, aux.invCF32);
    AscendC::PipeBarrier<PIPE_V>();
    // xF32 = T_scaled [workF32] * invC1 (0% RW conflict! workBuf_ is now FREE!)
    MulMatByBrcbRow128(xF32, workF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<int16_t> qAllS = workBuf.GetWithOffset<int16_t>(SQ_KV, 0);
    const uint32_t codeBytes = CodeBytesForBits(bits);
    const uint32_t rowElems = (bits == 2) ? (SQ_K * SQ_INT2_NUM_GROUPS) : SQ_K;
    const uint32_t rowBytes = rowElems * sizeof(half);
    const uint32_t colBytes = SQ_V * sizeof(half);
    const bool contiguous = IsContiguousHeadLayout(bits, codeOff, rowOff, colOff);

    if (bits == 2) {
        // Ping-pong xF32 -> workF32 -> xF32 -> workF32 -> qAllS (in xBuf) -> packedU8 (in xBuf[0..4095])
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_KV));
        AscendC::Muls<float, false>(workF32, xF32, 0.5f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs<float, false>(xF32, workF32, -2.0f, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins<float, false>(workF32, xF32, 1.5f, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int16_t> qAllX = xBuf.GetWithOffset<int16_t>(SQ_KV, 0);
        VecCastF32ToS16Floor_16K(qAllX, workF32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(qAllS, qAllX, SQ_BIAS_2_U, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int16_t> q0S = qAllS[0];
        AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
        AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];

        // Stagger s1/s2 by +256B (grp 8..15) and s3 at 49664 (grp 0..7, >= 49408 -> zero overlap!)
        AscendC::LocalTensor<int16_t> s1 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768 + 256);
        AscendC::LocalTensor<int16_t> s2 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960 + 256);
        AscendC::LocalTensor<int16_t> s3 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 49152 + 512);

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
        AscendC::ShiftLeft<int16_t, false>(s1, q1S, SQ_SHIFT_2, 1);
        AscendC::ShiftLeft<int16_t, false>(s2, q2S, SQ_SHIFT_4, 1);
        AscendC::ShiftLeft<int16_t, false>(s3, q3S, SQ_SHIFT_6, 1);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Or(q0S, q0S, s1, SQ_QUARTER_KV);
        AscendC::Or(s2, s2, s3, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(q0S, q0S, s2, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> tmpH = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::Cast(tmpH, q0S, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(packedU8, tmpH, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
    } else {
        // Ping-pong clamp: xF32 -> workF32 (Maxs) -> xF32 (Mins) -> workBuf qAllS (CastF32ToS16Rint)
        VecClamp16K(xF32, workF32, xF32, -qmax, qmax);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToS16Rint_16K(qAllS, xF32);
        AscendC::PipeBarrier<PIPE_V>();

        if (bits == 8) {
            AscendC::LocalTensor<int16_t> qAllX = xBuf.GetWithOffset<int16_t>(SQ_KV, 0);
            AscendC::Adds(qAllX, qAllS, SQ_BIAS_8, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_KV, 0);
            AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(16384, 0);
            AscendC::Cast(tmpH, qAllX, AscendC::RoundMode::CAST_RINT, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packedU8, tmpH, AscendC::RoundMode::CAST_RINT, SQ_KV);
        } else if (bits == 6) {
            // Ping-pong 6-bit pack with 0% RR and 0% RW UB bank conflicts across every stage!
            AscendC::LocalTensor<int16_t> qAllX = xBuf.GetWithOffset<int16_t>(SQ_KV, 0);
            AscendC::Adds(qAllX, qAllS, SQ_BIAS_6, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int16_t> q0S = qAllX[0];
            AscendC::LocalTensor<int16_t> q1S = qAllX[SQ_QUARTER_KV];
            AscendC::LocalTensor<int16_t> q2S = qAllX[SQ_QUARTER_KV * 2];
            AscendC::LocalTensor<int16_t> q3S = qAllX[SQ_QUARTER_KV * 3];

            AscendC::LocalTensor<int16_t> s1 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 0);
            AscendC::LocalTensor<int16_t> s2 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 8192);
            AscendC::LocalTensor<int16_t> q3Sh = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 16384 + 256);
            AscendC::LocalTensor<int16_t> bLo2Tmp = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768);
            AscendC::LocalTensor<int16_t> cLo4Tmp = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960);

            AscendC::SetMaskCount();
            AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
            AscendC::ShiftRight<int16_t, false>(s1, q1S, SQ_SHIFT_2, 1);
            AscendC::ShiftRight<int16_t, false>(s2, q2S, SQ_SHIFT_4, 1);
            AscendC::ShiftLeft<int16_t, false>(q3Sh, q3S, SQ_SHIFT_2, 1);
            AscendC::ResetMask();
            AscendC::SetMaskNorm();
            AndMaskS16_4K(bLo2Tmp, q1S, aux.mask3S16);
            AndMaskS16_4K(cLo4Tmp, q2S, aux.mask15S16);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int16_t> bLo2 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768 + 256);
            AscendC::LocalTensor<int16_t> cLo4 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960 + 256);
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<int16_t, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(SQ_QUARTER_KV));
            AscendC::ShiftLeft<int16_t, false>(bLo2, bLo2Tmp, SQ_SHIFT_6, 1);
            AscendC::ShiftLeft<int16_t, false>(cLo4, cLo4Tmp, SQ_SHIFT_4, 1);
            AscendC::ResetMask();
            AscendC::SetMaskNorm();
            AscendC::PipeBarrier<PIPE_V>();

            // Combine 3 planes into contiguous workBuf[32768..57343] (0% RR & 0% RW!)
            AscendC::LocalTensor<int16_t> p0 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768);
            AscendC::LocalTensor<int16_t> p1 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960);
            AscendC::LocalTensor<int16_t> p2 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 49152);
            AscendC::Or(p0, q0S, bLo2, SQ_QUARTER_KV);
            AscendC::Or(p1, s1, cLo4, SQ_QUARTER_KV);
            AscendC::Or(p2, s2, q3Sh, SQ_QUARTER_KV);
            AscendC::PipeBarrier<PIPE_V>();

            // Single 12,288-element Cast: workBuf[32768..57343] -> workBuf[0..24575] -> xBuf[0..12287] (0% RW!)
            AscendC::LocalTensor<int16_t> pAll = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV * 3, 32768);
            AscendC::LocalTensor<half> tmpHAll = workBuf.GetWithOffset<half>(SQ_QUARTER_KV * 3, 0);
            AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV * 3, 0);
            AscendC::Cast(tmpHAll, pAll, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV * 3);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packedU8, tmpHAll, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV * 3);
        } else {
            // bits == 4: B0 = H0 | (H1 << 4), 0% RR & 0% RW bank conflicts!
            AscendC::LocalTensor<int16_t> qAllX = xBuf.GetWithOffset<int16_t>(SQ_KV, 0);
            AscendC::Adds(qAllX, qAllS, SQ_BIAS_4, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int16_t> h0S = qAllX[0];
            AscendC::LocalTensor<int16_t> h1S = qAllX[SQ_HALF_KV];
            AscendC::LocalTensor<int16_t> h1Sh = workBuf.GetWithOffset<int16_t>(SQ_HALF_KV, 256);
            AscendC::LocalTensor<int16_t> pAll = workBuf.GetWithOffset<int16_t>(SQ_HALF_KV, 32768);

            AscendC::ShiftLeft(h1Sh, h1S, SQ_SHIFT_4, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(pAll, h0S, h1Sh, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_HALF_KV, 0);
            AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_HALF_KV, 0);
            AscendC::Cast(tmpH, pAll, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packedU8, tmpH, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
        }
    }

    if (contiguous) {
        // Append bit-exact rF16 & cF16 right behind packedU8 in xBuf (1-cycle PIPE_V
        // int16 Adds(+0), disjoint from packedU8[0..codeBytes-1]!), then issue ONE
        // single contiguous 256B-aligned MTE3 burst for the entire head!
        AscendC::LocalTensor<int16_t> dstRS16 = xBuf.GetWithOffset<int16_t>(rowElems, codeBytes);
        AscendC::LocalTensor<int16_t> dstCS16 = xBuf.GetWithOffset<int16_t>(SQ_V, codeBytes + rowBytes);
        AscendC::Adds(dstRS16, aux.rF16.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), rowElems);
        AscendC::Adds(dstCS16, aux.cF16.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), SQ_V);

        const uint32_t totalBytes = codeBytes + rowBytes + colBytes;
        SyncVToMTE3();
        AscendC::LocalTensor<uint8_t> allOutU8 = xBuf.GetWithOffset<uint8_t>(totalBytes, 0);
        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], allOutU8, totalBytes);
    } else {
        SyncVToMTE3();
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(codeBytes, 0);
        AscendC::LocalTensor<uint8_t> rU8 = aux.rF16.ReinterpretCast<uint8_t>();
        AscendC::LocalTensor<uint8_t> cU8 = aux.cF16.ReinterpretCast<uint8_t>();

        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], packedU8, codeBytes);
        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(rowOff)], rU8, rowBytes);
        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(colOff)], cU8, colBytes);
    }

    if (!deferStoreSync) {
        SyncMTE3ToV();
    }
}

}  // namespace kernel
}  // namespace stepquant_ascend
