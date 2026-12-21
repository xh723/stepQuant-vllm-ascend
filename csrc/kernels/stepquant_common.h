/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Shared Ascend C device primitives for STEPQuant on Atlas A2/A3 (dav_c220)
 * and Atlas A5 (dav_3510), targeting CANN 9.1.0.
 *
 * P1.5 Microarchitectural Architecture (V-major [V=128, K=128] state layout):
 *   1. [V, K] (K-contiguous) packed page & UB layout: places ALL FIVE key-axis
 *      reductions (kv_mem, readout, amax, WLS num, WLS den) on the contiguous
 *      inner K dimension. WLS num/den use 4-stage exact IEEE FP32 pairwise fold
 *      (128->64->32->16->8) + WholeReduceSum(8) to prevent multi-operand rounding
 *      drift under 100x outliers (e.g. INT8 WLS) while costing <0.5 us/head.
 *   2. Contiguous per-head page layout [code_h | r_h | c_h] (exact 256B multiples:
 *      5376/8704/12800/16896/32768 B, zero page overhead): enables 1-burst full-head
 *      MTE2 prefetch into `stripeBuf` (17 KiB) and 1-burst MTE3 writeback from `xBuf`!
 *   3. 128-wide int16_t bitwise flat-quarter unpack/pack (`ShiftRight`, `ShiftLeft`,
 *      `And`, `Or`, `Adds`, `Cast<int16_t, float>(CAST_RINT)`), with portable
 *      `CAST_RINT` for int16_t->half across Atlas A2/A3/A5.
 *   4. Branchless 16K `CAST_FLOOR` INT2 mid-rise quantization.
 *   5. Exact IEEE FP32 reciprocals (`Div(1, scale)`) and exact `Div(amax, qmax)`,
 *      zero unsigned->float device `static_cast` for CANN 9.1.0 compliance.
 */

#pragma once

#include "kernel_operator.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_K = 128;
constexpr uint32_t SQ_V = 128;
constexpr uint32_t SQ_KV = SQ_K * SQ_V;                        // 16384
constexpr uint32_t SQ_HALF_KV = SQ_KV / 2;                     // 8192 (128 FP32 repeats <= 255)
constexpr uint32_t SQ_QUARTER_KV = SQ_KV / 4;                  // 4096 (64 FP32 / 32 S16 repeats)
constexpr uint32_t SQ_STRIPE_ROWS = 32;                        // 32 V-rows x 128 K-cols = 4096 floats (16 KiB)
constexpr uint32_t SQ_STRIPE_ELEMS = SQ_STRIPE_ROWS * SQ_K;    // 4096
constexpr uint32_t SQ_STRIPE_BUF_BYTES = 17408;                // 17 KiB: holds 16 KiB FP32 stripe OR 16,896 B full INT8 [code|r|c]
constexpr uint32_t SQ_INT2_GROUP = 32;                         // Qwen INT2 value_group_size (32 V-rows/group)
constexpr uint32_t SQ_INT2_NUM_GROUPS = SQ_V / SQ_INT2_GROUP;  // 4
constexpr uint32_t SQ_MAX_MTP = 16;
constexpr uint32_t SQ_BATCH_HEAD_CAP = 64;                     // Head metadata & g/beta UB cache capacity

// Numerical constants matching STEPQuant/stepquant/quantization.py & fla l2norm exactly
constexpr float SQ_MIN_ROW_MEAN = 1.0e-20f;
constexpr float SQ_MIN_FP16_SCALE = 5.960464477539063e-8f;     // 2^-24
constexpr float SQ_MAX_FP16_SCALE = 65504.0f;
constexpr float SQ_MIN_DENOM = 1.0e-30f;
constexpr float SQ_L2NORM_EPS = 1.0e-6f;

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

__aicore__ inline void SyncMTE3ToMTE2()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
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
// Safe 16384-element vector helpers (2 x 8192 so FP32 repeatTime = 128 <= 255)
// ---------------------------------------------------------------------------
__aicore__ inline void VecAbs16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Abs(dst[0], src[0], SQ_HALF_KV);
    AscendC::Abs(dst[SQ_HALF_KV], src[SQ_HALF_KV], SQ_HALF_KV);
}

__aicore__ inline void VecMul16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src0,
    const AscendC::LocalTensor<float>& src1)
{
    AscendC::Mul(dst[0], src0[0], src1[0], SQ_HALF_KV);
    AscendC::Mul(dst[SQ_HALF_KV], src0[SQ_HALF_KV], src1[SQ_HALF_KV], SQ_HALF_KV);
}

__aicore__ inline void VecMuls16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Muls(dst[0], src[0], scalar, SQ_HALF_KV);
    AscendC::Muls(dst[SQ_HALF_KV], src[SQ_HALF_KV], scalar, SQ_HALF_KV);
}

__aicore__ inline void VecAdds16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Adds(dst[0], src[0], scalar, SQ_HALF_KV);
    AscendC::Adds(dst[SQ_HALF_KV], src[SQ_HALF_KV], scalar, SQ_HALF_KV);
}

__aicore__ inline void VecMaxs16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Maxs(dst[0], src[0], scalar, SQ_HALF_KV);
    AscendC::Maxs(dst[SQ_HALF_KV], src[SQ_HALF_KV], scalar, SQ_HALF_KV);
}

__aicore__ inline void VecMins16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    float scalar)
{
    AscendC::Mins(dst[0], src[0], scalar, SQ_HALF_KV);
    AscendC::Mins(dst[SQ_HALF_KV], src[SQ_HALF_KV], scalar, SQ_HALF_KV);
}

__aicore__ inline void VecRint16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
}

__aicore__ inline void VecFloor16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
}

__aicore__ inline void VecCastF16ToF32_16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<half>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
}

__aicore__ inline void VecCastF32ToF16_16K(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
}

__aicore__ inline void VecCastS16ToF32_16K(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<int16_t>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
}

__aicore__ inline void VecCastF32ToS16Rint_16K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
}

__aicore__ inline void VecCastF32ToS16Floor_16K(
    const AscendC::LocalTensor<int16_t>& dst,
    const AscendC::LocalTensor<float>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
}

__aicore__ inline void VecCastU8ToF16_16K(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<uint8_t>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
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
// 2 multi-repeat vector calls (mask=64, repeat=128, ZERO Brcb!).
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
    AscendC::Mul(dst[64], src[64], colVec[64], 64, static_cast<uint8_t>(SQ_V), p);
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
    AscendC::Mul(dstGroup[64], srcGroup[64], colVec[64], 64, static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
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
// dst[v, k] = src[v, k] * rowVec[v] in 2 vector instructions!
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
    AscendC::Mul(dst[64], src[64], brcbRow, 64, static_cast<uint8_t>(SQ_V), p);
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
    AscendC::MulAddDst(xMat[64], kVec128[64], brcbDeltaV, 64, static_cast<uint8_t>(SQ_V), p);
}

// FAST inner-axis K reduction (2 instructions, 1 barrier) for kv_mem and readout:
//   dst[v] = sum_{k=0..127} mat[v, k] for v in [0, rows).
__aicore__ inline void ReduceRowsSumK128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& mat,
    uint8_t rows)
{
    AscendC::BinaryRepeatParams foldP;
    foldP.dstBlkStride = 1;
    foldP.src0BlkStride = 1;
    foldP.src1BlkStride = 1;
    foldP.dstRepStride = 16;
    foldP.src0RepStride = 16;
    foldP.src1RepStride = 16;

    AscendC::Add(mat[64], mat[0], mat[64], 64, rows, foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(dst, mat[64], 64, rows, 1, 1, 16);
}

// HIGH-PRECISION inner-axis K reduction for WLS num/den under extreme 100x outliers:
//   4-step exact IEEE-754 pairwise vadd fold (128->64->32->16->8, all 32B-aligned)
//   + 8-element WholeReduceSum. Matches binary-tree IEEE summation cleanly.
__aicore__ inline void ReduceRowsSumK128Exact(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& mat,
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
    AscendC::Add(mat[0], mat[0], mat[32], 32, rows, foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[16], 16, rows, foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[8], 8, rows, foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(dst, mat[0], 8, rows, 1, 1, 16);
}

// FAST inner-axis K max reduction (2 instructions, 1 barrier!):
//   dst[v] = max_{k=0..127} mat[v, k] for v in [0, 128).
__aicore__ inline void ReduceRowsMaxK128(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& mat)
{
    AscendC::BinaryRepeatParams foldP;
    foldP.dstBlkStride = 1;
    foldP.src0BlkStride = 1;
    foldP.src1BlkStride = 1;
    foldP.dstRepStride = 16;
    foldP.src0RepStride = 16;
    foldP.src1RepStride = 16;

    AscendC::Max(mat[64], mat[0], mat[64], 64, static_cast<uint8_t>(SQ_V), foldP);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax(
        dst128, mat[64], 64, static_cast<uint8_t>(SQ_V), 1, 1, 16,
        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
}

// 7-step outer-axis V reduction (ONLY used once per head for r_k on bits 4/6/8!):
//   dst128[k] = sum_{v=0..127} mat[v, k] (destroys mat).
__aicore__ inline void ReduceColsSumV128(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& mat)
{
    AscendC::Add(mat[0], mat[0], mat[64 * SQ_K], 64 * SQ_K);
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
    AscendC::Maxs(valF32, valF32, SQ_MIN_FP16_SCALE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(valF32, valF32, SQ_MAX_FP16_SCALE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(valF16, valF32, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(valF32, valF16, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Compacted Aux workspace layout (16,896 B = 16.5 KiB, all 256B-aligned).
// Disjoint-lifetime aliases (verified):
//   - rF32 -> invRF32 (in-place after mWeightF32 is computed in Step 1)
//   - mWeightF32 [0..383] -> vF32 / deltaF32 / outF32 (DeltaUpdate only)
//   - numAcc -> w2F32 (Step 1 only) & cF32 (LoadAndDequant + Step 4/5 after num/den Div)
//   - rowTmp0 -> invCF32 (QuantizeInitialVK & Step 5 only)
// Keeps total Recurrent kernel UB at 177.5 KiB < 184 KiB with full UB caches!
// ---------------------------------------------------------------------------
struct StepQuantAuxViews {
    AscendC::LocalTensor<float> wF32;          // [128]      512 B (encode & H_v>12 fallback)
    AscendC::LocalTensor<float> w2F32;         // [128]      alias numAcc (Step 1 only)
    AscendC::LocalTensor<float> rF32;          // [512]     2048 B (r, then in-place 1/r)
    AscendC::LocalTensor<half> rF16;           // [512]     1024 B
    AscendC::LocalTensor<float> mWeightF32;    // [512]     2048 B (w_k^2 * r_{g,k}^2; Steps 1-4)
    AscendC::LocalTensor<float> cF32;          // [128]      alias numAcc (Load + Step 4/5 post-Div)
    AscendC::LocalTensor<float> c0F32;         // [128]      512 B
    AscendC::LocalTensor<half> cF16;           // [128]      256 B
    AscendC::LocalTensor<float> invCF32;       // [128]      alias rowTmp0 (QuantizeInitial + Step 5)
    AscendC::LocalTensor<float> onesF32;       // [128]      512 B (read-only 1.0f)
    AscendC::LocalTensor<float> brcbRow;       // [1024]    4096 B (128 x 8 Brcb scratch)
    AscendC::LocalTensor<float> numAcc;        // [128]      512 B
    AscendC::LocalTensor<float> denAcc;        // [128]      512 B
    AscendC::LocalTensor<float> rowTmp0;       // [128]      512 B
    AscendC::LocalTensor<float> rowTmp1;       // [128]      512 B
    AscendC::LocalTensor<uint8_t> cmpMask;     // [256]      256 B
    AscendC::LocalTensor<int16_t> mask63S16;   // [128]      256 B (read-only 0x3F)
    AscendC::LocalTensor<int16_t> mask15S16;   // [128]      256 B (read-only 0x0F)
    AscendC::LocalTensor<int16_t> mask3S16;    // [128]      256 B (read-only 0x03)
    AscendC::LocalTensor<float> qF32;          // [128]      512 B (persistent across GQA heads)
    AscendC::LocalTensor<float> kF32;          // [128]      512 B (persistent across GQA heads)
    AscendC::LocalTensor<float> vF32;          // [128]      alias mWeightF32[0..127]
    AscendC::LocalTensor<float> deltaF32;      // [128]      alias mWeightF32[128..255]
    AscendC::LocalTensor<float> outF32;        // [128]      alias mWeightF32[256..383]
    AscendC::LocalTensor<uint8_t> outIoStaging;// [256]      256 B (dedicated async attnOut MTE3)
    AscendC::LocalTensor<float> decayBatch;    // [64]       256 B
    AscendC::LocalTensor<float> betaBatch;     // [64]       256 B
    AscendC::LocalTensor<uint8_t> betaBatchIo; // [256]      256 B
    AscendC::LocalTensor<uint8_t> qIoStaging;  // [256]      256 B (fallback per-head Q DMA)
    AscendC::LocalTensor<uint8_t> kIoStaging;  // [256]      256 B (fallback per-head K DMA)
    AscendC::LocalTensor<uint8_t> vIoStaging;  // [256]      256 B (fallback per-head V DMA)
};

constexpr uint32_t SQ_AUX_BYTES = 16896;       // 16.5 KiB exact (every field 256B-aligned)

__aicore__ inline void BindAuxViews(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& auxBuf,
    StepQuantAuxViews& v)
{
    uint32_t off = 0;
    v.wF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 0
    v.rF32 = auxBuf.GetWithOffset<float>(512, off);          off += 2048;  // 512
    v.rF16 = auxBuf.GetWithOffset<half>(512, off);           off += 1024;  // 2560
    const uint32_t mWeightOff = off;
    v.mWeightF32 = auxBuf.GetWithOffset<float>(512, off);    off += 2048;  // 3584
    v.vF32 = auxBuf.GetWithOffset<float>(128, mWeightOff);
    v.deltaF32 = auxBuf.GetWithOffset<float>(128, mWeightOff + 512);
    v.outF32 = auxBuf.GetWithOffset<float>(128, mWeightOff + 1024);
    v.c0F32 = auxBuf.GetWithOffset<float>(128, off);         off += 512;   // 5632
    v.cF16 = auxBuf.GetWithOffset<half>(128, off);           off += 256;   // 6144
    v.onesF32 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 6400
    v.brcbRow = auxBuf.GetWithOffset<float>(1024, off);      off += 4096;  // 6912
    const uint32_t numAccOff = off;
    v.numAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;   // 11008
    v.w2F32 = auxBuf.GetWithOffset<float>(128, numAccOff);
    v.cF32 = auxBuf.GetWithOffset<float>(128, numAccOff);
    v.denAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;   // 11520
    const uint32_t rowTmp0Off = off;
    v.rowTmp0 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 12032
    v.invCF32 = auxBuf.GetWithOffset<float>(128, rowTmp0Off);
    v.rowTmp1 = auxBuf.GetWithOffset<float>(128, off);       off += 512;   // 12544
    v.cmpMask = auxBuf.GetWithOffset<uint8_t>(256, off);     off += 256;   // 13056
    v.mask63S16 = auxBuf.GetWithOffset<int16_t>(128, off);   off += 256;   // 13312
    v.mask15S16 = auxBuf.GetWithOffset<int16_t>(128, off);   off += 256;   // 13568
    v.mask3S16 = auxBuf.GetWithOffset<int16_t>(128, off);    off += 256;   // 13824
    v.qF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 14080
    v.kF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;   // 14592
    v.outIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);off += 256;   // 15104
    v.decayBatch = auxBuf.GetWithOffset<float>(64, off);     off += 256;   // 15360
    v.betaBatch = auxBuf.GetWithOffset<float>(64, off);      off += 256;   // 15616
    v.betaBatchIo = auxBuf.GetWithOffset<uint8_t>(256, off); off += 256;   // 15872
    v.qIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16128
    v.kIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16384
    v.vIoStaging = auxBuf.GetWithOffset<uint8_t>(256, off);  off += 256;   // 16640 -> 16896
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
// Fast path (contiguous per-head layout [code|r|c]):
//   - If `prefetchedHead == true`, ALL of [code|r|c] is ALREADY in `prefetchBuf`
//     (prefetched during the previous head's FitPack tail): ZERO MTE2 DataCopy!
//     Only waits on dedicated `prefetchMte2ToVEv`!
//   - Else issues ONE single contiguous MTE2 DataCopy of `totalBytes` into `workBuf`!
// Non-contiguous fallback: preserves 3-DMA compatibility for external layouts.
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
    bool prefetchedHead = false,
    AscendC::TBuf<AscendC::TPosition::VECCALC>* prefetchBuf = nullptr,
    AscendC::TEventID prefetchMte2ToVEv = 0)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();

    if (bits == 16) {
        // FP16 pivot head [V=128, K=128]: 32,768 bytes contiguous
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

    AscendC::LocalTensor<uint8_t> srcCodeU8;
    AscendC::LocalTensor<half> srcRF16;
    AscendC::LocalTensor<half> srcCF16;

    if (prefetchedHead && prefetchBuf != nullptr && contiguous) {
        // 100% of [code|r|c] was already prefetched into prefetchBuf!
        srcCodeU8 = prefetchBuf->GetWithOffset<uint8_t>(codeBytes, 0);
        srcRF16 = prefetchBuf->GetWithOffset<half>(rowElems, codeBytes);
        srcCF16 = prefetchBuf->GetWithOffset<half>(SQ_V, codeBytes + rowBytes);
        if (loadImpact && impactGm != nullptr) {
            AscendC::DataCopy(aux.wF32, (*impactGm)[impactOff], SQ_K);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
            SyncMTE2ToV();
        } else {
            // ZERO new MTE2 transactions issued -> only wait for prefetched head!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
        }
    } else if (contiguous) {
        // Single-burst contiguous MTE2 load of [code|r|c] into workBuf[0..totalBytes-1]
        AscendC::LocalTensor<uint8_t> dstAll = workBuf.GetWithOffset<uint8_t>(totalBytes, 0);
        AscendC::DataCopy(dstAll, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], totalBytes);
        if (loadImpact && impactGm != nullptr) {
            AscendC::DataCopy(aux.wF32, (*impactGm)[impactOff], SQ_K);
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
        AscendC::LocalTensor<uint8_t> rU8 = aux.rF16.ReinterpretCast<uint8_t>();
        AscendC::LocalTensor<uint8_t> cU8 = aux.cF16.ReinterpretCast<uint8_t>();
        if (!prefetchedHead) {
            AscendC::DataCopy(srcCodeU8, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], codeBytes);
        }
        AscendC::DataCopy(rU8, pageGm[pageBaseByte + static_cast<uint64_t>(rowOff)], rowBytes);
        AscendC::DataCopy(cU8, pageGm[pageBaseByte + static_cast<uint64_t>(colOff)], colBytes);
        if (loadImpact && impactGm != nullptr) {
            AscendC::DataCopy(aux.wF32, (*impactGm)[impactOff], SQ_K);
        }
        if (prefetchedHead) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
        }
        SyncMTE2ToV();
    }

    // Unpack packed bytes from srcCodeU8 into signed z [V, K] in xF32[0..16383].
    // Stage 1 always consumes srcCodeU8, srcRF16, srcCF16 BEFORE Stage 2 writes workBuf!
    if (bits == 8) {
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_KV, 32768);
        VecCastU8ToF16_16K(tmpF16, srcCodeU8);
        AscendC::Cast(aux.rF32, srcRF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, srcCF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastF16ToF32_16K(xF32, tmpF16);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();

        VecAdds16K(xF32, xF32, -127.0f);
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 6) {
        AscendC::LocalTensor<uint8_t> b0U8 = srcCodeU8[0];
        AscendC::LocalTensor<uint8_t> b1U8 = srcCodeU8[4096];
        AscendC::LocalTensor<uint8_t> b2U8 = srcCodeU8[8192];

        AscendC::LocalTensor<half> b0H = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<half> b1H = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<half> b2H = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);

        AscendC::LocalTensor<int16_t> qAllS = workBuf.GetWithOffset<int16_t>(SQ_KV, 0);
        AscendC::LocalTensor<int16_t> q0S = qAllS[0];
        AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
        AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];
        AscendC::LocalTensor<int16_t> bLo2S = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768);
        AscendC::LocalTensor<int16_t> cLo4S = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960);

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

        AscendC::ShiftRight(bLo2S, q0S, SQ_SHIFT_6, SQ_QUARTER_KV);
        AscendC::ShiftRight(cLo4S, q1S, SQ_SHIFT_4, SQ_QUARTER_KV);
        AscendC::ShiftRight(q3S, q2S, SQ_SHIFT_2, SQ_QUARTER_KV);
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();

        AndMaskS16_4K(q0S, q0S, aux.mask63S16);
        AndMaskS16_4K(q1S, q1S, aux.mask15S16);
        AndMaskS16_4K(q2S, q2S, aux.mask3S16);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftLeft(q1S, q1S, SQ_SHIFT_2, SQ_QUARTER_KV);
        AscendC::ShiftLeft(q2S, q2S, SQ_SHIFT_4, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Or(q1S, q1S, bLo2S, SQ_QUARTER_KV);
        AscendC::Or(q2S, q2S, cLo4S, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(qAllS, qAllS, SQ_NEG_BIAS_6, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllS);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 4) {
        AscendC::LocalTensor<half> tmpH = xBuf.GetWithOffset<half>(SQ_HALF_KV, 0);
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

        AscendC::Adds(qAllS, qAllS, SQ_NEG_BIAS_4, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllS);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        AscendC::LocalTensor<half> tmpH = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 0);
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

        AscendC::ShiftRight(q3S, q0S, SQ_SHIFT_6, SQ_QUARTER_KV);
        AscendC::ShiftRight(q2S, q0S, SQ_SHIFT_4, SQ_QUARTER_KV);
        AscendC::ShiftRight(q1S, q0S, SQ_SHIFT_2, SQ_QUARTER_KV);
        BrcbRowVec128(aux.brcbRow, aux.cF32);
        AscendC::PipeBarrier<PIPE_V>();

        AndMaskS16_4K(q0S, q0S, aux.mask3S16);
        AndMaskS16_4K(q1S, q1S, aux.mask3S16);
        AndMaskS16_4K(q2S, q2S, aux.mask3S16);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftLeft(qAllS, qAllS, SQ_SHIFT_1, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(qAllS, qAllS, SQ_NEG_BIAS_2, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastS16ToF32_16K(xF32, qAllS);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Apply key-axis row scales r_k (or r_{g,k} for INT2 contiguous 32-row V-groups)
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            MulGroup32RowsByColVec128(
                xF32[g * SQ_STRIPE_ELEMS], xF32[g * SQ_STRIPE_ELEMS], aux.rF32[g * SQ_K]);
        }
    } else {
        MulRowsByColVec128(xF32, xF32, aux.rF32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Apply value-axis col scales (c_v * decay) using aux.brcbRow already computed during unpack!
    MulMatByBrcbRow128(xF32, xF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Initial Quantization z0 = encode(T_scaled, c0) into zOutF32[16384] ([V, K] layout).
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
        VecMuls16K(zOutF32, zOutF32, 0.5f);
        AscendC::PipeBarrier<PIPE_V>();
        VecMaxs16K(zOutF32, zOutF32, -2.0f);
        AscendC::PipeBarrier<PIPE_V>();
        VecMins16K(zOutF32, zOutF32, 1.5f);
        AscendC::PipeBarrier<PIPE_V>();
        VecFloor16K(zOutF32, zOutF32);
        AscendC::PipeBarrier<PIPE_V>();
        VecMuls16K(zOutF32, zOutF32, 2.0f);
        AscendC::PipeBarrier<PIPE_V>();
        VecAdds16K(zOutF32, zOutF32, 1.0f);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        VecRint16K(zOutF32, zOutF32);
        AscendC::PipeBarrier<PIPE_V>();
        VecMaxs16K(zOutF32, zOutF32, -qmax);
        AscendC::PipeBarrier<PIPE_V>();
        VecMins16K(zOutF32, zOutF32, qmax);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// ---------------------------------------------------------------------------
// Key-Row-Aware Dual-Axis Fit + 128-wide int16_t Bitpack + Single-Burst DMA Writeback.
// Input: xBuf holds updated FP32 state T[V=128, K=128]; wF32 holds impact w[K=128]
//        (either directly from UB impactCache_ or aux.wF32).
// Note: xBuf is overwritten in-place during fitting and packing.
//
// When `prefetchNext == true`, immediately after WLS Pass A releases `stripeBuf`
// (17 KiB), issues an async single-burst MTE2 DataCopy of the next integer head's
// FULL contiguous [code|r|c] (<= 16,896 B) into `stripeBuf` tagged with the
// dedicated AllocEventID `prefetchMte2ToVEv`!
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
    AscendC::TEventID prefetchMte2ToVEv = 0)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();
    AscendC::LocalTensor<float> workF32 = workBuf.Get<float>();
    AscendC::LocalTensor<float> stripeF32 = stripeBuf.GetWithOffset<float>(SQ_STRIPE_ELEMS, 0);

    if (bits == 16) {
        if (prefetchNext && nextHeadFetchBytes > 0) {
            SyncVToMTE2();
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
            SyncMTE3ToMTE2();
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
    VecAbs16K(workF32, xF32);
    AscendC::Mul(aux.w2F32, wF32, wF32, SQ_K);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        ReduceColsSumV4x32(aux.rF32, workF32);
        AscendC::Muls(aux.rF32, aux.rF32, SQ_INT2_GROUP_INV, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::Div(rg, rg, wF32, SQ_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K * SQ_INT2_NUM_GROUPS);

        // Compute M_{g,k} = r_{g,k}^2 * w_k^2 FIRST, then overwrite aux.rF32 in-place with exact 1/r_{g,k}!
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
        ReduceColsSumV128(aux.rF32, workF32);
        AscendC::Muls(aux.rF32, aux.rF32, SQ_V_INV, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(aux.rF32, aux.rF32, wF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K);

        // Compute M_k = r_k^2 * w_k^2 FIRST, then overwrite aux.rF32 in-place with exact 1/r_k!
        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aux.mWeightF32, aux.mWeightF32, aux.w2F32, SQ_K);
        AscendC::Div(aux.rF32, aux.onesF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // -----------------------------------------------------------------------
    // Step 2: Scale T in-place -> T_scaled = T * invR (aux.rF32 now holds 1/r!)
    //         + exact IEEE c0 = fp16(amax_k(|T_scaled[v, k]|) / qmax)
    // -----------------------------------------------------------------------
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            MulGroup32RowsByColVec128(
                xF32[g * SQ_STRIPE_ELEMS], xF32[g * SQ_STRIPE_ELEMS], aux.rF32[g * SQ_K]);
        }
    } else {
        MulRowsByColVec128(xF32, xF32, aux.rF32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    VecAbs16K(workF32, xF32);
    AscendC::Duplicate(aux.rowTmp1, qmax, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    ReduceRowsMaxK128(aux.c0F32, workF32);
    AscendC::PipeBarrier<PIPE_V>();

    // Exact IEEE division by qmax (matches PyTorch `amax / qmax` bit-for-bit!)
    AscendC::Div(aux.c0F32, aux.c0F32, aux.rowTmp1, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.c0F32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 3: Initial quantize z0 = encode(T_scaled, c0) into workF32
    // -----------------------------------------------------------------------
    QuantizeInitialVK(xF32, workF32, aux.c0F32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 4: High-Precision Inner-Axis K WLS Column Scale Update (Eq. 14)
    //   num_v = sum_k M_{g,k} * z0[v, k] * T_scaled[v, k]
    //   den_v = sum_k M_{g,k} * z0[v, k]^2
    // -----------------------------------------------------------------------
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t elemStart = s * SQ_STRIPE_ELEMS;
        const uint32_t mOff = (bits == 2) ? (s * SQ_K) : 0U;

        AscendC::Mul(stripeF32, workF32[elemStart], xF32[elemStart], SQ_STRIPE_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        MulGroup32RowsByColVec128(stripeF32, stripeF32, aux.mWeightF32[mOff]);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRowsSumK128Exact(aux.numAcc[s * SQ_STRIPE_ROWS], stripeF32, static_cast<uint8_t>(SQ_STRIPE_ROWS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // `stripeBuf` (17 KiB) is now 100% IDLE for the remainder of this head!
    // Overlap next integer head's FULL contiguous [code|r|c] MTE2 prefetch with
    // Pass B + Step 5 + Step 6 + MTE3 writeback!
    if (prefetchNext && nextHeadFetchBytes > 0) {
        SyncVToMTE2();
        AscendC::LocalTensor<uint8_t> pfU8 = stripeBuf.GetWithOffset<uint8_t>(nextHeadFetchBytes, 0);
        AscendC::DataCopy(pfU8, pageGm[nextHeadGmByte], nextHeadFetchBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(prefetchMte2ToVEv);
    }

    // Pass B: den[128] in-place on all 16,384 elements of workF32
    VecMul16K(workF32, workF32, workF32);
    AscendC::PipeBarrier<PIPE_V>();
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            MulGroup32RowsByColVec128(
                workF32[g * SQ_STRIPE_ELEMS], workF32[g * SQ_STRIPE_ELEMS], aux.mWeightF32[g * SQ_K]);
        }
    } else {
        MulRowsByColVec128(workF32, workF32, aux.mWeightF32);
    }
    AscendC::PipeBarrier<PIPE_V>();
    ReduceRowsSumK128Exact(aux.denAcc, workF32, static_cast<uint8_t>(SQ_V));
    AscendC::PipeBarrier<PIPE_V>();

    // ratio = num / max(den, 1e-30); c1 = where(den > 0, ratio, c0)
    // Note: aux.cF32 aliases aux.numAcc, which is consumed by Div BEFORE Select writes aux.cF32!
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
    // Step 5 + Step 6: Fused Final Quantization z1 -> int16_t + 128-wide Bitpack!
    // -----------------------------------------------------------------------
    AscendC::Div(aux.invCF32, aux.onesF32, aux.cF32, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    BrcbRowVec128(aux.brcbRow, aux.invCF32);
    AscendC::PipeBarrier<PIPE_V>();
    MulMatByBrcbRow128(workF32, xF32, aux.brcbRow);
    AscendC::PipeBarrier<PIPE_V>();

    // xBuf is now free because T_scaled is no longer needed.
    AscendC::LocalTensor<int16_t> qAllS = xBuf.GetWithOffset<int16_t>(SQ_KV, 0);
    const uint32_t codeBytes = CodeBytesForBits(bits);
    const uint32_t rowElems = (bits == 2) ? (SQ_K * SQ_INT2_NUM_GROUPS) : SQ_K;
    const uint32_t rowBytes = rowElems * sizeof(half);
    const uint32_t colBytes = SQ_V * sizeof(half);
    const bool contiguous = IsContiguousHeadLayout(bits, codeOff, rowOff, colOff);

    if (bits == 2) {
        VecMuls16K(workF32, workF32, 0.5f);
        AscendC::PipeBarrier<PIPE_V>();
        VecMaxs16K(workF32, workF32, -2.0f);
        AscendC::PipeBarrier<PIPE_V>();
        VecMins16K(workF32, workF32, 1.5f);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToS16Floor_16K(qAllS, workF32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(qAllS, qAllS, SQ_BIAS_2_U, SQ_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int16_t> q0S = qAllS[0];
        AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
        AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];

        AscendC::LocalTensor<int16_t> s1 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<int16_t> s2 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<int16_t> s3 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 16384);

        AscendC::ShiftLeft(s1, q1S, SQ_SHIFT_2, SQ_QUARTER_KV);
        AscendC::ShiftLeft(s2, q2S, SQ_SHIFT_4, SQ_QUARTER_KV);
        AscendC::ShiftLeft(s3, q3S, SQ_SHIFT_6, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Or(q0S, q0S, s1, SQ_QUARTER_KV);
        AscendC::Or(s2, s2, s3, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(q0S, q0S, s2, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::Cast(tmpH, q0S, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(packedU8, tmpH, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
    } else {
        VecMaxs16K(workF32, workF32, -qmax);
        AscendC::PipeBarrier<PIPE_V>();
        VecMins16K(workF32, workF32, qmax);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToS16Rint_16K(qAllS, workF32);
        AscendC::PipeBarrier<PIPE_V>();

        if (bits == 8) {
            AscendC::Adds(qAllS, qAllS, SQ_BIAS_8, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_KV, 0);
            AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(16384, 0);
            AscendC::Cast(tmpH[0], qAllS[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
            AscendC::Cast(tmpH[SQ_HALF_KV], qAllS[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packedU8[0], tmpH[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
            AscendC::Cast(packedU8[SQ_HALF_KV], tmpH[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
        } else if (bits == 6) {
            AscendC::Adds(qAllS, qAllS, SQ_BIAS_6, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int16_t> q0S = qAllS[0];
            AscendC::LocalTensor<int16_t> q1S = qAllS[SQ_QUARTER_KV];
            AscendC::LocalTensor<int16_t> q2S = qAllS[SQ_QUARTER_KV * 2];
            AscendC::LocalTensor<int16_t> q3S = qAllS[SQ_QUARTER_KV * 3];

            AscendC::LocalTensor<int16_t> s1 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 32768);
            AscendC::LocalTensor<int16_t> s2 = xBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 40960);
            AscendC::LocalTensor<int16_t> bLo2 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 0);
            AscendC::LocalTensor<int16_t> cLo4 = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 8192);
            AscendC::LocalTensor<int16_t> q3Sh = workBuf.GetWithOffset<int16_t>(SQ_QUARTER_KV, 16384);

            AscendC::ShiftRight(s1, q1S, SQ_SHIFT_2, SQ_QUARTER_KV);
            AscendC::ShiftRight(s2, q2S, SQ_SHIFT_4, SQ_QUARTER_KV);
            AndMaskS16_4K(bLo2, q1S, aux.mask3S16);
            AndMaskS16_4K(cLo4, q2S, aux.mask15S16);
            AscendC::ShiftLeft(q3Sh, q3S, SQ_SHIFT_2, SQ_QUARTER_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::ShiftLeft(bLo2, bLo2, SQ_SHIFT_6, SQ_QUARTER_KV);
            AscendC::ShiftLeft(cLo4, cLo4, SQ_SHIFT_4, SQ_QUARTER_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Or(q0S, q0S, bLo2, SQ_QUARTER_KV);
            AscendC::Or(s1, s1, cLo4, SQ_QUARTER_KV);
            AscendC::Or(s2, s2, q3Sh, SQ_QUARTER_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> tmpH0 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 0);
            AscendC::LocalTensor<half> tmpH1 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 8192);
            AscendC::LocalTensor<half> tmpH2 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
            AscendC::Cast(tmpH0, q0S, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
            AscendC::Cast(tmpH1, s1, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
            AscendC::Cast(tmpH2, s2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<uint8_t> b0U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
            AscendC::LocalTensor<uint8_t> b1U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 4096);
            AscendC::LocalTensor<uint8_t> b2U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 8192);
            AscendC::Cast(b0U8, tmpH0, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
            AscendC::Cast(b1U8, tmpH1, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
            AscendC::Cast(b2U8, tmpH2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        } else {
            AscendC::Adds(qAllS, qAllS, SQ_BIAS_4, SQ_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int16_t> h0S = qAllS[0];
            AscendC::LocalTensor<int16_t> h1S = qAllS[SQ_HALF_KV];
            AscendC::LocalTensor<int16_t> h1Sh = workBuf.GetWithOffset<int16_t>(SQ_HALF_KV, 0);

            AscendC::ShiftLeft(h1Sh, h1S, SQ_SHIFT_4, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(h0S, h0S, h1Sh, SQ_HALF_KV);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> tmpH = workBuf.GetWithOffset<half>(SQ_HALF_KV, 0);
            AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_HALF_KV, 0);
            AscendC::Cast(tmpH, h0S, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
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
        SyncMTE3ToMTE2();
    }
}

}  // namespace kernel
}  // namespace stepquant_ascend
