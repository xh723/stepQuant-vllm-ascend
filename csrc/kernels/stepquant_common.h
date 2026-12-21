/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Shared Ascend C device primitives for STEPQuant on Atlas A2/A3 (dav_c220)
 * and Atlas A5 (dav_3510), targeting CANN 9.1.0.
 *
 * Key microarchitectural optimizations (P0-1):
 *   1. Entire 128x128 FP32 state matrix (64 KiB) stays resident in on-chip UB
 *      (total UB = 168 KiB < 184 KiB on A2/A3, < 248 KiB on A5).
 *   2. Zero 128-iteration scalar loops: uses hardware `Brcb` (4 KiB row broadcast)
 *      + 2-instruction multi-repeat `Mul` (`src1BlkStride=0, src1RepStride=1`)
 *      and `MulAddDst` for row scaling, dequantization, matrix-vector products,
 *      rank-1 outer-product updates, and WLS column fitting.
 *   3. Zero 16K-element vector `Div`: computes exact IEEE FP32 reciprocals on
 *      128-element scale vectors (`Div(1, scale, 128)`) and multiplies via
 *      multi-repeat `Mul` (matching STEPQuant/stepquant/kernels/fit.py).
 *   4. 7-step / 5-step binary tree reductions replace 4-way scalar loops and
 *      eliminate >450 redundant `PipeBarrier<PIPE_V>()` stalls per head.
 *   5. Pipelined 6-bit flat-quarter unpack/pack cuts barriers from ~40 to 13.
 */

#pragma once

#include "kernel_operator.h"

namespace stepquant_ascend {
namespace kernel {

constexpr uint32_t SQ_K = 128;
constexpr uint32_t SQ_V = 128;
constexpr uint32_t SQ_KV = SQ_K * SQ_V;            // 16384
constexpr uint32_t SQ_HALF_KV = SQ_KV / 2;         // 8192 (128 FP32 repeats <= 255)
constexpr uint32_t SQ_QUARTER_KV = SQ_KV / 4;      // 4096 (64 FP32 repeats <= 255)
constexpr uint32_t SQ_STRIPE_ROWS = 32;            // 32 rows x 128 cols = 4096 floats (16 KiB)
constexpr uint32_t SQ_STRIPE_ELEMS = SQ_STRIPE_ROWS * SQ_V;  // 4096
constexpr uint32_t SQ_INT2_GROUP = 32;             // Qwen INT2 value_group_size
constexpr uint32_t SQ_INT2_NUM_GROUPS = SQ_V / SQ_INT2_GROUP;  // 4
constexpr uint32_t SQ_SEL_CHUNK = 512;             // 2 KiB chunk for INT2 Select
constexpr uint32_t SQ_MAX_MTP = 16;
constexpr uint32_t SQ_BATCH_HEAD_CAP = 64;         // Fast batched g/beta path up to 64 local V-heads

// Numerical constants matching STEPQuant/stepquant/quantization.py exactly
constexpr float SQ_MIN_ROW_MEAN = 1.0e-20f;
constexpr float SQ_MIN_FP16_SCALE = 5.960464477539063e-8f;  // 2^-24
constexpr float SQ_MAX_FP16_SCALE = 65504.0f;
constexpr float SQ_MIN_DENOM = 1.0e-30f;

// Precomputed reciprocals at namespace scope (CANN 9.1.0 forbids unsigned->float
// static_cast inside __aicore__ device functions)
constexpr float SQ_INT2_GROUP_INV = 1.0f / 32.0f;
constexpr float SQ_V_INV = 1.0f / 128.0f;
constexpr float SQ_INV_QMAX_8 = 1.0f / 127.0f;
constexpr float SQ_INV_QMAX_6 = 1.0f / 31.0f;
constexpr float SQ_INV_QMAX_4 = 1.0f / 7.0f;
constexpr float SQ_INV_QMAX_2 = 1.0f / 3.0f;

// ---------------------------------------------------------------------------
// Cross-pipe synchronization helpers
// ---------------------------------------------------------------------------
__aicore__ inline void SyncMTE2ToV()
{
    AscendC::TEventID ev = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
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

// ---------------------------------------------------------------------------
// Safe 16384-element vector helpers (2 x 8192 so repeatTime <= 128 <= 255)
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

__aicore__ inline void VecCastU8ToF16_16K(
    const AscendC::LocalTensor<half>& dst,
    const AscendC::LocalTensor<uint8_t>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
}

__aicore__ inline void VecCastF16ToU8_16K(
    const AscendC::LocalTensor<uint8_t>& dst,
    const AscendC::LocalTensor<half>& src)
{
    AscendC::Cast(dst[0], src[0], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
    AscendC::Cast(dst[SQ_HALF_KV], src[SQ_HALF_KV], AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
}

// ---------------------------------------------------------------------------
// Hardware-vectorized 2D matrix broadcast & reduction primitives (zero scalar loops)
// ---------------------------------------------------------------------------

// Multiply all 128 rows of src[128, 128] elementwise by colVec[128] into dst[128, 128].
// 2 single-instruction multi-repeat vector calls (mask=64, repeat=128).
__aicore__ inline void MulRowsByColVec128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& colVec)
{
    AscendC::BinaryRepeatParams repParams;
    repParams.dstBlkStride = 1;
    repParams.src0BlkStride = 1;
    repParams.src1BlkStride = 1;
    repParams.dstRepStride = 16;   // 128 floats = 512 B = 16 x 32B blocks
    repParams.src0RepStride = 16;
    repParams.src1RepStride = 0;   // Broadcast colVec across all 128 rows

    AscendC::Mul(dst[0], src[0], colVec[0], 64, static_cast<uint8_t>(SQ_K), repParams);
    AscendC::Mul(dst[64], src[64], colVec[64], 64, static_cast<uint8_t>(SQ_K), repParams);
}

// Expand vec[128] -> brcbDst[128 x 8] (each element replicated across one 32B block).
__aicore__ inline void BrcbRowVec128(
    const AscendC::LocalTensor<float>& brcbDst,
    const AscendC::LocalTensor<float>& vec128)
{
    AscendC::BrcbRepeatParams brcbParams(1, 8);  // dstBlkStride=1, dstRepStride=8 blocks
    AscendC::Brcb(brcbDst, vec128, 16, brcbParams);  // 16 x 8 = 128 floats
}

// Expand vec[32] -> brcbDst[32 x 8] (256 floats = 1 KiB).
__aicore__ inline void BrcbRowVec32(
    const AscendC::LocalTensor<float>& brcbDst,
    const AscendC::LocalTensor<float>& vec32)
{
    AscendC::BrcbRepeatParams brcbParams(1, 8);
    AscendC::Brcb(brcbDst, vec32, 4, brcbParams);  // 4 x 8 = 32 floats
}

// Multiply all 128 rows of src[128, 128] by per-row scalar brcbRow[128 x 8] into dst[128, 128].
// dst[i, j] = src[i, j] * rowVec[i] in 2 vector instructions!
__aicore__ inline void MulMatByBrcbRow128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& brcbRow)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;   // Broadcast single 32B block across all 8 blocks in a 64-float repeat
    p.dstRepStride = 16;   // Next row (+128 floats)
    p.src0RepStride = 16;
    p.src1RepStride = 1;   // Next row's broadcasted 32B block (+8 floats)

    AscendC::Mul(dst[0], src[0], brcbRow, 64, static_cast<uint8_t>(SQ_K), p);
    AscendC::Mul(dst[64], src[64], brcbRow, 64, static_cast<uint8_t>(SQ_K), p);
}

// Multiply 32-column group (offset g*32) across all 128 rows by brcbRow[128 x 8].
// Used for Qwen INT2 value_group_size=32 row scaling (1 instruction per group!).
__aicore__ inline void MulMatGroup32ByBrcb128(
    const AscendC::LocalTensor<float>& dstColOff,
    const AscendC::LocalTensor<float>& srcColOff,
    const AscendC::LocalTensor<float>& brcbRow)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;
    p.dstRepStride = 16;
    p.src0RepStride = 16;
    p.src1RepStride = 1;

    AscendC::Mul(dstColOff, srcColOff, brcbRow, SQ_INT2_GROUP, static_cast<uint8_t>(SQ_K), p);
}

// Multiply 32-row stripe [32, 128] by brcbRow[32 x 8] (2 instructions).
__aicore__ inline void MulStripeByBrcbRow32(
    const AscendC::LocalTensor<float>& dstStripe,
    const AscendC::LocalTensor<float>& srcStripe,
    const AscendC::LocalTensor<float>& brcbRow32)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;
    p.dstRepStride = 16;
    p.src0RepStride = 16;
    p.src1RepStride = 1;

    AscendC::Mul(dstStripe[0], srcStripe[0], brcbRow32, 64, static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
    AscendC::Mul(dstStripe[64], srcStripe[64], brcbRow32, 64, static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
}

// Multiply 32-column group inside 32-row stripe by brcbRow[32 x 8] (1 instruction).
__aicore__ inline void MulStripeGroup32ByBrcb32(
    const AscendC::LocalTensor<float>& dstColOff,
    const AscendC::LocalTensor<float>& srcColOff,
    const AscendC::LocalTensor<float>& brcbRow32)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;
    p.dstRepStride = 16;
    p.src0RepStride = 16;
    p.src1RepStride = 1;

    AscendC::Mul(dstColOff, srcColOff, brcbRow32, SQ_INT2_GROUP, static_cast<uint8_t>(SQ_STRIPE_ROWS), p);
}

// Rank-1 outer product accumulation: xMat[i, j] += delta128[j] * rowVec[i] in 2 instructions!
__aicore__ inline void Rank1AddOuter128(
    const AscendC::LocalTensor<float>& xMat,
    const AscendC::LocalTensor<float>& delta128,
    const AscendC::LocalTensor<float>& brcbRow)
{
    AscendC::BinaryRepeatParams p;
    p.dstBlkStride = 1;
    p.src0BlkStride = 1;
    p.src1BlkStride = 0;
    p.dstRepStride = 16;   // Next row of X
    p.src0RepStride = 0;   // Broadcast delta[0..63] / [64..127] across all 128 rows
    p.src1RepStride = 1;   // Next row's k[i] block

    AscendC::MulAddDst(xMat[0], delta128[0], brcbRow, 64, static_cast<uint8_t>(SQ_K), p);
    AscendC::MulAddDst(xMat[64], delta128[64], brcbRow, 64, static_cast<uint8_t>(SQ_K), p);
}

// 7-step binary tree column reduction: dst128[j] = sum_{i=0..127} mat[i, j] (destroys mat).
__aicore__ inline void ReduceColsSum128(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& mat)
{
    AscendC::Add(mat[0], mat[0], mat[64 * SQ_V], 64 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[32 * SQ_V], 32 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[16 * SQ_V], 16 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[8 * SQ_V], 8 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[4 * SQ_V], 4 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(mat[0], mat[0], mat[2 * SQ_V], 2 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(dst128, mat[0], mat[1 * SQ_V], SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
}

// 5-step binary tree column reduction over a 32-row stripe: dst128[j] = sum_{i=0..31} stripe[i, j].
__aicore__ inline void ReduceColsSum32(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& stripe)
{
    AscendC::Add(stripe[0], stripe[0], stripe[16 * SQ_V], 16 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(stripe[0], stripe[0], stripe[8 * SQ_V], 8 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(stripe[0], stripe[0], stripe[4 * SQ_V], 4 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(stripe[0], stripe[0], stripe[2 * SQ_V], 2 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(dst128, stripe[0], stripe[1 * SQ_V], SQ_V);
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
// Aux workspace layout (fits inside 24 KiB TBuf, all 256B-aligned)
// Total UB across kernel: xBuf(64K) + workBuf(64K) + stripeBuf(16K) + auxBuf(24K) = 168 KiB < 184 KiB
// ---------------------------------------------------------------------------
struct StepQuantAuxViews {
    AscendC::LocalTensor<float> wF32;         // [128]      512 B
    AscendC::LocalTensor<float> w2F32;        // [128]      512 B
    AscendC::LocalTensor<float> rF32;         // [512]     2048 B (128 or 4x128 for INT2)
    AscendC::LocalTensor<half> rF16;          // [512]     1024 B
    AscendC::LocalTensor<float> invRF32;      // [512]     2048 B (exact IEEE 1/r)
    AscendC::LocalTensor<float> mWeightF32;   // [512]     2048 B (w_i^2 * r_{i,g}^2)
    AscendC::LocalTensor<float> cF32;         // [128]      512 B
    AscendC::LocalTensor<float> c0F32;        // [128]      512 B
    AscendC::LocalTensor<half> cF16;          // [128]      256 B
    AscendC::LocalTensor<float> invCF32;      // [128]      512 B (exact IEEE 1/c)
    AscendC::LocalTensor<float> onesF32;      // [512]     2048 B (1.0f for Div(1,x) & INT2 Select)
    AscendC::LocalTensor<float> threesF32;    // [512]     2048 B (3.0f for INT2 Select)
    AscendC::LocalTensor<float> brcbRow;      // [1024]    4096 B (128 x 8 Brcb scratch)
    AscendC::LocalTensor<float> numAcc;       // [128]      512 B
    AscendC::LocalTensor<float> denAcc;       // [128]      512 B
    AscendC::LocalTensor<float> rowTmp0;      // [128]      512 B
    AscendC::LocalTensor<float> rowTmp1;      // [128]      512 B
    AscendC::LocalTensor<uint8_t> cmpMask;    // [256]      256 B (covers >= 512 floats)
    AscendC::LocalTensor<float> qF32;         // [128]      512 B
    AscendC::LocalTensor<float> kF32;         // [128]      512 B
    AscendC::LocalTensor<float> vF32;         // [128]      512 B
    AscendC::LocalTensor<float> deltaF32;     // [128]      512 B
    AscendC::LocalTensor<float> outF32;       // [128]      512 B
    AscendC::LocalTensor<uint8_t> ioStaging;  // [512]      512 B (BF16/FP16 q,k,v,out DMA)
    AscendC::LocalTensor<float> decayBatch;   // [64]       256 B (batched exp(g) per token)
    AscendC::LocalTensor<float> betaBatch;    // [64]       256 B (batched beta FP32 per token)
    AscendC::LocalTensor<uint8_t> betaBatchIo;// [256]      256 B (batched beta raw DMA staging)
};

constexpr uint32_t SQ_AUX_BYTES = 24576;  // 24 KiB (actual used: 24,320 B)

__aicore__ inline void BindAuxViews(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& auxBuf,
    StepQuantAuxViews& v)
{
    uint32_t off = 0;
    v.wF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.w2F32 = auxBuf.GetWithOffset<float>(128, off);         off += 512;
    v.rF32 = auxBuf.GetWithOffset<float>(512, off);          off += 2048;
    v.rF16 = auxBuf.GetWithOffset<half>(512, off);           off += 1024;
    v.invRF32 = auxBuf.GetWithOffset<float>(512, off);       off += 2048;
    v.mWeightF32 = auxBuf.GetWithOffset<float>(512, off);    off += 2048;
    v.cF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.c0F32 = auxBuf.GetWithOffset<float>(128, off);         off += 512;
    v.cF16 = auxBuf.GetWithOffset<half>(128, off);           off += 256;
    v.invCF32 = auxBuf.GetWithOffset<float>(128, off);       off += 512;
    v.onesF32 = auxBuf.GetWithOffset<float>(512, off);       off += 2048;
    v.threesF32 = auxBuf.GetWithOffset<float>(512, off);     off += 2048;
    v.brcbRow = auxBuf.GetWithOffset<float>(1024, off);      off += 4096;
    v.numAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;
    v.denAcc = auxBuf.GetWithOffset<float>(128, off);        off += 512;
    v.rowTmp0 = auxBuf.GetWithOffset<float>(128, off);       off += 512;
    v.rowTmp1 = auxBuf.GetWithOffset<float>(128, off);       off += 512;
    v.cmpMask = auxBuf.GetWithOffset<uint8_t>(256, off);     off += 256;
    v.qF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.kF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.vF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.deltaF32 = auxBuf.GetWithOffset<float>(128, off);      off += 512;
    v.outF32 = auxBuf.GetWithOffset<float>(128, off);        off += 512;
    v.ioStaging = auxBuf.GetWithOffset<uint8_t>(512, off);   off += 512;
    v.decayBatch = auxBuf.GetWithOffset<float>(64, off);     off += 256;
    v.betaBatch = auxBuf.GetWithOffset<float>(64, off);      off += 256;
    v.betaBatchIo = auxBuf.GetWithOffset<uint8_t>(256, off); off += 256;
}

// ---------------------------------------------------------------------------
// Load & Unpack one head [128, 128] from GM packed page into xF32 [16384].
// Applies row scales r_old (via Brcb + 2-op Mul) and column scales (c_old * decayScalar).
// Optionally piggybacks loading impact w[128] in the same MTE2 burst when loadImpact==true.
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
    uint64_t impactOff = 0)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();

    if (bits == 16) {
        // FP16 pivot head: 32,768 bytes contiguous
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

    // Integer head: single MTE2 burst for packed codes + row scales + col scales (+ optional impact)
    const uint32_t codeBytes = (bits == 8) ? 16384 :
                               (bits == 6) ? 12288 :
                               (bits == 4) ? 8192  : 4096;
    const uint32_t rowElems = (bits == 2) ? (SQ_K * SQ_INT2_NUM_GROUPS) : SQ_K;
    const uint32_t rowBytes = rowElems * sizeof(half);
    const uint32_t colBytes = SQ_V * sizeof(half);

    AscendC::LocalTensor<uint8_t> packedU8 = workBuf.GetWithOffset<uint8_t>(codeBytes, 0);
    AscendC::LocalTensor<uint8_t> rU8 = aux.rF16.ReinterpretCast<uint8_t>();
    AscendC::LocalTensor<uint8_t> cU8 = aux.cF16.ReinterpretCast<uint8_t>();

    AscendC::DataCopy(packedU8, pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], codeBytes);
    AscendC::DataCopy(rU8, pageGm[pageBaseByte + static_cast<uint64_t>(rowOff)], rowBytes);
    AscendC::DataCopy(cU8, pageGm[pageBaseByte + static_cast<uint64_t>(colOff)], colBytes);
    if (loadImpact && impactGm != nullptr) {
        AscendC::DataCopy(aux.wF32, (*impactGm)[impactOff], SQ_K);
    }
    SyncMTE2ToV();

    // Unpack packed bytes in workBuf[0..codeBytes-1] into signed z in xF32[0..16383],
    // overlapping scale Cast(FP16->FP32) with final unpack ops to minimize barriers.
    if (bits == 8) {
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_KV, 32768);
        VecCastU8ToF16_16K(tmpF16, packedU8);
        AscendC::Cast(aux.rF32, aux.rF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, aux.cF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF16ToF32_16K(xF32, tmpF16);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        BrcbRowVec128(aux.brcbRow, aux.rF32);
        AscendC::PipeBarrier<PIPE_V>();
        VecAdds16K(xF32, xF32, -127.0f);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 6) {
        // Pipelined 3-plane 6-bit flat-quarter unpacking (7 barriers instead of 21!)
        AscendC::LocalTensor<uint8_t> b0U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<uint8_t> b1U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 4096);
        AscendC::LocalTensor<uint8_t> b2U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<half> tmpF16_0 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<half> tmpF16_1 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 24576);
        AscendC::LocalTensor<half> tmpF16_2 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 32768);

        AscendC::LocalTensor<float> q0 = xF32[0];
        AscendC::LocalTensor<float> q1 = xF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = xF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = xF32[SQ_QUARTER_KV * 3];

        // Stage 1: U8 -> FP16 for all 3 planes + scale casts
        AscendC::Cast(tmpF16_0, b0U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(tmpF16_1, b1U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(tmpF16_2, b2U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(aux.rF32, aux.rF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, aux.cF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();

        // Stage 2: FP16 -> FP32 for all 3 planes + fold decay + Brcb(r)
        AscendC::Cast(q0, tmpF16_0, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(q1, tmpF16_1, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(q2, tmpF16_2, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        BrcbRowVec128(aux.brcbRow, aux.rF32);
        AscendC::PipeBarrier<PIPE_V>();

        // Stage 3: Right-shift via power-of-2 Muls (reuse workBuf[16384..49151] now that tmpF16 is consumed)
        AscendC::LocalTensor<float> bLo2F = workBuf.GetWithOffset<float>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<float> cLo4F = workBuf.GetWithOffset<float>(SQ_QUARTER_KV, 32768);
        AscendC::Muls(bLo2F, q0, 0.015625f, SQ_QUARTER_KV);  // 2^-6
        AscendC::Muls(cLo4F, q1, 0.0625f, SQ_QUARTER_KV);    // 2^-4
        AscendC::Muls(q3, q2, 0.25f, SQ_QUARTER_KV);         // 2^-2
        AscendC::PipeBarrier<PIPE_V>();

        // Stage 4: Floor all 3
        AscendC::Cast(bLo2F, bLo2F, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::Cast(cLo4F, cLo4F, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::Cast(q3, q3, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Stage 5: Extract remainders (q0=a, q1=b_hi4, q2=c_hi2)
        AscendC::Axpy(q0, bLo2F, -64.0f, SQ_QUARTER_KV);
        AscendC::Axpy(q1, cLo4F, -16.0f, SQ_QUARTER_KV);
        AscendC::Axpy(q2, q3, -4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Stage 6: Recombine high parts of q1, q2
        AscendC::Muls(q1, q1, 4.0f, SQ_QUARTER_KV);
        AscendC::Muls(q2, q2, 16.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Add(q1, q1, bLo2F, SQ_QUARTER_KV);
        AscendC::Add(q2, q2, cLo4F, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecAdds16K(xF32, xF32, -31.0f);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (bits == 4) {
        // Flat 2-half unpacking: B0 = H0 + 16 * H1
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_HALF_KV, 16384);
        AscendC::LocalTensor<float> h0 = xF32[0];
        AscendC::LocalTensor<float> h1 = xF32[SQ_HALF_KV];

        AscendC::Cast(tmpF16, packedU8, AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
        AscendC::Cast(aux.rF32, aux.rF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, aux.cF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(h0, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        BrcbRowVec128(aux.brcbRow, aux.rF32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(h1, h0, 0.0625f, SQ_HALF_KV);          // 2^-4
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(h1, h1, AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(h0, h1, -16.0f, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecAdds16K(xF32, xF32, -7.0f);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        // bits == 2: B0 = Q0 + 4*Q1 + 16*Q2 + 64*Q3, signed z = 2*u - 3
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<float> q0 = xF32[0];
        AscendC::LocalTensor<float> q1 = xF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = xF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = xF32[SQ_QUARTER_KV * 3];

        AscendC::Cast(tmpF16, packedU8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::Cast(aux.rF32, aux.rF16, AscendC::RoundMode::CAST_NONE, rowElems);
        AscendC::Cast(aux.cF32, aux.cF16, AscendC::RoundMode::CAST_NONE, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q0, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        if (decayScalar != 1.0f) {
            AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q3, q0, 0.015625f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q3, q3, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, q3, -64.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q2, q0, 0.0625f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q2, q2, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, q2, -16.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q1, q0, 0.25f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q1, q1, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, q1, -4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecMuls16K(xF32, xF32, 2.0f);
        AscendC::PipeBarrier<PIPE_V>();
        VecAdds16K(xF32, xF32, -3.0f);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Multiply z by (c_old * decay) across all 128 rows in 2 vector calls
    MulRowsByColVec128(xF32, xF32, aux.cF32);
    AscendC::PipeBarrier<PIPE_V>();

    // Multiply each row (or 4 value-groups per row for INT2) by r_old via Brcb + Mul (ZERO scalar loops!)
    if (bits == 2) {
        // rF32 layout for INT2: [4, 128] (group g at g*128 + i)
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            BrcbRowVec128(aux.brcbRow, aux.rF32[g * SQ_K]);
            AscendC::PipeBarrier<PIPE_V>();
            MulMatGroup32ByBrcb128(xF32[g * SQ_INT2_GROUP], xF32[g * SQ_INT2_GROUP], aux.brcbRow);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        // aux.brcbRow already holds Brcb(aux.rF32) computed during unpack above!
        MulMatByBrcbRow128(xF32, xF32, aux.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// ---------------------------------------------------------------------------
// Quantize X_scaled * invC into signed levels z in workF32[0..16383]
// Computes exact IEEE FP32 invC = 1.0f / c on 128 elements, then multiplies
// across all 128 rows in 2 multi-repeat Mul instructions (replaces 16K Div!).
// ---------------------------------------------------------------------------
__aicore__ inline void QuantizeScaledWithColScale(
    const AscendC::LocalTensor<float>& xScaledF32,
    const AscendC::LocalTensor<float>& zOutF32,
    const AscendC::LocalTensor<float>& cF32,
    const AscendC::LocalTensor<float>& selScratchF32,
    int32_t bits,
    float qmax,
    StepQuantAuxViews& aux)
{
    // Exact IEEE FP32 reciprocal on 128 elements (2 repeats), then 2 multi-repeat Muls
    AscendC::Div(aux.invCF32, aux.onesF32, cF32, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    MulRowsByColVec128(zOutF32, xScaledF32, aux.invCF32);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        // Mid-rise signed odd levels {-3, -1, +1, +3} in 512-element chunks
        for (uint32_t off = 0; off < SQ_KV; off += SQ_SEL_CHUNK) {
            AscendC::LocalTensor<float> yChunk = zOutF32[off];
            AscendC::Compares(aux.cmpMask, yChunk, 0.0f, AscendC::CMPMODE::GE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(
                selScratchF32, aux.cmpMask, aux.onesF32, -1.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, SQ_SEL_CHUNK);
            AscendC::Abs(yChunk, yChunk, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(aux.cmpMask, yChunk, 2.0f, AscendC::CMPMODE::GE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(
                yChunk, aux.cmpMask, aux.threesF32, 1.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(yChunk, selScratchF32, yChunk, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
        }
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
// Key-Row-Aware Dual-Axis Fit + Flat-Quarter Bitpack + DMA Writeback to GM.
// Input: xBuf holds updated FP32 state X[128, 128]; aux.wF32 holds impact w[128].
// Note: xBuf is overwritten in-place during fitting and packing.
// When deferStoreSync==true, caller MUST fence MTE3_V & MTE3_MTE2 before
// reusing xBuf/workBuf/aux.rF16/aux.cF16 or exiting the kernel.
// ---------------------------------------------------------------------------
__aicore__ inline void FitPackAndStoreHead(
    const AscendC::GlobalTensor<uint8_t>& pageGm,
    uint64_t pageBaseByte,
    int32_t bits,
    int32_t codeOff,
    int32_t rowOff,
    int32_t colOff,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& xBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& workBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& stripeBuf,
    StepQuantAuxViews& aux,
    bool deferStoreSync = false)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();
    AscendC::LocalTensor<float> workF32 = workBuf.Get<float>();
    AscendC::LocalTensor<float> stripeF32 = stripeBuf.Get<float>();

    if (bits == 16) {
        // FP16 pivot head: cast X -> FP16 in workBuf[0..32767], DMA out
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
    const float invQmax = (bits == 8) ? SQ_INV_QMAX_8 :
                          (bits == 6) ? SQ_INV_QMAX_6 :
                          (bits == 4) ? SQ_INV_QMAX_4 : SQ_INV_QMAX_2;

    // -----------------------------------------------------------------------
    // Step 1: Compute Row Scales r_i (or r_{i,g} for Qwen INT2 with G=32)
    //   m_i = mean_j |X_{i,j}|
    //   r_i = fp16_scale(sqrt(max(m_i, 1e-20) / w_i))
    // -----------------------------------------------------------------------
    VecAbs16K(workF32, xF32);
    AscendC::Mul(aux.w2F32, aux.wF32, aux.wF32, SQ_K);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        // 4 groups of 32 columns per row -> aux.rF32[g * 128 + i]
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::WholeReduceSum(rg, workF32[g * SQ_INT2_GROUP],
                                    SQ_INT2_GROUP, static_cast<uint8_t>(SQ_K), 1, 1, 16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux.rF32, aux.rF32, SQ_INT2_GROUP_INV, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::Div(rg, rg, aux.wF32, SQ_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K * SQ_INT2_NUM_GROUPS);

        // Exact IEEE 1 / r_{i,g} and M_{i,g} = w_i^2 * r_{i,g}^2
        AscendC::Div(aux.invRF32, aux.onesF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K * SQ_INT2_NUM_GROUPS);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> mg = aux.mWeightF32[g * SQ_K];
            AscendC::Mul(mg, mg, aux.w2F32, SQ_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        // Fold upper 64 into lower 64 for all 128 rows, then WholeReduceSum
        AscendC::BinaryRepeatParams foldParams;
        foldParams.dstBlkStride = 1;
        foldParams.src0BlkStride = 1;
        foldParams.src1BlkStride = 1;
        foldParams.dstRepStride = 16;
        foldParams.src0RepStride = 16;
        foldParams.src1RepStride = 16;

        AscendC::Add(workF32[64], workF32[0], workF32[64], 64, static_cast<uint8_t>(SQ_K), foldParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(aux.rF32, workF32[64], 64, static_cast<uint8_t>(SQ_K), 1, 1, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aux.rF32, aux.rF32, SQ_V_INV, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(aux.rF32, aux.rF32, SQ_MIN_ROW_MEAN, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(aux.rF32, aux.rF32, aux.wF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();

        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K);
        // Compute exact IEEE 1 / r_i and M_i = w_i^2 * r_i^2 in parallel
        AscendC::Div(aux.invRF32, aux.onesF32, aux.rF32, SQ_K);
        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aux.mWeightF32, aux.mWeightF32, aux.w2F32, SQ_K);
        BrcbRowVec128(aux.brcbRow, aux.invRF32);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // -----------------------------------------------------------------------
    // Step 2: Scale X in-place -> X_scaled = X * (1 / r_new) via Brcb + Mul!
    // (Replaces 128 scalar GetValue + 128 Duplicate + 128 Div + 256 PipeBarriers!)
    // -----------------------------------------------------------------------
    if (bits == 2) {
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            BrcbRowVec128(aux.brcbRow, aux.invRF32[g * SQ_K]);
            AscendC::PipeBarrier<PIPE_V>();
            MulMatGroup32ByBrcb128(xF32[g * SQ_INT2_GROUP], xF32[g * SQ_INT2_GROUP], aux.brcbRow);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        MulMatByBrcbRow128(xF32, xF32, aux.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Column-wise amax_i |X_scaled[i, j]| via 7-step binary tree reduction
    VecAbs16K(workF32, xF32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[64 * SQ_V], 64 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[32 * SQ_V], 32 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[16 * SQ_V], 16 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[8 * SQ_V], 8 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[4 * SQ_V], 4 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(workF32[0], workF32[0], workF32[2 * SQ_V], 2 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(aux.c0F32, workF32[0], workF32[1 * SQ_V], SQ_V);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(aux.c0F32, aux.c0F32, invQmax, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.c0F32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 3: Initial quantize z0 = encode(c0) into workF32
    // -----------------------------------------------------------------------
    QuantizeScaledWithColScale(xF32, workF32, aux.c0F32, stripeF32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 4: Vectorized Weighted Least-Squares Column Scale Update (Eq. 14)
    //   num_j = sum_i (w_i^2 * r_{i,g}^2) * z0_{i,j} * X_scaled_{i,j}
    //   den_j = sum_i (w_i^2 * r_{i,g}^2) * z0_{i,j}^2
    //   Zero scalar loops: 4 x 32-row stripes in stripeBuf for num + full 16K
    //   in-place on workBuf for den!
    // -----------------------------------------------------------------------
    if (bits == 2) {
        // Pass A: num[128] in 4 stripes of 32 rows (4 groups Brcb'd concurrently into brcbRow[4 x 256])
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t rowStart = s * SQ_STRIPE_ROWS;
            const uint32_t elemStart = rowStart * SQ_V;

            AscendC::Mul(stripeF32, workF32[elemStart], xF32[elemStart], SQ_STRIPE_ELEMS);
            for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
                BrcbRowVec32(aux.brcbRow[g * 256], aux.mWeightF32[g * SQ_K + rowStart]);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
                MulStripeGroup32ByBrcb32(
                    stripeF32[g * SQ_INT2_GROUP], stripeF32[g * SQ_INT2_GROUP], aux.brcbRow[g * 256]);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (s == 0) {
                ReduceColsSum32(aux.numAcc, stripeF32);
            } else {
                ReduceColsSum32(aux.rowTmp0, stripeF32);
                AscendC::Add(aux.numAcc, aux.numAcc, aux.rowTmp0, SQ_V);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // Pass B: den[128] in-place on all 16,384 elements of workF32 (z0 no longer needed)
        VecMul16K(workF32, workF32, workF32);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            BrcbRowVec128(aux.brcbRow, aux.mWeightF32[g * SQ_K]);
            AscendC::PipeBarrier<PIPE_V>();
            MulMatGroup32ByBrcb128(workF32[g * SQ_INT2_GROUP], workF32[g * SQ_INT2_GROUP], aux.brcbRow);
            AscendC::PipeBarrier<PIPE_V>();
        }
        ReduceColsSum128(aux.denAcc, workF32);
    } else {
        BrcbRowVec128(aux.brcbRow, aux.mWeightF32);
        AscendC::PipeBarrier<PIPE_V>();

        // Pass A: num[128] in 4 stripes of 32 rows (preserves xF32 and workF32)
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t rowStart = s * SQ_STRIPE_ROWS;
            const uint32_t elemStart = rowStart * SQ_V;
            const uint32_t brcbOff = rowStart * 8;

            AscendC::Mul(stripeF32, workF32[elemStart], xF32[elemStart], SQ_STRIPE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            MulStripeByBrcbRow32(stripeF32, stripeF32, aux.brcbRow[brcbOff]);
            AscendC::PipeBarrier<PIPE_V>();

            if (s == 0) {
                ReduceColsSum32(aux.numAcc, stripeF32);
            } else {
                ReduceColsSum32(aux.rowTmp0, stripeF32);
                AscendC::Add(aux.numAcc, aux.numAcc, aux.rowTmp0, SQ_V);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // Pass B: den[128] in-place on all 16,384 elements of workF32
        VecMul16K(workF32, workF32, workF32);
        AscendC::PipeBarrier<PIPE_V>();
        MulMatByBrcbRow128(workF32, workF32, aux.brcbRow);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceColsSum128(aux.denAcc, workF32);
    }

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
    // Step 5: Final Quantization z1 = encode(c1) into workF32
    // -----------------------------------------------------------------------
    QuantizeScaledWithColScale(xF32, workF32, aux.cF32, stripeF32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 6: Pipelined Flat-Quarter Bitpack workF32 -> xBuf[0..codeBytes-1] & DMA Out
    //   xBuf is now free because X_scaled is no longer needed.
    // -----------------------------------------------------------------------
    uint32_t codeBytes = 0;
    if (bits == 8) {
        codeBytes = 16384;
        VecAdds16K(workF32, workF32, 127.0f);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<half> tmpF16 = xBuf.GetWithOffset<half>(SQ_KV, 32768);
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(16384, 0);
        VecCastF32ToF16_16K(tmpF16, workF32);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF16ToU8_16K(packedU8, tmpF16);
    } else if (bits == 6) {
        // Pipelined 3-plane 6-bit flat-quarter bitpack (6 barriers instead of 19!)
        codeBytes = 12288;
        VecAdds16K(workF32, workF32, 31.0f);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> q0 = workF32[0];
        AscendC::LocalTensor<float> q1 = workF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = workF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = workF32[SQ_QUARTER_KV * 3];

        AscendC::LocalTensor<uint8_t> b0U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<uint8_t> b1U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 4096);
        AscendC::LocalTensor<uint8_t> b2U8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<float> s1 = xBuf.GetWithOffset<float>(SQ_QUARTER_KV, 16384);  // b_hi4 -> B1
        AscendC::LocalTensor<float> s2 = xBuf.GetWithOffset<float>(SQ_QUARTER_KV, 32768);  // c_hi2 -> B2

        // Extract high bits of q1 and q2 simultaneously
        AscendC::Muls(s1, q1, 0.25f, SQ_QUARTER_KV);
        AscendC::Muls(s2, q2, 0.0625f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s1, s1, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::Cast(s2, s2, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Remainders in place: q1 = b_lo2, q2 = c_lo4
        AscendC::Axpy(q1, s1, -4.0f, SQ_QUARTER_KV);
        AscendC::Axpy(q2, s2, -16.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Pack all 3 byte planes simultaneously: q0 = B0, s1 = B1, s2 = B2
        AscendC::Axpy(q0, q1, 64.0f, SQ_QUARTER_KV);
        AscendC::Axpy(s1, q2, 16.0f, SQ_QUARTER_KV);
        AscendC::Axpy(s2, q3, 4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // Stage FP32->FP16 in workBuf[16384..40959] (q1..q3 are now dead, disjoint from q0/s1/s2)
        AscendC::LocalTensor<half> tmpF16_0 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<half> tmpF16_1 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 24576);
        AscendC::LocalTensor<half> tmpF16_2 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 32768);
        AscendC::Cast(tmpF16_0, q0, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(tmpF16_1, s1, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(tmpF16_2, s2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(b0U8, tmpF16_0, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(b1U8, tmpF16_1, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::Cast(b2U8, tmpF16_2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
    } else if (bits == 4) {
        codeBytes = 8192;
        VecAdds16K(workF32, workF32, 7.0f);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<float> h0 = workF32[0];
        AscendC::LocalTensor<float> h1 = workF32[SQ_HALF_KV];
        AscendC::Axpy(h0, h1, 16.0f, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> tmpF16 = xBuf.GetWithOffset<half>(SQ_HALF_KV, 16384);
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_HALF_KV, 0);
        AscendC::Cast(tmpF16, h0, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(packedU8, tmpF16, AscendC::RoundMode::CAST_RINT, SQ_HALF_KV);
    } else {
        // bits == 2: u = (z + 3) * 0.5 in {0, 1, 2, 3}; B0 = Q0 + 4*Q1 + 16*Q2 + 64*Q3
        codeBytes = 4096;
        VecAdds16K(workF32, workF32, 3.0f);
        AscendC::PipeBarrier<PIPE_V>();
        VecMuls16K(workF32, workF32, 0.5f);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> q0 = workF32[0];
        AscendC::LocalTensor<float> q1 = workF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = workF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = workF32[SQ_QUARTER_KV * 3];
        AscendC::Axpy(q0, q1, 4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, q2, 16.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, q3, 64.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> tmpF16 = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::Cast(tmpF16, q0, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(packedU8, tmpF16, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
    }

    const uint32_t rowElems = (bits == 2) ? (SQ_K * SQ_INT2_NUM_GROUPS) : SQ_K;
    const uint32_t rowBytes = rowElems * sizeof(half);
    const uint32_t colBytes = SQ_V * sizeof(half);

    SyncVToMTE3();
    AscendC::LocalTensor<uint8_t> packedU8 = xBuf.GetWithOffset<uint8_t>(codeBytes, 0);
    AscendC::LocalTensor<uint8_t> rU8 = aux.rF16.ReinterpretCast<uint8_t>();
    AscendC::LocalTensor<uint8_t> cU8 = aux.cF16.ReinterpretCast<uint8_t>();

    AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], packedU8, codeBytes);
    AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(rowOff)], rU8, rowBytes);
    AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(colOff)], cU8, colBytes);
    if (!deferStoreSync) {
        SyncMTE3ToV();
        SyncMTE3ToMTE2();
    }
}

}  // namespace kernel
}  // namespace stepquant_ascend
