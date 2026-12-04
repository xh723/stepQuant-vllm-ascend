/*
 * Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
 * Licensed under the Apache License, Version 2.0.
 *
 * Shared Ascend C device primitives for STEPQuant on Atlas A2/A3 (dav_c220)
 * and Atlas A5 (dav_3510), targeting CANN 9.1.0.
 *
 * Key architectural design:
 *   An entire 128x128 GDN recurrent state matrix in FP32 occupies 64 KiB,
 *   fitting completely inside a single AIV core's 184 KiB (248 KiB on A5) UB.
 *   This enables a single-pass fused kernel (1 compressed HBM read + 1 write,
 *   zero intermediate HBM scratch) with exact STEPQuant math:
 *     - Key-Row-Aware Dual-Axis Fitting (Eq. 11-14, App. C.1/C.3)
 *     - Exact 2/4/6/8-bit flat-quarter power-of-2 bitpacking (zero dav_c220
 *       bitwise/cast traps, 100% 256B-aligned DMA transfers)
 *     - FP16 sparse pivot heads (bits == 16)
 *     - Qwen INT2 mid-rise signed levels {-3, -1, +1, +3} with G=32 row groups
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
constexpr uint32_t SQ_INT2_GROUP = 32;             // Qwen INT2 value_group_size
constexpr uint32_t SQ_INT2_NUM_GROUPS = SQ_V / SQ_INT2_GROUP;  // 4
constexpr uint32_t SQ_SEL_CHUNK = 512;             // 2 KiB chunk for INT2 Select
constexpr uint32_t SQ_MAX_MTP = 16;

// Numerical constants matching STEPQuant/stepquant/quantization.py exactly
constexpr float SQ_MIN_ROW_MEAN = 1.0e-20f;
constexpr float SQ_MIN_FP16_SCALE = 5.960464477539063e-8f;  // 2^-24
constexpr float SQ_MAX_FP16_SCALE = 65504.0f;
constexpr float SQ_MIN_DENOM = 1.0e-30f;
// Precomputed reciprocals at namespace scope (CANN 9.1.0 forbids unsigned->float
// static_cast inside __aicore__ device functions)
constexpr float SQ_INT2_GROUP_INV = 1.0f / 32.0f;
constexpr float SQ_V_INV = 1.0f / 128.0f;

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

// Multiply all 128 rows of src[128, 128] elementwise by colVec[128] into dst[128, 128].
// Executes in 2 single-instruction multi-repeat vector calls (mask=64, repeat=128).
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

// Divide all 128 rows of src[128, 128] elementwise by colVec[128] into dst[128, 128].
// Matches exact IEEE FP32 division (x_scaled / c) in PyTorch fit_state.
__aicore__ inline void DivRowsByColVec128(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& colVec)
{
    AscendC::BinaryRepeatParams repParams;
    repParams.dstBlkStride = 1;
    repParams.src0BlkStride = 1;
    repParams.src1BlkStride = 1;
    repParams.dstRepStride = 16;
    repParams.src0RepStride = 16;
    repParams.src1RepStride = 0;

    AscendC::Div(dst[0], src[0], colVec[0], 64, static_cast<uint8_t>(SQ_K), repParams);
    AscendC::Div(dst[64], src[64], colVec[64], 64, static_cast<uint8_t>(SQ_K), repParams);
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
// Aux workspace layout (fits inside ~23 KiB TBuf, all 32B-aligned)
// ---------------------------------------------------------------------------
struct StepQuantAuxViews {
    AscendC::LocalTensor<float> wF32;         // [128]      512 B
    AscendC::LocalTensor<float> w2F32;        // [128]      512 B
    AscendC::LocalTensor<float> rF32;         // [512]     2048 B (128 or 4x128 for INT2)
    AscendC::LocalTensor<half> rF16;          // [512]     1024 B
    AscendC::LocalTensor<float> invRF32;      // [512]     2048 B
    AscendC::LocalTensor<float> mWeightF32;   // [512]     2048 B (w_i^2 * r_{i,g}^2)
    AscendC::LocalTensor<float> cF32;         // [128]      512 B
    AscendC::LocalTensor<float> c0F32;        // [128]      512 B
    AscendC::LocalTensor<half> cF16;          // [128]      256 B
    AscendC::LocalTensor<float> invCF32;      // [128]      512 B
    AscendC::LocalTensor<float> onesF32;      // [512]     2048 B (also posOne for INT2 Select)
    AscendC::LocalTensor<float> threesF32;    // [512]     2048 B (posThree for INT2 Select)
    AscendC::LocalTensor<float> numAcc;       // [4 * 128] 2048 B (4-way unrolled accum)
    AscendC::LocalTensor<float> denAcc;       // [4 * 128] 2048 B (4-way unrolled accum)
    AscendC::LocalTensor<float> rowTmp0;      // [128]      512 B
    AscendC::LocalTensor<float> rowTmp1;      // [128]      512 B
    AscendC::LocalTensor<float> selTmp;       // [512]     2048 B (INT2 sign/mag scratch)
    AscendC::LocalTensor<uint8_t> cmpMask;    // [256]      256 B (covers >= 512 floats)
    AscendC::LocalTensor<float> qF32;         // [128]      512 B
    AscendC::LocalTensor<float> kF32;         // [128]      512 B
    AscendC::LocalTensor<float> vF32;         // [128]      512 B
    AscendC::LocalTensor<float> deltaF32;     // [128]      512 B
    AscendC::LocalTensor<float> outF32;       // [128]      512 B
    AscendC::LocalTensor<uint8_t> ioStaging;  // [512]      512 B (BF16/FP16 q,k,v,out DMA)
};

constexpr uint32_t SQ_AUX_BYTES = 24576;  // 24 KiB (actual used: 22,272 B)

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
    v.numAcc = auxBuf.GetWithOffset<float>(512, off);        off += 2048;
    v.denAcc = auxBuf.GetWithOffset<float>(512, off);        off += 2048;
    v.rowTmp0 = auxBuf.GetWithOffset<float>(128, off);       off += 512;
    v.rowTmp1 = auxBuf.GetWithOffset<float>(128, off);       off += 512;
    v.selTmp = auxBuf.GetWithOffset<float>(512, off);        off += 2048;
    v.cmpMask = auxBuf.GetWithOffset<uint8_t>(256, off);     off += 256;
    v.qF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.kF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.vF32 = auxBuf.GetWithOffset<float>(128, off);          off += 512;
    v.deltaF32 = auxBuf.GetWithOffset<float>(128, off);      off += 512;
    v.outF32 = auxBuf.GetWithOffset<float>(128, off);        off += 512;
    v.ioStaging = auxBuf.GetWithOffset<uint8_t>(512, off);   off += 512;
}

// ---------------------------------------------------------------------------
// Load & Unpack one head [128, 128] from GM packed page into xF32 [16384].
// Applies row scales r_old and column scales (c_old * decayScalar) in-place!
// Pass decayScalar = 1.0f for pure decode_state.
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
    StepQuantAuxViews& aux)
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

    // Integer head: DMA packed codes + FP16 row scales + FP16 col scales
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
    SyncMTE2ToV();

    // Unpack packed bytes in workBuf[0..codeBytes-1] into signed z in xF32[0..16383]
    if (bits == 8) {
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_KV, 32768);
        VecCastU8ToF16_16K(tmpF16, packedU8);
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF16ToF32_16K(xF32, tmpF16);
        AscendC::PipeBarrier<PIPE_V>();
        VecAdds16K(xF32, xF32, -127.0f);
    } else if (bits == 6) {
        // Flat 4-quarter unpacking: B0 [0..4095], B1 [4096..8191], B2 [8192..12287]
        AscendC::LocalTensor<uint8_t> b0U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 0);
        AscendC::LocalTensor<uint8_t> b1U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 4096);
        AscendC::LocalTensor<uint8_t> b2U8 = workBuf.GetWithOffset<uint8_t>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<float> bLo2F = workBuf.GetWithOffset<float>(SQ_QUARTER_KV, 24576);
        AscendC::LocalTensor<float> cLo4F = workBuf.GetWithOffset<float>(SQ_QUARTER_KV, 40960);

        AscendC::LocalTensor<float> q0 = xF32[0];
        AscendC::LocalTensor<float> q1 = xF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = xF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = xF32[SQ_QUARTER_KV * 3];

        // Plane 0: B0 = a + 64 * b_lo2
        AscendC::Cast(tmpF16, b0U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q0, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(bLo2F, q0, 0.015625f, SQ_QUARTER_KV);  // 2^-6
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bLo2F, bLo2F, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q0, bLo2F, -64.0f, SQ_QUARTER_KV);

        // Plane 1: B1 = b_hi4 + 16 * c_lo4
        AscendC::Cast(tmpF16, b1U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q1, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(cLo4F, q1, 0.0625f, SQ_QUARTER_KV);    // 2^-4
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(cLo4F, cLo4F, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q1, cLo4F, -16.0f, SQ_QUARTER_KV);     // q1 = b_hi4
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q1, q1, 4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(q1, q1, bLo2F, SQ_QUARTER_KV);          // q1 = b_lo2 + 4*b_hi4

        // Plane 2: B2 = c_hi2 + 4 * d
        AscendC::Cast(tmpF16, b2U8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q2, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q3, q2, 0.25f, SQ_QUARTER_KV);         // 2^-2
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q3, q3, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q2, q3, -4.0f, SQ_QUARTER_KV);         // q2 = c_hi2
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(q2, q2, 16.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(q2, q2, cLo4F, SQ_QUARTER_KV);          // q2 = c_lo4 + 16*c_hi2
        AscendC::PipeBarrier<PIPE_V>();

        VecAdds16K(xF32, xF32, -31.0f);
    } else if (bits == 4) {
        // Flat 2-half unpacking: B0 = H0 + 16 * H1
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_HALF_KV, 16384);
        AscendC::LocalTensor<float> h0 = xF32[0];
        AscendC::LocalTensor<float> h1 = xF32[SQ_HALF_KV];

        AscendC::Cast(tmpF16, packedU8, AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(h0, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(h1, h0, 0.0625f, SQ_HALF_KV);          // 2^-4
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(h1, h1, AscendC::RoundMode::CAST_FLOOR, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(h0, h1, -16.0f, SQ_HALF_KV);
        AscendC::PipeBarrier<PIPE_V>();

        VecAdds16K(xF32, xF32, -7.0f);
    } else {
        // bits == 2: B0 = Q0 + 4*Q1 + 16*Q2 + 64*Q3, signed z = 2*u - 3
        AscendC::LocalTensor<half> tmpF16 = workBuf.GetWithOffset<half>(SQ_QUARTER_KV, 8192);
        AscendC::LocalTensor<float> q0 = xF32[0];
        AscendC::LocalTensor<float> q1 = xF32[SQ_QUARTER_KV];
        AscendC::LocalTensor<float> q2 = xF32[SQ_QUARTER_KV * 2];
        AscendC::LocalTensor<float> q3 = xF32[SQ_QUARTER_KV * 3];

        AscendC::Cast(tmpF16, packedU8, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q0, tmpF16, AscendC::RoundMode::CAST_NONE, SQ_QUARTER_KV);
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
    }

    // Cast FP16 row and column scales to FP32 and fold scalar decay into cF32
    AscendC::Cast(aux.rF32, aux.rF16, AscendC::RoundMode::CAST_NONE, rowElems);
    AscendC::Cast(aux.cF32, aux.cF16, AscendC::RoundMode::CAST_NONE, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    if (decayScalar != 1.0f) {
        AscendC::Muls(aux.cF32, aux.cF32, decayScalar, SQ_V);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Multiply z by (c_old * decay) across all 128 rows in 2 vector calls
    MulRowsByColVec128(xF32, xF32, aux.cF32);
    AscendC::PipeBarrier<PIPE_V>();

    // Multiply each row (or 4 value-groups per row for INT2) by r_old
    SyncVToS();
    if (bits == 2) {
        // rF32 layout for INT2: [4, 128] (group g at g*128 + i)
        for (uint32_t i = 0; i < SQ_K; ++i) {
            uint32_t rowBase = i * SQ_V;
            float r0 = aux.rF32.GetValue(0 * SQ_K + i);
            float r1 = aux.rF32.GetValue(1 * SQ_K + i);
            float r2 = aux.rF32.GetValue(2 * SQ_K + i);
            float r3 = aux.rF32.GetValue(3 * SQ_K + i);
            AscendC::Muls(xF32[rowBase + 0],  xF32[rowBase + 0],  r0, SQ_INT2_GROUP);
            AscendC::Muls(xF32[rowBase + 32], xF32[rowBase + 32], r1, SQ_INT2_GROUP);
            AscendC::Muls(xF32[rowBase + 64], xF32[rowBase + 64], r2, SQ_INT2_GROUP);
            AscendC::Muls(xF32[rowBase + 96], xF32[rowBase + 96], r3, SQ_INT2_GROUP);
        }
    } else {
        for (uint32_t i = 0; i < SQ_K; ++i) {
            float ri = aux.rF32.GetValue(i);
            AscendC::Muls(xF32[i * SQ_V], xF32[i * SQ_V], ri, SQ_V);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// ---------------------------------------------------------------------------
// Quantize X_scaled / c into signed levels z in workF32[0..16383]
//   - bits in {4, 6, 8}: clamp(rint(X_scaled / c), -qmax, +qmax)
//   - bits == 2 (Qwen):  where(y >= 0, +1, -1) * where(|y| >= 2, 3, 1)
// ---------------------------------------------------------------------------
__aicore__ inline void QuantizeScaledWithColScale(
    const AscendC::LocalTensor<float>& xScaledF32,
    const AscendC::LocalTensor<float>& zOutF32,
    const AscendC::LocalTensor<float>& cF32,
    int32_t bits,
    float qmax,
    StepQuantAuxViews& aux)
{
    // y = X_scaled / c (exact IEEE FP32 division matching PyTorch fit_state)
    DivRowsByColVec128(zOutF32, xScaledF32, cF32);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        // Mid-rise signed odd levels {-3, -1, +1, +3} in 512-element chunks
        for (uint32_t off = 0; off < SQ_KV; off += SQ_SEL_CHUNK) {
            AscendC::LocalTensor<float> yChunk = zOutF32[off];
            // sign = where(y >= 0, +1.0f, -1.0f) -> aux.selTmp
            AscendC::Compares(aux.cmpMask, yChunk, 0.0f, AscendC::CMPMODE::GE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(
                aux.selTmp, aux.cmpMask, aux.onesF32, -1.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            // mag = where(|y| >= 2.0f, 3.0f, 1.0f) -> yChunk
            AscendC::Abs(yChunk, yChunk, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(aux.cmpMask, yChunk, 2.0f, AscendC::CMPMODE::GE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(
                yChunk, aux.cmpMask, aux.threesF32, 1.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, SQ_SEL_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            // z = sign * mag
            AscendC::Mul(yChunk, aux.selTmp, yChunk, SQ_SEL_CHUNK);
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
    StepQuantAuxViews& aux)
{
    AscendC::LocalTensor<float> xF32 = xBuf.Get<float>();
    AscendC::LocalTensor<float> workF32 = workBuf.Get<float>();

    if (bits == 16) {
        // FP16 pivot head: cast X -> FP16 in workBuf[0..32767], DMA out
        AscendC::LocalTensor<half> outF16 = workBuf.GetWithOffset<half>(SQ_KV, 0);
        VecCastF32ToF16_16K(outF16, xF32);
        SyncVToMTE3();
        AscendC::LocalTensor<uint8_t> outU8 = workBuf.GetWithOffset<uint8_t>(32768, 0);
        AscendC::DataCopy(pageGm[pageBaseByte + static_cast<uint64_t>(codeOff)], outU8, 32768);
        SyncMTE3ToV();
        SyncMTE3ToMTE2();
        return;
    }

    const float qmax = (bits == 8) ? 127.0f :
                       (bits == 6) ? 31.0f  :
                       (bits == 4) ? 7.0f   : 3.0f;

    // -----------------------------------------------------------------------
    // Step 1: Compute Row Scales r_i (or r_{i,g} for Qwen INT2 with G=32)
    //   m_i = mean_j |X_{i,j}|
    //   r_i = fp16_scale(sqrt(max(m_i, 1e-20) / w_i))
    // -----------------------------------------------------------------------
    VecAbs16K(workF32, xF32);
    AscendC::PipeBarrier<PIPE_V>();

    if (bits == 2) {
        // 4 groups of 32 columns per row -> aux.rF32[g * 128 + i]
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::WholeReduceSum(rg, workF32[g * SQ_INT2_GROUP],
                                    SQ_INT2_GROUP, static_cast<uint8_t>(SQ_K), 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(rg, rg, SQ_INT2_GROUP_INV, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(rg, rg, SQ_MIN_ROW_MEAN, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(rg, rg, aux.wF32, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(rg, rg, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
        }
        Fp16ScaleQuantize(aux.rF32, aux.rF16, SQ_K * SQ_INT2_NUM_GROUPS);
        // Compute M = w^2 * r^2
        AscendC::Mul(aux.w2F32, aux.wF32, aux.wF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < SQ_INT2_NUM_GROUPS; ++g) {
            AscendC::LocalTensor<float> rg = aux.rF32[g * SQ_K];
            AscendC::LocalTensor<float> mg = aux.mWeightF32[g * SQ_K];
            AscendC::Mul(mg, rg, rg, SQ_K);
            AscendC::PipeBarrier<PIPE_V>();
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
        AscendC::Mul(aux.w2F32, aux.wF32, aux.wF32, SQ_K);
        AscendC::Mul(aux.mWeightF32, aux.rF32, aux.rF32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aux.mWeightF32, aux.mWeightF32, aux.w2F32, SQ_K);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // -----------------------------------------------------------------------
    // Step 2: Scale X in-place -> X_scaled = X / r_new (exact IEEE FP32 Div)
    // -----------------------------------------------------------------------
    SyncVToS();
    if (bits == 2) {
        for (uint32_t i = 0; i < SQ_K; ++i) {
            uint32_t rowBase = i * SQ_V;
            float r0 = aux.rF32.GetValue(0 * SQ_K + i);
            float r1 = aux.rF32.GetValue(1 * SQ_K + i);
            float r2 = aux.rF32.GetValue(2 * SQ_K + i);
            float r3 = aux.rF32.GetValue(3 * SQ_K + i);
            AscendC::Duplicate(aux.rowTmp0[0],  r0, SQ_INT2_GROUP);
            AscendC::Duplicate(aux.rowTmp0[32], r1, SQ_INT2_GROUP);
            AscendC::Duplicate(aux.rowTmp0[64], r2, SQ_INT2_GROUP);
            AscendC::Duplicate(aux.rowTmp0[96], r3, SQ_INT2_GROUP);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(xF32[rowBase], xF32[rowBase], aux.rowTmp0, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        for (uint32_t i = 0; i < SQ_K; ++i) {
            float ri = aux.rF32.GetValue(i);
            AscendC::Duplicate(aux.rowTmp0, ri, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(xF32[i * SQ_V], xF32[i * SQ_V], aux.rowTmp0, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
        }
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

    AscendC::Duplicate(aux.rowTmp0, qmax, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(aux.c0F32, aux.c0F32, aux.rowTmp0, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.c0F32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 3: Initial quantize z0 = encode(c0) into workF32
    // -----------------------------------------------------------------------
    QuantizeScaledWithColScale(xF32, workF32, aux.c0F32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 4: Weighted Least-Squares Column Scale Update (Eq. 14, App. C.1)
    //   num_j = sum_i (w_i^2 * r_{i,g}^2) * z0_{i,j} * X_scaled_{i,j}
    //   den_j = sum_i (w_i^2 * r_{i,g}^2) * z0_{i,j}^2
    //   c1_j  = fp16_scale(where(den_j > 0, num_j / max(den_j, 1e-30), c0_j))
    // -----------------------------------------------------------------------
    AscendC::Duplicate(aux.numAcc, 0.0f, 4 * SQ_V);
    AscendC::Duplicate(aux.denAcc, 0.0f, 4 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();

    // aux.mWeightF32 was written before SyncVToS() in Step 2, already visible to PIPE_S
    if (bits == 2) {
        for (uint32_t i = 0; i < SQ_K; ++i) {
            uint32_t rowBase = i * SQ_V;
            uint32_t accOff = (i & 3U) * SQ_V;
            float m0 = aux.mWeightF32.GetValue(0 * SQ_K + i);
            float m1 = aux.mWeightF32.GetValue(1 * SQ_K + i);
            float m2 = aux.mWeightF32.GetValue(2 * SQ_K + i);
            float m3 = aux.mWeightF32.GetValue(3 * SQ_K + i);

            AscendC::Mul(aux.rowTmp0, workF32[rowBase], xF32[rowBase], SQ_V);
            AscendC::Mul(aux.rowTmp1, workF32[rowBase], workF32[rowBase], SQ_V);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Axpy(aux.numAcc[accOff + 0],  aux.rowTmp0[0],  m0, SQ_INT2_GROUP);
            AscendC::Axpy(aux.numAcc[accOff + 32], aux.rowTmp0[32], m1, SQ_INT2_GROUP);
            AscendC::Axpy(aux.numAcc[accOff + 64], aux.rowTmp0[64], m2, SQ_INT2_GROUP);
            AscendC::Axpy(aux.numAcc[accOff + 96], aux.rowTmp0[96], m3, SQ_INT2_GROUP);

            AscendC::Axpy(aux.denAcc[accOff + 0],  aux.rowTmp1[0],  m0, SQ_INT2_GROUP);
            AscendC::Axpy(aux.denAcc[accOff + 32], aux.rowTmp1[32], m1, SQ_INT2_GROUP);
            AscendC::Axpy(aux.denAcc[accOff + 64], aux.rowTmp1[64], m2, SQ_INT2_GROUP);
            AscendC::Axpy(aux.denAcc[accOff + 96], aux.rowTmp1[96], m3, SQ_INT2_GROUP);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        for (uint32_t i = 0; i < SQ_K; ++i) {
            uint32_t rowBase = i * SQ_V;
            uint32_t accOff = (i & 3U) * SQ_V;
            float mi = aux.mWeightF32.GetValue(i);

            AscendC::Mul(aux.rowTmp0, workF32[rowBase], xF32[rowBase], SQ_V);
            AscendC::Mul(aux.rowTmp1, workF32[rowBase], workF32[rowBase], SQ_V);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Axpy(aux.numAcc[accOff], aux.rowTmp0, mi, SQ_V);
            AscendC::Axpy(aux.denAcc[accOff], aux.rowTmp1, mi, SQ_V);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // Reduce 4-way accumulators into aux.numAcc[0..127] and aux.denAcc[0..127]
    AscendC::Add(aux.numAcc[0], aux.numAcc[0], aux.numAcc[2 * SQ_V], 2 * SQ_V);
    AscendC::Add(aux.denAcc[0], aux.denAcc[0], aux.denAcc[2 * SQ_V], 2 * SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(aux.numAcc[0], aux.numAcc[0], aux.numAcc[SQ_V], SQ_V);
    AscendC::Add(aux.denAcc[0], aux.denAcc[0], aux.denAcc[SQ_V], SQ_V);
    AscendC::PipeBarrier<PIPE_V>();

    // ratio = num / max(den, 1e-30); c1 = where(den > 0, ratio, c0)
    AscendC::Compares(aux.cmpMask, aux.denAcc[0], 0.0f, AscendC::CMPMODE::GT, SQ_V);
    AscendC::Maxs(aux.rowTmp1, aux.denAcc[0], SQ_MIN_DENOM, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(aux.rowTmp0, aux.numAcc[0], aux.rowTmp1, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(
        aux.cF32, aux.cmpMask, aux.rowTmp0, aux.c0F32,
        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, SQ_V);
    AscendC::PipeBarrier<PIPE_V>();
    Fp16ScaleQuantize(aux.cF32, aux.cF16, SQ_V);

    // -----------------------------------------------------------------------
    // Step 5: Final Quantization z1 = encode(c1) into workF32
    // -----------------------------------------------------------------------
    QuantizeScaledWithColScale(xF32, workF32, aux.cF32, bits, qmax, aux);

    // -----------------------------------------------------------------------
    // Step 6: Flat-Quarter Bitpack workF32 -> xBuf[0..codeBytes-1] & DMA Out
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
        AscendC::LocalTensor<half> tmpF16 = xBuf.GetWithOffset<half>(SQ_QUARTER_KV, 16384);
        AscendC::LocalTensor<float> s1 = xBuf.GetWithOffset<float>(SQ_QUARTER_KV, 24576);
        AscendC::LocalTensor<float> s2 = xBuf.GetWithOffset<float>(SQ_QUARTER_KV, 40960);

        // s1 = b_hi4 = floor(q1 * 0.25); s2 = b_lo2 = q1 - 4*s1; B0 = q0 + 64*b_lo2
        AscendC::Muls(s1, q1, 0.25f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s1, s1, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s2, s1, -4.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(s2, q1, s2, SQ_QUARTER_KV);             // s2 = b_lo2
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s2, s2, 64.0f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(s2, q0, s2, SQ_QUARTER_KV);             // s2 = B0
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpF16, s2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(b0U8, tmpF16, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // s2 = c_hi2 = floor(q2 * 0.0625); q2 = c_lo4 = q2 - 16*s2; B1 = b_hi4 + 16*c_lo4
        AscendC::Muls(s2, q2, 0.0625f, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s2, s2, AscendC::RoundMode::CAST_FLOOR, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(q2, s2, -16.0f, SQ_QUARTER_KV);        // q2 = c_lo4
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(s1, q2, 16.0f, SQ_QUARTER_KV);         // s1 = B1
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpF16, s1, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(b1U8, tmpF16, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();

        // B2 = c_hi2 + 4 * q3
        AscendC::Axpy(s2, q3, 4.0f, SQ_QUARTER_KV);          // s2 = B2
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpF16, s2, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(b2U8, tmpF16, AscendC::RoundMode::CAST_RINT, SQ_QUARTER_KV);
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
    SyncMTE3ToV();
    SyncMTE3ToMTE2();
}

}  // namespace kernel
}  // namespace stepquant_ascend
