/**
 * @file ave_simd_register_fusion.cpp
 * @brief Sanitized Ascend 950PR (dav-3510) AVE SIMD register-fusion template.
 *
 * Demonstrates four high-impact Vector optimization patterns:
 *  1. `#ifdef __CCE_AICORE__` guard around device-only `AscendC::Reg` traits.
 *  2. Zero-UB-spill register fusion (`AscendC::Reg::Vector<float, 64>`).
 *  3. Exact 6-op BF16 soft-clamp (`c * tanh(x / c)` using `exp(-2|u|)`) with
 *     2-stream interleaved ILP (128 elements/iter = 2 x 64 lanes).
 *  4. Ping-pong UB pipeline with MANDATORY `V_MTE2` + `MTE3_V` synchronization
 *     (preventing silent UB clobbering when tasks_per_core >= 3).
 *
 * Compile check (device + host):
 *   bisheng --npu-arch=dav-3510 -O3 -std=c++17 -xasc -c ave_simd_register_fusion.cpp
 *
 * NOTE: Verify exact `AscendC::Reg::*` overload names on your local CANN 9.x SDK via:
 *   bash ../../scripts/discover_cann_sdk.sh
 */

#include "kernel_operator.h"

#ifdef __CCE_AICORE__
// CANN 9.x dav-3510 AVE SIMD register headers live under:
//   $ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/basic_api/reg_compute/
// Including kernel_reg_compute_intf.h pulls in the full AscendC::Reg surface:
//   - kernel_reg_compute_common_intf.h
//   - kernel_reg_compute_datacopy_intf.h
//   - kernel_reg_compute_vec_vconv_intf.h
//   - kernel_reg_compute_vec_duplicate_intf.h
//   - kernel_reg_compute_vec_unary_intf.h
//   - kernel_reg_compute_vec_binary_intf.h
//   - kernel_reg_compute_vec_fused_intf.h
#include "basic_api/reg_compute/kernel_reg_compute_intf.h"
#endif

namespace opt_template {

constexpr int32_t VEC_FP32_LANES = 64;   // 256-byte native AVE vector register (64 x fp32)
constexpr int32_t TILE_ELEMS     = 2048; // 4 KB BF16 per ping-pong slot (fits easily in 240 KB UB)

#ifdef __CCE_AICORE__

/**
 * @brief Exact BF16 soft-clamp: y = clamp_val * tanh(x / clamp_val)
 *
 * Mathematical identity for numerical stability across the full BF16 range:
 *   Let u = |x| * inv_clamp  (u >= 0, so -2u <= 0 => exp(-2u) in (0, 1], never overflows!)
 *   tanh(|x| / c) = (1 - exp(-2u)) / (1 + exp(-2u))
 *   y = copysign(c * tanh(|x| / c), x)
 *
 * In pure register space (zero UB round-trips):
 *   1. e = exp((-2 / c) * |x|)
 *   2. num = 1 - e, den = 1 + e
 *   3. ratio = num / den  (or reciprocal + Newton-Raphson if preferred)
 *   4. restore sign & multiply by c
 *
 * Two independent 64-lane streams (`a`, `b`) are interleaved so the hardware
 * hides `exp` / `div` latency via instruction-level parallelism (ILP).
 */
__aicore__ inline void SoftClampTileInterleaved2x64(
    __ubuf__ bfloat16_t* dstUb,
    __ubuf__ const bfloat16_t* srcUb,
    int32_t countAligned128,
    float clampVal,
    float negTwoInvClamp,
    float rmsInvScale)
{
    using VecF32 = AscendC::Reg::Vector<float, VEC_FP32_LANES>;
    using VecBF16 = AscendC::Reg::Vector<bfloat16_t, VEC_FP32_LANES>;

    // Broadcast scalar constants ONCE into vector registers (zero PIPE_S <-> PIPE_V stalls)
    VecF32 vOne     = AscendC::Reg::Duplicate<float, VEC_FP32_LANES>(1.0f);
    VecF32 vNeg2Inv = AscendC::Reg::Duplicate<float, VEC_FP32_LANES>(negTwoInvClamp);
    VecF32 vClamp   = AscendC::Reg::Duplicate<float, VEC_FP32_LANES>(clampVal);
    VecF32 vScale   = AscendC::Reg::Duplicate<float, VEC_FP32_LANES>(rmsInvScale);

    // Process 128 elements per loop iteration (2 interleaved 64-lane FP32 streams)
    for (int32_t i = 0; i < countAligned128; i += 2 * VEC_FP32_LANES) {
        // 1) Load 64 + 64 BF16 from UB -> registers & widen to FP32
        VecBF16 rawA = AscendC::Reg::Load<bfloat16_t, VEC_FP32_LANES>(srcUb + i);
        VecBF16 rawB = AscendC::Reg::Load<bfloat16_t, VEC_FP32_LANES>(srcUb + i + VEC_FP32_LANES);

        VecF32 xA = AscendC::Reg::Mul(AscendC::Reg::Cast<float>(rawA), vScale);
        VecF32 xB = AscendC::Reg::Mul(AscendC::Reg::Cast<float>(rawB), vScale);

        // 2) Signed magnitude split: |x| * (-2 / c) <= 0 (overflow-free exp!)
        VecF32 absA = AscendC::Reg::Abs(xA);
        VecF32 absB = AscendC::Reg::Abs(xB);

        VecF32 expA = AscendC::Reg::Exp(AscendC::Reg::Mul(absA, vNeg2Inv));
        VecF32 expB = AscendC::Reg::Exp(AscendC::Reg::Mul(absB, vNeg2Inv));

        // 3) (1 - e) / (1 + e)
        VecF32 numA = AscendC::Reg::Sub(vOne, expA);
        VecF32 numB = AscendC::Reg::Sub(vOne, expB);
        VecF32 denA = AscendC::Reg::Add(vOne, expA);
        VecF32 denB = AscendC::Reg::Add(vOne, expB);

        VecF32 magA = AscendC::Reg::Mul(vClamp, AscendC::Reg::Div(numA, denA));
        VecF32 magB = AscendC::Reg::Mul(vClamp, AscendC::Reg::Div(numB, denB));

        // 4) Restore sign (branchless select / copysign)
        VecF32 outA = AscendC::Reg::CopySign(magA, xA);
        VecF32 outB = AscendC::Reg::CopySign(magB, xB);

        // 5) Cast back to BF16 and store to UB
        // IMPORTANT: Clamp BEFORE BF16 rounding (never pre-round to BF16 before tanh!)
        AscendC::Reg::Store(dstUb + i, AscendC::Reg::Cast<bfloat16_t>(outA));
        AscendC::Reg::Store(dstUb + i + VEC_FP32_LANES, AscendC::Reg::Cast<bfloat16_t>(outB));
    }
}

#endif // __CCE_AICORE__

/**
 * @brief Pure-AIV ping-pong kernel skeleton demonstrating MANDATORY `V_MTE2` sync.
 *
 * Notice how each ping-pong slot `p = step & 1` enforces BOTH hazards:
 *   - `WaitFlag<PIPE_V, PIPE_MTE2>(evVMte2[p])` before MTE2 overwrites `inBuf[p]`
 *   - `WaitFlag<PIPE_MTE3, PIPE_V>(evMte3V[p])` before PIPE_V overwrites `outBuf[p]`
 *
 * Omitting `V_MTE2` is the #1 silent corruption bug on dav-3510 when `tasks_per_core >= 3`!
 */
extern "C" __global__ __aicore__ void ave_softclamp_pingpong_kernel(
    GM_ADDR srcGm,
    GM_ADDR dstGm,
    int64_t totalElems,
    float clampVal,
    float rmsInvScale)
{
#ifdef __CCE_AICORE__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const int32_t blockIdx = AscendC::GetBlockIdx();
    const int32_t blockNum = AscendC::GetBlockNum();

    // Partition in 128-element chunks so every core is 256B-aligned (32B safe for MTE3)
    const int64_t totalTiles = (totalElems + TILE_ELEMS - 1) / TILE_ELEMS;
    const int64_t tilesPerCore = (totalTiles + blockNum - 1) / blockNum;
    const int64_t startTile = blockIdx * tilesPerCore;
    const int64_t endTile = (startTile + tilesPerCore < totalTiles) ? (startTile + tilesPerCore) : totalTiles;
    if (startTile >= endTile) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> srcTensor;
    AscendC::GlobalTensor<bfloat16_t> dstTensor;
    srcTensor.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcGm), totalElems);
    dstTensor.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstGm), totalElems);

    // Ping-pong UB allocations (4 x 4 KB = 16 KB << 240 KB UB budget)
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf[2];
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf[2];
    for (int p = 0; p < 2; ++p) {
        pipe.InitBuffer(inBuf[p], TILE_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(outBuf[p], TILE_ELEMS * sizeof(bfloat16_t));
    }

    const int32_t evMte2V[2] = {EVENT_ID0, EVENT_ID1};
    const int32_t evVMte2[2] = {EVENT_ID2, EVENT_ID3};
    const int32_t evVMte3[2] = {EVENT_ID4, EVENT_ID5};
    const int32_t evMte3V[2] = {EVENT_ID6, EVENT_ID7};

    // Prime initial flags so the first 2 iterations don't deadlock
    for (int p = 0; p < 2; ++p) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMte2[p]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMte3V[p]);
    }

    const float negTwoInvClamp = -2.0f / clampVal;

    for (int64_t tile = startTile; tile < endTile; ++tile) {
        const int p = static_cast<int>((tile - startTile) & 1);
        const int64_t offset = tile * TILE_ELEMS;
        const int32_t valid = static_cast<int32_t>(
            (offset + TILE_ELEMS <= totalElems) ? TILE_ELEMS : (totalElems - offset));
        const int32_t aligned128 = (valid + 127) & ~127;

        AscendC::LocalTensor<bfloat16_t> inLoc = inBuf[p].Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> outLoc = outBuf[p].Get<bfloat16_t>();

        // 1) Wait for previous PIPE_V consumption of inBuf[p] before MTE2 reload!
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMte2[p]);
        AscendC::DataCopy(inLoc, srcTensor[offset], aligned128);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V[p]);

        // 2) Wait for both new input (MTE2_V) and previous store completion (MTE3_V)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V[p]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMte3V[p]);

        SoftClampTileInterleaved2x64(
            reinterpret_cast<__ubuf__ bfloat16_t*>(outLoc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ const bfloat16_t*>(inLoc.GetPhyAddr()),
            aligned128,
            clampVal,
            negTwoInvClamp,
            rmsInvScale);

        // Release inBuf[p] back to MTE2 and hand outBuf[p] to MTE3
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMte2[p]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMte3[p]);

        // 3) Store result back to GM (ensure exact valid bytes on tail tile in production)
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMte3[p]);
        AscendC::DataCopy(dstTensor[offset], outLoc, aligned128);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMte3V[p]);
    }

    // Drain outstanding ping-pong events cleanly
    for (int p = 0; p < 2; ++p) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMte2[p]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMte3V[p]);
    }
#endif
}

} // namespace opt_template
