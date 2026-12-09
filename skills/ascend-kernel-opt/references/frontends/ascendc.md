# Frontend Adapter: AscendC (`dav-3510` / CANN 9.x)

> **Metadata**
> - **Layer**: Mid-Level C++ Kernel API (`AscendC` + `AscendC::Reg` AVE SIMD)
> - **Status**: **Production Ready** (battle-tested across 11 operators on Ascend 950PR)
> - **Verified Stack**: CANN 9.0.x / 9.1.0, `bisheng --npu-arch=dav-3510 -O3 -std=c++17 -xasc`

---

## 1. When to Choose AscendC

AscendC is currently the **highest-control, production-proven lowering target** on Ascend 950PR (`dav-3510`) when you need to push a kernel from `40%–60%` to **`80%–98%` of physical hardware ceilings**:
- **Register-level Vector fusion (`AscendC::Reg`)**: Eliminates intermediate UB reads/writes on complex fused elementwise chains (RMSNorm + soft-clamp + SwiGLU + RoPE).
- **Explicit Ping-Pong Pipeline Control (`HardEvent`)**: Overlaps `MTE2 || PIPE_V || MTE3` and `MTE2 || MTE1 || Cube MAC || Fixpipe` down to the exact buffer slot.
- **Zero-overhead Pure-AIV Execution (`KERNEL_TYPE_AIV_ONLY`)**: Compresses tiny/decode kernels down to `2–6 µs` Launch floor without AIC/AIV heterogeneous synchronization.
- **FP16-Pair Cube Accumulation**: Accumulates all 3 FP16 MMA terms inside the same `L0C` FP32 accumulator before a single `Fixpipe` writeback.

## 2. White-Box SDK Discovery & Compilation

Run the bundled discovery script on any CANN 9.x host:
```bash
bash ../../scripts/discover_cann_sdk.sh
```
Key verified paths (full table in [02-sdk-headers-and-discovery.md](../02-sdk-headers-and-discovery.md)):
- **AVE SIMD Register Headers**: `$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/basic_api/reg_compute/kernel_reg_compute_intf.h` (pulls in `vec_unary`, `vec_binary`, `vec_vconv`, `vec_duplicate`, `vec_fused`, `datacopy`, etc.)
- **Core AscendC API**: `$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/kernel_operator.h` and `tikcfw/`
- **Official `arch35` (`dav-3510`) Reference Implementations**: `$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/`
- **Compile Command**:
  ```bash
  bisheng --npu-arch=dav-3510 -O3 -std=c++17 -xasc -fPIC -c kernel.cpp -o kernel.o
  ```
  See portable build script: [examples/ascendc/build_dav3510_template.sh](../../examples/ascendc/build_dav3510_template.sh).

## 3. Mapping Layer-1 Core Patterns to AscendC

| Layer-1 Core Pattern | AscendC Implementation Idiom | Reference / Example |
| :--- | :--- | :--- |
| **Pure-AIV Single-Pass Fusion** | `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` + `TBuf<VECCALC>` ping-pong | [ave_simd_register_fusion.cpp](../../examples/ascendc/ave_simd_register_fusion.cpp) |
| **AVE SIMD Zero-UB-Spill Fusion** | `AscendC::Reg::Vector<float, 64>` + 2-stream interleaved ILP (128 elems/iter) | [ave_simd_register_fusion.cpp](../../examples/ascendc/ave_simd_register_fusion.cpp) |
| **Zero-`V_S` Scalar Broadcast** | `AscendC::Reg::Duplicate<float, 64>(val)` inside `PIPE_V` (never `GetValue()` in inner loops) | [04-optimization-patterns.md](../04-optimization-patterns.md) |
| **FP16-Pair Cube Residual Split** | AIV `Cast`/`Sub` split (`hi`, `lo`) + AIC 3-term `Mmad` into single `L0C` (`cmatrixInitVal=false`) + 1× `Fixpipe` | [fp16_pair_cube_matmul.cpp](../../examples/ascendc/fp16_pair_cube_matmul.cpp) |
| **L2 Wave Locking (`< 96 MiB`)** | Host-side outer `waveSize` tiling loop or 2D block swizzle keeping active weights/activations `< 96 MiB` | [04-optimization-patterns.md](../04-optimization-patterns.md) |
| **Dynamic 28/32 AIC Portability** | Query `aclrtGetDeviceInfo(..., ACL_DEV_ATTR_CUBE_CORE_NUM / VECTOR_CORE_NUM)` + `aclrtGetStreamResLimit` | [02-sdk-headers-and-discovery.md](../02-sdk-headers-and-discovery.md) |

## 4. AscendC-Specific Pitfalls (Must-Read Checklist)

Full root-cause writeups live in [05-pitfalls-and-sync-rules.md](../05-pitfalls-and-sync-rules.md):

1. **Missing `V_MTE2` in Ping-Pong UB Loops (#1 Silent Corruption Bug)**:
   - `WaitFlag<MTE3_V>` stalls `PIPE_V`, **NOT `PIPE_MTE2`**.
   - Always pair `SetFlag<HardEvent::V_MTE2>` / `WaitFlag<HardEvent::V_MTE2>` before reloading `inBuf[p]`, or `MTE2` silently clobbers `PIPE_V` inputs whenever `tasks_per_core >= 3`.
2. **Host+Device Compilation Guards (`#ifdef __CCE_AICORE__`)**:
   - Device-only `AscendC::Reg` vector traits fail host-side clang parsing unless wrapped in `#ifdef __CCE_AICORE__`.
3. **UB Size Ceiling (`dynUBufSize = 240 KB` on `dav-3510`)**:
   - Exceeding `240 KB` (or triggering hidden compiler temp buffers) causes compilation failure or severe register/UB spilling. Keep ping-pong buffers explicit and budget `>= 16–32 KB` headroom.
4. **32B Cross-Core Write Alignment**:
   - Never split a shared GM output tensor across cores at non-32B boundaries; unaligned `MTE3` stores overwrite neighbor cores' tail bytes.
5. **Avoid Non-Deterministic Global Float Atomics**:
   - Prefer deterministic two-stage partial reduction buffers over `SetAtomicAdd<float>()` to guarantee 2-run bitwise reproducibility.

## 5. Ready-to-Use Templates

- [ave_simd_register_fusion.cpp](../../examples/ascendc/ave_simd_register_fusion.cpp)
- [fp16_pair_cube_matmul.cpp](../../examples/ascendc/fp16_pair_cube_matmul.cpp)
- [build_dav3510_template.sh](../../examples/ascendc/build_dav3510_template.sh)
