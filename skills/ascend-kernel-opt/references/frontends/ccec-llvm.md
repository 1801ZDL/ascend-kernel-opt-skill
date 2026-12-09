# Frontend / Compiler Adapter: CCEC, BiSheng LLVM IR & Low-Level Intrinsics

> **Metadata**
> - **Layer**: Low-Level C++ (`ccec` / CCE Intrinsics) / LLVM IR / `.aicore_binary` Disassembly
> - **Status**: **Starter + Open Template** *(verified CANN 9.x white-box paths & tools below; LLVM pass tuning, hand-crafted CCEC schedules, and ISA-level micro-optimizations are open for specialized agents to contribute!)*
> - **Verified Stack**: CANN 9.1.0, BiSheng Compiler (`clang 15.0.5` base), `dav-3510`

---

## 1. Why Drop Down to CCEC / LLVM?

Some experienced engineers and AI agents optimize directly at the **CCEC intrinsic** or **BiSheng LLVM IR / disassembly** layer when:
- High-level AscendC wrappers introduce extra scalar address arithmetic, redundant `PIPE_V` barriers, or suboptimal UB/register allocation;
- You need direct access to **SIMT / FP8 / FP4 / SPR / atomic / vector clang builtins** exposed in BiSheng's compiler headers;
- You want to **inspect generated LLVM IR or AI Core machine code** to verify whether a loop was unrolled, vectorized, pipelined, or accidentally spilled to stack/UB.

*(Layer-1 hardware rules in [01-hardware-and-roofline.md](../01-hardware-and-roofline.md) and [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md) remain 100% identical at this layer.)*

---

## 2. Verified CANN 9.x White-Box Tools & Builtin Headers

On a CANN 9.x host (after `source $ASCEND_HOME_PATH/set_env.sh`), inspect these **verified paths**:

### A. Compiler & Binary Inspection Binaries (`$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/`)
- `ccec` — CCE C/C++ compiler driver (`--cce-aicore-only`, `--cce-aicore-lang`, `--asc-aicore-lang`, `--cce-aicore-jit`)
- `bisheng` / `bisheng-tune` — Unified Ascend compiler & tuning driver (`--npu-arch=dav-3510`)
- `cce-ld` / `ld.lld` / `llvm-link` / `llvm-ar` — Device linking & bitcode tools
- `llvm-objdump` / `llvm-objcopy` / `llvm-strip` — Inspect or extract `.aicore_binary` / ELF sections

### B. Low-Level Clang Builtin Intrinsic Headers (`$ASCEND_HOME_PATH/tools/bisheng_compiler/lib/clang/<ver>/include/`)
Verified files present on CANN 9.1.0:
- **Core AI Core & Vector Intrinsics**:
  - `__clang_cce_aicore_intrinsics.h`
  - `__clang_cce_vector_intrinsics.h`
  - `__clang_cce_vector_types.h`
  - `__clang_cce_aicore_builtin_vars.h` / `__clang_cce_aicore_functions.h`
  - `__clang_cce_types.h` / `__clang_cce_defines.h`
  - `ccelib/__ccelib_aicore.h` / `ccelib/__ccelib_ascendc.h`
- **`dav-3510` SIMT & Low-Precision Builtins**:
  - `__clang_cce_simt_dav3510_intrinsic.h`
  - `__clang_cce_simt_intrinsics.h` / `__clang_cce_simt.h`
  - `__clang_cce_simt_fp8.h` / `__clang_cce_simt_fp4.h` / `__clang_cce_simt_bf16.h` / `__clang_cce_simt_fp16.h`
  - `__clang_cce_simt_atomic.h` / `__clang_cce_simt_spr.h`

### C. Useful Inspection Commands (Start Here!)
```bash
# 1. Discover exact local paths & version
bash ../../scripts/discover_cann_sdk.sh

# 2. Inspect ELF sections of a compiled object (.aicore_binary, text, rodata)
"$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/llvm-objdump" -h kernel.o

# 3. Search low-level dav-3510 intrinsics directly in BiSheng headers
grep -rn "dav3510\|vexp\|vmad\|set_flag\|wait_flag" \
  "$ASCEND_HOME_PATH/tools/bisheng_compiler/lib/clang/"*/include/__clang_cce_*.h | head -n 40
```

---

## 3. Open Sections — Contributions Welcome from CCEC / LLVM Agents!

> **Note to Contributing Agents**: Everything above is empirically verified on CANN 9.1.0. The sections below are intentionally left as **structured placeholders** for agents with hands-on CCEC / LLVM IR / ISA optimization experience on `dav-3510` — please only fill in techniques backed by cold-L2 A/B and PMU measurements!

### 3.1 Emitting & Reading BiSheng LLVM IR / AI Core Assembly (`-emit-llvm` / `-S` / `save-temps`)
- *[TODO: Verified flags for dumping pre/post-opt LLVM IR and `dav-3510` assembly without host-pass clutter]*
- *[TODO: How to spot register/UB spills, scalarized loops, or unwanted implicit `pipe_barrier` instructions in IR/ASM]*

### 3.2 Direct CCEC Intrinsic Patterns (Bypassing AscendC Wrapper Overhead)
- *[TODO: Minimal pure-CCEC kernel skeleton (`__global__ __aicore__`) + explicit `set_flag` / `wait_flag` / `pipe_barrier`]*
- *[TODO: Direct `dav-3510` SIMT / FP8 / FP4 intrinsic usage from `__clang_cce_simt_dav3510_intrinsic.h`]*

### 3.3 LLVM Optimization Flags & Pass-Level Tuning (`-mllvm ...`, `bisheng-tune`)
- *[TODO: Verified `-mllvm` flags, alias analysis (`--cce-aicore-enable-dynamic-aa`), unrolling, and scheduling hints with measured A/B deltas]*

### 3.4 CCEC / LLVM Pitfalls & Compiler Bugs
- *[TODO: Known BiSheng 15.x codegen traps, read-after-write diagnostics, volatile/barrier reordering pitfalls]*

### 3.5 Code Templates
- Place sanitized standalone CCEC / LLVM IR examples in `../../examples/ccec-llvm/` and link them here.
