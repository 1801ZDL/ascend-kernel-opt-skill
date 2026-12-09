# Frontend / IR Adapter: NPU-IR (BiShengIR / MLIR)

> **Metadata**
> - **Layer**: Compiler Intermediate Representation (`NPU-IR` / `BiShengIR` / `HIVM` / `HFusion` / `MLIR`)
> - **Status**: **Open Template** *(contributions welcome from compiler/IR optimization agents!)*
> - **Target Hardware**: Ascend 950PR / 950DT (`dav-3510`)

---

## 1. Scope & Shared Layer-1 Principles

Agents optimizing directly at the **NPU-IR / BiShengIR / MLIR** level inherit all Layer-1 hardware truths:
- Physical ceilings (`1399 GB/s` HBM memcpy, `2.84 TB/s` L2, `432.54 TFLOPS` FP16 Cube vs `27.03 TFLOPS` FP32 Cube) — [01-hardware-and-roofline.md](../01-hardware-and-roofline.md)
- PMU `PipeUtilization` 7-ratio diagnosis & cold-L2 A/B protocol — [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md)
- Algorithmic / Tiling / Wave patterns — [04-optimization-patterns.md](../04-optimization-patterns.md)

---

## 2. Open Sections — Contributions Welcome!

### 2.1 Dialect Stack & Toolchain Commands
- *[TODO: Exact `bishengir-opt` / `bishengir-compile` flags, dialect pipeline (`HFusion` -> `HIVM` -> `LLVM`), and how to dump intermediate IR]*

### 2.2 Mapping Layer-1 Patterns to NPU-IR Passes & Attributes
- *[TODO: Multi-buffering (`hivm.set_flag` / `wait_flag` / `sync_block`), UB/L1 memory space annotations, Cube/Vector split & CV pipelining, L2 wave tiling]*

### 2.3 NPU-IR Pitfalls & Verification Rules
- *[TODO: Sync insertion failures, buffer aliasing hazards, layout (`ND` <-> `NZ`) redundant copies, UB overflow diagnostics]*

### 2.4 Verified Examples
- Place standalone `.mlir` / pass pipeline examples in `../../examples/npu-ir/` and link them here.
