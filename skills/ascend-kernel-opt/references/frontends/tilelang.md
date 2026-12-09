# Frontend Adapter: TileLang (Ascend Backend)

> **Metadata**
> - **Layer**: Tile-Level Python DSL (`TileLang`)
> - **Status**: **Open Template** *(contributions welcome from TileLang agents & engineers!)*
> - **Target Hardware**: Ascend 950PR / 950DT (`dav-3510`)

---

## 1. Scope & Shared Layer-1 Principles

TileLang kernels targeting Ascend 950PR share the exact same Layer-1 hardware & scheduling truths:
- Hardware specs, `OI_ridge`, and `16×16×16` Cube geometry — [01-hardware-and-roofline.md](../01-hardware-and-roofline.md)
- PMU `PipeUtilization` bottleneck attribution & cold-L2 A/B protocol — [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md)
- Universal Tiling, L2 Wave Locking, FP16-pair residual split, and Vector fusion patterns — [04-optimization-patterns.md](../04-optimization-patterns.md)

---

## 2. Open Sections — Contributions Welcome!

### 2.1 Environment, Compilation & Lowered Code Inspection
- *[TODO: TileLang Ascend backend install/env vars, how to inspect lowered AscendC / CCEC / NPU-IR output]*

### 2.2 Mapping Layer-1 Patterns to TileLang Primitives
- *[TODO: `T.alloc_shared` / `T.alloc_fragment` mapping to L1/L0/UB, `T.Pipelined` stage counts, Cube vs Vector core partitioning, swizzled L2 wave scheduling]*

### 2.3 TileLang-on-Ascend Pitfalls & Tuning Tips
- *[TODO: Known lowering bottlenecks, UB budget mismatches (`240 KB`), alignment constraints, when to drop to AscendC/CCEC]*

### 2.4 Verified Examples
- Place runnable TileLang examples in `../../examples/tilelang/` and link them here.
