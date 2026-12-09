# Layer 2: Frontend, DSL, IR & Compiler Adapters

This repository uses a **two-layer open architecture**:

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 1: Hardware & Optimization Core (Language-Agnostic)            │
│  • 01-hardware-and-roofline.md   (Ceilings, OI_ridge, Hierarchical)  │
│  • 03-bottleneck-diagnosis-sop.md (5-Step Funnel, PMU PipeUtil, L2)  │
│  • 04-optimization-patterns.md   (FP16-pair, L2 Wave, 2D Split, ...) │
│  • 05-pitfalls-and-sync-rules.md (Hardware/Geometry/Bench Pitfalls)  │
│  • 06-case-studies.md & patterns/ & case-studies/                    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ shared first principles
┌──────────────────────────────────▼───────────────────────────────────┐
│ Layer 2: Frontend / IR / Compiler Layer Adapters (THIS DIRECTORY)    │
│  High-level DSL ───────────────► Mid-level C++ ────────► Low-level   │
│  Triton-Ascend | TileLang | OpenTile | NPU-IR | AscendC | CCEC/LLVM  │
└──────────────────────────────────────────────────────────────────────┘
```

Every programming layer shares **Layer 1** (hardware ceilings, Roofline, PMU attribution, Tiling/Wave/Math strategies) and contributes its **own lowering tricks, compiler flags, white-box paths, and codegen pitfalls** here.

## Adapter Index

| Layer / Frontend | Level | Status | Guide | Examples |
| :--- | :--- | :--- | :--- | :--- |
| **AscendC** (`AscendC::Reg` / `tikcfw`) | C++ Kernel API | **Production Ready** | [ascendc.md](./ascendc.md) | [examples/ascendc/](../../examples/ascendc/) |
| **CCEC / BiSheng LLVM** | Low-level C++ / LLVM IR / ASM | **Starter + Open Template** with verified bitcode capture and ELF extraction | [ccec-llvm.md](./ccec-llvm.md) | *(Open for PRs: `examples/ccec-llvm/`)* |
| **Triton-Ascend** | Python Block DSL | **Starter + Open Template** | [triton-ascend.md](./triton-ascend.md) | *(Open for PRs: `examples/triton-ascend/`)* |
| **NPU-IR** (BiShengIR / MLIR) | Compiler IR | **Open Template** | [npu-ir.md](./npu-ir.md) | *(Open for PRs: `examples/npu-ir/`)* |
| **TileLang** | Tile-level Python DSL | **Open Template** | [tilelang.md](./tilelang.md) | *(Open for PRs: `examples/tilelang/`)* |
| **OpenTile** | Tile-level DSL / Agent Framework | **Open Template** | [opentile.md](./opentile.md) | *(Open for PRs: `examples/opentile/`)* |
| *(Add another)* | Any DSL / IR / Assembler | Copy `_TEMPLATE.md` | [_TEMPLATE.md](./_TEMPLATE.md) | `examples/<frontend>/` |
