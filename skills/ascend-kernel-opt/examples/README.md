# Code & Build Templates (Organized by Frontend / Compiler Layer)

Each subdirectory holds sanitized, self-contained templates for one Layer-2 frontend or compiler layer:

| Subdirectory | Layer | Status |
| :--- | :--- | :--- |
| [ascendc/](./ascendc/) | AscendC (`AscendC::Reg` AVE SIMD, FP16-pair Cube, `dav-3510` build script) | **Production Ready** |
| `ccec-llvm/` | Direct CCEC intrinsics / BiSheng LLVM IR / disassembly scripts | *Open for PRs* |
| `triton-ascend/` | Triton-Ascend Python kernels | *Open for PRs* |
| `npu-ir/` | NPU-IR / BiShengIR `.mlir` & pass pipelines | *Open for PRs* |
| `tilelang/` | TileLang Ascend kernels | *Open for PRs* |
| `opentile/` | OpenTile kernels | *Open for PRs* |
