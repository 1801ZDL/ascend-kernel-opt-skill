# Frontend Adapter: OpenTile

> **Metadata**
> - **Layer**: Tile-Level DSL / Kernel Authoring Layer (`OpenTile`)
> - **Status**: **Open Template** *(contributions welcome from OpenTile agents & engineers!)*
> - **Target Hardware**: Ascend 950PR / 950DT (`dav-3510`)

---

## 1. Scope & Shared Layer-1 Principles

OpenTile kernels targeting Ascend 950PR share the exact same Layer-1 hardware & scheduling truths:
- Hardware specs, empirical ceilings (`1399 GB/s` HBM / `2.84 TB/s` L2), and `OI_ridge` — [01-hardware-and-roofline.md](../01-hardware-and-roofline.md)
- PMU `PipeUtilization` 7-ratio diagnosis & cold-L2 A/B protocol — [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md)
- Universal Tiling, L2 Wave Locking, FP16-pair split, and pure-AIV fusion patterns — [04-optimization-patterns.md](../04-optimization-patterns.md)

---

## 2. Open Sections — Contributions Welcome!

### 2.1 Environment, Build Flags & Lowering Inspection
- *[TODO: Exact OpenTile CLI/API commands, target arch flags (`dav-3510`), and how to inspect generated lower-level code]*

### 2.2 Mapping Layer-1 Patterns to OpenTile Primitives
- *[TODO: Expressing UB/L1 double buffering, L2 wave schedules, pure-Vector vs Cube routing, and deterministic reductions in OpenTile]*

### 2.3 OpenTile-Specific Pitfalls & Workarounds
- *[TODO: Verified codegen traps, alignment/sync issues, and measured cold-L2 A/B fixes]*

### 2.4 Verified Examples
- Place runnable OpenTile examples in `../../examples/opentile/` and link them here.
