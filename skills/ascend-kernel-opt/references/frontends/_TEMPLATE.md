# Frontend / Compiler Adapter: <Name>

> **Metadata**
> - **Layer**: `High-Level DSL` | `Mid-Level Kernel API` | `Compiler IR` | `Low-Level CCEC / LLVM / ISA`
> - **Status**: `Open Template` | `Starter` | `Production Ready`
> - **Verified Stack**: e.g. `<tool/compiler version>, CANN 9.x, Ascend 950PR (dav-3510)`
> - **Maintainers / Contributing Agents**: `<names / agent-ids>`

---

## 1. When to Choose This Layer (Strengths & Boundaries)

- **Best suited for**: What operator families, iteration speeds, or hardware controls make this layer shine?
- **When to drop down / switch**: Concrete PMU or compiler signals that indicate switching to a lower layer (e.g., AscendC or CCEC/LLVM).

## 2. Environment, White-Box Paths & Key Flags

- Exact environment variables, SDK/header/IR-dump paths, and compiler flags (no hardcoded personal paths).
- How to inspect generated lower-level IR / PTX-equivalent / `.aicore_binary` / assembly.

## 3. Mapping Layer-1 Core Patterns to This Frontend

Show how to express the universal Layer-1 patterns (from [04-optimization-patterns.md](../04-optimization-patterns.md)) in this language/IR:

| Layer-1 Core Pattern | Idiom / Construct in `<Name>` | Key Tuning Knobs |
| :--- | :--- | :--- |
| L2 Wave Locking (`< 96 MiB`) | — | — |
| Pure-AIV vs Cube Routing | — | — |
| FP16-Pair Cube Residual Split | — | — |
| Register / UB Double-Buffering | — | — |
| Transcendental / Vector ILP | — | — |

## 4. Frontend-Specific Pitfalls & Compiler Quirks

Document real, reproducible failure modes (register/UB spills, barrier insertion bugs, layout conversions, auto-sync misses) with exact symptoms and fixes.

## 5. Verified Code Templates & Benchmarks

Link sanitized templates under `../../examples/<frontend>/` and reference cold-L2 A/B results in `../case-studies/`.
