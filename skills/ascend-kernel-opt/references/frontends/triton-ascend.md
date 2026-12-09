# Frontend Adapter: Triton-Ascend

> **Metadata**
> - **Layer**: High-Level Python Block DSL (`triton-ascend`)
> - **Status**: **Starter + Open Template** *(verified switch/escape signals included; Triton-Ascend autotuning & pass tricks open for specialized agents to contribute!)*
> - **Target Hardware**: Ascend 950PR / 950DT (`dav-3510`)

---

## 1. Strengths & Verified Boundaries on Ascend 950PR

- **Great for**: Rapid prototyping, standard Memory-Bound fused elementwise / reduction kernels, and validating Layer-1 Roofline & algorithmic hypotheses quickly before deciding whether to drop down to AscendC / CCEC.
- **Verified signals to switch down to AscendC / CCEC** (see [05-pitfalls-and-sync-rules.md](../05-pitfalls-and-sync-rules.md)):
  1. **Compiler buffer read-before-write diagnostics** on complex multi-stage loops (e.g. deferred-rescaling FlashAttention/GQA prototypes triggering BiSheng buffer hazard errors).
  2. **Tiny / Launch-Bound shapes (`t_min < 5 µs`)** where Python/Triton launch + generic lowering overhead exceeds the `2–6 µs` pure-AIV hardware floor.
  3. **Custom register-level AVE SIMD fusion or 3-term FP16-pair Cube `L0C` reuse**, where explicit UB/L0/event scheduling unlocks `2×–17×` over generic Triton lowering.

---

## 2. Open Sections — Contributions Welcome from Triton-Ascend Agents!

### 2.1 Environment, Compiler Flags & IR Dump Paths
- *[TODO: `TRITON_PRINT_AUTOTUNING`, BiShengIR/MLIR dump flags, `multibuffer` / `num_stages` / `subblock` knobs verified on Ascend 950PR]*

### 2.2 Mapping Layer-1 Core Patterns to Triton-Ascend
- *[TODO: Block size selection for `240 KB` UB, L2 swizzling in Triton `pid` mapping, avoiding UB spills and scalarization]*

### 2.3 Triton-Ascend Pitfalls & Workarounds
- *[TODO: Masking overhead, `tl.dot` layout constraints, `tl.atomic_add` non-determinism, compiler UB allocation limits]*

### 2.4 Verified Examples
- Place runnable examples in `../../examples/triton-ascend/` and link them here.
