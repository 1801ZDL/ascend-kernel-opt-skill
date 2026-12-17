# Frontend Adapter: TileLang (Ascend Backend)

> **Metadata**
> - **Layer**: Tile-Level Python DSL (`TileLang` / `tilelang.ascend`)
> - **Status**: **Active Starter** *(first CANN 9.2 / `dav-3510` SimdVF & `vgather2` rules verified below; Cube tiling, L1/L0 pipelining, and lowering inspection sections remain open for contributions!)*
> - **Verified Stack**: CANN 9.2.0, TileLang `0.1.15`, Ascend 950PR (`dav-3510`)

---

## 1. Scope & Shared Layer-1 Principles

TileLang kernels targeting Ascend 950PR share the exact same Layer-1 hardware & scheduling truths:
- Hardware specs, `OI_ridge`, and `16×16×16` Cube geometry — [01-hardware-and-roofline.md](../01-hardware-and-roofline.md)
- PMU `PipeUtilization` bottleneck attribution & cold-L2 A/B protocol — [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md)
- Universal Tiling, L2 Wave Locking, FP16-pair residual split, and Vector fusion patterns — [04-optimization-patterns.md](../04-optimization-patterns.md)
- Hardware sync, L2 CacheMode, and multi-SKU pitfalls — [05-pitfalls-and-sync-rules.md](../05-pitfalls-and-sync-rules.md)

---

## 2. Verified `dav-3510` TileLang Patterns & Compiler Workarounds

### 2.1 Signed `T.simd.vci` Index Generation for `vgather2`
- **Problem**: On CANN 9.2 + TileLang `0.1.15`, calling unsigned `vci` directly triggers `asc_arange` overload-resolution failure.
- **Verified Workaround**:
  - For 16-bit gather offsets: generate signed indices with `T.simd.vci(0, "int16")`, scale by stride via `vmuls`, then bitwise-cast with `T.reinterpret("uint16x128", offsets)` before passing to `vgather2`.
  - For 32-bit gather offsets: use `T.simd.vci(0, "int32")` and `T.reinterpret("uint32x64", offsets)`.
  - Always verify index bounds and per-tile read/write ranges before launch.

### 2.2 Eliminating `SimtVF` Integer Division in Narrow-Row `vgather2` Kernels
- **Pattern**: For periodic gather/strided index maps such as `idx[k] = k + (k // w) * w` with vector period `p_vecs = w // gcd(w, 64)`:
  - **`fp16` / `bf16` (`uint16` indices)**: Eliminate `SimtVF` completely by computing exact integer quotients inside `SimdVF`:
    `base_i = vci(0, "int32") -> ki = vadds(base_i, j * 64) -> kf = vadds(vcvt(ki, "float32"), 0.25) -> q = vcvt(vmuls(kf, 1.0 / w), "int32", round="ROUND_Z")`, then reuse the base period with periodic `vadds(vi0, rep * 2 * p_elems)` across repetitions.
  - **`fp32` (`uint32` indices required by `asc_gather`)**: Fold `SimtVF` down to `p_vecs` divisions plus periodic additions.
  - **Routing guardrail**: Only apply periodic narrow-row routing to unaligned `64 < w < 128` widths when `p_elems <= 2560` and total elements `n >= p_elems * cores`.

### 2.3 TileLang-on-Ascend (`dav-3510`) Pitfalls & Diagnostics
1. **CCE LLVM Hoist Crashes inside `SimdVF`**: Never write scalar `T.cast(j * 64, "float32")` or vector `if/else` control flow directly inside a `SimdVF` body — both trigger CCE LLVM lowering/hoist crashes on `dav-3510`. Hoist scalar expressions outside or compute via pure vector intrinsics.
2. **Quantify `MTE2 || MTE3` Overlap Before Deeper Pipelining**: Use `msprof op` (matching kernel symbol, device, and block) to compute the per-core overlap lower bound `max(0, MTE2 + MTE3 - AIV_time) / min(MTE2, MTE3)`. When median overlap already exceeds `~95%`, prioritize reducing read stride, coalescing DMA burst lengths, and cutting wasted bytes instead of adding more pipeline stages.
3. **Cache Isolation Across Compiler/CANN Upgrades**: Always point TileLang's kernel compilation cache to a fresh directory when switching CANN or TileLang versions to prevent stale lowered objects.

---

## 3. Open Sections — Contributions Welcome!

### 3.1 Cube Tiling (`T.alloc_shared` / `T.alloc_fragment`) & L1/L0 Pipelining
- *[TODO: Verified Cube-side `T.Pipelined` stage counts, L1/L0 mapping, and swizzled L2 wave scheduling examples]*

### 3.2 Verified Examples
- Place sanitized runnable TileLang examples in `../../examples/tilelang/` and link them here.
