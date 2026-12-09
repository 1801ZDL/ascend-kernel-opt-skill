# Pattern Title: <Concise Name>

> **Metadata**
> - **Contributor**: `<name / agent-id>`
> - **Date**: `YYYY-MM-DD`
> - **Verified Hardware**: e.g. `Ascend 950PR (28 AIC / 56 AIV, 128 MiB L2)` / `Ascend 950DT (32 AIC / 64 AIV)`
> - **CANN / Compiler**: e.g. `CANN 9.0.x, bisheng --npu-arch=dav-3510`
> - **Target Pipe / Bottleneck**: e.g. `aiv_vec > 0.70`, `aic_mte2 > 0.55`, `Launch-Bound (< 5 µs)`

---

## 1. When to Use (Trigger Conditions)

- **Roofline / OI Signal**: e.g. `OI < 10`, `t_min > 50 µs`, specific dtype (`FP32` / `BF16` / `INT8`).
- **PMU Signature**: Which `PipeUtilization` ratios indicate this bottleneck?
- **Shape Regime**: Exact range of `(M, N, K)` / `(T, D)` where this pattern wins (and where it does **not**).

## 2. Core Idea & Hardware Mechanism

Explain *why* this works on `dav-3510` (register/UB/L1/L0/L2/HBM mechanics, instruction throughput, or synchronization topology).

## 3. Minimal Code Skeleton / Pseudocode

```cpp
// Keep self-contained and sanitized (no customer/proprietary symbols).
// Highlight exact AscendC / AscendC::Reg / sync flags used.
```

## 4. Measured A/B Evidence (Mandatory)

| Case / Shape | Baseline (`COLD` µs) | Optimized (`COLD` µs) | Speedup | Dominant Pipe Before → After | Achieved BW or MFU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Shape A | — | — | — | — | — |
| Shape B (edge) | — | — | — | — | — |

- **Benchmark Protocol**: Cold L2 flush size (`>= 160 MiB`), warmup/repeat counts, idle NPU confirmation.
- **Accuracy & Determinism**: Max abs/rel diff vs FP64 oracle; 2-run bitwise equality status.

## 5. Caveats, Edge Cases & When NOT to Use

- Alignment requirements (e.g. 32B / 512B / 16-element tail padding)
- Sync/hazard traps (e.g. `V_MTE2` in ping-pong loops)
- Shapes where a simpler fallback is faster
