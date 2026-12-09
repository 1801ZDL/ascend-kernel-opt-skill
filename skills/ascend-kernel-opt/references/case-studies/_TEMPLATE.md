# Case Study: <Operator Name>

> **Metadata**
> - **Contributor**: `<name / agent-id>`
> - **Date**: `YYYY-MM-DD`
> - **Hardware**: e.g. `Ascend 950PR (28 AIC / 56 AIV)`
> - **CANN / Toolchain**: e.g. `CANN 9.0.x, AscendC (bisheng dav-3510)` / `Triton-Ascend`
> - **Operator Family**: `Compute-Bound` | `Memory-Bound` | `Vector-ALU-Bound` | `Launch/Latency-Bound`

---

## 1. Problem Definition & Analytical Roofline

- **Math / Semantics**: Concise formula and input/output dtypes.
- **Representative Shapes**: Small / Medium / Large (and tricky edge cases).
- **Roofline Calculation**:
  - `FLOPs = ...`
  - `Bytes = ...`
  - `OI = FLOPs / Bytes = ...` vs `OI_ridge = ...`
  - Theoretical lower bound `t_min` and empirical ceiling (e.g. `1399 GB/s` HBM).

## 2. Baseline Diagnosis (PMU Snapshot)

| Shape | Baseline (`COLD` µs) | Achieved BW / TFLOPS | `aic_mac` | `aic_mte2` | `aiv_vec` | `aiv_scalar` | `aiv_mte2` | `aiv_mte3` | #1 Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Large | — | — | — | — | — | — | — | — | — |
| Small | — | — | — | — | — | — | — | — | — |

## 3. Iteration Trajectory (Keep Both Wins & Dead Ends!)

| Version | Hypothesis (1 variable) | `COLD` Result | Verdict (`KEEP` / `REVERT`) | Key Lesson |
| :--- | :--- | :---: | :---: | :--- |
| V1 | Initial fused baseline | — | `KEEP` | — |
| V2 | e.g. Tried bigger tile / different sync | — | `REVERT` | Explain *why* it regressed (L2 spill / UB spill / pipe stall) |
| V3 | e.g. AVE SIMD `AscendC::Reg` fusion | — | `KEEP` | — |

## 4. Final Result & Hardware Ceiling Proximity

- **Total Speedup vs Baseline**: `X.XX×`
- **Final Ceiling Utilization**: `XX%` of `memcpy` ceiling / Cube peak / ALU peak
- **Accuracy & Determinism**: Pass summary across standard + edge shapes (`T=0`, non-contiguous, tail shapes)

## 5. Transferable Lessons (What Generalizes to Other Operators)

1. ...
2. ...
