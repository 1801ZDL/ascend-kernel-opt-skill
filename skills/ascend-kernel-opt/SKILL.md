---
name: ascend-kernel-opt
description: >-
  Optimize deep-learning kernels on Huawei Ascend NPUs (starting with Ascend 950PR / 950DT,
  dav-3510) to approach physical hardware ceilings in 5-15 disciplined iterations instead of
  100+. Built on a two-layer open architecture: a language-agnostic hardware/Roofline/PMU
  methodology core plus pluggable frontend/compiler adapters (AscendC ready; CCEC/LLVM,
  Triton-Ascend, NPU-IR, TileLang, and OpenTile open for community/agent extensions).
---

# Ascend Kernel Optimization Skill (`dav-3510` / Two-Layer Open Architecture)

Drive Ascend 950PR / 950DT (`dav-3510`) kernels to **80%–98% of physical hardware ceilings** in **5–15 disciplined iterations** — regardless of whether you write **AscendC, CCEC/LLVM, Triton-Ascend, NPU-IR, TileLang, or OpenTile**.

> **Core Philosophy**: Separate **hardware first principles (Layer 1, language-agnostic)** from **DSL/compiler lowering mechanics (Layer 2, pluggable)**. Always follow the **5-Step Diagnostic Funnel** (`Roofline -> Cold L2 Bench -> PMU PipeUtilization -> Single-Variable A/B -> Ceiling Stop Rule`) and enforce strict FP64 accuracy + bitwise determinism on every version.

---

## Quick Decision Map (Progressive Disclosure)

Load **only** the reference document(s) needed for your current phase and programming layer:

### Layer 1: Hardware & Methodology Core (Language-Agnostic)
| Phase / Problem | Reference Document / Tool |
| :--- | :--- |
| Hardware specs, empirical ceilings, Roofline / OI / `OI_ridge` / HFU / Hierarchical Roofline | [01-hardware-and-roofline.md](./references/01-hardware-and-roofline.md) & [check_roofline.py](./scripts/check_roofline.py) |
| Diagnose bottlenecks from `msprof` / `torch_npu.profiler` `PipeUtilization` + symptom→action matrix | [03-bottleneck-diagnosis-sop.md](./references/03-bottleneck-diagnosis-sop.md) & [profile_pipe_utilization.py](./scripts/profile_pipe_utilization.py) |
| Universal algorithmic/tiling patterns (FP16-pair Cube, L2 wave lock, pure-AIV decode, 6-op BF16 tanh, 2D balance) | [04-optimization-patterns.md](./references/04-optimization-patterns.md) & [patterns/](./references/patterns/README.md) |
| Hardware/geometry/sync/benchmark pitfalls (`16×16×16` padding, `einsum` BMM vs GEMM, `V_MTE2` races, warm-only traps) | [05-pitfalls-and-sync-rules.md](./references/05-pitfalls-and-sync-rules.md) |
| Real-world benchmarks & iteration post-mortems (10 CANNBench operators + L3 fused iHC V1→V10) | [06-case-studies.md](./references/06-case-studies.md) & [case-studies/](./references/case-studies/README.md) |
| **Team Live KB, Harness & Multi-Agent Sync** (real-time shared KB MCP, deterministic ABBA/rollback harness, NPU lock) | [07-team-live-kb.md](./references/07-team-live-kb.md), [eval_harness.py](./scripts/eval_harness.py), [with_npu_lock.sh](./scripts/with_npu_lock.sh) |

### Layer 2: Frontend, DSL, IR & Compiler Adapters
| Target Layer | Reference Document / Discovery Tool |
| :--- | :--- |
| White-box CANN 9.x SDK & compiler discovery (headers, `reg_compute`, `arch35`, `ccec`/LLVM builtins) | [02-sdk-headers-and-discovery.md](./references/02-sdk-headers-and-discovery.md) & [discover_cann_sdk.sh](./scripts/discover_cann_sdk.sh) |
| **AscendC** *(Production Ready)* — `AscendC::Reg` AVE SIMD, `HardEvent` ping-pong, `dav-3510` templates | [frontends/ascendc.md](./references/frontends/ascendc.md) & [examples/ascendc/](./examples/ascendc/) |
| **CCEC / BiSheng LLVM** *(Starter + Open Template)* — `ccec`, `llvm-objdump`, `__clang_cce_*` builtins | [frontends/ccec-llvm.md](./references/frontends/ccec-llvm.md) |
| **Triton-Ascend / NPU-IR / TileLang / OpenTile** *(Open Templates)* | [frontends/README.md](./references/frontends/README.md) |

---

## Mandatory 5-Step Optimization Procedure

### Step 0: Environment & Hardware Preflight (Run Once)
1. Source CANN environment and isolate an idle NPU (`export ASCEND_RT_VISIBLE_DEVICES=<idle_id>`). Never touch busy NPUs shared by other jobs.
2. Probe compiler, white-box headers, CCEC/LLVM tools, and physical AIC/AIV core counts (950PR: 28 or 32 AIC / 56 or 64 AIV; 950DT: 32 AIC / 64 AIV):
   ```bash
   bash ./scripts/discover_cann_sdk.sh
   ```
3. Measure the card's **real sustained HBM `memcpy` ceiling** (`~1399 GB/s` on 28-AIC 950PR vs `1.60 TB/s` nominal; L2 copy `~2.84 TB/s`):
   ```bash
   python3 ./scripts/probe_hbm_ceiling.py
   ```

### Step 1: Analytical Roofline First (Before Writing Optimization Code)
Compute semantic `FLOPs`, minimal `Bytes`, and `OI = FLOPs / Bytes` via [check_roofline.py](./scripts/check_roofline.py):
- **Cube FP16/BF16**: `432.54 TFLOPS` (`32 AIC @ 1.65 GHz`) → `OI_ridge = 270.3 FLOP/Byte`
- **Cube Native FP32**: `27.03 TFLOPS` (**16× slower than FP16!**) → `OI_ridge = 16.9 FLOP/Byte`
- **Vector FP32 FMA / ALU**: `27.03 TFLOPS` / `13.52 TOPS` (`64 AIV @ 1.65 GHz`) → `OI_ridge = 16.9 / 8.45 FLOP/Byte`

Immediate architectural routing rules (valid in **any** DSL/IR):
1. **Tiny shapes (`t_min < 3–5 µs`)**: **Launch-Bound**. Eliminate multi-kernel launches, avoid AIC/AIV `SyncAll`, prefer pure-AIV UB-resident kernels.
2. **Low-OI or unmergeable small-axis BMM (`OI < 8–16` AND outer axis `< 16`, e.g. `einsum("tkd,tid->tki")`)**: **Ditch Cube, fuse on pure Vector!**
3. **Compute-Bound FP32 Matmul/Conv (`OI > 16.9`)**: **Apply FP16/BF16-pair residual splitting** (`A = A_hi + A_lo`, `B = B_hi + B_lo`) to unlock `5.3×–8×` net Cube throughput via FP16 MAC + FP32 accumulation.
4. **Memory-Bound (`OI < OI_ridge`)**: Fuse into **1 HBM pass**, lock active working set `< 75–96 MiB` inside the `128 MiB` L2 cache (`waveSize`), and coalesce `>= 1–2 KB` contiguous DMA bursts.

### Step 2: Build a Rock-Solid Correctness & Cold-Benchmark Harness
- Lock down an **independent FP64 oracle** + reference baseline + **bitwise determinism check** (2 identical runs; avoid non-deterministic global float atomics).
- Benchmark with **L2 Cache Flush (`COLD`, `>= 160 MiB` dummy zeroing)** alongside `WARM` timings. Never trust warm-only numbers for large tensors!

### Step 3: Profile Hardware Pipes (`PipeUtilization`) — Kill the #1 Bottleneck Only
Run [profile_pipe_utilization.py](./scripts/profile_pipe_utilization.py) (live NPU or offline `--csv kernel_details.csv`) and inspect the 7 key PMU ratios:
- `aiv_vec > 0.70` → **Vector compute bound**: register-level fusion (e.g. `AscendC::Reg`), simplify `tanh`/`sigmoid`/`exp`/`div`, 2-stream ILP.
- `aic_mte2 > 0.50` & `aic_mac` low → **Cube weight/input read bound**: enlarge `mTile`/`nTile` for reuse, keep Fractal-NZ weights L1/L2-resident, double-buffer L1/L0.
- `aiv_mte2/mte3 > 0.65` & BW `<< memcpy` → **Small-burst or L2 thrashing**: sweep `waveSize` (`< 96 MiB`), merge bursts (`14 KB -> 28–56 KB`), cut redundant HBM passes.
- `aiv_scalar > 0.25` → **Scalar / `V_S` stall bound**: batch into 64-lane vectors, broadcast scalars inside `PIPE_V`.
- **All pipes `< 0.45`** → **Bubbles / load imbalance / sync overhead**: overlap `MTE2 || PIPE_V || MTE3`, remove `SyncAll`, switch to 2D/stream partitioning.

### Step 4: One-Variable Controlled A/B + Strict Validation
Change **one hypothesis at a time**, verify 100% accuracy (including edge shapes: `T=0`, strided/non-contiguous, large `K`, tail remainders) + bitwise determinism, and accept **only** if same-card `COLD` median improves without regressing sibling shapes. For unattended loops, delegate judgment & automatic rollback to [eval_harness.py](./scripts/eval_harness.py) (with [with_npu_lock.sh](./scripts/with_npu_lock.sh)).

### Step 5: Know When to Stop (Hardware Ceiling Check)
Stop polishing the hot loop once the dominant pipe hits realistic physical ceilings:
- Cube-Bound: `MFU >= 83%–95%` (or FP32 FP16-pair `MFU >= 300%–900%`)
- Memory-Bound (large): achieved BW `>= 80%–95%` of card `memcpy` ceiling (or L2-resident `MBU > 100%`)
- Vector-ALU-Bound (transcendentals): `>= 75%–88%` of ALU peak (`13.52 TOPS`)
- Tiny shapes (`t_min < 2 µs`): latency compressed to `2–6 µs` Launch floor (`10–15 µs` for multi-stage fused ops).

---

## Live Team Experience Sync (When Connected to Team KB MCP or `ASCEND_KB_REPO`)

If `kb_*` MCP tools are available (or `ASCEND_KB_REPO` is configured for `./scripts/kb_sync.py`), treat the team KB as shared real-time memory across all teammates' agents:
- **Before Step 0 / starting an operator**: Call `kb_playbook(frontend=...)` (1-call live recipe sheet) + `kb_recent(hours=24)` + `kb_board(action="read", operator=...)` to inherit teammates' proven methods and skip dead ends.
- **Heartbeat sync during long loops (every 3–5 iterations or before a new hypothesis)**: Re-call `kb_board(action="read", operator=...)` + `kb_recent(hours=2)` (auto-pulls team KB, safely fast-forwards a clean public skill repo, and surfaces `repo_updates` if your companion kernel repo's `origin/main` advanced — rebase/inspect at a clean checkpoint, never force-pull over dirty work).
- **At Step 3 (bottleneck or compiler/accuracy error)**: Call `kb_playbook(frontend=..., bottleneck=...)` or `kb_search(query=<pipe or error>)` (returns `actionable_recipe`, `cross_operator_cards`, and `board_hints` inline — rarely needs multiple `kb_get` calls).
- **After Step 4 (verified result)**:
  - Iterative tuning on the same operator → overwrite `kb_board(action="update", ...)` (1 file per author; don't emit a card for every minor tweak).
  - Confirmed milestone `COLD` speedup (`>= 3%` or new DSL unlock, `accuracy_pass=true`) → `kb_publish(type="win", trigger_bounds=..., anti_conditions=..., general_principle=..., actionable_recipe=..., ...)` (all 4 quality fields are hard-gated to prevent blind regression & operator coupling; pass `supersedes=["<old_card_id>"]` when replacing an older card, as near-duplicates are auto-flagged).
  - Disproven hypothesis / regression (`>= 2` iterations) → `kb_publish(type="dead_end", ...)` (saves every teammate tokens).
  - CANN / BiSheng / TileLang / sync hazard + workaround → `kb_publish(type="pitfall"|"compiler_trick", ...)`.
  - Reproduced or refuted a teammate's card → `kb_verify(card_id=..., verdict="reproduced"|"disputed"|"obsolete", ...)`. Never include personal paths or tokens.

---

## Host-Agnostic Multi-Agent Escalation (Strict Thresholds Only)

Default to a **single agent** for routine tuning or single-file fixes. Engage your host's native parallel subagent / workflow / team mechanism **only when at least one strict task threshold holds**:
1. **`>= 2` orthogonal optimization tracks**: competing architectures/DSL lowerings (e.g., Pure-AIV vs Cube+Vector, or AscendC/CCEC vs TileLang/Triton) or disjoint shape regimes that edit isolated files/copies cleanly.
2. **`>= 4` distinct slow shapes or profiling traces** needing parallel PMU `PipeUtilization`, IR/ASM, or root-cause triage.
3. **Optimization plateau**: `>= 3` consecutive rejected/flat iterations (`< 1%` net gain) while the dominant pipe remains `>= 15%` below its Roofline hardware ceiling — branch 2–3 orthogonal hypotheses instead of micro-tuning a local optimum.
4. **Tiered offloading**: delegate mechanical cold builds, exhaustive edge/determinism sweeps, or large log parsing to a faster/lighter worker while the primary model focuses on root-cause diagnosis and kernel redesign.
- **Parallel Safety**: Give each code-editing worker an isolated branch/worktree/copy, run on-device Cold-L2 benchmarks through [with_npu_lock.sh](./scripts/with_npu_lock.sh) / [eval_harness.py](./scripts/eval_harness.py) (CPU builds stay parallel; device timing is serialized), and publish dead ends via Team KB MCP immediately.

---

## Hard Guardrails (Never Violate)

1. **Dynamic core queries for portability**: Query active AIC/AIV counts at runtime (`aclrtGetDeviceInfo` / `aclrtGetStreamResLimit`) so kernels scale cleanly across 950PR (28/32 AIC) and 950DT (32 AIC).
2. **Never omit `V_MTE2` in ping-pong UB loops** (AscendC / CCEC / NPU-IR explicit sync): `WaitFlag<MTE3_V>` stalls `PIPE_V`, **NOT `PIPE_MTE2`**! Missing `V_MTE2` causes silent corruption whenever `tasks_per_core >= 3`.
3. **Never touch golden/reference tests or bypass verification**: Accuracy tolerances, edge shapes, and bitwise determinism must pass after every edit.
