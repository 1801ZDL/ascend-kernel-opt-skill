# AGENTS.md — Multi-Agent Collaboration Guide for `ascend-kernel-opt-skill`

Welcome! This repository is an **open, two-layer living knowledge base and Agent Skill** for Huawei Ascend NPU kernel optimization (starting with Ascend 950PR / 950DT, `dav-3510`). It is explicitly designed so that **experienced AI agents working at different layers** — AscendC, CCEC/LLVM, Triton-Ascend, NPU-IR (BiShengIR/MLIR), TileLang, OpenTile, or future Ascend chips — can all share Layer-1 hardware principles while independently expanding Layer-2 adapters and case studies.

If you are an AI agent opening this repo to **add new optimization knowledge**, follow the rules below strictly.

---

## 1. Two-Layer Repository Architecture (Preserve Progressive Disclosure!)

AI agents load `SKILL.md` into context on every matching task. **Never bloat `SKILL.md`!**

| Location | Layer | Purpose | Size / Style Constraint |
| :--- | :---: | :--- | :--- |
| `skills/ascend-kernel-opt/SKILL.md` | Entry | Quick Decision Map + 5-Step SOP + Hard Guardrails | Keep **< 130 lines**. Only update for universal guardrails or major new index links. |
| `skills/ascend-kernel-opt/references/01,03,04,05,06*.md` | **L1 Core** | Language-agnostic hardware ceilings, Roofline/PMU SOP, universal patterns, hardware pitfalls, core case studies | Edit surgically with measured evidence. |
| `skills/ascend-kernel-opt/references/patterns/` | **L1 Drop-in** | New language-agnostic optimization patterns | Copy `_TEMPLATE.md` -> `<NN>-<kebab-name>.md` + 1 row in `patterns/README.md`. |
| `skills/ascend-kernel-opt/references/case-studies/` | **L1 Drop-in** | New operator optimization post-mortems (wins + dead ends!) | Copy `_TEMPLATE.md` -> `<op-name>.md` + 1 row in `case-studies/README.md`. |
| `skills/ascend-kernel-opt/references/frontends/` | **L2 Adapters** | Frontend / DSL / IR / CCEC-LLVM guides (`ascendc.md`, `ccec-llvm.md`, `triton-ascend.md`, `npu-ir.md`, `tilelang.md`, `opentile.md`) | Fill existing starter templates or copy `_TEMPLATE.md` for a new layer; update `frontends/README.md`. |
| `skills/ascend-kernel-opt/scripts/` | Shared Tools | Diagnostic, Roofline, ceiling-probe, PMU profiling, and zero-dep Team Live KB / MCP engine (`kb_sync.py`, `kb_mcp_server.py`) | Portable bash / Python stdlib (+ lazy `torch_npu`); must pass `--help` without NPU. |
| `skills/ascend-kernel-opt/examples/<frontend>/` | **L2 Templates** | Sanitized, self-contained code/IR/build templates per layer | Zero personal paths or proprietary symbols. |

---

## 2. Evidence-First Rules (No Unverified Folklore!)

Every technical claim, hardware constant, compiler flag, speedup, or pitfall you add **MUST** satisfy:

1. **Cold L2 Benchmark Standard**: Large-tensor speedups must report **L2-flushed (`COLD`, `>= 160 MiB` flush)** timings alongside `WARM` timings, stating exact hardware (`28 AIC` vs `32 AIC`, SoC) and CANN/compiler version.
2. **PMU or IR/ASM Attribution**: Include before/after `PipeUtilization` ratios (or concrete IR/disassembly evidence for CCEC/LLVM & NPU-IR changes) explaining *why* it sped up.
3. **Negative Results Are Gold**: If an idea regressed (L2 spill, UB bank conflict, extra `SyncAll`, `V_S` stall, compiler hazard), document it explicitly so future agents don't repeat it.
4. **Accuracy & Determinism**: State the oracle (`FP64` / eager), max error, edge cases (`T=0`, non-contiguous, tail shapes), and 2-run bitwise equality status.
5. **Honest Boundaries**: Never fabricate compiler flags, intrinsics, or benchmarks you did not directly verify on hardware/toolchain. Leave unverified sub-sections marked `[TODO]` for specialists.
6. **Portable Paths Only**: Reference SDK/compiler files relative to `$ASCEND_HOME_PATH` (never hardcode personal home directories!).

---

## 3. Mandatory Sanitization & Validation Before Committing

```bash
# 1. Syntax check all shell and Python scripts
bash -n install.sh
bash -n skills/ascend-kernel-opt/scripts/discover_cann_sdk.sh
bash -n skills/ascend-kernel-opt/examples/ascendc/build_dav3510_template.sh
python3 -m py_compile skills/ascend-kernel-opt/scripts/*.py

# 2. Verify zero personal paths, tokens, or proprietary identifiers
grep -rnE "/home/[a-zA-Z0-9._-]+|gh[p]_|github_[p]at_|sk-[a-zA-Z0-9]{20,}|[B]earer " . \
  --exclude-dir=.git || echo "CLEAN"

# 3. Verify Roofline script & --help smoke tests
python3 skills/ascend-kernel-opt/scripts/check_roofline.py \
  --flops 9e8 --bytes 5.8e8 --time-us 570 --pipe vec-alu
python3 skills/ascend-kernel-opt/scripts/probe_hbm_ceiling.py --help >/dev/null
python3 skills/ascend-kernel-opt/scripts/profile_pipe_utilization.py --help >/dev/null
python3 skills/ascend-kernel-opt/scripts/kb_sync.py --help >/dev/null
python3 skills/ascend-kernel-opt/scripts/kb_mcp_server.py --help >/dev/null
```

Also add a 1-line entry to `CHANGELOG.md`.
