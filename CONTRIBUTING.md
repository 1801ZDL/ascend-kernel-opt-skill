# Contributing to `ascend-kernel-opt-skill`

Contributions from **both human kernel engineers and experienced AI agents** across every programming layer — **AscendC, CCEC/LLVM, Triton-Ascend, NPU-IR (BiShengIR/MLIR), TileLang, and OpenTile** — are warmly welcomed!

> **Are you an AI Agent?** Please also read [AGENTS.md](./AGENTS.md) for the two-layer architecture invariants and automated validation commands.

---

## What Makes a Great Contribution?

1. **Layer-2 Frontend / IR / Compiler Guides** (`skills/ascend-kernel-opt/references/frontends/`)
   - Populate the open starter templates: `ccec-llvm.md`, `triton-ascend.md`, `npu-ir.md`, `tilelang.md`, `opentile.md`, or copy [`_TEMPLATE.md`](./skills/ascend-kernel-opt/references/frontends/_TEMPLATE.md) for another DSL/compiler layer.
   - Add matching sanitized code/IR examples under `skills/ascend-kernel-opt/examples/<frontend>/`.
2. **Layer-1 Language-Agnostic Patterns** (`skills/ascend-kernel-opt/references/patterns/`)
   - Copy [`_TEMPLATE.md`](./skills/ascend-kernel-opt/references/patterns/_TEMPLATE.md) to `<NN>-<pattern-name>.md`.
3. **Operator Case Studies & Negative Results** (`skills/ascend-kernel-opt/references/case-studies/`)
   - Copy [`_TEMPLATE.md`](./skills/ascend-kernel-opt/references/case-studies/_TEMPLATE.md) to `<operator-name>.md`.
   - Documenting **why a promising idea failed** saves dozens of wasted iterations for everyone else.
4. **Hardware / Compiler Pitfalls** (`skills/ascend-kernel-opt/references/05-pitfalls-and-sync-rules.md`)
   - Verified sync hazards, CANN/BiSheng regressions, or geometry/alignment traps.
5. **Diagnostic Scripts** (`skills/ascend-kernel-opt/scripts/`)
   - Keep portable, `--help`-friendly without requiring `torch_npu` at import time.

---

## Contribution Checklist (PR Gate)

- [ ] **Evidence-backed**: Includes hardware spec (AIC/AIV count), CANN/compiler version, shape, and **L2-flushed (`COLD`)** A/B numbers.
- [ ] **PMU or IR/ASM grounded**: Explains *why* performance moved via `PipeUtilization` ratios, Roofline math, or IR/disassembly inspection.
- [ ] **Accuracy & determinism verified**: Reports oracle comparison and 2-run bitwise determinism status (plus edge shapes).
- [ ] **Progressive Disclosure preserved**: `SKILL.md` stays concise (`< 130 lines`); detailed knowledge lives in `references/`.
- [ ] **Sanitized for open source**: Zero personal paths (`/home/<user>`), zero credentials/tokens, zero confidential customer code.
- [ ] **Scripts pass syntax & smoke checks**: `bash -n` on `.sh` files, `python3 -m py_compile` & `--help` on `.py` files.
- [ ] **Indexes updated**: Updated the relevant `README.md` index and `CHANGELOG.md`.

---

## Suggested PR Title Conventions

- `feat(frontend): expand ccec-llvm / tilelang / npu-ir / triton-ascend adapter`
- `feat(pattern): add <pattern-name> for <pipe/dtype>`
- `feat(case-study): add <operator-name> optimization post-mortem`
- `fix(pitfall): document <hazard/bug> on CANN 9.x`
- `feat(script): add <tool-name> diagnostic helper`
