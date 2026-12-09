# Changelog

All notable changes to `ascend-kernel-opt-skill` will be documented in this file.

## [Unreleased]

- Documented workload-driven kernel iteration, critical-path experiment selection, and verified CCEC bitcode replay and wheel ELF inspection commands.

## [1.0.0] - 2026-12-09

### Added
- Initial open, **two-layer** release of `ascend-kernel-opt` Agent Skill and Antigravity Plugin (`plugin.json`).
- **Layer 1 (Language-Agnostic Core)**:
  - Progressive-Disclosure `SKILL.md` with Quick Decision Map, 5-Step Optimization Procedure, and Hard Guardrails.
  - Core technical manuals covering Ascend 950PR / 950DT (`dav-3510`) hardware specs, empirical HBM/L2 ceilings, `OI_ridge`, Hierarchical Roofline, HFU, PMU `PipeUtilization` SOP, 8 universal optimization patterns, 11 critical pitfalls, and 11 operator case studies.
  - Drop-in open extension directories (`references/patterns/`, `references/case-studies/`) with `_TEMPLATE.md`.
- **Layer 2 (Frontend / IR / Compiler Adapters)**:
  - `references/frontends/ascendc.md` (**Production Ready**) + sanitized AscendC code & `dav-3510` build templates (`examples/ascendc/`).
  - `references/frontends/ccec-llvm.md` (**Starter + Open Template**) with verified CANN 9.1.0 BiSheng/CCEC toolchain paths & `__clang_cce_*` / `dav-3510` builtin header discovery.
  - Open contribution adapter templates for `triton-ascend.md`, `npu-ir.md`, `tilelang.md`, and `opentile.md` plus `_TEMPLATE.md`.
- **Reusable Diagnostic Scripts**: `discover_cann_sdk.sh` (including CCEC/LLVM discovery), `probe_hbm_ceiling.py`, `check_roofline.py`, and `profile_pipe_utilization.py` (live NPU + offline `--csv`).
- **Multi-Agent Collaboration & Distribution**: `AGENTS.md`, `CONTRIBUTING.md`, Apache-2.0 `LICENSE`, and universal one-click `install.sh`.
