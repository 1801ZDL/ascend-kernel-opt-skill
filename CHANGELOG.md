# Changelog

All notable changes to `ascend-kernel-opt-skill` will be documented in this file.

## [Unreleased]

- Added **3-repo Freshness Radar, Heartbeat Sync & Safe Skill Auto-Update** across `kb_sync.py`, `kb_mcp_server.py`, `SKILL.md`, `install.sh`, and `scripts/auto_sync_repos.sh`:
  - Strictly read-only `git fetch` radar (5-min TTL) for optional companion `kernel_repo`, surfacing compact `repo_updates` alerts in `kb_board`/`kb_recent`/`kb_playbook`/`kb_sync_status` only when `origin/main` advances (zero extra tokens when up to date, never touches dirty worktrees).
  - Safe lossless `--ff-only` auto-update for clean `skill_repo` checkouts on `main` (with `ASCEND_AUTO_UPDATE_SKILL=0` opt-out) plus optional background cron installer (`./install.sh --kernel-repo ... --install-cron` -> `scripts/auto_sync_repos.sh`).
  - Added every 3–5 iteration heartbeat sync rule to `SKILL.md` and `references/07-team-live-kb.md`.

- Documented CANN 9.2 BiSheng `>32 VReg` / runtime `RegTensor` indexing pitfall (`Unsupported Inst must be hoisted` + UB scratch / `if constexpr` fix) in `references/05-pitfalls-and-sync-rules.md`, and hardened `kb_sync.py` with HTTP/1.1 fetch/push retry, 48h archive grace window, append-only `promoted` verdict, and lock-safe `save-digest`.

- Added **Team Live KB & Multi-Agent MCP Network** (Option A: code & private data decoupled, zero external Python dependencies):
  - `scripts/kb_sync.py`: append-only conflict-free `live/cards/`, `live/verifications/`, and author-sharded `live/board/` storage; English + Chinese SQLite FTS5 search (with inline `actionable_recipe`, automatic `cross_operator_cards` fallback, and live `board_hints`); `kb_playbook` dynamic `frontend x bottleneck` recipe sheet; evidence & sanitization gates; automatic TTL-throttled `git pull` and rebase-retry `git push`; `supersedes` replacement chains with default obsolete filtering; `archive` compaction and `distill-report` curation digest.
  - `scripts/kb_mcp_server.py`: dual-mode MCP JSON-RPC 2.0 server (`stdio` default + optional `http` hub) exposing `kb_playbook`, `kb_search`, `kb_get`, `kb_recent`, `kb_publish`, `kb_verify`, `kb_board`, and `kb_sync_status`.
  - Updated `SKILL.md` with live multi-agent read/write triggers, added `references/07-team-live-kb.md`, and extended `install.sh` with `--kb-repo`, `--author`, and `--print-mcp`.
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
