# Changelog

All notable changes to `ascend-kernel-opt-skill` will be documented in this file.

## [Unreleased]

- Distilled 6 silicon-verified `dav-3510` `mod4K=0x800` L1I anti-conflict, single-`.so` Unified ACL HostArgs (`MIX PF=1` vs `Pure-AIV PF=0`), zero-copy batch-to-channel fold, and `cp312` ACL header laws (2027-01-02 curation):
  - `references/04-optimization-patterns.md` (Pattern 18): deterministic `VMA % 0x1000 == 0x800` L1 I-Cache anti-conflict placement (`_mix_aic @ 0x0800`, `_mix_aiv @ 0x1800` via `-ffunction-sections` + `ld.lld FILL(0x00004041)`, `+8%–26%` after 4 KiB-aligned ACL L2 flush), single-`.so` Unified `ccec (0x990000)` + ACL HostArgs (`MIX PF=1` vs `Pure-AIV PF=0` split, differential `<= 14 KiB` Super-ELF vs `<= 3.1 KiB` Page-0 packing, sparse `__ldg` non-allocating L2), and narrow-channel (`Ci,Co <= 8`, even `B >= 8`) zero-copy batch-to-channel block-diagonal weight folding (`1.14×–1.61×`).
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #40): `cp312` `torch_npu` stale `acl_rt.h` header shadowing fix (CANN include + `<acl/acl.h>` first), restoring async DCCI to eliminate `0.5–0.9 µs` bimodal State-B stalls, Pure-AIC scalar `GM+dcci+dsb` `~50×` serialization trap vs `__mix__(1,2)` AIV SIMD scale packing, 2-stage `VLOOPV2_V310` software-pipelined FP32 SiLU (no `vrec`/`vrsqrt`), and `< 5 µs` kernel isolation from `300+ KiB` fatbins.

- Distilled 6 silicon-verified `dav-3510` Pure-Cube Page-0, SIMT single-buffering, unified ACL HostArgs, 14-core ring aliasing, and `ffts_cross_core_sync` grid-cap laws (2027-01-01 curation):
  - `references/04-optimization-patterns.md` (Pattern 17): `< 22 KiB` pure `__cube__` Dual-L0C Page-0 rescue over `__mix__(1,2)` (`-0.8..3.5 µs` launch/sync floor) + exact `K`-divisor prefetch + overlapped `L0C->UB->AIV` aligned drain (`-3..7 µs`), `SINGLE_Y` output single-buffering for `3×–5×` larger SIMT tile batch when `vec/simt > 0.85` & `mte3 < 0.08`, and `< 20 KiB` zero-spill (`[X30]=0`) Page-0 extraction + zero-`SyncAll` at `K <= 128`.
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #39): `< 2 µs` `dav-3510 (0x9a0000)` `.ascend.meta` `+200–428 ns` dispatch tax vs unified `ccec (0x990000)` + ACL HostArgs (`PF=1/0`), ACL/RT & `PF=0/1` mixing `25–650 µs` stalls + Warm-L2 Pure-RT mirage, 1-block AIV 14-core hardware ring aliasing (`reps = 14*k`), `ffts_cross_core_sync` `<= 62`-block deadlock cap on `>= 64`-AIV chips, and `UNPK_B32` FP16→FP32 widening trap.

- Distilled `dav-c310-vec` 256B `vscatter` 128B half-beat First-Lane-Wins & UB store-reordering hazard (2026-12-31 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #38): 256B `vscatter` intra-half First-Lane-Wins arbitration and back-to-back UB store-queue reordering under duplicate-index LWW semantics (zero-stall exact LWW via half-vector XOR rank reversal + single-`vscatter` sub-step loop), plus high-level `asc_load_l2_cache_mode::NOTALLOC_DROP` (`lmode=6`) alias cross-reference to Pitfall #33.

- Distilled 4 silicon-verified `dav-3510` UB conflict-reduction, Page-0 `cold`-stub, `WMode=1` 128B-hang guard, and `VF0 @ 0x0800` L1I laws (2026-12-30 curation):
  - `references/04-optimization-patterns.md` (Pattern 16): 4-row in-order register forwarding (`-75%` `VST_VLD` barriers, up to `2.37×`), 2-round SIMT tournament owner-election (`~1.62×` over UB `atomicAdd` ceiling), and `__attribute__((cold))` on loop-free scalar entry stubs to pull `HotVf` onto Page-0.
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #37): MTE3 `WMode=1` hardware hang on non-128B-aligned destination or prime-sized tail length (strict `(((uintptr_t)dst | len_b) & 127u) == 0u` guard), `VF0 @ 0x0800` L1I set-conflict avoidance, and `< 3 µs` micro-kernel explicit `DCCI` / multi-cluster fanout guards.

- Distilled 6 silicon-verified `dav-3510` vector dual-issue, I-Cache prefetch alignment, `WMode=1` dual-regime, SIMT UB cap, FP16 2-plane FTZ, and `PipeBarrier` laws (2026-12-29 curation):
  - `references/04-optimization-patterns.md` (Pattern 15): per-module `-mllvm -cce-aicore-vec-misched=1` + `VLOOP <= 512` insns (`-8%..-20%` vector cycles), tail cold-NOP pinning scalar `END @ 0x*fc` (`dNOP=0B`, `5×` lower short-kernel L1I miss rate), and MTE3 `WMode=1` (`NORMAL_LAST_VICTIM`) dual working-set boundaries (`>= 160 MiB` with `RMode=4` or `[512 KiB, 8.5 MiB]`, off in `(8.5 MiB, 160 MiB)` and `<= 256 KiB`).
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #36): `__simt_vf__` `dynUBufSize <= 184 KiB` hard cap (`EE1017`) + `VLDI->VSTI` RAW stall + `kStNotAllocCi` `2.29×` write-BW collapse without `>= 256 MiB` read table, unscaled FP16 `hi+lo` 2-plane Cube subnormal FTZ below `|x| < 0.125`, and silent no-op `PipeBarrier<PIPE_MTE2/MTE3>()` in custom Pure-CCE wrappers.

- Added **`npu-guard` Silent DVFS-Throttle Protection** & **KB Hardware-Scope / Tiered Retrieval Upgrade** (`with_npu_lock.sh`, `eval_harness.py`, `kb_sync.py`, `kb_mcp_server.py`):
  - `with_npu_lock.sh` & `eval_harness.py`: 1-second `npu-smi info -t common` `curFreq/maxFreq` probe automatically skips DVFS-throttled cards (e.g. silent `100 MHz` lock) during `--device auto`, surfaces live frequency status in `--status`, and aborts (`exit 75` / `ABORT_DVFS_THROTTLED` without rollback or `dead_end` publish) unless `--allow-throttled` is explicitly paired with same-window `--baseline-cmd` ABBA ratio mode.
  - `kb_sync.py` & `kb_mcp_server.py` (`INDEX_SCHEMA_VERSION = "5"`, 100% backward-compatible): added structured `kernel_type` (`AIV` / `AIC` / `MIX` / `general`) and `core_count` fields to `kb_publish` / `kb_search` / `kb_playbook`, and introduced tiered retrieval ranking (`verified-law` for `promoted`/`verified`/`general`/reproduced cards ranked strictly above single-operator `local-note` cards).

- Distilled 5 silicon-verified `dav-3510` Pure-CCE decision checklist, >196 MiB hybrid L2, and ISA/compiler pitfall laws (2026-12-25 curation):
  - `references/04-optimization-patterns.md` (Pattern 14): 6-criterion Pure-AIV (VV) decision checklist for lowering from AscendC to Pure-CCE (with `< 1%` framework-tax exemption rule for long dense ops), >196 MiB hybrid L2 writeback (front `w_pol=0` + tail `w_pol=4` vs global `w_pol=4` `-9%..-28%` regression), and exact aligned `r_pol=4` boundary (`>= 16–32 MiB` or `128B`-aligned `>= 512 KiB`).
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #35): unaligned UB row-stride `vlds` `507035 / errcode 340` on `rows >= 2` & `plt_b16(..., POST_UPDATE)` mask clobbering, same-stream `dav-3510` ↔ `dav-c310-vec` ELF ISA switch poisoning (`+60–360 ns` even under Pure-RT), and CANN 9.1.0 `ccec` dynamic `__ubuf__` pointer arithmetic stack smashing (`exit 134`) across `__simd_vf__` calls (fix via `uintptr_t(BASE + off)`).

- Distilled 4 critical silicon-verified `dav-3510` L2/DCache corruption, launch-engine, and SIMT-VF hang laws (2026-12-24 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls #33–#34): fatal `rmode=6u` destructive L2 invalidate-without-writeback corrupting caller dirty-L2 inputs (must use `4u`/`0u`), `--cce-no-dcache-flush` silent dirty-line drop on scalar `__gm__` cold fallback paths (isolate pure-DMA TUs from scalar-GM/SIMT TUs), `WMode=1` unaligned 64B write `38–194 µs` coherency stalls (`512B`-align only), same-stream ACL (`dav-3510`) ↔ RT (`dav-c310-vec`) `+100–360 ns` launch poisoning, `-cce-dyn-kernel-stack-size=false` device hang on `__simt_vf__` modules, and `< 4 KiB` single-page hot `.o` + 4B-aligned `uint32_t*` MTE3 latency rules.

- Distilled 6 silicon-verified `dav-3510` / CANN 9.2 SIMT, L2 streaming, `__mix__(1,2)`, and BiSheng compiler flag laws (2026-12-23 curation):
  - `references/04-optimization-patterns.md` (Pattern 13): 1024-thread L1-cacheable `2 elem/thread` SIMT (`MLP=4` via compiler barrier) beating MTE2 splitting (`~7×`) & 128-bit wide loads on random 8-corner `32–64 B` gathers, in-UB `vgather2` single-burst NZ packing + 4-CO1 dual-matrix Ping-Pong, and standalone `.so` fast-path isolation for zero baseline ELF drift.
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls #31–#32): `__mix__(1,2)` `GetBlockIdx()` (`0..2*grid-1`) & `PIPE_V` wait law (`PIPE_MTE2` is silent NO-OP on AIV), `0x144` (`RMode=4` + `WMode=1`) / two-phase `> 256 MiB` L2 streaming boundaries & anti-conditions (`4–100 MiB` `WMode=1u`, `<= 128 KiB` `WMode=4` RFO, shared/strided `RMode=4`), single-line `dcci` under `--cce-no-dcache-flush`, multi-loop `if/else` inside `__simd_vf__` (`errcode 341`), SIMT `8 KiB` `STS.b16` UB offset limit, and compiler flag anti-conditions (`-cce-dyn-kernel-stack-size=false`, `-falign-functions=1024`, `-fno-jump-tables`, embedded ELF count jitter).

- Distilled 4 silicon-verified `dav-3510` Pure-AIV, Dual-Engine, `3×INT8` MMAD, and L1I/VF microarchitecture laws (2026-12-22 curation):
  - `references/04-optimization-patterns.md` (Patterns 11–12): short/irregular Pure-AIV (VV) blueprint (single-page `4–20 KiB` Pure-CCE + non-monotonic core cap `<= 56c` + multi-flag hardware FFTS relay + Early Handoff + speculative vector closure), `MTE2 + SIMT` dual-engine tile splitting for random uncoalesced GM gather (`> 92%` dual-pipe saturation), and `3×INT8 MMAD` 15–16 bit FP32 matrix emulation with hoisted tile-shared scales & outlier guards.
  - `references/05-pitfalls-and-sync-rules.md` (Pitfall #30): `icache_preload > 5` (`> 20 KiB`) thrashing `32 KiB` L1I on `> 32 KiB` `.text` kernels, per-row scalar UB reads inside `__simd_vf__` causing `~2×` vector pipeline stall, and 2D sub-32B `DataCopyPad` MTE2 contention on ultra-narrow (`< 8`-elem) contiguous tensors (use 1D burst + `reg::Gather` UB unpack).

- Distilled 6 silicon-verified `dav-3510` Clean-L2 cache-tier, `MIX(1,2)` offload, and BiSheng CCE laws (2026-12-21 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls #28 refined + #29 added): exact `RMode` (`rmode=0` shared-read vs `rmode=4` read-once stream) and Clean-L2 3-tier `WMode` (`WMode=4` strictly `<= 128 KiB`, regresses up to `2.09×` above `128 KiB`), `MIX(1,2)` `+0.865 µs` launch tax & offload break-even, `FASTMEM`/`jumpcmp-opt`/scalar-GM-preread cold traps, and `-enable-misched=false` multi-loop `__simd_vf__` miscompilation.
  - `references/frontends/ccec-llvm.md` (§3.3): `vneg` vs `vmuls(-1.0)`, `vrec` exclusion, and hot `.o` isolation boundary (`aligned(1024)` Page-0 split vs `< 3 KB` co-location).

- Distilled 4 silicon-verified `dav-3510` / `dav-c310` pure-CCE & DMA laws (2026-12-20 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls 27–28): `LOOP_SIZE_OUTTOUB`/`UBTOOUT` SPR cross-kernel persistence NPU hang (reset to `0x200001ULL` after `pipe_barrier(PIPE_ALL)`), `scatter_ubuf_to_gm` `errcode 259` fault, and `copy_gm_to_ubuf_align_v2` `rmode=4` `4.6×–7.6×` L2 bypass slowdown.
  - `references/frontends/ccec-llvm.md` (§3.4): `__attribute__((noinline))` AI Core hang on `__simd_vf__` callers, Cold-L2 I-Cache thrashing past `~4.5K` insns / `vselr` avoidance, `VLOOPV2` variable-indexed `vector_*` array silent DCE, and CANN 9.2 `<acl/acl_rt.h>` vs `torch_npu` `NPUStream.h` header collision.

- Distilled 9 silicon-verified `dav-3510` / CANN 9.2 hardware, compiler, and benchmarking laws (2026-12-19 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls 21–26): read-only L2 flush vs dirty-write L2 artifact (`CACHE_MODE_DISABLE` / `NOTALLOC_CLEAN` traps), `AscendC::TPipe` + `Simt::VF_CALL` `.ubuf` omission (`errcode 341`) & `TPipe*` externalization, `Reg::Cast<float, half/bf16, RegLayout::ONE>` b16 mask law & `Add` ZEROING mask semantics, 32-VPR constant-hoist spill cliff / 8-MaskReg pool / `__VEC_SCOPE__` dynamic `MaskReg` ternary / `OpCommand::RunOpApi` ordering, `Fixpipe dualDstCtl=1` full-`BM` `507015` trap & `copy_matrix_cc_to_ub` `NoQuant` (`errcode 169`), and all-consumer `MTE2_S` sync law.
  - `references/frontends/ccec-llvm.md` (§3.3): `--cce-no-dcache-flush` (`DCCI -> DCI`) dual safety & `1–3 µs` short-TU performance redlines.

- Upgraded **`kb_publish` Quality, Anti-Condition & Auto-Dedup Guardrails** (`kb_sync.py`, `kb_mcp_server.py`, `SKILL.md`, `references/07-team-live-kb.md`):
  - Enforced 4 structured quality fields on `win` / `pattern` / `compiler_trick` cards at publish time: `trigger_bounds` (physical/shape thresholds), `anti_conditions` (known regression/inapplicable boundaries), `general_principle` (operator-agnostic law — rejects operator-name leakage and warns on version/case IDs), and `actionable_recipe`; kept `dead_end` / `pitfall` low-friction for unattended harness recording.
  - Surfaced `Trigger:`, `Avoid / Regresses:`, and `Principle:` inline in `kb_playbook`, `kb_search`, and `distill-report` (upgraded derived SQLite FTS5 cache to `INDEX_SCHEMA_VERSION = "4"`, 100% backward-compatible with legacy cards).
  - Added automatic active-card similarity/dedup detection on `kb_publish` (blocks near-identical same-operator cards `sim >= 0.78` with `supersedes`/`kb_verify` guidance, surfaces `possible_supersedes` and `related_cross_op_cards`) and `Potential Duplicate / Conflicting Card Pairs` clustering in `distill-report` for Curator consolidation.

- Added **Unattended Deterministic Eval Harness, Per-NPU Exclusive Lock, and Host-Agnostic Multi-Agent Escalation Rules**:
  - `scripts/with_npu_lock.sh`: zero-dependency `flock` per-NPU lock with `--device auto` idle-card selection and `--status` inspection so parallel agents compile concurrently on CPU while serializing on-device Cold-L2 benchmarks.
  - `scripts/eval_harness.py`: benchmark-agnostic Accept/Reject referee (`Build -> Atomic NPU-locked Verify + Interleaved ABBA -> Monotonic State`), automatic diff-backup + `git` rollback on `REJECT` (`--rollback-on-reject`), sibling-case regression guardrail, plateau detection (`consecutive_rejects >= 3`), and optional automatic `dead_end` KB publishing.
  - Updated `SKILL.md` (`122` lines, strictly `< 130`) and `references/07-team-live-kb.md` with strict, task-driven, benchmark-agnostic multi-agent parallel exploration thresholds (`>= 2` orthogonal tracks, `>= 4` slow traces, `>= 3`-reject plateau, tiered offloading).

- Distilled 24 hardware-verified `dav-3510` / CANN 9.2 lessons across Layer-1 core manuals and Layer-2 adapters (2026-12-17 curation):
  - `references/05-pitfalls-and-sync-rules.md` (Pitfalls 13–20): `MIX_AIC_1_2` asymmetric `sub=1` early-return delayed `507035`, `icache_preload(N)` `.text`-end clamp, multi-SKU `ffts_cross_core_sync` 1-wave `sync_core_cap`, L2 `CacheMode` rules (`load_l2_cache_mode(6)` drop, `CACHE_MODE_PERSISTENT` regression, `CACHE_MODE_DISABLE` alignment/size guard), power-of-2 core count & 8 KB stride L2 bank lockstep fix, 5+ upfront `MTE2` NoC livelock / `rtError=507028` / `vexp(bf16)`, `PIPE_V <-> PIPE_S` sync & `__simd_vf__` scalar UB `5×` stall, and CANN 9.2 BiSheng AVE/`__VEC_SCOPE__` compiler traps.
  - `references/04-optimization-patterns.md` (Patterns 9–10): `>128 MiB` global 2-phase zero-aliasing L2 split (`TStoreL2Hint=1/4` + `60 KB × 4` UB + stagger) and multi-SKU (`56/64/72 AIV`) core-cap + `MTE2 || MTE3` overlap lower-bound diagnostic.
  - `references/frontends/ccec-llvm.md`: populated §3.2–§3.4 with pure-SIMD `+93 KB` UB headroom, adjacent-column L2 striping, slim 4 KB page-aligned `.o` / `-fno-jump-tables` build hygiene, selective clone flags, and 3 BiSheng `__simd_vf__` compiler ICE workarounds.
  - `references/frontends/tilelang.md`: upgraded from Open Template to Active Starter with signed `T.simd.vci` + `T.reinterpret` `vgather2` workaround, `SimdVF` exact FP32 reciprocal + `lcm(w,64)` periodicity, and `dav-3510` hoist traps.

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
