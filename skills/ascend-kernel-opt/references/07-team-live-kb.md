# 07. Team Live Knowledge Base & Multi-Agent MCP Network

Connect multiple teammates' heterogeneous coding agents (**Antigravity, Claude Code, Codex, OpenCode, Cursor**) across isolated servers or containers into one real-time shared optimization experience network — with **zero `pip install`**, **zero open ports required**, and **zero Git merge conflicts**.

---

## 1. Option A Architecture (Code & Data Decoupled)

Keep general methodology & tooling in this public skill repo, while storing live team experience in a **separate lightweight private Git repository** (e.g., private GitCode or GitHub repo) that contains **data only**:

```text
[Public Skill Repo: ascend-kernel-opt-skill]     [Private Team KB Repo: $ASCEND_KB_REPO]
  • Tier-1 distilled SKILL.md & references/        • .ascend-kb.json (repo marker)
  • scripts/kb_sync.py (FTS5 + Gate + Git)         • live/cards/<ts>-<author>-<rand>-<op>-<slug>.md
  • scripts/kb_mcp_server.py (Stdio / HTTP MCP)    • live/verifications/<ts>-<verifier>-<rand>-<id>.json
                                                   • live/board/<op_slug>/<author_slug>.json
```

**Why this never hits Git merge conflicts across concurrent agents:**
- Every experience card (`live/cards/`) is **immutable & uniquely named** (`UTC timestamp + author + 4-hex random + slug`). When a better approach replaces an older card, publish a new card with `supersedes=["<old_card_id>"]` — the old card is auto-marked `superseded` and hidden from default `kb_search` / `kb_recent`.
- Every peer verification (`live/verifications/`) is an **append-only JSON file**; effective card status (`candidate -> verified -> disputed / superseded / obsolete`) is aggregated dynamically in SQLite.
- The live operator board (`live/board/<op>/<author>.json`) is **sharded per author** (overwritten in-place for V1→V2→V3 iterative progress without growing file count) and merged on read.
- Concurrent pushes automatically `git pull --rebase` and retry (up to 5 attempts) with zero textual conflict.
- **Public-leak guardrail**: Writes are refused if the target repo is uninitialized or points to the public upstream `ascend-kernel-opt-skill` repo.

---

## 2. One-Time Setup (Team Lead — 1 Minute)

1. Create an empty **private** Git repository on GitCode, GitHub, or your internal Git host (e.g., `https://gitcode.com/<org>/ascend-team-kb-private.git`).
2. Initialize it locally and push the skeleton:

```bash
python3 skills/ascend-kernel-opt/scripts/kb_sync.py init-kb \
  --path ~/ascend-team-kb \
  --remote https://gitcode.com/<org>/ascend-team-kb-private.git \
  --author <your-handle>

cd ~/ascend-team-kb && git push -u origin main
```

3. Grant teammates read/write access (or share a repo-scoped fine-grained access token dedicated strictly to that private KB repo).

---

## 3. Teammate Onboarding (Isolated Server / Container — 2 Minutes)

Works identically across isolated directories, Docker containers, or separate machines — only outbound HTTPS/SSH Git access is needed:

```bash
# 1. Clone the skill framework and the private team KB repo
git clone https://github.com/1801ZDL/ascend-kernel-opt-skill.git ~/ascend-kernel-opt-skill
git clone https://gitcode.com/<org>/ascend-team-kb-private.git ~/ascend-team-kb

# 2. Install skill (symlinked) + bind private KB (+ optional kernel source repo radar) + print MCP configs
cd ~/ascend-kernel-opt-skill
./install.sh --symlink --all --kb-repo ~/ascend-team-kb --author <your-handle> --print-mcp
# Optional: also bind your team kernel source repo for read-only MCP freshness alerts & safe background sync cron:
# ./install.sh --symlink --all --kb-repo ~/ascend-team-kb --kernel-repo ~/your-kernel-repo --author <your-handle> --install-cron --print-mcp
```

Paste the printed MCP block for your agent (**Antigravity**, **Claude Code**, **Codex**, **OpenCode**, or **Cursor**). No `pip install` or extra Python packages are required — only Python 3.8+ standard library (`sqlite3` FTS5 + `json` + `git`).

---

## 4. MCP Tools & CLI Reference

Every agent connected via MCP gets 8 native tools (all also callable directly via `scripts/kb_sync.py`):

| MCP Tool | CLI Equivalent (`kb_sync.py ...`) | Purpose |
| :--- | :--- | :--- |
| `kb_playbook` | `playbook [--frontend tilelang] [--bottleneck aiv_mte2]` | **1-call live recipe sheet** grouped by `frontend :: bottleneck` (verified first, superseded hidden; zero multi-file hunting) |
| `kb_recent` | `recent --hours 24 [--frontend tilelang]` | See latest team breakthroughs, dead ends, and pitfalls before starting work |
| `kb_search` | `search "UB溢出" --op LSTM --frontend tilelang` | English + Chinese FTS5 search returning `actionable_recipe` inline, automatic `cross_operator_cards` fallback, live `board_hints`, and Tier-1 `core_refs` |
| `kb_get` | `get <card_id>` | Read full markdown body, code skeleton, and peer verifications of one card |
| `kb_publish` | `publish --type win\|dead_end\|pitfall --trigger-bounds ... --anti-conditions ... --general-principle ... --recipe ...` | Validate (evidence + 3-field portability/anti-condition gate + auto-dedup + sanitization) & push a new atomic experience card (supports `--supersedes`) |
| `kb_verify` | `verify --card-id <id> --verdict reproduced ...` | Append peer reproduction/dispute/obsolete record (`candidate -> verified`) |
| `kb_board` | `board read` / `board update --op ...` | Coordinate per-operator status, best score, bottleneck, and dead ends |
| `kb_sync_status` | `status` / `sync` | Inspect configured KB repo, git remote, companion repo freshness radar (`kernel_repo` & `skill_repo`), and force immediate sync |

---

## 4.5 Companion Repo Freshness Radar, Heartbeat Sync & Safe Skill Auto-Update

Because remote Git hosts are pull-based, the MCP engine adds a zero-disruption freshness radar across all three layers:

1. **Private KB repo (`kb_repo`)**: Automatically pulls every **15 s** (TTL) on any `kb_*` read and rebase-retries on write.
2. **Companion kernel source repo (`kernel_repo`, strictly READ-ONLY)**: Configured via `ASCEND_KERNEL_REPO`, `kb_sync.py configure --kernel-repo <dir>`, or `./install.sh --kernel-repo <dir>`. Every **5 min** (TTL, `ASCEND_RADAR_TTL`), `kb_board` / `kb_recent` / `kb_playbook` / `kb_sync_status` runs a **read-only `git fetch origin`** (never modifies your working tree or active branch!). Whenever `origin/main` is ahead of `HEAD`, a compact `repo_updates` alert is attached to the MCP response (0 extra tokens when up to date).
3. **Public skill repo (`skill_repo`, safe `--ff-only`)**: Auto-detected from symlinked checkouts (or `--skill-repo`). When the checkout is **clean (`0` dirty files)**, on `main`/`master`, and `0` commits ahead of `origin`, it safely fast-forwards (`git merge --ff-only`) new Tier-1 methodology/scripts and reindexes `core_docs` automatically (disable with `ASCEND_AUTO_UPDATE_SKILL=0` or `configure --no-auto-update-skill`).
4. **Heartbeat sync rule & optional cron**: During long optimization runs, agents call `kb_board(action="read", operator=...)` + `kb_recent(hours=2)` every **3–5 iterations** and rebase onto `origin/main` only at a clean checkpoint. On hosts with `cron`, `./install.sh --install-cron` installs `scripts/auto_sync_repos.sh` (runs at `:10` and `:40` every hour, including `09:10` right after daily distillation) to keep the public skill repo fast-forwarded, the KB indexed, and the kernel repo's `origin` refs warm read-only.

---

## 4.6 Unattended Deterministic Evaluation Harness & Exclusive NPU Lock

Separate the **creative optimization agent** from the **objective referee** so long unattended loops remain strictly monotonic (never regressing the working baseline):

1. **Per-NPU Exclusive Benchmark Lock (`scripts/with_npu_lock.sh`)**:
   - Parallel workers/subagents think and compile on CPU concurrently, but serialize on-device Cold-L2 timing via OS-level `flock` per physical NPU (`/tmp/ascend-npu-locks/npu_<id>.lock`):
   ```bash
   bash skills/ascend-kernel-opt/scripts/with_npu_lock.sh --device auto -- python3 bench_cold.py
   bash skills/ascend-kernel-opt/scripts/with_npu_lock.sh --status
   ```
2. **Benchmark-Agnostic Accept/Reject Referee (`scripts/eval_harness.py`)**:
   - Runs `Build (CPU parallel) -> Exclusive NPU Lock [Verify + Interleaved (A,B,B,A) Cold Bench] -> Monotonic Accept/Reject`.
   - Enforces `--min-gain-pct` noise floor and `--max-case-regression-pct` sibling-shape guardrail.
   - With `--rollback-on-reject`, snapshots the rejected candidate diff into `.eval_harness_rejected/` before cleanly reverting tracked files under `--scope` via `git checkout`.
   - With `--record-dead-end`, automatically publishes a sanitized `dead_end` card to the Team KB on rejection and tracks `consecutive_rejects` (surfacing a `plateau_hint` at `>= 3` rejections to trigger orthogonal branching):
   ```bash
   python3 skills/ascend-kernel-opt/scripts/eval_harness.py \
     --repo <repo-dir> --scope <op-subdir> \
     --hypothesis "2-ahead UB prefetch + 64B aligned store" \
     --build-cmd "bash build.sh" \
     --verify-cmd "python3 verify_all.py" \
     --baseline-cmd "python3 bench_cold.py --mode baseline" \
     --bench-cmd "python3 bench_cold.py --mode candidate" \
     --direction lower --abba-rounds 1 --min-gain-pct 0.5 \
     --npu-lock auto --state-file .eval_state.json \
     --rollback-on-reject
   ```
   - Your `--bench-cmd` / `--baseline-cmd` simply prints a JSON line `{"metric": 12.34, "per_case": {"shape_a": 5.1, "shape_b": 7.2}}` (or pass `--metric-regex`).

---

## 5. Quality, Anti-Condition & Auto-Dedup Gate (Enforced on Publish)

1. **`type='win' | 'pattern' | 'compiler_trick'` requires 4 structured quality fields (Hard Gate)**:
   - `trigger_bounds` (`>= 12` chars, non-placeholder): concrete physical thresholds, shape/dtype/memory bounds where this optimization applies (e.g. `working_set >= 160 MiB on 128 MiB L2, streaming reads`).
   - `anti_conditions` (`>= 12` chars, non-placeholder): known shapes/distributions/regimes where it regresses or does NOT apply — prevents teammates from blindly applying a win card and wasting NPU runs on regressions.
   - `general_principle` (`>= 15` chars, non-placeholder, **must NOT contain the operator name**): operator-agnostic hardware/compiler law stripped of operator-specific function/macro names for instant cross-operator transfer.
   - `actionable_recipe` (`>= 12` chars): concise 1–4 line reusable fix surfaced inline in `kb_search` and `kb_playbook` (alongside `Trigger:`, `Avoid / Regresses:`, and `Principle:`).
2. **`type='win'` requires proof**: `accuracy_pass=true` AND either measured `before_us > after_us` or a concrete `metric_note`. If `cold_l2=false` on non-tiny shapes, a `warm-only-warning` tag is attached automatically.
3. **Automatic Duplicate & Conflict Detection**:
   - On `kb_publish`, active cards are scanned via zero-dependency token Jaccard overlap: near-identical same-operator cards (`sim >= 0.78`) are blocked with an actionable prompt to use `supersedes=[<old_id>]` or `kb_verify(..., verdict="reproduced")` (override via `allow_duplicate=true` only if genuinely distinct); moderate same-operator overlaps (`0.42..0.78`) return `possible_supersedes`, and cross-operator overlaps (`>= 0.38`) return `related_cross_op_cards`.
   - `kb_sync.py distill-report` automatically emits a `Potential Duplicate / Conflicting Card Pairs` section so the daily Curator can consolidate overlapping rules into Tier-1 or mark narrower/older cards `superseded`/`obsolete`.
4. **`type='dead_end'` is high-value & low-friction**: Whenever `>= 2` iterations prove a promising idea regresses or breaks accuracy (or `eval_harness.py --record-dead-end` triggers on rejection), publish a `dead_end` card immediately so teammates' agents never burn tokens repeating it.
5. **Sanitization gate**: Any personal home directory path or credential/token pattern is rejected automatically before disk write. Always use `$ASCEND_HOME_PATH` or `<workspace>`.

---

## 6. Optional Modes

### Shared LAN HTTP Hub (when teammates share reachable LAN ports)

Run the exact same server in HTTP mode on a shared host:

```bash
ASCEND_KB_HTTP_TOKEN="<strong-team-secret>" \
python3 skills/ascend-kernel-opt/scripts/kb_mcp_server.py \
  --transport http --host 0.0.0.0 --port 8765 \
  --kb-repo ~/ascend-team-kb
```

Clients connect to `POST http://<host>:8765/mcp` with `Authorization` header using that token (`GET /healthz` for liveness checks).

### Periodic Tier-1 Distillation & Archive Compaction (Curator Workflow)

Weekly or at the end of a milestone, generate a digest of verified cards ready to promote into Tier-1 `references/`, then compact `superseded` / `obsolete` / `promoted` cards out of `live/` into `archive/YYYY-MM/` so active directories stay lean:

```bash
# 1. Generate curation digest of active verified cards
python3 skills/ascend-kernel-opt/scripts/kb_sync.py distill-report --since-days 7 --only-verified

# 2. Preview and archive superseded/obsolete/promoted cards out of live/
python3 skills/ascend-kernel-opt/scripts/kb_sync.py archive --dry-run
python3 skills/ascend-kernel-opt/scripts/kb_sync.py archive
```
