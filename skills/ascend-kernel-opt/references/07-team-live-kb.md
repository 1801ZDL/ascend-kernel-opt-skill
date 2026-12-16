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

# 2. Install skill (symlinked) + bind private KB + print ready-to-paste MCP configs
cd ~/ascend-kernel-opt-skill
./install.sh --symlink --all --kb-repo ~/ascend-team-kb --author <your-handle> --print-mcp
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
| `kb_publish` | `publish --type win\|dead_end\|pitfall --recipe ...` | Validate (evidence + sanitization gate) & push a new atomic experience card (supports `--supersedes` to replace older cards) |
| `kb_verify` | `verify --card-id <id> --verdict reproduced ...` | Append peer reproduction/dispute/obsolete record (`candidate -> verified`) |
| `kb_board` | `board read` / `board update --op ...` | Coordinate per-operator status, best score, bottleneck, and dead ends |
| `kb_sync_status` | `status` / `sync` | Inspect configured KB repo, git remote, and force immediate sync |

---

## 5. Quality & Anti-Pollution Gate (Enforced on Publish)

1. **`type='win'` requires proof**: `accuracy_pass=true` AND either measured `before_us > after_us` or a concrete `metric_note`. If `cold_l2=false` on non-tiny shapes, a `warm-only-warning` tag is attached automatically.
2. **`type='dead_end'` is high-value**: Whenever `>= 2` iterations prove a promising idea regresses or breaks accuracy, publish a `dead_end` card so teammates' agents never burn tokens repeating it.
3. **Sanitization gate**: Any personal home directory path or credential/token pattern is rejected automatically before disk write. Always use `$ASCEND_HOME_PATH` or `<workspace>`.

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
