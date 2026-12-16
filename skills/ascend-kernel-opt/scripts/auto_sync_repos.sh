#!/usr/bin/env bash
# Safe background sync helper for the 3-repo ascend-kernel-opt agent setup.
#
# Safety invariants (safe to run from cron 24x7 alongside active AI agents):
#   1. Public skill repo  : ONLY fast-forwards (--ff-only) when clean on main/master with 0 local ahead commits.
#   2. Private team KB    : Syncs via kb_sync.py (acquires .kb_sync.lock + incremental FTS5 reindex).
#   3. Kernel source repo : Strictly READ-ONLY `git fetch origin` (NEVER touches working tree or active branches).
#
# Usage:
#   bash auto_sync_repos.sh [--quiet]

set -euo pipefail

QUIET=0
if [[ "${1:-}" == "--quiet" ]]; then
  QUIET=1
fi

log() {
  if [[ "${QUIET}" -eq 0 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_SKILL_REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
KB_SYNC_PY="${SCRIPT_DIR}/kb_sync.py"

read_cfg_field() {
  local key="$1"
  python3 - "$key" <<'PY' 2>/dev/null || true
import json, os, sys
from pathlib import Path
xdg = os.environ.get("XDG_CONFIG_HOME")
cfg = (Path(xdg) if xdg else Path.home() / ".config") / "ascend-kernel-opt" / "config.json"
if cfg.is_file():
    try:
        val = json.loads(cfg.read_text(encoding="utf-8")).get(sys.argv[1], "")
        if isinstance(val, bool):
            print("1" if val else "0")
        elif val:
            print(val)
    except Exception:
        pass
PY
}

SKILL_REPO="${ASCEND_SKILL_REPO:-$(read_cfg_field skill_repo)}"
if [[ -z "${SKILL_REPO}" && -d "${DEFAULT_SKILL_REPO}/.git" ]]; then
  SKILL_REPO="${DEFAULT_SKILL_REPO}"
fi
KB_REPO="${ASCEND_KB_REPO:-$(read_cfg_field kb_repo)}"
KERNEL_REPO="${ASCEND_KERNEL_REPO:-$(read_cfg_field kernel_repo)}"
AUTO_SKILL="${ASCEND_AUTO_UPDATE_SKILL:-$(read_cfg_field auto_update_skill)}"
AUTO_SKILL="${AUTO_SKILL:-1}"

git_fetch_retry() {
  local repo="$1"
  local attempt
  for attempt in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 git -C "${repo}" -c http.version=HTTP/1.1 fetch --quiet origin 2>/dev/null; then
      return 0
    fi
    sleep "${attempt}"
  done
  return 1
}

# 1. Public skill repo: safe lossless fast-forward only when clean on main/master
if [[ -n "${SKILL_REPO}" && -d "${SKILL_REPO}/.git" ]]; then
  if git_fetch_retry "${SKILL_REPO}"; then
    branch="$(git -C "${SKILL_REPO}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '')"
    dirty="$(git -C "${SKILL_REPO}" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    if git -C "${SKILL_REPO}" rev-parse --verify "origin/${branch}" >/dev/null 2>&1; then
      ahead="$(git -C "${SKILL_REPO}" rev-list --count "origin/${branch}..HEAD" 2>/dev/null || echo 1)"
      behind="$(git -C "${SKILL_REPO}" rev-list --count "HEAD..origin/${branch}" 2>/dev/null || echo 0)"
      if [[ "${AUTO_SKILL}" != "0" && "${AUTO_SKILL}" != "false" && "${dirty}" -eq 0 && "${ahead}" -eq 0 && "${behind}" -gt 0 && ( "${branch}" == "main" || "${branch}" == "master" ) ]]; then
        if git -C "${SKILL_REPO}" merge --ff-only --quiet "origin/${branch}" 2>/dev/null; then
          log "[skill_repo] Fast-forwarded ${behind} commit(s) on ${branch} (${SKILL_REPO})"
        else
          log "[skill_repo] Skipped fast-forward on ${branch} (non-ff)"
        fi
      else
        log "[skill_repo] Checked (${branch}, behind=${behind}, ahead=${ahead}, dirty=${dirty})"
      fi
    fi
  else
    log "[skill_repo] WARN: fetch failed (${SKILL_REPO})"
  fi
fi

# 2. Private team KB repo: lock-safe pull + incremental FTS5 reindex
if [[ -n "${KB_REPO}" && -d "${KB_REPO}" && -f "${KB_SYNC_PY}" ]]; then
  if python3 "${KB_SYNC_PY}" --kb-repo "${KB_REPO}" --json sync >/dev/null 2>&1; then
    log "[kb_repo] Synced & reindexed (${KB_REPO})"
  else
    log "[kb_repo] WARN: kb_sync.py sync returned non-zero (${KB_REPO})"
  fi
fi

# 3. Kernel source repo: strictly READ-ONLY fetch (NEVER pulls/rebases over active work)
if [[ -n "${KERNEL_REPO}" && -d "${KERNEL_REPO}/.git" ]]; then
  if git_fetch_retry "${KERNEL_REPO}"; then
    behind="$(git -C "${KERNEL_REPO}" rev-list --count HEAD..origin/main 2>/dev/null || echo 0)"
    log "[kernel_repo] Read-only fetch OK (HEAD behind origin/main by ${behind})"
  else
    log "[kernel_repo] WARN: read-only fetch failed (${KERNEL_REPO})"
  fi
fi
