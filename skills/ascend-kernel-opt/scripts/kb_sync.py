#!/usr/bin/env python3
"""Live multi-agent knowledge base engine for ascend-kernel-opt-skill.

Zero external dependencies (Python 3.8+ standard library only).

Architecture (Option A: Code & Data Decoupled, compatible with single-repo mode):
  - Public/core skill repo holds Tier-1 distilled methodology + scripts + MCP server.
  - Private team KB repo (configured via ASCEND_KB_REPO or ~/.config/ascend-kernel-opt/config.json)
    stores Tier-2 real-time append-only experience files:
      live/cards/<ts>-<author>-<rand4>-<op>-<slug>.md          (immutable experience cards)
      live/verifications/<ts>-<verifier>-<rand4>-<card_id>.json (append-only reproductions/disputes)
      live/board/<op_slug>/<author_slug>.json                   (per-author live operator shard)

Every write touches a unique or author-owned file, eliminating Git merge conflicts across
concurrent agents working on isolated servers/containers.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
INDEX_SCHEMA_VERSION = "5"
KB_MARKER_FILE = ".ascend-kb.json"
INDEX_DB_FILE = ".kb_index.sqlite"
LOCK_FILE = ".kb_sync.lock"
LAST_PULL_FILE = ".kb_last_pull"
DEFAULT_PULL_TTL_SEC = 15
DEFAULT_RADAR_TTL_SEC = 300

VALID_CARD_TYPES = ("win", "dead_end", "pitfall", "compiler_trick", "pattern")
OPT_CARD_TYPES = ("win", "pattern", "compiler_trick")
VALID_VERDICTS = ("reproduced", "disputed", "obsolete", "promoted")
ALL_VERDICTS = ("reproduced", "disputed", "obsolete", "superseded", "promoted")
HIDDEN_BY_DEFAULT_STATUSES = ("superseded", "obsolete")

_LAZY_PLACEHOLDER_VALUES = {
    "none",
    "n/a",
    "na",
    "null",
    "nil",
    "tbd",
    "todo",
    "unknown",
    "general",
    "all",
    "any",
    "no",
    "no regression",
    "no regressions",
    "same as above",
    "无",
    "暂无",
    "未知",
    "通用",
    "同上",
    "无反例",
    "没有",
}
_CASE_OR_VER_TOKEN_RE = re.compile(r"\b(?:v\d{2,}|r\d{2,}|case_?\d+|c0?\d{2,})\b", re.IGNORECASE)
_SIM_TOKEN_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "when", "only", "use", "using",
    "avoid", "into", "over", "under", "than", "then", "also", "more", "less", "each",
    "all", "not", "can", "are", "was", "were", "will", "should", "must", "may", "via",
    "ascend", "ascendc", "950pr", "dav", "3510", "cann", "kernel", "kernels", "general",
}
VALID_FRONTENDS = (
    "tilelang",
    "ascendc",
    "triton-ascend",
    "ccec-llvm",
    "npu-ir",
    "opentile",
    "general",
)

# Sanitization patterns constructed without literal trigger substrings so repo-wide
# static secret greps remain clean.
_SENSITIVE_RULES: List[Tuple[str, re.Pattern[str]]] = [
    ("personal_linux_path", re.compile(r"(?<![A-Za-z0-9_])[/]home/[a-zA-Z0-9._-]+")),
    ("personal_macos_path", re.compile(r"(?<![A-Za-z0-9_])[/]Users/[a-zA-Z0-9._-]+")),
    ("personal_win_path", re.compile(r"[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}")),
    ("github_fine_pat", re.compile(r"\bgithub_[p]at_[A-Za-z0-9_]{20,}")),
    ("gitlab_pat", re.compile(r"\bgl[p]at-[A-Za-z0-9_-]{16,}")),
    ("api_secret_key", re.compile(r"\bs[k]-[A-Za-z0-9_-]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("auth_header_token", re.compile(r"\b[B]earer[ \t]+[A-Za-z0-9._-]{12,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("url_embedded_creds", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@")),
]

_PUBLIC_UPSTREAM_HINTS = (
    "1801zdl/ascend-kernel-opt-skill",
)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_compact() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def slugify(text: str, max_len: int = 36, default: str = "item") -> str:
    s = (text or "").strip().lower()
    s = _SLUG_RE.sub("-", s).strip("-")
    if not s:
        # Preserve deterministic short hash for pure-CJK titles
        h = hashlib.sha1((text or default).encode("utf-8")).hexdigest()[:8]
        return f"{default}-{h}"
    return s[:max_len].strip("-") or default


def cjk_augment(text: str) -> str:
    """Append CJK bigrams/unigrams so SQLite FTS5 unicode61 matches Chinese queries cleanly."""
    if not text:
        return ""
    tokens: List[str] = []
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            if len(run) <= 8:
                tokens.extend(list(run))
    if not tokens:
        return text
    return f"{text}\n{' '.join(tokens)}"


def scan_sensitive(fields: Dict[str, Any]) -> List[str]:
    """Return list of sanitization violations across text fields."""
    violations: List[str] = []
    for key, val in fields.items():
        if val is None:
            continue
        text = json.dumps(val, ensure_ascii=False) if isinstance(val, (list, dict)) else str(val)
        for rule_name, pattern in _SENSITIVE_RULES:
            if pattern.search(text):
                violations.append(
                    f"Field '{key}' triggered sanitization rule '{rule_name}'. "
                    "Replace personal paths with $ASCEND_HOME_PATH or <workspace> and strip tokens/secrets."
                )
    return violations


def get_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "ascend-kernel-opt" / "config.json"


def load_user_config() -> Dict[str, Any]:
    cfg_path = get_config_path()
    if not cfg_path.is_file():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_user_config(updates: Dict[str, Any]) -> Path:
    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    current = load_user_config()
    current.update({k: v for k, v in updates.items() if v is not None})
    cfg_path.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg_path


def get_skill_root() -> Path:
    """Return the skills/ascend-kernel-opt directory containing this script."""
    return Path(__file__).resolve().parent.parent


def resolve_kb_repo(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Resolve the live KB repo directory (Option A: ASCEND_KB_REPO or config; fallback: marked repo)."""
    candidates: List[Optional[str]] = [
        explicit_path,
        os.environ.get("ASCEND_KB_REPO"),
        load_user_config().get("kb_repo"),
    ]
    for raw in candidates:
        if raw:
            return Path(os.path.expanduser(str(raw))).resolve()

    # Fallback: check skill repo root only if explicitly marked as a KB repo (Option B/C)
    skill_repo_root = get_skill_root().parent.parent
    if (skill_repo_root / KB_MARKER_FILE).is_file():
        return skill_repo_root.resolve()
    return None


def resolve_author(explicit_author: Optional[str] = None, kb_repo: Optional[Path] = None) -> str:
    for candidate in (
        explicit_author,
        os.environ.get("ASCEND_KB_AUTHOR"),
        load_user_config().get("author"),
    ):
        if candidate and str(candidate).strip():
            return slugify(str(candidate), max_len=24, default="agent")

    # Try git config user.name
    try:
        cwd = str(kb_repo) if kb_repo and kb_repo.is_dir() else None
        res = subprocess.run(
            ["git", "config", "user.name"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            return slugify(res.stdout.strip(), max_len=24, default="agent")
    except Exception:
        pass

    env_user = os.environ.get("USER") or os.environ.get("USERNAME") or "agent"
    return slugify(env_user, max_len=24, default="agent")


def resolve_pull_ttl(explicit_ttl: Optional[int] = None) -> int:
    if explicit_ttl is not None:
        return max(0, int(explicit_ttl))
    env_val = os.environ.get("ASCEND_KB_PULL_TTL")
    if env_val is not None:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    cfg_val = load_user_config().get("pull_ttl_sec")
    if cfg_val is not None:
        try:
            return max(0, int(cfg_val))
        except ValueError:
            pass
    return DEFAULT_PULL_TTL_SEC


def resolve_radar_ttl(explicit_ttl: Optional[int] = None) -> int:
    if explicit_ttl is not None:
        return max(0, int(explicit_ttl))
    env_val = os.environ.get("ASCEND_RADAR_TTL")
    if env_val is not None:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    cfg_val = load_user_config().get("radar_ttl_sec")
    if cfg_val is not None:
        try:
            return max(0, int(cfg_val))
        except ValueError:
            pass
    return DEFAULT_RADAR_TTL_SEC


def resolve_kernel_repo(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Resolve optional companion kernel source repo for read-only freshness radar."""
    for raw in (
        explicit_path,
        os.environ.get("ASCEND_KERNEL_REPO"),
        load_user_config().get("kernel_repo"),
    ):
        if raw:
            p = Path(os.path.expanduser(str(raw))).resolve()
            if p.is_dir():
                return p
    return None


def resolve_skill_repo(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Resolve public skill repo for read-only freshness radar (auto-detects symlinked git checkout)."""
    for raw in (
        explicit_path,
        os.environ.get("ASCEND_SKILL_REPO"),
        load_user_config().get("skill_repo"),
    ):
        if raw:
            p = Path(os.path.expanduser(str(raw))).resolve()
            if p.is_dir():
                return p

    auto_root = get_skill_root().parent.parent
    if (auto_root / ".git").exists():
        return auto_root.resolve()
    return None


def resolve_auto_update_skill(explicit: Optional[bool] = None) -> bool:
    """Whether to auto fast-forward clean public skill repo on main when behind origin (default: True)."""
    if explicit is not None:
        return bool(explicit)
    env_val = os.environ.get("ASCEND_AUTO_UPDATE_SKILL")
    if env_val is not None:
        low = env_val.strip().lower()
        if low in ("0", "false", "no", "off"):
            return False
        if low in ("1", "true", "yes", "on"):
            return True
    cfg_val = load_user_config().get("auto_update_skill")
    if isinstance(cfg_val, bool):
        return cfg_val
    return True


@contextlib.contextmanager
def repo_lock(kb_repo: Path) -> Iterable[None]:
    kb_repo.mkdir(parents=True, exist_ok=True)
    lock_path = kb_repo / LOCK_FILE
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _run_git(
    kb_repo: Path,
    args: Sequence[str],
    timeout: int = 25,
    extra_env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["git", *args],
        cwd=str(kb_repo),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _is_git_repo(kb_repo: Path) -> bool:
    return (kb_repo / ".git").exists()


def _redact_remote_url(url: Optional[str]) -> Optional[str]:
    """Strip any embedded user/token credentials before exposing remote URL to agents or logs."""
    if not url:
        return url
    return re.sub(r"(https?://)([^/\s:@]+:[^/\s@]+@|[^/\s@]+@)", r"\1***@", url)


def _get_git_remote_url(kb_repo: Path, remote: str = "origin") -> Optional[str]:
    if not _is_git_repo(kb_repo):
        return None
    res = _run_git(kb_repo, ["remote", "get-url", remote], timeout=5)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return None


def _get_git_branch(kb_repo: Path) -> str:
    res = _run_git(kb_repo, ["rev-parse", "--abbrev-ref", "HEAD"], timeout=5)
    if res.returncode == 0:
        branch = res.stdout.strip()
        if branch and branch != "HEAD":
            return branch
    return "main"


def _remote_branch_exists(kb_repo: Path, branch: str, remote: str = "origin") -> bool:
    res = _run_git(kb_repo, ["rev-parse", "--verify", f"refs/remotes/{remote}/{branch}"], timeout=5)
    return res.returncode == 0


def _detect_upstream_ref(repo_path: Path, remote: str = "origin") -> Optional[str]:
    """Detect the default upstream tracking ref (origin/main, origin/master, or origin/HEAD target)."""
    sym = _run_git(repo_path, ["symbolic-ref", "--quiet", "--short", f"refs/remotes/{remote}/HEAD"], timeout=5)
    if sym.returncode == 0 and sym.stdout.strip():
        cand = sym.stdout.strip()
        if _run_git(repo_path, ["rev-parse", "--verify", cand], timeout=5).returncode == 0:
            return cand
    for branch in ("main", "master", _get_git_branch(repo_path)):
        if _remote_branch_exists(repo_path, branch, remote=remote):
            return f"{remote}/{branch}"
    return None


def _probe_single_companion_repo(
    kb_repo: Path,
    repo_key: str,
    repo_path: Optional[Path],
    *,
    force: bool = False,
    no_pull: bool = False,
    radar_ttl: Optional[int] = None,
) -> Dict[str, Any]:
    """Strictly read-only git freshness probe (fetch only; NEVER modifies working tree or branches)."""
    if repo_path is None:
        return {"configured": False}
    if not repo_path.is_dir() or not _is_git_repo(repo_path):
        return {"configured": False, "path": str(repo_path), "reason": "not_git_repo"}

    remote_url = _get_git_remote_url(repo_path)
    if not remote_url:
        return {"configured": True, "path": str(repo_path), "reason": "no_remote", "behind_main": 0}

    ttl = resolve_radar_ttl(radar_ttl)
    meta_key = f"radar_fetch_ts:{repo_key}"
    now = time.time()
    fetched = False
    fetch_reason = "throttled"
    fetch_warning: Optional[str] = None

    should_fetch = not no_pull
    if should_fetch and not force and ttl > 0:
        try:
            con = _open_index(kb_repo)
            try:
                row = con.execute("SELECT value FROM meta_info WHERE key = ?", (meta_key,)).fetchone()
                if row is not None and (now - float(row["value"])) < ttl:
                    should_fetch = False
            finally:
                con.close()
        except Exception:
            pass
    elif no_pull:
        fetch_reason = "no_pull"

    if should_fetch:
        try:
            fetch_res = None
            for attempt in range(1, 3):
                cmd = ["fetch", "--quiet", "origin"]
                if attempt >= 2:
                    cmd = ["-c", "http.version=HTTP/1.1", *cmd]
                fetch_res = _run_git(repo_path, cmd, timeout=12)
                if fetch_res.returncode == 0:
                    break
                time.sleep(0.3 * attempt)
            if fetch_res is not None and fetch_res.returncode == 0:
                fetched = True
                fetch_reason = "fetched"
                try:
                    con = _open_index(kb_repo)
                    try:
                        con.execute(
                            "INSERT OR REPLACE INTO meta_info (key, value) VALUES (?, ?)",
                            (meta_key, f"{time.time():.3f}"),
                        )
                        con.commit()
                    finally:
                        con.close()
                except Exception:
                    pass
            else:
                fetch_reason = "fetch_failed"
                fetch_warning = (fetch_res.stderr.strip() if fetch_res else "unknown")[:160]
        except subprocess.TimeoutExpired:
            fetch_reason = "timeout"
            fetch_warning = "read-only git fetch timed out"

    branch = _get_git_branch(repo_path)
    upstream_ref = _detect_upstream_ref(repo_path)
    behind_main = 0
    ahead_of_main = 0
    latest_commits: List[str] = []

    if upstream_ref:
        rev_behind = _run_git(repo_path, ["rev-list", "--count", f"HEAD..{upstream_ref}"], timeout=5)
        if rev_behind.returncode == 0 and rev_behind.stdout.strip().isdigit():
            behind_main = int(rev_behind.stdout.strip())
        rev_ahead = _run_git(repo_path, ["rev-list", "--count", f"{upstream_ref}..HEAD"], timeout=5)
        if rev_ahead.returncode == 0 and rev_ahead.stdout.strip().isdigit():
            ahead_of_main = int(rev_ahead.stdout.strip())
        if behind_main > 0:
            log_res = _run_git(repo_path, ["log", "--oneline", "-n", "3", f"HEAD..{upstream_ref}"], timeout=5)
            if log_res.returncode == 0:
                latest_commits = [ln.strip() for ln in log_res.stdout.splitlines() if ln.strip()]

    status_res = _run_git(repo_path, ["status", "--porcelain"], timeout=5)
    dirty_files = (
        len([ln for ln in status_res.stdout.splitlines() if ln.strip()])
        if status_res.returncode == 0
        else 0
    )

    auto_updated = False
    applied_commits: List[str] = []
    hint: Optional[str] = None

    # Safe lossless fast-forward auto-update ONLY for the public skill repo when clean on main/master
    if (
        repo_key == "skill_repo"
        and behind_main > 0
        and upstream_ref
        and not no_pull
        and resolve_auto_update_skill()
        and dirty_files == 0
        and ahead_of_main == 0
        and branch in ("main", "master")
    ):
        ff_res = _run_git(repo_path, ["merge", "--ff-only", "--quiet", upstream_ref], timeout=15)
        if ff_res.returncode == 0:
            auto_updated = True
            applied_commits = list(latest_commits)
            behind_main = 0
            latest_commits = []
            hint = (
                f"Auto fast-forwarded skill repo from {upstream_ref} "
                f"({len(applied_commits)} commit(s)); updated SKILL.md & Tier-1 references are now active."
            )

    if not auto_updated and behind_main > 0 and upstream_ref:
        if repo_key == "skill_repo":
            if dirty_files == 0:
                hint = (
                    f"{upstream_ref} has {behind_main} new commit(s). "
                    f"Run 'git -C {repo_path} pull --ff-only' to load updated Tier-1 methodology & scripts."
                )
            else:
                hint = (
                    f"{upstream_ref} has {behind_main} new commit(s) (local skill repo has {dirty_files} dirty file(s)); "
                    "review before pulling."
                )
        else:
            if dirty_files == 0 and branch in ("main", "master"):
                hint = (
                    f"{upstream_ref} has {behind_main} new baseline commit(s). "
                    f"Run 'git -C {repo_path} pull --rebase' to sync latest verified baselines."
                )
            else:
                hint = (
                    f"{upstream_ref} has {behind_main} new baseline commit(s) while on branch '{branch}' "
                    f"(dirty_files={dirty_files}). Do NOT force-pull over uncommitted edits — "
                    f"inspect or rebase onto {upstream_ref} at your next clean checkpoint."
                )

    info: Dict[str, Any] = {
        "configured": True,
        "path": str(repo_path),
        "remote": _redact_remote_url(remote_url),
        "branch": branch,
        "upstream": upstream_ref,
        "fetched": fetched,
        "fetch_status": fetch_reason,
        "behind_main": behind_main,
        "ahead_of_main": ahead_of_main,
        "dirty_files": dirty_files,
    }
    if auto_updated:
        info["auto_updated"] = True
        info["applied_commits"] = applied_commits
    if latest_commits:
        info["latest_upstream_commits"] = latest_commits
    if hint:
        info["hint"] = hint
    if fetch_warning:
        info["warning"] = fetch_warning
    return info


def probe_companion_repos(
    kb_repo: Path,
    *,
    kernel_repo: Optional[Path] = None,
    skill_repo: Optional[Path] = None,
    force: bool = False,
    no_pull: bool = False,
    radar_ttl: Optional[int] = None,
) -> Dict[str, Any]:
    """Probe optional companion repos (kernel source repo read-only; skill repo optional ff-only)."""
    k_path = kernel_repo or resolve_kernel_repo()
    s_path = skill_repo or resolve_skill_repo()
    if k_path is not None and k_path.resolve() == kb_repo.resolve():
        k_path = None
    if s_path is not None and s_path.resolve() == kb_repo.resolve():
        s_path = None

    k_info = _probe_single_companion_repo(
        kb_repo, "kernel_repo", k_path, force=force, no_pull=no_pull, radar_ttl=radar_ttl
    )
    s_info = _probe_single_companion_repo(
        kb_repo, "skill_repo", s_path, force=force, no_pull=no_pull, radar_ttl=radar_ttl
    )
    if s_info.get("auto_updated"):
        try:
            rebuild_index_incremental(kb_repo, include_core=True)
        except Exception:
            pass

    updates: List[Dict[str, Any]] = []
    for key, info in (("kernel_repo", k_info), ("skill_repo", s_info)):
        if info.get("configured") and info.get("auto_updated"):
            updates.append(
                {
                    "repo": key,
                    "auto_updated": True,
                    "upstream": info.get("upstream"),
                    "applied_commits": info.get("applied_commits", []),
                    "hint": info.get("hint"),
                }
            )
        elif info.get("configured") and int(info.get("behind_main") or 0) > 0:
            updates.append(
                {
                    "repo": key,
                    "branch": info.get("branch"),
                    "upstream": info.get("upstream"),
                    "behind_main": info.get("behind_main"),
                    "dirty_files": info.get("dirty_files"),
                    "latest_commits": info.get("latest_upstream_commits", []),
                    "hint": info.get("hint"),
                }
            )

    return {
        "updates_available": bool(updates),
        "updates": updates,
        "repos": {
            "kernel_repo": k_info,
            "skill_repo": s_info,
        },
    }


def check_write_allowed(kb_repo: Path, allow_public_upstream: bool = False) -> None:
    marker_path = kb_repo / KB_MARKER_FILE
    if not marker_path.is_file():
        raise RuntimeError(
            f"Target KB repo '{kb_repo}' is not initialized (missing {KB_MARKER_FILE}).\n"
            "Initialize a private team KB repo with:\n"
            "  python3 kb_sync.py init-kb --path <private-kb-dir> --remote <private-git-url>\n"
            "Or point to an existing cloned team KB repo with:\n"
            "  python3 kb_sync.py configure --kb-repo <cloned-private-kb-dir>"
        )

    marker: Dict[str, Any] = {}
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception:
        pass

    remote_url = _get_git_remote_url(kb_repo) or ""
    low_url = remote_url.lower()
    if any(hint in low_url for hint in _PUBLIC_UPSTREAM_HINTS):
        if not (allow_public_upstream or marker.get("allow_public_upstream")):
            raise RuntimeError(
                "Refusing to write live team experience into the public upstream skill repository "
                f"({_redact_remote_url(remote_url)}). Point ASCEND_KB_REPO to your private team KB repo instead "
                "(or set allow_public_upstream=true if intentionally publishing publicly)."
            )


def git_pull_if_due(
    kb_repo: Path,
    *,
    force: bool = False,
    ttl_sec: Optional[int] = None,
    no_pull: bool = False,
) -> Dict[str, Any]:
    """Pull latest commits from origin with TTL throttling. Caller should hold repo_lock."""
    if no_pull:
        return {"synced": False, "reason": "no_pull"}
    if not _is_git_repo(kb_repo):
        return {"synced": False, "reason": "not_git_repo"}
    remote_url = _get_git_remote_url(kb_repo)
    if not remote_url:
        return {"synced": False, "reason": "no_remote"}

    effective_ttl = resolve_pull_ttl(ttl_sec)
    stamp_file = kb_repo / LAST_PULL_FILE
    now = time.time()
    if not force and effective_ttl > 0 and stamp_file.is_file():
        try:
            last_ts = float(stamp_file.read_text(encoding="utf-8").strip())
            if now - last_ts < effective_ttl:
                return {
                    "synced": False,
                    "reason": "throttled",
                    "seconds_since_last_pull": round(now - last_ts, 2),
                }
        except Exception:
            pass

    branch = _get_git_branch(kb_repo)
    try:
        fetch = None
        for attempt in range(1, 4):
            fetch_cmd = ["fetch", "--quiet", "origin"]
            if attempt >= 2:
                fetch_cmd = ["-c", "http.version=HTTP/1.1", *fetch_cmd]
            fetch = _run_git(kb_repo, fetch_cmd, timeout=25)
            if fetch.returncode == 0:
                break
            time.sleep(0.4 * attempt + random.uniform(0.05, 0.3))
        if fetch is None or fetch.returncode != 0:
            err_txt = fetch.stderr.strip() if fetch else "unknown"
            return {
                "synced": False,
                "warning": f"git fetch failed (working with local cache): {err_txt}",
            }
        if not _remote_branch_exists(kb_repo, branch):
            stamp_file.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            return {"synced": True, "branch": branch, "note": "remote branch not yet created"}

        pull_author = resolve_author(None, kb_repo)
        pull = _run_git(
            kb_repo,
            [
                "-c",
                "http.version=HTTP/1.1",
                "-c",
                f"user.name={pull_author}",
                "-c",
                f"user.email={pull_author}@ascend-kernel-opt.local",
                "pull",
                "--rebase",
                "--autostash",
                "--quiet",
                "origin",
                branch,
            ],
            timeout=25,
        )
        if pull.returncode != 0:
            # Cleanly abort any half-finished rebase so the working tree never stays wedged
            _run_git(kb_repo, ["rebase", "--abort"], timeout=10)
            return {
                "synced": False,
                "warning": f"git pull --rebase failed (working with local cache): {pull.stderr.strip()}",
            }
        stamp_file.write_text(f"{time.time():.3f}\n", encoding="utf-8")
        return {"synced": True, "branch": branch}
    except subprocess.TimeoutExpired:
        return {"synced": False, "warning": "git pull timed out (working with local cache)"}


def git_commit_and_push(
    kb_repo: Path,
    rel_paths: Sequence[str],
    commit_msg: str,
    *,
    author: str,
    push: bool = True,
    max_retries: int = 5,
    stage_all: bool = False,
) -> Dict[str, Any]:
    """Commit unique/author-sharded files and push with conflict-free rebase retries."""
    if not _is_git_repo(kb_repo):
        return {"committed": False, "pushed": False, "note": "KB directory is not a git repo (saved locally only)"}

    branch = _get_git_branch(kb_repo)
    remote_url = _get_git_remote_url(kb_repo)

    # Pull first if remote exists so we start cleanly from tip
    if remote_url and push:
        git_pull_if_due(kb_repo, force=True)

    add_args = ["add", "-A", "--", *rel_paths] if stage_all else ["add", "--", *rel_paths]
    add_res = _run_git(kb_repo, add_args, timeout=10)
    if add_res.returncode != 0:
        raise RuntimeError(f"git add failed: {add_res.stderr.strip()}")

    # Check if there is actually anything staged (e.g. identical board update)
    diff_res = _run_git(kb_repo, ["diff", "--cached", "--quiet"], timeout=10)
    if diff_res.returncode == 0:
        return {"committed": False, "pushed": False, "note": "no content change to commit"}

    # Provide safe fallback git identity so fresh isolated containers never fail commit
    git_name = author or "ascend-agent"
    git_email = f"{git_name}@ascend-kernel-opt.local"
    commit_res = _run_git(
        kb_repo,
        [
            "-c",
            f"user.name={git_name}",
            "-c",
            f"user.email={git_email}",
            "commit",
            "-m",
            commit_msg,
        ],
        timeout=15,
    )
    if commit_res.returncode != 0:
        raise RuntimeError(f"git commit failed: {commit_res.stderr.strip() or commit_res.stdout.strip()}")

    rev_res = _run_git(kb_repo, ["rev-parse", "--short", "HEAD"], timeout=5)
    commit_sha = rev_res.stdout.strip() if rev_res.returncode == 0 else ""

    if not push or not remote_url:
        return {
            "committed": True,
            "commit": commit_sha,
            "pushed": False,
            "note": "local commit only (push disabled or no origin remote configured)",
        }

    last_err = ""
    for attempt in range(1, max_retries + 1):
        push_cmd = ["push", "-u", "origin", branch]
        if attempt >= 2:
            # Fall back to HTTP/1.1 on retries to ride out transient TLS/HTTP2 resets
            push_cmd = ["-c", "http.version=HTTP/1.1", *push_cmd]
        push_res = _run_git(kb_repo, push_cmd, timeout=30)
        if push_res.returncode == 0:
            (kb_repo / LAST_PULL_FILE).write_text(f"{time.time():.3f}\n", encoding="utf-8")
            rev_after = _run_git(kb_repo, ["rev-parse", "--short", "HEAD"], timeout=5)
            return {
                "committed": True,
                "commit": rev_after.stdout.strip() if rev_after.returncode == 0 else commit_sha,
                "pushed": True,
                "branch": branch,
                "attempts": attempt,
            }
        last_err = push_res.stderr.strip() or push_res.stdout.strip()
        # Backoff handles both concurrent teammate pushes and transient TLS handshakes
        time.sleep(min(4.0, 0.4 * attempt) + random.uniform(0.1, 0.5))
        fetch = _run_git(kb_repo, ["-c", "http.version=HTTP/1.1", "fetch", "--quiet", "origin"], timeout=25)
        if fetch.returncode != 0:
            continue
        pull = _run_git(
            kb_repo,
            [
                "-c",
                "http.version=HTTP/1.1",
                "-c",
                f"user.name={git_name}",
                "-c",
                f"user.email={git_email}",
                "pull",
                "--rebase",
                "--autostash",
                "--quiet",
                "origin",
                branch,
            ],
            timeout=25,
        )
        if pull.returncode != 0:
            _run_git(kb_repo, ["rebase", "--abort"], timeout=10)
            last_err = f"rebase retry failed: {pull.stderr.strip()}"
            break

    return {
        "committed": True,
        "commit": commit_sha,
        "pushed": False,
        "branch": branch,
        "warning": f"Committed locally ({commit_sha}), but git push failed after {max_retries} attempts: {last_err}",
    }


# ---------------------------------------------------------------------------
# Lightweight YAML Frontmatter Serializer / Parser (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _yaml_encode_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        inner = ", ".join(_yaml_encode_scalar(x) for x in val)
        return f"[{inner}]"
    return json.dumps(str(val), ensure_ascii=False)


def _yaml_decode_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s in ("null", "~", "None"):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            if s.startswith("[") and s.endswith("]"):
                inner = s[1:-1].strip()
                if not inner:
                    return []
                return [_yaml_decode_scalar(part) for part in inner.split(",")]
            return s.strip('"')
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    try:
        if re.fullmatch(r"-?[0-9]+", s):
            return int(s)
        if re.fullmatch(r"-?[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?", s):
            return float(s)
    except ValueError:
        pass
    return s


def serialize_card_markdown(meta: Dict[str, Any], body: str) -> str:
    ordered_keys = [
        "id",
        "type",
        "title",
        "operator",
        "frontend",
        "soc",
        "cann",
        "kernel_type",
        "core_count",
        "bottleneck",
        "before_us",
        "after_us",
        "speedup",
        "metric_note",
        "cold_l2",
        "accuracy_pass",
        "shape_regime",
        "author",
        "created_at",
        "status",
        "supersedes",
        "tags",
        "warnings",
        "summary",
        "trigger_bounds",
        "anti_conditions",
        "general_principle",
        "actionable_recipe",
    ]
    lines = ["---"]
    emitted = set()
    for k in ordered_keys:
        if k in meta and meta[k] is not None:
            lines.append(f"{k}: {_yaml_encode_scalar(meta[k])}")
            emitted.add(k)
    for k in sorted(meta.keys()):
        if k not in emitted and meta[k] is not None:
            lines.append(f"{k}: {_yaml_encode_scalar(meta[k])}")
    lines.append("---")
    lines.append("")
    lines.append(body.rstrip())
    lines.append("")
    return "\n".join(lines)


def parse_card_markdown(text: str) -> Tuple[Dict[str, Any], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for line in lines[1:end_idx]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if current_list_key and re.match(r"^\s*-\s+", line):
            item_raw = re.sub(r"^\s*-\s+", "", line, count=1)
            meta.setdefault(current_list_key, []).append(_yaml_decode_scalar(item_raw))
            continue
        current_list_key = None
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val_raw = v.strip()
            if val_raw == "":
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = _yaml_decode_scalar(val_raw)

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


# ---------------------------------------------------------------------------
# SQLite FTS5 Index Engine
# ---------------------------------------------------------------------------

def _open_index(kb_repo: Path) -> sqlite3.Connection:
    db_path = kb_repo / INDEX_DB_FILE
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS meta_info (key TEXT PRIMARY KEY, value TEXT)")
    ver_row = con.execute("SELECT value FROM meta_info WHERE key = 'index_schema_version'").fetchone()
    if ver_row is None or ver_row["value"] != INDEX_SCHEMA_VERSION:
        # Pure derived local cache: cleanly reset tables when schema evolves
        con.executescript(
            """
            DROP TABLE IF EXISTS file_state;
            DROP TABLE IF EXISTS cards;
            DROP TABLE IF EXISTS cards_fts;
            DROP TABLE IF EXISTS verifications;
            DROP TABLE IF EXISTS board_shards;
            DROP TABLE IF EXISTS board_shards_fts;
            DROP TABLE IF EXISTS core_docs;
            DROP TABLE IF EXISTS core_docs_fts;
            """
        )
        con.execute(
            "INSERT OR REPLACE INTO meta_info (key, value) VALUES ('index_schema_version', ?)",
            (INDEX_SCHEMA_VERSION,),
        )
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS file_state (
            rel_path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cards (
            id TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL,
            type TEXT NOT NULL,
            title TEXT NOT NULL,
            operator TEXT NOT NULL,
            frontend TEXT NOT NULL,
            soc TEXT NOT NULL,
            cann TEXT NOT NULL,
            kernel_type TEXT NOT NULL DEFAULT '',
            core_count TEXT NOT NULL DEFAULT '',
            bottleneck TEXT NOT NULL,
            before_us REAL,
            after_us REAL,
            speedup REAL,
            metric_note TEXT,
            cold_l2 INTEGER,
            accuracy_pass INTEGER,
            shape_regime TEXT,
            author TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            supersedes_json TEXT NOT NULL DEFAULT '[]',
            tags_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL,
            summary TEXT NOT NULL,
            trigger_bounds TEXT NOT NULL DEFAULT '',
            anti_conditions TEXT NOT NULL DEFAULT '',
            general_principle TEXT NOT NULL DEFAULT '',
            actionable_recipe TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
            id UNINDEXED,
            title,
            operator,
            frontend,
            bottleneck,
            tags,
            summary,
            trigger_bounds,
            anti_conditions,
            general_principle,
            actionable_recipe,
            body,
            search_tokens,
            tokenize="unicode61 tokenchars '_-'"
        );
        CREATE TABLE IF NOT EXISTS verifications (
            id TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL,
            card_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            verifier TEXT NOT NULL,
            soc TEXT,
            cann TEXT,
            note TEXT,
            superseded_by TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_verif_card ON verifications(card_id);
        CREATE TABLE IF NOT EXISTS board_shards (
            shard_key TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL,
            operator TEXT NOT NULL,
            op_slug TEXT NOT NULL,
            author TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS board_shards_fts USING fts5(
            shard_key UNINDEXED,
            operator,
            frontend,
            bottleneck,
            trying_now,
            dead_ends,
            next_step,
            search_tokens,
            tokenize="unicode61 tokenchars '_-'"
        );
        CREATE TABLE IF NOT EXISTS core_docs (
            rel_path TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            body TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS core_docs_fts USING fts5(
            rel_path UNINDEXED,
            title,
            summary,
            body,
            search_tokens,
            tokenize="unicode61 tokenchars '_-'"
        );
        """
    )
    return con


def rebuild_index_incremental(kb_repo: Path, include_core: bool = True) -> Dict[str, int]:
    """Incrementally sync SQLite FTS5 index against files on disk."""
    con = _open_index(kb_repo)
    try:
        existing_state: Dict[str, Tuple[int, int]] = {
            row["rel_path"]: (row["mtime_ns"], row["size"])
            for row in con.execute("SELECT rel_path, mtime_ns, size FROM file_state")
        }
        seen_paths: set[str] = set()
        updated_files = 0

        # 1. Index live/cards/*.md
        cards_dir = kb_repo / "live" / "cards"
        if cards_dir.is_dir():
            for fp in sorted(cards_dir.glob("*.md")):
                rel = fp.relative_to(kb_repo).as_posix()
                seen_paths.add(rel)
                st = fp.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if existing_state.get(rel) == sig:
                    continue
                text = fp.read_text(encoding="utf-8", errors="replace")
                meta, body = parse_card_markdown(text)
                card_id = str(meta.get("id") or fp.stem)
                tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
                warnings = meta.get("warnings") if isinstance(meta.get("warnings"), list) else []
                raw_sup = meta.get("supersedes")
                if isinstance(raw_sup, list):
                    supersedes = [str(s).strip() for s in raw_sup if str(s).strip()]
                elif isinstance(raw_sup, str) and raw_sup.strip():
                    supersedes = [raw_sup.strip()]
                else:
                    supersedes = []
                tags_str = " ".join(str(t) for t in tags)

                before_us = meta.get("before_us")
                after_us = meta.get("after_us")
                speedup = meta.get("speedup")
                if speedup is None and isinstance(before_us, (int, float)) and isinstance(after_us, (int, float)) and after_us > 0:
                    speedup = round(float(before_us) / float(after_us), 3)

                row_vals = (
                    card_id,
                    rel,
                    str(meta.get("type") or "pattern"),
                    str(meta.get("title") or fp.stem),
                    str(meta.get("operator") or "general"),
                    str(meta.get("frontend") or "general"),
                    str(meta.get("soc") or "unknown"),
                    str(meta.get("cann") or "unknown"),
                    str(meta.get("kernel_type") or ""),
                    str(meta.get("core_count") or ""),
                    str(meta.get("bottleneck") or "general"),
                    float(before_us) if isinstance(before_us, (int, float)) else None,
                    float(after_us) if isinstance(after_us, (int, float)) else None,
                    float(speedup) if isinstance(speedup, (int, float)) else None,
                    str(meta.get("metric_note") or ""),
                    1 if meta.get("cold_l2") is True else (0 if meta.get("cold_l2") is False else None),
                    1 if meta.get("accuracy_pass") is True else (0 if meta.get("accuracy_pass") is False else None),
                    str(meta.get("shape_regime") or ""),
                    str(meta.get("author") or "unknown"),
                    str(meta.get("created_at") or ""),
                    str(meta.get("status") or "candidate"),
                    json.dumps(supersedes, ensure_ascii=False),
                    json.dumps(tags, ensure_ascii=False),
                    json.dumps(warnings, ensure_ascii=False),
                    str(meta.get("summary") or ""),
                    str(meta.get("trigger_bounds") or ""),
                    str(meta.get("anti_conditions") or ""),
                    str(meta.get("general_principle") or ""),
                    str(meta.get("actionable_recipe") or ""),
                    body,
                )
                con.execute(
                    """
                    INSERT OR REPLACE INTO cards (
                        id, rel_path, type, title, operator, frontend, soc, cann, kernel_type, core_count, bottleneck,
                        before_us, after_us, speedup, metric_note, cold_l2, accuracy_pass,
                        shape_regime, author, created_at, status, supersedes_json, tags_json,
                        warnings_json, summary, trigger_bounds, anti_conditions, general_principle,
                        actionable_recipe, body
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row_vals,
                )
                con.execute("DELETE FROM cards_fts WHERE id = ?", (card_id,))
                trigger_str = str(meta.get("trigger_bounds") or "")
                anti_str = str(meta.get("anti_conditions") or "")
                principle_str = str(meta.get("general_principle") or "")
                recipe_str = str(meta.get("actionable_recipe") or "")
                search_tokens = cjk_augment(
                    "\n".join(
                        [
                            str(meta.get("title") or ""),
                            str(meta.get("operator") or ""),
                            str(meta.get("frontend") or ""),
                            str(meta.get("kernel_type") or ""),
                            str(meta.get("core_count") or ""),
                            str(meta.get("bottleneck") or ""),
                            tags_str,
                            str(meta.get("summary") or ""),
                            trigger_str,
                            anti_str,
                            principle_str,
                            recipe_str,
                            body,
                        ]
                    )
                )
                con.execute(
                    """
                    INSERT INTO cards_fts (
                        id, title, operator, frontend, bottleneck, tags, summary,
                        trigger_bounds, anti_conditions, general_principle, actionable_recipe,
                        body, search_tokens
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        card_id,
                        str(meta.get("title") or fp.stem),
                        str(meta.get("operator") or "general"),
                        str(meta.get("frontend") or "general"),
                        str(meta.get("bottleneck") or "general"),
                        tags_str,
                        str(meta.get("summary") or ""),
                        trigger_str,
                        anti_str,
                        principle_str,
                        recipe_str,
                        body,
                        search_tokens,
                    ),
                )
                con.execute(
                    "INSERT OR REPLACE INTO file_state (rel_path, mtime_ns, size) VALUES (?, ?, ?)",
                    (rel, sig[0], sig[1]),
                )
                updated_files += 1

        # 2. Index live/verifications/*.json
        verif_dir = kb_repo / "live" / "verifications"
        if verif_dir.is_dir():
            for fp in sorted(verif_dir.glob("*.json")):
                rel = fp.relative_to(kb_repo).as_posix()
                seen_paths.add(rel)
                st = fp.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if existing_state.get(rel) == sig:
                    continue
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                vid = str(data.get("id") or fp.stem)
                con.execute(
                    """
                    INSERT OR REPLACE INTO verifications (
                        id, rel_path, card_id, verdict, verifier, soc, cann, note, superseded_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        vid,
                        rel,
                        str(data.get("card_id") or ""),
                        str(data.get("verdict") or "reproduced"),
                        str(data.get("verifier") or "unknown"),
                        str(data.get("soc") or ""),
                        str(data.get("cann") or ""),
                        str(data.get("note") or ""),
                        str(data.get("superseded_by") or ""),
                        str(data.get("created_at") or ""),
                    ),
                )
                con.execute(
                    "INSERT OR REPLACE INTO file_state (rel_path, mtime_ns, size) VALUES (?, ?, ?)",
                    (rel, sig[0], sig[1]),
                )
                updated_files += 1

        # 3. Index live/board/<op_slug>/<author_slug>.json
        board_dir = kb_repo / "live" / "board"
        if board_dir.is_dir():
            for fp in sorted(board_dir.glob("*/*.json")):
                rel = fp.relative_to(kb_repo).as_posix()
                seen_paths.add(rel)
                st = fp.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if existing_state.get(rel) == sig:
                    continue
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                op_slug = fp.parent.name
                author_slug = fp.stem
                shard_key = f"{op_slug}/{author_slug}"
                con.execute(
                    """
                    INSERT OR REPLACE INTO board_shards (
                        shard_key, rel_path, operator, op_slug, author, updated_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shard_key,
                        rel,
                        str(data.get("operator") or op_slug),
                        op_slug,
                        str(data.get("author") or author_slug),
                        str(data.get("updated_at") or ""),
                        json.dumps(data, ensure_ascii=False),
                    ),
                )
                dead_ends_text = " ; ".join(str(x) for x in (data.get("dead_ends") or []))
                b_op = str(data.get("operator") or op_slug)
                b_fe = str(data.get("frontend") or "")
                b_bn = str(data.get("bottleneck") or "")
                b_try = str(data.get("trying_now") or "")
                b_next = str(data.get("next_step") or "")
                con.execute("DELETE FROM board_shards_fts WHERE shard_key = ?", (shard_key,))
                con.execute(
                    """
                    INSERT INTO board_shards_fts (
                        shard_key, operator, frontend, bottleneck, trying_now, dead_ends, next_step, search_tokens
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shard_key,
                        b_op,
                        b_fe,
                        b_bn,
                        b_try,
                        dead_ends_text,
                        b_next,
                        cjk_augment("\n".join([b_op, b_fe, b_bn, b_try, dead_ends_text, b_next, str(data.get("best_metric") or "")])),
                    ),
                )
                con.execute(
                    "INSERT OR REPLACE INTO file_state (rel_path, mtime_ns, size) VALUES (?, ?, ?)",
                    (rel, sig[0], sig[1]),
                )
                updated_files += 1

        # 4. Optionally index Tier-1 curated skill references/ for unified lookup
        if include_core:
            refs_dir = get_skill_root() / "references"
            if refs_dir.is_dir():
                for fp in sorted(refs_dir.rglob("*.md")):
                    if fp.name == "_TEMPLATE.md":
                        continue
                    rel = "core:" + fp.relative_to(refs_dir).as_posix()
                    seen_paths.add(rel)
                    st = fp.stat()
                    sig = (st.st_mtime_ns, st.st_size)
                    if existing_state.get(rel) == sig:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="replace")
                    first_heading = fp.stem
                    summary_lines: List[str] = []
                    for line in text.splitlines():
                        s = line.strip()
                        if s.startswith("# ") and first_heading == fp.stem:
                            first_heading = s[2:].strip()
                        elif s and not s.startswith("#") and len(summary_lines) < 3:
                            summary_lines.append(s)
                    summary = " ".join(summary_lines)[:260]
                    con.execute(
                        "INSERT OR REPLACE INTO core_docs (rel_path, title, summary, body) VALUES (?, ?, ?, ?)",
                        (rel, first_heading, summary, text),
                    )
                    con.execute("DELETE FROM core_docs_fts WHERE rel_path = ?", (rel,))
                    con.execute(
                        "INSERT INTO core_docs_fts (rel_path, title, summary, body, search_tokens) VALUES (?, ?, ?, ?, ?)",
                        (rel, first_heading, summary, text, cjk_augment(f"{first_heading}\n{text}")),
                    )
                    con.execute(
                        "INSERT OR REPLACE INTO file_state (rel_path, mtime_ns, size) VALUES (?, ?, ?)",
                        (rel, sig[0], sig[1]),
                    )
                    updated_files += 1

        # 5. Prune deleted files from index
        deleted_paths = set(existing_state.keys()) - seen_paths
        for rel in deleted_paths:
            if rel.startswith("live/cards/"):
                row = con.execute("SELECT id FROM cards WHERE rel_path = ?", (rel,)).fetchone()
                if row:
                    con.execute("DELETE FROM cards_fts WHERE id = ?", (row["id"],))
                    con.execute("DELETE FROM cards WHERE id = ?", (row["id"],))
            elif rel.startswith("live/verifications/"):
                con.execute("DELETE FROM verifications WHERE rel_path = ?", (rel,))
            elif rel.startswith("live/board/"):
                brow = con.execute("SELECT shard_key FROM board_shards WHERE rel_path = ?", (rel,)).fetchone()
                if brow:
                    con.execute("DELETE FROM board_shards_fts WHERE shard_key = ?", (brow["shard_key"],))
                con.execute("DELETE FROM board_shards WHERE rel_path = ?", (rel,))
            elif rel.startswith("core:"):
                con.execute("DELETE FROM core_docs WHERE rel_path = ?", (rel,))
                con.execute("DELETE FROM core_docs_fts WHERE rel_path = ?", (rel,))
            con.execute("DELETE FROM file_state WHERE rel_path = ?", (rel,))

        con.commit()
        counts = {
            "cards": con.execute("SELECT COUNT(*) FROM cards").fetchone()[0],
            "verifications": con.execute("SELECT COUNT(*) FROM verifications").fetchone()[0],
            "board_shards": con.execute("SELECT COUNT(*) FROM board_shards").fetchone()[0],
            "core_docs": con.execute("SELECT COUNT(*) FROM core_docs").fetchone()[0],
            "updated_files": updated_files,
            "deleted_files": len(deleted_paths),
        }
        return counts
    finally:
        con.close()


def _build_fts_query(raw_query: str) -> str:
    """Convert arbitrary English/Chinese query into a safe FTS5 MATCH expression."""
    augmented = cjk_augment(raw_query or "")
    # Extract alphanumeric/underscore/hyphen and CJK tokens
    raw_tokens = re.findall(r"[A-Za-z0-9_.-]+|[\u4e00-\u9fff]+", augmented)
    # Deduplicate preserving order, drop tiny punctuation-only tokens
    seen: set[str] = set()
    tokens: List[str] = []
    for tok in raw_tokens:
        clean = tok.strip(".-_")
        if not clean:
            continue
        low = clean.lower()
        if low in seen:
            continue
        seen.add(low)
        # Escape double quotes inside token and quote it so FTS5 operators (AND/OR/NOT/:/-) never syntax-error
        safe = clean.replace('"', '""')
        tokens.append(f'"{safe}"')
        if len(tokens) >= 16:
            break
    if not tokens:
        return ""
    return " OR ".join(tokens)


def _aggregate_verifications(con: sqlite3.Connection, card_id: str, base_status: str) -> Dict[str, Any]:
    rows = con.execute(
        "SELECT verdict, verifier, soc, cann, note, superseded_by, created_at FROM verifications WHERE card_id = ? ORDER BY created_at ASC",
        (card_id,),
    ).fetchall()
    reproduced_by: set[str] = set()
    disputed_by: set[str] = set()
    obsolete_by: set[str] = set()
    promoted_by: set[str] = set()
    superseded_by_ids: List[str] = []
    items: List[Dict[str, Any]] = []
    for r in rows:
        v = r["verdict"]
        who = r["verifier"]
        if v == "reproduced":
            reproduced_by.add(who)
        elif v == "disputed":
            disputed_by.add(who)
        elif v == "obsolete":
            obsolete_by.add(who)
        elif v == "promoted":
            promoted_by.add(who)
        elif v == "superseded":
            sup_id = (r["superseded_by"] or "").strip()
            superseded_by_ids.append(sup_id or who)
        items.append(dict(r))

    if base_status == "promoted" or promoted_by:
        eff_status = "promoted"
    elif superseded_by_ids:
        eff_status = "superseded"
    elif obsolete_by:
        eff_status = "obsolete"
    elif len(disputed_by) > len(reproduced_by):
        eff_status = "disputed"
    elif reproduced_by:
        eff_status = "verified"
    else:
        eff_status = base_status or "candidate"

    return {
        "effective_status": eff_status,
        "reproduced_count": len(reproduced_by),
        "disputed_count": len(disputed_by),
        "obsolete_count": len(obsolete_by),
        "superseded_by": superseded_by_ids[-1] if superseded_by_ids else None,
        "verifications": items,
    }


def _compute_card_tier(eff_status: str, operator: str, reproduced_count: int) -> str:
    st = (eff_status or "").lower()
    if st in ("promoted", "verified") or (operator or "").strip().lower() == "general" or reproduced_count >= 1:
        return "verified-law"
    return "local-note"


def _row_to_card_summary(con: sqlite3.Connection, row: sqlite3.Row, include_body: bool = False) -> Dict[str, Any]:
    agg = _aggregate_verifications(con, row["id"], row["status"])
    tier = _compute_card_tier(agg["effective_status"], row["operator"], agg["reproduced_count"])
    item: Dict[str, Any] = {
        "id": row["id"],
        "type": row["type"],
        "tier": tier,
        "title": row["title"],
        "operator": row["operator"],
        "frontend": row["frontend"],
        "soc": row["soc"],
        "cann": row["cann"],
        "kernel_type": row["kernel_type"],
        "core_count": row["core_count"],
        "bottleneck": row["bottleneck"],
        "before_us": row["before_us"],
        "after_us": row["after_us"],
        "speedup": row["speedup"],
        "metric_note": row["metric_note"],
        "cold_l2": bool(row["cold_l2"]) if row["cold_l2"] is not None else None,
        "accuracy_pass": bool(row["accuracy_pass"]) if row["accuracy_pass"] is not None else None,
        "shape_regime": row["shape_regime"],
        "author": row["author"],
        "created_at": row["created_at"],
        "status": agg["effective_status"],
        "supersedes": json.loads(row["supersedes_json"] or "[]"),
        "superseded_by": agg["superseded_by"],
        "reproduced_count": agg["reproduced_count"],
        "disputed_count": agg["disputed_count"],
        "tags": json.loads(row["tags_json"] or "[]"),
        "warnings": json.loads(row["warnings_json"] or "[]"),
        "summary": row["summary"],
        "trigger_bounds": row["trigger_bounds"],
        "anti_conditions": row["anti_conditions"],
        "general_principle": row["general_principle"],
        "actionable_recipe": row["actionable_recipe"],
        "rel_path": row["rel_path"],
    }
    if include_body:
        item["body"] = row["body"]
        item["verifications"] = agg["verifications"]
    return item


# ---------------------------------------------------------------------------
# High-Level Service Operations (Called by CLI and MCP Server)
# ---------------------------------------------------------------------------

def init_kb_repo(
    path: str,
    *,
    remote: Optional[str] = None,
    author: Optional[str] = None,
    set_default: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    kb_repo = Path(os.path.expanduser(path)).resolve()
    kb_repo.mkdir(parents=True, exist_ok=True)

    for sub in ("live/cards", "live/verifications", "live/board"):
        d = kb_repo / sub
        d.mkdir(parents=True, exist_ok=True)
        gitkeep = d / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.write_text("", encoding="utf-8")

    marker_path = kb_repo / KB_MARKER_FILE
    if not marker_path.exists():
        marker_data = {
            "schema_version": SCHEMA_VERSION,
            "mode": "team-live-kb",
            "allow_public_upstream": bool(allow_public_upstream),
            "created_at": utc_now_iso(),
        }
        marker_path.write_text(json.dumps(marker_data, indent=2) + "\n", encoding="utf-8")

    gi_path = kb_repo / ".gitignore"
    gi_entries = [INDEX_DB_FILE, f"{INDEX_DB_FILE}-wal", f"{INDEX_DB_FILE}-shm", LOCK_FILE, LAST_PULL_FILE, "__pycache__/"]
    if gi_path.exists():
        existing_lines = gi_path.read_text(encoding="utf-8").splitlines()
    else:
        existing_lines = []
    missing = [e for e in gi_entries if e not in existing_lines]
    if missing:
        prefix = "\n".join(existing_lines).rstrip()
        block = "\n".join(missing)
        gi_path.write_text((prefix + "\n\n" if prefix else "") + "# ascend-kernel-opt live KB local cache\n" + block + "\n", encoding="utf-8")

    readme_path = kb_repo / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            "# Team Live Ascend Kernel Optimization KB\n\n"
            "Private real-time experience store paired with `ascend-kernel-opt-skill`.\n\n"
            "## Layout (Zero-Conflict Append-Only)\n"
            "- `live/cards/*.md` — Immutable optimization wins, dead ends, pitfalls, and compiler tricks.\n"
            "- `live/verifications/*.json` — Append-only reproductions, disputes, and obsolescence marks.\n"
            "- `live/board/<operator>/<author>.json` — Per-author operator progress shards.\n\n"
            "## Teammate Onboarding\n"
            "```bash\n"
            "git clone <this-private-repo-url> ~/ascend-team-kb\n"
            "python3 <skill-path>/scripts/kb_sync.py configure --kb-repo ~/ascend-team-kb --author <your-name>\n"
            "```\n",
            encoding="utf-8",
        )

    git_info: Dict[str, Any] = {}
    if not _is_git_repo(kb_repo):
        init_res = _run_git(kb_repo, ["init", "-b", "main"], timeout=10)
        if init_res.returncode != 0:
            _run_git(kb_repo, ["init"], timeout=10)
        git_info["initialized_git"] = True

    if remote:
        existing_remote = _get_git_remote_url(kb_repo)
        if existing_remote:
            _run_git(kb_repo, ["remote", "set-url", "origin", remote], timeout=5)
        else:
            _run_git(kb_repo, ["remote", "add", "origin", remote], timeout=5)
        git_info["remote"] = remote

    eff_author = resolve_author(author, kb_repo)
    # Create initial commit if repo has no commits yet
    head_check = _run_git(kb_repo, ["rev-parse", "--verify", "HEAD"], timeout=5)
    if head_check.returncode != 0:
        _run_git(kb_repo, ["add", KB_MARKER_FILE, ".gitignore", "README.md", "live"], timeout=10)
        c_res = _run_git(
            kb_repo,
            [
                "-c",
                f"user.name={eff_author}",
                "-c",
                f"user.email={eff_author}@ascend-kernel-opt.local",
                "commit",
                "-m",
                "chore(kb): initialize live team experience store",
            ],
            timeout=15,
        )
        git_info["initial_commit"] = c_res.returncode == 0

    cfg_path: Optional[Path] = None
    if set_default:
        cfg_path = save_user_config({"kb_repo": str(kb_repo), "author": eff_author})

    with repo_lock(kb_repo):
        counts = rebuild_index_incremental(kb_repo, include_core=True)

    return {
        "ok": True,
        "kb_repo": str(kb_repo),
        "author": eff_author,
        "config_saved": str(cfg_path) if cfg_path else None,
        "git": git_info,
        "index": counts,
    }


def kb_sync_status(
    *,
    kb_repo: Optional[Path] = None,
    kernel_repo: Optional[Path] = None,
    skill_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {
            "configured": False,
            "kb_repo": str(repo) if repo else None,
            "hint": (
                "No live team KB repo configured yet. Set ASCEND_KB_REPO=<path> or run: "
                "python3 kb_sync.py configure --kb-repo <cloned-private-kb-dir>"
            ),
        }
    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        counts = rebuild_index_incremental(repo, include_core=True)
        remote_url = _get_git_remote_url(repo)
        branch = _get_git_branch(repo) if _is_git_repo(repo) else None
        has_marker = (repo / KB_MARKER_FILE).is_file()
        radar = probe_companion_repos(
            repo,
            kernel_repo=kernel_repo,
            skill_repo=skill_repo,
            force=force_pull,
            no_pull=no_pull,
        )
        return {
            "configured": True,
            "kb_repo": str(repo),
            "initialized": has_marker,
            "branch": branch,
            "remote": _redact_remote_url(remote_url),
            "author": resolve_author(None, repo),
            "sync": sync_info,
            "counts": counts,
            "repo_radar": radar,
        }


def _query_cards_filtered(
    con: sqlite3.Connection,
    *,
    fts_q: str,
    raw_query: str,
    operator: Optional[str],
    frontend: Optional[str],
    card_type: Optional[str],
    bottleneck: Optional[str],
    kernel_type: Optional[str] = None,
    include_dead_ends: bool,
    wanted_status: Optional[str],
    show_obsolete: bool,
    limit: int,
    exclude_ids: Optional[set[str]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    where: List[str] = []
    params: List[Any] = []
    if operator:
        where.append("LOWER(c.operator) LIKE ?")
        params.append(f"%{operator.strip().lower()}%")
    if frontend:
        where.append("LOWER(c.frontend) LIKE ?")
        params.append(f"%{frontend.strip().lower()}%")
    if card_type:
        where.append("LOWER(c.type) = ?")
        params.append(card_type.strip().lower())
    if not include_dead_ends:
        where.append("LOWER(c.type) != 'dead_end'")
    if bottleneck:
        where.append("LOWER(c.bottleneck) LIKE ?")
        params.append(f"%{bottleneck.strip().lower()}%")
    if kernel_type:
        kt = kernel_type.strip().lower()
        where.append("(LOWER(c.kernel_type) = ? OR LOWER(c.kernel_type) = 'general' OR c.kernel_type = '')")
        params.append(kt)

    fetch_cap = max(limit * 5, 50)
    rows: List[sqlite3.Row] = []
    if fts_q:
        sql = """
            SELECT c.*, bm25(cards_fts, 0.0, 4.0, 3.0, 2.0, 2.5, 2.5, 2.0, 3.0, 1.0, 1.0) AS rank
            FROM cards_fts
            JOIN cards c ON c.id = cards_fts.id
            WHERE cards_fts MATCH ?
        """
        q_params: List[Any] = [fts_q]
        if where:
            sql += " AND " + " AND ".join(where)
            q_params.extend(params)
        sql += " ORDER BY rank ASC, c.created_at DESC LIMIT ?"
        q_params.append(fetch_cap)
        rows = con.execute(sql, q_params).fetchall()

        if not rows and raw_query.strip():
            like_pat = f"%{raw_query.strip().lower()}%"
            fb_sql = """
                SELECT c.*, 0.0 AS rank FROM cards c
                WHERE (
                    LOWER(c.title) LIKE ? OR LOWER(c.summary) LIKE ? OR
                    LOWER(c.actionable_recipe) LIKE ? OR LOWER(c.body) LIKE ? OR
                    LOWER(c.tags_json) LIKE ?
                )
            """
            fb_params: List[Any] = [like_pat, like_pat, like_pat, like_pat, like_pat]
            if where:
                fb_sql += " AND " + " AND ".join(where)
                fb_params.extend(params)
            fb_sql += " ORDER BY c.created_at DESC LIMIT ?"
            fb_params.append(fetch_cap)
            rows = con.execute(fb_sql, fb_params).fetchall()
    else:
        sql = "SELECT c.*, 0.0 AS rank FROM cards c"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY c.created_at DESC LIMIT ?"
        params.append(fetch_cap)
        rows = con.execute(sql, params).fetchall()

    results: List[Dict[str, Any]] = []
    hidden_obsolete_count = 0
    skip_ids = exclude_ids or set()
    candidates_scored: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, r in enumerate(rows):
        if r["id"] in skip_ids:
            continue
        summary_obj = _row_to_card_summary(con, r, include_body=False)
        eff_st = summary_obj["status"].lower()
        if not show_obsolete and eff_st in HIDDEN_BY_DEFAULT_STATUSES:
            hidden_obsolete_count += 1
            continue
        if wanted_status and eff_st != wanted_status:
            continue
        # Tiered retrieval: prioritize verified-law (promoted/verified/general) above local-note
        tier_rank = 0 if summary_obj.get("tier") == "verified-law" else 1
        candidates_scored.append((tier_rank, idx, summary_obj))
    candidates_scored.sort(key=lambda t: (t[0], t[1]))
    results = [t[2] for t in candidates_scored[:limit]]
    return results, hidden_obsolete_count


def kb_search(
    *,
    query: str = "",
    operator: Optional[str] = None,
    frontend: Optional[str] = None,
    card_type: Optional[str] = None,
    bottleneck: Optional[str] = None,
    kernel_type: Optional[str] = None,
    status: Optional[str] = None,
    include_dead_ends: bool = True,
    include_obsolete: bool = False,
    include_core: bool = True,
    include_board: bool = True,
    cross_operator_fallback: bool = True,
    limit: int = 8,
    kb_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {
            "configured": False,
            "live_cards": [],
            "cross_operator_cards": [],
            "board_hints": [],
            "core_refs": [],
            "hint": "Set ASCEND_KB_REPO or run kb_sync.py configure --kb-repo <private-kb-dir>.",
        }

    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=include_core)
        con = _open_index(repo)
        try:
            fts_q = _build_fts_query(query)
            wanted_status = status.strip().lower() if status else None
            show_obsolete = include_obsolete or (wanted_status in HIDDEN_BY_DEFAULT_STATUSES)

            live_cards, hidden_obsolete_count = _query_cards_filtered(
                con,
                fts_q=fts_q,
                raw_query=query,
                operator=operator,
                frontend=frontend,
                card_type=card_type,
                bottleneck=bottleneck,
                kernel_type=kernel_type,
                include_dead_ends=include_dead_ends,
                wanted_status=wanted_status,
                show_obsolete=show_obsolete,
                limit=limit,
            )

            # Cross-operator fallback: if operator-filtered hits are sparse, surface matching
            # methods discovered on OTHER operators for the same query/bottleneck/frontend.
            cross_operator_cards: List[Dict[str, Any]] = []
            if (
                cross_operator_fallback
                and operator
                and len(live_cards) < min(limit, 3)
                and (fts_q or bottleneck or frontend or card_type)
            ):
                seen_ids = {c["id"] for c in live_cards}
                cross_operator_cards, cross_hidden = _query_cards_filtered(
                    con,
                    fts_q=fts_q,
                    raw_query=query,
                    operator=None,
                    frontend=frontend,
                    card_type=card_type,
                    bottleneck=bottleneck,
                    kernel_type=kernel_type,
                    include_dead_ends=include_dead_ends,
                    wanted_status=wanted_status,
                    show_obsolete=show_obsolete,
                    limit=min(limit, 5),
                    exclude_ids=seen_ids,
                )
                hidden_obsolete_count += cross_hidden

            # Board hints: surface live teammate trying_now & dead_ends even before a card is published
            board_hints: List[Dict[str, Any]] = []
            if include_board:
                b_rows: List[sqlite3.Row] = []
                if fts_q:
                    b_rows = con.execute(
                        """
                        SELECT b.payload_json, bm25(board_shards_fts) AS rank
                        FROM board_shards_fts
                        JOIN board_shards b ON b.shard_key = board_shards_fts.shard_key
                        WHERE board_shards_fts MATCH ?
                        ORDER BY rank ASC, b.updated_at DESC
                        LIMIT 5
                        """,
                        (fts_q,),
                    ).fetchall()
                elif operator or bottleneck or frontend:
                    b_where: List[str] = []
                    b_params: List[Any] = []
                    if operator:
                        b_where.append("LOWER(b.operator) LIKE ?")
                        b_params.append(f"%{operator.strip().lower()}%")
                    b_sql = "SELECT b.payload_json FROM board_shards b"
                    if b_where:
                        b_sql += " WHERE " + " AND ".join(b_where)
                    b_sql += " ORDER BY b.updated_at DESC LIMIT 8"
                    b_rows = con.execute(b_sql, b_params).fetchall()

                for br in b_rows:
                    p = json.loads(br["payload_json"])
                    if not fts_q:
                        if frontend and frontend.strip().lower() not in str(p.get("frontend") or "").lower():
                            continue
                        if bottleneck and bottleneck.strip().lower() not in str(p.get("bottleneck") or "").lower():
                            continue
                    board_hints.append(
                        {
                            "operator": p.get("operator"),
                            "author": p.get("author"),
                            "stage": p.get("stage"),
                            "frontend": p.get("frontend"),
                            "best_metric": p.get("best_metric"),
                            "bottleneck": p.get("bottleneck"),
                            "trying_now": p.get("trying_now"),
                            "dead_ends": p.get("dead_ends") or [],
                            "updated_at": p.get("updated_at"),
                        }
                    )
                    if len(board_hints) >= 5:
                        break

            core_refs: List[Dict[str, Any]] = []
            if include_core and fts_q:
                core_rows = con.execute(
                    """
                    SELECT d.rel_path, d.title, d.summary, bm25(core_docs_fts, 0.0, 4.0, 2.0, 1.0, 1.0) AS rank
                    FROM core_docs_fts
                    JOIN core_docs d ON d.rel_path = core_docs_fts.rel_path
                    WHERE core_docs_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT 4
                    """,
                    (fts_q,),
                ).fetchall()
                for cr in core_rows:
                    core_refs.append(
                        {
                            "ref_path": cr["rel_path"][5:] if cr["rel_path"].startswith("core:") else cr["rel_path"],
                            "title": cr["title"],
                            "summary": cr["summary"],
                        }
                    )

            return {
                "configured": True,
                "sync": sync_info,
                "query": query,
                "total_returned": len(live_cards),
                "hidden_obsolete_count": hidden_obsolete_count,
                "live_cards": live_cards,
                "cross_operator_cards": cross_operator_cards,
                "board_hints": board_hints,
                "core_refs": core_refs,
            }
        finally:
            con.close()


def kb_get(
    card_id: str,
    *,
    kb_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {"found": False, "error": "KB repo not configured."}

    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            row = con.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
            if not row:
                # Allow unique prefix lookup for convenience
                matches = con.execute(
                    "SELECT * FROM cards WHERE id LIKE ? ORDER BY created_at DESC LIMIT 3",
                    (f"{card_id}%",),
                ).fetchall()
                if len(matches) == 1:
                    row = matches[0]
                elif len(matches) > 1:
                    return {
                        "found": False,
                        "error": f"Ambiguous card_id prefix '{card_id}'",
                        "candidates": [m["id"] for m in matches],
                    }
                else:
                    return {"found": False, "error": f"Card '{card_id}' not found.", "sync": sync_info}
            return {
                "found": True,
                "sync": sync_info,
                "card": _row_to_card_summary(con, row, include_body=True),
            }
        finally:
            con.close()


def kb_recent(
    *,
    hours: float = 24.0,
    operator: Optional[str] = None,
    frontend: Optional[str] = None,
    card_type: Optional[str] = None,
    include_obsolete: bool = False,
    limit: int = 15,
    kb_repo: Optional[Path] = None,
    kernel_repo: Optional[Path] = None,
    skill_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {"configured": False, "cards": [], "hint": "KB repo not configured."}

    cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            where = ["created_at >= ?"]
            params: List[Any] = [cutoff]
            if operator:
                where.append("LOWER(operator) LIKE ?")
                params.append(f"%{operator.strip().lower()}%")
            if frontend:
                where.append("LOWER(frontend) LIKE ?")
                params.append(f"%{frontend.strip().lower()}%")
            if card_type:
                where.append("LOWER(type) = ?")
                params.append(card_type.strip().lower())

            sql = f"SELECT * FROM cards WHERE {' AND '.join(where)} ORDER BY created_at DESC LIMIT ?"
            params.append(max(limit * 4, 50))
            rows = con.execute(sql, params).fetchall()
            cards: List[Dict[str, Any]] = []
            hidden_obsolete_count = 0
            for r in rows:
                summary_obj = _row_to_card_summary(con, r, include_body=False)
                if not include_obsolete and summary_obj["status"].lower() in HIDDEN_BY_DEFAULT_STATUSES:
                    hidden_obsolete_count += 1
                    continue
                if len(cards) < limit:
                    cards.append(summary_obj)
        finally:
            con.close()

        result: Dict[str, Any] = {
            "configured": True,
            "sync": sync_info,
            "since_utc": cutoff,
            "hours": hours,
            "count": len(cards),
            "hidden_obsolete_count": hidden_obsolete_count,
            "cards": cards,
        }
        radar = probe_companion_repos(
            repo, kernel_repo=kernel_repo, skill_repo=skill_repo, force=force_pull, no_pull=no_pull
        )
        if radar["updates_available"]:
            result["repo_updates"] = radar["updates"]
        return result


def _is_lazy_placeholder(val: str) -> bool:
    norm = re.sub(r"[\s._:/-]+", " ", val.strip().lower()).strip()
    return not norm or norm in _LAZY_PLACEHOLDER_VALUES


def _card_similarity_tokens(fields: Iterable[Any]) -> set[str]:
    """Extract normalized ASCII + CJK-bigram tokens for fast zero-dependency dedup."""
    text = " ".join(str(x or "") for x in fields).lower()
    tokens: set[str] = set()
    for tok in re.findall(r"[a-z0-9_]{3,}", text):
        if tok not in _SIM_TOKEN_STOPWORDS and not tok.isdigit():
            tokens.add(tok)
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


def _find_similar_active_cards(
    con: sqlite3.Connection,
    payload: Dict[str, Any],
    exclude_ids: Optional[Iterable[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Find same-operator duplicate/supersede candidates and cross-operator related cards."""
    excluded = set(exclude_ids or [])
    new_op = str(payload.get("operator") or "").strip().lower()
    new_bn = str(payload.get("bottleneck") or "").strip().lower()
    new_fe = str(payload.get("frontend") or "").strip().lower()
    new_tags = payload.get("tags") or []
    if isinstance(new_tags, str):
        new_tags = [t.strip() for t in new_tags.split(",") if t.strip()]
    new_tokens = _card_similarity_tokens(
        [
            payload.get("title"),
            " ".join(str(t) for t in new_tags),
            payload.get("general_principle"),
            payload.get("actionable_recipe"),
            payload.get("summary"),
        ]
    )
    if len(new_tokens) < 4:
        return {"near_duplicates": [], "possible_supersedes": [], "related_cross_op": []}

    rows = con.execute("SELECT * FROM cards ORDER BY created_at DESC").fetchall()
    near_dups: List[Dict[str, Any]] = []
    same_op_sim: List[Dict[str, Any]] = []
    cross_op_sim: List[Dict[str, Any]] = []

    for r in rows:
        cid = r["id"]
        if cid in excluded:
            continue
        agg = _aggregate_verifications(con, cid, r["status"])
        eff_status = agg["effective_status"].lower()
        if eff_status in HIDDEN_BY_DEFAULT_STATUSES:
            continue
        r_tags = json.loads(r["tags_json"] or "[]")
        r_tokens = _card_similarity_tokens(
            [
                r["title"],
                " ".join(str(t) for t in r_tags),
                r["general_principle"],
                r["actionable_recipe"],
                r["summary"],
            ]
        )
        if not r_tokens:
            continue
        inter = len(new_tokens & r_tokens)
        if inter < 3:
            continue
        union = len(new_tokens | r_tokens)
        score = round(inter / union, 3) if union else 0.0
        r_op = str(r["operator"] or "").strip().lower()
        r_bn = str(r["bottleneck"] or "").strip().lower()
        r_fe = str(r["frontend"] or "").strip().lower()
        entry = {
            "card_id": cid,
            "operator": r["operator"],
            "frontend": r["frontend"],
            "bottleneck": r["bottleneck"],
            "type": r["type"],
            "status": eff_status,
            "title": r["title"],
            "similarity": score,
        }
        if r_op == new_op and new_op not in ("", "general"):
            if score >= 0.78 and (r_bn == new_bn or r_fe == new_fe):
                near_dups.append(entry)
            elif score >= 0.42:
                same_op_sim.append(entry)
        elif score >= 0.38 and (r_bn == new_bn or r_fe == new_fe or score >= 0.48):
            cross_op_sim.append(entry)

    near_dups.sort(key=lambda x: x["similarity"], reverse=True)
    same_op_sim.sort(key=lambda x: x["similarity"], reverse=True)
    cross_op_sim.sort(key=lambda x: x["similarity"], reverse=True)
    return {
        "near_duplicates": near_dups[:3],
        "possible_supersedes": same_op_sim[:3],
        "related_cross_op": cross_op_sim[:3],
    }


def validate_card_payload(payload: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (errors, warnings) enforcing evidence, portability & sanitization gates."""
    errors: List[str] = []
    warnings: List[str] = []

    ctype = str(payload.get("type") or "").strip().lower()
    if ctype not in VALID_CARD_TYPES:
        errors.append(f"Invalid 'type': {ctype!r}. Must be one of {VALID_CARD_TYPES}.")

    required_str = {
        "title": 4,
        "operator": 2,
        "frontend": 2,
        "soc": 2,
        "cann": 2,
        "bottleneck": 2,
        "summary": 10,
        "body": 25,
    }
    for field, min_len in required_str.items():
        val = str(payload.get(field) or "").strip()
        if len(val) < min_len:
            errors.append(f"Field '{field}' is required and must be at least {min_len} characters.")

    before_us = payload.get("before_us")
    after_us = payload.get("after_us")
    metric_note = str(payload.get("metric_note") or "").strip()
    cold_l2 = payload.get("cold_l2")
    accuracy_pass = payload.get("accuracy_pass")
    shape_regime = str(payload.get("shape_regime") or "").strip().lower()
    operator = str(payload.get("operator") or "").strip()

    trigger_bounds = str(payload.get("trigger_bounds") or "").strip()
    anti_conditions = str(payload.get("anti_conditions") or "").strip()
    general_principle = str(payload.get("general_principle") or "").strip()
    actionable_recipe = str(payload.get("actionable_recipe") or "").strip()

    if ctype in OPT_CARD_TYPES:
        if len(trigger_bounds) < 12 or _is_lazy_placeholder(trigger_bounds):
            errors.append(
                f"type={ctype!r} requires concrete 'trigger_bounds' (>= 12 chars, non-placeholder) "
                "specifying physical thresholds / shape / dtype / hardware bounds where this optimization applies "
                "(e.g. 'working_set >= 160 MiB on 128 MiB L2, streaming reads, D >= 128')."
            )
        if len(anti_conditions) < 12 or _is_lazy_placeholder(anti_conditions):
            errors.append(
                f"type={ctype!r} requires concrete 'anti_conditions' (>= 12 chars, non-placeholder) "
                "specifying when this optimization regresses or does NOT apply "
                "(e.g. 'Regresses +15% when working_set < 160 MiB (L2-resident) or on tiny launch-bound shapes')."
            )
        if len(general_principle) < 15 or _is_lazy_placeholder(general_principle):
            errors.append(
                f"type={ctype!r} requires portable 'general_principle' (>= 15 chars, non-placeholder) "
                "distilling the operator-agnostic hardware/compiler law stripped of operator-specific names/macros."
            )
        elif operator.lower() not in ("general", "all") and len(operator) >= 4 and operator.lower() in general_principle.lower():
            errors.append(
                f"'general_principle' must be operator-agnostic and must not reference operator name {operator!r}. "
                "Strip operator-specific names/macros and express the portable hardware/compiler rule."
            )
        elif _CASE_OR_VER_TOKEN_RE.search(general_principle):
            warnings.append(
                "version-or-case-in-general-principle: avoid version/case IDs (e.g. v149, r83, c04) inside general_principle"
            )
        if len(actionable_recipe) < 12 or _is_lazy_placeholder(actionable_recipe):
            errors.append(
                f"type={ctype!r} requires concise 'actionable_recipe' (>= 12 chars) so teammates can apply the fix directly from kb_search/kb_playbook."
            )

    if ctype == "win":
        if accuracy_pass is not True:
            errors.append("type='win' requires accuracy_pass=true (never publish unverified speedups).")
        has_timing = isinstance(before_us, (int, float)) and isinstance(after_us, (int, float)) and before_us > 0 and after_us > 0
        if not has_timing and not metric_note:
            errors.append("type='win' requires measured before_us & after_us (> 0) OR a concrete metric_note.")
        if has_timing and float(after_us) >= float(before_us):
            errors.append(
                f"type='win' has after_us ({after_us}) >= before_us ({before_us}). "
                "Use type='dead_end' to record regressions or neutral experiments."
            )
        if cold_l2 is False and "tiny" not in shape_regime and "launch" not in shape_regime:
            warnings.append("warm-only-timing: cold_l2=false (treat large-tensor speedup with caution until COLD L2 verified)")
        elif cold_l2 is None:
            warnings.append("cold_l2-unspecified: specify cold_l2=true/false for benchmark clarity")

    # Sanitization scan across all fields
    errors.extend(scan_sensitive(payload))
    return errors, warnings


def kb_publish(
    payload: Dict[str, Any],
    *,
    kb_repo: Optional[Path] = None,
    push: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None:
        raise RuntimeError(
            "No live KB repo configured. Set ASCEND_KB_REPO=<path> or run kb_sync.py init-kb / configure."
        )

    errors, warnings = validate_card_payload(payload)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    with repo_lock(repo):
        check_write_allowed(repo, allow_public_upstream=allow_public_upstream)
        author = resolve_author(payload.get("author"), repo)

        raw_supersedes = payload.get("supersedes")
        requested_supersedes: List[str] = []
        if isinstance(raw_supersedes, str):
            requested_supersedes = [s.strip() for s in raw_supersedes.split(",") if s.strip()]
        elif isinstance(raw_supersedes, list):
            requested_supersedes = [str(s).strip() for s in raw_supersedes if str(s).strip()]

        resolved_supersedes: List[str] = []
        if push:
            git_pull_if_due(repo, force=bool(requested_supersedes))
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            if requested_supersedes:
                sup_errors: List[str] = []
                for target_id in requested_supersedes:
                    row = con.execute("SELECT id FROM cards WHERE id = ?", (target_id,)).fetchone()
                    if not row:
                        matches = con.execute(
                            "SELECT id FROM cards WHERE id LIKE ? ORDER BY created_at DESC LIMIT 3",
                            (f"{target_id}%",),
                        ).fetchall()
                        if len(matches) == 1:
                            row = matches[0]
                        elif len(matches) > 1:
                            sup_errors.append(
                                f"Ambiguous supersedes prefix '{target_id}': {[m['id'] for m in matches]}"
                            )
                            continue
                        else:
                            sup_errors.append(f"Superseded card '{target_id}' not found in live KB.")
                            continue
                    if row["id"] not in resolved_supersedes:
                        resolved_supersedes.append(row["id"])
                if sup_errors:
                    return {"ok": False, "errors": sup_errors, "warnings": warnings}

            sim_info = _find_similar_active_cards(con, payload, exclude_ids=resolved_supersedes)
            if sim_info["near_duplicates"] and not bool(payload.get("allow_duplicate")):
                top = sim_info["near_duplicates"][0]
                return {
                    "ok": False,
                    "errors": [
                        f"Near-duplicate active card detected on operator '{top['operator']}' "
                        f"(similarity={top['similarity']}, id='{top['card_id']}', title={top['title']!r}). "
                        f"Pass supersedes=['{top['card_id']}'] to replace it, use kb_verify(card_id='{top['card_id']}', "
                        "verdict='reproduced') to endorse it, or set allow_duplicate=true if genuinely distinct."
                    ],
                    "warnings": warnings,
                    "near_duplicates": sim_info["near_duplicates"],
                }
        finally:
            con.close()

        ts_compact = utc_now_compact()
        ts_iso = utc_now_iso()
        rand4 = f"{random.getrandbits(16):04x}"
        op_slug = slugify(str(payload["operator"]), max_len=24, default="op")
        title_slug = slugify(str(payload["title"]), max_len=36, default="card")
        card_id = f"{ts_compact}-{author}-{rand4}-{op_slug}-{title_slug}"

        before_us = payload.get("before_us")
        after_us = payload.get("after_us")
        speedup: Optional[float] = None
        if isinstance(before_us, (int, float)) and isinstance(after_us, (int, float)) and after_us > 0:
            speedup = round(float(before_us) / float(after_us), 3)

        raw_tags = payload.get("tags") or []
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]

        raw_kt = str(payload.get("kernel_type") or "").strip()
        norm_kt = raw_kt.upper() if raw_kt.lower() in ("aiv", "aic", "mix") else raw_kt
        meta: Dict[str, Any] = {
            "id": card_id,
            "type": str(payload["type"]).strip().lower(),
            "title": str(payload["title"]).strip(),
            "operator": str(payload["operator"]).strip(),
            "frontend": str(payload["frontend"]).strip().lower(),
            "soc": str(payload["soc"]).strip(),
            "cann": str(payload["cann"]).strip(),
            "kernel_type": norm_kt or None,
            "core_count": str(payload.get("core_count") or "").strip() or None,
            "bottleneck": str(payload["bottleneck"]).strip(),
            "before_us": float(before_us) if isinstance(before_us, (int, float)) else None,
            "after_us": float(after_us) if isinstance(after_us, (int, float)) else None,
            "speedup": speedup,
            "metric_note": str(payload.get("metric_note") or "").strip() or None,
            "cold_l2": payload.get("cold_l2") if isinstance(payload.get("cold_l2"), bool) else None,
            "accuracy_pass": payload.get("accuracy_pass") if isinstance(payload.get("accuracy_pass"), bool) else None,
            "shape_regime": str(payload.get("shape_regime") or "").strip() or None,
            "author": author,
            "created_at": ts_iso,
            "status": "candidate",
            "supersedes": resolved_supersedes or None,
            "tags": tags,
            "warnings": warnings,
            "summary": str(payload["summary"]).strip(),
            "trigger_bounds": str(payload.get("trigger_bounds") or "").strip() or None,
            "anti_conditions": str(payload.get("anti_conditions") or "").strip() or None,
            "general_principle": str(payload.get("general_principle") or "").strip() or None,
            "actionable_recipe": str(payload.get("actionable_recipe") or "").strip() or None,
        }

        cards_dir = repo / "live" / "cards"
        cards_dir.mkdir(parents=True, exist_ok=True)
        card_path = cards_dir / f"{card_id}.md"
        card_path.write_text(serialize_card_markdown(meta, str(payload["body"])), encoding="utf-8")

        rel = card_path.relative_to(repo).as_posix()
        rel_paths = [rel]

        # Append conflict-free 'superseded' verification records for replaced cards
        if resolved_supersedes:
            verif_dir = repo / "live" / "verifications"
            verif_dir.mkdir(parents=True, exist_ok=True)
            for old_id in resolved_supersedes:
                v_rand = f"{random.getrandbits(16):04x}"
                vid = f"{ts_compact}-{author}-{v_rand}"
                v_rec = {
                    "id": vid,
                    "card_id": old_id,
                    "verdict": "superseded",
                    "verifier": author,
                    "soc": meta["soc"],
                    "cann": meta["cann"],
                    "superseded_by": card_id,
                    "note": f"Superseded by {card_id}: {meta['title']}",
                    "created_at": ts_iso,
                }
                v_fp = verif_dir / f"{vid}-{old_id[:48]}.json"
                v_fp.write_text(json.dumps(v_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                rel_paths.append(v_fp.relative_to(repo).as_posix())

        short_title = meta["title"][:60]
        commit_msg = f"kb({meta['type']}): {meta['operator']} - {short_title} [{author}]"
        git_res = git_commit_and_push(repo, rel_paths, commit_msg, author=author, push=push)
        rebuild_index_incremental(repo, include_core=False)

        pub_res: Dict[str, Any] = {
            "ok": True,
            "card_id": card_id,
            "rel_path": rel,
            "speedup": speedup,
            "superseded_cards": resolved_supersedes,
            "warnings": warnings,
            "git": git_res,
        }
        if sim_info.get("possible_supersedes"):
            pub_res["possible_supersedes"] = sim_info["possible_supersedes"]
            pub_res["dedup_hint"] = (
                "Found similar active card(s) on the same operator. If this new card replaces them, "
                "mark the older card(s) obsolete via kb_verify(..., verdict='obsolete') or pass supersedes next time."
            )
        if sim_info.get("related_cross_op"):
            pub_res["related_cross_op_cards"] = sim_info["related_cross_op"]
        return pub_res


def kb_verify(
    *,
    card_id: str,
    verdict: str,
    note: str,
    verifier: Optional[str] = None,
    soc: Optional[str] = None,
    cann: Optional[str] = None,
    kb_repo: Optional[Path] = None,
    push: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None:
        raise RuntimeError("No live KB repo configured.")

    v = (verdict or "").strip().lower()
    if v not in VALID_VERDICTS:
        return {"ok": False, "errors": [f"Invalid verdict {v!r}. Must be one of {VALID_VERDICTS}."]}
    if len((note or "").strip()) < 8:
        return {"ok": False, "errors": ["Verification 'note' must be at least 8 characters explaining what you observed."]}

    sec_errors = scan_sensitive({"note": note, "soc": soc, "cann": cann})
    if sec_errors:
        return {"ok": False, "errors": sec_errors}

    with repo_lock(repo):
        check_write_allowed(repo, allow_public_upstream=allow_public_upstream)
        if push:
            git_pull_if_due(repo, force=True)
        rebuild_index_incremental(repo, include_core=False)

        con = _open_index(repo)
        try:
            row = con.execute("SELECT id, status FROM cards WHERE id = ?", (card_id,)).fetchone()
            if not row:
                return {"ok": False, "errors": [f"Card '{card_id}' not found in KB."]}
        finally:
            con.close()

        who = resolve_author(verifier, repo)
        ts_compact = utc_now_compact()
        rand4 = f"{random.getrandbits(16):04x}"
        vid = f"{ts_compact}-{who}-{rand4}"
        record = {
            "id": vid,
            "card_id": card_id,
            "verdict": v,
            "verifier": who,
            "soc": (soc or "").strip(),
            "cann": (cann or "").strip(),
            "note": note.strip(),
            "created_at": utc_now_iso(),
        }
        verif_dir = repo / "live" / "verifications"
        verif_dir.mkdir(parents=True, exist_ok=True)
        fp = verif_dir / f"{vid}-{card_id[:48]}.json"
        fp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        rel = fp.relative_to(repo).as_posix()
        git_res = git_commit_and_push(
            repo,
            [rel],
            f"kb(verify:{v}): {card_id[:48]} [{who}]",
            author=who,
            push=push,
        )
        rebuild_index_incremental(repo, include_core=False)

        con = _open_index(repo)
        try:
            agg = _aggregate_verifications(con, card_id, row["status"])
        finally:
            con.close()

        return {
            "ok": True,
            "verification_id": vid,
            "card_id": card_id,
            "effective_status": agg["effective_status"],
            "reproduced_count": agg["reproduced_count"],
            "disputed_count": agg["disputed_count"],
            "git": git_res,
        }


def kb_board_read(
    *,
    operator: Optional[str] = None,
    kb_repo: Optional[Path] = None,
    kernel_repo: Optional[Path] = None,
    skill_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {"configured": False, "operators": {}, "hint": "KB repo not configured."}

    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            if operator:
                op_slug = slugify(operator, max_len=36, default="op")
                rows = con.execute(
                    "SELECT * FROM board_shards WHERE op_slug = ? OR LOWER(operator) LIKE ? ORDER BY updated_at DESC",
                    (op_slug, f"%{operator.strip().lower()}%"),
                ).fetchall()
            else:
                rows = con.execute("SELECT * FROM board_shards ORDER BY op_slug ASC, updated_at DESC").fetchall()

            grouped: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                payload = json.loads(r["payload_json"])
                op_name = payload.get("operator") or r["operator"]
                entry = grouped.setdefault(
                    r["op_slug"],
                    {
                        "operator": op_name,
                        "contributors": [],
                        "all_dead_ends": [],
                    },
                )
                entry["contributors"].append(payload)
                for de in payload.get("dead_ends") or []:
                    if de not in entry["all_dead_ends"]:
                        entry["all_dead_ends"].append(de)
        finally:
            con.close()

        result: Dict[str, Any] = {"configured": True, "sync": sync_info, "operators": grouped}
        radar = probe_companion_repos(
            repo, kernel_repo=kernel_repo, skill_repo=skill_repo, force=force_pull, no_pull=no_pull
        )
        if radar["updates_available"]:
            result["repo_updates"] = radar["updates"]
        return result


def kb_board_update(
    *,
    operator: str,
    stage: str,
    frontend: Optional[str] = None,
    best_metric: Optional[str] = None,
    bottleneck: Optional[str] = None,
    trying_now: Optional[str] = None,
    dead_ends: Optional[List[str]] = None,
    next_step: Optional[str] = None,
    author: Optional[str] = None,
    kb_repo: Optional[Path] = None,
    push: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    repo = kb_repo or resolve_kb_repo()
    if repo is None:
        raise RuntimeError("No live KB repo configured.")
    if not (operator or "").strip():
        return {"ok": False, "errors": ["Field 'operator' is required."]}

    payload_check = {
        "operator": operator,
        "stage": stage,
        "frontend": frontend,
        "best_metric": best_metric,
        "bottleneck": bottleneck,
        "trying_now": trying_now,
        "dead_ends": dead_ends or [],
        "next_step": next_step,
    }
    sec_errors = scan_sensitive(payload_check)
    if sec_errors:
        return {"ok": False, "errors": sec_errors}

    with repo_lock(repo):
        check_write_allowed(repo, allow_public_upstream=allow_public_upstream)
        who = resolve_author(author, repo)
        op_slug = slugify(operator, max_len=36, default="op")
        shard_dir = repo / "live" / "board" / op_slug
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_path = shard_dir / f"{who}.json"

        # Merge with caller's existing shard so incremental updates keep prior dead_ends
        prev: Dict[str, Any] = {}
        if shard_path.is_file():
            try:
                prev = json.loads(shard_path.read_text(encoding="utf-8"))
            except Exception:
                prev = {}

        merged_dead_ends = list(prev.get("dead_ends") or [])
        for item in dead_ends or []:
            s = str(item).strip()
            if s and s not in merged_dead_ends:
                merged_dead_ends.append(s)

        shard = {
            "operator": operator.strip(),
            "op_slug": op_slug,
            "author": who,
            "stage": (stage or prev.get("stage") or "active").strip(),
            "frontend": (frontend or prev.get("frontend") or "").strip(),
            "best_metric": (best_metric if best_metric is not None else prev.get("best_metric") or "").strip(),
            "bottleneck": (bottleneck if bottleneck is not None else prev.get("bottleneck") or "").strip(),
            "trying_now": (trying_now if trying_now is not None else prev.get("trying_now") or "").strip(),
            "dead_ends": merged_dead_ends,
            "next_step": (next_step if next_step is not None else prev.get("next_step") or "").strip(),
            "updated_at": utc_now_iso(),
        }
        shard_path.write_text(json.dumps(shard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        rel = shard_path.relative_to(repo).as_posix()
        git_res = git_commit_and_push(
            repo,
            [rel],
            f"kb(board): {operator.strip()} [{who}]",
            author=who,
            push=push,
        )
        rebuild_index_incremental(repo, include_core=False)
        return {"ok": True, "rel_path": rel, "shard": shard, "git": git_res}


def kb_distill_report(
    *,
    since_days: float = 7.0,
    only_verified: bool = False,
    kb_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> str:
    """Generate a Markdown curation digest for promoting verified Tier-2 cards to Tier-1."""
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return "KB repo not configured."

    cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=since_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with repo_lock(repo):
        git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            rows = con.execute(
                "SELECT * FROM cards WHERE created_at >= ? ORDER BY frontend ASC, type ASC, created_at DESC",
                (cutoff,),
            ).fetchall()
            cards = [_row_to_card_summary(con, r, include_body=False) for r in rows]
        finally:
            con.close()

    if only_verified:
        cards = [c for c in cards if c["status"] in ("verified", "promoted")]
    else:
        cards = [c for c in cards if c["status"] not in HIDDEN_BY_DEFAULT_STATUSES]

    lines = [
        f"# Ascend Live KB Distillation Digest (Last {since_days:g} Days)",
        f"- Generated UTC: `{utc_now_iso()}`",
        f"- Matched cards: `{len(cards)}` (only_verified={only_verified})",
        "",
    ]
    if not cards:
        lines.append("_No matching cards in this window._")
        return "\n".join(lines)

    by_frontend: Dict[str, List[Dict[str, Any]]] = {}
    for c in cards:
        by_frontend.setdefault(c["frontend"], []).append(c)

    for fe, items in sorted(by_frontend.items()):
        lines.append(f"## Frontend: `{fe}` ({len(items)})")
        lines.append("")
        for c in items:
            perf = ""
            if c["before_us"] and c["after_us"]:
                perf = f" | `{c['before_us']} -> {c['after_us']} us ({c['speedup']}x)`"
            elif c["metric_note"]:
                perf = f" | `{c['metric_note']}`"
            lines.append(
                f"- **[{c['type']}] [{c['status']}] `{c['operator']}` — {c['title']}**"
                f"{perf} _(by `{c['author']}`, verified={c['reproduced_count']}, id=`{c['id']}`)_"
            )
            lines.append(f"  - {c['summary']}")
            if c.get("trigger_bounds"):
                lines.append(f"  - Trigger: {c['trigger_bounds']}")
            if c.get("anti_conditions"):
                lines.append(f"  - Anti-conditions: {c['anti_conditions']}")
            if c.get("general_principle"):
                lines.append(f"  - General principle: {c['general_principle']}")
        lines.append("")

    # Auto-detect overlapping / potentially conflicting active card pairs for Curator consolidation
    token_cache: List[Tuple[Dict[str, Any], set[str]]] = []
    for c in cards:
        toks = _card_similarity_tokens(
            [c["title"], " ".join(c.get("tags") or []), c.get("general_principle"), c.get("actionable_recipe"), c["summary"]]
        )
        if len(toks) >= 4:
            token_cache.append((c, toks))
    overlap_pairs: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(len(token_cache)):
        c1, t1 = token_cache[i]
        for j in range(i + 1, len(token_cache)):
            c2, t2 = token_cache[j]
            if c1["frontend"] != c2["frontend"] and c1["bottleneck"] != c2["bottleneck"]:
                continue
            inter = len(t1 & t2)
            if inter < 4:
                continue
            sim = inter / len(t1 | t2)
            if sim >= 0.40:
                overlap_pairs.append((round(sim, 3), c1, c2))
    overlap_pairs.sort(key=lambda x: x[0], reverse=True)
    if overlap_pairs:
        lines.append(f"## Potential Duplicate / Conflicting Card Pairs ({len(overlap_pairs)})")
        lines.append("_Review for Tier-1 consolidation or marking the older/narrower card `superseded`/`obsolete`:_")
        lines.append("")
        for sim, c1, c2 in overlap_pairs[:20]:
            lines.append(
                f"- `sim={sim:.2f}` | `{c1['operator']}` (`{c1['id']}`) <-> `{c2['operator']}` (`{c2['id']}`)\n"
                f"  - A: {c1['title']}\n"
                f"  - B: {c2['title']}"
            )
        lines.append("")

    return "\n".join(lines)


def kb_playbook(
    *,
    frontend: Optional[str] = None,
    bottleneck: Optional[str] = None,
    card_type: Optional[str] = None,
    operator: Optional[str] = None,
    kernel_type: Optional[str] = None,
    include_dead_ends: bool = True,
    only_verified: bool = False,
    max_per_group: int = 8,
    kb_repo: Optional[Path] = None,
    kernel_repo: Optional[Path] = None,
    skill_repo: Optional[Path] = None,
    force_pull: bool = False,
    no_pull: bool = False,
) -> Dict[str, Any]:
    """Dynamically aggregate all active live cards into a compact problem-first playbook."""
    repo = kb_repo or resolve_kb_repo()
    if repo is None or not repo.is_dir():
        return {"configured": False, "groups": {}, "markdown": "KB repo not configured."}

    status_rank = {"promoted": 0, "verified": 1, "candidate": 2, "disputed": 3}

    with repo_lock(repo):
        sync_info = git_pull_if_due(repo, force=force_pull, no_pull=no_pull)
        rebuild_index_incremental(repo, include_core=False)
        con = _open_index(repo)
        try:
            where: List[str] = []
            params: List[Any] = []
            if frontend:
                where.append("LOWER(frontend) LIKE ?")
                params.append(f"%{frontend.strip().lower()}%")
            if bottleneck:
                where.append("LOWER(bottleneck) LIKE ?")
                params.append(f"%{bottleneck.strip().lower()}%")
            if card_type:
                where.append("LOWER(type) = ?")
                params.append(card_type.strip().lower())
            if operator:
                where.append("LOWER(operator) LIKE ?")
                params.append(f"%{operator.strip().lower()}%")
            if kernel_type:
                where.append("(LOWER(kernel_type) = ? OR LOWER(kernel_type) = 'general' OR kernel_type = '')")
                params.append(kernel_type.strip().lower())
            if not include_dead_ends:
                where.append("LOWER(type) != 'dead_end'")

            sql = "SELECT * FROM cards"
            if where:
                sql += " WHERE " + " AND ".join(where)
            rows = con.execute(sql, params).fetchall()

            active: List[Dict[str, Any]] = []
            hidden_obsolete_count = 0
            for r in rows:
                c = _row_to_card_summary(con, r, include_body=False)
                st = c["status"].lower()
                if st in HIDDEN_BY_DEFAULT_STATUSES:
                    hidden_obsolete_count += 1
                    continue
                if only_verified and st not in ("verified", "promoted"):
                    continue
                active.append(c)
        finally:
            con.close()

        radar = probe_companion_repos(
            repo, kernel_repo=kernel_repo, skill_repo=skill_repo, force=force_pull, no_pull=no_pull
        )

    def _sort_key(c: Dict[str, Any]) -> Tuple[int, int, int, float, str]:
        tier_rank = 0 if c.get("tier") == "verified-law" else 1
        sr = status_rank.get(c["status"].lower(), 9)
        rep = -int(c.get("reproduced_count") or 0)
        sp = -float(c.get("speedup") or 0.0)
        return (tier_rank, sr, rep, sp, "")

    active.sort(key=lambda c: c.get("created_at") or "", reverse=True)
    active.sort(key=_sort_key)

    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for c in active:
        gkey = f"{c['frontend']} :: {c['bottleneck']}"
        bucket = grouped.setdefault(gkey, {"wins_and_tricks": [], "dead_ends_and_pitfalls": []})
        perf = ""
        if c["before_us"] and c["after_us"]:
            perf = f"{c['before_us']}->{c['after_us']} us ({c['speedup']}x)"
        elif c["metric_note"]:
            perf = c["metric_note"]
        entry = {
            "card_id": c["id"],
            "type": c["type"],
            "tier": c.get("tier", "local-note"),
            "status": c["status"],
            "verified_count": c["reproduced_count"],
            "operator": c["operator"],
            "kernel_type": c.get("kernel_type") or "",
            "core_count": c.get("core_count") or "",
            "title": c["title"],
            "perf": perf,
            "trigger_bounds": c.get("trigger_bounds") or "",
            "anti_conditions": c.get("anti_conditions") or "",
            "general_principle": c.get("general_principle") or "",
            "recipe": c["actionable_recipe"] or c["summary"],
        }
        target_list = (
            bucket["dead_ends_and_pitfalls"]
            if c["type"] in ("dead_end", "pitfall")
            else bucket["wins_and_tricks"]
        )
        if len(target_list) < max_per_group:
            target_list.append(entry)

    md_lines = [
        f"# Live Team Optimization Playbook (active={len(active)}, hidden_obsolete={hidden_obsolete_count})",
    ]
    if not grouped:
        md_lines.append("_No active cards match the current filter._")
    else:
        for gkey in sorted(grouped.keys()):
            bucket = grouped[gkey]
            md_lines.append(f"\n## {gkey}")
            if bucket["wins_and_tricks"]:
                md_lines.append("**Proven Wins & Tricks:**")
                for e in bucket["wins_and_tricks"]:
                    perf_tag = f" | `{e['perf']}`" if e["perf"] else ""
                    hw_parts = [p for p in (e.get("kernel_type"), e.get("core_count")) if p]
                    hw_tag = f" | `{'/'.join(hw_parts)}`" if hw_parts else ""
                    tier_tag = f"{e.get('tier', 'local-note')}/" if e.get("tier") == "verified-law" else ""
                    extra = []
                    if e["trigger_bounds"]:
                        extra.append(f"  - Trigger: {e['trigger_bounds']}")
                    if e["anti_conditions"]:
                        extra.append(f"  - Avoid / Regresses: {e['anti_conditions']}")
                    if e["general_principle"]:
                        extra.append(f"  - Principle: {e['general_principle']}")
                    extra.append(f"  - Recipe: {e['recipe']}")
                    md_lines.append(
                        f"- [{tier_tag}{e['status']}{'(v' + str(e['verified_count']) + ')' if e['verified_count'] else ''}] "
                        f"**{e['title']}** (`{e['operator']}`{hw_tag}{perf_tag}, id=`{e['card_id']}`)\n"
                        + "\n".join(extra)
                    )
            if bucket["dead_ends_and_pitfalls"]:
                md_lines.append("**Dead Ends & Pitfalls (Skip These):**")
                for e in bucket["dead_ends_and_pitfalls"]:
                    extra = []
                    if e["trigger_bounds"]:
                        extra.append(f"  - Scope: {e['trigger_bounds']}")
                    extra.append(f"  - Takeaway: {e['recipe']}")
                    md_lines.append(
                        f"- [{e['type']}/{e['status']}] **{e['title']}** (`{e['operator']}`, id=`{e['card_id']}`)\n"
                        + "\n".join(extra)
                    )

    result: Dict[str, Any] = {
        "configured": True,
        "sync": sync_info,
        "active_count": len(active),
        "hidden_obsolete_count": hidden_obsolete_count,
        "groups": grouped,
        "markdown": "\n".join(md_lines),
    }
    if radar["updates_available"]:
        result["repo_updates"] = radar["updates"]
    return result


def kb_archive(
    *,
    statuses: Sequence[str] = ("superseded", "obsolete", "promoted"),
    older_than_days: float = 0.0,
    dry_run: bool = False,
    author: Optional[str] = None,
    kb_repo: Optional[Path] = None,
    push: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    """Move superseded/obsolete/promoted cards and their verifications into archive/YYYY-MM/."""
    repo = kb_repo or resolve_kb_repo()
    if repo is None:
        raise RuntimeError("No live KB repo configured.")

    target_statuses = {s.strip().lower() for s in statuses if s and s.strip()}
    if not target_statuses:
        return {"ok": False, "errors": ["At least one target status is required for archive."]}

    cutoff_iso: Optional[str] = None
    if older_than_days > 0:
        cutoff_iso = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=older_than_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with repo_lock(repo):
        if not dry_run:
            check_write_allowed(repo, allow_public_upstream=allow_public_upstream)
        if push:
            git_pull_if_due(repo, force=True)
        rebuild_index_incremental(repo, include_core=False)

        con = _open_index(repo)
        moves: List[Tuple[str, str]] = []
        archived_cards: List[Dict[str, Any]] = []
        try:
            rows = con.execute("SELECT * FROM cards ORDER BY created_at ASC").fetchall()
            for r in rows:
                summary_obj = _row_to_card_summary(con, r, include_body=False)
                eff_st = summary_obj["status"].lower()
                if eff_st not in target_statuses:
                    continue
                created = summary_obj["created_at"] or ""
                if cutoff_iso and created and created > cutoff_iso:
                    continue

                bucket = created[:7] if re.fullmatch(r"\d{4}-\d{2}", created[:7]) else dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")
                src_card_rel = r["rel_path"]
                dst_card_rel = f"archive/{bucket}/cards/{Path(src_card_rel).name}"
                moves.append((src_card_rel, dst_card_rel))

                ver_rows = con.execute("SELECT rel_path FROM verifications WHERE card_id = ?", (r["id"],)).fetchall()
                for vr in ver_rows:
                    src_v_rel = vr["rel_path"]
                    dst_v_rel = f"archive/{bucket}/verifications/{Path(src_v_rel).name}"
                    moves.append((src_v_rel, dst_v_rel))

                archived_cards.append(
                    {
                        "id": summary_obj["id"],
                        "status": eff_st,
                        "superseded_by": summary_obj.get("superseded_by"),
                        "bucket": bucket,
                        "title": summary_obj["title"],
                    }
                )
        finally:
            con.close()

        if dry_run or not moves:
            return {
                "ok": True,
                "dry_run": dry_run,
                "archived_count": len(archived_cards),
                "moved_files_count": len(moves),
                "archived_cards": archived_cards,
                "moves": [{"from": s, "to": d} for s, d in moves],
            }

        exact_moved_paths: List[str] = []
        for src_rel, dst_rel in moves:
            src = repo / src_rel
            dst = repo / dst_rel
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            exact_moved_paths.extend([src_rel, dst_rel])

        if not exact_moved_paths:
            return {"ok": True, "dry_run": False, "archived_count": 0, "moved_files_count": 0, "archived_cards": []}

        who = resolve_author(author, repo)
        git_res = git_commit_and_push(
            repo,
            exact_moved_paths,
            f"chore(kb): archive {len(archived_cards)} superseded/obsolete cards [{who}]",
            author=who,
            push=push,
            stage_all=True,
        )
        counts = rebuild_index_incremental(repo, include_core=False)
        return {
            "ok": True,
            "dry_run": False,
            "archived_count": len(archived_cards),
            "moved_files_count": len(moves),
            "archived_cards": archived_cards,
            "active_counts": counts,
            "git": git_res,
        }


def kb_save_digest(
    *,
    content: str,
    date_str: Optional[str] = None,
    author: Optional[str] = None,
    kb_repo: Optional[Path] = None,
    push: bool = True,
    allow_public_upstream: bool = False,
) -> Dict[str, Any]:
    """Safely save & push a dated curation digest under digests/YYYY-MM-DD.md holding repo_lock."""
    repo = kb_repo or resolve_kb_repo()
    if repo is None:
        raise RuntimeError("No live KB repo configured.")
    sec_errors = scan_sensitive({"content": content})
    if sec_errors:
        return {"ok": False, "errors": sec_errors}

    day = (date_str or dt.datetime.now().strftime("%Y-%m-%d")).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return {"ok": False, "errors": [f"Invalid date_str {day!r}; expected YYYY-MM-DD."]}

    with repo_lock(repo):
        check_write_allowed(repo, allow_public_upstream=allow_public_upstream)
        who = resolve_author(author or "curator", repo)
        digests_dir = repo / "digests"
        digests_dir.mkdir(parents=True, exist_ok=True)
        out_path = digests_dir / f"{day}.md"
        out_path.write_text(content.rstrip() + "\n", encoding="utf-8")
        rel = out_path.relative_to(repo).as_posix()
        git_res = git_commit_and_push(
            repo,
            [rel],
            f"docs(digest): daily KB curation report {day} [{who}]",
            author=who,
            push=push,
        )
        return {"ok": True, "rel_path": rel, "abs_path": str(out_path), "git": git_res}


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------

def _print_output(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    if isinstance(data, str):
        print(data)
        return
    print(json.dumps(data, indent=2, ensure_ascii=False))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Ascend Kernel Opt Live KB Sync & Search Engine (zero-dependency stdlib)"
    )
    ap.add_argument("--kb-repo", help="Path to private team KB git repo (overrides ASCEND_KB_REPO)")
    ap.add_argument("--no-pull", action="store_true", help="Skip git pull before read operations")
    ap.add_argument("--force-pull", action="store_true", help="Bypass TTL throttle and force git pull")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-kb", help="Initialize a fresh private team live KB repository")
    p_init.add_argument("--path", required=True, help="Directory for the private team KB repo")
    p_init.add_argument("--remote", help="Optional git origin URL (e.g. private GitCode/GitHub URL)")
    p_init.add_argument("--author", help="Default contributor handle")
    p_init.add_argument("--no-default", action="store_true", help="Do not save as user default config")
    p_init.add_argument("--allow-public-upstream", action="store_true", help="Allow writes even if remote is public upstream")

    p_cfg = sub.add_parser("configure", help="Save local user pointer config (~/.config/ascend-kernel-opt/config.json)")
    p_cfg.add_argument("--kb-repo", dest="cfg_kb_repo", help="Path to cloned team KB repo")
    p_cfg.add_argument("--kernel-repo", dest="cfg_kernel_repo", help="Optional path to team kernel source repo for read-only freshness radar")
    p_cfg.add_argument("--skill-repo", dest="cfg_skill_repo", help="Optional path to public skill repo for freshness radar / safe ff-only sync")
    p_cfg.add_argument("--author", help="Contributor handle (slug)")
    p_cfg.add_argument("--pull-ttl", type=int, help="KB auto-pull throttle window in seconds (default: 15)")
    p_cfg.add_argument("--radar-ttl", type=int, help="Companion repo fetch throttle window in seconds (default: 300)")
    p_cfg.add_argument("--auto-update-skill", dest="auto_update_skill", action="store_true", default=None, help="Auto fast-forward clean public skill repo on main (default: true)")
    p_cfg.add_argument("--no-auto-update-skill", dest="auto_update_skill", action="store_false", help="Disable auto fast-forward of public skill repo (alert-only mode)")

    sub.add_parser("status", help="Show KB configuration, git sync status, and index counts")
    sub.add_parser("sync", help="Force git pull and incremental SQLite FTS5 reindex")

    p_search = sub.add_parser("search", help="Search live team cards (and optionally Tier-1 core refs)")
    p_search.add_argument("query", nargs="?", default="", help="Free-text query (English or Chinese)")
    p_search.add_argument("--op", "--operator", dest="operator", help="Filter by operator name")
    p_search.add_argument("--frontend", help="Filter by frontend (tilelang, ascendc, triton-ascend, ccec-llvm...)")
    p_search.add_argument("--type", dest="card_type", choices=VALID_CARD_TYPES, help="Filter by card type")
    p_search.add_argument("--bottleneck", help="Filter by bottleneck/pipe")
    p_search.add_argument("--status", help="Filter by effective status (candidate/verified/disputed/superseded/obsolete/promoted)")
    p_search.add_argument("--exclude-dead-ends", action="store_true", help="Exclude dead_end cards")
    p_search.add_argument("--include-obsolete", action="store_true", help="Include superseded/obsolete cards (hidden by default)")
    p_search.add_argument("--no-cross-op", action="store_true", help="Disable cross-operator fallback when operator hits are sparse")
    p_search.add_argument("--no-board", action="store_true", help="Do not include matching live board hints")
    p_search.add_argument("--no-core", action="store_true", help="Do not include Tier-1 core reference hits")
    p_search.add_argument("--limit", type=int, default=8, help="Max live cards to return")

    p_get = sub.add_parser("get", help="Fetch full details + verifications for a card ID")
    p_get.add_argument("card_id", help="Exact card ID or unique prefix")

    p_rec = sub.add_parser("recent", help="List recent team experience cards")
    p_rec.add_argument("--hours", type=float, default=24.0, help="Lookback window in hours (default: 24)")
    p_rec.add_argument("--op", "--operator", dest="operator", help="Filter by operator")
    p_rec.add_argument("--frontend", help="Filter by frontend")
    p_rec.add_argument("--type", dest="card_type", choices=VALID_CARD_TYPES, help="Filter by card type")
    p_rec.add_argument("--include-obsolete", action="store_true", help="Include superseded/obsolete cards")
    p_rec.add_argument("--limit", type=int, default=15, help="Max cards to return")

    p_pub = sub.add_parser("publish", help="Validate and publish a new atomic experience card")
    p_pub.add_argument("--json-stdin", action="store_true", help="Read full card JSON payload from stdin")
    p_pub.add_argument("--type", dest="card_type", choices=VALID_CARD_TYPES)
    p_pub.add_argument("--title")
    p_pub.add_argument("--op", "--operator", dest="operator")
    p_pub.add_argument("--frontend")
    p_pub.add_argument("--soc", default="950PR-28AIC")
    p_pub.add_argument("--cann", default="CANN 9.x")
    p_pub.add_argument("--bottleneck", default="general")
    p_pub.add_argument("--before-us", type=float)
    p_pub.add_argument("--after-us", type=float)
    p_pub.add_argument("--metric-note")
    p_pub.add_argument("--cold-l2", dest="cold_l2", action="store_true", default=None)
    p_pub.add_argument("--warm-only", dest="cold_l2", action="store_false")
    p_pub.add_argument("--accuracy-pass", dest="accuracy_pass", action="store_true", default=None)
    p_pub.add_argument("--accuracy-fail", dest="accuracy_pass", action="store_false")
    p_pub.add_argument("--shape-regime")
    p_pub.add_argument("--supersedes", action="append", help="Old card ID(s) replaced by this card (auto-marks old card superseded)")
    p_pub.add_argument("--tags", help="Comma-separated tags")
    p_pub.add_argument("--summary")
    p_pub.add_argument("--trigger-bounds", help="Physical thresholds / shape / dtype bounds where this optimization applies (required for win/pattern/compiler_trick)")
    p_pub.add_argument("--anti-conditions", help="Known regimes/shapes where this optimization regresses or does NOT apply (required for win/pattern/compiler_trick)")
    p_pub.add_argument("--general-principle", help="Operator-agnostic hardware/compiler law stripped of operator-specific symbols (required for win/pattern/compiler_trick)")
    p_pub.add_argument("--recipe", "--actionable-recipe", dest="actionable_recipe", help="Concise 1-4 line reusable fix/code recipe shown directly in search & playbook")
    p_pub.add_argument("--allow-duplicate", action="store_true", help="Override near-duplicate active card block when publishing a genuinely distinct card")
    p_pub.add_argument("--body", help="Markdown body (or pass --body-file)")
    p_pub.add_argument("--body-file", help="Read markdown body from file")
    p_pub.add_argument("--author")
    p_pub.add_argument("--no-push", action="store_true", help="Commit locally without git push")
    p_pub.add_argument("--allow-public-upstream", action="store_true")

    p_ver = sub.add_parser("verify", help="Append a reproduction/dispute/obsolete record to a card")
    p_ver.add_argument("--card-id", required=True)
    p_ver.add_argument("--verdict", required=True, choices=VALID_VERDICTS)
    p_ver.add_argument("--note", required=True)
    p_ver.add_argument("--soc")
    p_ver.add_argument("--cann")
    p_ver.add_argument("--author")
    p_ver.add_argument("--no-push", action="store_true")
    p_ver.add_argument("--allow-public-upstream", action="store_true")

    p_board = sub.add_parser("board", help="Read merged team operator board or update your author shard")
    b_sub = p_board.add_subparsers(dest="board_cmd", required=True)
    p_br = b_sub.add_parser("read", help="Read merged operator board")
    p_br.add_argument("--op", "--operator", dest="operator")
    p_bu = b_sub.add_parser("update", help="Update your author shard for an operator")
    p_bu.add_argument("--op", "--operator", dest="operator", required=True)
    p_bu.add_argument("--stage", default="active")
    p_bu.add_argument("--frontend")
    p_bu.add_argument("--best-metric")
    p_bu.add_argument("--bottleneck")
    p_bu.add_argument("--trying-now")
    p_bu.add_argument("--dead-end", action="append", dest="dead_ends", help="Repeatable dead-end note")
    p_bu.add_argument("--next-step")
    p_bu.add_argument("--author")
    p_bu.add_argument("--no-push", action="store_true")
    p_bu.add_argument("--allow-public-upstream", action="store_true")

    p_pb = sub.add_parser("playbook", help="Live problem-first aggregated playbook grouped by frontend x bottleneck")
    p_pb.add_argument("--frontend", help="Filter by frontend (e.g. tilelang, ascendc)")
    p_pb.add_argument("--bottleneck", help="Filter by bottleneck/pipe (e.g. aiv_vec, aiv_mte2, compile)")
    p_pb.add_argument("--op", "--operator", dest="operator", help="Optional operator filter")
    p_pb.add_argument("--type", dest="card_type", choices=VALID_CARD_TYPES)
    p_pb.add_argument("--exclude-dead-ends", action="store_true")
    p_pb.add_argument("--only-verified", action="store_true")
    p_pb.add_argument("--max-per-group", type=int, default=8)

    p_dist = sub.add_parser("distill-report", help="Generate Markdown digest of recent cards for Tier-1 curation")
    p_dist.add_argument("--since-days", type=float, default=7.0)
    p_dist.add_argument("--only-verified", action="store_true")

    p_arch = sub.add_parser("archive", help="Move superseded/obsolete/promoted cards out of live/ into archive/YYYY-MM/")
    p_arch.add_argument("--statuses", default="superseded,obsolete,promoted", help="Comma-separated statuses to archive")
    p_arch.add_argument("--older-than-days", type=float, default=2.0, help="Grace window in days before archiving (default: 2.0 for 24x7 concurrency safety; pass 0 for immediate)")
    p_arch.add_argument("--dry-run", action="store_true", help="Preview files to archive without moving anything")
    p_arch.add_argument("--author", help="Contributor handle for the archive commit")
    p_arch.add_argument("--no-push", action="store_true", help="Commit locally without git push")
    p_arch.add_argument("--allow-public-upstream", action="store_true")

    p_sd = sub.add_parser("save-digest", help="Lock-safely write and push digests/YYYY-MM-DD.md into the private KB repo")
    p_sd.add_argument("--date", help="Date YYYY-MM-DD (defaults to local today)")
    p_sd.add_argument("--file", help="Markdown file to save (reads stdin if omitted)")
    p_sd.add_argument("--author", default="curator")
    p_sd.add_argument("--no-push", action="store_true")
    p_sd.add_argument("--allow-public-upstream", action="store_true")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    explicit_repo = Path(os.path.expanduser(args.kb_repo)).resolve() if args.kb_repo else None

    try:
        if args.cmd == "init-kb":
            res = init_kb_repo(
                args.path,
                remote=args.remote,
                author=args.author,
                set_default=not args.no_default,
                allow_public_upstream=args.allow_public_upstream,
            )
            _print_output(res, args.as_json)
            return 0

        if args.cmd == "configure":
            updates: Dict[str, Any] = {}
            if args.cfg_kb_repo:
                updates["kb_repo"] = str(Path(os.path.expanduser(args.cfg_kb_repo)).resolve())
            if args.cfg_kernel_repo:
                updates["kernel_repo"] = str(Path(os.path.expanduser(args.cfg_kernel_repo)).resolve())
            if args.cfg_skill_repo:
                updates["skill_repo"] = str(Path(os.path.expanduser(args.cfg_skill_repo)).resolve())
            if args.author:
                updates["author"] = slugify(args.author, max_len=24, default="agent")
            if args.pull_ttl is not None:
                updates["pull_ttl_sec"] = args.pull_ttl
            if args.radar_ttl is not None:
                updates["radar_ttl_sec"] = args.radar_ttl
            if args.auto_update_skill is not None:
                updates["auto_update_skill"] = bool(args.auto_update_skill)
            if not updates:
                raise RuntimeError(
                    "Pass at least one option to configure (--kb-repo, --kernel-repo, --skill-repo, --author, --pull-ttl, --radar-ttl, or --[no-]auto-update-skill)."
                )
            cfg = save_user_config(updates)
            _print_output({"ok": True, "config_path": str(cfg), "config": load_user_config()}, args.as_json)
            return 0

        if args.cmd == "status":
            res = kb_sync_status(kb_repo=explicit_repo, force_pull=args.force_pull, no_pull=args.no_pull)
            _print_output(res, args.as_json)
            return 0

        if args.cmd == "sync":
            res = kb_sync_status(kb_repo=explicit_repo, force_pull=True, no_pull=args.no_pull)
            _print_output(res, args.as_json)
            return 0

        if args.cmd == "search":
            res = kb_search(
                query=args.query,
                operator=args.operator,
                frontend=args.frontend,
                card_type=args.card_type,
                bottleneck=args.bottleneck,
                status=args.status,
                include_dead_ends=not args.exclude_dead_ends,
                include_obsolete=args.include_obsolete,
                include_core=not args.no_core,
                include_board=not args.no_board,
                cross_operator_fallback=not args.no_cross_op,
                limit=args.limit,
                kb_repo=explicit_repo,
                force_pull=args.force_pull,
                no_pull=args.no_pull,
            )
            _print_output(res, args.as_json)
            return 0

        if args.cmd == "get":
            res = kb_get(args.card_id, kb_repo=explicit_repo, force_pull=args.force_pull, no_pull=args.no_pull)
            _print_output(res, args.as_json)
            return 0 if res.get("found") else 1

        if args.cmd == "recent":
            res = kb_recent(
                hours=args.hours,
                operator=args.operator,
                frontend=args.frontend,
                card_type=args.card_type,
                include_obsolete=args.include_obsolete,
                limit=args.limit,
                kb_repo=explicit_repo,
                force_pull=args.force_pull,
                no_pull=args.no_pull,
            )
            _print_output(res, args.as_json)
            return 0

        if args.cmd == "publish":
            if args.json_stdin:
                payload = json.loads(sys.stdin.read())
            else:
                body = args.body or ""
                if args.body_file:
                    body = Path(args.body_file).read_text(encoding="utf-8")
                supersedes_list: List[str] = []
                for item in args.supersedes or []:
                    supersedes_list.extend(s.strip() for s in item.split(",") if s.strip())
                payload = {
                    "type": args.card_type,
                    "title": args.title,
                    "operator": args.operator,
                    "frontend": args.frontend,
                    "soc": args.soc,
                    "cann": args.cann,
                    "bottleneck": args.bottleneck,
                    "before_us": args.before_us,
                    "after_us": args.after_us,
                    "metric_note": args.metric_note,
                    "cold_l2": args.cold_l2,
                    "accuracy_pass": args.accuracy_pass,
                    "shape_regime": args.shape_regime,
                    "supersedes": supersedes_list or None,
                    "tags": [t.strip() for t in (args.tags or "").split(",") if t.strip()],
                    "summary": args.summary,
                    "trigger_bounds": args.trigger_bounds,
                    "anti_conditions": args.anti_conditions,
                    "general_principle": args.general_principle,
                    "actionable_recipe": args.actionable_recipe,
                    "allow_duplicate": bool(args.allow_duplicate),
                    "body": body,
                    "author": args.author,
                }
            res = kb_publish(
                payload,
                kb_repo=explicit_repo,
                push=not args.no_push,
                allow_public_upstream=args.allow_public_upstream,
            )
            _print_output(res, args.as_json)
            return 0 if res.get("ok") else 1

        if args.cmd == "verify":
            res = kb_verify(
                card_id=args.card_id,
                verdict=args.verdict,
                note=args.note,
                verifier=args.author,
                soc=args.soc,
                cann=args.cann,
                kb_repo=explicit_repo,
                push=not args.no_push,
                allow_public_upstream=args.allow_public_upstream,
            )
            _print_output(res, args.as_json)
            return 0 if res.get("ok") else 1

        if args.cmd == "board":
            if args.board_cmd == "read":
                res = kb_board_read(
                    operator=args.operator,
                    kb_repo=explicit_repo,
                    force_pull=args.force_pull,
                    no_pull=args.no_pull,
                )
                _print_output(res, args.as_json)
                return 0
            if args.board_cmd == "update":
                res = kb_board_update(
                    operator=args.operator,
                    stage=args.stage,
                    frontend=args.frontend,
                    best_metric=args.best_metric,
                    bottleneck=args.bottleneck,
                    trying_now=args.trying_now,
                    dead_ends=args.dead_ends,
                    next_step=args.next_step,
                    author=args.author,
                    kb_repo=explicit_repo,
                    push=not args.no_push,
                    allow_public_upstream=args.allow_public_upstream,
                )
                _print_output(res, args.as_json)
                return 0 if res.get("ok") else 1

        if args.cmd == "playbook":
            res = kb_playbook(
                frontend=args.frontend,
                bottleneck=args.bottleneck,
                card_type=args.card_type,
                operator=args.operator,
                include_dead_ends=not args.exclude_dead_ends,
                only_verified=args.only_verified,
                max_per_group=args.max_per_group,
                kb_repo=explicit_repo,
                force_pull=args.force_pull,
                no_pull=args.no_pull,
            )
            if args.as_json:
                _print_output(res, True)
            else:
                print(res["markdown"])
            return 0

        if args.cmd == "distill-report":
            report = kb_distill_report(
                since_days=args.since_days,
                only_verified=args.only_verified,
                kb_repo=explicit_repo,
                force_pull=args.force_pull,
                no_pull=args.no_pull,
            )
            print(report)
            return 0

        if args.cmd == "archive":
            statuses = [s.strip() for s in args.statuses.split(",") if s.strip()]
            res = kb_archive(
                statuses=statuses,
                older_than_days=args.older_than_days,
                dry_run=args.dry_run,
                author=args.author,
                kb_repo=explicit_repo,
                push=not args.no_push,
                allow_public_upstream=args.allow_public_upstream,
            )
            _print_output(res, args.as_json)
            return 0 if res.get("ok") else 1

        if args.cmd == "save-digest":
            content = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
            res = kb_save_digest(
                content=content,
                date_str=args.date,
                author=args.author,
                kb_repo=explicit_repo,
                push=not args.no_push,
                allow_public_upstream=args.allow_public_upstream,
            )
            _print_output(res, args.as_json)
            return 0 if res.get("ok") else 1

    except Exception as exc:
        err = {"ok": False, "error": str(exc)}
        print(json.dumps(err, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
