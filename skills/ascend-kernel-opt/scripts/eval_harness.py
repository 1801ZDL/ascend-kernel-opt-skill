#!/usr/bin/env python3
"""Generic Deterministic Accept/Reject Evaluation Harness for Unattended Kernel Optimization.

Zero external dependencies (Python 3.8+ standard library only) and 100% benchmark-agnostic.
Separates the creative optimization agent ("athlete") from the objective verification,
interleaved Cold-L2 A/B/B/A referee, monotonic rollback, and dead-end recording ("referee").

Key capabilities:
  1. Optional NPU exclusive lock wrapping (via with_npu_lock.sh) so concurrent workers
     think/compile in parallel and serialize only the short on-device benchmark window.
  2. Strict sequential gate pipeline: Build -> Correctness/Determinism Verify -> Interleaved ABBA Bench.
  3. Monotonic Accept/Reject judgment with noise floor (--min-gain-pct) and sibling-case
     regression guardrail (--max-case-regression-pct).
  4. Automatic safe rollback on REJECT (--rollback-on-reject): snapshots candidate diff to a
     local scratch directory BEFORE restoring tracked files under --scope via git checkout.
  5. Optional automatic dead-end card publishing into the team live KB via kb_sync.py.
  6. Compact structured JSON verdict (<= 30 lines) + persistent monotonic state JSON so
     long-running agents never bloat context with raw compiler/profiler logs.

Bench command output contract:
  Emit a JSON object (on stdout, last valid JSON object line or full stdout) containing:
    {"metric": 12.34, "per_case": {"case_a": 5.1, "case_b": 7.2}}
  Or pass --metric-regex 'METRIC=([0-9.eE+-]+)' to extract a scalar metric from plain stdout.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
NPU_LOCK_SCRIPT = SCRIPT_DIR / "with_npu_lock.sh"
KB_SYNC_SCRIPT = SCRIPT_DIR / "kb_sync.py"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_compact() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _tail(text: str, max_lines: int = 20, max_chars: int = 1600) -> str:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    joined = "\n".join(lines[-max_lines:])
    if len(joined) > max_chars:
        return joined[-max_chars:]
    return joined


def _probe_npu_dvfs(dev_id: str, min_freq_ratio: float = 0.70) -> Dict[str, Any]:
    """Query live AICore curFreq vs maxFreq via npu-smi to catch silent DVFS throttling (e.g. 100 MHz)."""
    dev = dev_id.split(",")[0].strip()
    info: Dict[str, Any] = {
        "device": dev,
        "cur_freq_mhz": 0,
        "max_freq_mhz": 0,
        "temp_c": -1,
        "throttled": False,
    }
    try:
        c = subprocess.check_output(
            ["npu-smi", "info", "-t", "common", "-i", dev],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        mf = re.search(r"Aicore Freq\(MHZ\)\s*:\s*(\d+)", c)
        cf = re.search(r"Aicore curFreq\(MHZ\)\s*:\s*(\d+)", c)
        tp = re.search(r"Temperature\(C\)\s*:\s*(\d+)", c)
        max_f = int(mf.group(1)) if mf else 0
        cur_f = int(cf.group(1)) if cf else 0
        temp = int(tp.group(1)) if tp else -1
        info["max_freq_mhz"] = max_f
        info["cur_freq_mhz"] = cur_f
        info["temp_c"] = temp
        if max_f > 0 and cur_f > 0 and cur_f < int(max_f * min_freq_ratio):
            info["throttled"] = True
    except Exception:
        pass
    return info


def _select_auto_npu(exclude_csv: Optional[str], lock_dir: Path, min_freq_ratio: float = 0.70) -> str:
    import glob

    exclude = {x.strip() for x in (exclude_csv or "").split(",") if x.strip()}
    dev_ids = sorted(
        {int(m.group(1)) for p in glob.glob("/dev/davinci[0-9]*") if (m := re.search(r"davinci(\d+)$", p))}
    )
    if not dev_ids:
        return "0"

    def _is_locked(dev_id: str) -> bool:
        lf = lock_dir / f"npu_{dev_id}.lock"
        if not lf.exists():
            return False
        try:
            with open(lf, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
        except BlockingIOError:
            return True
        except Exception:
            return False

    candidates: List[Tuple[int, int, int, int, int]] = []
    for did in dev_ids:
        s_id = str(did)
        if s_id in exclude:
            continue
        dvfs = _probe_npu_dvfs(s_id, min_freq_ratio=min_freq_ratio)
        unhealthy = 1 if (dvfs["throttled"] or (dvfs["max_freq_mhz"] == 0 and dvfs["cur_freq_mhz"] == 0)) else 0
        candidates.append((unhealthy, 1 if _is_locked(s_id) else 0, dvfs["temp_c"] if dvfs["temp_c"] >= 0 else 999, 0, did))
    if not candidates:
        return "0"
    candidates.sort()
    return str(candidates[0][4])


@contextlib.contextmanager
def acquire_npu_session_lock(
    *,
    npu_lock: str,
    lock_timeout: int,
    lock_dir: Optional[str],
    exclude: Optional[str],
    label: str,
) -> Iterator[Optional[str]]:
    """Hold ONE atomic exclusive flock across Verify + full interleaved ABBA benchmark."""
    if not npu_lock or npu_lock.lower() == "none":
        yield None
        return
    ldir = Path(lock_dir or os.environ.get("ASCEND_NPU_LOCK_DIR") or "/tmp/ascend-npu-locks")
    ldir.mkdir(parents=True, exist_ok=True)
    dev = _select_auto_npu(exclude or os.environ.get("ASCEND_NPU_EXCLUDE"), ldir) if npu_lock == "auto" else npu_lock
    dev_key = re.sub(r"[^a-zA-Z0-9_-]", "", dev.replace(",", "_")) or "0"
    lf = ldir / f"npu_{dev_key}.lock"
    fh = open(lf, "a+", encoding="utf-8")
    deadline = (time.monotonic() + lock_timeout) if lock_timeout > 0 else None
    try:
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | (fcntl.LOCK_NB if deadline is not None else 0))
                break
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out after {lock_timeout}s waiting for NPU lock {lf}")
                time.sleep(0.1)
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} device={dev} started={utc_now_iso()} cmd=eval_harness:{label}\n")
        fh.flush()
        yield dev
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _run_shell(
    cmd: str,
    *,
    cwd: Path,
    timeout: int,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, float]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    try:
        res = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.returncode, res.stdout, res.stderr, round(time.monotonic() - t0, 3)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"{err}\n[TIMEOUT after {timeout}s]".strip(), round(time.monotonic() - t0, 3)


def parse_bench_output(stdout: str, metric_regex: Optional[str] = None) -> Dict[str, Any]:
    """Parse structured JSON metric output or regex scalar from a benchmark command."""
    text = (stdout or "").strip()
    if metric_regex:
        m = re.search(metric_regex, text)
        if not m:
            raise ValueError(f"Metric regex {metric_regex!r} did not match stdout.")
        return {"metric": float(m.group(1)), "per_case": {}}

    # Try full stdout as JSON first
    parsed: Optional[Dict[str, Any]] = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "metric" in obj:
            parsed = obj
    except Exception:
        pass

    # Fallback: scan lines from bottom for last valid JSON object with "metric"
    if parsed is None:
        for ln in reversed(text.splitlines()):
            s = ln.strip()
            if not (s.startswith("{") and s.endswith("}")):
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and "metric" in obj:
                    parsed = obj
                    break
            except Exception:
                continue

    if parsed is None:
        raise ValueError(
            "Benchmark command must emit a JSON object with a numeric 'metric' field "
            "(or pass --metric-regex). Tail of stdout:\n" + _tail(text, 8, 400)
        )

    metric = float(parsed["metric"])
    raw_cases = parsed.get("per_case") or {}
    per_case: Dict[str, float] = {}
    if isinstance(raw_cases, dict):
        for k, v in raw_cases.items():
            try:
                per_case[str(k)] = float(v)
            except (TypeError, ValueError):
                pass
    return {"metric": metric, "per_case": per_case, "extra": parsed.get("extra")}


def compute_improvement_pct(baseline: float, candidate: float, direction: str) -> float:
    """Return positive percentage when candidate improves over baseline."""
    if baseline == 0.0:
        return 0.0
    if direction == "lower":
        return ((baseline - candidate) / abs(baseline)) * 100.0
    return ((candidate - baseline) / abs(baseline)) * 100.0


def evaluate_sibling_regressions(
    base_cases: Dict[str, float],
    cand_cases: Dict[str, float],
    *,
    direction: str,
    max_regression_pct: float,
) -> List[Dict[str, Any]]:
    """Return list of per-case regressions exceeding max_regression_pct."""
    if max_regression_pct < 0 or not base_cases or not cand_cases:
        return []
    regressed: List[Dict[str, Any]] = []
    for k, b_val in sorted(base_cases.items()):
        if k not in cand_cases or b_val == 0.0:
            continue
        c_val = cand_cases[k]
        gain_pct = compute_improvement_pct(b_val, c_val, direction)
        if gain_pct < -abs(max_regression_pct):
            regressed.append(
                {
                    "case": k,
                    "baseline": round(b_val, 4),
                    "candidate": round(c_val, 4),
                    "delta_pct": round(gain_pct, 2),
                }
            )
    return regressed


def save_and_rollback_git(
    repo: Path,
    scope: Optional[str],
    patch_dir: Path,
    tag: str,
) -> Dict[str, Any]:
    """Snapshot tracked diff to patch_dir before cleanly reverting tracked files under scope."""
    if not (repo / ".git").exists():
        return {"rolled_back": False, "reason": "not_git_repo"}
    pathspec = ["--", scope] if scope else []
    diff_res = subprocess.run(
        ["git", "diff", "HEAD", *pathspec],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=15,
    )
    patch_path: Optional[str] = None
    if diff_res.returncode == 0 and diff_res.stdout.strip():
        patch_dir.mkdir(parents=True, exist_ok=True)
        pf = patch_dir / f"{utc_now_compact()}-{tag}.patch"
        pf.write_text(diff_res.stdout, encoding="utf-8")
        patch_path = str(pf)

    # Revert tracked modifications cleanly (does not delete untracked files outside git)
    chk_res = subprocess.run(
        ["git", "checkout", "--", scope if scope else "."],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if chk_res.returncode != 0:
        return {
            "rolled_back": False,
            "patch_path": patch_path,
            "error": chk_res.stderr.strip(),
        }
    return {"rolled_back": True, "patch_path": patch_path}


def load_state(state_file: Optional[Path]) -> Dict[str, Any]:
    if not state_file or not state_file.is_file():
        return {
            "best_metric": None,
            "best_per_case": {},
            "best_updated_at": None,
            "consecutive_rejects": 0,
            "total_runs": 0,
            "accepted_runs": 0,
            "rejected_runs": 0,
            "history": [],
        }
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return {
            "best_metric": None,
            "best_per_case": {},
            "best_updated_at": None,
            "consecutive_rejects": 0,
            "total_runs": 0,
            "accepted_runs": 0,
            "rejected_runs": 0,
            "history": [],
        }


def save_state(state_file: Optional[Path], state: Dict[str, Any]) -> None:
    if not state_file:
        return
    state_file.parent.mkdir(parents=True, exist_ok=True)
    # Cap history length so state file stays lean forever
    if len(state.get("history", [])) > 50:
        state["history"] = state["history"][-50:]
    state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def maybe_publish_dead_end(
    *,
    operator: str,
    frontend: str,
    soc: str,
    cann: str,
    bottleneck: str,
    hypothesis: str,
    reason: str,
    detail: str,
    direction: str,
    baseline_median: Optional[float],
    candidate_median: Optional[float],
    delta_pct: Optional[float],
    kb_repo: Optional[str],
    author: Optional[str],
    no_push: bool,
) -> Dict[str, Any]:
    if not KB_SYNC_SCRIPT.is_file():
        return {"published": False, "error": f"kb_sync.py not found at {KB_SYNC_SCRIPT}"}

    title = f"[Auto-Harness Dead End] {operator}: {hypothesis[:64]}".strip()
    if len(title) < 8:
        title = f"[Auto-Harness Dead End] {operator} rejected hypothesis"
    metric_note = f"reason={reason}"
    if baseline_median is not None and candidate_median is not None and delta_pct is not None:
        metric_note += f", baseline={baseline_median:.4f}, candidate={candidate_median:.4f} ({delta_pct:+.2f}%, dir={direction})"

    summary = f"Unattended eval harness rejected '{hypothesis}' ({metric_note})."
    recipe = f"Skip hypothesis '{hypothesis}' under {soc}/{cann}: rejected by automated gate ({metric_note})."
    body = (
        f"## Automated Harness Rejection Record\n\n"
        f"- **Hypothesis**: {hypothesis}\n"
        f"- **Rejection Reason**: `{reason}`\n"
        f"- **Metrics**: {metric_note}\n"
        f"- **Diagnostic Tail**:\n\n```text\n{detail[:1000]}\n```\n"
    )

    cmd = [sys.executable, str(KB_SYNC_SCRIPT), "--json"]
    if kb_repo:
        cmd.extend(["--kb-repo", kb_repo])
    cmd.extend(
        [
            "publish",
            "--type", "dead_end",
            "--title", title,
            "--operator", operator,
            "--frontend", frontend,
            "--soc", soc,
            "--cann", cann,
            "--bottleneck", bottleneck,
            "--metric-note", metric_note,
            "--cold-l2",
            "--summary", summary,
            "--recipe", recipe,
            "--body", body,
        ]
    )
    if author:
        cmd.extend(["--author", author])
    if no_push:
        cmd.append("--no-push")

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if res.returncode != 0:
        return {"published": False, "error": _tail(res.stderr or res.stdout, 8, 400)}
    try:
        out = json.loads(res.stdout)
        return {"published": bool(out.get("ok")), "card_id": out.get("card_id"), "response": out}
    except Exception:
        return {"published": False, "error": _tail(res.stdout, 8, 400)}


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    cwd = Path(os.path.expanduser(args.cwd)).resolve()
    repo = Path(os.path.expanduser(args.repo)).resolve() if args.repo else cwd
    state_file = Path(os.path.expanduser(args.state_file)).resolve() if args.state_file else None
    patch_dir = (
        Path(os.path.expanduser(args.patch_dir)).resolve()
        if args.patch_dir
        else (cwd / ".eval_harness_rejected")
    )

    state = load_state(state_file)
    verdict: Dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "hypothesis": args.hypothesis,
        "direction": args.direction,
        "verdict": "REJECT",
        "reason": "unknown",
        "stages": {},
    }

    def finalize_reject(reason: str, detail: str = "") -> Dict[str, Any]:
        verdict["verdict"] = "REJECT"
        verdict["reason"] = reason
        if detail:
            verdict["detail_tail"] = _tail(detail, 15, 1200)
        state["total_runs"] = int(state.get("total_runs", 0)) + 1
        state["rejected_runs"] = int(state.get("rejected_runs", 0)) + 1
        state["consecutive_rejects"] = int(state.get("consecutive_rejects", 0)) + 1
        verdict["consecutive_rejects"] = state["consecutive_rejects"]
        if state["consecutive_rejects"] >= 3:
            verdict["plateau_hint"] = (
                f"{state['consecutive_rejects']} consecutive rejections detected — "
                "stop micro-tuning this track and consider branching orthogonal hypotheses or consulting kb_playbook."
            )

        if args.rollback_on_reject:
            verdict["rollback"] = save_and_rollback_git(repo, args.scope, patch_dir, tag=reason)

        if args.record_dead_end and args.operator:
            verdict["dead_end_kb"] = maybe_publish_dead_end(
                operator=args.operator,
                frontend=args.frontend,
                soc=args.soc,
                cann=args.cann,
                bottleneck=args.bottleneck,
                hypothesis=args.hypothesis,
                reason=reason,
                detail=detail or reason,
                direction=args.direction,
                baseline_median=verdict.get("baseline_median"),
                candidate_median=verdict.get("candidate_median"),
                delta_pct=verdict.get("delta_pct"),
                kb_repo=args.kb_repo,
                author=args.author,
                no_push=args.kb_no_push,
            )

        state.setdefault("history", []).append(
            {
                "ts": verdict["timestamp"],
                "hypothesis": args.hypothesis,
                "verdict": "REJECT",
                "reason": reason,
                "baseline_median": verdict.get("baseline_median"),
                "candidate_median": verdict.get("candidate_median"),
                "delta_pct": verdict.get("delta_pct"),
            }
        )
        save_state(state_file, state)
        return verdict

    # Stage 1: Build gate (runs WITHOUT NPU lock so concurrent workers compile on CPU in parallel!)
    if args.build_cmd:
        rc, out, err, sec = _run_shell(args.build_cmd, cwd=cwd, timeout=args.build_timeout)
        verdict["stages"]["build"] = {"ok": rc == 0, "rc": rc, "seconds": sec}
        if rc != 0:
            return finalize_reject("build_failed", err or out)

    # Stages 2 & 3 run under ONE atomic exclusive NPU session lock so concurrent workers never
    # interleave between A and B slots during Cold-L2 (A, B, B, A) evaluation.
    base_samples: List[float] = []
    cand_samples: List[float] = []
    base_case_samples: Dict[str, List[float]] = {}
    cand_case_samples: Dict[str, List[float]] = {}
    abba_schedule: List[str] = []

    if args.baseline_cmd:
        for _ in range(max(1, args.abba_rounds)):
            abba_schedule.extend(["A", "B", "B", "A"])
    else:
        for _ in range(max(1, args.bench_repeats)):
            abba_schedule.append("B")

    try:
        with acquire_npu_session_lock(
            npu_lock=args.npu_lock,
            lock_timeout=args.lock_timeout,
            lock_dir=args.lock_dir,
            exclude=args.npu_exclude,
            label=args.operator or args.hypothesis[:24],
        ) as locked_dev:
            dev_env = {"ASCEND_RT_VISIBLE_DEVICES": locked_dev} if locked_dev is not None else {}
            if locked_dev is not None:
                verdict["npu_device"] = locked_dev
                dvfs = _probe_npu_dvfs(locked_dev, min_freq_ratio=args.min_freq_ratio)
                verdict["dvfs"] = dvfs
                dev_env["NPU_CUR_FREQ_MHZ"] = str(dvfs["cur_freq_mhz"])
                dev_env["NPU_MAX_FREQ_MHZ"] = str(dvfs["max_freq_mhz"])
                dev_env["NPU_DVFS_THROTTLED"] = "1" if dvfs["throttled"] else "0"
                if dvfs["throttled"] and not args.allow_throttled:
                    verdict["verdict"] = "ABORT_DVFS_THROTTLED"
                    verdict["reason"] = (
                        f"NPU {locked_dev} is silently DVFS-throttled ({dvfs['cur_freq_mhz']}/{dvfs['max_freq_mhz']} MHz, "
                        f"temp={dvfs['temp_c']}C). Aborting without rollback or dead_end publish; "
                        f"re-run on a full-clock card or pass --allow-throttled with --baseline-cmd for same-window ratio mode."
                    )
                    return verdict
                if dvfs["throttled"] and not args.baseline_cmd:
                    verdict["verdict"] = "ABORT_DVFS_THROTTLED"
                    verdict["reason"] = (
                        f"NPU {locked_dev} is DVFS-throttled ({dvfs['cur_freq_mhz']}/{dvfs['max_freq_mhz']} MHz); "
                        f"--allow-throttled requires --baseline-cmd (same-window ABBA ratio) and forbids historical absolute comparison."
                    )
                    return verdict

            # Stage 2: Correctness & determinism gate
            if args.verify_cmd:
                rc, out, err, sec = _run_shell(
                    args.verify_cmd, cwd=cwd, timeout=args.verify_timeout, extra_env=dev_env
                )
                verdict["stages"]["verify"] = {"ok": rc == 0, "rc": rc, "seconds": sec}
                if rc != 0:
                    return finalize_reject("verify_failed", err or out)

            # Stage 3: Benchmark gate (atomic interleaved ABBA)
            t_bench0 = time.monotonic()
            for idx, slot in enumerate(abba_schedule):
                cmd = args.baseline_cmd if slot == "A" else args.bench_cmd
                slot_env = dict(dev_env)
                slot_env.update({"EVAL_HARNESS_SLOT": slot, "EVAL_HARNESS_INDEX": str(idx)})
                rc, out, err, _ = _run_shell(cmd, cwd=cwd, timeout=args.bench_timeout, extra_env=slot_env)
                if rc != 0:
                    verdict["stages"]["bench"] = {"ok": False, "slot": slot, "rc": rc}
                    return finalize_reject(f"bench_{slot.lower()}_failed", err or out)
                try:
                    parsed = parse_bench_output(out, metric_regex=args.metric_regex)
                except Exception as exc:
                    verdict["stages"]["bench"] = {"ok": False, "slot": slot, "error": str(exc)}
                    return finalize_reject("bench_parse_failed", str(exc))

                if slot == "A":
                    base_samples.append(parsed["metric"])
                    for k, v in parsed["per_case"].items():
                        base_case_samples.setdefault(k, []).append(v)
                else:
                    cand_samples.append(parsed["metric"])
                    for k, v in parsed["per_case"].items():
                        cand_case_samples.setdefault(k, []).append(v)

            verdict["stages"]["bench"] = {
                "ok": True,
                "schedule": "".join(abba_schedule),
                "seconds": round(time.monotonic() - t_bench0, 3),
            }
    except TimeoutError as exc:
        return finalize_reject("npu_lock_timeout", str(exc))

    cand_median = statistics.median(cand_samples)
    cand_cases = {k: statistics.median(vs) for k, vs in cand_case_samples.items()}

    if base_samples:
        base_median = statistics.median(base_samples)
        base_cases = {k: statistics.median(vs) for k, vs in base_case_samples.items()}
    elif args.baseline_metric is not None:
        base_median = float(args.baseline_metric)
        base_cases = state.get("best_per_case") or {}
    elif state.get("best_metric") is not None:
        base_median = float(state["best_metric"])
        base_cases = state.get("best_per_case") or {}
    else:
        base_median = None
        base_cases = {}

    verdict["baseline_median"] = round(base_median, 6) if base_median is not None else None
    verdict["candidate_median"] = round(cand_median, 6)
    verdict["candidate_samples"] = [round(x, 6) for x in cand_samples]
    if base_samples:
        verdict["baseline_samples"] = [round(x, 6) for x in base_samples]

    # Evaluate against baseline if available
    if base_median is not None:
        delta_pct = compute_improvement_pct(base_median, cand_median, args.direction)
        verdict["delta_pct"] = round(delta_pct, 3)

        regressed = evaluate_sibling_regressions(
            base_cases,
            cand_cases,
            direction=args.direction,
            max_regression_pct=args.max_case_regression_pct,
        )
        if regressed:
            verdict["regressed_cases"] = regressed
            return finalize_reject(
                "sibling_regression",
                f"{len(regressed)} sibling case(s) regressed beyond -{args.max_case_regression_pct}%: {regressed[:5]}",
            )

        if delta_pct < args.min_gain_pct:
            reason = "regressed" if delta_pct < 0 else "insufficient_gain"
            return finalize_reject(
                reason,
                f"delta_pct={delta_pct:+.3f}% < min_gain_pct={args.min_gain_pct:.3f}% "
                f"(baseline={base_median:.4f}, candidate={cand_median:.4f})",
            )
    else:
        verdict["delta_pct"] = None
        verdict["note"] = "Initial baseline recorded (no prior baseline to compare against)."

    # ACCEPT! Update monotonic best state
    verdict["verdict"] = "ACCEPT"
    verdict["reason"] = "accepted"
    state["best_metric"] = cand_median
    if cand_cases:
        state["best_per_case"] = cand_cases
    state["best_updated_at"] = verdict["timestamp"]
    state["consecutive_rejects"] = 0
    state["total_runs"] = int(state.get("total_runs", 0)) + 1
    state["accepted_runs"] = int(state.get("accepted_runs", 0)) + 1
    verdict["consecutive_rejects"] = 0
    state.setdefault("history", []).append(
        {
            "ts": verdict["timestamp"],
            "hypothesis": args.hypothesis,
            "verdict": "ACCEPT",
            "reason": "accepted",
            "baseline_median": verdict.get("baseline_median"),
            "candidate_median": verdict.get("candidate_median"),
            "delta_pct": verdict.get("delta_pct"),
        }
    )
    save_state(state_file, state)
    return verdict


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generic deterministic Accept/Reject evaluation harness (Cold ABBA + safe rollback + dead-end KB)"
    )
    ap.add_argument("--cwd", default=".", help="Working directory for commands (default: current dir)")
    ap.add_argument("--repo", help="Git repo root for --rollback-on-reject (defaults to --cwd)")
    ap.add_argument("--scope", help="Relative path inside --repo to snapshot & revert on REJECT")
    ap.add_argument("--patch-dir", help="Directory to backup rejected diffs before rollback")
    ap.add_argument("--state-file", help="Persistent JSON state file tracking monotonic best metric & reject streak")
    ap.add_argument("--hypothesis", default="candidate", help="Short 1-variable hypothesis description")

    ap.add_argument("--build-cmd", help="Build gate shell command (runs unlocked on CPU for parallel builds)")
    ap.add_argument("--verify-cmd", help="Correctness + edge + determinism gate command (runs under NPU lock)")
    ap.add_argument("--bench-cmd", required=True, help="Candidate benchmark command emitting JSON {'metric': ...}")
    ap.add_argument("--baseline-cmd", help="Optional baseline benchmark command for true interleaved (A,B,B,A) evaluation")
    ap.add_argument("--baseline-metric", type=float, help="Scalar baseline metric if not using --baseline-cmd")
    ap.add_argument("--metric-regex", help="Regex with 1 capture group to parse metric if bench output is not JSON")

    ap.add_argument("--direction", choices=("lower", "higher"), default="lower", help="'lower' for latency (us), 'higher' for score/BW")
    ap.add_argument("--abba-rounds", type=int, default=1, help="Number of (A,B,B,A) cycles when --baseline-cmd is set (default: 1 = 4 runs)")
    ap.add_argument("--bench-repeats", type=int, default=3, help="Number of candidate runs when --baseline-cmd is omitted (default: 3)")
    ap.add_argument("--min-gain-pct", type=float, default=0.5, help="Minimum improvement %% required to ACCEPT (default: 0.5)")
    ap.add_argument("--max-case-regression-pct", type=float, default=5.0, help="Max allowed per-case regression %% (-1 disables, default: 5.0)")

    ap.add_argument("--npu-lock", default="none", help="NPU lock mode: 'none', 'auto', or physical device ID (default: none)")
    ap.add_argument("--lock-timeout", type=int, default=0, help="Seconds to wait for NPU lock (0 = wait indefinitely)")
    ap.add_argument("--lock-dir", help="Custom directory for NPU lock files")
    ap.add_argument("--npu-exclude", help="Comma-separated NPU IDs to exclude when --npu-lock auto")
    ap.add_argument("--min-freq-ratio", type=float, default=0.70, help="npu-guard min curFreq/maxFreq ratio before DVFS throttle abort (default: 0.70)")
    ap.add_argument("--allow-throttled", action="store_true", help="Allow same-window --baseline-cmd ABBA on a DVFS-throttled card (never rolls back on abort)")

    ap.add_argument("--build-timeout", type=int, default=300)
    ap.add_argument("--verify-timeout", type=int, default=300)
    ap.add_argument("--bench-timeout", type=int, default=300)

    ap.add_argument("--rollback-on-reject", action="store_true", help="Snapshot diff to --patch-dir and git-revert --scope on REJECT")
    ap.add_argument("--record-dead-end", action="store_true", help="Auto-publish a dead_end card to private team KB on REJECT")
    ap.add_argument("--operator", help="Operator name (required for --record-dead-end)")
    ap.add_argument("--frontend", default="ascendc", help="Frontend label for --record-dead-end")
    ap.add_argument("--soc", default="950PR", help="Hardware label for --record-dead-end")
    ap.add_argument("--cann", default="CANN 9.x", help="CANN/compiler version for --record-dead-end")
    ap.add_argument("--bottleneck", default="general", help="Bottleneck label for --record-dead-end")
    ap.add_argument("--kb-repo", help="Optional KB repo override for --record-dead-end")
    ap.add_argument("--author", help="Optional author handle for --record-dead-end")
    ap.add_argument("--kb-no-push", action="store_true", help="Commit dead_end locally without git push (for tests)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    verdict = run_evaluation(args)
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    return 0 if verdict.get("verdict") == "ACCEPT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
