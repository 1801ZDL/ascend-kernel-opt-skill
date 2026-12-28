#!/usr/bin/env bash
# Exclusive per-NPU benchmark lock wrapper for concurrent multi-agent kernel optimization.
#
# Allows multiple parallel agents/workers to think and compile on CPU concurrently while
# serializing on-device Cold-L2 benchmarks on each physical NPU so timings are never polluted
# by cross-worker memory bandwidth, L2 cache, or thermal contention.
#
# Usage:
#   with_npu_lock.sh --device <id|auto> [--timeout <sec>] [--exclude <csv>] -- <cmd...>
#   with_npu_lock.sh --status
#
# Environment:
#   ASCEND_NPU_LOCK_DIR  Directory for flock files (default: /tmp/ascend-npu-locks)
#   ASCEND_NPU_EXCLUDE   Comma-separated device IDs to skip during --device auto

set -euo pipefail

LOCK_DIR="${ASCEND_NPU_LOCK_DIR:-/tmp/ascend-npu-locks}"
DEVICE="${ASCEND_RT_VISIBLE_DEVICES:-auto}"
TIMEOUT_SEC=0
EXCLUDE_CSV="${ASCEND_NPU_EXCLUDE:-}"
MIN_FREQ_RATIO="${ASCEND_NPU_MIN_FREQ_RATIO:-0.70}"
ALLOW_THROTTLED=0
MODE_STATUS=0

usage() {
  cat <<'EOF'
Usage:
  with_npu_lock.sh [--device <id|auto>] [--timeout <sec>] [--exclude <id1,id2>] [--allow-throttled] -- <command...>
  with_npu_lock.sh --status

Options:
  --device <id|auto>       Physical NPU ID, or 'auto' to pick the least-busy full-clock card (default: $ASCEND_RT_VISIBLE_DEVICES or auto)
  --timeout <sec>          Max seconds to wait for the lock (0 = wait indefinitely, default: 0)
  --exclude <csv>          Comma-separated NPU IDs to exclude during '--device auto'
  --lock-dir <dir>         Lock file directory (default: /tmp/ascend-npu-locks)
  --min-freq-ratio <float> Minimum curFreq/maxFreq ratio before flagging DVFS throttle (default: 0.70)
  --allow-throttled        Allow running on a DVFS-throttled card (exports NPU_DVFS_THROTTLED=1 instead of aborting with exit 75)
  --status                 Print active NPU lock and DVFS frequency status and exit
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      shift; DEVICE="${1:?--device requires a value}" ;;
    --timeout)
      shift; TIMEOUT_SEC="${1:?--timeout requires seconds}" ;;
    --exclude)
      shift; EXCLUDE_CSV="${1:?--exclude requires csv}" ;;
    --lock-dir)
      shift; LOCK_DIR="${1:?--lock-dir requires a directory}" ;;
    --min-freq-ratio)
      shift; MIN_FREQ_RATIO="${1:?--min-freq-ratio requires a float}" ;;
    --allow-throttled)
      ALLOW_THROTTLED=1 ;;
    --status)
      MODE_STATUS=1 ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; break ;;
    *)
      break ;;
  esac
  shift
done

mkdir -p "${LOCK_DIR}"
chmod 1777 "${LOCK_DIR}" 2>/dev/null || true

if [[ "${MODE_STATUS}" -eq 1 ]]; then
  echo "=== Ascend NPU Lock & DVFS Status (${LOCK_DIR}) ==="
  shopt -s nullglob
  found=0
  for lf in "${LOCK_DIR}"/npu_*.lock; do
    found=1
    if flock -n "${lf}" true 2>/dev/null; then
      echo "  $(basename "${lf}"): FREE"
    else
      holder="$(cat "${lf}" 2>/dev/null | tr '\n' ' ' || echo 'locked')"
      echo "  $(basename "${lf}"): BUSY (${holder})"
    fi
  done
  if [[ "${found}" -eq 0 ]]; then
    echo "  (no lock files created yet)"
  fi
  python3 - "${MIN_FREQ_RATIO}" <<'PY'
import glob, re, subprocess, sys
min_ratio = float(sys.argv[1])
dev_ids = sorted({int(m.group(1)) for p in glob.glob("/dev/davinci[0-9]*") if (m := re.search(r"davinci(\d+)$", p))})
if not dev_ids:
    sys.exit(0)
print("=== Live DVFS Probe (npu-guard) ===")
for did in dev_ids:
    try:
        c = subprocess.check_output(["npu-smi", "info", "-t", "common", "-i", str(did)], text=True, stderr=subprocess.DEVNULL, timeout=2)
        mf = re.search(r"Aicore Freq\(MHZ\)\s*:\s*(\d+)", c)
        cf = re.search(r"Aicore curFreq\(MHZ\)\s*:\s*(\d+)", c)
        tp = re.search(r"Temperature\(C\)\s*:\s*(\d+)", c)
        au = re.search(r"Aicore Usage Rate\(%\)\s*:\s*(\d+)", c)
        max_f = int(mf.group(1)) if mf else 0
        cur_f = int(cf.group(1)) if cf else 0
        temp = int(tp.group(1)) if tp else -1
        util = int(au.group(1)) if au else -1
        throttled = (max_f > 0 and cur_f < int(max_f * min_ratio)) or (max_f == 0 and cur_f == 0)
        tag = "THROTTLED/UNHEALTHY!!" if throttled else "OK"
        print(f"  NPU {did}: curFreq={cur_f}/{max_f} MHz, util={util}%, temp={temp}C [{tag}]")
    except Exception:
        print(f"  NPU {did}: PROBE TIMEOUT / CRITICAL [UNHEALTHY!!]")
PY
  exit 0
fi

if [[ $# -eq 0 ]]; then
  echo "[ERROR] No command specified. Pass '-- <command...>'." >&2
  usage >&2
  exit 2
fi

select_auto_device() {
  python3 - "${EXCLUDE_CSV}" "${LOCK_DIR}" "${MIN_FREQ_RATIO}" <<'PY'
import glob, os, re, subprocess, sys
from pathlib import Path

exclude = {x.strip() for x in sys.argv[1].split(",") if x.strip()}
lock_dir = Path(sys.argv[2])
min_ratio = float(sys.argv[3])

def is_locked(dev_id: str) -> bool:
    lf = lock_dir / f"npu_{dev_id}.lock"
    if not lf.exists():
        return False
    res = subprocess.run(["flock", "-n", str(lf), "true"], capture_output=True)
    return res.returncode != 0

dev_ids = sorted({int(m.group(1)) for p in glob.glob("/dev/davinci[0-9]*") if (m := re.search(r"davinci(\d+)$", p))})
if not dev_ids:
    print("0")
    sys.exit(0)

candidates = []
for did in dev_ids:
    s_id = str(did)
    if s_id in exclude:
        continue
    throttled, ai_util, hbm_pct = 1, 100, 100
    try:
        c = subprocess.check_output(["npu-smi", "info", "-t", "common", "-i", s_id], text=True, stderr=subprocess.DEVNULL, timeout=2)
        mf = re.search(r"Aicore Freq\(MHZ\)\s*:\s*(\d+)", c)
        cf = re.search(r"Aicore curFreq\(MHZ\)\s*:\s*(\d+)", c)
        au = re.search(r"Aicore Usage Rate\(%\)\s*:\s*(\d+)", c)
        hu = re.search(r"HBM Usage Rate\(%\)\s*:\s*(\d+)", c)
        max_f = int(mf.group(1)) if mf else 0
        cur_f = int(cf.group(1)) if cf else 0
        ai_util = int(au.group(1)) if au else 0
        hbm_pct = int(hu.group(1)) if hu else 0
        throttled = 1 if ((max_f > 0 and cur_f < int(max_f * min_ratio)) or (max_f == 0 and cur_f == 0)) else 0
    except Exception:
        throttled = 1
    candidates.append((throttled, 1 if is_locked(s_id) else 0, ai_util, hbm_pct, did))

if not candidates:
    print("0")
else:
    candidates.sort()
    print(str(candidates[0][4]))
PY
}

probe_npu_dvfs() {
  python3 - "$1" "${MIN_FREQ_RATIO}" <<'PY'
import re, subprocess, sys
dev = sys.argv[1].split(",")[0].strip()
min_ratio = float(sys.argv[2])
cur_f, max_f, temp, throttled = 0, 0, -1, 0
try:
    c = subprocess.check_output(["npu-smi", "info", "-t", "common", "-i", dev], text=True, stderr=subprocess.DEVNULL, timeout=3)
    mf = re.search(r"Aicore Freq\(MHZ\)\s*:\s*(\d+)", c)
    cf = re.search(r"Aicore curFreq\(MHZ\)\s*:\s*(\d+)", c)
    tp = re.search(r"Temperature\(C\)\s*:\s*(\d+)", c)
    max_f = int(mf.group(1)) if mf else 0
    cur_f = int(cf.group(1)) if cf else 0
    temp = int(tp.group(1)) if tp else -1
    if max_f > 0 and cur_f > 0 and cur_f < int(max_f * min_ratio):
        throttled = 1
except Exception:
    pass
print(f"NPU_CUR_FREQ_MHZ={cur_f} NPU_MAX_FREQ_MHZ={max_f} NPU_TEMP_C={temp} NPU_DVFS_THROTTLED={throttled}")
PY
}

if [[ "${DEVICE}" == "auto" ]]; then
  DEVICE="$(select_auto_device)"
fi
# Normalize single ID if user passed comma list
DEVICE_KEY="$(echo "${DEVICE}" | tr ',' '_' | tr -cd 'a-zA-Z0-9_-')"
LOCK_FILE="${LOCK_DIR}/npu_${DEVICE_KEY}.lock"

exec 9>>"${LOCK_FILE}"
FLOCK_ARGS=()
if [[ "${TIMEOUT_SEC}" -gt 0 ]]; then
  FLOCK_ARGS+=(-w "${TIMEOUT_SEC}")
fi

if ! flock "${FLOCK_ARGS[@]}" 9; then
  echo "[ERROR] Timed out after ${TIMEOUT_SEC}s waiting for NPU lock ${LOCK_FILE}" >&2
  exit 124
fi

# Record holder metadata only AFTER acquiring exclusive flock (never truncates active holder's metadata)
: > "${LOCK_FILE}"
printf "pid=%s device=%s started=%s cmd=%s\n" "$$" "${DEVICE}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$1" > "${LOCK_FILE}"
export ASCEND_RT_VISIBLE_DEVICES="${DEVICE}"

# npu-guard: 1-second DVFS frequency check to catch silent 100 MHz clock-locking
eval "$(probe_npu_dvfs "${DEVICE}")"
export NPU_CUR_FREQ_MHZ NPU_MAX_FREQ_MHZ NPU_TEMP_C NPU_DVFS_THROTTLED
if [[ "${NPU_DVFS_THROTTLED}" -eq 1 ]]; then
  echo "[NPU-GUARD WARNING] NPU ${DEVICE} is DVFS-THROTTLED: curFreq=${NPU_CUR_FREQ_MHZ} MHz < ${MIN_FREQ_RATIO}x of maxFreq=${NPU_MAX_FREQ_MHZ} MHz (temp=${NPU_TEMP_C}C)!" >&2
  if [[ "${ALLOW_THROTTLED}" -ne 1 ]]; then
    echo "[NPU-GUARD ABORT] Refusing absolute-timing run on throttled NPU ${DEVICE} (exit 75). Re-run with --allow-throttled for accuracy-only or same-window ratio mode." >&2
    exit 75
  fi
fi

set +e
"$@"
RC=$?
set -e
exit "${RC}"
