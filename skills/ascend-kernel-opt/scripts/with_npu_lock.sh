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
MODE_STATUS=0

usage() {
  cat <<'EOF'
Usage:
  with_npu_lock.sh [--device <id|auto>] [--timeout <sec>] [--exclude <id1,id2>] -- <command...>
  with_npu_lock.sh --status

Options:
  --device <id|auto>   Physical NPU ID, or 'auto' to pick the least-busy idle card (default: $ASCEND_RT_VISIBLE_DEVICES or auto)
  --timeout <sec>      Max seconds to wait for the lock (0 = wait indefinitely, default: 0)
  --exclude <csv>      Comma-separated NPU IDs to exclude during '--device auto'
  --lock-dir <dir>     Lock file directory (default: /tmp/ascend-npu-locks)
  --status             Print active NPU lock status and exit
  -h, --help           Show this help message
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
  echo "=== Ascend NPU Lock Status (${LOCK_DIR}) ==="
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
  exit 0
fi

if [[ $# -eq 0 ]]; then
  echo "[ERROR] No command specified. Pass '-- <command...>'." >&2
  usage >&2
  exit 2
fi

select_auto_device() {
  python3 - "${EXCLUDE_CSV}" "${LOCK_DIR}" <<'PY'
import os, re, subprocess, sys
from pathlib import Path

exclude = {x.strip() for x in sys.argv[1].split(",") if x.strip()}
lock_dir = Path(sys.argv[2])

def is_locked(dev_id: str) -> bool:
    lf = lock_dir / f"npu_{dev_id}.lock"
    if not lf.exists():
        return False
    res = subprocess.run(["flock", "-n", str(lf), "true"], capture_output=True)
    return res.returncode != 0

try:
    out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL, timeout=5)
except Exception:
    # Fallback when npu-smi is absent (CPU host / CI test)
    print("0")
    sys.exit(0)

# Parse lines containing device index, AICore util %, and HBM/Memory usage
candidates = []
lines = out.splitlines()
current_id = None
for line in lines:
    m_dev = re.match(r"^\|\s*(\d+)\s+\S+", line)
    if m_dev and "NPU" not in line and "Chip" not in line:
        current_id = m_dev.group(1)
        continue
    if current_id is not None and "/" in line:
        # Look for AICore(%) and HBM-Usage(MB) e.g. "0  0  0 / 65536"
        nums = re.findall(r"(\d+)\s*/\s*(\d+)", line)
        pcts = re.findall(r"\|\s*\d+\s+\S+\s+\|\s*(\d+)\s+", line)
        ai_util = int(pcts[0]) if pcts else 0
        mem_used = int(nums[-1][0]) if nums else 0
        if current_id not in exclude:
            candidates.append((1 if is_locked(current_id) else 0, ai_util, mem_used, int(current_id)))
        current_id = None

if not candidates:
    print("0")
else:
    candidates.sort()
    print(str(candidates[0][3]))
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

set +e
"$@"
RC=$?
set -e
exit "${RC}"
