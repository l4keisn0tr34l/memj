#!/usr/bin/env bash
set -euo pipefail

cd /home/aarnav/attjep-q1

PY=/home/aarnav/attjep/.venv/bin/python
MIN_FREE_GIB="${MIN_FREE_GIB:-25.0}"
INTERVAL_SEC="${INTERVAL_SEC:-60}"
PID_FILE="${1:-logs_q1/stage1_pc.pid}"
LOG_FILE="logs_q1/disk_watchdog.log"
PAUSE_FLAG="logs_q1/PAUSED_LOW_DISK"

mkdir -p logs_q1

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> "$LOG_FILE"
}

get_free_gib() {
  "$PY" - <<'PY'
import os
st = os.statvfs("/mnt/c")
print(f"{st.f_bavail * st.f_frsize / (1024 ** 3):.4f}")
PY
}

is_below_threshold() {
  "$PY" - "$1" "$2" <<'PY'
import sys
sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)
PY
}

stop_tree_fallback() {
  local root_pid="$1"
  local pids
  pids="$("$PY" - "$root_pid" <<'PY'
import subprocess, sys
root = int(sys.argv[1])
out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
children = {}
for line in out.splitlines():
    parts = line.split()
    if len(parts) == 2:
        p, pp = int(parts[0]), int(parts[1])
        children.setdefault(pp, []).append(p)
stack = [root]
seen = []
while stack:
    cur = stack.pop()
    if cur not in seen:
        seen.append(cur)
        stack.extend(children.get(cur, []))
print(" ".join(str(x) for x in seen))
PY
)"
  if [ -n "$pids" ]; then
    # shellcheck disable=SC2086
    kill -STOP $pids 2>/dev/null || true
  fi
}

if [ ! -f "$PID_FILE" ]; then
  log "ERROR: PID file ${PID_FILE} not found; watchdog exiting."
  exit 1
fi

CHAIN_PID="$(tr -d '[:space:]' < "$PID_FILE")"
PGID="$(ps -o pgid= -p "$CHAIN_PID" 2>/dev/null | tr -d '[:space:]' || true)"

log "Watchdog started (watchdog_pid=$$, chain_pid=${CHAIN_PID}, pgid=${PGID:-unknown}, min_free_gib=${MIN_FREE_GIB}, interval=${INTERVAL_SEC}s)"

while true; do
  if ! kill -0 "$CHAIN_PID" 2>/dev/null; then
    log "Chain PID ${CHAIN_PID} is no longer running; watchdog exiting cleanly."
    exit 0
  fi

  PGID="$(ps -o pgid= -p "$CHAIN_PID" 2>/dev/null | tr -d '[:space:]' || true)"
  FREE_GIB="$(get_free_gib)"

  if is_below_threshold "$FREE_GIB" "$MIN_FREE_GIB"; then
    TS="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    log "LOW DISK TRIGGERED: /mnt/c free=${FREE_GIB} GiB < ${MIN_FREE_GIB} GiB! Sending SIGSTOP to PGID ${PGID:-none} (chain PID ${CHAIN_PID})."
    if [ -n "$PGID" ] && [ "$PGID" != "0" ] && [ "$PGID" != "$$" ]; then
      kill -STOP -- "-${PGID}" 2>/dev/null || true
    fi
    stop_tree_fallback "$CHAIN_PID"
    {
      echo "timestamp_utc=${TS}"
      echo "free_gib=${FREE_GIB}"
      echo "threshold_gib=${MIN_FREE_GIB}"
      echo "chain_pid=${CHAIN_PID}"
      echo "pgid=${PGID:-unknown}"
      echo "note=Paused via SIGSTOP due to low disk on /mnt/c. Never resumed automatically; nothing deleted."
      df -h /mnt/c
    } > "$PAUSE_FLAG"
    log "Wrote ${PAUSE_FLAG} and left chain paused. Exiting with code 42 to trigger immediate notification."
    exit 42
  fi

  log "OK: /mnt/c free=${FREE_GIB} GiB (>= ${MIN_FREE_GIB} GiB), chain_pid=${CHAIN_PID}, pgid=${PGID:-unknown}"
  sleep "$INTERVAL_SEC"
done
