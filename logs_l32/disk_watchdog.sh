#!/usr/bin/env bash
# Disk watchdog for the L32 job (pattern: q1/disk_watchdog.sh on branch q1-uncertainty).
# Every INTERVAL_SEC, if C: (/mnt/c) free space < MIN_FREE_GIB, it sends SIGSTOP to the chain's process group
# (plus every descendant, as a fallback), writes PAUSED_LOW_DISK, sends a phone alert and exits 42.
# It never kills, never resumes and never deletes anything. Run it in its OWN session (setsid), never in the
# chain's process group, so the SIGSTOP cannot freeze the watchdog itself.
# To resume after freeing space:  kill -CONT -- -<PGID>   then restart this watchdog.
set -uo pipefail

W=/home/aarnav/attjep-l32
cd "$W"

PY=/home/aarnav/attjep/.venv/bin/python
MIN_FREE_GIB="${MIN_FREE_GIB:-25.0}"
INTERVAL_SEC="${INTERVAL_SEC:-60}"
PID_FILE="${1:-logs_l32/chain.pid}"
LOG_FILE="logs_l32/disk_watchdog.log"
PAUSE_FLAG="logs_l32/PAUSED_LOW_DISK"
NTFY_URL="${NTFY_URL:?NTFY_URL not set}"

notify() { curl -s --max-time 10 -d "$1" "$NTFY_URL" >/dev/null 2>&1 || true; }
log() { echo "[$(TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST')] $*" >> "$LOG_FILE"; }

get_free_gib() {
  "$PY" -I - <<'PY'
import os
st = os.statvfs("/mnt/c")
print(f"{st.f_bavail * st.f_frsize / (1024 ** 3):.4f}")
PY
}

is_below_threshold() {
  "$PY" -I - "$1" "$2" <<'PY'
import sys
sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)
PY
}

stop_tree_fallback() {
  local root_pid="$1" pids
  pids="$("$PY" -I - "$root_pid" <<'PY'
import subprocess, sys
root = int(sys.argv[1])
out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
children = {}
for line in out.splitlines():
    parts = line.split()
    if len(parts) == 2:
        p, pp = int(parts[0]), int(parts[1])
        children.setdefault(pp, []).append(p)
stack, seen = [root], []
while stack:
    cur = stack.pop()
    if cur not in seen:
        seen.append(cur)
        stack.extend(children.get(cur, []))
print(" ".join(str(x) for x in seen))
PY
)"
  # shellcheck disable=SC2086
  [ -n "$pids" ] && kill -STOP $pids 2>/dev/null || true
}

for _ in $(seq 60); do [ -f "$PID_FILE" ] && break; sleep 1; done
if [ ! -f "$PID_FILE" ]; then
  log "ERROR: PID file ${PID_FILE} not found; watchdog exiting."
  notify "L32 watchdog: chain PID file missing; watchdog NOT running"
  exit 1
fi

CHAIN_PID="$(tr -d '[:space:]' < "$PID_FILE")"
PGID="$(ps -o pgid= -p "$CHAIN_PID" 2>/dev/null | tr -d '[:space:]' || true)"
MY_PGID="$(ps -o pgid= -p $$ | tr -d '[:space:]')"
log "Watchdog started (watchdog_pid=$$, own_pgid=${MY_PGID}, chain_pid=${CHAIN_PID}, chain_pgid=${PGID:-unknown}, min_free_gib=${MIN_FREE_GIB}, interval=${INTERVAL_SEC}s)"
if [ "$MY_PGID" = "$PGID" ]; then
  log "ERROR: watchdog shares the chain's process group; refusing to run (SIGSTOP would freeze the watchdog)."
  notify "L32 watchdog: misconfigured (same process group as chain); watchdog NOT running"
  exit 1
fi

n=0
while true; do
  if ! kill -0 "$CHAIN_PID" 2>/dev/null; then
    log "Chain PID ${CHAIN_PID} is no longer running; watchdog exiting cleanly."
    exit 0
  fi
  PGID="$(ps -o pgid= -p "$CHAIN_PID" 2>/dev/null | tr -d '[:space:]' || true)"
  FREE_GIB="$(get_free_gib)"
  if is_below_threshold "$FREE_GIB" "$MIN_FREE_GIB"; then
    log "LOW DISK: /mnt/c free=${FREE_GIB} GiB < ${MIN_FREE_GIB} GiB. Sending SIGSTOP to PGID ${PGID:-none} (chain PID ${CHAIN_PID})."
    if [ -n "$PGID" ] && [ "$PGID" != "0" ] && [ "$PGID" != "$MY_PGID" ]; then
      kill -STOP -- "-${PGID}" 2>/dev/null || true
    fi
    stop_tree_fallback "$CHAIN_PID"
    {
      echo "time_ist=$(TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S')"
      echo "free_gib=${FREE_GIB}"
      echo "threshold_gib=${MIN_FREE_GIB}"
      echo "chain_pid=${CHAIN_PID}"
      echo "pgid=${PGID:-unknown}"
      echo "note=Paused via SIGSTOP due to low disk on /mnt/c. Never resumed automatically; nothing deleted."
      echo "resume=kill -CONT -- -${PGID:-PGID}  (then restart the watchdog)"
      df -h /mnt/c
    } > "$PAUSE_FLAG"
    notify "L32 PAUSED: C: free ${FREE_GIB} GiB < ${MIN_FREE_GIB}; chain PGID ${PGID} stopped (SIGSTOP). Free space, then kill -CONT -- -${PGID}"
    log "Wrote ${PAUSE_FLAG}; chain left paused. Exiting 42."
    exit 42
  fi
  n=$((n + 1))
  [ $((n % 30)) -eq 1 ] && log "OK: /mnt/c free=${FREE_GIB} GiB (>= ${MIN_FREE_GIB}), chain_pid=${CHAIN_PID}, pgid=${PGID:-unknown}"
  sleep "$INTERVAL_SEC"
done
