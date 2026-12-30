#!/usr/bin/env bash
set -euo pipefail

cd /home/aarnav/attjep-q1

PY=/home/aarnav/attjep/.venv/bin/python
CHAIN_LOG="${CHAIN_LOG:-logs_q1/stage1_pc_chain.log}"
GATE_LOG="${GATE_LOG:-logs_q1/stage1_gate.log}"
RESULTS_DIR="${RESULTS_DIR:-results_q1}"
CHAIN_PID_FILE="${CHAIN_PID_FILE:-logs_q1/stage1_pc.pid}"
WATCHDOG_PID_FILE="${WATCHDOG_PID_FILE:-logs_q1/disk_watchdog.pid}"
WATCHDOG_LOG="${WATCHDOG_LOG:-logs_q1/disk_watchdog.log}"
PART2_PID_FILE="${PART2_PID_FILE:-logs_q1/stage1_pc_part2.pid}"
PART2_WD_TARGET_PID_FILE="${PART2_WD_TARGET_PID_FILE:-logs_q1/stage1_pc_part2_chain.pid}"
GATE_PROBLEM_FILE="${GATE_PROBLEM_FILE:-logs_q1/GATE_PROBLEM}"
BH_TRIGGER="START 50k training q1_Bh_diff_w0p01_s0"
POLL_SEC="${POLL_SEC:-10}"
MIN_FREE_GIB="${MIN_FREE_GIB:-26.0}"

mkdir -p "$(dirname "$GATE_LOG")"

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> "$GATE_LOG"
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

pgid_has_procs() {
  local g="$1"
  ps -eo pgid= | awk -v g="$g" '$1 == g {found=1} END {exit (found ? 0 : 1)}'
}

check_six_det_results() {
  "$PY" - "$RESULTS_DIR" <<'PY'
import json, os, sys

rdir = sys.argv[1]
expected = [
    "q1_A_det_w0p01_s0_tune_q1.json",
    "q1_A_det_w0p01_s0_verdict_q1.json",
    "q1_A_det_w0p01_s0_verdict_pilot.json",
    "q1_Geom_det_w0p01_s0_tune_q1.json",
    "q1_Geom_det_w0p01_s0_verdict_q1.json",
    "q1_Geom_det_w0p01_s0_verdict_pilot.json",
]
errors = []
for name in expected:
    path = os.path.join(rdir, name)
    if not os.path.exists(path):
        errors.append(f"MISSING: {path}")
        continue
    try:
        with open(path, "r") as f:
            json.load(f)
    except Exception as e:
        errors.append(f"CORRUPT: {path} ({e})")
if errors:
    for err in errors:
        print(err)
    sys.exit(1)
print("ALL_6_OK")
PY
}

if [ ! -f "$CHAIN_PID_FILE" ]; then
  log "ERROR: Chain PID file ${CHAIN_PID_FILE} not found; gate exiting."
  exit 1
fi

CHAIN_PID="$(tr -d '[:space:]' < "$CHAIN_PID_FILE")"
CHAIN_PGID="$(ps -o pgid= -p "$CHAIN_PID" 2>/dev/null | tr -d '[:space:]' || true)"
if [ -z "$CHAIN_PGID" ]; then
  CHAIN_PGID="$CHAIN_PID"
fi
GATE_PGID="$(ps -o pgid= -p "$$" 2>/dev/null | tr -d '[:space:]' || echo "$$")"

log "Gate started (gate_pid=$$, gate_pgid=${GATE_PGID}, target_chain_pid=${CHAIN_PID}, target_pgid=${CHAIN_PGID}, poll=${POLL_SEC}s, trigger='${BH_TRIGGER}')"

while true; do
  if [ -f "$CHAIN_LOG" ] && grep -Fq "$BH_TRIGGER" "$CHAIN_LOG"; then
    log "GATE TRIGGERED: detected '${BH_TRIGGER}' in ${CHAIN_LOG}."
    break
  fi

  if ! kill -0 "$CHAIN_PID" 2>/dev/null; then
    log "chain exited without reaching Bh; gate not fired"
    exit 0
  fi

  sleep "$POLL_SEC"
done

# (a) Check all 6 deterministic result JSONs exist and load with json.load
SIX_CHECK_OK=1
SIX_CHECK_MSG=""
if ! SIX_CHECK_MSG="$(check_six_det_results 2>&1)"; then
  SIX_CHECK_OK=0
  log "Six-file check FAILED: ${SIX_CHECK_MSG//$'\n'/ ; }"
else
  log "Six-file check PASSED: all 6 A_det & Geom_det JSONs exist and load cleanly."
fi

# (b) Stop the chain's whole process group (SIGTERM, wait up to 60s, then SIGKILL)
log "Stopping chain PGID ${CHAIN_PGID} via kill -TERM -- -${CHAIN_PGID}..."
kill -TERM -- "-${CHAIN_PGID}" 2>/dev/null || true

WAITED=0
while [ "$WAITED" -lt 60 ]; do
  if ! pgid_has_procs "$CHAIN_PGID"; then
    break
  fi
  sleep 1
  WAITED=$((WAITED + 1))
done

if pgid_has_procs "$CHAIN_PGID"; then
  log "Process(es) still in PGID ${CHAIN_PGID} after ${WAITED}s; escalating to kill -KILL -- -${CHAIN_PGID}."
  kill -KILL -- "-${CHAIN_PGID}" 2>/dev/null || true
  KWAIT=0
  while [ "$KWAIT" -lt 10 ]; do
    if ! pgid_has_procs "$CHAIN_PGID"; then
      break
    fi
    sleep 1
    KWAIT=$((KWAIT + 1))
  done
fi

if pgid_has_procs "$CHAIN_PGID"; then
  log "WARNING: Process(es) still present in PGID ${CHAIN_PGID} after SIGKILL."
else
  log "Confirmed PGID ${CHAIN_PGID} has no remaining processes (waited ${WAITED}s)."
fi

# Confirm with nvidia-smi that no compute app remains
GPU_CLEAR=0
GPU_APPS=""
for _ in $(seq 1 15); do
  GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed '/^[[:space:]]*$/d' || true)"
  if [ -z "$GPU_APPS" ]; then
    GPU_CLEAR=1
    break
  fi
  sleep 1
done

if [ "$GPU_CLEAR" -eq 1 ]; then
  log "Confirmed nvidia-smi shows no remaining GPU compute apps."
else
  log "ERROR: nvidia-smi still reports active compute app(s): ${GPU_APPS}"
fi

# (c) Leave runs_q1/q1_Bh_diff_w0p01_s0 untouched (delete nothing)
log "Leaving runs_q1/q1_Bh_diff_w0p01_s0 untouched (nothing deleted)."

# (d) Check 6-file result, GPU clear, and C: free >= 26.0 GiB
FREE_GIB="$(get_free_gib)"
log "Disk check before launching part 2: /mnt/c free=${FREE_GIB} GiB (min required: ${MIN_FREE_GIB} GiB)"

PROBLEMS=()
if [ "$SIX_CHECK_OK" -ne 1 ]; then
  PROBLEMS+=("Six deterministic result JSON check failed: ${SIX_CHECK_MSG}")
fi
if is_below_threshold "$FREE_GIB" "$MIN_FREE_GIB"; then
  PROBLEMS+=("C: free space ${FREE_GIB} GiB < ${MIN_FREE_GIB} GiB")
fi
if [ "$GPU_CLEAR" -ne 1 ]; then
  PROBLEMS+=("GPU still has active compute app(s): ${GPU_APPS}")
fi

if [ "${#PROBLEMS[@]}" -gt 0 ]; then
  TS="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  {
    echo "timestamp_utc=${TS}"
    echo "free_gib=${FREE_GIB}"
    echo "min_free_gib=${MIN_FREE_GIB}"
    echo "stopped_pgid=${CHAIN_PGID}"
    for p in "${PROBLEMS[@]}"; do
      echo "problem=${p}"
    done
    df -h /mnt/c
  } > "$GATE_PROBLEM_FILE"
  log "GATE_PROBLEM written to ${GATE_PROBLEM_FILE}; NOT launching part 2. Exiting with code 1."
  exit 1
fi

# (e) Launch q1/run_stage1_pc_part2.sh with setsid nohup and record PID & PGID
setsid nohup bash q1/run_stage1_pc_part2.sh > logs_q1/nohup_stage1_pc_part2.log 2>&1 < /dev/null &
PART2_PID=$!
sleep 1
PART2_PGID="$(ps -o pgid= -p "$PART2_PID" 2>/dev/null | tr -d '[:space:]' || echo "$PART2_PID")"
{
  echo "PID=${PART2_PID}"
  echo "PGID=${PART2_PGID}"
} > "$PART2_PID_FILE"
echo "$PART2_PID" > "$PART2_WD_TARGET_PID_FILE"
log "Launched q1/run_stage1_pc_part2.sh (PID=${PART2_PID}, PGID=${PART2_PGID}); recorded in ${PART2_PID_FILE} (watchdog target in ${PART2_WD_TARGET_PID_FILE})."

# (f) Stop current disk watchdog and launch new disk_watchdog.sh for PART2_PGID
if [ -f "$WATCHDOG_PID_FILE" ]; then
  OLD_WD_PID="$(tr -d '[:space:]' < "$WATCHDOG_PID_FILE")"
  if [ -n "$OLD_WD_PID" ] && kill -0 "$OLD_WD_PID" 2>/dev/null; then
    log "Stopping old disk watchdog PID ${OLD_WD_PID}..."
    kill -TERM "$OLD_WD_PID" 2>/dev/null || true
    for _ in $(seq 1 5); do
      if ! kill -0 "$OLD_WD_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "$OLD_WD_PID" 2>/dev/null; then
      kill -KILL "$OLD_WD_PID" 2>/dev/null || true
    fi
    log "Old disk watchdog PID ${OLD_WD_PID} stopped."
  fi
fi

setsid nohup bash q1/disk_watchdog.sh "$PART2_WD_TARGET_PID_FILE" > /dev/null 2>&1 < /dev/null &
NEW_WD_PID=$!
echo "$NEW_WD_PID" > "$WATCHDOG_PID_FILE"
log "Launched new disk watchdog (PID=${NEW_WD_PID}) targeting chain_pid=${PART2_PID}, pgid=${PART2_PGID}."

WD_OK_CONFIRMED=0
for _ in $(seq 1 15); do
  if [ -f "$WATCHDOG_LOG" ] && grep -Eq "OK: /mnt/c free=.*chain_pid=${PART2_PID}, pgid=${PART2_PGID}" "$WATCHDOG_LOG"; then
    WD_OK_LINE="$(grep -E "OK: /mnt/c free=.*chain_pid=${PART2_PID}, pgid=${PART2_PGID}" "$WATCHDOG_LOG" | tail -n 1)"
    log "Confirmed new watchdog OK line: ${WD_OK_LINE}"
    WD_OK_CONFIRMED=1
    break
  fi
  sleep 1
done

if [ "$WD_OK_CONFIRMED" -ne 1 ]; then
  log "WARNING: Did not observe new watchdog OK line for chain_pid=${PART2_PID}, pgid=${PART2_PGID} within 15s."
fi

# (g) Exit
log "Gate handoff complete (part2 PID=${PART2_PID}, PGID=${PART2_PGID}, watchdog PID=${NEW_WD_PID}). Gate exiting cleanly."
exit 0
