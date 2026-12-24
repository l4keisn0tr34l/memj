#!/usr/bin/env bash
# Keeps Stage 4 moving without waiting for a person, then runs Stage 5.
# Why: stage4_full.sh uses `set -e` + pipefail, so if the original study ends with any failed run
# (runqueue exits 1) the extension would never start. This waits for the running stage4_full.sh,
# then runs any unfinished study (finished runs are skipped, interrupted ones resume from ckpt_latest),
# gives failed runs one more pass, and finally aggregates results.
# Usage: STEPS=15000 PAR=3 setsid nohup scripts/autopilot.sh <pid of stage4_full.sh> >> logs/autopilot.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:?}
PAR=${PAR:-3}
WAIT_PID=${1:-}
ts() { date -u +%H:%M:%S; }
if [ -n "$WAIT_PID" ]; then
  echo "[$(ts)] waiting for stage4_full.sh (pid $WAIT_PID)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
  echo "[$(ts)] stage4_full.sh exited"
fi
# never run two queues on the same run directories
while pgrep -f "m pilot.runqueue" >/dev/null || pgrep -f "m pilot.train" >/dev/null; do sleep 30; done
run_study() {  # $1 = original|extension
  .venv/bin/python -m pilot.runqueue --study "$1" --steps "$STEPS" --parallel "$PAR" 2>&1 | tee -a "logs/stage4_$1.log"
  echo "[$(ts)] runqueue $1 exit ${PIPESTATUS[0]}"
}
for pass in 1 2; do  # pass 2 only does work if something failed in pass 1
  echo "[$(ts)] pass $pass"
  run_study original
  run_study extension
done
n=$(ls runs/*/result.json 2>/dev/null | wc -l)
echo "[$(ts)] runs with result.json: $n (expected 66)"
echo "[$(ts)] stage 5"
.venv/bin/python -m pilot.baselines --data data --out runs_baselines && \
.venv/bin/python -m pilot.report --runs runs --out results && \
.venv/bin/python -m pilot.convergence --runs runs --out results --figs figures/val_curves
echo "[$(ts)] AUTOPILOT_DONE stage5_exit=$?"
