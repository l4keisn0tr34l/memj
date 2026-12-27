#!/usr/bin/env bash
# Seed-0-ONLY continuation queue: waits for an already-running Seed-0 training PID (if given)
# to finish, then runs pilot_mm.queue strictly on Seed-0 jobs (A:0..G:0) with --max_seed 0 so
# no seed-1 job can ever start without explicit user approval. Keeps logs/PAUSE_GRID intact.
set -euo pipefail
cd /home/aarnav/attjep
mkdir -p logs runs_mm results/mm_test logs/runs_mm
touch logs/PAUSE_GRID
trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT

WAIT_PID="${1:-}"
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")

if [ -n "$WAIT_PID" ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] Seed-0 queue waiting for active PID $WAIT_PID to finish" >> logs/mm_main_queue.log
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    touch logs/PAUSE_GRID
    sleep 5
  done
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] Active PID $WAIT_PID finished — resuming Seed-0-only queue" >> logs/mm_main_queue.log
fi

touch logs/PAUSE_GRID
$PY -m pilot_mm.queue \
  --jobs "A:0,B:0,D:0,Bc:0,Bh:0,E:0,C:0,G:0" \
  --max_seed 0 \
  --lm 0 \
  --steps 50000 \
  --parallel 1 \
  --out runs_mm \
  --logs logs/runs_mm \
  --post "$PY -m pilot_mm.test_eval {run} --judge $JUDGE --out results/mm_test" >> logs/mm_main_queue.log 2>&1
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] SEED0_ONLY_QUEUE_EXITED (PAUSE_GRID kept)" >> logs/mm_main_queue.log
