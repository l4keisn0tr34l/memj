#!/usr/bin/env bash
# Memory Maze timing test (user: starts when its code is ready, waiting for the current grid batch only).
# logs/PAUSE_GRID is set, so the running grid jobs finish and no new ones start. When no grid training process is
# left: time every Memory Maze variant (approved recipe, nothing changed), B-soft2hard's soft phase first, the
# data loader and the judge. Then remove PAUSE_GRID so the grid rerun resumes while the Memory Maze plan awaits
# approval (it is paused again before Memory Maze training starts).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
L=logs/mm_timing_chain.log
echo "[$(ts) IST] waiting for the running grid jobs to finish" >> $L
while pgrep -f "pilot.train --arch dec" >/dev/null; do sleep 30; done
echo "[$(ts) IST] GPU free of grid jobs; timing test starts" >> $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=memory.used,memory.total --format=csv >> $L
if .venv/bin/python -m pilot_mm.timing --out results/mm_timing.json > logs/mm_timing.log 2>&1 \
   && .venv/bin/python -m pilot_mm.judge time > results/mm_judge_timing.json 2>> logs/mm_timing.log; then
  echo "[$(ts) IST] MM_TIMING_DONE" >> $L
  # judge (approved design, REPORT 4.3 choices 2-3): needed before the sweep's 10k selection; trained once, frozen
  while ! grep -qE "POOLS_DONE|POOL_FAILED" logs/mm_pools.log 2>/dev/null; do sleep 30; done
  if grep -q POOLS_DONE logs/mm_pools.log && .venv/bin/python -m pilot_mm.judge train --steps 20000 > logs/mm_judge.log 2>&1; then
    echo "[$(ts) IST] MM_JUDGE_DONE" >> $L
  else
    echo "[$(ts) IST] MM_JUDGE_FAILED (grid resumes anyway)" >> $L
  fi
else
  echo "[$(ts) IST] MM_TIMING_FAILED (grid stays paused)" >> $L
  exit 1
fi
rm -f logs/PAUSE_GRID
echo "[$(ts) IST] PAUSE_GRID removed; grid rerun resumes" >> $L
echo "[$(ts) IST] PAUSE_GRID removed after the Memory Maze timing test; grid rerun resumes" >> logs/lm_main.log
