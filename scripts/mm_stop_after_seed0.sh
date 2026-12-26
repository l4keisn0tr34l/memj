#!/usr/bin/env bash
# Deterministically intercepts the end of the lambda=0 Seed-0 pass right when mm_G_s0 finishes
# its post-training test_eval (runs_mm/mm_G_s0/post_done), BEFORE Seeds 1-2 run:
#   1. Keeps logs/PAUSE_GRID asserted at all times so the paused grid runqueue never wakes up.
#   2. Terminates scripts/mm_chain2.sh FIRST (so its non-`set -e` fallthrough cannot execute `rm -f logs/PAUSE_GRID`).
#   3. Terminates pilot_mm.queue (and any 0-2s fledgling mm_A_s1 process if spawned in the poll window, cleaning up
#      an unstarted runs_mm/mm_A_s1 init dir so Seed 1 starts cleanly later).
#   4. Optionally chains straight into scripts/mm_seed0_post.sh when `--run-seed0-post` is passed.
set -euo pipefail
cd /home/aarnav/attjep
mkdir -p logs
touch logs/PAUSE_GRID
trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT

ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
LOG=logs/mm_seed0_post.log
RUN_POST="${1:-}"

echo "[$(ts) IST] mm_stop_after_seed0 watcher armed (waiting for runs_mm/mm_G_s0/post_done)" | tee -a "$LOG"

while [ ! -f runs_mm/mm_G_s0/post_done ]; do
  touch logs/PAUSE_GRID
  sleep 2
done

touch logs/PAUSE_GRID
echo "[$(ts) IST] detected runs_mm/mm_G_s0/post_done — stopping mm_chain2.sh BEFORE pilot_mm.queue" | tee -a "$LOG"

# 1. Kill mm_chain2.sh FIRST so it can never reach line 62 (`rm -f logs/PAUSE_GRID`)
pkill -TERM -f "scripts/mm_chain2.sh" 2>/dev/null || true
sleep 1
pkill -KILL -f "scripts/mm_chain2.sh" 2>/dev/null || true
touch logs/PAUSE_GRID

# 2. Stop pilot_mm.queue so no further seeds are scheduled
pkill -TERM -f "pilot_mm.queue" 2>/dev/null || true
sleep 1
pkill -KILL -f "pilot_mm.queue" 2>/dev/null || true
touch logs/PAUSE_GRID

# 3. If pilot_mm.queue spawned fledgling mm_A_s1 during the 2s poll interval, stop it cleanly
if pgrep -f "pilot_mm.train --variant A --seed 1" >/dev/null 2>&1; then
  echo "[$(ts) IST] stopping fledgling mm_A_s1 spawned at boundary" | tee -a "$LOG"
  pkill -TERM -f "pilot_mm.train --variant A --seed 1" 2>/dev/null || true
  sleep 2
  pkill -KILL -f "pilot_mm.train --variant A --seed 1" 2>/dev/null || true
  if [ -d runs_mm/mm_A_s1 ] && [ ! -f runs_mm/mm_A_s1/train_done.json ] && [ ! -f runs_mm/mm_A_s1/ckpt_latest.pt ]; then
    rm -rf runs_mm/mm_A_s1
    echo "[$(ts) IST] cleaned step-0 runs_mm/mm_A_s1 init directory" | tee -a "$LOG"
  fi
fi

touch logs/PAUSE_GRID
echo "[$(ts) IST] SEED0_QUEUE_STOPPED_CLEANLY (PAUSE_GRID intact)" | tee -a "$LOG"

if [ "$RUN_POST" = "--run-seed0-post" ]; then
  echo "[$(ts) IST] chaining into scripts/mm_seed0_post.sh" | tee -a "$LOG"
  bash scripts/mm_seed0_post.sh
fi
