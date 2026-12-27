#!/usr/bin/env bash
# Hardened Seed-0 boundary watcher (exactly ONE copy running):
#   Fires as soon as ANY of these holds:
#     (a) runs_mm/mm_G_s0/post_done exists (normal Seed-0 completion),
#     (b) mm_G_s0 fails training or post-eval in logs/mm_main_queue.log, OR
#     (c) any runs_mm/mm_*_s1 directory or seed-1 training process appears (seed 1 NEVER runs unapproved).
#   Actions on trigger:
#     1. Always keeps logs/PAUSE_GRID asserted (via loop + EXIT trap).
#     2. Kills scripts/mm_chain2.sh FIRST (so its non-`set -e` fallthrough can never run `rm -f logs/PAUSE_GRID`).
#     3. Kills pilot_mm.queue and any fledgling pilot_mm.train --seed 1 process (cleaning step-0 runs_mm/mm_*_s1 dirs).
#     4. Chains into scripts/mm_seed0_post.sh ONLY if runs_mm/mm_G_s0/post_done exists; otherwise stops with
#        logs/PAUSE_GRID intact and writes a clear failure/halt marker to logs/mm_seed0_post.log.
set -euo pipefail
cd /home/aarnav/attjep
mkdir -p logs
touch logs/PAUSE_GRID
trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT

ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
LOG=logs/mm_seed0_post.log
RUN_POST="${1:-}"

echo "[$(ts) IST] mm_stop_after_seed0 watcher armed (pid=$$; triggers: mm_G_s0/post_done | G s0 failure | any mm_*_s1)" | tee -a "$LOG"

TRIGGER=""
while true; do
  touch logs/PAUSE_GRID
  if [ -f runs_mm/mm_G_s0/post_done ]; then
    TRIGGER="G_S0_POST_DONE"
    break
  fi
  if compgen -G "runs_mm/mm_*_s1" >/dev/null 2>&1 || pgrep -f "pilot_mm.train .*--seed 1" >/dev/null 2>&1; then
    TRIGGER="UNAPPROVED_SEED1_DETECTED"
    break
  fi
  if [ -f logs/mm_main_queue.log ] && grep -qE "FAILED.*mm_G_s0|post mm_G_s0: FAILED.*attempt 2|failed: .*mm_G_s0" logs/mm_main_queue.log; then
    TRIGGER="G_S0_FAILED"
    break
  fi
  sleep 2
done

touch logs/PAUSE_GRID
echo "[$(ts) IST] trigger=${TRIGGER} — stopping mm_chain2.sh BEFORE pilot_mm.queue" | tee -a "$LOG"

# 1. Kill mm_chain2.sh FIRST so it can never reach line 62 (`rm -f logs/PAUSE_GRID`)
pkill -TERM -f "scripts/mm_chain2.sh" 2>/dev/null || true
sleep 1
pkill -KILL -f "scripts/mm_chain2.sh" 2>/dev/null || true
touch logs/PAUSE_GRID

# 2. Stop pilot_mm.queue so no further seeds can be scheduled
pkill -TERM -f "pilot_mm.queue" 2>/dev/null || true
sleep 1
pkill -KILL -f "pilot_mm.queue" 2>/dev/null || true
touch logs/PAUSE_GRID

# 3. Stop any fledgling seed-1 training process and clean step-0 mm_*_s1 init directories
if pgrep -f "pilot_mm.train .*--seed 1" >/dev/null 2>&1; then
  echo "[$(ts) IST] stopping unapproved seed-1 training process" | tee -a "$LOG"
  pkill -TERM -f "pilot_mm.train .*--seed 1" 2>/dev/null || true
  sleep 2
  pkill -KILL -f "pilot_mm.train .*--seed 1" 2>/dev/null || true
fi
for d in runs_mm/mm_*_s1; do
  [ -d "$d" ] || continue
  if [ ! -f "$d/train_done.json" ] && [ ! -f "$d/ckpt_latest.pt" ]; then
    rm -rf "$d"
    echo "[$(ts) IST] cleaned unstarted seed-1 init directory: $d" | tee -a "$LOG"
  fi
done

touch logs/PAUSE_GRID
echo "[$(ts) IST] SEED0_QUEUE_STOPPED_CLEANLY trigger=${TRIGGER} (PAUSE_GRID intact)" | tee -a "$LOG"

if [ "$RUN_POST" = "--run-seed0-post" ] && [ -f runs_mm/mm_E_s0/post_done ] && [ -f runs_mm/mm_C_s0/post_done ] && [ -f runs_mm/mm_G_s0/post_done ]; then
  echo "[$(ts) IST] mm_{E,C,G}_s0/post_done verified — chaining into scripts/mm_seed0_post.sh (Seed-0 post -> E:1,Bh:1,E:2,Bh:2 -> STOP)" | tee -a "$LOG"
  bash scripts/mm_seed0_post.sh
else
  echo "[$(ts) IST] HALTED_WITHOUT_POST trigger=${TRIGGER} (mm_{E,C,G}_s0/post_done absent or --run-seed0-post not set; PAUSE_GRID intact)" | tee -a "$LOG"
fi
