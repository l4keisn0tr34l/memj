#!/usr/bin/env bash
# Memory Maze chain, part 2 (takes over from scripts/mm_chain.sh after its sweep runs started; user, 25 Dec):
#  a. judge selection: when the plateau judge and the lambda = 0 10k snapshot exist, compare the 20k and plateau judges
#     on one-step decoded validation frames (pilot_mm.judge_compare); the kept judge is used from here on.
#  b. wait for the four sweep runs (started by mm_chain.sh, left running), evaluate the sweep, apply the launch rule.
#  c. Bh chunk table (pilot_mm.bh_chunks) and a short Bh smoke run, while the GPU is free.
#  d. main runs, one at a time (no pair fits in 8 GB): first pass seed 0 in the order A, B, D, Bc, Bh, E, C, G,
#     then seed 1 and seed 2 in the same order; each run is evaluated on the test split right after it finishes.
# The grid rerun stays paused (logs/PAUSE_GRID) until the main runs end, and is unpaused whenever this chain stops.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
L=logs/mm_chain.log
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stop() { echo "[$(ts) IST] $1" >> $L; rm -f logs/PAUSE_GRID; echo "[$(ts) IST] PAUSE_GRID removed ($1)" >> logs/lm_main.log; exit 1; }
touch logs/PAUSE_GRID
echo "[$(ts) IST] chain part 2 started (takes over from mm_chain.sh; sweep runs keep running)" >> $L
SWEEP_PID=${SWEEP_PID:?}
JUDGE_PID=${JUDGE_PID:?}

# a. judge selection
while kill -0 $JUDGE_PID 2>/dev/null; do sleep 30; done
[ -f runs_mm/judge_plateau/judge.pt ] || stop "MM_JUDGE_PLATEAU_FAILED (see logs/mm_judge_plateau.log)"
echo "[$(ts) IST] plateau judge done: $(tail -1 logs/mm_judge_plateau.log)" >> $L
while [ ! -f runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt ] && kill -0 $SWEEP_PID 2>/dev/null; do sleep 30; done
[ -f runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt ] || stop "MM_SWEEP_RUN_FAILED lam0"
$PY -m pilot_mm.judge_compare > logs/mm_judge_compare.log 2>&1 || stop "MM_JUDGE_COMPARE_FAILED"
echo "[$(ts) IST] MM_JUDGE_SELECTED $(grep JUDGE_KEPT logs/mm_judge_compare.log)" >> $L
JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")

# b. sweep
while kill -0 $SWEEP_PID 2>/dev/null; do sleep 30; done
grep -q "SWEEP_RUN_FAILED" $L && stop "MM_SWEEP_RUN_FAILED"
for l in 0 0.01 0.1 1; do [ -f runs_mm_sweep/lam$l/mm_A_s0/ckpt_step10000.pt ] || stop "MM_SWEEP_RUN_FAILED lam$l (no 10k snapshot)"; done
echo "[$(ts) IST] sweep runs at 10k: 4/4" >> $L
$PY -m pilot_mm.lm_sweep runs_mm_sweep --out results/mm_lm_sweep.json --judge "$JUDGE" > logs/mm_lm_sweep_eval.log 2>&1 || stop "MM_SWEEP_EVAL_FAILED"
$PY scripts/mm_lm_sweep_table.py results/mm_lm_sweep.json > /dev/null
echo "[$(ts) IST] MM_SWEEP_DONE" >> $L
read launch lam < <($PY -c "
import json; d=json.load(open('results/mm_lm_sweep.json'))['decision']; print(int(bool(d['launch'])), f\"{d['selected']:g}\")")

# c. Bh chunk table + smoke run (GPU free; measurement only, run even if the launch rule fails)
$PY -m pilot_mm.bh_chunks --out results/mm_bh_chunks.json > logs/mm_bh_chunks.log 2>&1 || echo "[$(ts) IST] BH_CHUNKS_FAILED (Bh will use 4 chunks above k = 8)" >> $L
rm -rf runs_mm_smoke
if $PY -m pilot_mm.train --variant Bh --seed 0 --steps 50000 --lm "$lam" --stop_at 3 --out runs_mm_smoke --val_every 100000 > logs/mm_bh_smoke.log 2>&1; then
  echo "[$(ts) IST] Bh smoke run (3 steps, soft phase) ok; chunk table: $(grep -o '"max_k": {[^}]*}' results/mm_bh_chunks.json)" >> $L
else
  echo "[$(ts) IST] BH_SMOKE_FAILED (see logs/mm_bh_smoke.log)" >> $L
fi
rm -rf runs_mm_smoke
[ "$launch" = "1" ] || stop "MM_MAIN_NOT_LAUNCHED (launch rule not met; selected lambda $lam)"

# d. main runs
mkdir -p runs_mm results/mm_test logs/runs_mm
[ -d runs_mm/mm_A_s0 ] || cp -r runs_mm_sweep/lam$lam/mm_A_s0 runs_mm/
echo "[$(ts) IST] MM_MAIN_LAUNCHED lambda=$lam parallel=1 judge=$JUDGE" >> $L
JOBS=$(for s in 0 1 2; do for v in A B D Bc Bh E C G; do printf "%s:%s," $v $s; done; done | sed 's/,$//')
$PY -m pilot_mm.queue --jobs "$JOBS" --lm "$lam" --steps 50000 --parallel 1 --out runs_mm --logs logs/runs_mm \
  --post "$PY -m pilot_mm.test_eval {run} --judge $JUDGE --out results/mm_test" >> logs/mm_main_queue.log 2>&1
echo "[$(ts) IST] MM_MAIN_DONE" >> $L
rm -f logs/PAUSE_GRID; echo "[$(ts) IST] PAUSE_GRID removed (Memory Maze main runs finished)" >> logs/lm_main.log
