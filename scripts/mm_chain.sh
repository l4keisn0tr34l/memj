#!/usr/bin/env bash
# Memory Maze GPU order (user, 25 Dec): timing test -> judge -> lambda sweep (A seed 0) -> main runs.
# The grid rerun runs only when no Memory Maze job is waiting: logs/PAUSE_GRID stays set from the timing test to the
# end of the main runs, and is removed whenever the chain stops (failure, or the launch rule not met).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
L=logs/mm_chain.log
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stop() { echo "[$(ts) IST] $1" >> $L; rm -f logs/PAUSE_GRID; echo "[$(ts) IST] PAUSE_GRID removed ($1)" >> logs/lm_main.log; exit 1; }
touch logs/PAUSE_GRID
echo "[$(ts) IST] waiting for the running grid jobs to finish" >> $L
while pgrep -f "pilot.train --arch dec" >/dev/null; do sleep 30; done
# 1. timing test
echo "[$(ts) IST] timing test starts" >> $L
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> $L
$PY -m pilot_mm.timing --out results/mm_timing.json > logs/mm_timing.log 2>&1 || stop "MM_TIMING_FAILED"
$PY -m pilot_mm.judge time > results/mm_judge_timing.json 2>> logs/mm_timing.log || stop "MM_TIMING_FAILED (judge)"
echo "[$(ts) IST] MM_TIMING_DONE" >> $L
# 2. judge
while ! grep -qE "POOLS_DONE|POOL_FAILED" logs/mm_pools.log 2>/dev/null; do sleep 30; done
grep -q POOLS_DONE logs/mm_pools.log || stop "MM_POOLS_FAILED"
$PY -m pilot_mm.judge train --steps 20000 > logs/mm_judge.log 2>&1 || stop "MM_JUDGE_FAILED"
echo "[$(ts) IST] MM_JUDGE_DONE" >> $L
# parallel runs that fit: from the timing test's peak reserved VRAM (A for the sweep; max over main variants for the main runs)
read PS PM < <($PY -c "
import json; r={x['name']:x for x in json.load(open('results/mm_timing.json'))['runs']}
fit=lambda m: max(1, min(4, int(7600 // (1.1 * m))))
main=['A','B','C','D','E','G','Bc']
ok=all(r[v].get('ok') for v in main)
print(fit(r['A']['peak_reserved_mib']) if r['A'].get('ok') else 0, fit(max(r[v]['peak_reserved_mib'] for v in main)) if ok else 0)")
[ "$PS" -ge 1 ] || stop "MM_A_DOES_NOT_FIT (see results/mm_timing.json)"
echo "[$(ts) IST] sweep: $PS run(s) at once; main runs: ${PM} at once" >> $L
# 3. lambda sweep: A seed 0, lambda in {0, 0.01, 0.1, 1}, full 50k schedule stopped at 10k, snapshots at 5k and 10k
mkdir -p logs/runs_mm_sweep
printf "0\n0.01\n0.1\n1\n" | xargs -P "$PS" -I{} bash -c '
  for try in 1 2 3; do
    .venv/bin/python -m pilot_mm.train --variant A --seed 0 --steps 50000 --lm {} --stop_at 10000 --snap_at 5000,10000 \
      --out runs_mm_sweep/lam{} >> logs/runs_mm_sweep/lam{}.log 2>&1 && exit 0
  done; echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] SWEEP_RUN_FAILED lam{}" >> logs/mm_chain.log; exit 1' || stop "MM_SWEEP_RUN_FAILED"
echo "[$(ts) IST] sweep runs at 10k: 4/4" >> $L
$PY -m pilot_mm.lm_sweep runs_mm_sweep --out results/mm_lm_sweep.json > logs/mm_lm_sweep_eval.log 2>&1 || stop "MM_SWEEP_EVAL_FAILED"
$PY scripts/mm_lm_sweep_table.py results/mm_lm_sweep.json > /dev/null
echo "[$(ts) IST] MM_SWEEP_DONE" >> $L
read launch lam < <($PY -c "
import json; d=json.load(open('results/mm_lm_sweep.json'))['decision']; print(int(bool(d['launch'])), f\"{d['selected']:g}\")")
[ "$launch" = "1" ] || stop "MM_MAIN_NOT_LAUNCHED (launch rule not met; selected lambda $lam)"
[ "$PM" -ge 1 ] || stop "MM_MAIN_DOES_NOT_FIT (a main variant failed the timing test)"
# 4. main runs (Bh waits for the user's decision on the memory fix): order A, B, D, then C, E, G, then B without pose
mkdir -p runs_mm
[ -d runs_mm/mm_A_s0 ] || cp -r runs_mm_sweep/lam$lam/mm_A_s0 runs_mm/
echo "[$(ts) IST] MM_MAIN_LAUNCHED lambda=$lam parallel=$PM" >> $L
JOBS=$(for v in A B D C E G Bc; do for s in 0 1 2; do printf "%s:%s," $v $s; done; done | sed 's/,$//')
$PY -m pilot_mm.queue --jobs "$JOBS" --lm "$lam" --steps 50000 --parallel "$PM" --out runs_mm --logs logs/runs_mm >> logs/mm_main_queue.log 2>&1
echo "[$(ts) IST] MM_MAIN_DONE" >> $L
rm -f logs/PAUSE_GRID; echo "[$(ts) IST] PAUSE_GRID removed (Memory Maze main runs finished)" >> logs/lm_main.log
