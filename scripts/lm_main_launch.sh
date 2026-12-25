#!/usr/bin/env bash
# Waits for the lambda sweep's decision (results/lm_sweep.json). If the user's launch rule holds (all four
# conditions at 10k against lambda = 0), copies the selected A seed 0 run (stopped at 10k, resumable) into runs_lm/
# and starts the 14 main runs + that resume, in the user's order (A, B, Bh, Bc, D); at most 2 at once while a Bh
# run is going; pausable with logs/PAUSE_GRID (running jobs finish, no new ones start). Otherwise stops.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
L=logs/lm_main.log
while ! grep -qE "LM_SWEEP_DONE|LM_SWEEP_EVAL_FAILED" logs/lm_sweep_chain.log 2>/dev/null; do sleep 30; done
if ! grep -q LM_SWEEP_DONE logs/lm_sweep_chain.log; then echo "[$(ts) IST] LM_MAIN_NOT_LAUNCHED (sweep evaluation failed)" >> $L; exit 1; fi
read launch lam < <(.venv/bin/python -c "
import json; d=json.load(open('results/lm_sweep.json'))['decision']; print(int(bool(d.get('launch'))), d.get('selected'))")
if [ "$launch" != "1" ]; then echo "[$(ts) IST] LM_MAIN_NOT_LAUNCHED (launch rule not met; selected lambda $lam)" >> $L; exit 0; fi
lamtag=$(.venv/bin/python -c "print(f'{float($lam):g}')")
mkdir -p runs_lm
[ -d runs_lm/dec_revisit_A_s0 ] || cp -r runs_lm_sweep/lam$lamtag/dec_revisit_A_s0 runs_lm/
echo "[$(ts) IST] LM_MAIN_LAUNCHED lambda=$lamtag" >> $L
.venv/bin/python -m pilot.runqueue --study lm_main --steps 15000 --parallel 3 --heavy Bh --heavy_parallel 2 \
  --extra "--lm $lamtag" --out runs_lm --logs logs/runs_lm --pause_file logs/PAUSE_GRID >> logs/lm_main_queue.log 2>&1
echo "[$(ts) IST] LM_MAIN_DONE" >> $L
