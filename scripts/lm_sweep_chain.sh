#!/usr/bin/env bash
# Grid latent-matching lambda sweep (user-approved 25 Dec): A seed 0, lambda in {0, 0.1, 1, 10}, full 15k schedule
# stopped at 10k with snapshots at 5k and 10k; 3 at a time (4 do not fit in 8 GB). Then the validation-only checks
# and selection (pilot/lm_sweep.py). Stops there: the 14 main runs start only after the gap check is read.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
L=logs/lm_sweep_chain.log
echo "[$(ts) IST] sweep start" >> $L
one() {
  lam=$1; mkdir -p runs_lm_sweep/lam$lam logs/runs_lm_sweep
  for try in 1 2 3; do
    [ -f runs_lm_sweep/lam$lam/dec_revisit_A_s0/stopped.json ] && break
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m pilot.train --variant A --seed 0 --steps 15000 \
      --lm $lam --stop_at 10000 --snap_at 5000,10000 --out runs_lm_sweep/lam$lam \
      >> logs/runs_lm_sweep/lam$lam.log 2>&1 || echo "[$(ts) IST] lam$lam try $try FAILED" >> $L
  done
  [ -f runs_lm_sweep/lam$lam/dec_revisit_A_s0/stopped.json ] && echo "[$(ts) IST] lam$lam stopped at 10k" >> $L
}
export -f one ts; export L
printf "%s\n" 0 0.1 1 10 | xargs -P 3 -I{} bash -c 'one {}'
n=$(ls runs_lm_sweep/lam*/dec_revisit_A_s0/stopped.json 2>/dev/null | wc -l)
echo "[$(ts) IST] sweep runs at 10k: $n/4" >> $L
.venv/bin/python -m pilot.lm_sweep runs_lm_sweep --out results/lm_sweep.json >> logs/lm_sweep_eval.log 2>&1 \
  && echo "[$(ts) IST] LM_SWEEP_DONE" >> $L || echo "[$(ts) IST] LM_SWEEP_EVAL_FAILED" >> $L
