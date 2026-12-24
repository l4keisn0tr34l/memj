#!/usr/bin/env bash
# Re-evaluate retrieval runs (revisit) to add joint coverage and redundancy (user, 25 Dec). Same checkpoints, same
# seeds; writes result_cov.json (E-real: result_ereal_cov.json) and never touches result.json. VRAM-capped at 15%
# (about 1.2 GB) so it can only fail itself, never squeeze the training runs. The supervised (Bs) runs are done last,
# once they have finished.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
export PILOT_EVAL_MEM_FRAC=0.15
echo "[$(ts) IST] start"
ev() { [ -f $1/$2 ] || .venv/bin/python -m pilot.evaluate $1 --out_name $2 ${3:-} || echo "FAILED $1 $2"; }
for r in runs/dec_revisit_{B,D,E}_s{0,1,2} runs_followup/dec_revisit_Bc_s{0,1,2}; do ev $r result_cov.json; done
for s in 0 1 2; do ev runs/dec_revisit_E_s$s result_ereal_cov.json --real_only; done
echo "[$(ts) IST] existing runs done; waiting for the supervised runs"
while ! grep -q BSUP_DONE logs/followup_chain4.log; do sleep 30; done
for s in 0 1 2; do ev runs_followup/dec_revisit_Bs_s$s result_cov.json; done
echo "[$(ts) IST] REEVAL_COV_DONE"
