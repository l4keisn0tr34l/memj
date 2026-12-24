#!/usr/bin/env bash
# Re-evaluate retrieval runs (revisit) to add joint coverage and redundancy (user, 25 Dec). Same checkpoints, same
# seeds; writes result_cov.json (E-real: result_ereal_cov.json) and never touches result.json. Waits for the
# supervised (Bs) runs to finish because the GPU has no free memory while they train.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
while ! grep -q BSUP_DONE logs/followup_chain4.log; do sleep 30; done
echo "[$(ts) IST] start"
R="runs/dec_revisit_B_s0 runs/dec_revisit_B_s1 runs/dec_revisit_B_s2 runs/dec_revisit_D_s0 runs/dec_revisit_D_s1 runs/dec_revisit_D_s2
   runs/dec_revisit_E_s0 runs/dec_revisit_E_s1 runs/dec_revisit_E_s2 runs_followup/dec_revisit_Bc_s0 runs_followup/dec_revisit_Bc_s1
   runs_followup/dec_revisit_Bc_s2 runs_followup/dec_revisit_Bs_s0 runs_followup/dec_revisit_Bs_s1 runs_followup/dec_revisit_Bs_s2"
for r in $R; do
  [ -f $r/result_cov.json ] || .venv/bin/python -m pilot.evaluate $r --out_name result_cov.json || echo "FAILED $r"
done
for s in 0 1 2; do
  r=runs/dec_revisit_E_s$s
  [ -f $r/result_ereal_cov.json ] || .venv/bin/python -m pilot.evaluate $r --real_only --out_name result_ereal_cov.json || echo "FAILED $r ereal"
done
echo "[$(ts) IST] REEVAL_COV_DONE"
