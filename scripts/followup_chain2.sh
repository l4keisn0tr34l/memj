#!/usr/bin/env bash
# Follow-up chain v2 (user, 25 Dec 00:xx IST: schedule (a)):
#   B-content (finish + retry pass) -> B-nopose-supervised (Bs) x 3 seeds, revisit, 3 in parallel -> long history.
# Bs waits for logs/bs_design.txt (the scorer design chosen from the frozen-checkpoint study).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
echo "[$(ts) IST] waiting for B-content runqueue"
while pgrep -f "study bcontent" >/dev/null; do sleep 30; done
echo "[$(ts) IST] B-content queue finished"
.venv/bin/python -m pilot.runqueue --study bcontent --steps 15000 --parallel 2 --out runs_followup >> logs/followup_bcontent.log 2>&1
echo "[$(ts) IST] BCONTENT_FINAL $(ls runs_followup/dec_*_Bc_s*/result.json 2>/dev/null | wc -l)/6"
while [ ! -s logs/bs_design.txt ]; do sleep 30; done
D=$(cat logs/bs_design.txt)
echo "[$(ts) IST] Bs design: $D"
for pass in 1 2; do
  PILOT_BS_DESIGN=$D .venv/bin/python -m pilot.runqueue --study bsup --steps 15000 --parallel 3 --out runs_followup >> logs/followup_bsup.log 2>&1
  echo "[$(ts) IST] bsup pass $pass exit $?"
done
echo "[$(ts) IST] BSUP_DONE $(ls runs_followup/dec_revisit_Bs_s*/result.json 2>/dev/null | wc -l)/3"
for pass in 1 2; do
  PILOT_N=41 PILOT_PREFIX=1000 PILOT_N_AGE=25 .venv/bin/python -m pilot.runqueue --study long --steps 15000 \
    --parallel 1 --out runs_long --data data_long --logs logs/runs_long >> logs/followup_long.log 2>&1
  echo "[$(ts) IST] long pass $pass exit $?"
done
echo "[$(ts) IST] FOLLOWUP_DONE runs_long: $(ls runs_long/*/result.json 2>/dev/null | wc -l)/12"
