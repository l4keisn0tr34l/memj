#!/usr/bin/env bash
# Follow-up chain v4 (user, 25 Dec ~01:00 IST, schedule (a)):
#   B-content (finish + retry) -> B-nopose-supervised (Bs) x3 -> B-soft2hard (Bh) x3 one at a time
#   || B-util (Bu) x3 one at a time in a second lane, after the user approves tau_min / warm-up (logs/bu_approved.txt).
#   Then STOP: B-ctx (if it qualifies), B-best and the Memory Maze timing test start after review; long history after MM.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { TZ=Asia/Kolkata date +%H:%M:%S; }
echo "[$(ts) IST] waiting for B-content runqueue"
while pgrep -f "study bcontent" >/dev/null; do sleep 30; done
.venv/bin/python -m pilot.runqueue --study bcontent --steps 15000 --parallel 2 --out runs_followup >> logs/followup_bcontent.log 2>&1
echo "[$(ts) IST] BCONTENT_FINAL $(ls runs_followup/dec_*_Bc_s*/result.json 2>/dev/null | wc -l)/6"
while [ ! -s logs/bs_design.txt ]; do sleep 30; done
D=$(cat logs/bs_design.txt)
echo "[$(ts) IST] Bs design: $D"
for pass in 1 2; do
  PILOT_BS_DESIGN=$D .venv/bin/python -m pilot.runqueue --study bsup --steps 15000 --parallel 3 --out runs_followup >> logs/followup_bsup.log 2>&1
done
echo "[$(ts) IST] BSUP_DONE $(ls runs_followup/dec_revisit_Bs_s*/result.json 2>/dev/null | wc -l)/3"
lane_bh() {
  for pass in 1 2; do
    .venv/bin/python -m pilot.runqueue --study fixes_bh --steps 15000 --parallel 1 --out runs_followup >> logs/followup_fixes_bh.log 2>&1
  done
  echo "[$(ts) IST] BH_DONE $(ls runs_followup/dec_revisit_Bh_s*/result.json 2>/dev/null | wc -l)/3"
}
lane_bu() {
  while [ ! -f logs/bu_approved.txt ]; do sleep 30; done
  echo "[$(ts) IST] Bu approved: $(cat logs/bu_approved.txt)"
  for pass in 1 2; do
    .venv/bin/python -m pilot.runqueue --study fixes_bu --steps 15000 --parallel 1 --out runs_followup >> logs/followup_fixes_bu.log 2>&1
  done
  echo "[$(ts) IST] BU_DONE $(ls runs_followup/dec_revisit_Bu_s*/result.json 2>/dev/null | wc -l)/3"
}
lane_bh & lane_bu & wait
echo "[$(ts) IST] FIXES_DONE $(ls runs_followup/dec_revisit_B[uh]_s*/result.json 2>/dev/null | wc -l)/6"
