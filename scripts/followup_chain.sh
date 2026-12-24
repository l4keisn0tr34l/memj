#!/usr/bin/env bash
# Follow-up chain: wait for B-content training and the long-history data, then train the long-history
# runs (A, B, C, D x 3 seeds, 41x41 map, 1000-step prefix, 25 age buckets), one at a time (C needs ~5.8 GB).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] waiting for B-content runqueue and data_long"
while pgrep -f "study bcontent" >/dev/null || [ ! -f data_long/stats.json ]; do sleep 60; done
echo "[$(ts)] B-content queue finished; data ready"
# one more pass for any failed B-content run (finished runs are skipped)
.venv/bin/python -m pilot.runqueue --study bcontent --steps 15000 --parallel 2 --out runs_followup >> logs/followup_bcontent.log 2>&1
for pass in 1 2; do
  PILOT_N=41 PILOT_PREFIX=1000 PILOT_N_AGE=25 .venv/bin/python -m pilot.runqueue --study long --steps 15000 \
    --parallel 1 --out runs_long --data data_long --logs logs/runs_long >> logs/followup_long.log 2>&1
  echo "[$(ts)] long pass $pass exit $?"
done
echo "[$(ts)] FOLLOWUP_DONE runs_long: $(ls runs_long/*/result.json 2>/dev/null | wc -l)/12, runs_followup: $(ls runs_followup/*/result.json 2>/dev/null | wc -l)/6"
