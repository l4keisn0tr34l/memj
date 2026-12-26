#!/usr/bin/env bash
# Runs right after Seed-0 pass (A, B, D, Bc, Bh, E, C, G) finishes, BEFORE Seeds 1-2:
#   1. Train + test_eval mm_Geom_s0 (causal pose+FOV greedy frustum cover; normal + real-only free-run).
#   2. Official Memory Maze offline MapProbe (4x1024 LN+SiLU, [h_t, z_t]+pose, plateau on 500 val trajs,
#      eval steps 500-1000 all/seen/unseen) across all 9 Seed-0 checkpoints.
#   3. Regenerate mm_test_table.md, mm_probe_table.md, and refresh reports/.
set -euo pipefail
cd /home/aarnav/attjep
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")

mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe

# 1. Geom seed 0 (skip if already done)
if [ ! -f runs_mm/mm_Geom_s0/train_done.json ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] start mm_Geom_s0" | tee -a logs/mm_seed0_post.log
  $PY -m pilot_mm.train --variant Geom --seed 0 --steps 50000 --lm 0 --out runs_mm >> logs/runs_mm/mm_Geom_s0.log 2>&1
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] done mm_Geom_s0" | tee -a logs/mm_seed0_post.log
fi
if [ ! -f results/mm_test/mm_Geom_s0.json ]; then
  $PY -m pilot_mm.test_eval runs_mm/mm_Geom_s0 --judge "$JUDGE" --out results/mm_test >> logs/runs_mm/mm_Geom_s0.post.log 2>&1
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] post mm_Geom_s0 ok" | tee -a logs/mm_seed0_post.log
fi

# 2. Official MapProbe on all 9 Seed-0 checkpoints
for v in A B D Geom Bc Bh E C G; do
  r="runs_mm/mm_${v}_s0"
  out="results/mm_mapprobe/mm_${v}_s0.json"
  if [ -f "$r/ckpt_final.pt" ] && [ ! -f "$out" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] mapprobe mm_${v}_s0" | tee -a logs/mm_seed0_post.log
    $PY -m pilot_mm.probes mapprobe "$r" --out "$out" >> "logs/runs_mm/mm_${v}_s0.mapprobe.log" 2>&1
  fi
done

# 3. Tables & reports
$PY scripts/mm_test_table.py > /dev/null
$PY scripts/mm_probe_table.py > /dev/null
bash scripts/refresh_reports.sh
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] SEED0_POST_DONE" | tee -a logs/mm_seed0_post.log
