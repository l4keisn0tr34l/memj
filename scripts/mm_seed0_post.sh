#!/usr/bin/env bash
# Runs right after Seed-0 pass (A, B, D, Bc, Bh, E, C, G) finishes:
#   1. Backfill test_eval for mm_A_s0 and mm_B_s0 (balanced acc + retrieval metrics).
#   2. Train + test_eval mm_Geom_s0 (causal pose+FOV greedy frustum cover; normal + real-only free-run).
#   3. Official Memory Maze offline MapProbe (4x1024 LN+SiLU, [h_t, z_t]+pose, plateau on 500 val trajs,
#      eval steps 500-1000 all/seen/unseen) across all 9 Seed-0 checkpoints.
#   4. E s0 picker diagnostics (probs + TF-vs-FR empirical baseline) + Seed-0 tables & reports.
#   5. Approved Seeds 1-2 of E and Bh ONLY (λ = 0, same recipe as seed 0, exact order: E:1, Bh:1, E:2, Bh:2),
#      gated strictly on logs/mm_seed0_post.done + logs/ALLOW_MM_E_BH_SEEDS_1_2 (nothing else passes the gate;
#      NO mm_lam001_post.sh on this PC). Regenerate final 3-seed paired tables + STATUS_MORNING.md, close gate, STOP.
set -euo pipefail
cd /home/aarnav/attjep
mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_picker_diag
touch logs/PAUSE_GRID
trap 'rm -f /home/aarnav/attjep/logs/ALLOW_MM_E_BH_SEEDS_1_2; touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")

# 0. Backfill test_eval for mm_A_s0 and mm_B_s0 if missing balanced-accuracy / retrieval metrics (or B-real for B)
for v in A B; do
  [ -f logs/OVERNIGHT_HALT ] && echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] HALT: logs/OVERNIGHT_HALT present" && exit 1
  jf="results/mm_test/mm_${v}_s0.json"
  need=$($PY -c "import json, os; p='$jf'; v='$v'; d=json.load(open(p)) if os.path.exists(p) else {}; print(int((not os.path.exists(p)) or ('wall_rec_all_h1_100' not in d.get('freerun', {}).get('all', {})) or (v == 'B' and 'freerun_real_only' not in d)))")
  if [ "$need" = "1" ] && [ -f "runs_mm/mm_${v}_s0/ckpt_final.pt" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] backfill test_eval mm_${v}_s0" | tee -a logs/mm_seed0_post.log
    $PY -m pilot_mm.test_eval "runs_mm/mm_${v}_s0" --judge "$JUDGE" --out results/mm_test >> "logs/runs_mm/mm_${v}_s0.backfill.log" 2>&1
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] backfill mm_${v}_s0 ok" | tee -a logs/mm_seed0_post.log
  fi
done

# 1. Geom seed 0 (skip if already done)
[ -f logs/OVERNIGHT_HALT ] && exit 1
if [ ! -f runs_mm/mm_Geom_s0/train_done.json ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] start mm_Geom_s0" | tee -a logs/mm_seed0_post.log
  $PY -m pilot_mm.train --variant Geom --seed 0 --steps 50000 --lm 0 --out runs_mm >> logs/runs_mm/mm_Geom_s0.log 2>&1
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] done mm_Geom_s0" | tee -a logs/mm_seed0_post.log
fi
[ -f logs/OVERNIGHT_HALT ] && exit 1
if [ ! -f results/mm_test/mm_Geom_s0.json ]; then
  $PY -m pilot_mm.test_eval runs_mm/mm_Geom_s0 --judge "$JUDGE" --out results/mm_test >> logs/runs_mm/mm_Geom_s0.post.log 2>&1
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] post mm_Geom_s0 ok" | tee -a logs/mm_seed0_post.log
fi

# 2. Official MapProbe on all 9 Seed-0 checkpoints
for v in A B D Geom Bc Bh E C G; do
  [ -f logs/OVERNIGHT_HALT ] && exit 1
  r="runs_mm/mm_${v}_s0"
  out="results/mm_mapprobe/mm_${v}_s0.json"
  if [ -f "$r/ckpt_final.pt" ] && [ ! -f "$out" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] mapprobe mm_${v}_s0" | tee -a logs/mm_seed0_post.log
    $PY -m pilot_mm.probes mapprobe "$r" --out "$out" >> "logs/runs_mm/mm_${v}_s0.mapprobe.log" 2>&1
  fi
done

# 3. E actual empirical baseline diagnostics (probs + TF-vs-FR) + Seed-0 tables & reports
[ -f logs/OVERNIGHT_HALT ] && exit 1
if [ -f runs_mm/mm_E_s0/ckpt_final.pt ] && [ ! -f results/mm_picker_diag/mm_E_s0.json ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] picker_probs mm_E_s0 (empirical random baseline)" | tee -a logs/mm_seed0_post.log
  MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/home/aarnav/attjep $PY scripts/mm_picker_probs.py runs_mm/mm_E_s0 --dev cuda >> logs/runs_mm/mm_E_s0.probs.log 2>&1
fi
if [ -f runs_mm/mm_E_s0/ckpt_final.pt ] && [ ! -f results/mm_picker_diag/mm_E_s0_tf_vs_fr.json ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] picker_tf_vs_fr mm_E_s0 (actual random baseline)" | tee -a logs/mm_seed0_post.log
  MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/home/aarnav/attjep $PY scripts/mm_picker_tf_vs_fr.py runs_mm/mm_E_s0 --dev cuda >> logs/runs_mm/mm_E_s0.tf_fr.log 2>&1
fi
$PY scripts/mm_test_table.py > /dev/null
$PY scripts/mm_probe_table.py > /dev/null
bash scripts/refresh_reports.sh
if [ ! -f results/mm_test/mm_Geom_s0.json ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] ERROR: results/mm_test/mm_Geom_s0.json missing; stopping before E/Bh seeds 1-2" | tee -a logs/mm_seed0_post.log
  exit 1
fi
touch logs/mm_seed0_post.done
$PY scripts/mm_overnight_status.py --state "RUNNING" --step "seed0_post_done_starting_E_Bh_s12" --failure "" || true
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] SEED0_POST_DONE" | tee -a logs/mm_seed0_post.log

# 4. Approved Seeds 1-2 of E and Bh ONLY (λ = 0, exact order: E:1, Bh:1, E:2, Bh:2; NO lam=0.01 on this PC)
[ -f logs/OVERNIGHT_HALT ] && exit 1
if [ ! -f logs/mm_e_bh_seeds12.done ]; then
  touch logs/ALLOW_MM_E_BH_SEEDS_1_2
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] START_E_BH_SEEDS_1_2 (E:1, Bh:1, E:2, Bh:2 at λ=0; nothing else allowed)" | tee -a logs/mm_seed0_post.log logs/mm_e_bh_seeds12_queue.log
  $PY -m pilot_mm.queue \
    --jobs "E:1,Bh:1,E:2,Bh:2" \
    --max_seed 0 \
    --allow_e_bh_seeds_1_2 \
    --lm 0 \
    --steps 50000 \
    --parallel 1 \
    --out runs_mm \
    --logs logs/runs_mm \
    --post "$PY -m pilot_mm.test_eval {run} --judge $JUDGE --out results/mm_test" >> logs/mm_e_bh_seeds12_queue.log 2>&1
  rm -f logs/ALLOW_MM_E_BH_SEEDS_1_2
  touch logs/mm_e_bh_seeds12.done
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] E_BH_SEEDS_1_2_DONE" | tee -a logs/mm_seed0_post.log
fi

# 5. Final tables (with 3-seed paired E-real vs Bh mean ± std & >1 pp verdict), STATUS_MORNING.md, then STOP
$PY scripts/mm_test_table.py > /dev/null
$PY scripts/mm_probe_table.py > /dev/null
bash scripts/refresh_reports.sh
touch logs/mm_overnight.done
$PY scripts/mm_overnight_status.py --state "COMPLETED_STOPPED" --step "all_approved_runs_complete_stopped" --failure "" || true
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] ALL_APPROVED_RUNS_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID intact)" | tee -a logs/mm_seed0_post.log
