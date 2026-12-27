#!/usr/bin/env bash
# Labelled lambda = 0.01 Seed-0 experiment (approved 26 Dec 2026):
#   Queued AFTER scripts/mm_seed0_post.sh (Geom s0 + Seed-0 official MapProbes) and BEFORE Seeds 1-2.
#   1. Train A, B, Bh (default VARIANTS="A B Bh"; Bc dropped 27 Dec) Seed 0 at --lm 0.01 into runs_mm_lam001/.
#      - A s0 seamlessly resumes from step 10,000 by copying runs_mm_sweep/lam0.01/mm_A_s0 (leaves sweep untouched).
#   2. Evaluate BOTH lambda = 0 (runs_mm/) and lambda = 0.01 (runs_mm_lam001/) strictly on the 500 VALIDATION
#      trajectories (pilot_mm.val_eval + scripts/mm_picker_tf_vs_fr.py --split val) for the validation-only decision.
#   3. Run official TEST evaluation (pilot_mm.test_eval -> results/mm_test_lam001/) and test picker diagnostics
#      (scripts/mm_picker_probs.py + scripts/mm_picker_tf_vs_fr.py -> results/mm_picker_diag_lam001/) so test results
#      for BOTH lambda = 0 and lambda = 0.01 are reported side by side.
#   4. Build results/mm_lam001_comparison.md and results/mm_lam001_decision.json.
set -euo pipefail
cd /home/aarnav/attjep
mkdir -p logs
touch logs/PAUSE_GRID
trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH=/home/aarnav/attjep
JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")

VARIANTS="${VARIANTS:-A B Bh}"
mkdir -p logs/runs_mm_lam001 runs_mm_lam001 results/mm_val results/mm_test_lam001 \
         results/mm_picker_diag_val results/mm_picker_diag_lam001 \
         figures/mm_picker_diag_val figures/mm_picker_diag_lam001

# 1a. Seed A s0 at lambda = 0.01 from the existing 10k sweep checkpoint (same 50k schedule & frozen manifest)
if [ ! -d runs_mm_lam001/mm_A_s0 ] && [ -f runs_mm_sweep/lam0.01/mm_A_s0/ckpt_latest.pt ]; then
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] copying 10k checkpoint runs_mm_sweep/lam0.01/mm_A_s0 -> runs_mm_lam001/mm_A_s0" | tee -a logs/mm_lam001_post.log
  cp -a runs_mm_sweep/lam0.01/mm_A_s0 runs_mm_lam001/mm_A_s0
  rm -f runs_mm_lam001/mm_A_s0/stopped.json
fi

# 1b. Train each requested variant at lambda = 0.01, seed 0, 50k steps
for v in $VARIANTS; do
  [ -f logs/OVERNIGHT_HALT ] && echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] HALT: logs/OVERNIGHT_HALT present" && exit 1
  r="runs_mm_lam001/mm_${v}_s0"
  if [ ! -f "$r/train_done.json" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] start mm_${v}_s0 (lam=0.01)" | tee -a logs/mm_lam001_post.log
    $PY -m pilot_mm.train --variant "$v" --seed 0 --steps 50000 --lm 0.01 --out runs_mm_lam001 >> "logs/runs_mm_lam001/mm_${v}_s0.log" 2>&1
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] done mm_${v}_s0 (lam=0.01)" | tee -a logs/mm_lam001_post.log
  fi
done

# 2. Validation-only evaluation (500 val trajs) for BOTH lambda = 0 and lambda = 0.01
for v in $VARIANTS; do
  [ -f logs/OVERNIGHT_HALT ] && exit 1
  if [ -f "runs_mm/mm_${v}_s0/ckpt_final.pt" ] && [ ! -f "results/mm_val/mm_${v}_s0_lam0.json" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] val_eval mm_${v}_s0 (lam=0)" | tee -a logs/mm_lam001_post.log
    $PY -m pilot_mm.val_eval "runs_mm/mm_${v}_s0" --judge "$JUDGE" --out results/mm_val >> "logs/runs_mm_lam001/mm_${v}_s0_lam0.val.log" 2>&1
  fi
  if [ -f "runs_mm_lam001/mm_${v}_s0/ckpt_final.pt" ] && [ ! -f "results/mm_val/mm_${v}_s0_lam0.01.json" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] val_eval mm_${v}_s0 (lam=0.01)" | tee -a logs/mm_lam001_post.log
    $PY -m pilot_mm.val_eval "runs_mm_lam001/mm_${v}_s0" --judge "$JUDGE" --out results/mm_val >> "logs/runs_mm_lam001/mm_${v}_s0_lam001.val.log" 2>&1
  fi
done

# 3. Validation-only TF-vs-FR D-best rank diagnostic for picker variants (BOTH lambda = 0 and lambda = 0.01)
for v in $VARIANTS; do
  [ -f logs/OVERNIGHT_HALT ] && exit 1
  case "$v" in
    B|Bc|Bh)
      if [ -f "runs_mm/mm_${v}_s0/ckpt_final.pt" ] && [ ! -f "results/mm_picker_diag_val/mm_${v}_s0_lam0_tf_vs_fr.json" ]; then
        $PY scripts/mm_picker_tf_vs_fr.py "runs_mm/mm_${v}_s0" --split val --n_traj 100 --tag "mm_${v}_s0_lam0" \
            --out_json "results/mm_picker_diag_val/mm_${v}_s0_lam0_tf_vs_fr.json" \
            --fig_dir figures/mm_picker_diag_val --dev cuda >> "logs/runs_mm_lam001/mm_${v}_s0_lam0.val_rk.log" 2>&1
      fi
      if [ -f "runs_mm_lam001/mm_${v}_s0/ckpt_final.pt" ] && [ ! -f "results/mm_picker_diag_val/mm_${v}_s0_lam0.01_tf_vs_fr.json" ]; then
        $PY scripts/mm_picker_tf_vs_fr.py "runs_mm_lam001/mm_${v}_s0" --split val --n_traj 100 --tag "mm_${v}_s0_lam0.01" \
            --out_json "results/mm_picker_diag_val/mm_${v}_s0_lam0.01_tf_vs_fr.json" \
            --fig_dir figures/mm_picker_diag_val --dev cuda >> "logs/runs_mm_lam001/mm_${v}_s0_lam001.val_rk.log" 2>&1
      fi
      ;;
  esac
done

# 4. Official TEST evaluation + test picker diagnostics for lambda = 0.01 (reporting only)
for v in $VARIANTS; do
  [ -f logs/OVERNIGHT_HALT ] && exit 1
  r="runs_mm_lam001/mm_${v}_s0"
  if [ -f "$r/ckpt_final.pt" ] && [ ! -f "results/mm_test_lam001/mm_${v}_s0.json" ]; then
    echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] test_eval mm_${v}_s0 (lam=0.01)" | tee -a logs/mm_lam001_post.log
    $PY -m pilot_mm.test_eval "$r" --judge "$JUDGE" --out results/mm_test_lam001 >> "logs/runs_mm_lam001/mm_${v}_s0.post.log" 2>&1
  fi
  case "$v" in
    B|Bc|Bh)
      if [ -f "$r/ckpt_final.pt" ] && [ ! -f "results/mm_picker_diag_lam001/mm_${v}_s0_lam001.json" ]; then
        $PY scripts/mm_picker_probs.py "$r" --split eval --tag "mm_${v}_s0_lam001" \
            --out_json "results/mm_picker_diag_lam001/mm_${v}_s0_lam001.json" \
            --fig_dir figures/mm_picker_diag_lam001 --dev cuda >> "logs/runs_mm_lam001/mm_${v}_s0.probs.log" 2>&1
      fi
      if [ -f "$r/ckpt_final.pt" ] && [ ! -f "results/mm_picker_diag_lam001/mm_${v}_s0_lam001_tf_vs_fr.json" ]; then
        $PY scripts/mm_picker_tf_vs_fr.py "$r" --split eval --tag "mm_${v}_s0_lam001" \
            --out_json "results/mm_picker_diag_lam001/mm_${v}_s0_lam001_tf_vs_fr.json" \
            --fig_dir figures/mm_picker_diag_lam001 --dev cuda >> "logs/runs_mm_lam001/mm_${v}_s0.tf_fr.log" 2>&1
      fi
      ;;
  esac
done

# 5. Comparison table, decision JSON, and report refresh
[ -f logs/OVERNIGHT_HALT ] && exit 1
$PY scripts/mm_lam001_table.py
bash scripts/refresh_reports.sh
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] LAM001_POST_DONE" | tee -a logs/mm_lam001_post.log
