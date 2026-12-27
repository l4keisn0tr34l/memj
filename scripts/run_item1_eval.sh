#!/usr/bin/env bash
# Item 1 zero-training evaluation pass (launch ONLY after Bh s2 and E s2 finish!).
# Never modifies checkpoints or launches training. Keeps logs/PAUSE_GRID intact.
#
# Usage:
#   bash scripts/run_item1_eval.sh --dry-run
#   bash scripts/run_item1_eval.sh
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${PY:-/home/aarnav/attjep/.venv/bin/python}"
RUNS_ROOT="${RUNS_ROOT:-runs_mm}"
DATA_ROOT="${DATA_ROOT:-data_mm/9x9}"
OUT_DIR="${OUT_DIR:-results/mm_item1}"
VAL_SPLIT_JSON="${VAL_SPLIT_JSON:-configs/mm_val_tune_verdict_split.json}"

if [ "${1:-}" = "--dry-run" ]; then
  echo "=== DRY RUN: scripts/run_item1_eval.sh ==="
  for v in Bh E; do
    for s in 0 1 2; do
      p="${RUNS_ROOT}/mm_${v}_s${s}/ckpt_final.pt"
      echo "  - $p: $([ -f "$p" ] && echo PRESENT || echo MISSING)"
    done
  done
  echo "  - $VAL_SPLIT_JSON: $([ -f "$VAL_SPLIT_JSON" ] && echo PRESENT || echo 'WILL AUTO-GENERATE')"
  echo "Would run: $PY -m pilot_mm.item1_eval --seeds 0 1 2 --runs_root $RUNS_ROOT --data_root $DATA_ROOT --val_split_json $VAL_SPLIT_JSON --dev cuda --out_dir $OUT_DIR"
  exit 0
fi

for v in Bh E; do
  for s in 0 1 2; do
    if [ ! -f "${RUNS_ROOT}/mm_${v}_s${s}/ckpt_final.pt" ]; then
      echo "ERROR: ${RUNS_ROOT}/mm_${v}_s${s}/ckpt_final.pt missing — wait until E/Bh seeds 0-2 finish!" >&2
      exit 1
    fi
  done
done

mkdir -p logs "$OUT_DIR"
touch logs/PAUSE_GRID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO_DIR"
$PY -m pilot_mm.item1_eval \
  --seeds 0 1 2 \
  --runs_root "$RUNS_ROOT" \
  --data_root "$DATA_ROOT" \
  --val_split_json "$VAL_SPLIT_JSON" \
  --dev cuda \
  --out_dir "$OUT_DIR" 2>&1 | tee logs/mm_item1_eval.log
