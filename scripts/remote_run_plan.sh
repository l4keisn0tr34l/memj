#!/usr/bin/env bash
# Remote two-GPU execution plan (Arsh's GPU-A 80 GB + GPU-B 48 GB).
#
# Stages (pass as $1):
#   gpu_a                 -> GPU-A (80 GB): finish any unfinished E/Bh seeds 1-2 at L=4 (idempotent),
#                            then run Item 1 zero-training eval pass on disjoint TUNE/VERDICT/TEST split.
#   gpu_b_screen_s0       -> GPU-B (48 GB): precompute Geom frustums, train Bh s0 at L=32 (nR=2) for
#                            lam=0 and lam=0.01, select lambda strictly on Bh VERDICT FR balanced accuracy
#                            using the locked max(0.5 pp, 2*SD) + no-collapse + cos_margin rule, train +
#                            eval Seed 0 of all 6 variants (A, E, Bh, C, D, Geom) at that lambda, then STOP.
#   gpu_b_bh_nr8_ablation -> GPU-B (48 GB): separate, pre-registered Bh-only --rollout_len 32 --rollout_starts 8
#                            ablation at the selected Step 1 lambda.
#   gpu_b_seeds_1_2       -> GPU-B (48 GB): gated stage (requires APPROVE_SEEDS_1_2=1 after Seed-0 review)
#                            to train + eval Seeds 1-2 of all 6 variants at the locked Step 1 lambda.
#
# Usage:
#   bash scripts/remote_run_plan.sh gpu_a
#   bash scripts/remote_run_plan.sh gpu_b_screen_s0
#   bash scripts/remote_run_plan.sh gpu_b_bh_nr8_ablation
#   APPROVE_SEEDS_1_2=1 bash scripts/remote_run_plan.sh gpu_b_seeds_1_2
set -euo pipefail

# ==================== PLACEHOLDERS (FILL BEFORE RUNNING) ====================
REMOTE_WORKDIR="${REMOTE_WORKDIR:-<PLACEHOLDER_WORKDIR_e.g._/workspace/attjep>}"
REMOTE_DATA_DIR="${REMOTE_DATA_DIR:-<PLACEHOLDER_DATA_DIR_e.g._/scratch/data_mm/9x9>}"
REMOTE_RUNS_DIR="${REMOTE_RUNS_DIR:-<PLACEHOLDER_RUNS_DIR_e.g._/scratch/runs_mm>}"
GPU_A_80GB_ID="${GPU_A_80GB_ID:-<PLACEHOLDER_GPU_A_80GB_ID_e.g._0>}"
GPU_B_48GB_ID="${GPU_B_48GB_ID:-<PLACEHOLDER_GPU_B_48GB_ID_e.g._1>}"
WORKERS="${WORKERS:-8}"
# Optional: override Bh s0-s2 VERDICT FR bal SD (in pp) if running gpu_b_screen_s0 before gpu_a finishes Item 1
BH_VAL_BAL_SD_PP="${BH_VAL_BAL_SD_PP:-}"
# Judge: always the plateau judge (47k steps), passed explicitly to every evaluation (no cwd-relative fallback)
JUDGE_PATH="${JUDGE_PATH:-${REMOTE_RUNS_DIR}/judge_plateau/judge.pt}"
# ============================================================================

STAGE="${1:-}"
if [ -z "$STAGE" ]; then
  echo "Usage: bash scripts/remote_run_plan.sh {gpu_a|gpu_b_screen_s0|gpu_b_bh_nr8_ablation|gpu_b_seeds_1_2}" >&2
  exit 1
fi

for var in REMOTE_WORKDIR REMOTE_DATA_DIR REMOTE_RUNS_DIR GPU_A_80GB_ID GPU_B_48GB_ID; do
  val="${!var}"
  if [[ "$val" == *"<PLACEHOLDER"* ]]; then
    echo "ERROR: $var is still a placeholder ($val). Set it before running." >&2
    exit 1
  fi
done

cd "$REMOTE_WORKDIR"
PY="$REMOTE_WORKDIR/.venv/bin/python"
SPLIT_JSON="configs/mm_val_tune_verdict_split.json"
export MM_DATA="$REMOTE_DATA_DIR"
export PYTHONPATH="$REMOTE_WORKDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

_train_if_needed() {
  local variant="$1" seed="$2" lm="$3" out_dir="$4" rlen="$5" rstarts="$6"
  local tag="mm_${variant}_s${seed}"
  if [ -f "${out_dir}/${tag}/train_done.json" ]; then
    echo "[SKIP train] ${out_dir}/${tag} already has train_done.json"
    return 0
  fi
  echo "[TRAIN] ${out_dir}/${tag} (variant=${variant} seed=${seed} lm=${lm} L=${rlen} nR=${rstarts})"
  "$PY" -m pilot_mm.train \
    --variant "$variant" \
    --seed "$seed" \
    --steps 50000 \
    --lm "$lm" \
    --out "$out_dir" \
    --workers "$WORKERS" \
    --rollout_len "$rlen" \
    --rollout_starts "$rstarts" \
    --window_dropout 0.0
}

_val_verdict_if_needed() {
  local run_dir="$1" out_dir="$2" tag="$3"
  if [ -f "${out_dir}/${tag}.json" ]; then
    echo "[SKIP val_verdict] ${out_dir}/${tag}.json exists"
    return 0
  fi
  "$PY" -m pilot_mm.val_eval "$run_dir" \
    --judge "$JUDGE_PATH" \
    --out "$out_dir" \
    --tag "$tag" \
    --data_root "$REMOTE_DATA_DIR" \
    --val_split_json "$SPLIT_JSON" \
    --subset verdict
}

_test_eval_if_needed() {
  local run_dir="$1" out_dir="$2"
  local name
  name="$(basename "$run_dir")"
  if [ -f "${out_dir}/${name}.json" ]; then
    echo "[SKIP test_eval] ${out_dir}/${name}.json exists"
    return 0
  fi
  "$PY" -m pilot_mm.test_eval "$run_dir" --judge "$JUDGE_PATH" --out "$out_dir"
}

case "$STAGE" in
  gpu_a)
    export CUDA_VISIBLE_DEVICES="$GPU_A_80GB_ID"
    echo "=== GPU-A ($GPU_A_80GB_ID): Finish any unfinished E/Bh seeds 1-2 (L=4, lam=0), then Item 1 eval ==="
    for pair in "E 1" "Bh 1" "E 2" "Bh 2"; do
      read -r v s <<< "$pair"
      _train_if_needed "$v" "$s" "0" "$REMOTE_RUNS_DIR" 4 16
      _test_eval_if_needed "${REMOTE_RUNS_DIR}/mm_${v}_s${s}" "results/mm_test"
    done
    echo "=== GPU-A: Item 1 zero-training eval pass (disjoint TUNE=100 / VERDICT=400 / TEST=1000) ==="
    "$PY" -m pilot_mm.item1_eval \
      --seeds 0 1 2 \
      --runs_root "$REMOTE_RUNS_DIR" \
      --data_root "$REMOTE_DATA_DIR" \
      --judge "$JUDGE_PATH" \
      --val_split_json "$SPLIT_JSON" \
      --dev cuda \
      --out_dir results/mm_item1 2>&1 | tee logs/remote_gpu_a_item1.log
    echo "=== GPU-A COMPLETE ==="
    ;;

  gpu_b_screen_s0)
    export CUDA_VISIBLE_DEVICES="$GPU_B_48GB_ID"
    echo "=== GPU-B ($GPU_B_48GB_ID): Step 1 Setup — Geom frustum cache (~4.9 min CPU, 116 MB) ==="
    if [ ! -f "${REMOTE_DATA_DIR}/geom_frustums_train.npz" ]; then
      "$PY" -m pilot_mm.geom --frustums_only --splits train
    else
      echo "[SKIP] ${REMOTE_DATA_DIR}/geom_frustums_train.npz already exists"
    fi

    echo "=== GPU-B: Train & VERDICT-eval Bh s0 at L=32, nR=2 for lam=0 and lam=0.01 ==="
    RUNS_L32_0="${REMOTE_RUNS_DIR}_l32_lam0"
    RUNS_L32_1="${REMOTE_RUNS_DIR}_l32_lam001"
    VAL_L32="results/mm_val_l32"
    _train_if_needed "Bh" 0 "0"    "$RUNS_L32_0" 32 2
    _train_if_needed "Bh" 0 "0.01" "$RUNS_L32_1" 32 2
    _val_verdict_if_needed "${RUNS_L32_0}/mm_Bh_s0" "$VAL_L32" "mm_Bh_s0_l32_lam0_verdict"
    _val_verdict_if_needed "${RUNS_L32_1}/mm_Bh_s0" "$VAL_L32" "mm_Bh_s0_l32_lam0.01_verdict"

    echo "=== GPU-B: Locked lambda selection on Bh VERDICT FR balanced accuracy ==="
    DEC_JSON="${VAL_L32}/step1_lambda_decision.json"
    SD_ARGS=()
    if [ -n "$BH_VAL_BAL_SD_PP" ]; then
      SD_ARGS=(--bh_val_bal_sd_pp "$BH_VAL_BAL_SD_PP")
    elif [ -f "results/mm_item1/mm_item1_results.json" ]; then
      SD_ARGS=(--item1_json "results/mm_item1/mm_item1_results.json")
    else
      echo "PAUSED: Bh s0 (lam=0 and lam=0.01) trainings & VERDICT evals are DONE, but" >&2
      echo "results/mm_item1/mm_item1_results.json (needed for Bh s0-s2 VERDICT SD in 2*SD rule)" >&2
      echo "is not ready yet. Wait for gpu_a to finish Item 1 (or pass BH_VAL_BAL_SD_PP=<val>) and re-run gpu_b_screen_s0." >&2
      exit 2
    fi

    SEL_OUT="$("$PY" scripts/mm_select_step1_lambda.py \
      --val0 "${VAL_L32}/mm_Bh_s0_l32_lam0_verdict.json" \
      --val1 "${VAL_L32}/mm_Bh_s0_l32_lam0.01_verdict.json" \
      "${SD_ARGS[@]}" \
      --out "$DEC_JSON")"
    echo "$SEL_OUT"
    BEST_LM="$(echo "$SEL_OUT" | grep '^SELECTED_LAMBDA=' | tail -n1 | cut -d= -f2)"
    if [ "$BEST_LM" != "0" ] && [ "$BEST_LM" != "0.01" ]; then
      echo "ERROR: unexpected SELECTED_LAMBDA=$BEST_LM" >&2
      exit 1
    fi

    if [ "$BEST_LM" = "0.01" ]; then
      RUNS_STEP1="$RUNS_L32_1"
      TEST_STEP1="results/mm_test_l32_lam001"
    else
      RUNS_STEP1="$RUNS_L32_0"
      TEST_STEP1="results/mm_test_l32_lam0"
    fi

    echo "=== GPU-B: Seed-0 screening of all 6 variants at L=32, nR=2, lam=${BEST_LM} ==="
    # Note on evaluation modes (built into pilot_mm/val_eval.py & pilot_mm/test_eval.py via REAL_ONLY_RUNS):
    #   E, Bh, Geom -> automatically evaluated in BOTH normal freerun AND freerun_real_only (real-only picks < t0);
    #                  E-real is the E checkpoint evaluated with real_only=True (not a separate trained model).
    #   A, C, D     -> evaluated in normal freerun (A has no memory, C uses full history, D oracle is real pre-t0).
    # Reuse the Bh s0 checkpoint & VERDICT eval already produced during the lambda screen above (no retraining),
    # then run test_eval on it so Bh s0 gets the exact same VERDICT + TEST evaluation as the other 5 variants.
    if [ ! -f "${RUNS_STEP1}/mm_Bh_s0/train_done.json" ] || [ ! -f "${VAL_L32}/mm_Bh_s0_l32_lam${BEST_LM}_verdict.json" ]; then
      echo "ERROR: Expected Bh s0 at lam=${BEST_LM} from lambda screen to exist before reuse!" >&2
      exit 1
    fi
    echo "[REUSE Bh s0] Reusing ${RUNS_STEP1}/mm_Bh_s0 (train + VERDICT done during lambda screen); running TEST eval."
    _test_eval_if_needed "${RUNS_STEP1}/mm_Bh_s0" "$TEST_STEP1"

    for v in A E C D Geom; do
      _train_if_needed "$v" 0 "$BEST_LM" "$RUNS_STEP1" 32 2
      _val_verdict_if_needed "${RUNS_STEP1}/mm_${v}_s0" "$VAL_L32" "mm_${v}_s0_l32_lam${BEST_LM}_verdict"
      _test_eval_if_needed "${RUNS_STEP1}/mm_${v}_s0" "$TEST_STEP1"
    done

    # Render Step-1 test table (matching seed-0 format: E normal + E-real, Bh normal + real-only, Geom, A, C, D)
    "$PY" scripts/mm_test_table.py --test_dir "$TEST_STEP1" --out "${TEST_STEP1}_table.md" --no_picker_diag

    echo "========================================================================="
    echo "GPU-B SEED-0 SCREENING COMPLETE (lam=${BEST_LM}, L=32, nR=2, 6 variants)."
    echo "Summary table written to: ${TEST_STEP1}_table.md"
    echo "STOPPING FOR USER REVIEW — Seeds 1-2 will NOT launch automatically."
    echo "After review, launch Seeds 1-2 with:"
    echo "  APPROVE_SEEDS_1_2=1 bash scripts/remote_run_plan.sh gpu_b_seeds_1_2"
    echo "========================================================================="
    ;;

  gpu_b_bh_nr8_ablation)
    export CUDA_VISIBLE_DEVICES="$GPU_B_48GB_ID"
    DEC_JSON="results/mm_val_l32/step1_lambda_decision.json"
    if [ ! -f "$DEC_JSON" ]; then
      echo "ERROR: $DEC_JSON missing — run gpu_b_screen_s0 first so lambda is locked." >&2
      exit 1
    fi
    BEST_LM="$("$PY" -c "import json; print(json.load(open('$DEC_JSON'))['selected_lambda_str'])")"
    RUNS_ABL="${REMOTE_RUNS_DIR}_l32_nr8_lam${BEST_LM}"
    echo "=== GPU-B: Pre-registered Bh-only ablation (L=32, nR=8, lam=${BEST_LM}, seed 0) ==="
    _train_if_needed "Bh" 0 "$BEST_LM" "$RUNS_ABL" 32 8
    _val_verdict_if_needed "${RUNS_ABL}/mm_Bh_s0" "results/mm_val_l32_nr8" "mm_Bh_s0_l32_nr8_lam${BEST_LM}_verdict"
    _test_eval_if_needed "${RUNS_ABL}/mm_Bh_s0" "results/mm_test_l32_nr8"
    echo "=== GPU-B Bh nR=8 ABLATION COMPLETE ==="
    ;;

  gpu_b_seeds_1_2)
    if [ "${APPROVE_SEEDS_1_2:-0}" != "1" ]; then
      echo "BLOCKED: Seeds 1-2 require explicit user approval after Seed-0 screening review." >&2
      echo "Re-run with: APPROVE_SEEDS_1_2=1 bash scripts/remote_run_plan.sh gpu_b_seeds_1_2" >&2
      exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$GPU_B_48GB_ID"
    DEC_JSON="results/mm_val_l32/step1_lambda_decision.json"
    if [ ! -f "$DEC_JSON" ]; then
      echo "ERROR: $DEC_JSON missing — run gpu_b_screen_s0 first." >&2
      exit 1
    fi
    BEST_LM="$("$PY" -c "import json; print(json.load(open('$DEC_JSON'))['selected_lambda_str'])")"
    if [ "$BEST_LM" = "0.01" ]; then
      RUNS_STEP1="${REMOTE_RUNS_DIR}_l32_lam001"
      TEST_STEP1="results/mm_test_l32_lam001"
    else
      RUNS_STEP1="${REMOTE_RUNS_DIR}_l32_lam0"
      TEST_STEP1="results/mm_test_l32_lam0"
    fi
    echo "=== GPU-B: Approved Seeds 1-2 of all 6 variants at L=32, nR=2, lam=${BEST_LM} ==="
    for s in 1 2; do
      for v in A E Bh C D Geom; do
        _train_if_needed "$v" "$s" "$BEST_LM" "$RUNS_STEP1" 32 2
        _val_verdict_if_needed "${RUNS_STEP1}/mm_${v}_s${s}" "results/mm_val_l32" "mm_${v}_s${s}_l32_lam${BEST_LM}_verdict"
        _test_eval_if_needed "${RUNS_STEP1}/mm_${v}_s${s}" "$TEST_STEP1"
      done
    done
    "$PY" scripts/mm_test_table.py --test_dir "$TEST_STEP1" --out "${TEST_STEP1}_table.md" --no_picker_diag
    echo "=== GPU-B SEEDS 1-2 COMPLETE (table: ${TEST_STEP1}_table.md) ==="
    ;;

  *)
    echo "ERROR: unknown stage '$STAGE'" >&2
    exit 1
    ;;
esac
