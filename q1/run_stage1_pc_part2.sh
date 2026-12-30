#!/usr/bin/env bash
set -euo pipefail

cd /home/aarnav/attjep-q1

PY=/home/aarnav/attjep/.venv/bin/python
export MM_DATA=/home/aarnav/attjep/data_mm/9x9
export PYTHONUNBUFFERED=1

REF_CKPT=/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt
JUDGE_CKPT=/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt

mkdir -p logs_q1 runs_q1 results_q1

CHAIN_LOG="logs_q1/stage1_pc_part2.log"
log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$CHAIN_LOG"
}

verify_frozen_hashes() {
  log "Verifying SHA-256 checksums of frozen scoring files against q1/README.md..."
  sha256sum -c - <<'EOF' | tee -a "$CHAIN_LOG"
da1ed4f0bb8f421544f928e9a19f607186889c72e293545f01c4d0b17323cd1e  q1/edm.py
3f61b4fd628979673d57365e669a287ed13d933cea6748ef69a570d8ab17c323  q1/sample.py
afc162bbb54f34a6b9a44dd37d73d4d0c71578f626e70d951f905d242d8ba980  q1/eval_uncertainty.py
9559c02f4f15b2c38063ae74c0f1f2f19c4d888958752e2030fdbb15b0df942f  q1/screen.py
EOF
}

w_to_tag() {
  "$PY" -c 'import sys; w=float(sys.argv[1]); print(f"{w:g}".replace(".", "p").replace("-", "m"))' "$1"
}

check_disk() {
  local est_gb="$1"
  local label="$2"
  log "Disk check before ${label} (estimated need: ${est_gb} GB; min free after run: 25.0 GiB):"
  df -h /mnt/c | tee -a "$CHAIN_LOG"
  "$PY" - "$est_gb" "$label" <<'PY'
import os, sys
est_gb = float(sys.argv[1])
label = sys.argv[2]
st = os.statvfs("/mnt/c")
free_gb = st.f_bavail * st.f_frsize / (1024 ** 3)
remain_gb = free_gb - est_gb
print(f"C: free={free_gb:.2f} GiB, est_need={est_gb:.2f} GiB, projected_remain={remain_gb:.2f} GiB", flush=True)
if remain_gb < 25.0:
    print(f"ERROR: Disk check failed before {label}: projected remaining {remain_gb:.2f} GiB < 25.0 GiB", file=sys.stderr)
    sys.exit(1)
PY
}

check_gpu_idle() {
  local label="$1"
  local min_free_mib="${2:-6200}"
  log "GPU idle check before ${label} (min free VRAM: ${min_free_mib} MiB):"
  local apps
  apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed '/^[[:space:]]*$/d' || true)"
  if [ -n "$apps" ]; then
    log "ERROR: GPU compute job(s) already active before ${label}: ${apps}"
    exit 1
  fi
  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  log "GPU compute apps: none; free VRAM: ${free_mib} MiB"
  if [ "${free_mib:-0}" -lt "$min_free_mib" ]; then
    log "ERROR: GPU free VRAM (${free_mib} MiB) < ${min_free_mib} MiB before ${label}; another GPU workload may be active."
    exit 1
  fi
}

check_finite_losses() {
  local log_jsonl="$1"
  local label="$2"
  "$PY" - "$log_jsonl" "$label" <<'PY'
import json, math, sys

path, label = sys.argv[1], sys.argv[2]
n_steps = 0
with open(path, "r") as f:
    for lineno, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if "loss" in rec:
            n_steps += 1
            for k in ("loss", "loss_rec", "loss_pred", "loss_diff", "loss_reg", "grad_norm"):
                if k in rec:
                    v = rec[k]
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        print(f"ERROR: Non-finite {k}={v} at line {lineno} (step={rec.get('step')}) in {label}", file=sys.stderr)
                        sys.exit(1)
        if "val" in rec and isinstance(rec["val"], dict):
            for k, v in rec["val"].items():
                if isinstance(v, (int, float)) and not math.isfinite(v):
                    print(f"ERROR: Non-finite val.{k}={v} at line {lineno} (step={rec.get('step')}) in {label}", file=sys.stderr)
                    sys.exit(1)
if n_steps == 0:
    print(f"ERROR: No training loss records found in {path} for {label}", file=sys.stderr)
    sys.exit(1)
print(f"Finite-loss check PASSED for {label} ({n_steps} logged train entries).", flush=True)
PY
}

run_eval_suite() {
  local variant="$1"
  local mode="$2"
  local run="$3"
  local ckpt="runs_q1/${run}/ckpt_final.pt"
  if [ ! -f "$ckpt" ]; then
    log "ERROR: Missing final checkpoint ${ckpt} for evaluation."
    exit 1
  fi

  local spec split starts out_json eval_log
  for spec in "tune:q1" "verdict:q1" "verdict:pilot"; do
    split="${spec%%:*}"
    starts="${spec##*:}"
    out_json="results_q1/${run}_${split}_${starts}.json"
    eval_log="logs_q1/eval_${run}_${split}_${starts}.log"
    if [ -s "$out_json" ]; then
      log "SKIP eval ${out_json} (already exists)"
      continue
    fi
    check_disk "0.05" "eval ${run} ${split} ${starts}"
    check_gpu_idle "eval ${run} ${split} ${starts}" 2500
    log "START eval ${run}: split=${split}, starts=${starts} -> ${out_json}"
    "$PY" -m q1.eval_uncertainty \
      --ckpt "$ckpt" \
      --variant "$variant" \
      --mode "$mode" \
      --judge "$JUDGE_CKPT" \
      --split "$split" \
      --starts "$starts" \
      --n_futures 16 \
      --n_steps 3 \
      --max_futures 160 \
      --out "$out_json" 2>&1 | tee "$eval_log"
    if [ ! -s "$out_json" ]; then
      log "ERROR: Expected eval output ${out_json} was not created."
      exit 1
    fi
    log "DONE eval ${out_json}"
  done
}

run_50k_and_eval() {
  local variant="$1"
  local mode="$2"
  local chosen_w="$3"
  local chosen_tag="$4"
  local run="q1_${variant}_${mode}_w${chosen_tag}_s0"
  local rdir="runs_q1/${run}"
  local tlog="logs_q1/train_${run}.log"
  local est_gb="0.45"
  if [ "$mode" = "det" ]; then
    est_gb="0.25"
  fi

  if [ -f "${rdir}/train_done.json" ]; then
    log "SKIP 50k training ${run} (${rdir}/train_done.json exists)"
  else
    check_disk "$est_gb" "train 50k ${run}"
    check_gpu_idle "train 50k ${run}" 6200
    log "START 50k training ${run} (variant=${variant}, mode=${mode}, w=${chosen_w})"
    "$PY" -m q1.train \
      --variant "$variant" \
      --mode "$mode" \
      --seed 0 \
      --steps 50000 \
      --w "$chosen_w" \
      --out runs_q1 2>&1 | tee -a "$tlog"
    if [ ! -f "${rdir}/train_done.json" ] || [ ! -f "${rdir}/ckpt_final.pt" ]; then
      log "ERROR: 50k training ${run} exited without train_done.json / ckpt_final.pt"
      exit 1
    fi
    log "DONE 50k training ${run}"
  fi

  check_finite_losses "${rdir}/train_log.jsonl" "train 50k ${run}" | tee -a "$CHAIN_LOG"
  run_eval_suite "$variant" "$mode" "$run"
}

# ==============================================================================
# Start Stage 1 PC Part 2 (D diff only, then STOP before Bh)
# ==============================================================================
log "=== Stage 1 PC part 2 started (PID $$) ==="
verify_frozen_hashes

DECISION_JSON="results_q1/screen_decision.json"
if [ ! -s "$DECISION_JSON" ]; then
  log "ERROR: Missing ${DECISION_JSON}; stopping part 2."
  exit 1
fi

STATUS="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status", ""))' "$DECISION_JSON")"
CHOSEN_W="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); w=d.get("chosen_w"); print("" if w is None else f"{float(w):g}")' "$DECISION_JSON")"

if [ "$STATUS" != "SELECTED" ] || [ -z "$CHOSEN_W" ]; then
  log "STOP: Weight screen did not select a w (status=${STATUS:-EMPTY}, chosen_w=${CHOSEN_W:-EMPTY})."
  exit 1
fi

CHOSEN_TAG="$(w_to_tag "$CHOSEN_W")"
log "Loaded screen decision: status=${STATUS}, chosen_w=${CHOSEN_W} (tag=${CHOSEN_TAG})."

run_50k_and_eval "D" "diff" "$CHOSEN_W" "$CHOSEN_TAG"

log "=== Stage 1 part 2 COMPLETED; STOP before Bh for user review ==="
