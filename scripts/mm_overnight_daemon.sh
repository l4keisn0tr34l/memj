#!/usr/bin/env bash
# Standalone overnight supervisor for the already-approved Memory Maze Seed-0 + lambda=0.01 pipeline.
# Designed to run under `nohup` independently of any chat session. NEVER makes new research decisions,
# NEVER launches seeds 1-2 (ALLOW_MM_SEEDS_1_2 gate), NEVER alters batch/model/schedule/lambda.
#
# Steps (idempotent — skips any step whose done-marker already exists):
#   1. Wait for Seed-0-only queue (mm_seed0_queue_finish.sh): E test_eval (once, no retrain), C, G.
#      (Skips A, B, D, Bc, Bh; updates STATUS_MORNING.md + commits/pushes as each E/C/G lands.)
#   2. scripts/mm_seed0_post.sh (A/B backfill, Geom s0, 9 MapProbes, E rank baseline, tables),
#      ONLY if runs_mm/mm_G_s0/post_done exists.
#   3. Full picker diagnostics (mm_picker_probs.py + mm_picker_tf_vs_fr.py, tie-aware + chance) on E s0.
#   4. VARIANTS="A B Bh" scripts/mm_lam001_post.sh, ONLY after Step 2 succeeds (logs/mm_seed0_post.done).
#   5. Final table regeneration (mm_test_table.md, mm_probe_table.md, mm_lam001_comparison.md),
#      STATUS_MORNING.md, commit & push.
#
# Health checks run every 10 minutes via scripts/mm_overnight_health.py.
# On ANY failure: stop launching new jobs (let a healthy running job finish), keep logs/PAUSE_GRID,
# write exact failure reason to STATUS_MORNING.md, commit, and exit.
#
# Usage:
#   bash scripts/mm_overnight_daemon.sh --dry-run
#   nohup bash scripts/mm_overnight_daemon.sh > logs/mm_overnight_daemon.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/aarnav/attjep
mkdir -p logs results/mm_test results/mm_mapprobe results/mm_picker_diag
touch logs/PAUSE_GRID
trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT

PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH=/home/aarnav/attjep
export GIT_TERMINAL_PROMPT=0

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

ts() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
log() { echo "[$(ts)] $*"; }

# Prevent running two copies of the supervisor at once (skip lock in --dry-run)
LOCK_FILE=/tmp/mm_overnight_daemon.lock
if [ "$DRY_RUN" = "0" ]; then
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "[$(ts)] Another mm_overnight_daemon.sh instance is already running; exiting." >&2
    exit 1
  fi
  echo $$ > logs/mm_overnight_daemon.pid
fi

# ------------------------------------------------------------------ DRY RUN
if [ "$DRY_RUN" = "1" ]; then
  echo "=== DRY RUN: scripts/mm_overnight_daemon.sh (read-only simulation against current done-markers) ==="
  echo "[Step 1] Seed-0 queue (A, B, D, Bc, Bh, E, C, G):"
  for v in A B D Bc Bh E C G; do
    td=$([ -f "runs_mm/mm_${v}_s0/train_done.json" ] && echo 1 || echo 0)
    pd=$([ -f "runs_mm/mm_${v}_s0/post_done" ] && echo 1 || echo 0)
    if [ "$td" = "1" ] && [ "$pd" = "1" ]; then
      echo "  - mm_${v}_s0: SKIP (train_done + post_done present)"
    elif [ "$td" = "1" ] && [ "$pd" = "0" ]; then
      echo "  - mm_${v}_s0: SKIP train, WOULD RUN test_eval once"
    else
      if pgrep -f "pilot_mm.train --variant ${v} --seed 0" >/dev/null 2>&1; then
        echo "  - mm_${v}_s0: ALREADY RUNNING on GPU (wait for finish, then test_eval once; no retrain)"
      else
        echo "  - mm_${v}_s0: WOULD RUN train + test_eval"
      fi
    fi
  done
  echo "[Step 2] mm_seed0_post.sh (requires runs_mm/mm_G_s0/post_done):"
  if [ -f logs/mm_seed0_post.done ]; then
    echo "  - SKIP (logs/mm_seed0_post.done exists)"
  else
    echo "  - WOULD RUN after mm_G_s0/post_done: A/B backfill + Geom s0 + 9 MapProbes + E rank + tables"
  fi
  echo "[Step 3] E s0 picker diagnostics (probs + TF-vs-FR, tie-aware + chance):"
  if [ -f results/mm_picker_diag/mm_E_s0.json ] && [ -f results/mm_picker_diag/mm_E_s0_tf_vs_fr.json ]; then
    echo "  - SKIP (both E s0 diagnostic JSONs exist)"
  else
    echo "  - WOULD RUN mm_picker_probs.py + mm_picker_tf_vs_fr.py on runs_mm/mm_E_s0"
  fi
  echo "[Step 4] mm_lam001_post.sh with VARIANTS='A B Bh' (requires Step 2 logs/mm_seed0_post.done):"
  if [ -f logs/mm_lam001_post.done ]; then
    echo "  - SKIP (logs/mm_lam001_post.done exists)"
  else
    for v in A B Bh; do
      if [ -f "runs_mm_lam001/mm_${v}_s0/train_done.json" ]; then
        echo "  - mm_${v}_s0 (λ=0.01): SKIP train (train_done present)"
      elif [ "$v" = "A" ] && [ -f runs_mm_sweep/lam0.01/mm_A_s0/ckpt_latest.pt ]; then
        echo "  - mm_A_s0 (λ=0.01): WOULD RESUME from 10k sweep checkpoint -> 50k"
      else
        echo "  - mm_${v}_s0 (λ=0.01): WOULD RUN 50k train + val_eval + test_eval + picker diag"
      fi
    done
  fi
  echo "[Step 5] Final tables + STATUS_MORNING.md + commit & push:"
  echo "  - WOULD RUN after Step 4 (never acts on λ verdict; seeds 1-2 remain gated by ALLOW_MM_SEEDS_1_2)"
  echo "=== Live Health Check Snapshot ==="
  $PY scripts/mm_overnight_health.py
  exit $?
fi

# ------------------------------------------------------------------ HELPERS
update_tables_and_status() {
  local state="$1"
  local step_lbl="$2"
  local fail_msg="${3:-}"
  touch logs/PAUSE_GRID
  $PY scripts/mm_test_table.py > /dev/null 2>&1 || true
  if ls results/mm_mapprobe/mm_*_s0.json >/dev/null 2>&1; then
    $PY scripts/mm_probe_table.py > /dev/null 2>&1 || true
  fi
  if ls results/mm_val/mm_*_s0_lam0.01.json >/dev/null 2>&1; then
    $PY scripts/mm_lam001_table.py > /dev/null 2>&1 || true
  fi
  bash scripts/refresh_reports.sh > /dev/null 2>&1 || true
  $PY scripts/mm_overnight_status.py --state "$state" --step "$step_lbl" --failure "$fail_msg" || true
}

commit_milestone() {
  local msg="$1"
  local do_push="${2:-1}"
  touch logs/PAUSE_GRID
  git add STATUS_MORNING.md results/ figures/ reports/ REPORT.md 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -m "$msg" || true
    if [ "$do_push" = "1" ]; then
      timeout 120 git push origin main || log "WARN: git push failed or timed out (committed locally)"
    fi
  fi
}

halt_on_failure() {
  local step_lbl="$1"
  local reason="$2"
  touch logs/PAUSE_GRID
  touch logs/OVERNIGHT_HALT
  log "HALT_ON_FAILURE step=${step_lbl} reason=${reason} (logs/OVERNIGHT_HALT set; running job left intact, zero new jobs will start)"
  update_tables_and_status "HALTED_ON_FAILURE" "$step_lbl" "$reason"
  commit_milestone "Overnight supervisor halt at ${step_lbl}: ${reason}" 0
  touch logs/PAUSE_GRID
  exit 1
}

check_health_or_halt() {
  local step_lbl="$1"
  touch logs/PAUSE_GRID
  local out
  if ! out=$($PY scripts/mm_overnight_health.py 2>&1); then
    local reason
    reason=$($PY -c "import json,sys; d=json.loads(sys.argv[1]); print('; '.join(d.get('failures', ['UNKNOWN'])))" "$out" 2>/dev/null || echo "$out")
    halt_on_failure "$step_lbl" "$reason"
  fi
}

is_pid_running() {
  local p="$1"
  local st
  st=$(ps -o stat= -p "$p" 2>/dev/null | tr -d ' ') || return 1
  [ -n "$st" ] && [ "${st#Z}" = "$st" ]
}

# Wait for a background child PID while running health checks + status updates every 10 min (600s)
wait_monitored() {
  local pid="$1"
  local step_lbl="$2"
  local elapsed=0
  while is_pid_running "$pid"; do
    touch logs/PAUSE_GRID
    if [ "$elapsed" -ge 600 ]; then
      check_health_or_halt "$step_lbl"
      update_tables_and_status "RUNNING" "$step_lbl" ""
      elapsed=0
    fi
    sleep 30
    elapsed=$((elapsed + 30))
  done
  wait "$pid"
  return $?
}

# Clear any stale halt marker ONLY at fresh manual startup (never clears mid-run)
rm -f logs/OVERNIGHT_HALT
log "SUPERVISOR_STARTED pid=$$ (VARIANTS='A B Bh'; ALLOW_MM_SEEDS_1_2 absent)"
check_health_or_halt "startup"
update_tables_and_status "RUNNING" "step1_seed0_queue" ""

# ------------------------------------------------------------------ STEP 1: Seed-0 Queue (E -> C -> G)
log "STEP 1: Monitoring Seed-0-only queue (E test_eval -> C -> G)"
SEEN_E=$([ -f results/mm_test/mm_E_s0.json ] && echo 1 || echo 0)
SEEN_C=$([ -f results/mm_test/mm_C_s0.json ] && echo 1 || echo 0)
SEEN_G=$([ -f results/mm_test/mm_G_s0.json ] && echo 1 || echo 0)

ELAPSED=0
while true; do
  touch logs/PAUSE_GRID

  # Milestone commits as E, C, G complete
  if [ "$SEEN_E" = "0" ] && [ -f results/mm_test/mm_E_s0.json ]; then
    SEEN_E=1
    log "MILESTONE: mm_E_s0 test_eval completed"
    update_tables_and_status "RUNNING" "step1_E_done" ""
    commit_milestone "Overnight milestone: mm_E_s0 completed (with E-real vs B/Bc/Bh verdict)" 1
  fi
  if [ "$SEEN_C" = "0" ] && [ -f results/mm_test/mm_C_s0.json ]; then
    SEEN_C=1
    log "MILESTONE: mm_C_s0 test_eval completed"
    update_tables_and_status "RUNNING" "step1_C_done" ""
    commit_milestone "Overnight milestone: mm_C_s0 completed" 1
  fi
  if [ "$SEEN_G" = "0" ] && [ -f results/mm_test/mm_G_s0.json ]; then
    SEEN_G=1
    log "MILESTONE: mm_G_s0 test_eval completed"
    update_tables_and_status "RUNNING" "step1_G_done" ""
    commit_milestone "Overnight milestone: mm_G_s0 completed (Seed-0 pass finished)" 1
  fi

  # Exit Step 1 once G s0 post_done exists AND queue has finished
  if [ -f runs_mm/mm_G_s0/post_done ] && ! pgrep -f "mm_seed0_queue_finish.sh|pilot_mm.queue" >/dev/null 2>&1; then
    break
  fi

  # If queue exited without mm_G_s0/post_done, fail cleanly!
  if ! pgrep -f "mm_seed0_queue_finish.sh|pilot_mm.queue|pilot_mm.train --variant [ECG] --seed 0" >/dev/null 2>&1; then
    if [ ! -f runs_mm/mm_G_s0/post_done ]; then
      halt_on_failure "step1_seed0_queue" "Seed-0 queue exited without runs_mm/mm_G_s0/post_done"
    fi
    break
  fi

  if [ "$ELAPSED" -ge 600 ]; then
    check_health_or_halt "step1_seed0_queue"
    update_tables_and_status "RUNNING" "step1_seed0_queue" ""
    ELAPSED=0
  fi
  sleep 30
  ELAPSED=$((ELAPSED + 30))
done

# ------------------------------------------------------------------ STEP 2: mm_seed0_post.sh
for req_v in E C G; do
  if [ ! -f "runs_mm/mm_${req_v}_s0/post_done" ]; then
    halt_on_failure "step2_seed0_post" "Refusing to run mm_seed0_post.sh: runs_mm/mm_${req_v}_s0/post_done missing"
  fi
done

if [ ! -f logs/mm_seed0_post.done ]; then
  check_health_or_halt "step2_seed0_post"
  log "STEP 2: Starting scripts/mm_seed0_post.sh (A/B backfill, Geom s0, 9 MapProbes, E rank, tables)"
  update_tables_and_status "RUNNING" "step2_seed0_post" ""
  bash scripts/mm_seed0_post.sh 9>&- &
  CPID=$!
  if ! wait_monitored "$CPID" "step2_seed0_post"; then
    halt_on_failure "step2_seed0_post" "scripts/mm_seed0_post.sh exited non-zero"
  fi
  if [ ! -f results/mm_test/mm_Geom_s0.json ]; then
    halt_on_failure "step2_seed0_post" "results/mm_test/mm_Geom_s0.json missing after mm_seed0_post.sh"
  fi
  touch logs/mm_seed0_post.done
  log "MILESTONE: Step 2 (mm_seed0_post.sh) completed"
  update_tables_and_status "RUNNING" "step2_done" ""
  commit_milestone "Overnight milestone: Seed-0 post done (A/B backfill, Geom s0, 9 MapProbes)" 1
else
  log "STEP 2: SKIP (logs/mm_seed0_post.done exists)"
fi

# ------------------------------------------------------------------ STEP 3: E s0 Picker Diagnostics (probs + TF-vs-FR)
if [ ! -f results/mm_picker_diag/mm_E_s0.json ] || [ ! -f results/mm_picker_diag/mm_E_s0_tf_vs_fr.json ]; then
  check_health_or_halt "step3_E_picker_diag"
  log "STEP 3: Running picker diagnostics (probs + TF-vs-FR, tie-aware + chance) on runs_mm/mm_E_s0"
  update_tables_and_status "RUNNING" "step3_E_picker_diag" ""
  (
    set -euo pipefail
    if [ ! -f results/mm_picker_diag/mm_E_s0.json ]; then
      $PY scripts/mm_picker_probs.py runs_mm/mm_E_s0 --dev cuda >> logs/runs_mm/mm_E_s0.probs.log 2>&1
    fi
    if [ ! -f results/mm_picker_diag/mm_E_s0_tf_vs_fr.json ]; then
      $PY scripts/mm_picker_tf_vs_fr.py runs_mm/mm_E_s0 --dev cuda >> logs/runs_mm/mm_E_s0.tf_fr.log 2>&1
    fi
  ) 9>&- &
  CPID=$!
  if ! wait_monitored "$CPID" "step3_E_picker_diag"; then
    halt_on_failure "step3_E_picker_diag" "E s0 picker diagnostics exited non-zero"
  fi
  log "MILESTONE: Step 3 (E s0 picker diagnostics) completed"
  update_tables_and_status "RUNNING" "step3_done" ""
  commit_milestone "Overnight milestone: E s0 picker probability & TF-vs-FR empirical baseline" 1
else
  log "STEP 3: SKIP (E s0 picker diagnostic JSONs already exist)"
fi

# ------------------------------------------------------------------ STEP 4: lambda = 0.01 (VARIANTS="A B Bh")
if [ ! -f logs/mm_seed0_post.done ]; then
  halt_on_failure "step4_lam001" "Refusing to run mm_lam001_post.sh: Step 2 done-marker missing"
fi

if [ ! -f logs/mm_lam001_post.done ]; then
  check_health_or_halt "step4_lam001"
  log "STEP 4: Starting VARIANTS='A B Bh' scripts/mm_lam001_post.sh"
  update_tables_and_status "RUNNING" "step4_lam001" ""
  VARIANTS="A B Bh" bash scripts/mm_lam001_post.sh 9>&- &
  CPID=$!
  if ! wait_monitored "$CPID" "step4_lam001"; then
    halt_on_failure "step4_lam001" "scripts/mm_lam001_post.sh exited non-zero"
  fi
  if [ ! -f results/mm_lam001_decision.json ]; then
    halt_on_failure "step4_lam001" "results/mm_lam001_decision.json missing after mm_lam001_post.sh"
  fi
  touch logs/mm_lam001_post.done
  log "MILESTONE: Step 4 (lambda=0.01 A B Bh + validation verdict) completed"
  update_tables_and_status "RUNNING" "step4_done" ""
  commit_milestone "Overnight milestone: lambda=0.01 Seed-0 (A B Bh) + validation verdict" 1
else
  log "STEP 4: SKIP (logs/mm_lam001_post.done exists)"
fi

# ------------------------------------------------------------------ STEP 5: Final Tables, Report, Commit & Push
log "STEP 5: Regenerating final tables, STATUS_MORNING.md, commit & push"
update_tables_and_status "COMPLETED" "step5_complete" ""
commit_milestone "Overnight pipeline complete: Seed-0 + Geom + MapProbe + E diag + lambda=0.01 (A B Bh)" 1
touch logs/mm_overnight.done
touch logs/PAUSE_GRID
log "OVERNIGHT_PIPELINE_COMPLETE (PAUSE_GRID kept; seeds 1-2 gated behind ALLOW_MM_SEEDS_1_2)"
