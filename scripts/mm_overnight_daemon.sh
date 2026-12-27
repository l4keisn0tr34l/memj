#!/usr/bin/env bash
# Standalone overnight supervisor for the already-approved local Memory Maze pipeline.
# Designed to run under `nohup` independently of any chat session. NEVER makes new research decisions,
# NEVER runs mm_lam001_post.sh on this PC (deferred to Arsh's GPUs), NEVER runs seeds 1-2 of any variant
# other than the explicitly approved four runs (E s1, Bh s1, E s2, Bh s2 at λ=0), NEVER alters recipe.
#
# Steps (idempotent — skips any step whose done-marker already exists):
#   1. Wait for Seed-0-only queue (mm_seed0_queue_finish.sh): E test_eval (done), C (done), G.
#      (Skips A, B, D, Bc, Bh; updates STATUS_MORNING.md + commits/pushes as each E/C/G lands.)
#   2. scripts/mm_seed0_post.sh (A/B backfill, Geom s0, 9 MapProbes, E rank baseline, tables),
#      ONLY if runs_mm/mm_{E,C,G}_s0/post_done all exist.
#   3. Full picker diagnostics (mm_picker_probs.py + mm_picker_tf_vs_fr.py, tie-aware + chance) on E s0.
#   4. Approved Seed 1-2 queue for E and Bh ONLY (λ=0, same recipe as seed 0), exact order:
#        E:1 -> Bh:1 -> E:2 -> Bh:2
#      ONLY after Step 2 succeeds (logs/mm_seed0_post.done). Nothing else passes the seed gate.
#   5. Final table regeneration (mm_test_table.md with 3-seed paired E-real vs Bh mean ± std & >1 pp verdict,
#      mm_probe_table.md, STATUS_MORNING.md), close seed gate, commit & push, and STOP (nothing else queued).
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
  echo "[Step 4] Approved Seeds 1-2 of E and Bh ONLY (λ=0, order: E:1 -> Bh:1 -> E:2 -> Bh:2; requires Step 2 logs/mm_seed0_post.done):"
  echo "  - NOTE: mm_lam001_post.sh is NOT run on this PC (deferred to Arsh's GPUs)."
  if [ -f logs/mm_e_bh_seeds12.done ]; then
    echo "  - SKIP (logs/mm_e_bh_seeds12.done exists)"
  else
    for job in E:1 Bh:1 E:2 Bh:2; do
      v="${job%%:*}"; s="${job##*:}"
      td=$([ -f "runs_mm/mm_${v}_s${s}/train_done.json" ] && echo 1 || echo 0)
      pd=$([ -f "runs_mm/mm_${v}_s${s}/post_done" ] && echo 1 || echo 0)
      if [ "$td" = "1" ] && [ "$pd" = "1" ]; then
        echo "  - mm_${v}_s${s} (λ=0): SKIP (train_done + post_done present)"
      elif [ "$td" = "1" ] && [ "$pd" = "0" ]; then
        echo "  - mm_${v}_s${s} (λ=0): SKIP train, WOULD RUN test_eval once"
      else
        echo "  - mm_${v}_s${s} (λ=0): WOULD RUN 50k train + test_eval"
      fi
    done
  fi
  echo "[Step 5] Final tables (3-seed paired E-real vs Bh mean ± std & >1 pp verdict) + STATUS_MORNING.md + commit & push + STOP:"
  echo "  - WOULD RUN after Step 4, close ALLOW_MM_E_BH_SEEDS_1_2, and STOP (nothing else queued; general seeds 1-2 remain gated by ALLOW_MM_SEEDS_1_2)"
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
    sleep 30 9>&-
    elapsed=$((elapsed + 30))
  done
  wait "$pid"
  return $?
}

# Clear any stale halt marker ONLY at fresh manual startup (never clears mid-run)
rm -f logs/OVERNIGHT_HALT
log "SUPERVISOR_STARTED pid=$$ (plan: Seed-0 -> mm_seed0_post -> E s0 diag -> E:1,Bh:1,E:2,Bh:2 at λ=0 -> STOP; NO lam=0.01 locally)"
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
  sleep 30 9>&-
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

# ------------------------------------------------------------------ STEP 4: Approved Seeds 1-2 of E and Bh ONLY (λ = 0)
# Do NOT run mm_lam001_post.sh on this PC (deferred to Arsh's GPUs).
if [ ! -f logs/mm_seed0_post.done ]; then
  halt_on_failure "step4_e_bh_seeds12" "Refusing to run E/Bh seeds 1-2: Step 2 done-marker (logs/mm_seed0_post.done) missing"
fi

if [ ! -f logs/mm_e_bh_seeds12.done ]; then
  check_health_or_halt "step4_e_bh_seeds12"
  JUDGE=$($PY -c "import json; print(json.load(open('runs_mm/judge_selected.json'))['path'])")
  touch logs/ALLOW_MM_E_BH_SEEDS_1_2
  log "STEP 4: Starting approved 4-run queue (E:1 -> Bh:1 -> E:2 -> Bh:2, λ=0; ALLOW_MM_SEEDS_1_2 remains absent; NO lam=0.01)"
  update_tables_and_status "RUNNING" "step4_e_bh_seeds12" ""
  echo "[$(ts)] START_E_BH_SEEDS_1_2 (jobs=E:1,Bh:1,E:2,Bh:2 lm=0)" >> logs/mm_e_bh_seeds12_queue.log
  $PY -m pilot_mm.queue \
    --jobs "E:1,Bh:1,E:2,Bh:2" \
    --max_seed 0 \
    --allow_e_bh_seeds_1_2 \
    --lm 0 \
    --steps 50000 \
    --parallel 1 \
    --out runs_mm \
    --logs logs/runs_mm \
    --post "$PY -m pilot_mm.test_eval {run} --judge $JUDGE --out results/mm_test" >> logs/mm_e_bh_seeds12_queue.log 2>&1 9>&- &
  QPID=$!

  SEEN_E1=$([ -f results/mm_test/mm_E_s1.json ] && echo 1 || echo 0)
  SEEN_BH1=$([ -f results/mm_test/mm_Bh_s1.json ] && echo 1 || echo 0)
  SEEN_E2=$([ -f results/mm_test/mm_E_s2.json ] && echo 1 || echo 0)
  SEEN_BH2=$([ -f results/mm_test/mm_Bh_s2.json ] && echo 1 || echo 0)
  ELAPSED=0
  while is_pid_running "$QPID"; do
    touch logs/PAUSE_GRID
    if [ "$SEEN_E1" = "0" ] && [ -f results/mm_test/mm_E_s1.json ]; then
      SEEN_E1=1
      log "MILESTONE: mm_E_s1 test_eval completed"
      update_tables_and_status "RUNNING" "step4_E_s1_done" ""
      commit_milestone "Overnight milestone: mm_E_s1 completed (λ=0)" 1
    fi
    if [ "$SEEN_BH1" = "0" ] && [ -f results/mm_test/mm_Bh_s1.json ]; then
      SEEN_BH1=1
      log "MILESTONE: mm_Bh_s1 test_eval completed"
      update_tables_and_status "RUNNING" "step4_Bh_s1_done" ""
      commit_milestone "Overnight milestone: mm_Bh_s1 completed (2-seed E-real vs Bh updated)" 1
    fi
    if [ "$SEEN_E2" = "0" ] && [ -f results/mm_test/mm_E_s2.json ]; then
      SEEN_E2=1
      log "MILESTONE: mm_E_s2 test_eval completed"
      update_tables_and_status "RUNNING" "step4_E_s2_done" ""
      commit_milestone "Overnight milestone: mm_E_s2 completed (λ=0)" 1
    fi
    if [ "$SEEN_BH2" = "0" ] && [ -f results/mm_test/mm_Bh_s2.json ]; then
      SEEN_BH2=1
      log "MILESTONE: mm_Bh_s2 test_eval completed"
      update_tables_and_status "RUNNING" "step4_Bh_s2_done" ""
      commit_milestone "Overnight milestone: mm_Bh_s2 completed (3-seed E-real vs Bh complete)" 1
    fi
    if [ "$ELAPSED" -ge 600 ]; then
      check_health_or_halt "step4_e_bh_seeds12"
      update_tables_and_status "RUNNING" "step4_e_bh_seeds12" ""
      ELAPSED=0
    fi
    sleep 30 9>&-
    ELAPSED=$((ELAPSED + 30))
  done
  if ! wait "$QPID"; then
    halt_on_failure "step4_e_bh_seeds12" "Approved E/Bh seeds 1-2 queue exited non-zero"
  fi
  for req_job in mm_E_s1 mm_Bh_s1 mm_E_s2 mm_Bh_s2; do
    if [ ! -f "runs_mm/${req_job}/post_done" ] || [ ! -f "results/mm_test/${req_job}.json" ]; then
      halt_on_failure "step4_e_bh_seeds12" "${req_job} missing post_done or test JSON after queue exit"
    fi
  done
  touch logs/mm_e_bh_seeds12.done
  log "MILESTONE: Step 4 (approved E:1, Bh:1, E:2, Bh:2 at λ=0) completed"
else
  log "STEP 4: SKIP (logs/mm_e_bh_seeds12.done exists)"
fi

# ------------------------------------------------------------------ STEP 5: Final Tables, Close Gate, Commit & Push, STOP
rm -f logs/ALLOW_MM_E_BH_SEEDS_1_2
log "STEP 5: Regenerating final tables (3-seed E-real vs Bh mean ± std & >1 pp verdict), STATUS_MORNING.md, commit & push, then STOP"
update_tables_and_status "COMPLETED_STOPPED" "step5_complete_stopped" ""
commit_milestone "Local pipeline complete: Seed-0 + Geom + MapProbe + 3-seed E vs Bh (λ=0); stopped" 1
touch logs/mm_overnight.done
touch logs/PAUSE_GRID
log "OVERNIGHT_PIPELINE_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID kept; ALLOW_MM_E_BH_SEEDS_1_2 removed; ALLOW_MM_SEEDS_1_2 absent)"
