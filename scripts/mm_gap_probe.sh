#!/usr/bin/env bash
# Gap-execution runner for the fixed official MapProbe (arXiv:2210.13383 offline protocol).
# Runs ONLY after GitHub-approved arming (via scripts/mm_gap_arm_watcher.sh) during the gap
# between E s1 completion and Bh s1 start.
#
# Strict invariants:
#   - Never modifies any git-tracked code in /home/aarnav/attjep (main repo).
#   - Always runs pilot_mm.probes from /home/aarnav/attjep-next (asserted before execution).
#   - Reads /home/aarnav/attjep/runs_mm checkpoints read-only; writes probe outputs ONLY to
#     /home/aarnav/attjep/results/mm_mapprobe_fixed/ (leaving results/mm_mapprobe/ untouched).
#   - Aborts immediately (removing OVERNIGHT_HALT) if Bh s1 starts anyway (halt failed).
#   - Confirms GPU idle via nvidia-smi before any CUDA work.
#   - ALWAYS restores markers + relaunches Bh:1,E:2,Bh:2 (with original post-Bh-s2 end-of-run
#     behavior) via EXIT trap once E s1 is confirmed done and the queue has halted, even if any
#     probe fails or errors.
#   - Supports `--dry-run-restore <TMP_LOGS_DIR>` to test the exact marker-restore logic.

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export HOME="${HOME:-/home/aarnav}"

MAIN_REPO="/home/aarnav/attjep"
WORKTREE="/home/aarnav/attjep-next"
PY="${MAIN_REPO}/.venv/bin/python"
MAIN_LOGS="${MAIN_REPO}/logs"
OUT_DIR="${MAIN_REPO}/results/mm_mapprobe_fixed"
WT_LOGS="${WORKTREE}/logs"
STATUS_MD="${WORKTREE}/reports/gap_probe_status.md"
GIT_LOCK="${WT_LOGS}/git_status.lock"

mkdir -p "${WT_LOGS}" "$(dirname "${STATUS_MD}")"

ts_ist() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
ts_utc() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
  printf "[%s] %s\n" "$(ts_ist)" "$*"
}

# Exact marker-restore function (shared by --dry-run-restore and the live EXIT trap).
# Removes OVERNIGHT_HALT and ONLY the two markers falsely created by mm_seed0_post.sh lines 91 & 99
# when pilot_mm.queue exits 0 early on OVERNIGHT_HALT; restores ALLOW_MM_E_BH_SEEDS_1_2 and PAUSE_GRID;
# preserves mm_seed0_post.done and every other file in logs/.
restore_logs_markers() {
  local logs_dir="$1"
  rm -f "${logs_dir}/OVERNIGHT_HALT"
  rm -f "${logs_dir}/mm_e_bh_seeds12.done"
  rm -f "${logs_dir}/mm_overnight.done"
  touch "${logs_dir}/ALLOW_MM_E_BH_SEEDS_1_2"
  touch "${logs_dir}/PAUSE_GRID"
}

if [ "${1:-}" = "--dry-run-restore" ]; then
  TMP_LOGS="${2:?Usage: $0 --dry-run-restore <TMP_LOGS_DIR>}"
  if [ "${TMP_LOGS}" = "${MAIN_LOGS}" ] || [ "${TMP_LOGS}" = "${MAIN_LOGS}/" ]; then
    echo "REFUSING to run --dry-run-restore against live ${MAIN_LOGS}" >&2
    exit 2
  fi
  echo "=== DRY-RUN RESTORE BEFORE (${TMP_LOGS}) ==="
  ls -la "${TMP_LOGS}"
  restore_logs_markers "${TMP_LOGS}"
  echo "=== DRY-RUN RESTORE AFTER (${TMP_LOGS}) ==="
  ls -la "${TMP_LOGS}"
  exit 0
fi

# Safely append a milestone section to reports/gap_probe_status.md and push to origin/next-steps.
# Serialized with flock; never fails the caller; never modifies scripts/ or pilot_mm/ on rebase.
push_status() {
  local title="$1"
  local body="$2"
  (
    set +e
    flock -w 60 9 || true
    {
      echo ""
      echo "## ${title} ($(ts_ist) / $(ts_utc))"
      echo ""
      printf "%s\n" "${body}"
    } >> "${STATUS_MD}"

    cd "${WORKTREE}" || exit 0
    git fetch origin next-steps >/dev/null 2>&1 || true
    if [ -z "$(git diff --name-only HEAD origin/next-steps -- scripts/ pilot_mm/ 2>/dev/null)" ]; then
      git add reports/gap_probe_status.md >/dev/null 2>&1 || true
      if ! git diff --cached --quiet 2>/dev/null; then
        git commit -m "gap-probe status: ${title}" >/dev/null 2>&1 || true
      fi
      if ! git rebase origin/next-steps >/dev/null 2>&1; then
        git rebase --abort >/dev/null 2>&1 || true
      fi
      git push origin next-steps >/dev/null 2>&1 || log "WARN: git push origin next-steps failed for '${title}'"
    else
      log "WARN: origin/next-steps modified scripts/ or pilot_mm/; skipping rebase/push for '${title}'"
    fi
  ) 9>"${GIT_LOCK}" || true
}

# State flags controlling the EXIT trap
RESTORE_NEEDED=0
RESTORE_DONE=0
PROBE_STATUS="NOT_STARTED"
PILOT_SUMMARY=""
FINAL_TABLE_MD=""

restore_and_relaunch() {
  local exit_rc=$?
  set +e
  if [ "${RESTORE_NEEDED}" != "1" ] || [ "${RESTORE_DONE}" = "1" ]; then
    return 0
  fi
  RESTORE_DONE=1

  log "RESTORE_BEGIN (script_exit_rc=${exit_rc}, probe_status=${PROBE_STATUS})"

  # 1. Restore markers cleanly
  restore_logs_markers "${MAIN_LOGS}"
  log "Markers restored: removed OVERNIGHT_HALT, mm_e_bh_seeds12.done, mm_overnight.done; restored ALLOW_MM_E_BH_SEEDS_1_2 and PAUSE_GRID."

  # 2. Relaunch E:1,Bh:1,E:2,Bh:2 (exact recorded job list; queue skips jobs with train_done.json
  #    and re-runs any missing post, so it also recovers an incomplete/un-posted E s1) with the
  #    exact recorded command, cwd, env, gates, and original end-of-run behavior (mm_seed0_post.sh lines 90-103).
  local relaunch_pid=""
  if pgrep -f "pilot_mm\.queue .*--jobs E:1,Bh:1,E:2,Bh:2" >/dev/null 2>&1 || pgrep -f "pilot_mm\.train" >/dev/null 2>&1; then
    log "WARN: E:1,Bh:1,E:2,Bh:2 queue or training job already appears to be running; not double-launching."
  else
    log "Relaunching E:1,Bh:1,E:2,Bh:2 queue + post-completion wrapper in ${MAIN_REPO}..."
    nohup bash -c '
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_picker_diag
      touch logs/PAUSE_GRID
      trap '\''rm -f /home/aarnav/attjep/logs/ALLOW_MM_E_BH_SEEDS_1_2; touch /home/aarnav/attjep/logs/PAUSE_GRID'\'' EXIT
      PY=.venv/bin/python
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      JUDGE=$($PY -c "import json; print(json.load(open('\''runs_mm/judge_selected.json'\''))['\''path'\''])")
      touch logs/ALLOW_MM_E_BH_SEEDS_1_2
      $PY scripts/mm_overnight_status.py --state "RUNNING" --step "resumed_E1_Bh1_E2_Bh2_after_gap" --failure "" || true
      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] RESUME_E_BH_SEEDS_1_2 (E:1, Bh:1, E:2, Bh:2 at λ=0; nothing else allowed)" | tee -a logs/mm_seed0_post.log logs/mm_e_bh_seeds12_queue.log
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
      $PY scripts/mm_test_table.py > /dev/null
      $PY scripts/mm_probe_table.py > /dev/null
      bash scripts/refresh_reports.sh
      touch logs/mm_overnight.done
      $PY scripts/mm_overnight_status.py --state "COMPLETED_STOPPED" --step "all_approved_runs_complete_stopped" --failure "" || true
      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] ALL_APPROVED_RUNS_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID intact)" | tee -a logs/mm_seed0_post.log
    ' >> "${MAIN_LOGS}/mm_gap_relaunch.log" 2>&1 < /dev/null &
    relaunch_pid=$!
    log "Relaunch wrapper started (PID=${relaunch_pid}, log=${MAIN_LOGS}/mm_gap_relaunch.log)"
  fi

  # 3. Step 4d: Verify relaunch — wait up to 10 minutes (600 s) for a pilot_mm.train process to start;
  #    report which variant/seed started (Bh s1 if E s1 was complete, otherwise E s1), and diff meta.json
  #    against mm_Bh_s0 when Bh s1 starts.
  local verify_ok=0
  local train_pid=""
  local train_cmd=""
  local started_variant=""
  local started_seed=""
  local waited=0
  while [ "${waited}" -lt 600 ]; do
    train_pid=$(pgrep -f "pilot_mm\.train" | head -n 1 || true)
    if [ -n "${train_pid}" ]; then
      train_cmd=$(tr '\0' ' ' < "/proc/${train_pid}/cmdline" 2>/dev/null || echo "")
      started_variant=$(printf "%s\n" "${train_cmd}" | awk '{for(i=1;i<=NF;i++) if($i=="--variant") print $(i+1)}')
      started_seed=$(printf "%s\n" "${train_cmd}" | awk '{for(i=1;i<=NF;i++) if($i=="--seed") print $(i+1)}')
      if [ -n "${started_variant}" ] && [ -n "${started_seed}" ] \
         && [ -f "${MAIN_REPO}/runs_mm/mm_${started_variant}_s${started_seed}/meta.json" ]; then
        verify_ok=1
        break
      fi
    fi
    sleep 5
    waited=$((waited + 5))
  done

  local diff_report=""
  if [ "${verify_ok}" = "1" ]; then
    if [ "${started_variant}" = "Bh" ] && [ "${started_seed}" = "1" ]; then
      diff_report=$("${PY}" - << 'PYEOF'
import json
s0 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s0/meta.json"))
s1 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s1/meta.json"))

def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out

f0, f1 = flatten(s0), flatten(s1)
all_keys = sorted(set(f0) | set(f1))
allowed = {"name", "seed", "args.seed"}
diffs = []
unexpected = []
for k in all_keys:
    if f0.get(k) != f1.get(k):
        diffs.append(f"  - `{k}`: s0={f0.get(k)!r} vs s1={f1.get(k)!r}")
        if k not in allowed:
            unexpected.append(k)
if not unexpected and set(k for k in all_keys if f0.get(k) != f1.get(k)) == allowed:
    print("META_DIFF_EXACT_MATCH: only name, seed, and args.seed differ:")
else:
    print(f"META_DIFF_WARNING: unexpected diffs={unexpected}")
for line in diffs:
    print(line)
PYEOF
)
    else
      diff_report="Started \`mm_${started_variant}_s${started_seed}\` (expected when E s1 was incomplete/un-posted; Bh s1 will follow automatically)."
    fi
    log "RELAUNCH_VERIFIED: started mm_${started_variant}_s${started_seed} PID=${train_pid} cmd=${train_cmd}"
    log "${diff_report}"
    local body_verified
    body_verified="- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
- Markers restored in \`${MAIN_LOGS}\`: removed \`OVERNIGHT_HALT\`, \`mm_e_bh_seeds12.done\`, \`mm_overnight.done\`; restored \`ALLOW_MM_E_BH_SEEDS_1_2\` and \`PAUSE_GRID\`.
- Relaunch wrapper PID: \`${relaunch_pid:-existing}\` (job list: \`E:1,Bh:1,E:2,Bh:2\`; \`STATUS_MORNING.md\` reset from \`COMPLETED_STOPPED\` to \`RUNNING\`)
- Verified \`pilot_mm.train\` running: **\`${started_variant} s${started_seed}\`** (PID \`${train_pid}\`, after ${waited}s)
  - cmdline: \`${train_cmd}\`
- Verification / \`meta.json\` diff:
${diff_report}"
    if [ -n "${FINAL_TABLE_MD}" ]; then
      body_verified="${body_verified}

### Fixed MapProbe Results Summary
${FINAL_TABLE_MD}"
    fi
    push_status "Restore & Relaunch Verified" "${body_verified}"
  else
    log "ERROR: Relaunch verification timed out after 600s (train_pid='${train_pid}', variant='${started_variant}', seed='${started_seed}')"
    local relaunch_tail
    relaunch_tail=$(tail -n 30 "${MAIN_LOGS}/mm_gap_relaunch.log" 2>/dev/null || echo "<empty>")
    push_status "Restore Launched — Verification FAILED" "- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
- Markers restored; relaunch wrapper PID: \`${relaunch_pid:-existing}\` (job list: \`E:1,Bh:1,E:2,Bh:2\`)
- WARNING: no \`pilot_mm.train\` process with \`meta.json\` appeared within 600s (last seen pid=\`${train_pid:-none}\`, variant=\`${started_variant:-none}\`, seed=\`${started_seed:-none}\`).
- Tail of \`logs/mm_gap_relaunch.log\`:
\`\`\`
${relaunch_tail}
\`\`\`"
  fi
}

trap restore_and_relaunch EXIT

log "mm_gap_probe.sh started (PID=$$). Waiting for E s1 to finish and queue to halt cleanly..."

# =====================================================================
# STEP 4a: Wait for E s1 completion + clean queue/wrapper exit
# =====================================================================
HALT_WAIT_START_EPOCH=0
WAIT_TIMEOUT_SEC=2700

while true; do
  # Check if halt failed and Bh s1 already started
  if [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ] || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
    log "HALT_FAILED: Bh s1 already started! Removing OVERNIGHT_HALT and exiting WITHOUT touching GPU or queue."
    rm -f "${MAIN_LOGS}/OVERNIGHT_HALT"
    PROBE_STATUS="ABORTED_BH_S1_ALREADY_STARTED"
    push_status "Aborted — Bh s1 Started (Halt Failed)" "- Detected \`mm_Bh_s1\` running/created before gap could open.
- Immediately removed \`logs/OVERNIGHT_HALT\`.
- Exited cleanly without touching GPU or running jobs."
    exit 0
  fi

  # Check if user manually disarmed by removing OVERNIGHT_HALT before E s1 finished
  if [ ! -f "${MAIN_LOGS}/OVERNIGHT_HALT" ]; then
    log "DISARMED: logs/OVERNIGHT_HALT was removed while waiting for E s1. Exiting cleanly."
    PROBE_STATUS="DISARMED"
    push_status "Disarmed" "- \`logs/OVERNIGHT_HALT\` removed while waiting for E s1; exiting cleanly without touching queue or GPU."
    exit 0
  fi

  e_train_ok=0
  e_post_ok=0
  [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/ckpt_final.pt" ] && [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] && e_train_ok=1
  [ -f "${MAIN_REPO}/results/mm_test/mm_E_s1.json" ] && [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/post_done" ] && e_post_ok=1

  q_alive=0
  post_alive=0
  stop_alive=0
  train_alive=0
  eval_alive=0
  pgrep -f "pilot_mm\.queue" >/dev/null 2>&1 && q_alive=1 || true
  pgrep -f "scripts/mm_seed0_post\.sh" >/dev/null 2>&1 && post_alive=1 || true
  pgrep -f "scripts/mm_stop_after_seed0\.sh" >/dev/null 2>&1 && stop_alive=1 || true
  pgrep -f "pilot_mm\.train" >/dev/null 2>&1 && train_alive=1 || true
  pgrep -f "pilot_mm\.test_eval" >/dev/null 2>&1 && eval_alive=1 || true

  if [ "${e_train_ok}" = "1" ] && [ "${e_post_ok}" = "1" ] \
     && [ "${q_alive}" = "0" ] && [ "${post_alive}" = "0" ] && [ "${stop_alive}" = "0" ] \
     && [ "${train_alive}" = "0" ] && [ "${eval_alive}" = "0" ]; then
    # Double-check after 5s to rule out any exit-boundary race
    sleep 5
    if [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ] || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
      continue
    fi
    log "E s1 verified complete (ckpt_final.pt, train_done.json, results/mm_test/mm_E_s1.json, post_done) and queue/wrapper exited cleanly."
    break
  fi

  # Wait timeout: once E s1 is complete and pilot_mm.queue has exited, if the full wait condition
  # isn't met within 45 minutes (2700s), skip the probe, restore and relaunch, reporting lingering procs.
  if [ "${e_train_ok}" = "1" ] && [ "${e_post_ok}" = "1" ] && [ "${q_alive}" = "0" ]; then
    NOW_EPOCH=$(date +%s)
    if [ "${HALT_WAIT_START_EPOCH}" = "0" ]; then
      HALT_WAIT_START_EPOCH="${NOW_EPOCH}"
      log "E s1 complete and pilot_mm.queue exited; starting ${WAIT_TIMEOUT_SEC}s wait timer for remaining processes (post=${post_alive}, stop=${stop_alive}, train=${train_alive}, eval=${eval_alive})."
    elif [ $((NOW_EPOCH - HALT_WAIT_START_EPOCH)) -ge "${WAIT_TIMEOUT_SEC}" ]; then
      LINGERING=$(pgrep -af "pilot_mm\.queue|scripts/mm_seed0_post\.sh|scripts/mm_stop_after_seed0\.sh|pilot_mm\.train|pilot_mm\.test_eval" 2>/dev/null || echo "<none>")
      log "WAIT_TIMEOUT_45M: E s1 complete and pilot_mm.queue exited >45m ago; still alive: ${LINGERING}. Skipping probe, restoring markers, and relaunching."
      PROBE_STATUS="SKIPPED_WAIT_TIMEOUT_45M"
      RESTORE_NEEDED=1
      push_status "Wait Timeout (45 min) — Skipping Probe & Relaunching" "- \`E s1\` is complete and \`pilot_mm.queue\` exited >45 minutes ago, but the full wait condition was not met.
- Process(es) still alive:
\`\`\`
${LINGERING}
\`\`\`
- Skipping probe; restoring markers and relaunching \`--jobs E:1,Bh:1,E:2,Bh:2\`."
      exit 0
    fi
  fi

  # Detect abnormal exit: queue AND wrapper exited without E s1 completing (e.g. E s1 crashed and
  # OVERNIGHT_HALT cleared its retry, or test_eval failed twice). Skip the probe, but DO restore
  # markers and relaunch original --jobs E:1,Bh:1,E:2,Bh:2 so remaining seeds are never lost.
  if [ "${q_alive}" = "0" ] && [ "${post_alive}" = "0" ] && [ "${train_alive}" = "0" ] && [ "${eval_alive}" = "0" ] && [ "${e_post_ok}" = "0" ]; then
    sleep 10
    if ! pgrep -f "pilot_mm\.queue|scripts/mm_seed0_post\.sh|pilot_mm\.train|pilot_mm\.test_eval" >/dev/null 2>&1; then
      log "ABNORMAL_EXIT: Queue and wrapper exited without E s1 completing (e_train_ok=${e_train_ok}, e_post_ok=${e_post_ok}). Skipping probe; restoring markers and relaunching E:1,Bh:1,E:2,Bh:2."
      PROBE_STATUS="SKIPPED_E_S1_ABNORMAL_EXIT"
      RESTORE_NEEDED=1
      push_status "Abnormal Exit — Skipping Probe & Relaunching" "- Queue & wrapper exited while \`e_train_ok=${e_train_ok}\`, \`e_post_ok=${e_post_ok}\`.
- Skipping probe; restoring markers and relaunching original \`--jobs E:1,Bh:1,E:2,Bh:2\` so \`E s1\` can resume/post and remaining seeds are not lost."
      exit 1
    fi
  fi

  sleep 15
done

# From this point on, E s1 is finished and the queue has halted on OVERNIGHT_HALT.
# The EXIT trap MUST restore markers and relaunch E:1,Bh:1,E:2,Bh:2 no matter what happens next.
RESTORE_NEEDED=1

push_status "E s1 Finished & Queue Halted" "- Verified \`runs_mm/mm_E_s1/ckpt_final.pt\`, \`train_done.json\`, \`results/mm_test/mm_E_s1.json\`, and \`post_done\`.
- Confirmed \`pilot_mm.queue\`, \`mm_seed0_post.sh\`, and \`mm_stop_after_seed0.sh\` all exited cleanly with no \`Bh s1\` started.
- Note: the halted wrapper wrote \`COMPLETED_STOPPED\` to \`STATUS_MORNING.md\`; this is expected and gets corrected by the relaunch.
- \`RESTORE_NEEDED=1\` armed; proceeding to GPU check and fixed MapProbe pilots."

# =====================================================================
# STEP 4b: Verify GPU idle + worktree import, then run fixed MapProbe
# =====================================================================
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r\n' || true)
if [ -n "${GPU_PIDS}" ]; then
  log "ERROR: GPU is NOT idle (active compute PIDs: ${GPU_PIDS}). Aborting probe; EXIT trap will restore queue."
  PROBE_STATUS="ABORTED_GPU_BUSY"
  exit 1
fi
log "GPU confirmed idle via nvidia-smi."

# Guarantee Python imports pilot_mm.probes from the next-steps worktree (never main repo)
(
  cd "${WORKTREE}"
  PYTHONPATH="${WORKTREE}" "${PY}" -c "import pilot_mm.probes as p; assert p.__file__.startswith('${WORKTREE}/'), p.__file__; print('Verified probe module:', p.__file__)"
)

mkdir -p "${OUT_DIR}"
PROBE_STATUS="PILOTS_RUNNING"

run_one_probe() {
  local v="$1"
  local out_json="${OUT_DIR}/mm_${v}_s0.json"
  local plog="${WT_LOGS}/mapprobe_fixed_mm_${v}_s0.log"
  if [ -f "${out_json}" ]; then
    log "Skipping mm_${v}_s0 (already exists: ${out_json})"
    return 0
  fi
  log "Running fixed MapProbe on mm_${v}_s0 (50k steps, eval_every=2000, obj_probe_pose=False) -> ${out_json}"
  (
    cd "${WORKTREE}"
    PYTHONPATH="${WORKTREE}" \
    MM_DATA="${MAIN_REPO}/data_mm/9x9" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${PY}" -m pilot_mm.probes mapprobe "${MAIN_REPO}/runs_mm/mm_${v}_s0" \
      --steps 50000 \
      --eval_every 2000 \
      --no-obj_probe_pose \
      --out "${out_json}" > "${plog}" 2>&1
  )
  log "Finished fixed MapProbe mm_${v}_s0: $(tail -n 1 "${plog}")"
}

# 1) Pilots on A s0 and G s0
for pv in A G; do
  run_one_probe "${pv}"
done

# 2) Evaluate the locked 50k guard on BOTH A s0 and G s0:
#    0 <= acc[50k] - acc[40k] < 0.001 (0.1 pp)  AND  acc[50k] >= max(val_acc) - 0.001 (0.1 pp)
GUARD_RC=0
PILOT_SUMMARY=$("${PY}" - << 'PYEOF'
import json, sys

out_dir = "/home/aarnav/attjep/results/mm_mapprobe_fixed"
all_pass = True
lines = []
for v in ("A", "G"):
    d = json.load(open(f"{out_dir}/mm_{v}_s0.json"))
    curve = d["training"]["curve"]
    by_step = {int(c["step"]): float(c["val_walls_acc"]) for c in curve}
    a40 = by_step[40000]
    a50 = by_step[50000]
    amax = max(by_step.values())
    delta = a50 - a40
    drop = amax - a50
    cond1 = (0.0 <= delta < 0.001)
    cond2 = (a50 >= amax - 0.001)
    ok = cond1 and cond2
    all_pass = all_pass and ok
    mp = d["mapprobe"]["all"]
    lines.append(
        f"- **mm_{v}_s0** ({d['state']}, {d['state_dim']}d, {d['minutes']:.1f} min): "
        f"val walls acc@40k={a40*100:.2f}%, acc@50k={a50*100:.2f}%, max={amax*100:.2f}%, "
        f"delta={delta*100:+.3f} pp, drop_from_max={drop*100:.3f} pp -> **{'PASS' if ok else 'FAIL'}** "
        f"(eval all: walls {mp['walls_acc']*100:.2f}%, obj MSE {mp['objects_mse']:.2f})"
    )
    curve_str = ", ".join(f"{c['step']//1000}k:{c['val_walls_acc']*100:.2f}%" for c in curve if c["step"] in (2000, 6000, 10000, 20000, 30000, 40000, 46000, 50000))
    lines.append(f"  - val curve: {curve_str}")

lines.insert(0, f"- **50k Guard Verdict:** **{'PASS (both A s0 & G s0 passed — running remaining 7 models)' if all_pass else 'FAIL (skipping remaining 7 models; saving pilot curves only)'}**")
print("\n".join(lines))
sys.exit(0 if all_pass else 10)
PYEOF
) || GUARD_RC=$?

log "Pilot guard result (rc=${GUARD_RC}):"
printf "%s\n" "${PILOT_SUMMARY}"

if [ "${GUARD_RC}" = "0" ]; then
  PROBE_STATUS="PILOT_PASSED_RUNNING_REMAINING_7"
  push_status "50k Pilot Guard PASSED" "${PILOT_SUMMARY}"

  for v in B D Geom Bc Bh E C; do
    run_one_probe "${v}"
  done

  # Render fixed probe table into results/mm_mapprobe_fixed/mm_probe_table_fixed.md
  FINAL_TABLE_MD=$("${PY}" - << 'PYEOF'
import json, os

OUT_DIR = "/home/aarnav/attjep/results/mm_mapprobe_fixed"
ORDER = ["A", "B", "D", "Geom", "Bc", "Bh", "E", "C", "G"]
NAMES = {
    "A": "A window (ours)",
    "B": "B learned pose (ours)",
    "D": "D oracle (ours)",
    "Geom": "Geom frustum pose+FOV (ours)",
    "Bc": "Bc content-only scorer (ours)",
    "Bh": "Bh content-only soft-to-hard (ours)",
    "E": "E random (ours)",
    "C": "C full history (ours)",
    "G": "G GRU (ours)",
}
rows = [
    "| Variant | State dim | Steps | Walls Acc all (%) | Seen (%) | Unseen (%) | Objects MSE all | Seen MSE | Unseen MSE | Time (m) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for v in ORDER:
    p = os.path.join(OUT_DIR, f"mm_{v}_s0.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    mp = d["mapprobe"]
    st = d["training"]["steps_used"] // 1000
    rows.append(
        f"| {NAMES[v]} | {d['state_dim']} | {st}k | "
        f"{mp['all']['walls_acc']*100:.2f} | {mp['seen']['walls_acc']*100:.2f} | {mp['unseen']['walls_acc']*100:.2f} | "
        f"{mp['all']['objects_mse']:.2f} | {mp['seen']['objects_mse']:.2f} | {mp['unseen']['objects_mse']:.2f} | "
        f"{d['minutes']:.1f} |"
    )
table = "\n".join(rows)
with open(os.path.join(OUT_DIR, "mm_probe_table_fixed.md"), "w") as f:
    f.write("# Fixed Official MapProbe (50k fixed budget, separate 4x1024 LN+ELU MLPs, obj_probe_pose=False)\n\n")
    f.write(table + "\n")
print(table)
PYEOF
)
  PROBE_STATUS="ALL_9_PROBES_DONE"
  push_status "All 9 Fixed MapProbes Complete" "${PILOT_SUMMARY}

### All 9 Seed-0 Models (\`results/mm_mapprobe_fixed/mm_probe_table_fixed.md\`)

${FINAL_TABLE_MD}"
elif [ "${GUARD_RC}" = "10" ]; then
  PROBE_STATUS="PILOT_GUARD_FAILED_SKIPPED_7"
  FINAL_TABLE_MD="${PILOT_SUMMARY}"
  push_status "50k Pilot Guard FAILED — Remaining 7 Skipped" "${PILOT_SUMMARY}"
else
  PROBE_STATUS="PILOT_EVAL_ERROR"
  exit 1
fi

log "Probe phase finished cleanly (${PROBE_STATUS}). Exiting to trigger EXIT trap restore & relaunch."
exit 0
