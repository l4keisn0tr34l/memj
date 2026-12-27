#!/usr/bin/env bash
# Approval-gated arming watcher for scripts/mm_gap_probe.sh.
# Polls GitHub (origin/next-steps) every 5 minutes until 2026-12-28 07:30:00 IST (02:00:00 UTC).
#
# Strict invariants:
#   - During polling: ONLY `git fetch origin next-steps` and `git show origin/next-steps:approvals/<file>`.
#     NEVER runs git merge, git pull, or git checkout while checking approvals.
#   - Arms ONLY if `approvals/gap_probe.approved` exists AND the sha256 values inside it match the
#     exact local sha256sum of BOTH `scripts/mm_gap_probe.sh` AND `scripts/mm_gap_arm_watcher.sh`.
#   - Arming does ONLY: `touch /home/aarnav/attjep/logs/OVERNIGHT_HALT` and start `mm_gap_probe.sh`
#     in the background.
#   - Exits cleanly without touching anything if: `approvals/gap_probe.rejected` exists, OR
#     time >= 07:30 IST (28 Dec 2026), OR E s1 has already finished (`train_done.json` or `mm_Bh_s1`).

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export HOME="${HOME:-/home/aarnav}"

MAIN_REPO="/home/aarnav/attjep"
WORKTREE="/home/aarnav/attjep-next"
PY="${MAIN_REPO}/.venv/bin/python"
MAIN_LOGS="${MAIN_REPO}/logs"
WT_LOGS="${WORKTREE}/logs"
LOG_FILE="${WT_LOGS}/mm_gap_arm_watcher.log"
STATUS_MD="${WORKTREE}/reports/gap_probe_status.md"
GIT_LOCK="${WT_LOGS}/git_status.lock"
PROBE_SCRIPT="${WORKTREE}/scripts/mm_gap_probe.sh"
WATCHER_SCRIPT="${WORKTREE}/scripts/mm_gap_arm_watcher.sh"

# 2026-12-28 07:30:00 IST == 2026-12-28 02:00:00 UTC
DEADLINE_EPOCH=1798423200
POLL_SEC=300

mkdir -p "${WT_LOGS}" "$(dirname "${STATUS_MD}")"

ts_ist() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
ts_utc() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
  printf "[%s] %s\n" "$(ts_ist)" "$*" >> "${LOG_FILE}"
}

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
        git commit -m "gap-probe watcher: ${title}" >/dev/null 2>&1 || true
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

LOCAL_PROBE_SHA=$(sha256sum "${PROBE_SCRIPT}" | awk '{print $1}')
LOCAL_WATCHER_SHA=$(sha256sum "${WATCHER_SCRIPT}" | awk '{print $1}')

log "WATCHER_START pid=$$ deadline_epoch=${DEADLINE_EPOCH} (2026-12-28 07:30:00 IST) poll_sec=${POLL_SEC}"
log "LOCAL_SHA mm_gap_probe.sh=${LOCAL_PROBE_SHA} mm_gap_arm_watcher.sh=${LOCAL_WATCHER_SHA}"

while true; do
  NOW_EPOCH=$(date +%s)

  # 1. Stop if E s1 has already finished or Bh s1 already started
  if [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] || [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ]; then
    log "EXIT_E_S1_ALREADY_FINISHED: train_done.json or mm_Bh_s1 exists; exiting without touching anything."
    push_status "Not Armed — E s1 Already Finished" "- \`runs_mm/mm_E_s1/train_done.json\` or \`runs_mm/mm_Bh_s1\` already existed before valid approval.
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue."
    exit 0
  fi

  # 2. Stop if past 07:30 IST cutoff
  if [ "${NOW_EPOCH}" -ge "${DEADLINE_EPOCH}" ]; then
    log "EXIT_TIMEOUT: reached 2026-12-28 07:30:00 IST with no valid approval; exiting without touching anything."
    push_status "Not Armed — Timeout (07:30 IST)" "- Reached \`2026-12-28 07:30:00 IST\` with no valid \`approvals/gap_probe.approved\`.
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue."
    exit 0
  fi

  # 3. Fetch remote ref ONLY (no merge, no checkout)
  if ! git -C "${WORKTREE}" fetch origin next-steps >/dev/null 2>&1; then
    log "CHECK_FETCH_ERROR: git fetch origin next-steps failed; will retry in ${POLL_SEC}s."
    sleep "${POLL_SEC}"
    continue
  fi

  REMOTE_SHA=$(git -C "${WORKTREE}" rev-parse origin/next-steps 2>/dev/null || echo "unknown")

  # 4. Check rejection file first
  if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/gap_probe.rejected 2>/dev/null; then
    REJ_TEXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/gap_probe.rejected 2>/dev/null | head -n 40 || true)
    log "EXIT_REJECTED: origin/next-steps (${REMOTE_SHA}) contains approvals/gap_probe.rejected; exiting without touching anything."
    push_status "Not Armed — Rejected via GitHub" "- Found \`approvals/gap_probe.rejected\` on \`origin/next-steps\` (\`${REMOTE_SHA}\`).
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue.
- Rejection file contents:
\`\`\`
${REJ_TEXT}
\`\`\`"
    exit 0
  fi

  # 5. Check approval file and strictly verify BOTH local sha256 values
  if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/gap_probe.approved 2>/dev/null; then
    APP_TEXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/gap_probe.approved 2>/dev/null || true)
    CUR_PROBE_SHA=$(sha256sum "${PROBE_SCRIPT}" | awk '{print $1}')
    CUR_WATCHER_SHA=$(sha256sum "${WATCHER_SCRIPT}" | awk '{print $1}')

    VERIFY_OUT=$(APP_TEXT="${APP_TEXT}" CUR_PROBE_SHA="${CUR_PROBE_SHA}" CUR_WATCHER_SHA="${CUR_WATCHER_SHA}" "${PY}" - << 'PYEOF'
import json, os, re, sys

text = os.environ["APP_TEXT"]
want = {
    "mm_gap_probe.sh": os.environ["CUR_PROBE_SHA"].lower(),
    "mm_gap_arm_watcher.sh": os.environ["CUR_WATCHER_SHA"].lower(),
}

found = {k: set() for k in want}

stripped = text.strip()
if stripped.startswith("{"):
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(v, str):
                    continue
                for target in want:
                    if k.endswith(target) and re.fullmatch(r"[0-9a-fA-F]{64}", v.strip()):
                        found[target].add(v.strip().lower())
    except Exception:
        pass

hex_re = re.compile(r"\b([0-9a-fA-F]{64})\b")
for raw_line in text.splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    hashes = hex_re.findall(line)
    if len(hashes) != 1:
        continue
    h = hashes[0].lower()
    matched_targets = []
    if "mm_gap_probe" in line:
        matched_targets.append("mm_gap_probe.sh")
    if "mm_gap_arm_watcher" in line:
        matched_targets.append("mm_gap_arm_watcher.sh")
    if len(matched_targets) == 1:
        found[matched_targets[0]].add(h)

errors = []
for target, expected in want.items():
    vals = found[target]
    if len(vals) == 0:
        errors.append(f"missing sha256 for {target}")
    elif len(vals) > 1:
        errors.append(f"multiple conflicting sha256 values for {target}: {sorted(vals)}")
    else:
        got = next(iter(vals))
        if got != expected:
            errors.append(f"sha256 mismatch for {target}: approved={got} local={expected}")

if errors:
    print("INVALID: " + "; ".join(errors))
    sys.exit(1)
print(f"VALID: both sha256 match ({want['mm_gap_probe.sh'][:12]}..., {want['mm_gap_arm_watcher.sh'][:12]}...)")
sys.exit(0)
PYEOF
    ) && VERIFY_RC=0 || VERIFY_RC=$?

    if [ "${VERIFY_RC}" = "0" ]; then
      if [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] || [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ]; then
        log "EXIT_RACE_E_S1_FINISHED: approval valid but E s1 finished before arming; exiting without touching anything."
        push_status "Not Armed — E s1 Finished Before Arm" "- Valid approval found, but E s1 finished before \`OVERNIGHT_HALT\` could be placed.
- Exited cleanly without touching anything."
        exit 0
      fi

      touch "${MAIN_LOGS}/OVERNIGHT_HALT"
      nohup bash "${PROBE_SCRIPT}" >> "${WT_LOGS}/mm_gap_probe.log" 2>&1 < /dev/null &
      PROBE_PID=$!
      sleep 1
      PROBE_ALIVE="no"
      kill -0 "${PROBE_PID}" 2>/dev/null && PROBE_ALIVE="yes"
      log "ARMED: ${VERIFY_OUT} (remote=${REMOTE_SHA}); touched ${MAIN_LOGS}/OVERNIGHT_HALT; launched mm_gap_probe.sh PID=${PROBE_PID} (alive=${PROBE_ALIVE})"
      push_status "Armed via GitHub Approval" "- Approval verified from \`origin/next-steps\` (\`${REMOTE_SHA}\`): \`${VERIFY_OUT}\`
- Created \`${MAIN_LOGS}/OVERNIGHT_HALT\`
- Launched \`scripts/mm_gap_probe.sh\` in background: PID \`${PROBE_PID}\` (alive: \`${PROBE_ALIVE}\`), log: \`${WT_LOGS}/mm_gap_probe.log\`"
      exit 0
    else
      log "CHECK_APPROVAL_INVALID (${REMOTE_SHA}): ${VERIFY_OUT}; NOT arming."
    fi
  else
    log "CHECK_PENDING (${REMOTE_SHA}): no approvals/gap_probe.{approved,rejected} yet."
  fi

  NOW_EPOCH=$(date +%s)
  REM=$((DEADLINE_EPOCH - NOW_EPOCH))
  if [ "${REM}" -le 0 ]; then
    continue
  fi
  if [ "${REM}" -lt "${POLL_SEC}" ]; then
    sleep "${REM}"
  else
    sleep "${POLL_SEC}"
  fi
done
