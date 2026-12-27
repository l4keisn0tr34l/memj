# Seed Watchdog (`scripts/mm_seed_watchdog.sh`) — Review Package for Approval

- **Prepared:** `2026-12-28 05:04:01 IST` (`2026-12-27T23:34:01Z`)
- **Branch / Worktree:** `next-steps` (`/home/aarnav/attjep-next`)
- **Initial mode:** **`REPORT-ONLY`** — takes zero corrective actions and honours zero commands until `origin/next-steps:approvals/watchdog.approved` exists with the exact SHA-256 below.
- **Unmodified invariants verified:**
  - `/home/aarnav/attjep` (main repo), `/home/aarnav/attjep/logs/`, and running jobs untouched.
  - `scripts/mm_gap_probe.sh` sha256 unchanged (`4c31a6f920b0d94651a44c770635dd31f7c1a4d4ca0167f6ab93b0cb6832a926`).
  - `scripts/mm_gap_arm_watcher.sh` sha256 unchanged (`42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc`).
  - Relaunch wrapper block verified **byte-identical** (`1932` bytes) to `scripts/mm_gap_probe.sh` v2.

## Exact SHA-256 & GitHub Control Instructions

```text
c9dc75b095b8c7a059dbaf4eeaa60ca2148de67523722bb31b2d0fdf69f10715  scripts/mm_seed_watchdog.sh
```

- **To APPROVE (enable active recovery + commands):** push `approvals/watchdog.approved` to `origin/next-steps` containing the line above (supports `sha256sum`, `key: value`, `key=value`, or JSON).
- **Commands (honoured ONLY after approval AND ONLY if the command file itself contains the exact SHA-256 above):**
  - `approvals/watchdog_stop` → watchdog exits cleanly without touching any process or file.
  - `approvals/watchdog_relaunch_now` → triggers ONE relaunch (per unique git blob SHA) under the exact same "nothing running" conditions (`mm_gap_probe.sh` not alive, seeds incomplete, immediate `pgrep` + `/proc` scan confirms none of the 5 pipeline processes running, `< 2` relaunches used).
  - Any other file in `approvals/` is ignored.

## Behavior Summary

1. **Starts in `REPORT-ONLY` mode.** Reads `origin/next-steps:approvals/*` via `git fetch origin next-steps` + `git show` only (no merge, no checkout during polling).
2. **Stays completely passive while `mm_gap_probe.sh` (`PID 220207` or any instance) is alive.**
3. **Every 10 minutes (`600 s`) after `mm_gap_probe.sh` exits:**
   - Exits cleanly and reports `"seeds complete"` if `runs_mm/mm_Bh_s2/train_done.json` and `results/mm_test/mm_Bh_s2.json` both exist.
   - Logs healthy and resets stopped counters if any of `pilot_mm.queue`, `pilot_mm.train`, `pilot_mm.test_eval`, `scripts/mm_seed0_post.sh`, or the gap relaunch wrapper (`RESUME_E_BH_SEEDS_1_2`) is running.
   - If NONE are running and seeds are incomplete on **≥ 2 consecutive checks spanning ≥ 20 minutes (`1200 s`)**:
     - Re-checks immediately with `/proc` scan + `pgrep` right before launching (never launches if anything is running).
     - Removes stale `logs/OVERNIGHT_HALT` if present (plus false `.done` markers, restoring `ALLOW_MM_E_BH_SEEDS_1_2` and `PAUSE_GRID`).
     - Launches the **byte-identical** relaunch wrapper from `mm_gap_probe.sh` v2 (`--jobs "E:1,Bh:1,E:2,Bh:2"`, same cwd, env, gates, and end-of-run block).
     - **Hard cap of 2 relaunch attempts total;** after 2 attempts, switches permanently to report-only.
4. **Never touches GPU, code, results, or checkpoints.** Logs every check to `/home/aarnav/attjep-next/logs/mm_seed_watchdog.log`. Pushes `reports/gap_probe_status.md` (serialized via shared `flock`) on every action and at least every **2 hours (`7200 s`)**.
5. **Hard exit deadline:** `2026-12-30 00:00:00 IST` (`2026-12-29T18:30:00Z`, epoch `1798569000`).

---

## Dry-Run Output (`bash scripts/mm_seed_watchdog.sh --dry-run`)

```text
=== WATCHDOG DRY-RUN (self sha256=c9dc75b095b8c7a059dbaf4eeaa60ca2148de67523722bb31b2d0fdf69f10715) ===
  1a. Healthy (unapproved)                         got=HEALTHY                          want=HEALTHY                          PASS
  1b. Healthy (approved)                           got=HEALTHY                          want=HEALTHY                          PASS
  1c. Passive while mm_gap_probe.sh alive          got=PASSIVE_GAP_PROBE_ALIVE          want=PASSIVE_GAP_PROBE_ALIVE          PASS
  2a. All stopped check 1 (0m)                     got=WAIT_STOPPED_THRESHOLD           want=WAIT_STOPPED_THRESHOLD           PASS
  2b. All stopped check 2 (10m < 20m)              got=WAIT_STOPPED_THRESHOLD           want=WAIT_STOPPED_THRESHOLD           PASS
  2c. All stopped check 3 (20m, REPORT-ONLY)       got=REPORT_ONLY_UNAPPROVED_STOPPED   want=REPORT_ONLY_UNAPPROVED_STOPPED   PASS
  2d. All stopped check 3 (20m, approved, #1)      got=AUTO_RELAUNCH                    want=AUTO_RELAUNCH                    PASS
  2e. All stopped check 3 (20m, approved, #2)      got=AUTO_RELAUNCH                    want=AUTO_RELAUNCH                    PASS
  2f. All stopped after 2 relaunches (cap)         got=REPORT_ONLY_MAX_RELAUNCHES       want=REPORT_ONLY_MAX_RELAUNCHES       PASS
  3a. Stale OVERNIGHT_HALT (unapproved)            got=REPORT_ONLY_UNAPPROVED_STOPPED   want=REPORT_ONLY_UNAPPROVED_STOPPED   PASS
  3b. Stale OVERNIGHT_HALT (approved)              got=AUTO_REMOVE_HALT_AND_RELAUNCH    want=AUTO_REMOVE_HALT_AND_RELAUNCH    PASS
  4a. Seeds complete (unapproved)                  got=EXIT_SEEDS_COMPLETE              want=EXIT_SEEDS_COMPLETE              PASS
  4b. Seeds complete (approved)                    got=EXIT_SEEDS_COMPLETE              want=EXIT_SEEDS_COMPLETE              PASS
  5a. watchdog_stop IGNORED when unapproved        got=HEALTHY                          want=HEALTHY                          PASS
  5b. watchdog_stop HONOURED when approved         got=EXIT_STOP_COMMAND                want=EXIT_STOP_COMMAND                PASS
  5c. watchdog_stop HONOURED even while passive    got=EXIT_STOP_COMMAND                want=EXIT_STOP_COMMAND                PASS
  5d. relaunch_now IGNORED when unapproved         got=WAIT_STOPPED_THRESHOLD           want=WAIT_STOPPED_THRESHOLD           PASS
  5e. relaunch_now REFUSED when pipe running       got=CMD_RELAUNCH_REFUSED_RUNNING     want=CMD_RELAUNCH_REFUSED_RUNNING     PASS
  5f. relaunch_now HONOURED when all stopped       got=CMD_RELAUNCH                     want=CMD_RELAUNCH                     PASS
  5g. relaunch_now + stale halt when stopped       got=CMD_REMOVE_HALT_AND_RELAUNCH     want=CMD_REMOVE_HALT_AND_RELAUNCH     PASS
  5h. relaunch_now REFUSED after 2 relaunches      got=CMD_RELAUNCH_REFUSED_MAX         want=CMD_RELAUNCH_REFUSED_MAX         PASS
=== SHA256 PARSER TESTS ===
  6a. sha256sum format valid                       got=OK                               want=OK                               PASS
  6b. key:value format valid                       got=OK                               want=OK                               PASS
  6c. JSON format valid                            got=OK                               want=OK                               PASS
  6d. wrong sha256 rejected                        got=ERR                              want=ERR                              PASS
  6e. wrong filename rejected                      got=ERR                              want=ERR                              PASS
  6f. missing sha256 rejected                      got=ERR                              want=ERR                              PASS
=== ALL WATCHDOG DRY-RUN CHECKS PASSED ===
```

---

## Full Verbatim `scripts/mm_seed_watchdog.sh` (sha256: `c9dc75b095b8c7a059dbaf4eeaa60ca2148de67523722bb31b2d0fdf69f10715`)

```bash
#!/usr/bin/env bash
# Conservative safety-net watchdog for the remaining Memory Maze seeds (E:1, Bh:1, E:2, Bh:2).
#
# Strict invariants:
#   - Starts in REPORT-ONLY mode. Acts ONLY after `origin/next-steps:approvals/watchdog.approved`
#     exists and contains the exact local sha256 of `scripts/mm_seed_watchdog.sh` (read via
#     `git fetch` + `git show` only; never merge or checkout during polling).
#   - Stays completely passive while `mm_gap_probe.sh` (PID 220207 or any instance) is alive.
#   - Polls every 10 minutes (600 s). Hard exit deadline: 2026-12-30 00:00:00 IST (1798569000).
#   - Never touches GPU, code, results, or checkpoints.
#   - Never launches while any of pilot_mm.queue, pilot_mm.train, pilot_mm.test_eval,
#     scripts/mm_seed0_post.sh, or the gap relaunch wrapper is running (re-checked immediately
#     before every relaunch).
#   - Relaunches automatically ONLY after NONE of those processes is running and seeds are
#     incomplete on >= 2 consecutive checks spanning >= 20 minutes (1200 s).
#   - At most 2 relaunch attempts total; after 2 attempts, switches to report-only permanently.
#   - GitHub commands (honoured ONLY after approval AND ONLY if file contains this script's
#     exact sha256): `approvals/watchdog_stop`, `approvals/watchdog_relaunch_now`. All other
#     files are ignored.
#   - Logs every check; pushes `reports/gap_probe_status.md` on every action and at least
#     every 2 hours (7200 s).
#   - Supports `--dry-run` to test the exact decision logic & sha256 verification on simulated states.

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export HOME="${HOME:-/home/aarnav}"

MAIN_REPO="/home/aarnav/attjep"
WORKTREE="/home/aarnav/attjep-next"
PY="${MAIN_REPO}/.venv/bin/python"
MAIN_LOGS="${MAIN_REPO}/logs"
WT_LOGS="${WORKTREE}/logs"
LOG_FILE="${WT_LOGS}/mm_seed_watchdog.log"
STATUS_MD="${WORKTREE}/reports/gap_probe_status.md"
GIT_LOCK="${WT_LOGS}/git_status.lock"
SELF_SCRIPT="${WORKTREE}/scripts/mm_seed_watchdog.sh"

GAP_PROBE_PID=220207
POLL_SEC=600
MIN_STOPPED_CHECKS=2
MIN_STOPPED_ELAPSED_SEC=1200
MAX_RELAUNCHES=2
HEARTBEAT_SEC=7200
# 2026-12-30 00:00:00 IST == 2026-12-29 18:30:00 UTC
DEADLINE_EPOCH=1798569000

mkdir -p "${WT_LOGS}" "$(dirname "${STATUS_MD}")"

ts_ist() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
ts_utc() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
  printf "[%s] %s\n" "$(ts_ist)" "$*" >> "${LOG_FILE}"
}

# Strict sha256 verifier (same parsing rule as mm_gap_arm_watcher.sh):
# accepts sha256sum format, key: value, key=value, or JSON; requires exact 64-hex match
# for mm_seed_watchdog.sh with zero conflicting hashes.
verify_sha_text() {
  local text="$1"
  local expected_sha="$2"
  TEXT_IN="${text}" EXPECTED_SHA="${expected_sha}" "${PY}" - << 'PYEOF'
import json, os, re, sys

text = os.environ["TEXT_IN"]
expected = os.environ["EXPECTED_SHA"].strip().lower()
target = "mm_seed_watchdog.sh"
found = set()

stripped = text.strip()
if stripped.startswith("{"):
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and k.endswith(target) and re.fullmatch(r"[0-9a-fA-F]{64}", v.strip()):
                    found.add(v.strip().lower())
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
    if "mm_seed_watchdog" in line:
        found.add(h)

if len(found) == 0:
    print(f"INVALID: missing sha256 for {target}")
    sys.exit(1)
if len(found) > 1:
    print(f"INVALID: multiple conflicting sha256 values for {target}: {sorted(found)}")
    sys.exit(1)
got = next(iter(found))
if got != expected:
    print(f"INVALID: sha256 mismatch for {target}: file={got} local={expected}")
    sys.exit(1)
print(f"VALID: sha256 match ({expected[:12]}...)")
sys.exit(0)
PYEOF
}

# Pure decision function (shared identically by live loop and --dry-run).
# Inputs:
#   approved (0|1), gap_probe_alive (0|1), seeds_complete (0|1), pipeline_running (0|1),
#   overnight_halt_exists (0|1), consec_stopped (int), stopped_elapsed_sec (int),
#   relaunch_count (int), cmd_stop_valid (0|1), cmd_relaunch_valid (0|1)
# Outputs one of:
#   EXIT_STOP_COMMAND
#   PASSIVE_GAP_PROBE_ALIVE
#   EXIT_SEEDS_COMPLETE
#   CMD_RELAUNCH_REFUSED_RUNNING
#   CMD_RELAUNCH_REFUSED_MAX
#   CMD_REMOVE_HALT_AND_RELAUNCH
#   CMD_RELAUNCH
#   HEALTHY
#   WAIT_STOPPED_THRESHOLD
#   REPORT_ONLY_UNAPPROVED_STOPPED
#   REPORT_ONLY_MAX_RELAUNCHES
#   AUTO_REMOVE_HALT_AND_RELAUNCH
#   AUTO_RELAUNCH
decide_action() {
  local approved="$1"
  local gap_alive="$2"
  local seeds_done="$3"
  local pipe_run="$4"
  local halt_present="$5"
  local consec="$6"
  local elapsed="$7"
  local relaunches="$8"
  local cmd_stop="$9"
  local cmd_relaunch="${10}"

  if [ "${approved}" = "1" ] && [ "${cmd_stop}" = "1" ]; then
    echo "EXIT_STOP_COMMAND"
    return 0
  fi

  if [ "${gap_alive}" = "1" ]; then
    echo "PASSIVE_GAP_PROBE_ALIVE"
    return 0
  fi

  if [ "${seeds_done}" = "1" ]; then
    echo "EXIT_SEEDS_COMPLETE"
    return 0
  fi

  if [ "${approved}" = "1" ] && [ "${cmd_relaunch}" = "1" ]; then
    if [ "${pipe_run}" = "1" ]; then
      echo "CMD_RELAUNCH_REFUSED_RUNNING"
      return 0
    fi
    if [ "${relaunches}" -ge "${MAX_RELAUNCHES}" ]; then
      echo "CMD_RELAUNCH_REFUSED_MAX"
      return 0
    fi
    if [ "${halt_present}" = "1" ]; then
      echo "CMD_REMOVE_HALT_AND_RELAUNCH"
    else
      echo "CMD_RELAUNCH"
    fi
    return 0
  fi

  if [ "${pipe_run}" = "1" ]; then
    echo "HEALTHY"
    return 0
  fi

  if [ "${consec}" -lt "${MIN_STOPPED_CHECKS}" ] || [ "${elapsed}" -lt "${MIN_STOPPED_ELAPSED_SEC}" ]; then
    echo "WAIT_STOPPED_THRESHOLD"
    return 0
  fi

  if [ "${approved}" != "1" ]; then
    echo "REPORT_ONLY_UNAPPROVED_STOPPED"
    return 0
  fi

  if [ "${relaunches}" -ge "${MAX_RELAUNCHES}" ]; then
    echo "REPORT_ONLY_MAX_RELAUNCHES"
    return 0
  fi

  if [ "${halt_present}" = "1" ]; then
    echo "AUTO_REMOVE_HALT_AND_RELAUNCH"
  else
    echo "AUTO_RELAUNCH"
  fi
}

if [ "${1:-}" = "--dry-run" ]; then
  TEST_SHA=$(sha256sum "${SELF_SCRIPT}" | awk '{print $1}')
  BAD_SHA="0000000000000000000000000000000000000000000000000000000000000000"
  echo "=== WATCHDOG DRY-RUN (self sha256=${TEST_SHA}) ==="

  check_eq() {
    local label="$1" got="$2" want="$3"
    printf "  %-48s got=%-32s want=%-32s " "${label}" "${got}" "${want}"
    if [ "${got}" = "${want}" ]; then
      echo "PASS"
    else
      echo "FAIL"
      exit 1
    fi
  }

  # 1. Healthy
  check_eq "1a. Healthy (unapproved)" "$(decide_action 0 0 0 1 0 0 0 0 0 0)" "HEALTHY"
  check_eq "1b. Healthy (approved)" "$(decide_action 1 0 0 1 0 0 0 0 0 0)" "HEALTHY"
  check_eq "1c. Passive while mm_gap_probe.sh alive" "$(decide_action 1 1 0 0 1 3 1800 0 0 1)" "PASSIVE_GAP_PROBE_ALIVE"

  # 2. All stopped progression (10-min ticks: check 1 @0m, check 2 @10m, check 3 @20m)
  check_eq "2a. All stopped check 1 (0m)" "$(decide_action 1 0 0 0 0 1 0 0 0 0)" "WAIT_STOPPED_THRESHOLD"
  check_eq "2b. All stopped check 2 (10m < 20m)" "$(decide_action 1 0 0 0 0 2 600 0 0 0)" "WAIT_STOPPED_THRESHOLD"
  check_eq "2c. All stopped check 3 (20m, REPORT-ONLY)" "$(decide_action 0 0 0 0 0 3 1200 0 0 0)" "REPORT_ONLY_UNAPPROVED_STOPPED"
  check_eq "2d. All stopped check 3 (20m, approved, #1)" "$(decide_action 1 0 0 0 0 3 1200 0 0 0)" "AUTO_RELAUNCH"
  check_eq "2e. All stopped check 3 (20m, approved, #2)" "$(decide_action 1 0 0 0 0 3 1200 1 0 0)" "AUTO_RELAUNCH"
  check_eq "2f. All stopped after 2 relaunches (cap)" "$(decide_action 1 0 0 0 0 3 1200 2 0 0)" "REPORT_ONLY_MAX_RELAUNCHES"

  # 3. Stale OVERNIGHT_HALT
  check_eq "3a. Stale OVERNIGHT_HALT (unapproved)" "$(decide_action 0 0 0 0 1 3 1200 0 0 0)" "REPORT_ONLY_UNAPPROVED_STOPPED"
  check_eq "3b. Stale OVERNIGHT_HALT (approved)" "$(decide_action 1 0 0 0 1 3 1200 0 0 0)" "AUTO_REMOVE_HALT_AND_RELAUNCH"

  # 4. Seeds complete
  check_eq "4a. Seeds complete (unapproved)" "$(decide_action 0 0 1 0 0 0 0 0 0 0)" "EXIT_SEEDS_COMPLETE"
  check_eq "4b. Seeds complete (approved)" "$(decide_action 1 0 1 0 0 0 0 0 0 0)" "EXIT_SEEDS_COMPLETE"

  # 5. Command files (watchdog_stop & watchdog_relaunch_now + sha256 parser)
  check_eq "5a. watchdog_stop IGNORED when unapproved" "$(decide_action 0 0 0 1 0 0 0 0 1 0)" "HEALTHY"
  check_eq "5b. watchdog_stop HONOURED when approved" "$(decide_action 1 0 0 1 0 0 0 0 1 0)" "EXIT_STOP_COMMAND"
  check_eq "5c. watchdog_stop HONOURED even while passive" "$(decide_action 1 1 0 0 1 0 0 0 1 0)" "EXIT_STOP_COMMAND"
  check_eq "5d. relaunch_now IGNORED when unapproved" "$(decide_action 0 0 0 0 0 1 0 0 0 1)" "WAIT_STOPPED_THRESHOLD"
  check_eq "5e. relaunch_now REFUSED when pipe running" "$(decide_action 1 0 0 1 0 0 0 0 0 1)" "CMD_RELAUNCH_REFUSED_RUNNING"
  check_eq "5f. relaunch_now HONOURED when all stopped" "$(decide_action 1 0 0 0 0 1 0 0 0 1)" "CMD_RELAUNCH"
  check_eq "5g. relaunch_now + stale halt when stopped" "$(decide_action 1 0 0 0 1 1 0 0 0 1)" "CMD_REMOVE_HALT_AND_RELAUNCH"
  check_eq "5h. relaunch_now REFUSED after 2 relaunches" "$(decide_action 1 0 0 0 0 1 0 2 0 1)" "CMD_RELAUNCH_REFUSED_MAX"

  echo "=== SHA256 PARSER TESTS ==="
  v1=$(verify_sha_text "${TEST_SHA}  scripts/mm_seed_watchdog.sh" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6a. sha256sum format valid" "${v1##*$'\n'}" "OK"
  v2=$(verify_sha_text "mm_seed_watchdog.sh: ${TEST_SHA}" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6b. key:value format valid" "${v2##*$'\n'}" "OK"
  v3=$(verify_sha_text "{\"scripts/mm_seed_watchdog.sh\": \"${TEST_SHA}\"}" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6c. JSON format valid" "${v3##*$'\n'}" "OK"
  v4=$(verify_sha_text "${BAD_SHA}  scripts/mm_seed_watchdog.sh" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6d. wrong sha256 rejected" "${v4##*$'\n'}" "ERR"
  v5=$(verify_sha_text "${TEST_SHA}  scripts/other_script.sh" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6e. wrong filename rejected" "${v5##*$'\n'}" "ERR"
  v6=$(verify_sha_text "# comment only" "${TEST_SHA}" && echo OK || echo ERR)
  check_eq "6f. missing sha256 rejected" "${v6##*$'\n'}" "ERR"

  echo "=== ALL WATCHDOG DRY-RUN CHECKS PASSED ==="
  exit 0
fi

# Detect whether mm_gap_probe.sh (PID 220207 or any live instance) is running.
detect_gap_probe() {
  WATCHDOG_PID="$$" GAP_PID="${GAP_PROBE_PID}" "${PY}" - << 'PYEOF'
import os

me = {int(os.environ["WATCHDOG_PID"]), os.getpid(), os.getppid()}
gap_pid = int(os.environ["GAP_PID"])
found = []

for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in me:
        continue
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        if not raw:
            continue
        cmd = " ".join(x.decode("utf-8", "replace") for x in raw.split(b"\x00") if x)
    except OSError:
        continue
    if "mm_seed_watchdog" in cmd:
        continue
    if (pid == gap_pid and "mm_gap_probe" in cmd) or "scripts/mm_gap_probe.sh" in cmd:
        found.append(f"{pid}:{cmd[:140]}")

print("\n".join(found))
PYEOF
}

# Detect whether ANY of the 5 approved pipeline processes is running:
#   pilot_mm.queue, pilot_mm.train, pilot_mm.test_eval, scripts/mm_seed0_post.sh, gap relaunch wrapper.
detect_pipeline_procs() {
  WATCHDOG_PID="$$" "${PY}" - << 'PYEOF'
import os

me = {int(os.environ["WATCHDOG_PID"]), os.getpid(), os.getppid()}
needles = (
    "pilot_mm.queue",
    "pilot_mm.train",
    "pilot_mm.test_eval",
    "scripts/mm_seed0_post.sh",
    "RESUME_E_BH_SEEDS_1_2",
)
found = []

for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in me:
        continue
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        if not raw:
            continue
        cmd = " ".join(x.decode("utf-8", "replace") for x in raw.split(b"\x00") if x)
    except OSError:
        continue
    if "mm_seed_watchdog" in cmd:
        continue
    if any(n in cmd for n in needles):
        found.append(f"{pid}:{cmd[:140]}")

print("\n".join(found))
PYEOF
}

# Safely append a status update to reports/gap_probe_status.md and push to origin/next-steps.
# Serialized via flock; never modifies scripts/ or pilot_mm/; never fails the watchdog loop.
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
        git commit -m "watchdog status: ${title}" >/dev/null 2>&1 || true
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

# Execute relaunch ONLY after immediate re-check confirms nothing is running.
# Uses the byte-identical relaunch wrapper from scripts/mm_gap_probe.sh v2.
do_relaunch() {
  local reason="$1"
  local remove_halt="$2"

  # Immediate pre-relaunch re-check with pgrep & /proc scan
  local pre_gap pre_pipe
  pre_gap=$(detect_gap_probe || true)
  pre_pipe=$(detect_pipeline_procs || true)
  if [ -n "${pre_gap}" ] || [ -n "${pre_pipe}" ] \
     || pgrep -f "pilot_mm\.queue|pilot_mm\.train|pilot_mm\.test_eval|scripts/mm_seed0_post\.sh|RESUME_E_BH_SEEDS_1_2|scripts/mm_gap_probe\.sh" >/dev/null 2>&1; then
    log "RELAUNCH_ABORTED_LIVE_PROC (reason=${reason}): detected live process right before launch (gap='${pre_gap}', pipe='${pre_pipe}')."
    push_status "Watchdog: Relaunch Aborted (Process Appeared)" "- Trigger: \`${reason}\`
- Immediate pre-relaunch check found a live process; refused to launch.
- gap_probe: \`${pre_gap:-none}\`
- pipeline: \`${pre_pipe:-none}\`"
    return 1
  fi

  if [ "${remove_halt}" = "1" ] && [ -f "${MAIN_LOGS}/OVERNIGHT_HALT" ]; then
    rm -f "${MAIN_LOGS}/OVERNIGHT_HALT"
    log "Removed stale ${MAIN_LOGS}/OVERNIGHT_HALT prior to relaunch."
  fi
  # Clean false completion markers and restore gate markers (same as mm_gap_probe.sh restore_logs_markers)
  rm -f "${MAIN_LOGS}/mm_e_bh_seeds12.done" "${MAIN_LOGS}/mm_overnight.done"
  touch "${MAIN_LOGS}/ALLOW_MM_E_BH_SEEDS_1_2" "${MAIN_LOGS}/PAUSE_GRID"

  # Byte-identical relaunch wrapper from scripts/mm_gap_probe.sh v2:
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
  local rpid=$!
  RELAUNCH_COUNT=$((RELAUNCH_COUNT + 1))
  CONSEC_STOPPED=0
  FIRST_STOPPED_EPOCH=0
  log "RELAUNCH_TRIGGERED (#${RELAUNCH_COUNT}/${MAX_RELAUNCHES}, reason=${reason}, remove_halt=${remove_halt}, wrapper_pid=${rpid})"
  push_status "Watchdog: Relaunch #${RELAUNCH_COUNT}/${MAX_RELAUNCHES}" "- Trigger: \`${reason}\`
- Stale \`OVERNIGHT_HALT\` removed: \`${remove_halt}\`
- Launched byte-identical \`mm_gap_probe.sh\` v2 relaunch wrapper (\`--jobs E:1,Bh:1,E:2,Bh:2\`), PID \`${rpid}\`.
- Relaunch attempts used: \`${RELAUNCH_COUNT}/${MAX_RELAUNCHES}\`."
  LAST_HEARTBEAT_EPOCH=$(date +%s)
  return 0
}

# =====================================================================
# MAIN LOOP
# =====================================================================
APPROVED=0
CONSEC_STOPPED=0
FIRST_STOPPED_EPOCH=0
RELAUNCH_COUNT=0
LAST_RELAUNCH_CMD_BLOB=""
REPORTED_UNAPPROVED_STOPPED=0
LAST_HEARTBEAT_EPOCH=$(date +%s)
LOCAL_SHA=$(sha256sum "${SELF_SCRIPT}" | awk '{print $1}')

log "WATCHDOG_START pid=$$ mode=REPORT_ONLY sha256=${LOCAL_SHA} gap_probe_pid=${GAP_PROBE_PID} deadline_epoch=${DEADLINE_EPOCH} (2026-12-30 00:00:00 IST)"

while true; do
  NOW_EPOCH=$(date +%s)

  if [ "${NOW_EPOCH}" -ge "${DEADLINE_EPOCH}" ]; then
    log "EXIT_DEADLINE: reached 2026-12-30 00:00:00 IST; exiting cleanly."
    push_status "Watchdog: Exited at Deadline (2026-12-30 00:00 IST)" "- Reached hard cutoff \`2026-12-30 00:00:00 IST\`.
- Mode: \`$([ "${APPROVED}" = "1" ] && echo APPROVED || echo REPORT_ONLY)\`, relaunches used: \`${RELAUNCH_COUNT}/${MAX_RELAUNCHES}\`."
    exit 0
  fi

  # 1. Fetch remote ref ONLY (never merge or checkout)
  FETCH_OK=0
  if git -C "${WORKTREE}" fetch origin next-steps >/dev/null 2>&1; then
    FETCH_OK=1
  else
    log "WARN: git fetch origin next-steps failed; continuing check with existing approval state (approved=${APPROVED})."
  fi

  CUR_SHA=$(sha256sum "${SELF_SCRIPT}" | awk '{print $1}')
  CMD_STOP_VALID=0
  CMD_RELAUNCH_VALID=0
  CMD_RELAUNCH_BLOB=""

  if [ "${FETCH_OK}" = "1" ]; then
    # Check approval file (once approved, stays approved only while sha256 still matches)
    if [ "${APPROVED}" = "0" ] && git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/watchdog.approved 2>/dev/null; then
      APP_TXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/watchdog.approved 2>/dev/null || true)
      if VER_MSG=$(verify_sha_text "${APP_TXT}" "${CUR_SHA}"); then
        APPROVED=1
        REMOTE_HEAD=$(git -C "${WORKTREE}" rev-parse --short origin/next-steps 2>/dev/null || echo "unknown")
        log "APPROVAL_GRANTED (${REMOTE_HEAD}): ${VER_MSG}; switching from REPORT_ONLY to ACTIVE mode."
        push_status "Watchdog: Approved & Active" "- Verified \`origin/next-steps:approvals/watchdog.approved\` (\`${REMOTE_HEAD}\`): \`${VER_MSG}\`.
- Mode transitioned from \`REPORT_ONLY\` to \`ACTIVE\` (passive while \`mm_gap_probe.sh\` is alive; max ${MAX_RELAUNCHES} relaunches)."
        LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      else
        log "APPROVAL_INVALID: ${VER_MSG}; remaining in REPORT_ONLY mode."
      fi
    fi

    # Check GitHub commands ONLY when approved
    if [ "${APPROVED}" = "1" ]; then
      if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/watchdog_stop 2>/dev/null; then
        STOP_TXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/watchdog_stop 2>/dev/null || true)
        if verify_sha_text "${STOP_TXT}" "${CUR_SHA}" >/dev/null 2>&1; then
          CMD_STOP_VALID=1
        else
          log "CMD_IGNORED: approvals/watchdog_stop present but sha256 did not match."
        fi
      fi

      if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/watchdog_relaunch_now 2>/dev/null; then
        CMD_RELAUNCH_BLOB=$(git -C "${WORKTREE}" rev-parse origin/next-steps:approvals/watchdog_relaunch_now 2>/dev/null || true)
        if [ -n "${CMD_RELAUNCH_BLOB}" ] && [ "${CMD_RELAUNCH_BLOB}" != "${LAST_RELAUNCH_CMD_BLOB}" ]; then
          REL_TXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/watchdog_relaunch_now 2>/dev/null || true)
          if verify_sha_text "${REL_TXT}" "${CUR_SHA}" >/dev/null 2>&1; then
            CMD_RELAUNCH_VALID=1
          else
            log "CMD_IGNORED: approvals/watchdog_relaunch_now present but sha256 did not match."
          fi
        fi
      fi
    fi
  fi

  # 2. Gather live local state (read-only)
  GAP_PROCS=$(detect_gap_probe || true)
  PIPE_PROCS=$(detect_pipeline_procs || true)
  GAP_ALIVE=0; [ -n "${GAP_PROCS}" ] && GAP_ALIVE=1
  PIPE_RUN=0; [ -n "${PIPE_PROCS}" ] && PIPE_RUN=1
  SEEDS_DONE=0
  if [ -f "${MAIN_REPO}/runs_mm/mm_Bh_s2/train_done.json" ] && [ -f "${MAIN_REPO}/results/mm_test/mm_Bh_s2.json" ]; then
    SEEDS_DONE=1
  fi
  HALT_PRESENT=0; [ -f "${MAIN_LOGS}/OVERNIGHT_HALT" ] && HALT_PRESENT=1

  # Update consecutive stopped counters
  if [ "${GAP_ALIVE}" = "1" ] || [ "${SEEDS_DONE}" = "1" ] || [ "${PIPE_RUN}" = "1" ]; then
    CONSEC_STOPPED=0
    FIRST_STOPPED_EPOCH=0
    STOPPED_ELAPSED=0
    REPORTED_UNAPPROVED_STOPPED=0
  else
    CONSEC_STOPPED=$((CONSEC_STOPPED + 1))
    if [ "${FIRST_STOPPED_EPOCH}" = "0" ]; then
      FIRST_STOPPED_EPOCH="${NOW_EPOCH}"
    fi
    STOPPED_ELAPSED=$((NOW_EPOCH - FIRST_STOPPED_EPOCH))
  fi

  ACTION=$(decide_action \
    "${APPROVED}" "${GAP_ALIVE}" "${SEEDS_DONE}" "${PIPE_RUN}" "${HALT_PRESENT}" \
    "${CONSEC_STOPPED}" "${STOPPED_ELAPSED}" "${RELAUNCH_COUNT}" \
    "${CMD_STOP_VALID}" "${CMD_RELAUNCH_VALID}")

  MODE_STR=$([ "${APPROVED}" = "1" ] && echo "ACTIVE" || echo "REPORT_ONLY")
  log "CHECK mode=${MODE_STR} action=${ACTION} gap_alive=${GAP_ALIVE} seeds_done=${SEEDS_DONE} pipe_run=${PIPE_RUN} halt=${HALT_PRESENT} consec=${CONSEC_STOPPED} elapsed=${STOPPED_ELAPSED}s relaunches=${RELAUNCH_COUNT}/${MAX_RELAUNCHES}"

  case "${ACTION}" in
    EXIT_STOP_COMMAND)
      log "EXIT_STOP_COMMAND: valid approvals/watchdog_stop received; exiting cleanly."
      push_status "Watchdog: Stopped via GitHub Command" "- Honoured verified \`approvals/watchdog_stop\`.
- Exited cleanly without touching running jobs or logs."
      exit 0
      ;;
    PASSIVE_GAP_PROBE_ALIVE)
      ;;
    EXIT_SEEDS_COMPLETE)
      log "EXIT_SEEDS_COMPLETE: mm_Bh_s2 train_done.json and test_eval JSON exist; seeds complete."
      push_status "Watchdog: Seeds Complete" "- Verified \`runs_mm/mm_Bh_s2/train_done.json\` and \`results/mm_test/mm_Bh_s2.json\` exist.
- All approved seeds (\`E:1, Bh:1, E:2, Bh:2\`) are complete. Watchdog exiting cleanly."
      exit 0
      ;;
    CMD_RELAUNCH_REFUSED_RUNNING)
      LAST_RELAUNCH_CMD_BLOB="${CMD_RELAUNCH_BLOB}"
      log "CMD_RELAUNCH_REFUSED_RUNNING: approvals/watchdog_relaunch_now refused because pipeline is running (${PIPE_PROCS})."
      push_status "Watchdog: watchdog_relaunch_now Refused (Running)" "- Verified \`approvals/watchdog_relaunch_now\` (blob \`${CMD_RELAUNCH_BLOB:0:12}\`), but pipeline process(es) are running:
\`\`\`
${PIPE_PROCS}
\`\`\`
- Refused to relaunch."
      LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      ;;
    CMD_RELAUNCH_REFUSED_MAX)
      LAST_RELAUNCH_CMD_BLOB="${CMD_RELAUNCH_BLOB}"
      log "CMD_RELAUNCH_REFUSED_MAX: approvals/watchdog_relaunch_now refused (max ${MAX_RELAUNCHES} relaunches reached)."
      push_status "Watchdog: watchdog_relaunch_now Refused (Max Relaunches)" "- Refused \`approvals/watchdog_relaunch_now\`: already used \`${RELAUNCH_COUNT}/${MAX_RELAUNCHES}\` relaunch attempts."
      LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      ;;
    CMD_REMOVE_HALT_AND_RELAUNCH)
      LAST_RELAUNCH_CMD_BLOB="${CMD_RELAUNCH_BLOB}"
      do_relaunch "github_command:watchdog_relaunch_now" "1" || true
      ;;
    CMD_RELAUNCH)
      LAST_RELAUNCH_CMD_BLOB="${CMD_RELAUNCH_BLOB}"
      do_relaunch "github_command:watchdog_relaunch_now" "0" || true
      ;;
    HEALTHY)
      ;;
    WAIT_STOPPED_THRESHOLD)
      if [ "${CONSEC_STOPPED}" = "1" ]; then
        push_status "Watchdog: Pipeline Not Running (Check 1 — Watching)" "- Mode: \`${MODE_STR}\`, \`OVERNIGHT_HALT=${HALT_PRESENT}\`, \`gap_probe_alive=0\`, \`seeds_done=0\`.
- First stopped check observed; waiting for >= ${MIN_STOPPED_CHECKS} consecutive checks spanning >= $((MIN_STOPPED_ELAPSED_SEC/60)) min before acting."
        LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      fi
      ;;
    REPORT_ONLY_UNAPPROVED_STOPPED)
      if [ "${REPORTED_UNAPPROVED_STOPPED}" = "0" ]; then
        REPORTED_UNAPPROVED_STOPPED=1
        push_status "Watchdog: REPORT-ONLY Alert (Seeds Incomplete & Stopped >= 20m)" "- Mode is \`REPORT_ONLY\` (no valid \`approvals/watchdog.approved\`).
- Pipeline has been stopped for \`${CONSEC_STOPPED}\` consecutive checks (\`${STOPPED_ELAPSED}s\`), \`OVERNIGHT_HALT=${HALT_PRESENT}\`.
- Taking NO action until approved."
        LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      fi
      ;;
    REPORT_ONLY_MAX_RELAUNCHES)
      if [ $((NOW_EPOCH - LAST_HEARTBEAT_EPOCH)) -ge "${HEARTBEAT_SEC}" ]; then
        push_status "Watchdog: Max Relaunches Reached — Report-Only" "- Pipeline stopped (\`${CONSEC_STOPPED}\` checks, \`${STOPPED_ELAPSED}s\`), \`OVERNIGHT_HALT=${HALT_PRESENT}\`.
- Already used \`${RELAUNCH_COUNT}/${MAX_RELAUNCHES}\` relaunch attempts; taking NO further action."
        LAST_HEARTBEAT_EPOCH="${NOW_EPOCH}"
      fi
      ;;
    AUTO_REMOVE_HALT_AND_RELAUNCH)
      do_relaunch "auto_stopped_${CONSEC_STOPPED}_checks_${STOPPED_ELAPSED}s" "1" || true
      ;;
    AUTO_RELAUNCH)
      do_relaunch "auto_stopped_${CONSEC_STOPPED}_checks_${STOPPED_ELAPSED}s" "0" || true
      ;;
  esac

  # Periodic 2-hour heartbeat push
  NOW_AFTER=$(date +%s)
  if [ $((NOW_AFTER - LAST_HEARTBEAT_EPOCH)) -ge "${HEARTBEAT_SEC}" ]; then
    push_status "Watchdog Heartbeat (${MODE_STR})" "- Action: \`${ACTION}\`
- \`gap_probe_alive=${GAP_ALIVE}\`, \`pipe_run=${PIPE_RUN}\`, \`seeds_done=${SEEDS_DONE}\`, \`OVERNIGHT_HALT=${HALT_PRESENT}\`
- Relaunches used: \`${RELAUNCH_COUNT}/${MAX_RELAUNCHES}\`
- Active procs:
\`\`\`
${GAP_PROCS:+gap_probe: ${GAP_PROCS}
}${PIPE_PROCS:-<none>}
\`\`\`"
    LAST_HEARTBEAT_EPOCH="${NOW_AFTER}"
  fi

  # Sleep until next 10-min check (or exact deadline)
  REM=$((DEADLINE_EPOCH - $(date +%s)))
  if [ "${REM}" -le 0 ]; then
    continue
  fi
  if [ "${REM}" -lt "${POLL_SEC}" ]; then
    sleep "${REM}"
  else
    sleep "${POLL_SEC}"
  fi
done
```
