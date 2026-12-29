# Gap-Execution Fixed Official MapProbe — Live Status Log

- **Initialized:** `2026-12-28 04:47:27 IST` (`2026-12-27T23:17:27Z`)
- **State:** `WAITING_FOR_GITHUB_APPROVAL` (NOT armed; `logs/OVERNIGHT_HALT` absent)
- **Approval window:** until `2026-12-28 07:30:00 IST` (`2026-12-28T02:00:00Z`)
- **Review document:** [`reports/gap_probe_review.md`](gap_probe_review.md)
- **Locked script SHA-256s:**
  - `scripts/mm_gap_probe.sh`: `408638198917b0bab848b463410a2f50861406299487fa0dde48377456b980e9`
  - `scripts/mm_gap_arm_watcher.sh`: `42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc`

## Not Armed — Rejected via GitHub (2026-12-28 04:51:53 IST / 2026-12-27T23:21:53Z)

- Found `approvals/gap_probe.rejected` on `origin/next-steps` (`fc37b685b332b50bf30316d725ca5d35f8d04b63`).
- Watcher exited cleanly without touching `logs/OVERNIGHT_HALT` or the queue.
- Rejection file contents:
```
REJECTED by Claude (review of f9d73c8), 2026-12-28 ~04:55 IST.
Reviewed: mm_gap_probe.sh sha256 408638198917b0bab848b463410a2f50861406299487fa0dde48377456b980e9
          mm_gap_arm_watcher.sh sha256 42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc
Most of the design is correct (halt behaviour, marker restore, relaunch command matches the recorded one, EXIT trap also fires on SIGTERM).
Two failure paths can leave the remaining seeds NOT running, which is not acceptable:
1. ABNORMAL-EXIT BRANCH LOSES SEEDS: if E s1 crashes (the queue re-queues it, then the halt clears pending) or its test_eval fails twice (no post_done), the queue exits, the script removes OVERNIGHT_HALT and exits WITHOUT relaunching. Without the halt, the queue would have retried E s1 / continued to Bh s1. Fix: in that branch, skip the probe but still restore markers and relaunch.
2. NO TIMEOUT ON THE WAIT: if any process matching the pgrep patterns lingers after E s1 is complete and the queue has exited, the loop waits forever with the queue stopped. Fix: if E s1 is complete and pilot_mm.queue has exited but the wait condition still isn't met after 45 minutes, skip the probe, restore and relaunch, and report.
Also: relaunch with the ORIGINAL job list "E:1,Bh:1,E:2,Bh:2" in every path (the queue skips jobs with train_done.json and re-runs a missing post for finished jobs), so the relaunch is identical to the recorded command and also covers a crashed or un-posted E s1.
Note in the status report that the halted wrapper writes COMPLETED_STOPPED to STATUS_MORNING.md, which is expected and gets corrected by the relaunch.
```

## v2 Review Pushed — Waiting for GitHub Approval (2026-12-28 04:55:52 IST / 2026-12-27T23:25:52Z)

- Archived v1 rejection to `approvals/history/gap_probe_v1.rejected`.
- Updated `scripts/mm_gap_probe.sh` with the 4 requested fixes (`scripts/mm_gap_arm_watcher.sh` byte-identical to v1).
- State: `WAITING_FOR_GITHUB_APPROVAL` (NOT armed; `logs/OVERNIGHT_HALT` absent).
- v2 SHA-256s:
  - `scripts/mm_gap_probe.sh`: `4c31a6f920b0d94651a44c770635dd31f7c1a4d4ca0167f6ab93b0cb6832a926`
  - `scripts/mm_gap_arm_watcher.sh`: `42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc`

## Armed via GitHub Approval (2026-12-28 04:57:47 IST / 2026-12-27T23:27:47Z)

- Approval verified from `origin/next-steps` (`d55f8114b823dd34d4c4e889da7abc03d6ee9f77`): `VALID: both sha256 match (4c31a6f920b0..., 42d408e49de6...)`
- Created `/home/aarnav/attjep/logs/OVERNIGHT_HALT`
- Launched `scripts/mm_gap_probe.sh` in background: PID `220207` (alive: `yes`), log: `/home/aarnav/attjep-next/logs/mm_gap_probe.log`

## Watchdog: Approved & Active (2026-12-28 05:17:37 IST / 2026-12-27T23:47:37Z)

- Verified `origin/next-steps:approvals/watchdog.approved` (`b5134a0`): `VALID: sha256 match (c9dc75b095b8...)`.
- Mode transitioned from `REPORT_ONLY` to `ACTIVE` (passive while `mm_gap_probe.sh` is alive; max 2 relaunches).

## Watchdog Heartbeat (ACTIVE) (2026-12-28 07:21:20 IST / 2026-12-28T01:51:20Z)

- Action: `PASSIVE_GAP_PROBE_ALIVE`
- `gap_probe_alive=1`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=1`
- Relaunches used: `0/2`
- Active procs:
```
gap_probe: 220207:bash /home/aarnav/attjep-next/scripts/mm_gap_probe.sh
207497:bash scripts/mm_seed0_post.sh
214868:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
214869:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 1 --steps 50000 --lm 0 --out runs_mm
214898:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 1 --steps 50000 --lm 0 --out runs_mm
214899:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 1 --steps 50000 --lm 0 --out runs_mm
214900:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 1 --steps 50000 --lm 0 --out runs_mm
214901:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## E s1 Finished & Queue Halted (2026-12-28 08:12:37 IST / 2026-12-28T02:42:37Z)

- Verified `runs_mm/mm_E_s1/ckpt_final.pt`, `train_done.json`, `results/mm_test/mm_E_s1.json`, and `post_done`.
- Confirmed `pilot_mm.queue`, `mm_seed0_post.sh`, and `mm_stop_after_seed0.sh` all exited cleanly with no `Bh s1` started.
- Note: the halted wrapper wrote `COMPLETED_STOPPED` to `STATUS_MORNING.md`; this is expected and gets corrected by the relaunch.
- `RESTORE_NEEDED=1` armed; proceeding to GPU check and fixed MapProbe pilots.

## 50k Pilot Guard PASSED (2026-12-28 08:54:15 IST / 2026-12-28T03:24:15Z)

- **50k Guard Verdict:** **PASS (both A s0 & G s0 passed — running remaining 7 models)**
- **mm_A_s0** ([h_t (192), z_t (256)], 448d, 19.8 min): val walls acc@40k=84.45%, acc@50k=84.45%, max=84.45%, delta=+0.003 pp, drop_from_max=0.002 pp -> **PASS** (eval all: walls 84.37%, obj MSE 12.59)
  - val curve: 2k:81.12%, 6k:83.14%, 10k:83.66%, 20k:84.07%, 30k:84.33%, 40k:84.45%, 46k:84.42%, 50k:84.45%
- **mm_G_s0** ([gru_h0..h2 (1080), z_t (256)], 1336d, 21.2 min): val walls acc@40k=85.74%, acc@50k=85.79%, max=85.79%, delta=+0.050 pp, drop_from_max=0.000 pp -> **PASS** (eval all: walls 85.66%, obj MSE 12.33)
  - val curve: 2k:81.26%, 6k:84.18%, 10k:84.83%, 20k:85.36%, 30k:85.63%, 40k:85.74%, 46k:85.73%, 50k:85.79%

## Watchdog Heartbeat (ACTIVE) (2026-12-28 09:25:02 IST / 2026-12-28T03:55:02Z)

- Action: `PASSIVE_GAP_PROBE_ALIVE`
- `gap_probe_alive=1`, `pipe_run=0`, `seeds_done=0`, `OVERNIGHT_HALT=1`
- Relaunches used: `0/2`
- Active procs:
```
gap_probe: 220207:bash /home/aarnav/attjep-next/scripts/mm_gap_probe.sh
228957:bash /home/aarnav/attjep-next/scripts/mm_gap_probe.sh
<none>
```

## All 9 Fixed MapProbes Complete (2026-12-28 11:13:34 IST / 2026-12-28T05:43:34Z)

- **50k Guard Verdict:** **PASS (both A s0 & G s0 passed — running remaining 7 models)**
- **mm_A_s0** ([h_t (192), z_t (256)], 448d, 19.8 min): val walls acc@40k=84.45%, acc@50k=84.45%, max=84.45%, delta=+0.003 pp, drop_from_max=0.002 pp -> **PASS** (eval all: walls 84.37%, obj MSE 12.59)
  - val curve: 2k:81.12%, 6k:83.14%, 10k:83.66%, 20k:84.07%, 30k:84.33%, 40k:84.45%, 46k:84.42%, 50k:84.45%
- **mm_G_s0** ([gru_h0..h2 (1080), z_t (256)], 1336d, 21.2 min): val walls acc@40k=85.74%, acc@50k=85.79%, max=85.79%, delta=+0.050 pp, drop_from_max=0.000 pp -> **PASS** (eval all: walls 85.66%, obj MSE 12.33)
  - val curve: 2k:81.26%, 6k:84.18%, 10k:84.83%, 20k:85.36%, 30k:85.63%, 40k:85.74%, 46k:85.73%, 50k:85.79%

### All 9 Seed-0 Models (`results/mm_mapprobe_fixed/mm_probe_table_fixed.md`)

| Variant | State dim | Steps | Walls Acc all (%) | Seen (%) | Unseen (%) | Objects MSE all | Seen MSE | Unseen MSE | Time (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A window (ours) | 448 | 50k | 84.37 | 85.98 | 83.68 | 12.59 | 12.01 | 12.83 | 19.8 |
| B learned pose (ours) | 448 | 50k | 84.39 | 86.00 | 83.71 | 12.49 | 11.92 | 12.74 | 19.9 |
| D oracle (ours) | 448 | 50k | 84.45 | 86.05 | 83.77 | 12.60 | 12.02 | 12.85 | 20.0 |
| Geom frustum pose+FOV (ours) | 448 | 50k | 84.34 | 85.94 | 83.66 | 12.50 | 11.94 | 12.74 | 20.0 |
| Bc content-only scorer (ours) | 448 | 50k | 84.35 | 85.96 | 83.66 | 12.57 | 12.00 | 12.81 | 19.9 |
| Bh content-only soft-to-hard (ours) | 448 | 50k | 84.41 | 86.00 | 83.73 | 12.50 | 11.94 | 12.74 | 19.9 |
| E random (ours) | 448 | 50k | 84.34 | 85.95 | 83.66 | 12.53 | 11.97 | 12.77 | 19.1 |
| C full history (ours) | 448 | 50k | 84.46 | 86.05 | 83.78 | 12.49 | 11.92 | 12.73 | 19.6 |
| G GRU (ours) | 1336 | 50k | 85.66 | 87.26 | 84.97 | 12.33 | 11.74 | 12.58 | 21.2 |

## Restore & Relaunch Verified (2026-12-28 11:14:16 IST / 2026-12-28T05:44:16Z)

- Probe phase status: `ALL_9_PROBES_DONE` (exit rc=0)
- Markers restored in `/home/aarnav/attjep/logs`: removed `OVERNIGHT_HALT`, `mm_e_bh_seeds12.done`, `mm_overnight.done`; restored `ALLOW_MM_E_BH_SEEDS_1_2` and `PAUSE_GRID`.
- Relaunch wrapper PID: `229985` (job list: `E:1,Bh:1,E:2,Bh:2`; `STATUS_MORNING.md` reset from `COMPLETED_STOPPED` to `RUNNING`)
- Verified `pilot_mm.train` running: **`Bh s1`** (PID `230005`, after 10s)
  - cmdline: `/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm `
- Verification / `meta.json` diff:
META_DIFF_EXACT_MATCH: only name, seed, and args.seed differ:
  - `args.seed`: s0=0 vs s1=1
  - `name`: s0='mm_Bh_s0' vs s1='mm_Bh_s1'
  - `seed`: s0=0 vs s1=1

### Fixed MapProbe Results Summary
| Variant | State dim | Steps | Walls Acc all (%) | Seen (%) | Unseen (%) | Objects MSE all | Seen MSE | Unseen MSE | Time (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A window (ours) | 448 | 50k | 84.37 | 85.98 | 83.68 | 12.59 | 12.01 | 12.83 | 19.8 |
| B learned pose (ours) | 448 | 50k | 84.39 | 86.00 | 83.71 | 12.49 | 11.92 | 12.74 | 19.9 |
| D oracle (ours) | 448 | 50k | 84.45 | 86.05 | 83.77 | 12.60 | 12.02 | 12.85 | 20.0 |
| Geom frustum pose+FOV (ours) | 448 | 50k | 84.34 | 85.94 | 83.66 | 12.50 | 11.94 | 12.74 | 20.0 |
| Bc content-only scorer (ours) | 448 | 50k | 84.35 | 85.96 | 83.66 | 12.57 | 12.00 | 12.81 | 19.9 |
| Bh content-only soft-to-hard (ours) | 448 | 50k | 84.41 | 86.00 | 83.73 | 12.50 | 11.94 | 12.74 | 19.9 |
| E random (ours) | 448 | 50k | 84.34 | 85.95 | 83.66 | 12.53 | 11.97 | 12.77 | 19.1 |
| C full history (ours) | 448 | 50k | 84.46 | 86.05 | 83.78 | 12.49 | 11.92 | 12.73 | 19.6 |
| G GRU (ours) | 1336 | 50k | 85.66 | 87.26 | 84.97 | 12.33 | 11.74 | 12.58 | 21.2 |

## Watchdog Heartbeat (ACTIVE) (2026-12-28 11:28:43 IST / 2026-12-28T05:58:43Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
230005:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230049:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230050:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230051:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230052:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 13:32:25 IST / 2026-12-28T08:02:25Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
230005:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230049:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230050:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230051:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230052:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 15:36:07 IST / 2026-12-28T10:06:07Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
230005:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230049:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230050:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230051:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230052:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 17:39:50 IST / 2026-12-28T12:09:50Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
230005:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230049:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230050:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230051:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230052:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 19:43:33 IST / 2026-12-28T14:13:33Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
230005:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230049:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230050:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230051:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
230052:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 1 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 21:47:16 IST / 2026-12-28T16:17:16Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
234103:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234132:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234133:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234134:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234135:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-28 23:50:59 IST / 2026-12-28T18:20:59Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
234103:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234132:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234133:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234134:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
234135:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant E --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-29 01:54:42 IST / 2026-12-28T20:24:42Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
239803:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239841:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239842:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239843:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239844:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-29 03:58:24 IST / 2026-12-28T22:28:24Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
239803:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239841:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239842:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239843:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239844:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-29 06:02:06 IST / 2026-12-29T00:32:06Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
239803:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239841:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239842:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239843:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239844:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-29 08:05:48 IST / 2026-12-29T02:35:48Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
239803:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239841:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239842:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239843:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239844:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog Heartbeat (ACTIVE) (2026-12-29 10:09:31 IST / 2026-12-29T04:39:31Z)

- Action: `HEALTHY`
- `gap_probe_alive=0`, `pipe_run=1`, `seeds_done=0`, `OVERNIGHT_HALT=0`
- Relaunches used: `0/2`
- Active procs:
```
229985:bash -c 
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_pic
230004:.venv/bin/python -m pilot_mm.queue --jobs E:1,Bh:1,E:2,Bh:2 --max_seed 0 --allow_e_bh_seeds_1_2 --lm 0 --steps 50000 --parallel 1 --out runs
239803:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239841:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239842:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239843:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
239844:/home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant Bh --seed 2 --steps 50000 --lm 0 --out runs_mm
```

## Watchdog: Seeds Complete (2026-12-29 11:01:23 IST / 2026-12-29T05:31:23Z)

- Verified `runs_mm/mm_Bh_s2/train_done.json` and `results/mm_test/mm_Bh_s2.json` exist.
- All approved seeds (`E:1, Bh:1, E:2, Bh:2`) are complete. Watchdog exiting cleanly.
