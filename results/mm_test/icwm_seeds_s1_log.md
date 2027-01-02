# icwm-seeds: Memory Maze A seed 1 and C seed 1 (exact replicates of seed 0 except the seed)

Status: **done**. Code: frozen pilot e8fd2b0 (branch icwm-seeds). Times in IST.

Commands (same as seed 0's pilot_mm.queue job and --post):

    python -m pilot_mm.train --variant {A,C} --seed 1 --steps 50000 --lm 0 --out runs_mm
    python -m pilot_mm.test_eval runs_mm/mm_{A,C}_s1 --judge runs_mm/judge_plateau/judge.pt --out results/mm_test

| run | train time (h) | mean s/step | peak VRAM (MiB) | scoring (min) | result |
|---|---|---|---|---|---|
| mm_A_s1 | 4.21 | 0.303 | 4245 | 9.1 | results/mm_test/mm_A_s1.json |
| mm_C_s1 | 4.13 | 0.297 | 4670 | 9.1 | results/mm_test/mm_C_s1.json |

Seed 0 for reference: mm_A_s0 4.71 h (0.324 s/step median), mm_C_s0 4.27 h (0.307 s/step median).

## Event log

```
[2027-01-01 20:11:41 IST] chain start: pid=1600 pgid=1600 (pid==pgid: yes); code e8fd2b0 on icwm-seeds
[2027-01-01 20:11:44 IST] disk watchdog launched (own session): 1611
[2027-01-01 20:11:45 IST] gates ok (mm_A_s1 train try 1): compute_apps=0 mem_used=798MiB procs=[]; C: free 35.60 GiB
[2027-01-01 20:11:45 IST] start mm_A_s1 (try 1): /home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant A --seed 1 --steps 50000 --lm 0 --out runs_mm
[2027-01-01 20:12:16 IST] mm_A_s1 META OK: differing keys args.seed: 0 -> 1, name: 'mm_A_s0' -> 'mm_A_s1', seed: 0 -> 1
[2027-01-01 20:14:46 IST] mm_A_s1 progress: step 500, 0.2928 s/step, training ETA 02 Jan 00:16 IST
[2027-01-01 22:18:14 IST] mm_A_s1 halfway: step 25000, 0.3031 s/step, training ETA 02 Jan 00:24 IST
[2027-01-02 00:25:00 IST] done mm_A_s1 training (rc=0): {"train_seconds": 15149.957349538803, "peak_vram_mib": 4244.8046875}
[2027-01-02 00:25:01 IST] score mm_A_s1 (try 1): /home/aarnav/attjep/.venv/bin/python -m pilot_mm.test_eval runs_mm/mm_A_s1 --judge runs_mm/judge_plateau/judge.pt --out results/mm_test
[2027-01-02 00:34:16 IST] scored mm_A_s1 -> results/mm_test/mm_A_s1.json (mm_A_s1 onestep done (9.1 min))
[2027-01-02 01:04:26 IST] GATE FAIL (mm_C_s1 train try 1): GPU not idle after 30 min: compute_apps=0 mem_used=815MiB procs=[9198 ]
[2027-01-02 01:04:27 IST] STOPPED after failure in mm_C_s1
[2027-01-02 01:04:27 IST] committed: 3fe4f81 Memory Maze seed 1 replicates (A, C): failed at mm_C_s1
[2027-01-02 01:04:44 IST] pushed icwm-seeds
[2027-01-02 01:04:45 IST] chain exit
[2027-01-02 04:10:44 IST] chain start: pid=15917 pgid=15917 (pid==pgid: yes); code ad2c340 on icwm-seeds
[2027-01-02 04:10:47 IST] disk watchdog launched (own session): 15928
[2027-01-02 04:10:47 IST] gates ok (mm_C_s1 train try 1): compute_apps=0 mem_used=815MiB procs=[]; C: free 32.73 GiB
[2027-01-02 04:10:47 IST] start mm_C_s1 (try 1): /home/aarnav/attjep/.venv/bin/python -m pilot_mm.train --variant C --seed 1 --steps 50000 --lm 0 --out runs_mm
[2027-01-02 04:11:19 IST] mm_C_s1 META OK: differing keys args.seed: 0 -> 1, name: 'mm_C_s0' -> 'mm_C_s1', seed: 0 -> 1
[2027-01-02 04:13:54 IST] mm_C_s1 progress: step 500, 0.2985 s/step, training ETA 02 Jan 08:20 IST
[2027-01-02 06:14:37 IST] mm_C_s1 halfway: step 25000, 0.2966 s/step, training ETA 02 Jan 08:18 IST
[2027-01-02 08:19:34 IST] done mm_C_s1 training (rc=0): {"train_seconds": 14865.062190771103, "peak_vram_mib": 4670.39404296875}
[2027-01-02 08:19:35 IST] score mm_C_s1 (try 1): /home/aarnav/attjep/.venv/bin/python -m pilot_mm.test_eval runs_mm/mm_C_s1 --judge runs_mm/judge_plateau/judge.pt --out results/mm_test
[2027-01-02 08:28:45 IST] scored mm_C_s1 -> results/mm_test/mm_C_s1.json (mm_C_s1 onestep done (9.1 min))
[2027-01-02 08:28:46 IST] ALL DONE
```
