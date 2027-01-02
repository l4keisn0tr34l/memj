# Item 1 zero-training evaluation: run summary

Status: **done**. Full-run wall time: 9.48 h (PC RTX 3060 Ti). Times in IST.

Command: `bash scripts/run_item1_eval.sh` (Stage 0 first via `--stage0-only`), branch icwm-item1, plateau judge, Bh/E seeds 0-2.

Stage 0: **PASSED** — raw 80.843 % (ref 80.847), balanced 76.018 % (ref 76.024), tolerance ±0.1 pp.

Winner: **none**. Rule: VERDICT h51-100, paired by seed over exactly 3 seeds: (a) bal > Bh_real in all 3 seeds AND mean paired gain > 2 x SD (ddof=1) of the per-seed gains AND mean paired gain >= 0.5 pp; (b) hit rate > Bh_real in all 3 seeds; (c) in each of the 3 seeds, bal > whichever of E_div_real_E / E_div_real_Bh has the higher bal in that seed (per-seed maximum). Winner among passing methods: largest mean bal gain over Bh_real.

| method | per-seed bal gain vs Bh_real (pp) | mean ± SD | ≥0.5 pp | hit > Bh_real | > E-div-real max | PASS |
|---|---|---|---|---|---|---|
| NormBank_DivMMR_normal | -1.20, -0.61, -0.92 | -0.91 ± 0.30 | no | no | no | fail |
| NormBank_DivMMR_real | -0.89, -0.68, -0.80 | -0.79 ± 0.10 | no | no | no | fail |
| Prefix_TTT_normal | -2.35, -1.15, -1.53 | -1.68 ± 0.61 | no | no | no | fail |
| Prefix_TTT_real | -1.06, -0.98, -0.97 | -1.00 ± 0.05 | no | no | no | fail |
| Tape_Bayes | -1.14, -0.93, -0.90 | -0.99 ± 0.13 | no | no | no | fail |

Full tables: `mm_item1_pass_table.md`; all numbers: `mm_item1_results.json`.

Saved parts: 168 (not committed), GPU minutes in parts: 576.

## Event log

```
[2027-01-01 22:25:14 IST] item1 queue start: pid=9201 pgid=9201; code c9a83e4 on icwm-item1; waiting for icwm chain pid 1600
[2027-01-02 01:05:17 IST] icwm chain pid 1600 exited; its last events: [2027-01-02 01:04:27 IST] STOPPED after failure in mm_C_s1 [2027-01-02 01:04:27 IST] committed: 3fe4f81 Memory Maze seed 1 replicates (A, C): failed at mm_C_s1 [2027-01-02 01:04:44 IST] pushed icwm-seeds [2027-01-02 01:04:45 IST] chain exit
[2027-01-02 01:05:17 IST] icwm chain did not finish cleanly (no ALL DONE / committed / chain exit); item1 NOT started
[2027-01-02 04:15:02 IST] item1 queue start: pid=16278 pgid=16278; code c9a83e4 on icwm-item1; waiting for icwm chain pid 15917
[2027-01-02 04:17:43 IST] item1 queue start: pid=16498 pgid=16498; code c9a83e4 on icwm-item1; waiting for icwm chain pid 15917
[2027-01-02 08:29:54 IST] icwm chain pid 15917 exited; its last events: [2027-01-02 08:28:46 IST] ALL DONE [2027-01-02 08:28:46 IST] committed: 4320f4f Memory Maze seed 1 replicates (A, C): done [2027-01-02 08:29:03 IST] pushed icwm-seeds [2027-01-02 08:29:04 IST] chain exit
[2027-01-02 08:31:26 IST] gates ok: compute_apps=0 mem_used=815MiB procs=[]; C: free 31.58 GiB
[2027-01-02 08:31:29 IST] disk watchdog (stage 0) launched: 25164
[2027-01-02 08:31:29 IST] Stage 0 start: bash scripts/run_item1_eval.sh --stage0-only
[2027-01-02 08:39:06 IST] Stage 0 PASSED: raw 80.843 (ref 80.847, diff -0.004 pp), balanced 76.018 (ref 76.024, diff -0.006 pp), tol 0.1 pp
[2027-01-02 08:39:10 IST] full run start: pid=25375 pgid=25375; disk watchdog: 25380
[2027-01-02 08:39:11 IST] run_item1_eval.sh (try 1)
[2027-01-02 08:39:12 IST] full run launched detached: 25375 ; queue done
[2027-01-02 18:08:15 IST] full run end: status=done after 9.48 h
```
