# End-to-End Audit of the Memory Maze Pilot Scoring Code & 3-Seed Headline — Carbon

**Date:** 2026-12-29  
**Audited repository & commit:** `/home/aarnav/attjep` (`main` @ `e8fd2b0`), plus `pilot_mm/val_split.py` & `configs/mm_val_tune_verdict_split.json` (`origin/q1-uncertainty` @ `fd13a31`).  
**Mode:** Strictly read-only on code, checkpoints, and data; independent CPU verification executed in `/tmp/carbon/verify_pilot_scoring.py` using `/home/aarnav/attjep/.venv/bin/python` (`Python 3.12.3`, `torch 2.11.0+cu128`).

---

## Plain Verdict

**YES — the pilot's headline 3-seed numbers stand exactly as reported.** Every check passed with zero bugs affecting any reported metric:
- `Bh-real` minus `E-real` (`h 1–100`, 1,000 official test episodes, `5,371,345` visible tile instances): **`+1.68 ± 0.30 pp` raw** (`+1.6810 ± 0.2988 pp`, `E-real = 79.2193%` → **`79.22%`**, `Bh-real = 80.9002%` → **`80.90%`**) and **`+2.58 ± 0.67 pp` balanced** (`+2.5834 ± 0.6698 pp`, `E-real = 73.51%`, `Bh-real = 76.09%`), where `±` is the sample standard deviation (`ddof=1`) across the 3 per-seed paired differences.
- Horizon bands (`Bh-real` minus `E-real`, raw): **`+1.75 pp`** (`1–10`, exact `+1.7550 ± 0.1686`), **`+3.19 pp`** (`11–25`, exact `+3.1885 ± 0.2938`), **`+1.92 pp`** (`26–50`, exact `+1.9183 ± 0.3177`), **`+1.10 pp`** (`51–100`, exact `+1.0974 ± 0.3380`).
- An independent from-scratch CPU re-implementation reading raw `.npz` files directly (without calling `freerun_eval`, `_freerun_core`, `_class_add`, `frame_targets`, or `seen_age_freerun`) matched the pilot code to **`MAX |DIFF| = 0.000e+00`** across `E-real`, `Bh-real`, `onestep_eval`, and all category/horizon denominators.

Two non-bug forward-looking notes for Q1 Stage 1 (already accounted for in `reports/neon_stage1_build_prompt.md`):
1. In `pilot_mm/evaluate.py:76, 93` + `pilot_mm/test_eval.py:88–94`, `E-real`'s random memory draws use a single per-batch `torch.Generator` reset to `gen_seed + s0` at the start of `seen` (`299` episodes) and `unseen` (`701` episodes), making `E`'s random picks depend on `bs_traj` and group order (unbiased for the pilot headline, `0.00 pp` bias, but Q1 Spec v2 line 58 requires batch-size-independent per-`(traj_id, start, future, step)` seeding).
2. `judge_plateau/judge.pt` (`47,000` steps) used all `500` `man["val"]` trajectories (`TUNE 100 ∪ VERDICT 400`) on 25 Dec 2026 for plateau stopping and `20k vs 47k` selection before `val_split.py` existed on 27 Dec — zero overlap with `man["eval"]` (`0.00 pp` effect on the pilot test headline) and frozen symmetrically before any Q1 model or method existed.

---

## Check-by-Check Audit Results

### 1. The Frozen Pixel Judge: Training Split, Selection Split, and Disjointness
- **Status:** **PASS** (0 episode overlap across `train`, `val`, and `eval`; `0.00 pp` effect on headline numbers).
- **Files audited:** `pilot_mm/judge.py:36–198`, `pilot_mm/judge_compare.py:1–77`, `pilot_mm/dataset.py:37–68`, `runs_mm/judge_selected.json`, `results/mm_judge_compare.json`, `runs_mm/judge_plateau/log.jsonl`, `data_mm/9x9/manifest.json`, `data_mm/9x9/pools/{train,val,eval}_meta.npz`.
- **Evidence:**
  1. `manifest.json` (`sha256 = 737281bd06f12971...`) partitions `12,600` trajectories into strictly disjoint sets: `train = 11,100`, `val = 500`, `eval = 1,000` (`|train ∩ val| = |train ∩ eval| = |val ∩ eval| = 0`).
  2. Direct inspection of `data_mm/9x9/pools/{train,val,eval}_meta.npz` confirmed exact episode-set equality with `manifest.json` (`overlap_other = 0` for all three pools):
     - `train_meta.npz`: `11,100` unique names (`710,400` frames, `64` per trajectory, steps in `[0, 1000]`).
     - `val_meta.npz`: `500` unique names (`32,000` frames, `64` per trajectory, steps in `[0, 1000]`).
     - `eval_meta.npz`: `1,000` unique names (`64,000` frames, `64` per trajectory, steps strictly in `[500, 1000]`, matching `judge.py:102` `lo = 500 if split == "eval" else 0`).
  3. `runs_mm/judge_plateau/judge.pt` (`manifest == man["sha256"]`, `steps = 47000`, `plateau = True`, `plateau_reached = True`) was trained strictly on `train` pool batches (`judge.py:167, 178`) and stopped via `plateaued(hist, window=5000, min_gain_per_1k=0.001)` (`judge.py:152–160, 187–193`) on `val` pool real frames (`log.jsonl` confirms `val.tile_acc` rose from `0.905369` at step `42,000` to `0.910088` at step `47,000`, gain `= +0.004719 < 0.005`).
  4. `results/mm_judge_compare.json` (`pilot_mm/judge_compare.py:41–73`) compared `runs_mm/judge/judge.pt` (`20,000` steps) against `runs_mm/judge_plateau/judge.pt` (`47,000` steps) exclusively on the `500` `man["val"]` trajectories (`onestep` decoded `z-hat` frames `501–1000` of `runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt`: `88.32%` vs `85.71%`) and wrote `runs_mm/judge_selected.json` (`"runs_mm/judge_plateau/judge.pt"`). `eval` was never read.
  5. *Cross-stage note (`val_split.py`, created 27 Dec):* `configs/mm_val_tune_verdict_split.json` partitions `man["val"]` into `100` TUNE + `400` VERDICT episodes (`|TUNE ∩ VERDICT| = 0`, `TUNE ∪ VERDICT == man["val"]`). Because the judge was trained on `man["train"]` and early-stopped/selected on all `500` `man["val"]` trajectories on 25 Dec before any Q1 model existed — and is held frozen for every model — it introduces zero test leakage and zero inter-variant bias on Q1 VERDICT.

### 2. Free-Run Mechanics: `real_only` Masking, History Feedback, Action/Pose Alignment, and Episode Bounds
- **Status:** **PASS** (zero off-by-one errors; strict `j <= t0 - 1` candidate masking; strict episode bounds).
- **Files audited:** `pilot_mm/data.py:33–42`, `pilot_mm/evaluate.py:60–200`, `pilot/models.py:214–307`, `pilot_mm/oracle.py:77–93`, `pilot_mm/geom.py:62–84`.
- **Evidence:**
  1. **Raw `.npz` action/pose alignment (`pilot_mm/data.py:33–42`):** Verified directly against raw `data_mm/9x9/eval/*.npz` files (`T = 1001` frames indexed `0..1000`). Raw `action[0]` is all zeros and `action[s]` produced `image[s]`; `convert_actions` shifts `act[s] = argmax(action[s + 1])` for `s = 0..999` (`act[1000] = 0`), while `pose[s] = [agent_pos[s], agent_dir[s]]` stays aligned with `image[s]`.
  2. **Rollout loop & history feedback (`pilot_mm/evaluate.py:129–150`):**
     - Before step `i = 0`, `H = Hreal[rows].clone()` contains real encoder codes at `0..t0-1` (and at `t0..1000`, which are causally masked out by `WindowPredictor` / `FullPredictor`).
     - At rollout step `i in 0..99` (horizon `h = i + 1 in 1..100`), target frame is `s = t0 + i`.
     - `pred.features(H, Ar, Pr, (s - 1)[:, None], OI, gen)` queries at input step `t = s - 1`: its local window reads `t - 15 .. t = s - 16 .. s - 1` (at `i = 0`, purely real frames `t0 - 16 .. t0 - 1`; at `i >= 1`, incorporates previously written imagined codes `H[rr, t0 .. t0 + i - 1]`) and uses `Ar[rr, s - 1]` (the true action transitioning `s - 1 -> s`) and `Pr[rr, s - 1]` (pose at `s - 1`).
     - `zhat = model.head(h).float()` is written to `H[rr, s] = zhat` (exact slot `s = t0 + i`; standalone assertions confirmed `H[:, :t0]` remains bit-identical to `Hreal[:, :t0]` across all 100 steps).
     - `frame = model.decoder(zhat).float().clamp(0, 1)` is judged via `judge(frame, P[b_, s])` using the true pose `P[b_, s]` of target frame `s`, and scored against `wall[b_, s]` and `vis[b_, s]`. Zero off-by-one.
  3. **`real_only` candidate restriction (`evaluate.py:67–79`, `pilot/models.py:220–223`, `geom.py:74`, `oracle.py:84`):**
     - For `B, Bc, Bh, E`: `freerun_eval(..., real_only=True)` iterates one `s0 in T0S` at a time and sets `model.predictor.real_upto = s0 - 1` (resetting to `None` in `finally`). Inside `WindowPredictor.select`, `cand` enforces `j <= t - W = s - 1 - W` AND `j <= self.real_upto = s0 - 1`, so every selected index satisfies `0 <= j <= min(s - 1 - W, t0 - 1) <= t0 - 1`.
     - For `Geom` (`geom.py:62–84`): `geom_freerun(..., real_only=True)` uses `jmax = min(s - 1 - W, t0 - 1)` and computes target frustum overlap from `F[s - 1]` (strictly causal `P[s - 1]`; verified by perturbing `P[s]` on CPU and asserting identical picks) over `_EMPTY_ROOM = np.ones((9, 9))` (never reading `maze_layout` or `vis`).
     - For `D` (`oracle.py:77–93`): `oracle_freerun` always enforces `jmax = min(s - 1 - W, t0 - 1)`.
  4. **Episode bounds (`evaluate.py:25–26, 137`):** `T0S = (500, 600, 700, 800, 900)` with `HORIZON = 100` accesses target frames `s in [500, 999]`, strictly inside `[0, 1000]` (`T = 1001`). In `onestep_eval(..., lo=500)` (`evaluate.py:227–237`), `t` spans `500..999` and `s = t + 1` spans `501..1000`, also strictly inside `[0, 1000]`. (For Q1's `T0S_Q1 = (32, 75, 150, 500, 800)`, `t0 = 32` has full real window `16..31` and real candidates `0..15`, and `800 + 99 = 899 < 1001`.)

### 3. Tile Scoring: Visibility Mask, Categories, Exact Confusion Pooling (`_class_add`), and Horizon Bands
- **Status:** **PASS** (exact micro-pooled confusion counts; consistent `[y, x]` grid convention).
- **Files audited:** `pilot_mm/raycast.py:35–93`, `pilot_mm/data.py:45–65`, `pilot_mm/judge.py:57–65`, `pilot_mm/oracle.py:51–111`, `pilot_mm/evaluate.py:27–50, 176–199`, `pilot_mm/test_eval.py:32–41`, `scripts/mm_test_table.py:59–70`.
- **Evidence:**
  1. **Coordinate & visibility convention (`raycast.py:72, 75, 86–92`, `judge.py:60–64`):** `maze_layout` is `[9, 9]` indexed `[y, x]` (`1 = free`, `0 = wall`). `visible_tiles` traverses `(cx, cy) = (floor(x), floor(y))`, writes `vis[t, cy, cx]`, excludes the agent's own tile (`exclude_own=True`), requires `exit_d > floor_min_dist` on free tiles (`floor_cut=True`), and requires `counts >= 3` of `161` rays (`min_rays=3`). Flattening `9×9 -> 81` maps `(cx, cy)` to `cy * 9 + cx`, matching `judge.py:63` (`tile = ty * 9 + tx`) and `wall = (layout.reshape(..., 81) == 0)`. Re-running `visible_tiles` from scratch on raw `eval/*.npz` matched unpacked `eval_labels.npz["vis"]` bit-for-bit (`0` mismatches across `3 × 1,001 × 81 = 243,243` entries).
  2. **Seen / never-seen / age categories (`oracle.py:96–111`, `evaluate.py:159, 182–189`):** `seen_age_freerun(vis, t0, horizon)` inspects only real pre-start frames `vis[:t0]`: invisible tiles at `s = t0 + i` get `-1`; visible tiles with `~vis[:t0].any(0)` get `-2` (`never`); visible tiles seen in `0..t0-1` get `age = (t0 + i) - last_real_step >= i + 1 >= 1` (`seen`). `AGE_BINS = ((1, 25), (26, 100), (101, 300), (301, 10**6))` partition all `age >= 1` integers exhaustively and disjointly (`sum(age_bins) == seen` verified: `1,787 + 12,161 + 8,822 + 173 = 22,943 == tile_seen_h1_100_n` on the 4-episode sample).
  3. **Exact pooling of raw accuracy, balanced accuracy, and wall F1 (`evaluate.py:31–50`, `test_eval.py:32–41`, `mm_test_table.py:61–69`):**
     - `_acc_add` accumulates `(correct_sum, count_sum)`.
     - `_class_add` records three ratio-and-count pairs on mask `m`: `wall_rec = TP / P_true` (`_n = P_true`), `free_rec = TN / N_true` (`_n = N_true`), and `wall_prec = TP / P_pred` (`_n = P_pred`).
     - When `test_eval.py:combine(parts)` combines `seen` (`299` episodes) and `unseen` (`701` episodes), `c = sum(p[k] * p[k + "_n"])` recovers `TP_seen + TP_unseen` in double precision (`|combine - exact| < 1e-12` verified across every key in all 6 JSONs) and divides by `P_true_seen + P_true_unseen` (or `N_true`, `P_pred`). Thus `0.5 * (wall_rec + free_rec)` and `2 * wall_prec * wall_rec / (wall_prec + wall_rec)` in `mm_test_table.py` are **exact dataset-wide micro-pooled** class-balanced accuracy and wall F1, free of batch- or group-averaging distortion.
  4. **Horizon bands (`evaluate.py:27, 176–179`):** `HBINS = ((1, 10), (11, 25), (26, 50), (51, 100), (1, 100))` checks `lo_ <= i + 1 <= hi_` for `i in 0..99`, partitioning `1..100` cleanly (`536,260 + 804,344 + 1,339,770 + 2,690,971 == 5,371,345 == tile_all_h1_100_n`).

### 4. `E-real` vs `Bh-real` Apples-to-Apples Parity
- **Status:** **PASS** (identical 1,000 episodes, starts, visible tiles, frozen judge, and recipe).
- **Files audited:** `pilot_mm/test_eval.py:50–101`, `pilot_mm/evaluate.py:60–81, 93`, `runs_mm/mm_{E,Bh}_s{0,1,2}/meta.json`, `results/mm_test/mm_{E,Bh}_s{0,1,2}.json`.
- **Evidence:**
  1. All 6 runs (`mm_E_s0..2`, `mm_Bh_s0..2`) trained on the same `11,100` `man["train"]` trajectories (`manifest_sha256 = 737281bd06f1...`), `steps = 50,000`, `lm = 0.0`, `torch = 2.11.0+cu128`.
  2. All 6 test JSONs used `runs_mm/judge_plateau/judge.pt` (`47,000` steps, `real_frames_test_pool.tile_acc = 0.90988405...`), `episodes = {"seen": 299, "unseen": 701}` (`union == man["eval"]`, disjoint), `T0S = (500, 600, 700, 800, 900)`, `HORIZON = 100`, and have **identical denominators** in every horizon band (`h1_100`: `5,371,345` visible tiles = `1,459,083` wall + `3,912,262` free = `5,368,897` seen + `2,448` never-seen).
  3. **Audit note on `E-real` RNG seeding (`evaluate.py:76, 93`, `test_eval.py:88–94`):** In `real_only=True`, `freerun_eval` passes `gen_seed + s0` (`0 + s0`) to `_freerun_core` with `bs_traj * len(t0s) = 40`, and `test_eval.py` invokes `freerun_eval` separately on `seen` (`299` episodes) and `unseen` (`701` episodes) with default `gen_seed = 0`. Consequently: (a) `E_s0`, `E_s1`, and `E_s2` are evaluated with the **exact same random memory index realizations** per episode (cleanly isolating training-seed variance; see `mm_test_table.md:44` where `E`'s retrieval coverage `67.9%` is identical across seeds 0, 1, 2); and (b) `seen` batch 0 and `unseen` batch 0 share the same `Generator(seed=s0)` uniform stream, and `E`'s picks depend on `bs_traj`. Because `E` draws uniform random candidate indices `j <= min(s - 1 - W, t0 - 1)` independent of episode content, this introduces **zero statistical bias (`0.00 pp`)** in `E-real`. For Q1 Stage 1 (`Spec v2 line 58`), `q1/sample.py` must instead seed per `(traj_id, start, future, step)` so `E` is invariant to `bs_traj`.

### 5. 3-Seed Aggregation Formula & Exact Recomputation from Saved JSONs
- **Status:** **PASS** (every headline figure matches `results/mm_test/mm_{E,Bh}_s{0,1,2}.json` to 2 decimal places).
- **Files audited:** `scripts/mm_test_table.py:152–206` (which generates `results/mm_test_table.md:95–105` for `h 1–100`; the 4 per-horizon band numbers come from the same formula applied to `tile_all_h{1_10,11_25,26_50,51_100}` in those 6 JSONs).
- **What `±` means (`mm_test_table.py:188–189`):** For seeds $s \in \{0, 1, 2\}$, let $d_s = M_{\text{Bh-real}, s} - M_{\text{E-real}, s}$ be the paired difference on seed $s$ (sharing the same training batch order `StepSampler(seed=s)`). The reported mean is $\bar{d} = \frac{1}{3}\sum_{s=0}^2 d_s$ and **`±` is the unbiased sample standard deviation (`ddof=1`) of the 3 paired differences**, $\sqrt{\frac{1}{2}\sum_{s=0}^2 (d_s - \bar{d})^2}$ (standard error of the mean would be $\text{SEM} = \text{SD} / \sqrt{3}$, i.e. `1.732×` smaller).

| Horizon Band | Metric | `E-real` Seeds `(0, 1, 2)` (%) | `E-real` Mean ± SD (`ddof=1`) | `Bh-real` Seeds `(0, 1, 2)` (%) | `Bh-real` Mean ± SD (`ddof=1`) | Paired `Bh-real − E-real` Seeds `(0, 1, 2)` (pp) | **Paired Mean ± SD (`ddof=1`)** [SEM] | Reported Headline |
|---|---|---|---|---|---|---|---|---|
| **`h 1–100`** | **Raw acc** | `79.28, 79.03, 79.34` | **`79.22 ± 0.16%`** (`79.2193`) | `80.85, 81.05, 80.80` | **`80.90 ± 0.13%`** (`80.9002`) | `+1.56, +2.02, +1.46` | **`+1.68 ± 0.30 pp`** (`+1.6810 ± 0.2988`) [`±0.17`] | **`+1.68 ± 0.30`** (`79.22` vs `80.90`) |
| **`h 1–100`** | **Balanced acc** | `73.16, 73.29, 74.07` | **`73.51 ± 0.50%`** (`73.5069`) | `76.02, 76.35, 75.89` | **`76.09 ± 0.24%`** (`76.0903`) | `+2.87, +3.06, +1.82` | **`+2.58 ± 0.67 pp`** (`+2.5834 ± 0.6698`) [`±0.39`] | **`+2.58 ± 0.67`** |
| `h 1–100` | Wall F1 | `60.98, 61.18, 62.21` | `61.46 ± 0.66%` | `64.86, 65.58, 64.84` | `65.09 ± 0.42%` | `+3.89, +4.40, +2.62` | `+3.64 ± 0.88 pp` [`±0.51`] | — |
| **`h 1–10`** | **Raw acc** | `85.93, 85.81, 85.87` | `85.87 ± 0.06%` | `87.74, 87.70, 87.43` | `87.63 ± 0.17%` | `+1.81, +1.89, +1.57` | **`+1.75 ± 0.17 pp`** (`+1.7550` / exact `+1.75498`) [`±0.10`] | **`+1.75`** |
| **`h 11–25`** | **Raw acc** | `80.11, 79.78, 80.05` | `79.98 ± 0.18%` | `83.25, 83.29, 82.97` | `83.17 ± 0.17%` | `+3.13, +3.51, +2.93` | **`+3.19 ± 0.29 pp`** (`+3.1885 ± 0.2938`) [`±0.17`] | **`+3.19`** |
| **`h 26–50`** | **Raw acc** | `78.60, 78.33, 78.69` | `78.54 ± 0.19%` | `80.47, 80.58, 80.32` | `80.46 ± 0.13%` | `+1.88, +2.25, +1.62` | **`+1.92 ± 0.32 pp`** (`+1.9183 ± 0.3177`) [`±0.18`] | **`+1.92`** |
| **`h 51–100`** | **Raw acc** | `78.06, 77.81, 78.15` | `78.00 ± 0.18%` | `78.94, 79.29, 79.07` | `79.10 ± 0.18%` | `+0.89, +1.49, +0.92` | **`+1.10 ± 0.34 pp`** (`+1.0974 ± 0.3380`) [`±0.20`] | **`+1.10`** |

*(Note: exact unrounded mean raw difference at `h 1–10` is `0.876265058 - 0.858715300 = +0.017549758` = `+1.75498 pp`, which rounds strictly to **`+1.75 pp`**.)*

### 6. Zero Test-Split Leakage Across All Model & Hyperparameter Choices
- **Status:** **PASS** (zero choices made on `man["eval"]`).
- **Files audited:** `pilot_mm/lm_sweep.py:130–154`, `results/mm_lm_sweep.json`, `pilot_mm/judge_compare.py:42–44`, `results/mm_judge_compare.json`, `pilot_mm/train.py:28–33, 284`, `runs_mm/mm_{E,Bh}_s{0,1,2}/meta.json`.
- **Evidence:**
  1. Latent-matching weight `λ = 0.0` was selected by `pilot_mm/lm_sweep.py` strictly on `man["val"]` (`500` validation episodes, `results/mm_lm_sweep.json` `"selected": 0`).
  2. Frozen pixel judge (`judge_plateau`, `47,000` steps) was stopped and selected strictly on `man["val"]` (`results/mm_judge_compare.json`).
  3. All 6 `E` and `Bh` checkpoints trained for a fixed `50,000` steps (`ckpt_final.pt` at step `50,000`, `stop_at = None`, fixed `soft_end = 0.2, hard_from = 0.5` inherited from the grid pilot before Memory Maze existed), with zero checkpoint picking or hyperparameter tuning on `man["eval"]`.

### 7. Independent From-Scratch CPU Re-Implementation (`/tmp/carbon/verify_pilot_scoring.py`)
- **Status:** **PASS** (`MAX |DIFF| = 0.000e+00` across all metrics).
- **Method:** In `/tmp/carbon/verify_pilot_scoring.py`, we wrote a standalone evaluator that loads raw `.npz` files directly from `data_mm/9x9/eval/` (`2` seen-layout episodes `20220920T134218-1000.npz`, `20220920T134221-1000.npz` and `2` unseen-layout episodes `20220920T134216-1000.npz`, `20220920T134217-1000.npz`), converts one-hot actions from scratch, runs `visible_tiles` directly on `maze_layout[0]`, computes pre-`t0` `seen_before_t0` and `age` from scratch, runs 100-step rollouts across all 5 starts `(500, 600, 700, 800, 900)` (`2,000` predicted frames per model) on CPU for loaded `mm_E_s0/ckpt_final.pt` and `mm_Bh_s0/ckpt_final.pt` (`real_only=True`), asserts `sel <= min(s - 1 - 16, t0 - 1)` and `H[:, :t0] == Hreal[:, :t0]` at every step, accumulates integer `[TP, TN, FP, FN]` confusion matrices per `(category, horizon_band)`, and compares raw accuracy, balanced accuracy, wall F1, age-bin counts, and one-step teacher-forced accuracy (`frames 501–1000`) against `pilot_mm.evaluate.freerun_eval`, `onestep_eval`, and `pilot_mm.test_eval.combine`:
  - **`Bh-real` (`combine(seen, unseen)` vs standalone):** `MAX |DIFF| = 0.000e+00` (`raw_h1_100 = 81.2361%`, `bal_h1_100 = 75.7601%`).
  - **`E-real` (per-group `seen` and `unseen` vs standalone):** `MAX |DIFF| = 0.000e+00` (`seen_raw_h1_100 = 76.5088%`, `unseen_raw_h1_100 = 81.4780%`).
  - **`onestep_eval` (`Bh_s0`, frames `501–1000`):** `|diff_zhat| = 0.000e+00`, `|diff_realz| = 0.000e+00`, `|diff_inwin| = 0.000e+00`, `|diff_mem| = 0.000e+00`.
