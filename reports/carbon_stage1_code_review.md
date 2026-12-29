# Stage 1 Pre-Training Code Review (`origin/q1-uncertainty` @ `4a674e6`) — Carbon

**Date:** 2026-12-29  
**Reviewed commit:** `origin/q1-uncertainty` @ `4a674e6` (`4a674e66dabef8a9702597e78695882763a95dae`; scoring-code freeze commit `305a56641de8cb6aacaf67b01fad6adcba587898`).  
**Checked against:** `plans/SPEC_stage1_mm_stochastic.md` v2 (`fd13a31`) and `reports/neon_stage1_build_prompt.md` (`e404daa`).  
**Mode:** Strictly read-only on `/home/aarnav/attjep-q1` and `/home/aarnav/attjep`; all CPU verification executed inside `/tmp/carbon/` with `CUDA_VISIBLE_DEVICES=""`.

**ready for the weight screen: yes** *(using the corrected `--steps 50000 --stop_at 10000 --snap_at 10000 --out runs_q1` commands in §1d below; **zero** edits are needed in `q1/*.py`, so the scoring-code freeze `305a5664` holds intact; update `q1/README.md` lines 60–69 and the 3 non-blocking `tests_q1/` items ranked below).*

---

## Ranked Required Fixes & Test Hardenings

1. **[HIGH — Launch Command & `q1/README.md:60–69` Fix; ZERO `q1/*.py` Changes Needed] Match the reference's 50k LR schedule during the 10k weight screen and output directly to `runs_q1`:**
   - *Problem:* `q1/README.md:60` runs `--steps 10000 --out runs_q1_screen`, which decays cosine LR to `10%` (`3.0e-5`) by step 10k (`9.3×` lower than the reference's `2.786e-4`) and writes to `runs_q1_screen` where a 50k resume in `runs_q1` would not find `ckpt_latest.pt`.
   - *Fix:* Run the 3 screen jobs with `--steps 50000 --stop_at 10000 --snap_at 10000 --out runs_q1`, score `ckpt_step10000.pt` via `q1.screen` (already supported with zero edits to frozen `q1/screen.py`), `mv` the two unchosen directories to `runs_q1_screen/` (`0` bytes disk write, `0` deletions), and resume the winning directory in `runs_q1/` to `--steps 50000` (exact commands in §1d). Update `q1/README.md:60–69` to match.
2. **[LOW — `tests_q1/` Hardening (`test_09`, `test_07`, `test_05`/`test_06`); Non-Blocking for Screen]:**
   - **`tests_q1/test_08_11_data_git_smoke_bh.py:105–110` (`test_09`):** Diffs `pilot/ pilot_mm/` against `origin/q1-uncertainty` rather than the pre-Q1 base commit `fd13a31`; once pushed, `HEAD == origin/q1-uncertainty` makes that diff trivially empty. Diff against `fd13a31` instead. *(Carbon verified `git diff fd13a31..4a674e6 -- pilot/ pilot_mm/` is empty.)*
   - **`tests_q1/test_06_07_eval_screen.py:184–204` (`test_07`):** Tests the standalone unused helper `risk_coverage_exact` rather than `ProbabilisticCell.finalize()["risk_coverage_bald"]` / `["risk_coverage_vote_entropy"]` and does not test `ProbabilisticCell.merge`. *(Carbon tested both on CPU in `/tmp/carbon/` — `0.0` merge error, `0.0` vote-entropy RC diff, `6.8e-6` BALD AURC diff.)*
   - **`tests_q1/test_05_12_sample_shared.py:65` (`test_05`):** Parametrizes only `("E", "Bh")`, omitting `C`'s 16-future incremental `rollout_init` / `rollout_step` path in `imagine_step_stream`. *(Carbon tested `C` on CPU in `/tmp/carbon/` — `0.0` future-frame leakage and `0.0` cross-future leakage.)*

---

## 1. Assessment of Claude's Schedule & Resume Finding

**Verdict on Claude's finding: AGREE (confirmed directly from the reference run's own `meta.json`, `train_log.jsonl`, and `scripts/mm_chain.sh:39`).**

### 1a. Primary-Source Confirmation of the Reference Checkpoint's Schedule
Inspected `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/` directly:
- **`meta.json`:** `"args": {"variant": "A", "seed": 0, "steps": 50000, "lm": 0.0, "out": "runs_mm_sweep/lam0", ..., "snap_at": "5000,10000", "stop_at": 10000}` (matching `scripts/mm_chain.sh:39`).
- **`train_log.jsonl`:** At `step: 9900`, logged `"lr": 0.00027861174824829867` (`2.786e-4`, i.e. **`92.9%` of peak `3.0e-4`**, early in the 50k cosine decay), followed by `{"step": 10000, "val": ...}` and `{"stopped_at": 10000}`. Had it been trained with `--steps 10000`, `lr` at step `9,900` would have been `~3.02e-5` (`10.1%` of peak — **`9.2×` smaller**).
- **Files present in reference folder (`171 MiB` total):** `ckpt_init.pt` (`29M`), `ckpt_step5000.pt` (`29M`), `ckpt_step10000.pt` (`29M`, `full=False`), `ckpt_latest.pt` (`86M`, `full=True`), `meta.json`, `stopped.json`, `train_log.jsonl`.

### 1b. Verification of Claude's Fix (`--steps 50000 --stop_at 10000 --snap_at 10000`) & Bit-Exact Resume
Checked both statically in `q1/train.py` & `q1/screen.py` and dynamically by executing an end-to-end CPU stop-and-resume test in `/tmp/carbon/audit_stage1_code.py`:
1. **`q1/screen.py` loads `ckpt_step10000.pt` (`full=False`) cleanly without edits:** `q1/train.py:630–631` saves `ckpt_step10000.pt` with `full=False` (`{"model": model.state_dict(), "step": 10000, "w": ..., "variant": ..., "mode": ..., "manifest": ..., "n_train": ...}`). `q1/screen.py:274–277` accesses only `ck["model"]` (`model.load_state_dict(ck["model"])`), never `ck["opt"]`. *(Note: `SCREEN_STEPS = 10000` at `q1/screen.py:60` is an unused constant and does not affect loading or decisions.)*
2. **Stopped run retains `ckpt_latest.pt` and has no completion markers:** At `step = 9999` (`step + 1 == 10000 < 50000`), `q1/train.py:632–640` sets `stop_now = True`, saves `ckpt_latest.pt` (`full=True`: model, AdamW state incl. `lr_scale`, `gen`, `diff_gen`, `torch_rng`, `cuda_rng`, `step = 10000`, `elapsed`), writes `stopped.json`, and returns **before** lines `642–652` (so `ckpt_latest.pt` is kept, and neither `ckpt_final.pt` nor `train_done.json` exists).
3. **Resuming chosen-`w` `A diff` to `50,000` is bit-for-bit identical to an uninterrupted `50,000`-step run:**
   - *Data order:* `StepSampler(seed, start=10000, steps=50000)` (`pilot_mm/dataset.py:158–170`) draws `[seed, step, 7]` per step, independent of `start`.
   - *Target/rollout draws:* `rng = np.random.default_rng([args.seed, step, 11])` (`q1/train.py:548`), independent of `start`.
   - *`gen` and `diff_gen` states:* Saved in `ckpt_latest.pt` after step `9,999` and restored via `.set_state(...)` (`q1/train.py:477–478`); `val_loss` at step `10,000` (`lines 400–402`) instantiates isolated local generators and never mutates outer `gen`, `diff_gen`, or global RNG.
   - *LR schedule & `0.3×` encoder scale:* `opt.load_state_dict` preserves `"lr_scale"` (`0.3` / `1.0`) in `param_groups`, and `update_lr(opt, step, 50000, R)` (`lines 91–96, 544`) computes the exact same `lr_at(step, 50000, R)` curve.
   - *Empirical CPU test (`10` steps uninterrupted vs. `--steps 10 --stop_at 5 --snap_at 5` + resume `--steps 10`):* **`max_param_diff = 0.000e+00`** across every tensor in `ckpt_final.pt`, exact `torch.equal` on all AdamW `exp_avg`/`exp_avg_sq` tensors, `gen`, and `diff_gen`, and identical logged `loss`, `lr`, and `encoder_lr` at every step.

### 1c. Folder Choice & Guarding the Two Unchosen Screen Runs
- **Recommended folder workflow:** Run all 3 screen runs directly with **`--out runs_q1`** (`runs_q1/q1_A_diff_w0p001_s0`, `runs_q1/q1_A_diff_w0p01_s0`, `runs_q1/q1_A_diff_w0p1_s0`). Immediately after `q1.screen` writes `results_q1/screen_decision.json`, **move (`mv`) the two unchosen directories into `runs_q1_screen/`** before resuming the chosen `w` in `runs_q1/`.
- **Why this avoids every disk and confusion trap:**
  1. `mv` on the same ext4 filesystem is a metadata-only `rename(2)` (**`0` bytes written to `ext4.vhdx`, `0` files deleted**), whereas running in `runs_q1_screen` and `cp -r`-ing the winner into `runs_q1` (as `mm_chain.sh:52` did) would permanently bloat `ext4.vhdx` by `295 MiB`.
  2. Even before `mv`, the two unchosen folders have **no `ckpt_final.pt`** (so `q1.eval_uncertainty` cannot evaluate them), **no `train_done.json`**, carry `stopped.json` (`{"step": 10000}`), and include their `w` value in the folder name (`q1_A_diff_w0p001_s0`). Moving them into `runs_q1_screen/` additionally guarantees that `runs_q1/` contains **exclusively** chosen-`w` 50k runs for any future directory-glob script.

### 1d. Exact Commands & Disk Footprint
- **Disk per stopped 10k `A diff` screen run:** `ckpt_init.pt` (`58.92 MiB`) + `ckpt_step10000.pt` (`58.92 MiB`, `full=False`) + `ckpt_latest.pt` (`176.78 MiB`, `full=True`) + logs/JSON (`~0.06 MiB`) = **`294.7 MiB` (`0.288 GiB`) per run** → **`884.1 MiB` (`0.86 GiB`) across all 3 screen runs** (`1.04 GiB` peak during atomic `.tmp` save). Resuming the chosen run to 50k writes `ckpt_final.pt` (`176.78 MiB`) and deletes `ckpt_latest.pt` (`-176.78 MiB`), adding **`0 MiB` net disk** and saving **`~46.5 min`** of GPU training.

```bash
cd /home/aarnav/attjep-q1
PY=/home/aarnav/attjep/.venv/bin/python
export MM_DATA=/home/aarnav/attjep/data_mm/9x9

# 0. Mandatory pre-run C: free-space check (must leave >= 5 GB free; needs ~0.93 GB)
df -h /mnt/c

# 1. Three 10k screen runs on the 50k schedule (stopped & snapshotted at 10,000)
for W in 0.001 0.01 0.1; do
  $PY -m q1.train --variant A --mode diff --seed 0 \
    --steps 50000 --stop_at 10000 --snap_at 10000 --w "$W" --out runs_q1
done

# 2. Pre-registered weight-screen evaluation & decision on TUNE-100 (scores ckpt_step10000.pt)
$PY -m q1.screen \
  --ref_ckpt /home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt \
  --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt \
  --cand 0.001=runs_q1/q1_A_diff_w0p001_s0/ckpt_step10000.pt \
         0.01=runs_q1/q1_A_diff_w0p01_s0/ckpt_step10000.pt \
         0.1=runs_q1/q1_A_diff_w0p1_s0/ckpt_step10000.pt \
  --out results_q1/screen_decision.json

# 3. Isolate the 2 unchosen screen runs (0-byte rename) and resume chosen_w A diff from 10k -> 50k
CHOSEN_W=$($PY -c 'import json; d=json.load(open("results_q1/screen_decision.json")); assert d["status"]=="SELECTED"; print(f"{d[\"chosen_w\"]:g}")')
CHOSEN_TAG=${CHOSEN_W/./p}
mkdir -p runs_q1_screen
for TAG in 0p001 0p01 0p1; do
  if [ "$TAG" != "$CHOSEN_TAG" ]; then
    mv "runs_q1/q1_A_diff_w${TAG}_s0" runs_q1_screen/
  fi
done

df -h /mnt/c
$PY -m q1.train --variant A --mode diff --seed 0 \
  --steps 50000 --snap_at 10000 --w "$CHOSEN_W" --out runs_q1
```

---

## 2. Independent Line-by-Line Audit of Unchecked Code Paths

### 2.1 `C` (`FullPredictor`) 16-Future Free-Run (`q1/sample.py:265–320, 396–399` & `pilot/models.py:338–370`) — **PASS**
- **No real frame `>= t0` can enter context:** `pred.full_pass(Hreal, A, P)` applies strictly causal attention (`causal=True`), so `feats_all[:, t0 - 1]` and cached `k, v` at indices `< t0` depend only on `0 .. t0 - 1`. `pred.rollout_init(cache, rows_traj, t0_f - 1)` sets `state["real"] = (arange(T)[None] <= (t0_f - 1)[:, None])` (`[R, T]`), masking out every cached real position `t0 .. T - 1` during all subsequent `rollout_step` calls.
  - *Adversarial CPU check:* Scrambling `img[:, t0:] = 255 - img[:, t0:]` (and actions/poses `>= t0 + horizon`) produced **`0.0` exact bit-for-bit diff** across `2 × 16 = 32` futures over 10 imagined steps.
- **No cross-future leakage:** At `i = 0`, `h` reads `feats_all[rows_traj, t0_f - 1]` and draws 16 independent `eps` vectors; at `i >= 1`, `rollout_step` embeds `z_prev[:, None]` (`[R, 1, DM]`), appends `(k, v)` along sequence axis `dim=2`, and runs `scaled_dot_product_attention` independently per batch row `r in 0 .. R - 1`.
  - *Adversarial CPU check:* Corrupting futures `1..31` by `×1000` at fixed batch size `32` produced **`0.0` exact bit-for-bit diff** on future `0`; comparing incremental `C` against brute-force `FullPredictor.features` on 16 explicit `[1001, 256]` history buffers matched to `3.10e-6` (`fp32` rounding).

### 2.2 `q1/train.py:loss_backward_exact` (`Bh` Chunked Backward, `lines 267–392, 554–601`) — **PASS**
- Draws `(t, s, sigma_tf, eps_tf, sigma_ro, eps_ro)` upfront in the exact order and shapes of `compute_losses` (`lines 299–308`).
- Enforces `pred.real_upto = None` on each TF chunk (`line 324`) and `pred.real_upto = sc - 1` (`1-D LongTensor`) on each rollout chunk (`line 348`), restoring `prev_ru` in `finally` (`line 373`).
- Applies rollout stop-grad and `latent_norm` identically via `_pred_loss_and_feed` (`lines 141, 354–363`), divides each equal-sized chunk (`M % chunks == 0`, `NR % chunks == 0`) by `chunks` (`line 366`), and propagates encoder gradients once via `H.backward(Hd.grad)` (`line 375`).
- On CUDA OOM (`lines 554–597`), restores **both** `gen` and `diff_gen` states alongside `rng` before retrying with `2 × nch`.

### 2.3 `q1/eval_uncertainty.py`: `ProbabilisticCell`, Calibration, Risk–Coverage/AURC, Confidently-Wrong, and Pooling — **PASS**
- **Exact associative pooling (`lines 284–461, 715–740`):** Every field of `ProbabilisticCell` (`tp, tn, fp, fn`, `brier_*_sum`, `ll_*_sum`, `vote_entropy_sum`, `bald_sum`, `n_confident`, `n_confidently_wrong`, 10-bin `cal_*_{n,p,y}`, `rc_vote`, `rc_bald`) is an additive count or sum over fixed bin boundaries. Merging the 4 `DISJOINT_HBINS` into `h1_100` (`lines 725–736`) and merging `per_start` into `pooled` (`lines 731, 735`) is mathematically exact (`0.0` merge diff verified across 5,000 random 16-future tiles on CPU).
- **Calibration bins (`lines 355–365, 400–420`):** `clip(floor(p * 10), 0, 9)` partitions `[0, 1]` into 10 equal-width bins (including `1.0` in bin 9) and computes exact weighted L1 ECE $\sum_b (n_b / n) |\bar{y}_b - \bar{p}_b|$.
- **Confidently-wrong (`lines 347–353, 455–458`):** `conf_w = (k >= 15)` and `conf_f = (k <= 1)` (disjoint for `N = 16`); `cwrong = (conf_w & ~y) | (conf_f & y)` counts tiles where `>= 15/16` futures are wrong, reporting both unconditional `n_confidently_wrong / n` (primary) and conditional `n_confidently_wrong / n_confident` (secondary).
- **Risk–coverage & AURC (`lines 108–189, 217–222, 366–374`):** Proportional tie-splitting (`lines 171–175`) and the analytical piecewise-hyperbolic integral `(rg * ng + (e0 - rg * m0) * ln(m1 / m0)) / N_tot` (`lines 144–157`) are exact. *Transparent note (no change needed):* `rc_vote` uses the 9 exact levels `min(k, 16 - k)` (`0.000e+00` diff vs. unbinned), while `rc_bald` streams into `BALD_RC_BINS = 2048` bins over `[0, ln 2]` (bin `0` exact for `bald == 0`, width `3.39e-4 nats`) for `O(1)` RAM; on 5,000 tiles, `2048`-bin AURC matched unbinned `risk_coverage_exact` to **`6.8e-6`** (`0.0007 pp`).
- **`long_term` coverage share `c` (`lines 521–535`):** `real_sel = selv_step & (sel_step >= 0) & (sel_step < int(t0_val))` strictly restricts `c` to fetched **real** memories `< t0`, even when `Bh` is evaluated in `--normal_mode`.

### 2.4 Audit of `tests_q1/` & Remaining Spec v2 Cross-Check
- All `36` non-git CPU test cases in `tests_q1/` (plus `git diff fd13a31..4a674e6 -- pilot/ pilot_mm/` and all 4 frozen-file SHA-256s in `q1/README.md:170–173`) ran and **passed (`0` failures)**.
- The only test-validity gaps found are the 3 non-blocking items listed in Ranked Fix #2 (`test_09` diffing `origin/q1-uncertainty` instead of `fd13a31`, `test_07` testing `risk_coverage_exact` instead of `ProbabilisticCell`'s binned RC + `merge`, and `test_05` omitting `C`).
- Cross-checking every remaining line of `q1/` against `SPEC_stage1_mm_stochastic.md` v2 (`fd13a31`) found **zero discrepancies**.

---

## 3. Confirmation of Note on the Screen's Reconstruction Filter

**Confirmed with exact sweep numbers (`results/mm_lm_sweep.json`, `results/mm_judge_compare.json`):**  
At `lam0@10000` (`runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt`), the pilot's `MMDecoder` was trained solely on predicted `z-hat` (`loss_tf + loss_ro`), never on real encoder codes `z`. Consequently, at 10k steps its pixel MSE on real `z` was **`2.84×` higher** than on `z-hat` (`imgmse_realz = 0.005094` vs. `imgmse_zhat = 0.001794`), lowering its real-code judge accuracy to **`86.34%`** (`86.27%` on all 500 val episodes) vs. `88.35%` on `z-hat` (and `91.01%` on raw images). Even slight latent alignment at `lam0.01@10000` raised `realz_acc` to **`89.08%`** (`imgmse_realz = 0.001701`). Because Q1 trains `MMDecoder` **directly on real `z`** (`L_rec`), any non-collapsed Q1 candidate should score `~89–90%` (`~5 pp` above the `ref - 2 pp` floor), making the `0.5×` `spread_2048` and `eff_rank_2048` checks the primary active guards (while `realz_judge_acc` remains a valid backstop against extreme `w` overwhelming `L_rec`).
