# Stage 1 (`q1/`): Stochastic Predictor and Uncertainty Measurement on Memory Maze

Authoritative specification: `plans/SPEC_stage1_mm_stochastic.md` (**v2, 29 Dec 2026, final for building**).  
Master plan: `plans/PLAN_Q1_uncertainty.md` (**v2, final**).  
Branch: `q1-uncertainty`.

All new code lives strictly in `q1/` and `tests_q1/`, importing `pilot/` and `pilot_mm/` read-only with zero edits to either directory. Every `q1/` module imports `pilot_mm.models` before `pilot.models` so `PILOT_N_AGE = 25` is bound before `pilot.models` initializes.

---

## 1. Recorded EDM / DIAMOND / JEDI Values

Implemented in `q1/edm.py` and `q1/denoiser.py` (`EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)`):

- **Preconditioning (`sigma_data = 1.0`, as in JEDI):**
  - `c_skip(sigma) = 1 / (sigma^2 + 1)`
  - `c_out(sigma) = sigma / sqrt(sigma^2 + 1)`
  - `c_in(sigma) = 1 / sqrt(sigma^2 + 1)`
  - `c_noise(sigma) = ln(sigma) / 4`, embedded via `sinus(1000.0 * c_noise)`
  - `D(x, sigma, h) = c_skip * x + c_out * F(c_in * x, c_noise, h)` (computed in `float32`; `latent_norm` is **never** applied inside `EDMDenoiser`, only to codes fed back into history or decoded)
- **Training noise distribution:**
  - `ln(sigma) ~ N(-0.4, 1.2^2)`, clipped to `[0.002, 20.0]`, no offset noise (`sigma_offset_noise = 0`)
  - Stable `float32` loss: `MSE(F(c_in * x, c_noise, h), (sg(z_next) - c_skip * x) / c_out)` where `x = sg(z_next) + sigma * eps` (`z_next` detached in **both** the noised input and the regression target)
- **Karras schedule & Euler ODE sampler:**
  - `sigma_max = 5.0`, `sigma_min = 0.002`, `rho = 7`, `n_steps = 3` (`5` supported as a side check), `S_churn = 0`, no offset noise
  - For `n_steps = 3`: `sigmas = [5.0, 0.2831..., 0.002, 0.0]`
  - **Source:** JEDI does not print these schedule numbers (Tables 2–3, pp. 23–24); JEDI App. B (p. 22) states it uses the DIAMOND library (`diamond/config/trainer.yaml`) with only warm-up and `sigma_data = 1.0` changed. Generic Karras EDM defaults (`sigma_max = 80`) are **not** used.
  - **Explicit difference from DIAMOND's sampler code:** `q1/edm.py` initializes the ODE at `x_0 = sigma_max * randn` ($x_0 \sim \mathcal{N}(0, \sigma_{\max}^2 \mathbf{I})$, variance `25.0`, per Karras EDM Alg. 1 line 1, p. 4), so `c_in(5.0) * x_0` has variance `25/26 = 0.962` matching training's unit-variance `c_in * (z + sigma * eps)`. We explicitly do **not** reproduce DIAMOND's `diamond/src/models/diffusion/diffusion_sampler.py:36` bug of unscaled `x = torch.randn(...)` (which shrinks input variance by `26x`).

---

## 2. Recorded Deviations from JEDI and from the Pilot

- **From JEDI:**
  - 256-number vector code with parameter-free `LayerNorm` (`latent_norm`) instead of a `16 x 8 x 8` tensor with `tanh` clamp.
  - Residual MLP denoiser (`EDMDenoiser`) conditioned on the predictor's context vector `h` instead of a small convolutional U-Net on 4 stacked frames.
  - A pixel decoder (`MMDecoder`) trained on real frames (`L_rec` only).
  - No reward or termination heads.
- **From the deterministic Memory Maze pilot (`pilot_mm/`):**
  - No pixel loss on predicted codes (`L_rec` is evaluated only on real target frames from real encoder codes `z`).
  - Pure latent prediction target (`L_diff` in `diff` mode, `L_reg` in `det` mode; total loss `L_rec + w * L_pred`).
  - Gradient stopped between rollout steps (one-shot denoised estimate or regression output is detached and passed through `latent_norm` before being written into rollout history).
  - Encoder learning rate `0.3 x base` in **both** `diff` and `det` modes (applied every step via parameter-group `lr_scale`).
- **Noise schedule source:** DIAMOND (`diamond/config/trainer.yaml`), inherited by JEDI (App. B, p. 22).

---

## 3. CLI Commands

Always use the existing pilot Python environment (`/home/aarnav/attjep/.venv/bin/python`) and read-only dataset root (`MM_DATA=/home/aarnav/attjep/data_mm/9x9`, the default in `pilot_mm/data.py`). Never create a new venv or copy data/checkpoints.

```bash
PY=/home/aarnav/attjep/.venv/bin/python
export MM_DATA=/home/aarnav/attjep/data_mm/9x9

# 1. CPU test suite (all 12 spec tests, incl. Test 12b)
$PY -m pytest -v tests_q1

# 2. Weight screen: three 10k screen runs on the 50k LR schedule (stopped & snapshotted at 10,000)
for W in 0.001 0.01 0.1; do
  $PY -m q1.train --variant A --mode diff --seed 0 \
    --steps 50000 --stop_at 10000 --snap_at 10000 --w "$W" --out runs_q1
done

# 3. Pre-registered weight-screen evaluation & decision on TUNE-100 (scores ckpt_step10000.pt)
$PY -m q1.screen \
  --ref_ckpt /home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt \
  --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt \
  --cand 0.001=runs_q1/q1_A_diff_w0p001_s0/ckpt_step10000.pt \
         0.01=runs_q1/q1_A_diff_w0p01_s0/ckpt_step10000.pt \
         0.1=runs_q1/q1_A_diff_w0p1_s0/ckpt_step10000.pt \
  --out results_q1/screen_decision.json

# 3b. Isolate the two unchosen screen runs (0-byte mv into runs_q1_screen/) and resume chosen_w to 50k
#     (or run the full guarded PC chain via: bash q1/run_stage1_pc.sh)

# 4. Uncertainty evaluation (primary T0S_Q1, real-only, N=16, 3 Euler steps, <= 160 concurrent futures)
$PY -m q1.eval_uncertainty \
  --ckpt runs_q1/q1_Geom_diff_w0p01_s0/ckpt_final.pt \
  --variant Geom --mode diff --split verdict --starts q1 \
  --n_futures 16 --n_steps 3 --max_futures 160 \
  --out results_q1/verdict_Geom_diff_s0.json

# 5. Side checks & diagnostics (reported alongside, never used to choose)
#    (i) 5 Euler steps:                --n_steps 5
#    (ii) Deterministic avg-guess (a): --reading avg_guess  (x=0 at sigma_max=5.0, out-of-training-distribution)
#    (iii) Deterministic mean-code (b):--reading mean_code  (latent_norm(mean_n z_s^(n)), not fed back)
#    (iv) Shared-memory diagnostic:    --shared_memory      (Bh and E; preserves Bh learned bias)
#    (v) Bh pilot normal mode:         --normal_mode        (allows imagined frames as memory candidates)
#    (vi) Pilot starts comparison:     --starts pilot       (500, 600, 700, 800, 900)
```

---

## 4. TUNE-100 Category Recount (0 Mismatches vs. Carbon Task C)

Measured on CPU over the `100` TUNE episodes (`configs/mm_val_tune_verdict_split.json["tune"]`) for `T0S_Q1 = (32, 75, 150, 500, 800)` and `horizon = 100`. Every single cell matches Carbon's Task C table with **0 mismatches** (`21` of `60` per-start cells `< 1,000`, marked `under_1000: true` in evaluation outputs):

| Start (`t0`) | `h1-10` (`in_win / long_term / never`) | `h11-25` (`in_win / long_term / never`) | `h26-50` (`in_win / long_term / never`) | `h51-100` (`in_win / long_term / never`) |
| --- | --- | --- | --- | --- |
| `32` | `5,800 / 1,820 / 2,518` | `1,252 / 7,548 / 7,231` | `0 / 14,364 / 12,823` | `0 / 34,452 / 19,560` |
| `75` | `6,035 / 3,787 / 1,363` | `1,082 / 11,766 / 2,992` | `0 / 23,021 / 4,311` | `0 / 46,899 / 6,767` |
| `150` | `6,532 / 3,856 / 82` | `1,264 / 13,364 / 340` | `0 / 25,809 / 731` | `0 / 52,602 / 1,739` |
| `500` | `6,554 / 4,555 / 0` | `1,504 / 14,503 / 10` | `0 / 26,080 / 88` | `0 / 54,037 / 71` |
| `800` | `6,291 / 5,079 / 0` | `1,182 / 15,311 / 0` | `0 / 27,483 / 0` | `0 / 53,397 / 0` |
| **Pooled `T0S_Q1`** | **`31,212 / 19,097 / 3,963`** | **`6,284 / 62,492 / 10,573`** | **`0 / 116,757 / 17,953`** | **`0 / 241,387 / 28,137`** |

---

## 5. Measured GPU Memory, Step/Eval Time, and Disk Benchmark (RTX 3060 Ti 8 GB)

Measured on 2 real Memory Maze trajectories (replicated to exact `RECIPE` `batch_traj = 8` shapes for training; evaluated at both `bs_traj = 2` and the `R = 160` concurrent-futures cap `bs_traj = 10 x 1 start x 16 futures` with the frozen pixel judge).

### 5.1 Training (`batch_traj = 8`, `T = 1,001`, `128` TF targets + `16 x 4`-step rollouts, `bf16` autocast)

| Variant | Mode | Phase / Chunks | Trainable Params | Peak Alloc (MiB) | Peak Reserved (MiB) | Steady-State (`ms/step`) | Est. 10k / 50k Wall Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A` | `diff` | `chunks=1` | 15,432,579 | 4,657 | 5,634 | 279.1 +/- 25.4 | 46.5 min / 3.88 h |
| `A` | `det` | `chunks=1` | 7,438,211 | 4,452 | 5,574 | 262.7 +/- 28.7 | 43.8 min / 3.65 h |
| `E` | `diff` | `chunks=1` | 15,341,763 | 4,738 | 5,786 | 327.4 +/- 45.0 | 54.6 min / 4.55 h |
| `E` | `det` | `chunks=1` | 7,347,395 | 4,530 | 5,756 | 299.8 +/- 24.4 | 50.0 min / 4.16 h |
| `C` | `diff` | `chunks=1` | 15,432,579 | 5,082 | 6,028 | 289.0 +/- 14.7 | 48.2 min / 4.01 h |
| `C` | `det` | `chunks=1` | 7,438,211 | 4,872 | 5,874 | 259.1 +/- 12.2 | 43.2 min / 3.60 h |
| `Geom` | `diff` | `chunks=1` | 15,341,763 | 4,747 | 5,802 | 310.5 +/- 16.8 | 51.8 min / 4.31 h |
| `Geom` | `det` | `chunks=1` | 7,347,395 | 4,540 | 5,676 | 282.3 +/- 27.5 | 47.0 min / 3.92 h |
| `D` | `diff` | `chunks=1` | 15,341,763 | 4,747 | 5,802 | 294.7 +/- 26.9 | 49.1 min / 4.09 h |
| `D` | `det` | `chunks=1` | 7,347,395 | 4,540 | 5,676 | 269.9 +/- 10.0 | 45.0 min / 3.75 h |
| `Bh` | `diff` | hard `k=8`, `chunks=1` | 15,440,579 | 5,639 | 6,622 | 363.1 +/- 28.3 | ~7.1 h (50k blended) |
| `Bh` | `diff` | soft `k=985`, `chunks=4` | 15,440,579 | 3,169 | 4,354 | 1,109.5 +/- 68.8 | (20% soft, 30% anneal, 50% hard) |
| `Bh` | `det` | hard `k=8`, `chunks=1` | 7,446,211 | 5,428 | 6,454 | 288.9 +/- 8.2 | ~6.4 h (50k blended) |
| `Bh` | `det` | soft `k=985`, `chunks=4` | 7,446,211 | 2,991 | 4,222 | 1,160.2 +/- 26.3 | (20% soft, 30% anneal, 50% hard) |

All 6 variants in both modes fit within 8 GB VRAM with zero setting reductions.

### 5.2 Evaluation (`T0S_Q1 = (32, 75, 150, 500, 800)`, `N = 16` for `diff` / `N = 1` for `det`, `horizon = 100`)

| Variant | Mode | `bs_traj=2` (`s/traj`) | `bs_traj=2` Alloc / Res (MiB) | Cap `R=160` (`bs_traj=10`) Alloc / Res (MiB) | Cap `R=160` Proj. (`s/traj`) | Proj. TUNE-100 (min) | Proj. VERDICT-400 (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` | `diff` | 8.13 | 367 / 606 | 767 / 998 | 2.50 | 4.2 | 16.7 |
| `A` | `det` | 4.41 | 337 / 592 | 438 / 596 | 1.20 | 2.0 | 8.0 |
| `E` | `diff` | 9.94 | 367 / 606 | 767 / 998 | 3.54 | 5.9 | 23.6 |
| `E` | `det` | 4.60 | 336 / 590 | 438 / 596 | 1.43 | 2.4 | 9.5 |
| `C` | `diff` | 7.56 | 394 / 626 | 1,250 / 1,912 | 3.04 | 5.1 | 20.3 |
| `C` | `det` | 4.22 | 337 / 604 | 438 / 598 | 1.10 | 1.8 | 7.3 |
| `Geom` | `diff` | 9.65 | 367 / 606 | 777 / 998 | 3.26 | 5.4 | 21.7 |
| `Geom` | `det` | 5.26 | 336 / 590 | 438 / 596 | 2.23 | 3.7 | 14.9 |
| `D` | `diff` | 12.91 | 367 / 606 | 777 / 998 | 2.64 | 4.4 | 17.6 |
| `D` | `det` | 5.13 | 336 / 590 | 438 / 596 | 1.43 | 2.4 | 9.5 |
| `Bh` | `diff` | 10.01 | 367 / 606 | 770 / 998 | 2.93 | 4.9 | 19.5 |
| `Bh` | `det` | 7.08 | 337 / 590 | 439 / 596 | 1.31 | 2.2 | 8.7 |

All variants fit `max_futures = 160` comfortably on 8 GB VRAM (worst-case `C diff` peaks at `1,250` allocated / `1,912` reserved MiB).

### 5.3 Checkpoint & Stage 1 Disk Budget

Measured exact serialized sizes in `/tmp` (deleted immediately after measuring):

| Model Type | `ckpt_init.pt` (MiB) | `ckpt_final.pt` (model + AdamW, MiB) | Total per Completed Run (incl. ~2 MiB logs/JSON) |
| --- | ---: | ---: | ---: |
| `diff` (`A`, `C`, `E`, `Geom`, `D`, `Bh`) | 58.92 – 58.96 | 176.78 – 176.90 | ~238 MiB (`0.23 GiB`) |
| `det` (`A`, `C`, `E`, `Geom`, `D`, `Bh`) | 28.41 – 28.45 | 85.25 – 85.38 | ~116 MiB (`0.11 GiB`) |

- **C: free space (`df -h /mnt/c`):** `43 GiB` free (`~15 GB` usable budget; hard stop floor `< 5 GB` free).
- **Projected Stage 1 PC runs (Spec v2 Section 6):**
  - Weight screen (`3 x A diff`, 10k): `~0.70 GiB` (peak transient `+0.17 GiB` while `ckpt_latest.pt` exists).
  - Seed-0 50k PC runs (`A, Geom, Bh` x `{diff, det}` = `3 diff + 3 det`): `~1.04 GiB`.
  - **Total Stage 1 PC footprint:** **`~1.74 GiB`**, leaving **`~41.3 GiB`** free on `C:` (well above the `5 GB` floor).
  - Even the full multi-seed Stage 1 matrix (`3` screen + `36` full runs on Arsh's GPUs) totals only **`~6.92 GiB`**.

---

## Scoring-Code Freeze

- **Freeze commit:** `305a56641de8cb6aacaf67b01fad6adcba587898` (`q1-uncertainty`)
- **Frozen files & SHA-256 checksums:**
  - `q1/edm.py`: `da1ed4f0bb8f421544f928e9a19f607186889c72e293545f01c4d0b17323cd1e`
  - `q1/sample.py`: `3f61b4fd628979673d57365e669a287ed13d933cea6748ef69a570d8ab17c323`
  - `q1/eval_uncertainty.py`: `afc162bbb54f34a6b9a44dd37d73d4d0c71578f626e70d951f905d242d8ba980`
  - `q1/screen.py`: `9559c02f4f15b2c38063ae74c0f1f2f19c4d888958752e2030fdbb15b0df942f`

> Frozen before any stochastic training or evaluation result exists. Covers `q1/edm.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, and `q1/screen.py`. Any later change to any of these files requires a written reason recorded in `q1/README.md`, explicit user approval before running, and re-running every evaluation or screen decision already completed.

---

## Power-Loss Recovery Rule (Part 1 → Gate → Part 2)

After any future power loss or unexpected shutdown during the PC Stage 1 chain:

- **If `logs_q1/stage1_gate.log` shows the gate has already acted** (i.e., `GATE TRIGGERED` / handoff to Part 2 occurred): relaunch **only** `q1/run_stage1_pc_part2.sh` plus `q1/disk_watchdog.sh` targeting Part 2's PID — **never** relaunch `q1/run_stage1_pc.sh`.
- **If `logs_q1/stage1_gate.log` has not acted yet:** relaunch `q1/run_stage1_pc.sh` first, confirm `logs_q1/stage1_pc.pid` holds the new PID, then launch `q1/stage1_gate.sh` within a minute (and launch `q1/disk_watchdog.sh` for the new PID).
