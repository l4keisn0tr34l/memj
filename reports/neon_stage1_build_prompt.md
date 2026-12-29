# Stage 1 Build Prompt for Neon (`q1-uncertainty`) + Line-by-Line Spec v2 Coverage Check — Carbon

**Source of truth audited:** `origin/q1-uncertainty` @ `fd13a31` (`fd13a311a9d739f44041ab71c445c06e90e084c0`)  
- `plans/SPEC_stage1_mm_stochastic.md` (v2, 29 Dec 2026, final for building)  
- `plans/PLAN_Q1_uncertainty.md` (v2, 29 Dec 2026, final)  
- Pilot scoring review findings incorporated from `reports/carbon_pilot_scoring_review.md`.

**Structure of this file:**
1. **Part I — Paste-Ready Build Prompt for Neon** (copy everything inside the `PROMPT START` / `PROMPT END` block into a fresh Neon conversation).
2. **Part II — Line-by-Line Coverage Check Against Spec v2 & Open Questions for the User** (clearly separated below Part I; Carbon did **not** resolve any open spec ambiguities unilaterally).

---

## Part I — Paste-Ready Build Prompt for Neon

<!-- ==================== PROMPT START ==================== -->

You are in **BUILD mode (Neon)** in a fresh conversation, building **Stage 1: stochastic predictor and uncertainty measurement on Memory Maze** on branch `q1-uncertainty`.

### 0. Authoritative Spec, Workspace Isolation, and Hard Rules

1. **Read the authoritative files first** (after creating your worktree in Step 1):
   - `plans/SPEC_stage1_mm_stochastic.md` (Status: **v2, 29 Dec 2026, final for building**; commit `fd13a31` or later on `origin/q1-uncertainty`)
   - `plans/PLAN_Q1_uncertainty.md` (**v2, final**)
2. **Workspace isolation (MANDATORY):**
   - Work **ONLY** in a **NEW git worktree** `/home/aarnav/attjep-q1` on branch `q1-uncertainty`, created from `origin/q1-uncertainty`:
     ```bash
     git -C /home/aarnav/attjep fetch origin q1-uncertainty
     git -C /home/aarnav/attjep worktree add -B q1-uncertainty /home/aarnav/attjep-q1 origin/q1-uncertainty
     ```
   - **NEVER** edit, move, clean, or check out anything in `/home/aarnav/attjep` (`main`) or `/home/aarnav/attjep-next` (`next-steps`).
   - **NEVER** edit any file under `pilot/` or `pilot_mm/` (verified in Test 9 via `git diff --stat`). All new code goes **strictly** in `q1/` and `tests_q1/` (plus `q1/README.md`) and imports existing `pilot` / `pilot_mm` modules read-only.
3. **No simulator labels in training (MANDATORY):**
   - No training path of any method may read `maze_layout`, ray-cast visibility (`vis`), or oracle picks (`oracle_*.npz`). They are read **only** by the oracle ceiling variant `D` and by evaluation.
4. **Disk & Python Environment Traps (CRITICAL — READ BEFORE RUNNING ANYTHING):**
   - Windows `C:` currently has `~43.4 GiB` free, the user's usable budget is **`~15 GB`**, and the WSL virtual disk (`ext4.vhdx`, non-sparse) **never gives space back to Windows** even after files are deleted inside WSL.
   - **`data_mm/9x9` (`~90 GB`) is untracked** and will NOT exist in `/home/aarnav/attjep-q1`. Point to `/home/aarnav/attjep/data_mm/9x9` via environment variable `MM_DATA=/home/aarnav/attjep/data_mm/9x9` (supported by `pilot_mm/data.py:30`) AND/OR create read-only symlinks (`ln -s /home/aarnav/attjep/data_mm /home/aarnav/attjep-q1/data_mm`). **NEVER copy any dataset or checkpoint file.**
   - Untracked pilot checkpoints required for evaluation and the later weight screen live in `/home/aarnav/attjep/`:
     - Frozen pixel judge: `/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` (`47,000` steps)
     - 10k `λ = 0` `A` reference snapshot: `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` (if missing, stop and ask)
     - Frozen TUNE (`100`) / VERDICT (`400`) validation split JSON (tracked in `q1-uncertainty`): `configs/mm_val_tune_verdict_split.json`
   - **Reuse the existing pilot Python environment:** **`/home/aarnav/attjep/.venv/bin/python`** (`Python 3.12.3`, `torch 2.11.0+cu128`). Do **NOT** use `/home/aarnav/attjep/.venv_mm` (it lacks PyTorch), and **NEVER create a new venv** (`~7 GB` permanent VHDX growth).
   - **Pre-run disk check:** Before every run (including benchmarks), estimate its disk use (checkpoints, logs, evaluation outputs) and check free space on `C:` via `df -h /mnt/c`. If any run would leave **`< 5 GB` free on `C:`**, **STOP and ask**. Delete nothing without explicit user approval.
5. **No silent builder choices:**
   - Every choice not fixed in `plans/SPEC_stage1_mm_stochastic.md` v2 is a **stop-and-ask**, never a builder's choice.
   - Do **NOT** make silent changes (such as freezing the encoder, shrinking training batch sizes, reducing `N = 16` futures, dropping starts, or widening grids) to fit memory, disk, or time: if a spec number does not fit, **stop and report options**.
   - Commit in small, logical steps with clear commit messages, and push **`q1-uncertainty` only** (`git push origin q1-uncertainty`).
6. **Hard Stop Boundary for This Session:**
   - Follow the exact sequence **Step 1 (Build `q1/`) → Step 2 (All 12 CPU tests pass) → Step 3 (2-trajectory GPU memory/time + disk benchmark & TUNE category recount) → Step 4 (Scoring-code freeze hash in `q1/README.md`) → Step 5 (STOP, push `q1-uncertainty`, and report)**.
   - **NO GPU training runs (not even the 10k weight screen)** may be started until the code is reviewed and the user approves. (The 2-trajectory step/batch timing & peak-VRAM measurement in Step 3 is the **only** GPU execution allowed before stopping, and must not leave multi-checkpoint run artifacts on disk.)

---

### 1. Ordered Build Specification (`q1/`)

#### 1.1 Codebase Compatibility Traps to Handle Cleanly (Without Editing `pilot/` or `pilot_mm/`)
- **Import-order invariant (`pilot_mm/models.py:16–18`):** Always import `pilot_mm.models` **before** `pilot.models` in every `q1/` entry point so `os.environ["PILOT_N_AGE"] = "25"` is set before `pilot.models` binds `N_AGE` (otherwise `pilot.models` defaults to `N_AGE = 16` and `pilot_mm.models` raises an `AssertionError`).
- **`real_upto` tensor support (`pilot/models.py:224` on `q1-uncertainty`):** `WindowPredictor.real_upto` on `q1-uncertainty` accepts either an `int` or a 1-D `LongTensor [N]`, restricting retrieval candidates to `j <= min(t - W, real_upto)` (including for `retrieval == "oracle"` used by `D` and `Geom`). Always reset `pred.real_upto = None` in a `try ... finally` block after rollout/evaluation calls.
- **Batch-size-independent seeding of `E` (`Spec v2 Section 3, line 58` + Pilot Audit finding):** In `pilot/models.py:WindowPredictor.select`, `retrieval == "random"` draws `torch.rand((Nn, M, T), device=H.device, generator=gen)` across all `Nn` batch rows at once, which makes sequential draws depend on `bs_traj`. Without editing `pilot/models.py`, `q1/sample.py` must ensure that both Euler sampler noise **and** `E`'s random picks are seeded deterministically per `(trajectory_id, start, future, step)` so evaluation results are bit-identical regardless of batch size (`bs_traj = 1` vs `10`), while leaving `model.predictor.features` unchanged so Test 3 matches the pilot model's picks for fixed inputs.
- **Shared-memory diagnostic for `Bh` (`Spec v2 Section 3, line 56`):** Do **NOT** pass `force_sel` into `WindowPredictor.features` for `Bh`: `pilot/models.py:301` overwrites `bias` with zeros, stripping `Bh`'s learned `log_softmax(logits) + log(k)` weights. Without editing `pilot/models.py`, compute future 1's `(sel, selv, bias)` via `pred.select(...)` and share all three tensors `(sel, selv, bias)` across all `N = 16` futures (verified in Test 12).
- **Exact micro-pooled confusion counts (`Pilot Audit finding`):** Pool raw confusion counts `(TP, TN, FP, FN)` additively across batches, trajectories, and starts before computing raw accuracy, class-balanced accuracy `0.5 * (TPR + TNR)`, calibration bin totals, and confidently-wrong rates — never macro-average balanced accuracy across batches or trajectories.

#### 1.2 `q1/edm.py` — EDM Preconditioning, Noise Distribution, Karras Schedule, Euler Sampler
Implement with these **exact fixed values** (`Spec v2 Section 1, line 15`):
- `sigma_data = 1.0` (as in JEDI):
  - `c_skip(sigma) = sigma_data^2 / (sigma^2 + sigma_data^2) = 1 / (sigma^2 + 1)`
  - `c_out(sigma) = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2) = sigma / sqrt(sigma^2 + 1)`
  - `c_in(sigma) = 1 / sqrt(sigma^2 + sigma_data^2) = 1 / sqrt(sigma^2 + 1)`
  - `c_noise(sigma) = ln(sigma) / 4`
- **Training noise sampling:** `ln(sigma) ~ N(-0.4, 1.2^2)`, clipped to `[0.002, 20.0]`, **no offset noise** (`sigma_offset_noise = 0`).
- **Karras schedule & Euler sampler:** `sigma_max = 5.0`, `sigma_min = 0.002`, `rho = 7`, `3` steps (`5` steps supported for the Section 3 side check), `S_churn = 0`, no offset noise.
  - Do **NOT** use generic Karras EDM defaults (`sigma_max = 80` would start 3-step sampling at a noise level training almost never sees).
  - Record in `q1/README.md` that JEDI Tables 2–3 (pp. 23–24) do not print `P_mean, P_std, sigma_min, sigma_max`, and its App. B (p. 22) states it uses the DIAMOND library with only warmup (`1000`) and `sigma_data = 1` changed, so these come from DIAMOND (`diamond/config/trainer.yaml`).

#### 1.3 `q1/denoiser.py` — `EDMDenoiser`
Implement `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` (`Spec v2 Section 1, line 16`):
- Residual MLP with adaptive LayerNorm conditioning on `(noise level, context h)`, based on `pilot.models.Denoiser` (copied into `q1/denoiser.py`, **not** edited in place in `pilot/models.py`), using EDM preconditioning instead of the cosine schedule.
- **Noise embedding:** `sinus(1000 * c_noise)` (scaling `c_noise = ln(sigma) / 4` by `1000` because `Denoiser.sinus` frequencies were built for integer steps up to `1,000`).
- **Output:** `D(x, sigma, h) = c_skip * x + c_out * F(c_in * x, c_noise, h)`, the clean next-code estimate.
- **`latent_norm` rule:** `latent_norm` is **NOT** applied inside `EDMDenoiser`; it is applied **only** to codes that are fed back into history or decoded.

#### 1.4 `q1/model.py` — `Q1WorldModel(variant, mode)`
Implement `Q1WorldModel(variant, mode, W=16, k=8)` (`Spec v2 Section 1, lines 17, 23`):
- Variants: `A` (no memory), `E` (random; evaluated real-only as `E-real`), `C` (full attention), `Geom` (position-based; default base for the method), `D` (oracle; ceiling), `Bh` (content-only; sub-question).
- Modes: `"diff"` and `"det"`.
- Uses the exact same `MMEncoder`, `MMDecoder`, and `build_predictor(variant, W, k)` as `pilot_mm.models.MMWorldModel` (unchanged retrieval and `real_upto` masking).
- `mode == "diff"`: `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` on context `h` from `predictor.features` (or `full_pass` / `rollout_step` for `C`).
- `mode == "det"`: the pilot's `LatentHead(192, 256)` regression on `h` (the deterministic twin).

#### 1.5 `q1/dataset.py` (or inside `q1/train.py`) — `Q1TrajData`
Implement `Q1TrajData` (`Spec v2 Section 2, line 35`):
- Do **NOT** use `pilot_mm.dataset.TrajData` for training (it loads `vis` unconditionally for every variant and stores `Geom`'s picks under `"oracle"` at `pilot_mm/dataset.py:131–154`).
- `Q1TrajData` must load training labels with keys **`("act", "agent_pos", "agent_dir")` only** (`never` reading `"vis"` or `"layout"`), open `oracle_train.npz` **only** when `variant == "D"`, and open `geom_train.npz` **only** when `variant == "Geom"` (enforced by a spy check in Test 8).

#### 1.6 `q1/train.py` — Training Recipe, Decoupled Losses, `0.3×` Encoder LR, `Bh` Chunked Backward, and Pre-Registered Weight Screen Code
Adapt from `pilot_mm/train.py` (`Spec v2 Section 2, lines 27–49`):
1. **Recipe (exact match to pilot `RECIPE`):**
   - Batch of `8` whole `1,001`-frame trajectories (`batch_traj = 8`), `128` teacher-forced targets (`tf_targets = 128`) and `16` four-step rollouts (`rollout_starts = 16`, `rollout_len = 4`) per trajectory.
   - `AdamW` with base `lr = 3e-4`, `betas = (0.9, 0.95)`, `weight_decay = 0.05` (`0.0` on `< 2`-D parameters), `warmup = 1,000` steps, cosine decay to `10%` (`min_lr_frac = 0.1`), `bf16` autocast, `grad_clip = 1.0`, `50,000` steps (`W = 16`, `k = 8`).
   - `Bh` soft-to-hard schedule (`pilot.train.bh_k`, `soft_end = 0.2`, `hard_from = 0.5`).
   - Rollout retrieval restricted to real frames before each rollout start: `real_upto = s - 1` (`1-D LongTensor` over the `B * 16` rollout rows during the rollout pass; `None` during the teacher-forced pass).
   - Pilot's exact per-step resumable seeds: `ds.batch_indices(seed, step, n, b)` (`[seed, step, 7]`) and `np.random.default_rng([seed, step, 11])` for `t` and `s`.
2. **Losses (`z = encoder(img)`, `LayerNorm` without affine):**
   - **`L_rec`**: `image_mse(decoder(z), frame)` on the **real frames at the target positions**, as the **sum of two means**: teacher-forced targets (`t + 1`) plus rollout targets (`s + i + 1`), matching the pilot's `loss_tf + loss_ro`. Trains **encoder and decoder only** (never predictor/denoiser/head).
   - **`L_diff` (`mode == "diff"`)**: `x = sg(z_next) + sigma * eps` (**detach `z_next` in BOTH the noised input `x` and the regression target!**); loss = `mean(||F(c_in * x, c_noise, h) - (sg(z_next) - c_skip * x) / c_out||^2)` computed in **`float32`** (EDM's weighted loss in stable `F`-residual form). Sum of the teacher-forced mean and the rollout mean, as in the pilot. Trains **predictor and denoiser**, and **encoder through context `h` only**.
   - **`L_reg` (`mode == "det"`)**: `MSE(LatentHead(h), sg(z_next))` in `float32`, sum of the teacher-forced mean and the rollout mean at the exact same positions.
   - **Total loss:** `L_rec + w * L_diff` (or `L_rec + w * L_reg`). **No pixel loss on predicted codes.**
   - Log unweighted `L_rec` and `L_diff` (or `L_reg`) — specifically ensuring step `0` and step `1,000` are logged cleanly (`Spec v2 line 42`) — plus sample pixel MSE (logged for monitoring only, never used to choose `w`).
3. **Encoder learning rate = `0.3 × base` in BOTH modes (`Spec v2 line 34`):**
   - Each optimizer parameter group must carry `"lr_scale"`: **`0.3`** for encoder parameter groups (decay and no_decay), **`1.0`** for all other parameter groups (predictor, denoiser/head, decoder).
   - Every step must set `g["lr"] = g["lr_scale"] * lr_at(step, args.steps, R)` (do NOT overwrite `g["lr"]` with unscaled `lr_at` as `pilot_mm/train.py:227–228` did; verified after an optimizer step in Test 4).
4. **Rollout feedback with stop-grad (`Spec v2 line 39`):**
   - Across the `L = 4` rollout steps, feed back at each step the denoiser's one-shot clean estimate from that training pass (`c_skip * x + c_out * F` in `diff` mode) or the regression output (`LatentHead(h)` in `det` mode), **detached (`.detach()`) and passed through `latent_norm`**, into `Hr[rr, s + i + 1]` (window predictors) or `pred.rollout_step(state, z_feed, ...)` (`C`). Gradient is stopped between rollout steps.
5. **`Bh` chunked exact backward on 8 GB (`Spec v2 line 36`):**
   - Port `loss_backward_exact` (and OOM chunk-doubling logic) into `q1/train.py` for the new `L_rec + w * L_diff` / `L_rec + w * L_reg` objective, with `real_upto = s - 1` on rollout chunks and rollout stop-grad. Verify exact gradient equivalence between `chunks = 1` and `chunks = 2` in Test 11 (draw all random numbers `t`, `s`, `sigma`, `eps` consistently so `1` chunk and `2` chunks evaluate the exact same objective).
6. **Pre-registered weight screen evaluator/driver (build code & test on synthetic/CPU; DO NOT launch 10k GPU runs in this session!):**
   - Implement the pre-registered weight-screen evaluation & decision logic (`Spec v2 lines 41–49`) ready to run after approval:
     - Grid: Variant `A`, `mode="diff"`, `seed=0`, `10,000` steps, `w in {0.001, 0.01, 0.1}`.
     - Reference checkpoint: `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` (if missing: stop and ask). Re-measure on **TUNE (`100` validation episodes from `configs/mm_val_tune_verdict_split.json`), frames `501–1000`**: code spread (mean per-dimension std), effective rank (`collapse_stats`), and judge accuracy on frames decoded from real codes.
     - Reject any `w` if its code spread `< 0.5 × ref_spread`, OR effective rank `< 0.5 × ref_rank`, OR judge accuracy on frames decoded from real codes `< ref_realz_acc - 0.02` (`> 2` percentage points below reference).
     - Among passing `w`: choose the `w` with highest **TUNE free-run balanced accuracy of the majority vote (`N = 16`, starts as in Section 4)**; within `1` percentage point (`0.01`), choose the **larger `w`**. If no `w` passes: stop and report (never widen the grid).

#### 1.7 `q1/sample.py` — Parallel `N = 16` Imagination & Side Checks (`Spec v2 Section 3, lines 53–58`)
- **`N = 16` separate imagined futures per start:**
  - Each future keeps its **own history** (its own previous imagined codes appended at `s = t0 + i`), computes its **own context `h`**, and for history-reading pickers (`Bh`, `E`) fetches its **own memories**.
  - Main mode: retrieval candidates restricted to **real frames before the start only** (`real_upto = t0 - 1`, `geom_freerun(..., real_only=True)`, `oracle_freerun`).
  - `Bh` is also supported in the pilot's **"normal" mode** (`real_upto = None`, imagined frames allowed as memory candidates, `Spec v2 line 57`), while real-only remains primary.
- **Per imagined step (`diff` mode):**
  - `3` Euler steps (`n_steps = 3`) from `sigma_max = 5.0` to `sigma_min = 0.002` (then `0`), `rho = 7`, `S_churn = 0`, independent noise per future, fixed deterministic seeds per `(trajectory_id, start, future, step)`.
  - Output goes through `latent_norm`, is decoded (`clamp(0, 1)`) for the frozen judge (`judge(frame, true_pose_at_s)`), and the `latent_norm`-ed code is appended to that future's history at slot `s = t0 + i`.
- **Side checks (`Spec v2 line 55`, supported via flags/modes, reported alongside, never used to choose):**
  - `5` Euler steps (`n_steps = 5`);
  - Deterministic reading `(a)` ("average guess" rollout): one denoiser call at `sigma_max = 5.0` with `x = 0` at each step, `latent_norm`-ed and fed back (labelled explicitly as `x = 0` out-of-training-distribution);
  - Deterministic reading `(b)` (mean-code reading): at each step of the `N = 16` rollout, `latent_norm(mean_{n=1..16} z_s^{(n)})`, decoded and judged (**not** fed back).
- **Shared-memory diagnostic for `Bh` and `E` (`Spec v2 line 56`):**
  - Mode where all `16` futures still maintain their own histories and noise, **but** at each step all `16` futures share the memories fetched by future 1 (`n = 0`): for `Bh`, share future 1's `(sel, selv, bias)` (preserving `Bh`'s learned `bias`, never zeroing it with `force_sel`); for `E`, share future 1's `(sel, selv, bias)`.
- **PC memory batching & streaming (`Spec v2 line 58`):**
  - Cap concurrent futures on the 8 GB PC at **at most `160` futures at once** (e.g. `<= 10` trajectories `× 1` start `× 16` futures; for `C`, use `<= 80–160` as measured to fit 8 GB cleanly).
  - Seed random numbers (sampler noise, `E`'s picks) per `(trajectory_id, start, future, step)` so outputs are invariant to batch size.
  - Sum metrics **on the fly**; never write generated frames or latent histories to disk.

#### 1.8 `q1/eval_uncertainty.py` — Categories, Smoothing, Calibration, and Disagreement (`Spec v2 Section 4, lines 62–73`)
1. **Starts & horizon:**
   - Primary: `T0S_Q1 = (32, 75, 150, 500, 800)`, `HORIZON = 100`, horizon bands `HBINS = ((1, 10), (11, 25), (26, 50), (51, 100), (1, 100))`.
   - Secondary (reported separately for comparison with the pilot): `T0S_PILOT = (500, 600, 700, 800, 900)`, `HORIZON = 100`.
2. **Per-visible-tile categories (`seen_age_freerun` from `pilot_mm.oracle`):**
   - **`in_window`**: visible (`vis[s] == True`) and last real sighting `1 <= age <= 16`.
   - **`long_term`**: visible and `age > 16`:
     - For pickers with explicit selections (`E`, `Geom`, `D`, `Bh`): split into three strata by coverage share `c` = fraction of the `N = 16` futures whose fetched **real memories (`j < t0`)** show the tile (`vis[j, tile] == True`): **`c == 0`** (`0/16` futures cover it), **`0 < c < 1`** (`1/16 .. 15/16`), **`c == 1`** (`16/16`), plus the unsplit `long_term_all` union.
     - For `A` and `C` (no picks): one unsplit `long_term` group.
   - **`never_seen`**: visible and `age == -2` (never visible in `0 .. t0 - 1`).
   - Plus **`all_visible`** (all visible tiles).
3. **Pooling rule (`Spec v2 line 67`):**
   - Report every metric **pooled over the 5 starts** per `(category, horizon_band)` (primary), **and** per `(start, category, horizon_band)` (secondary). Flag any cell with **`< 1,000` tile instances** (`n < 1000`) in outputs so it is never used for conclusions.
4. **Probabilities & majority vote (`N = 16`, `Spec v2 lines 68–69`):**
   - Let $l_n$ be future $n$'s wall logit from the frozen judge (`n = 1..16`), $q_n = \sigma(l_n)$ its wall probability, and $k = \sum_{n=1}^{16} \mathbb{I}[l_n > 0] \in \{0, \dots, 16\}$ the number of futures read as wall.
   - **`p_vote = (k + 0.5) / (N + 1) = (k + 0.5) / 17`** (primary probability for Brier, log-likelihood, and 10-bin calibration error).
   - **`p_judge = (1 / N) * sum_{n=1..N} sigmoid(l_n)`** (reported alongside for Brier, log-likelihood, and calibration error).
   - **Majority reading (`yhat`):** wall (`1`) if `k > 8`; free (`0`) if `k < 8`; **at `k == 8`, wall if `mean_{n=1..16}(l_n) > 0`, else free**.
   - Deterministic `mode == "det"` (and deterministic readings `(a)` and `(b)` of `diff`): enter accuracy comparisons (`raw` and `balanced` accuracy from `l > 0`) without multi-future spread metrics (`Plan v2 line 106`).
5. **Scores per cell (`Spec v2 lines 70–71`):**
   - Majority-vote **raw accuracy** and **class-balanced accuracy** (from exact pooled `TP, TN, FP, FN`);
   - **Brier score**: `mean((p - y)^2)` (for `p_vote` primary, `p_judge` alongside);
   - **Log-likelihood**: `mean(y * ln(p) + (1 - y) * ln(1 - p))` (note: finite everywhere for `p_vote in [0.5/17, 16.5/17]`; clamp `p_judge` cleanly e.g. `1e-7` so `ln` cannot produce `-inf`);
   - **Calibration error & reliability table**: `10` equal-width bins over `[0, 1]` (`[0.0, 0.1), ..., [0.9, 1.0]`), recording per-bin `(count, mean_pred, empirical_wall_rate)` and weighted L1 ECE $\sum_{b=1}^{10} \frac{n_b}{n_{\text{cell}}} |\text{empirical\_wall\_rate}_b - \text{mean\_pred}_b|$;
   - **Vote entropy**: binary entropy $H_2(p_{\text{vote}}) = -p_{\text{vote}}\ln p_{\text{vote}} - (1 - p_{\text{vote}})\ln(1 - p_{\text{vote}})$ (or raw vote fraction `k/N` entropy with `0 ln 0 = 0` — record formula in `q1/README.md`);
   - **Disagreement with judge unsureness removed (BALD mutual information)**: $H_2(p_{\text{judge}}) - \frac{1}{N}\sum_{n=1}^{N} H_2(q_n)$;
   - **Confidently-wrong rate**:
     - **Primary (unconditional):** share of **all visible tiles in the cell** where **at least `15` of `16` futures are wrong** (`k <= 1` when `y == 1`, or `k >= 15` when `y == 0`);
     - **Secondary (conditional):** share wrong **among tiles in the cell where at least `15` of `16` futures agree** (`k >= 15` or `k <= 1`);
   - **Risk–coverage curve**: tiles ranked from lowest to highest disagreement, recording selective error ("risk") vs. coverage fraction.
   - **Three references (`Spec v2 line 71`):** compute the cell metrics against (i) **true layout** (`y = true_wall`), (ii) **judge on the real frame** (`y = (judge(real_frame, pose).wall_logit > 0)`), and (iii) **restricted to tiles where the judge reads the real frame correctly** (`(judge(real_frame, pose).wall_logit > 0) == true_wall`).
6. **Splits (`Spec v2 line 72`):**
   - `TUNE` (`100` validation episodes from `configs/mm_val_tune_verdict_split.json`): weight screen only.
   - `VERDICT` (`400` validation episodes from `configs/mm_val_tune_verdict_split.json`): all method/hypothesis decisions.
   - `TEST` (`1,000` `man["eval"]` episodes): reported only, never used to choose.

---

### 2. Required CPU Test Suite (`tests_q1/`, Milestone 4a)

Implement and run **all 12 tests** from `Spec v2 Section 5` on CPU (`/home/aarnav/attjep/.venv/bin/python -m pytest -v tests_q1`). Every single test must pass:
1. **Test 1 (EDM):** Preconditioning reproduces the input (`D(x, sigma, h) -> x`) as `sigma -> 0` (small `sigma`); effective loss weight `1 / c_out(sigma)^2` and stable `F`-residual target are finite over the full sampled range `[0.002, 20]`.
2. **Test 2 (Shapes & dtypes):** Forward + loss shapes and dtypes for all `6` variants (`A, E, C, Geom, D, Bh`) in both modes (`diff`, `det`), including `bf16` autocast and `C`'s `full_pass` / `rollout_step` path.
3. **Test 3 (Retrieval unchanged):** For fixed inputs (copied weights & generator), selected memory indices `sel` equal `pilot_mm.models.MMWorldModel`'s picks bit-for-bit for `E`, `Geom`, `D`, and `Bh` (hard phase); `real_upto` masking (`int` and 1-D `LongTensor`) is preserved.
4. **Test 4 (Gradient routing & encoder LR):**
   - `decoder` parameters receive **zero** gradient (`grad is None` or exact `0`) from `L_diff` (and `L_reg`);
   - `denoiser` (or `head`) and `predictor` parameters receive **zero** gradient from `L_rec`;
   - Target frame encoder output `z_next` receives **zero** gradient through **both** the noised input `x` and the target `(sg(z_next) - c_skip * x) / c_out` (verify by evaluating `L_diff` when `h` uses detached or separate inputs so any leak through `z_next` is isolated and asserted `== 0`);
   - **After executing one optimizer step** (including the step LR update loop!), encoder parameter groups' `lr` equals **`0.3 ×`** the non-encoder groups' `lr` in both `diff` and `det` modes.
5. **Test 5 (Futures):** Same `(traj_id, start, future)` seeds produce bit-identical futures (and identical results at `bs_traj = 1` vs `bs_traj = 2`, including for `E`); different future seeds produce distinct futures; one future's history buffer `H` never contains another future's generated codes; `Geom` and `D` picks are identical across all `16` futures.
6. **Test 6 (Categories):** On `5` TUNE trajectories at the pilot's starts `T0S = (500, 600, 700, 800, 900)`, total visible, `seen` (`in_window + long_term`), and `never_seen` tile counts match `pilot_mm.evaluate.freerun_eval` **exactly**.
7. **Test 7 (Metrics on synthetic inputs):** Perfectly calibrated, overconfident, and constant synthetic predictions produce their exact analytical Brier, log-likelihood, ECE, BALD disagreement (`0` when all futures output identical `q_n`, even if `q_n = 0.5`), majority tie-break at `k = 8`, and `>= 15/16` confidently-wrong rates; **zero `inf` or `nan` values at `k = 0` or `k = 16`**.
8. **Test 8 (No-label spy check):** Spy on `np.load` / `__getitem__` during training data loading and a training step across variants (`A, E, C, Geom, Bh, D`): assert neither `"vis"` nor `"layout"` (`"maze_layout"`) is ever read from any `.npz` file in training, and `oracle_train.npz` is opened **only** when `variant == "D"`.
9. **Test 9 (Zero edits to pilot code):** `git diff --stat origin/q1-uncertainty -- pilot/ pilot_mm/` (and against `HEAD`) is completely empty.
10. **Test 10 (50-step CPU smoke run):** `50`-step CPU training smoke run per mode (`diff` and `det`) on `2` trajectories (small synthetic or real slice): total loss, `L_rec`, and `L_diff` / `L_reg` are finite and falling, and `collapse_stats` (`z_std_per_dim`, `z_effective_rank`) are non-degenerate.
11. **Test 11 (`Bh` chunked backward):** In `Bh`'s soft phase (`k_train > 8`), parameter gradients across `encoder`, `predictor`, `denoiser`/`head`, and `decoder` with `chunks = 1` and `chunks = 2` match (within floating-point tolerance).
12. **Test 12 (Shared-memory diagnostic preserves `Bh` weights):** In `Bh` shared-memory mode, the attention `bias` applied across futures `1..16` equals future 1's learned non-zero `log_softmax` bias, **not** zeros.

---

### 3. Measurements & TUNE Category Recount (Milestone 4b — Before Freezing)

1. **Recount TUNE-100 category cells on CPU:**
   - Using `configs/mm_val_tune_verdict_split.json` (`100` TUNE episodes, labels in `data_mm/9x9/train_labels_part3.npz`), count visible-tile instances per `(start, horizon_band, category)` for `T0S_Q1 = (32, 75, 150, 500, 800)` and `HBINS = ((1, 10), (11, 25), (26, 50), (51, 100))` across `in_window` (`age 1–16`), `long_term` (`age > 16`), and `never_seen` (`age == -2`), and confirm **exact equality** with Carbon's Task C reference table:
     - `t0 = 32`: `h1–10: 5,800 / 1,820 / 2,518` | `h11–25: 1,252 / 7,548 / 7,231` | `h26–50: 0 / 14,364 / 12,823` | `h51–100: 0 / 34,452 / 19,560`
     - `t0 = 75`: `h1–10: 6,035 / 3,787 / 1,363` | `h11–25: 1,082 / 11,766 / 2,992` | `h26–50: 0 / 23,021 / 4,311` | `h51–100: 0 / 46,899 / 6,767`
     - `t0 = 150`: `h1–10: 6,532 / 3,856 / 82` | `h11–25: 1,264 / 13,364 / 340` | `h26–50: 0 / 25,809 / 731` | `h51–100: 0 / 52,602 / 1,739`
     - `t0 = 500`: `h1–10: 6,554 / 4,555 / 0` | `h11–25: 1,504 / 14,503 / 10` | `h26–50: 0 / 26,080 / 88` | `h51–100: 0 / 54,037 / 71`
     - `t0 = 800`: `h1–10: 6,291 / 5,079 / 0` | `h11–25: 1,182 / 15,311 / 0` | `h26–50: 0 / 27,483 / 0` | `h51–100: 0 / 53,397 / 0`
     - **Pooled `T0S_Q1`:** `h1–10: 31,212 / 19,097 / 3,963` | `h11–25: 6,284 / 62,492 / 10,573` | `h26–50: 0 / 116,757 / 17,953` | `h51–100: 0 / 241,387 / 28,137` (`21` of `60` per-start cells `< 1,000`).
2. **2-Trajectory GPU VRAM, Step/Batch Time, and Disk Benchmark:**
   - First check `df -h /mnt/c` (`>= 5 GB` free required) and `nvidia-smi` (confirm no other job is on the GPU).
   - Load **2 real trajectories** (duplicated/sampled with replacement to `batch_traj = 8` for training-step measurement so tensor shapes match actual `RECIPE` training!):
     - Measure **peak allocated & reserved GPU VRAM (`MiB`)** and **steady-state wall time (`ms/step`)** over ~5–10 timed steps (after warmup) for **every variant (`A, E, C, Geom, D, Bh`) × both modes (`diff, det`)**. For `Bh`, measure **both** soft phase (`step = 0`, `k_train = 985`, chunked backward) and hard phase (`k_train = None`, `k = 8`, `chunks = 1`).
     - Measure **peak GPU VRAM (`MiB`)** and **wall time (`s` per trajectory across the 5 `T0S_Q1` starts, `N = 16` futures, `horizon = 100`)** for evaluation of **every variant × both modes** at your chosen PC batch cap (`<= 160` concurrent futures), and project total wall time for TUNE (`100` trajs) and VERDICT (`400` trajs).
     - Measure **exact serialized checkpoint size (`MiB`)** (`ckpt_init.pt` model-only + `ckpt_final.pt` model+optimizer) and estimated **total disk per 10k screen run and per 50k full run** (including logs and evaluation JSON), and compare against `df -h /mnt/c`. Delete temporary benchmark `.pt` files in `/tmp` immediately after measuring their byte size so no stray checkpoints remain.
   - Record all measured tables and run commands in `q1/README.md`. If any variant/mode fails to fit in 8 GB VRAM (or projected disk leaves `< 5 GB` on `C:`), **do NOT shrink model/batch/futures silently** — record the measurement and report options at Step 5.

---

### 4. Scoring-Code Freeze (`q1/README.md`, Milestone 4c) & Hard Stop (Milestone 4d)

1. **Scoring-code freeze (BEFORE any stochastic result exists):**
   - Commit all `q1/` and `tests_q1/` files (ensuring all 12 tests still pass).
   - Record the **exact commit hash freezing `q1/sample.py` and `q1/eval_uncertainty.py`** in `q1/README.md` under a dedicated `## Scoring-Code Freeze` section, together with this binding rule:
     > *"Frozen before any stochastic training or evaluation result exists. Any later change to the scoring or sampling code (`q1/sample.py`, `q1/eval_uncertainty.py`) requires a written reason recorded here in `q1/README.md`, explicit user approval before running, and re-running every evaluation already completed."*
   - Commit that `q1/README.md` update on `q1-uncertainty`.
2. **HARD STOP & Push:**
   - Verify `git status` is clean in `/home/aarnav/attjep-q1` and untouched in `/home/aarnav/attjep` and `/home/aarnav/attjep-next`.
   - Push `q1-uncertainty` to GitHub (`git push origin q1-uncertainty`).
   - **STOP IMMEDIATELY. Do NOT start the weight screen or any 50k training run.**
3. **Report to the user in this exact 5-part format:**
   1. **CPU Test Results (`1–12`):** pass/fail summary and pytest runtime for all 12 spec tests.
   2. **Measured Numbers (2-Trajectory Benchmark & Disk):**
      - Training peak VRAM (`MiB`) and `ms/step` for all 6 variants × `{diff, det}` (incl. `Bh` soft chunked vs. hard);
      - Evaluation peak VRAM (`MiB`), `s/traj`, and projected TUNE-100 / VERDICT-400 wall times for all 6 variants × `{diff, det}`;
      - Measured checkpoint & per-run disk size (`MiB`), projected total Stage 1 PC disk (`GiB`), and current `C:` free space (`df -h /mnt/c`);
      - Confirmation that TUNE-100 category counts match Carbon's Task C table (`0` mismatches).
   3. **Scoring-Code Freeze Hash:** the frozen evaluation commit hash recorded in `q1/README.md` + the pushed `HEAD` commit hash on `origin/q1-uncertainty`.
   4. **Deviations or Open Questions:** every place where an ambiguity, resource limit, or question arose (zero silent choices).
   5. **Exact Files Changed:** `git diff --name-status fd13a31..HEAD` (confirming `0` changes outside `q1/` and `tests_q1/`).

<!-- ==================== PROMPT END ==================== -->

---

## Part II — Line-by-Line Coverage Check Against Spec v2 (`fd13a31`) & Questions for the User

### A. Line-by-Line Audit of Prompt Coverage vs. `plans/SPEC_stage1_mm_stochastic.md` (v2, lines 1–113)

| Spec v2 Lines | Spec Requirement | Covered in Prompt? | Prompt Location |
|---|---|---|---|
| `5–9` | Hard rules: zero edits to `pilot/`, `pilot_mm/`, `main`, `pilot-v1`; new code in `q1/` & `tests_q1/`; no training path reads `maze_layout`/`vis`/oracle (except `D` ceiling & eval); unspecified = stop-and-ask; `C:` `~15 GB` budget, `df -h /mnt/c`, `< 5 GB` stop, delete nothing | **YES (exact)** | §0.2, §0.3, §0.4, §0.5 |
| `15` | `q1/edm.py`: `c_skip, c_out, c_in, c_noise = ln(sigma)/4; sigma_data = 1`; `ln(sigma) ~ N(-0.4, 1.2^2)` clipped `[0.002, 20]`; sampler `sigma_max = 5, sigma_min = 0.002, rho = 7, 3 steps, S_churn = 0`, no offset noise; DIAMOND source recorded in `q1/README.md`; never `sigma_max = 80` | **YES (exact)** | §1.2 |
| `16` | `q1/denoiser.py`: `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` copied from `pilot.models.Denoiser`; `sinus(1000 * c_noise)`; `c_skip * x + c_out * F`; no `latent_norm` inside denoiser | **YES (exact)** | §1.3 |
| `17–23` | `q1/model.py` (`Q1WorldModel(variant, mode)` for `A, E, C, Geom, D, Bh` in `diff`/`det`), `MMEncoder`/`MMDecoder`/`build_predictor` unchanged, `C` `full_pass`/`rollout_step`, `LatentHead` twin, `q1/train.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, `q1/README.md` | **YES (exact)** | §1.1, §1.4–§1.8 |
| `27` | Pilot `RECIPE`: batch `8` trajs, `128` TF + `16 × 4` rollouts, AdamW `3e-4` (`0.9, 0.95`, `wd = 0.05`), warmup `1,000`, cosine to `10%`, `bf16`, grad clip `1`, `50k` steps, `Bh` soft-to-hard, `real_upto = s - 1`, pilot per-step seeds | **YES (exact)** | §1.6.1 |
| `30–34` | `L_rec` sum of TF + RO means on real target frames; `L_diff` with `x = sg(z_next) + sigma * eps` (`sg` in both input and target), `fp32` stable `F`-residual, TF + RO sum; `L_reg = MSE(LatentHead(h), sg(z_next))`; total `L_rec + w * L_diff/L_reg`, no pixel loss on predicted codes; encoder `lr_scale = 0.3` applied every step | **YES (exact)** | §1.6.2, §1.6.3 |
| `35–36` | `Q1TrajData` loading only `act, agent_pos, agent_dir` (`oracle` only for `D`, `geom` only for `Geom`); `Bh` chunked exact backward ported with `real_upto = s - 1` and rollout stop-grad | **YES (exact)** | §1.5, §1.6.5 |
| `39` | Rollouts feed back one-shot clean estimate (`diff`) or regression output (`det`) through `latent_norm` with gradient stopped between steps | **YES (exact)** | §1.6.4 |
| `41–49` | Pre-registered weight screen (`log` at `0` & `1k`, `A diff s0 10k`, `w in {0.001, 0.01, 0.1}`, reference `runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` re-measured on TUNE frames `501–1000`, `< 0.5×` spread/rank or `> 2 pp` real-`z` acc drop rejects, TUNE majority-vote balanced acc selection with `1 pp` tie-break to larger `w`, pixel MSE logged not used) | **YES (code built & tested; GPU execution gated at Stop 4d per user order)** | §0.6, §1.6.6 |
| `53–58` | `N = 16` separate futures with own history/context/picks, `real_upto = t0 - 1`, `3`-step Euler (`5`-step & deterministic readings `(a)` `x=0 @ sigma_max` and `(b)` `latent_norm(mean z)` side checks), `Bh`/`E` shared-memory diagnostic preserving `Bh` `(sel, selv, bias)`, `Bh` normal-mode evaluation, `<= 160` concurrent futures cap, batch-independent per-`(traj, start, future, step)` seeding, online metric summing | **YES (exact)** | §1.1, §1.7 |
| `62–73` | `T0S_Q1 = (32, 75, 150, 500, 800)` + secondary `(500..900)`, `horizon = 100`; `in_window` (`1–16`), `long_term` (`> 16`, split by `c in {0, (0,1), 1}` for pickers, unsplit for `A, C`), `never_seen`; pooled over starts primary + per-start secondary, `< 1,000` flagged; `p_vote = (k+0.5)/17` primary, `p_judge` alongside; tie-break at `k=8` via mean logit `> 0`; all metrics, 3 references, `100/400/1000` splits, 2-traj memory/time recorded in `q1/README.md` | **YES (exact)** | §1.8, §3 |
| `75–89` | All **12** CPU tests (`1–8, 11, 12, 9, 10` in spec order; numbered `1–12` in prompt) | **YES (all 12 exact)** | §2 |
| `90–95` | Section 6 PC run order (`Tests/counts/bench -> 3×10k screen -> 6×50k seed 0: A diff, Geom diff, A det, Geom det, Bh diff, Bh det -> rest on Arsh's GPUs`) | **Intentionally gated at Stop 4d** per user prompt instruction 4d (*"No GPU training (not even the weight screen) until the code is reviewed and the user approves"*); scripts are built ready for stage-2 approval | §0.6, §4.2 |
| `97–102` | Section 7 recorded deviations from JEDI and from the pilot | **YES** (to record in `q1/README.md`; explicitly double-checked below) | §1.2, §1.6.4 (Neon should also copy the 3 bullet summary of §7 into `q1/README.md`) |

**Uncovered spec points:** **None** (except that Section 6's actual GPU training runs are intentionally held behind the user's mandatory review stop `4d`, and Section 7's three summary bullets of deviations from JEDI/pilot can be pasted verbatim into `q1/README.md` alongside the DIAMOND noise table).

---

### B. Places Requiring Interpretation — Listed as Questions for the User (Not Resolved Unilaterally)

While auditing Spec v2 line-by-line against the codebase and DIAMOND's source code (`/home/aarnav/ext_repos/diamond_job/diamond/src/models/diffusion/`), five minor technical details surfaced where Spec v2's wording leaves a small ambiguity. Per instruction, Carbon has **not** resolved these silently; please confirm your choice on any you want locked before or right after Neon's build stop:

1. **Initial noise scale at `sigma_max = 5` in 3-step Euler (`Spec v2 lines 15, 54` — Karras EDM vs. DIAMOND bug):**
   - Standard Karras EDM (`Alg. 1`) and JEDI (`Alg. 1`, p. 21) draw initial Euler noise at $\sigma_0 = \sigma_{\max}$ as **`x = sigma_max * randn`** ($x \sim \mathcal{N}(0, \sigma_{\max}^2 \mathbf{I})$), so `c_in(5) * x = x / sqrt(26)` has variance `25/26 = 0.962`, matching training where `c_in(sigma) * (z + sigma * eps)` always has unit variance `1.0` entering `EDMDenoiser`.
   - However, DIAMOND's repository (`diamond/src/models/diffusion/diffusion_sampler.py:36`) has a quirk where line 36 writes `x = torch.randn(...)` *without* `* sigma_max` (giving `c_in(5) * x` variance `1/26 = 0.038`, `25×` smaller than training!).
   - **Question 1:** Confirm `q1/edm.py` should use standard Karras EDM **`x = sigma_max * torch.randn(...)`** (with Karras step grid `sigmas = [5.0, 0.2831, 0.002, 0.0]`, 3 denoiser calls for `3` steps)?
2. **`collapse_stats` sample count `n` when re-measuring the 10k reference on TUNE frames `501–1000` (`Spec v2 line 45`):**
   - `pilot_mm/train.py:40` defines `collapse_stats(z, n=2048, seed=0)` (subsampling `2,048` latent vectors by default, which `pilot_mm/lm_sweep.py:56` also used). TUNE frames `501–1000` contain `100 × 500 = 50,000` latent vectors, and SVD effective rank varies slightly with sample count `n`.
   - **Question 2:** Should the 10k weight-screen collapse check call `collapse_stats(z_tune_501_1000, n=2048, seed=0)` (pilot default) or use all `n = 50,000` vectors for both the reference and candidate runs?
3. **Scalar selection target in the 10k weight screen (`Spec v2 line 46` vs. `lines 62, 67`):**
   - Line 46 selects `w` by *"highest TUNE free-run balanced accuracy of the majority vote (N = 16, starts as in section 4); within 1 point, the larger w"*, while Section 4 defines two start sets (`T0S_Q1 = (32, 75, 150, 500, 800)` and pilot `(500..900)`), multiple categories, and three references (`true layout`, `judge on real frame`, `judge-correct subset`).
   - **Question 3:** Confirm the weight-screen selection metric is **majority-vote balanced accuracy against `true layout` over `all_visible` tiles, micro-pooled across `T0S_Q1 = (32, 75, 150, 500, 800)` and `h 1–100`**?
4. **Risk–coverage curve ranking signal & error definition (`Spec v2 line 70`):**
   - Line 70 defines both *"vote entropy"* and *"disagreement with judge unsureness removed (`H(p_judge) - mean H(q_n)`)"*, followed by *"risk–coverage curve ranked by disagreement"*.
   - **Question 4:** Should the primary risk–coverage curve rank tiles by **judge-corrected disagreement** (`H(p_judge) - mean H(q_n)`), and should "risk" be majority-vote **raw error** (`1 - raw_acc`), **balanced error** (`1 - bal_acc`), or should `q1/eval_uncertainty.py` store curves for both?
5. **Vote entropy argument (`Spec v2 line 70`):**
   - **Question 5:** Should *"vote entropy"* be computed on the smoothed vote probability $H_2(p_{\text{vote}})$ where $p_{\text{vote}} = (k + 0.5)/17$, or on the unsmoothed vote fraction $H_2(k / 16)$ (with $0 \ln 0 = 0$, so unanimous agreement $k \in \{0, 16\}$ gives exact `0.0` vote entropy)?
