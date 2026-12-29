# Stage 1 Build Prompt for Neon (`q1-uncertainty`), Decisions Made by Carbon, & Spec v2 Coverage Check

**Source of truth audited:** `origin/q1-uncertainty` @ `fd13a31` (`fd13a311a9d739f44041ab71c445c06e90e084c0`)  
- `plans/SPEC_stage1_mm_stochastic.md` (v2, 29 Dec 2026, final for building)  
- `plans/PLAN_Q1_uncertainty.md` (v2, 29 Dec 2026, final)  
- Pilot scoring review findings incorporated from `reports/carbon_pilot_scoring_review.md` (`d60f1e4`).  
- All 5 technical clarifications, the Test 3 / Test 5 `E`-seeding design, and the expanded scoring-code freeze scope are resolved and embedded directly in Part I so Neon needs no external chat context.

**Structure of this file:**
1. **Part I — Paste-Ready Build Prompt for Neon** (copy everything inside `PROMPT START` / `PROMPT END` into a fresh Neon conversation).
2. **Part II — Decisions Made by Carbon** (each decision, agreement/refinement vs. Claude's proposal, and primary-source/code evidence).
3. **Part III — Re-Run Line-by-Line Coverage Check Against Spec v2 (`fd13a31`)** (including newly added items).

---

## Part I — Paste-Ready Build Prompt for Neon

<!-- ==================== PROMPT START ==================== -->

You are in **BUILD mode (Neon)** in a fresh conversation, building **Stage 1: stochastic predictor and uncertainty measurement on Memory Maze** on branch `q1-uncertainty`.

### 0. Authoritative Spec, Workspace Isolation, and Hard Rules

1. **Read the authoritative files first** (after creating your worktree below):
   - `plans/SPEC_stage1_mm_stochastic.md` (Status: **v2, 29 Dec 2026, final for building**; `origin/q1-uncertainty` @ `fd13a31`)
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
   - **`data_mm/9x9` (`~90 GB`) is untracked** and will NOT exist in `/home/aarnav/attjep-q1`. Point to `/home/aarnav/attjep/data_mm/9x9` via environment variable `MM_DATA=/home/aarnav/attjep/data_mm/9x9` (supported by `pilot_mm/data.py:30`) AND/OR create a read-only symlink (`ln -s /home/aarnav/attjep/data_mm /home/aarnav/attjep-q1/data_mm`). **NEVER copy any dataset or checkpoint file.**
   - Untracked pilot checkpoints required for evaluation and the later weight screen live in `/home/aarnav/attjep/`:
     - Frozen pixel judge: `/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` (`47,000` steps)
     - 10k `λ = 0` `A` reference snapshot: `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` (if missing, stop and ask)
     - Frozen TUNE (`100`) / VERDICT (`400`) validation split JSON (tracked in `q1-uncertainty`): `configs/mm_val_tune_verdict_split.json`
   - **Reuse the existing pilot Python environment:** **`/home/aarnav/attjep/.venv/bin/python`** (`Python 3.12.3`, `torch 2.11.0+cu128`). Do **NOT** use `/home/aarnav/attjep/.venv_mm` (it lacks PyTorch), and **NEVER create a new venv** (`~7 GB` permanent VHDX growth).
   - **Pre-run disk check:** Before every run (including benchmarks), estimate its disk use (checkpoints, logs, evaluation outputs) and check free space on `C:` via `df -h /mnt/c`. If any run would leave **`< 5 GB` free on `C:`**, **STOP and ask**. Delete nothing without explicit user approval.
5. **No silent builder choices:**
   - Every choice not fixed in `plans/SPEC_stage1_mm_stochastic.md` v2 and this prompt is a **stop-and-ask**, never a builder's choice.
   - Do **NOT** make silent changes (such as freezing the encoder, shrinking training batch sizes, reducing `N = 16` futures, dropping starts, or widening grids) to fit memory, disk, or time: if a spec number does not fit, **stop and report options**.
   - Commit in small, logical steps with clear commit messages, and push **`q1-uncertainty` only** (`git push origin q1-uncertainty`).
6. **Hard Stop Boundary for This Session:**
   - Execute in exact order: **Step 1 (Build `q1/`) → Step 2 (All 12 CPU tests pass in `tests_q1/`) → Step 3 (2-trajectory GPU memory/time + disk benchmark & TUNE-100 category recount) → Step 4 (Scoring-code freeze commit hash recorded in `q1/README.md`) → Step 5 (STOP, push `q1-uncertainty`, and report)**.
   - **NO GPU training runs (not even the 10k weight screen)** may be launched until the code is reviewed and the user approves. (The short 2-trajectory step/batch timing & peak-VRAM measurement in Step 3 is the **only** GPU execution allowed before stopping, and must delete any temporary `/tmp` `.pt` test files immediately after measuring their byte size.)

---

### 1. Ordered Build Specification (`q1/`)

#### 1.1 Codebase Compatibility & Exact Seeding Rules (Without Editing `pilot/` or `pilot_mm/`)
- **Import-order invariant (`pilot_mm/models.py:16–18`):** Always import `pilot_mm.models` **before** `pilot.models` in every `q1/` module/script so `os.environ["PILOT_N_AGE"] = "25"` is set before `pilot.models` binds `N_AGE` (`25` log-age buckets rather than the grid's `16`).
- **`real_upto` tensor support (`pilot/models.py:224` on `q1-uncertainty`):** `WindowPredictor.real_upto` on `q1-uncertainty` accepts an `int` or 1-D `LongTensor [N]`, restricting retrieval candidates to `j <= min(t - W, real_upto)` (including for `retrieval == "oracle"` used by `D` and `Geom`). Always reset `pred.real_upto = None` in a `try ... finally` block.
- **How to satisfy BOTH Test 3 (unchanged pilot retrieval) AND Test 5 / Section 3 (`bs_traj`-independent seeding of `E`) with negligible overhead:**
  1. Leave `Q1WorldModel.predictor` (`pilot_mm.models.build_predictor`) completely unmodified. When `pred.features(H, A, P, t, OI, gen)` is called directly (as in training and in Test 3), `E` uses `gen` identically to `MMWorldModel`, matching pilot picks bit-for-bit.
  2. During multi-future evaluation in `q1/sample.py` (`R <= 160` concurrent `(traj_id, start, future)` rows at step `i`), derive a deterministic per-`(traj_id, start, future, step_i)` integer seed (e.g. via `np.random.SeedSequence([base_seed, int(traj_id), int(start), int(future), int(step_i)])`).
  3. Use that seed stream (with separate stream tags for sampler noise vs. `E` retrieval) to draw each row's Euler noise AND, when `variant == "E"`, fill `scores[r:r+1]` (`shape [1, 1, T]`, `dtype=torch.float32`, `device=H.device`) via `torch.rand((1, 1, T), generator=gen_r, device=H.device, out=scores[r:r+1])`, apply the exact candidate mask `cand = (j[None, None, :] <= (t - pred.W)[..., None]) & (j[None, None, :] <= ru)` (`masked_fill(~cand, -inf)`), take `vals, sel = scores.topk(pred.k, dim=-1)` across all `R` rows in one batched call (`sel = torch.where(torch.isfinite(vals), sel, -1)`), and pass `force_sel=sel` into one batched `pred.features(H, A, P, t, None, None, force_sel=sel)` call.
  4. *Why this is exact and fast:* For `E` (`retrieval == "random"`), `WindowPredictor.select` always assigns `bias = 0` on valid picks and `-inf` on `-1` picks, which matches `WindowPredictor.features(..., force_sel=sel)` bit-for-bit (even when `< k` candidates are valid, provided `cand` already masked `j <= real_upto` before `topk`), giving **`0.0` max difference** against row-by-row `pred.select(H[r:r+1], ..., gen=gen_r)` at **`~2.4 ms/step`** for `R = 160`! (**Never** use `force_sel` for `Bh`!)
- **Shared-memory diagnostic for `Bh` (`Spec v2 Section 3, line 56`):** Do **NOT** use `force_sel` for `Bh` (`pilot/models.py:301` zeroes `bias`, erasing `Bh`'s learned `log_softmax(logits) + log(k)` weights). Without editing `pilot/models.py`, write a clean helper in `q1/sample.py` (taking arbitrary `(sel, selv, bias)`) that computes future 1's (`future = 0` within each `(traj_id, start)` group of `N = 16` futures) `(sel, selv, bias)` via `pred.select(...)` and broadcasts each group's future-1 `(sel, selv, bias)` across that group's `N = 16` futures while running each future's own `H` and window `X` through `pred.blocks`, `pred.pads`, `pred.ln_f` (verified in Test 12 and Test 12b).
- **Exact micro-pooled confusion counts:** Accumulate integer `(TP, TN, FP, FN)` counts additively across batches, trajectories, and starts before computing raw accuracy, balanced accuracy `0.5 * (TP / (TP + FN) + TN / (TN + FP))`, calibration bins, and confidently-wrong rates — never macro-average balanced accuracy across batches or trajectories.

#### 1.2 `q1/edm.py` — EDM Preconditioning, Noise Distribution, Karras Schedule, Euler Sampler
*(Part of the Scoring-Code Freeze — see Step 4.)* Implement with these **exact fixed values** (`Spec v2 Section 1, line 15`):
- `sigma_data = 1.0` (as in JEDI):
  - `c_skip(sigma) = 1 / (sigma^2 + 1)`
  - `c_out(sigma) = sigma / sqrt(sigma^2 + 1)`
  - `c_in(sigma) = 1 / sqrt(sigma^2 + 1)`
  - `c_noise(sigma) = ln(sigma) / 4`
- **Training noise sampling:** `ln(sigma) ~ N(-0.4, 1.2^2)`, clipped to `[0.002, 20.0]`, **no offset noise** (`sigma_offset_noise = 0`).
- **Karras schedule & Euler sampler:**
  - `sigma_max = 5.0`, `sigma_min = 0.002`, `rho = 7`, `n_steps = 3` (`5` supported for the Section 3 side check), `S_churn = 0`, no offset noise.
  - Step grid (`n_steps` denoiser evaluations): `l = linspace(0, 1, n_steps)`, `sigmas = concat([(sigma_max^(1/rho) + l * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho, [0.0]])` (for `n_steps = 3`, `sigmas = [5.0, 0.2831..., 0.002, 0.0]`).
  - **Initial sampler state at `sigma_0 = sigma_max` (LOCKED DECISION):** **`x = sigma_max * randn`** ($x_0 \sim \mathcal{N}(0, \sigma_{\max}^2 \mathbf{I})$, per standard Karras EDM `Alg. 1 line 1, p. 4`, so `c_in(5.0) * x` has variance `25/26 = 0.962` matching training's unit-variance `c_in * (z + sigma * eps)`). Each Euler step (`sigma_i -> sigma_{i+1}`): `denoised = denoiser(x, sigma_i, h)`, `d = (x - denoised) / sigma_i`, `x = x + d * (sigma_{i+1} - sigma_i)` (computed in `float32`).
  - Do **NOT** use generic Karras EDM schedule defaults (`sigma_max = 80`), and do **NOT** copy DIAMOND's unscaled `x = torch.randn(...)` bug at `diamond/src/models/diffusion/diffusion_sampler.py:36` (which shrinks input variance `26×`). Record both facts in `q1/README.md`.

#### 1.3 `q1/denoiser.py` — `EDMDenoiser`
Implement `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` (`Spec v2 Section 1, line 16`):
- Residual MLP with adaptive LayerNorm conditioning on `(noise level, context h)`, copied from `pilot.models.Denoiser` into `q1/denoiser.py` (never edited in `pilot/models.py`), replacing the cosine schedule with EDM preconditioning.
- **Noise embedding:** `sinus(1000.0 * c_noise)` (scaling `c_noise = ln(sigma) / 4` by `1000` so `Denoiser.sinus`'s `10000^(-i/64)` frequencies are active).
- **Output:** `D(x, sigma, h) = c_skip * x + c_out * F(c_in * x, c_noise, h)`, the clean next-code estimate (return raw `F` as well or expose `forward_F` for the stable `float32` training loss).
- **`latent_norm` rule:** `latent_norm` is **NOT** applied inside `EDMDenoiser`; it is applied **only** to codes fed back into history or decoded.

#### 1.4 `q1/model.py` — `Q1WorldModel(variant, mode)`
Implement `Q1WorldModel(variant, mode, W=16, k=8)` (`Spec v2 Section 1, lines 17, 23`):
- Variants: `A` (no memory), `E` (random; evaluated real-only as `E-real`), `C` (full attention), `Geom` (position-based; default base for the method), `D` (oracle; ceiling), `Bh` (content-only; sub-question).
- Modes: `"diff"` (`EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` on context `h` from `predictor.features`, or `full_pass` / `rollout_step` for `C`) and `"det"` (the pilot's `LatentHead(192, 256)` regression on `h`).
- Same `MMEncoder`, `MMDecoder`, and `build_predictor(variant, W, k)` as `pilot_mm.models.MMWorldModel`.

#### 1.5 `q1/dataset.py` — `Q1TrajData`
Implement `Q1TrajData` (`Spec v2 Section 2, line 35`):
- Do **NOT** use `pilot_mm.dataset.TrajData` for training (it loads `"vis"` unconditionally for all variants and returns `Geom`'s picks under `"oracle"` at `pilot_mm/dataset.py:131–154`).
- `Q1TrajData` loads training labels with keys **`("act", "agent_pos", "agent_dir")` only** (`never` reading `"vis"` or `"layout"`), opens `oracle_train.npz` **only** when `variant == "D"`, and opens `geom_train.npz` **only** when `variant == "Geom"` (verified by a spy in Test 8).

#### 1.6 `q1/train.py` & `q1/screen.py` — Training Recipe, Decoupled Losses, `0.3×` Encoder LR, `Bh` Chunked Backward, and Pre-Registered Weight Screen
1. **Recipe (`q1/train.py`, exact match to pilot `RECIPE`, `Spec v2 line 27`):**
   - `batch_traj = 8` whole `1,001`-frame trajectories, `tf_targets = 128` teacher-forced targets and `rollout_starts = 16` four-step rollouts (`rollout_len = 4`) per trajectory.
   - `AdamW` base `lr = 3e-4`, `betas = (0.9, 0.95)`, `weight_decay = 0.05` (`0.0` on `< 2`-D tensors), `warmup = 1,000`, cosine decay to `10%` (`min_lr_frac = 0.1`), `bf16` autocast, `grad_clip = 1.0`, `50,000` steps (`W = 16`, `k = 8`).
   - `Bh` soft-to-hard schedule (`pilot.train.bh_k`, `soft_end = 0.2`, `hard_from = 0.5`).
   - Rollout retrieval restricted to real frames before each rollout start: `real_upto = s - 1` (`1-D LongTensor` over the `B * 16` rollout rows during the rollout pass; reset to `None` otherwise).
   - Pilot's exact per-step resumable seeds: `ds.batch_indices(seed, step, n, b)` (`[seed, step, 7]`) and `np.random.default_rng([seed, step, 11])` for `t` and `s`.
2. **Losses (`z = encoder(img)`, `LayerNorm` without affine, `Spec v2 lines 30–33`):**
   - **`L_rec`**: `image_mse(decoder(z), frame)` on the **real frames at the target positions**, as the **sum of two means**: teacher-forced targets (`t + 1`) plus rollout targets (`s + i + 1`), matching the pilot's `loss_tf + loss_ro`. Trains **encoder and decoder only**.
   - **`L_diff` (`mode == "diff"`)**: `x = sg(z_next) + sigma * eps` (**`z_next = z_next.detach()` detached in BOTH the noised input `x` and the regression target!**); loss = `mean(||F(c_in * x, c_noise, h).float() - ((sg(z_next) - c_skip * x) / c_out).float()||^2)` in **`float32`**. Sum of the teacher-forced mean and the rollout mean. Trains **predictor and denoiser**, and **encoder through context `h` only**.
   - **`L_reg` (`mode == "det"`)**: `MSE(LatentHead(h).float(), sg(z_next).float())` in `float32`, sum of the teacher-forced mean and the rollout mean at the same positions.
   - **Total loss:** `L_rec + w * L_diff` (or `L_rec + w * L_reg`). **No pixel loss on predicted codes.**
   - Log unweighted `L_rec` and `L_diff` (or `L_reg`) — explicitly guaranteeing step `0` and step `1,000` are logged (`Spec v2 line 42`) — plus sample pixel MSE (logged for monitoring only, never used to choose `w`).
3. **Encoder learning rate = `0.3 × base` in BOTH modes (`Spec v2 line 34`):**
   - Every optimizer parameter group carries `"lr_scale"`: **`0.3`** on encoder parameter groups (decay and no_decay), **`1.0`** on all other parameter groups (predictor, denoiser/head, decoder).
   - Every step sets `g["lr"] = g["lr_scale"] * lr_at(step, args.steps, R)` (never overwrite without `"lr_scale"` as `pilot_mm/train.py:227–228` did; checked after an optimizer step in Test 4).
4. **Rollout feedback with stop-grad (`Spec v2 line 39`):**
   - At each of the `L = 4` rollout steps, feed back the denoiser's one-shot clean estimate from that training pass (`c_skip * x + c_out * F` in `diff` mode) or the regression output (`LatentHead(h)` in `det` mode), **detached (`.detach()`) and passed through `latent_norm`**, into `Hr[rr, s + i + 1]` (window predictors) or `pred.rollout_step(state, z_feed, ...)` (`C`). Gradient is stopped between rollout steps.
5. **`Bh` chunked exact backward on 8 GB (`Spec v2 line 36`):**
   - Port `loss_backward_exact` (and OOM chunk-doubling logic) into `q1/train.py` for `L_rec + w * L_diff` / `L_rec + w * L_reg`, with `real_upto = s - 1` on rollout chunks and rollout stop-grad. Verify exact gradient equivalence between `chunks = 1` and `chunks = 2` in Test 11.
6. **`q1/screen.py` — Pre-Registered Weight-Screen Evaluator & Decision Logic (`Spec v2 lines 41–49`):**
   *(Part of the Scoring-Code Freeze — see Step 4. Build and unit-test on CPU; DO NOT run 10k GPU training in this session.)*
   - Screen runs (executed only after user approves post-stop): Variant `A`, `mode="diff"`, `seed=0`, `10,000` steps, `w in {0.001, 0.01, 0.1}`.
   - Reference snapshot: `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` (if missing: stop and ask).
   - **Reference & candidate collapse/reconstruction checks on TUNE (`100` episodes in canonical `configs/mm_val_tune_verdict_split.json["tune"]` order), frames `501–1000` (`slice 501:1001`, `50,000` frames):**
     - **LOCKED DECISION:** Compute the decision statistics with **`collapse_stats(z_tune_501_1000, n=2048, seed=0)`** (pilot default, matching the count for which the `0.5×` thresholds were set) for the reference and every candidate; **also log** `collapse_stats(z_tune_501_1000, n=50000, seed=0)` (all `50,000` codes) alongside for diagnostics, not used for decisions.
     - Compute judge wall/free accuracy on frames decoded from real codes (`decoder(z_tune_501_1000)`) on TUNE frames `501–1000`.
     - Reject `w` if `spread_2048 < 0.5 * ref_spread_2048`, OR `eff_rank_2048 < 0.5 * ref_eff_rank_2048`, OR `realz_judge_acc < ref_realz_judge_acc - 0.02` (`> 2` percentage points below reference).
   - **Selection among passing `w` (LOCKED DECISION):**
     - Highest **TUNE majority-vote class-balanced accuracy against `true layout`, over `all_visible` tiles, micro-pooled across `T0S_Q1 = (32, 75, 150, 500, 800)` and `h 1–100`** (`N = 16` futures, `3` Euler steps); within `1` percentage point (`0.01`), select the **larger `w`**.
     - Chosen `w` is used for every variant, both modes, every seed. If no `w` passes: stop and report; never widen the grid.

#### 1.7 `q1/sample.py` — Parallel `N = 16` Imagination & Side Checks (`Spec v2 Section 3, lines 53–58`)
*(Part of the Scoring-Code Freeze — see Step 4.)*
- **`N = 16` separate imagined futures per start:**
  - Each future keeps its **own history** (`H` slot `s = t0 + i`), computes its **own context `h`**, and for history-reading pickers (`Bh`, `E`) fetches its **own memories**.
  - Main mode: retrieval candidates restricted to **real frames before the start only** (`real_upto = t0 - 1`, `geom_freerun(..., real_only=True)`, `oracle_freerun`).
  - `Bh` also supports the pilot's **"normal" mode** (`real_upto = None`, imagined frames allowed as memory candidates, `Spec v2 line 57`), while real-only remains primary.
- **Per imagined step (`diff` mode):**
  - `3` Euler steps (`n_steps = 3`) from `x = sigma_max * randn` (`sigma_max = 5.0`, `sigma_min = 0.002`, `rho = 7`, `S_churn = 0`), independent noise per future seeded per `(traj_id, start, future, step_i)`.
  - Output goes through `latent_norm`, is decoded (`clamp(0, 1)`) for `judge(frame, true_pose_at_s)`, and the `latent_norm`-ed code is written to that future's history at `s = t0 + i`.
- **Side checks (`Spec v2 line 55`, supported via flags/modes, reported alongside, never used to choose):**
  - `5` Euler steps (`n_steps = 5`);
  - Deterministic reading `(a)` ("average guess" rollout): one denoiser call at `sigma_max = 5.0` with `x = 0` at each step, `latent_norm`-ed and fed back (explicitly labelled in JSON/README as `x = 0` out-of-training-distribution);
  - Deterministic reading `(b)` (mean-code reading): at each step of the `N = 16` rollout, `latent_norm(mean_{n=1..16} z_s^{(n)})`, decoded and judged (**not** fed back).
- **Shared-memory diagnostic for `Bh` and `E` (`Spec v2 line 56`):**
  - All `16` futures keep their own histories and noise, **but** at each step all `16` futures share future 1's (`n = 0`) `(sel, selv, bias)` (preserving `Bh`'s learned `bias`, never zeroing it with `force_sel`).
- **PC memory batching & streaming (`Spec v2 line 58`):**
  - At most **`160` concurrent futures** on the 8 GB PC (e.g. `<= 10` trajectories `× 1` start `× 16` futures; use `<= 80–160` for `C` as measured to fit 8 GB cleanly).
  - Seed random numbers (Euler noise and `E`'s picks via §1.1) per `(traj_id, start, future, step_i)` so outputs are bit-identical across batch sizes.
  - Sum metrics **on the fly**; never write generated frames or latent histories to disk.

#### 1.8 `q1/eval_uncertainty.py` — Categories, Smoothing, Calibration, Disagreement, and Risk–Coverage (`Spec v2 Section 4, lines 62–73`)
*(Part of the Scoring-Code Freeze — see Step 4.)*
1. **Starts & horizon:**
   - Primary: `T0S_Q1 = (32, 75, 150, 500, 800)`, `HORIZON = 100`, `HBINS = ((1, 10), (11, 25), (26, 50), (51, 100), (1, 100))`.
   - Secondary (reported separately for comparison with the pilot): `T0S_PILOT = (500, 600, 700, 800, 900)`, `HORIZON = 100`.
2. **Per-visible-tile categories (`seen_age_freerun` from `pilot_mm.oracle`):**
   - **`in_window`**: visible (`vis[s] == True`) and `1 <= age <= 16`.
   - **`long_term`**: visible and `age > 16`:
     - For pickers with explicit selections (`E`, `Geom`, `D`, `Bh`): split by coverage share `c` = fraction of the `N = 16` futures whose fetched **real memories (`j < t0`)** show the tile (`vis[j, tile] == True`): **`c == 0`**, **`0 < c < 1`**, **`c == 1`**, plus unsplit `long_term_all`.
     - For `A` and `C` (no picks): one unsplit `long_term` group.
   - **`never_seen`**: visible and `age == -2` (never visible in `0 .. t0 - 1`).
   - Plus **`all_visible`** (all visible tiles).
3. **Pooling rule (`Spec v2 line 67`):**
   - Report every metric **pooled over the 5 starts** per `(category, horizon_band)` (primary), **and** per `(start, category, horizon_band)` (secondary). Mark any cell with **`< 1,000` tile instances** (`under_1000: true`) so it is never used for conclusions.
4. **Probabilities & majority vote (`N = 16`, `Spec v2 lines 68–69`):**
   - Let $l_n$ be future $n$'s wall logit from the frozen judge (`n = 1..16`), $q_n = \sigma(l_n)$ its wall probability, and $k = \sum_{n=1}^{16} \mathbb{I}[l_n > 0] \in \{0, \dots, 16\}$.
   - **`p_vote = (k + 0.5) / 17`** (primary probability for Brier, log-likelihood, and 10-bin calibration error).
   - **`p_judge = (1 / 16) * sum_{n=1..16} q_n`** (reported alongside for Brier, log-likelihood, and 10-bin calibration error).
   - **Majority reading (`yhat`):** wall (`1`) if `k > 8`; free (`0`) if `k < 8`; **at `k == 8`, wall if `mean_{n=1..16}(l_n) > 0`, else free**.
   - Deterministic `mode == "det"` (and deterministic readings `(a)` and `(b)` of `diff`): report raw and balanced accuracy only (`Plan v2 line 106`).
5. **Scores per cell (`Spec v2 lines 70–71`, all entropies/log-likelihoods in natural-log `nats`):**
   - Majority-vote **raw accuracy** and **class-balanced accuracy** (from exact micro-pooled `TP, TN, FP, FN`);
   - **Brier score**: `mean((p - y)^2)` (`p_vote` primary, `p_judge` alongside);
   - **Log-likelihood**: `mean(y * ln(p) + (1 - y) * ln(1 - p))` (`p_vote` primary; clamp `p_judge` to `[1e-7, 1 - 1e-7]` for its secondary reading);
   - **Calibration error & reliability table**: `10` equal-width bins over `[0, 1]` (`[0.0, 0.1), ..., [0.9, 1.0]`, right endpoint `1.0` included in bin 10), recording `(count, mean_pred, empirical_wall_rate)` per bin and weighted L1 ECE $\sum_{b=1}^{10} \frac{n_b}{n_{\text{cell}}} |\text{empirical\_wall\_rate}_b - \text{mean\_pred}_b|$;
   - **Vote entropy (LOCKED DECISION):** binary entropy on the **raw vote fraction `r = k / 16`** with **`0 * ln(0) = 0`**: $H_2(k / 16) = -r\ln r - (1 - r)\ln(1 - r)$ (`0.0` at unanimous `k in {0, 16}`, `ln 2` at `k = 8`; the `(k + 0.5) / 17` smoothing is strictly for Brier, log-likelihood, and ECE);
   - **Disagreement with judge unsureness removed (BALD):** $\max\!\big(0,\; H_2(p_{\text{judge}}) - \frac{1}{16}\sum_{n=1}^{16} H_2(q_n)\big)$ (clamped at `0.0` against tiny negative `fp32` roundoff);
   - **Confidently-wrong rate**:
     - **Primary (unconditional):** share of **all visible tiles in the cell** where **at least `15` of `16` futures are wrong** (`k <= 1` when `y == 1`, or `k >= 15` when `y == 0`);
     - **Secondary (conditional):** share wrong **among tiles in the cell where at least `15` of `16` futures agree** (`k >= 15` or `k <= 1`);
   - **Risk–coverage curves (LOCKED DECISION):**
     - **Primary ranking:** tiles ranked from lowest to highest **judge-corrected disagreement (BALD)**; **also store** the curve ranked by **vote entropy** (`H_2(k / 16)`).
     - **Risk metric:** **raw error (`1 - raw_acc`) primary**; **balanced error (`1 - bal_acc`) also stored** at each coverage level (`NaN` if a low-coverage prefix contains zero true walls or zero true free tiles), plus AURC. Use proportional tie-splitting whenever uncertainty scores tie at a coverage threshold (essential for discrete 9-level `vote_entropy`, ensuring order-independence).
   - **Three references (`Spec v2 line 71`):** (i) **true layout** (`y = true_wall`), (ii) **judge on the real frame** (`y = (judge(real_frame, pose).wall_logit > 0)`), and (iii) **tiles the judge reads correctly on the real frame** (`(judge(real_frame, pose).wall_logit > 0) == true_wall`).
6. **Splits (`Spec v2 line 72`):** `TUNE` (`100` episodes, weight screen only), `VERDICT` (`400` episodes, all decisions), `TEST` (`1,000` `man["eval"]` episodes, reported only, never used to choose).

#### 1.9 `q1/README.md` — Mandatory Recorded Values, Deviations, Benchmarks, and Freeze Hash
Record in `q1/README.md`:
1. The exact DIAMOND/JEDI EDM values (`Spec v2 line 15`) and the **explicit difference from DIAMOND's sampler code** (`x = sigma_max * randn` per Karras EDM Alg. 1 line 1, rather than DIAMOND `diffusion_sampler.py:36`'s unscaled `x = randn`).
2. All recorded deviations from JEDI and from the pilot (`Spec v2 Section 7, lines 99–101`):
   - *From JEDI:* 256-number vector code with parameter-free `LayerNorm` instead of a `16×8×8` tensor with `tanh` clamp; MLP denoiser on the predictor's context instead of a small conv U-Net on 4 stacked frames; a decoder trained on real frames; no reward or termination heads.
   - *From the pilot:* no pixel loss on predicted codes; a latent target; gradient stopped between rollout steps; encoder learning rate `0.3×` in both modes.
   - *Noise schedule source:* values come from DIAMOND (`diamond/config/trainer.yaml`), which JEDI's implementation inherits (JEDI App. B, p. 22).
3. Exact CLI run commands, measured 2-trajectory GPU memory/time and disk tables (Step 3), and the **Scoring-Code Freeze** commit hash & file SHA-256s (Step 4).

---

### 2. Required CPU Test Suite (`tests_q1/`, Milestone 4a)

Implement and run **all 12 tests** from `Spec v2 Section 5` on CPU (`/home/aarnav/attjep/.venv/bin/python -m pytest -v tests_q1`). Every single test must pass:
1. **Test 1 (EDM):** Preconditioning reproduces the input (`D(x, sigma, h) -> x`) at small `sigma`; loss weight and stable `F`-residual target are finite over `[0.002, 20]`; Karras `3`-step schedule starts at `sigma_max = 5.0`, ends at `0.0`, and initializes `x` with variance `sigma_max^2 = 25.0`.
2. **Test 2 (Shapes & dtypes):** Forward + loss shapes and dtypes for all `6` variants (`A, E, C, Geom, D, Bh`) in both modes (`diff`, `det`), including `bf16` autocast and `C`'s `full_pass` / `rollout_step` path.
3. **Test 3 (Retrieval unchanged):** For fixed inputs and generator, `Q1WorldModel.predictor` picks equal `pilot_mm.models.MMWorldModel`'s picks bit-for-bit for `E`, `Geom`, `D`, and `Bh` (hard phase); `real_upto` masking (`int` and 1-D `LongTensor`) is preserved.
4. **Test 4 (Gradient routing & encoder LR):**
   - `decoder` gets **zero** gradient from `L_diff` (and `L_reg`);
   - `denoiser` (or `head`) and `predictor` get **zero** gradient from `L_rec`;
   - Target code `z_next` gets **zero** gradient through **both** the noised input `x` and the target `(sg(z_next) - c_skip * x) / c_out`;
   - **After one optimizer step** (running the step LR update loop), encoder parameter groups' `lr` equals **`0.3 ×`** the other groups' `lr` in both `diff` and `det` modes.
5. **Test 5 (Futures & batch-size invariance):** Same `(traj_id, start, future)` seeds give bit-identical futures and picks at **`bs_traj = 1` vs `bs_traj = 2` (explicitly tested on `E` and `Bh`, plus verifying `E`'s batched `force_sel` helper matches row-by-row `pred.select` with per-row generators bit-for-bit, including when valid candidates `< k`)**; different future seeds give different futures; one future's history never contains another's codes; `Geom` and `D` picks are identical across all `16` futures.
6. **Test 6 (Categories):** On `5` TUNE trajectories at the pilot's starts `(500, 600, 700, 800, 900)`, visible, seen (`in_window + long_term`), and never-seen tile counts match `pilot_mm.evaluate.freerun_eval` **exactly**.
7. **Test 7 (Metrics on synthetic inputs):** Perfectly calibrated, overconfident, and constant synthetic inputs produce exact analytical Brier, log-likelihood, 10-bin ECE, `vote_entropy` (`0.0` at `k in {0, 16}`, `ln 2` at `k = 8`), BALD disagreement (`0.0` when all futures share `q_n = 0.5`), `k = 8` tie-break, `>= 15/16` confidently-wrong rates, and order-independent risk–coverage curves under ties; **no `inf` or `nan` at `k = 0` or `k = 16`** (and unit-test `q1/screen.py`'s `decide_weight_screen` pass/reject/1-pp-larger-`w` tie-break rules on synthetic candidates).
8. **Test 8 (No-label spy check):** During training data loading and a training step across variants (`A, E, C, Geom, Bh, D`), spy on `.npz` loads/key accesses: assert neither `"vis"` nor `"layout"` (`"maze_layout"`) is ever read, and `oracle_train.npz` is opened **only** for `D` (`geom_train.npz` **only** for `Geom`).
9. **Test 9 (Zero edits to pilot code):** `git diff --stat origin/q1-uncertainty -- pilot/ pilot_mm/` (and working tree) is completely empty.
10. **Test 10 (50-step CPU smoke run):** `50`-step CPU training smoke run per mode (`diff`, `det`) on `2` trajectories: losses finite and falling, `collapse_stats` non-degenerate.
11. **Test 11 (`Bh` chunked backward):** In `Bh` soft phase (`k_train > 8`), all parameter gradients with `chunks = 1` and `chunks = 2` match within floating-point tolerance.
12. **Test 12 & Test 12b (Shared-memory diagnostic preserves `Bh` weights & exact helper parity):**
    - **Test 12:** In `Bh` shared-memory mode (tested with `>= 2` `(traj, start)` groups × `16` futures), the attention `bias` shared across futures `1..16` of each group equals that group's future-1 non-zero learned `bias` (never zeros, and never broadcast across distinct trajectories).
    - **Test 12b:** With sharing switched off (each future passes its own `(sel, selv, bias)` from `pred.select` into the shared-memory helper), the helper's output `h` equals `pred.features(H, A, P, t, ...)` **bit-for-bit** (`torch.equal`) in `eval()` mode for **both `Bh` and `E`**, including early steps with **fewer than `k` valid candidates** (`-1` padding + `null` token) and with **`real_upto` set** (`int` and 1-D `LongTensor`).

---

### 3. Measurements & TUNE Category Recount (Milestone 4b — Before Freezing)

1. **Recount TUNE-100 category cells on CPU:**
   - On the `100` TUNE episodes (`configs/mm_val_tune_verdict_split.json`, labels in `data_mm/9x9/train_labels_part3.npz`), count visible-tile instances per `(start, horizon_band, category)` for `T0S_Q1 = (32, 75, 150, 500, 800)` and `HBINS = ((1, 10), (11, 25), (26, 50), (51, 100))` (`in_window` `1–16` / `long_term` `> 16` / `never_seen` `-2`) and assert **exact equality** with Carbon's Task C table:
     - `t0 = 32`: `h1–10: 5,800 / 1,820 / 2,518` | `h11–25: 1,252 / 7,548 / 7,231` | `h26–50: 0 / 14,364 / 12,823` | `h51–100: 0 / 34,452 / 19,560`
     - `t0 = 75`: `h1–10: 6,035 / 3,787 / 1,363` | `h11–25: 1,082 / 11,766 / 2,992` | `h26–50: 0 / 23,021 / 4,311` | `h51–100: 0 / 46,899 / 6,767`
     - `t0 = 150`: `h1–10: 6,532 / 3,856 / 82` | `h11–25: 1,264 / 13,364 / 340` | `h26–50: 0 / 25,809 / 731` | `h51–100: 0 / 52,602 / 1,739`
     - `t0 = 500`: `h1–10: 6,554 / 4,555 / 0` | `h11–25: 1,504 / 14,503 / 10` | `h26–50: 0 / 26,080 / 88` | `h51–100: 0 / 54,037 / 71`
     - `t0 = 800`: `h1–10: 6,291 / 5,079 / 0` | `h11–25: 1,182 / 15,311 / 0` | `h26–50: 0 / 27,483 / 0` | `h51–100: 0 / 53,397 / 0`
     - **Pooled `T0S_Q1`:** `h1–10: 31,212 / 19,097 / 3,963` | `h11–25: 6,284 / 62,492 / 10,573` | `h26–50: 0 / 116,757 / 17,953` | `h51–100: 0 / 241,387 / 28,137` (`21` of `60` per-start cells `< 1,000`).
2. **2-Trajectory GPU VRAM, Step/Batch Time, and Disk Benchmark:**
   - First check `df -h /mnt/c` (`>= 5 GB` free required) and `nvidia-smi` (confirm GPU is idle).
   - Load **2 real trajectories** (duplicated/sampled with replacement to `batch_traj = 8` for training-step measurement so tensor shapes match real `RECIPE` training!):
     - Measure **peak allocated & reserved GPU VRAM (`MiB`)** and **steady-state wall time (`ms/step`)** for **every variant (`A, E, C, Geom, D, Bh`) × both modes (`diff, det`)** (for `Bh`, measure **both** soft phase `k_train = 985` chunked and hard phase `k = 8` unchunked).
     - Measure **peak GPU VRAM (`MiB`)** and **wall time (`s/traj` across `T0S_Q1`, `N = 16` futures, `horizon = 100`)** for evaluation of **every variant × both modes** at your `<= 160` futures cap, and project TUNE-100 and VERDICT-400 wall times.
     - Measure **exact serialized checkpoint size (`MiB`)** (`ckpt_init.pt` + `ckpt_final.pt`) in `/tmp`, estimate **disk per 10k screen run and per 50k full run**, compare against `df -h /mnt/c`, and immediately remove temporary `/tmp` `.pt` files.
   - Write all measured tables into `q1/README.md`. If anything fails to fit 8 GB VRAM or `< 5 GB` `C:` margin, **do NOT shrink settings silently** — record and report options at Step 5.

---

### 4. Scoring-Code Freeze (`q1/README.md`, Milestone 4c) & Hard Stop (Milestone 4d)

1. **Scoring-code freeze (MANDATORY SCOPE: `q1/edm.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, AND `q1/screen.py`):**
   - Commit all `q1/` and `tests_q1/` files (confirming all 12 CPU tests pass).
   - Record the **exact commit hash** (and per-file `sha256` checksums) freezing **`q1/edm.py` (the sampler & schedule), `q1/sample.py` (multi-future imagination), `q1/eval_uncertainty.py` (tile categories & metrics), and `q1/screen.py` (the pre-registered weight-screen evaluator & decision code)** in `q1/README.md` under `## Scoring-Code Freeze`, BEFORE any stochastic result exists, with this binding rule:
     > *"Frozen before any stochastic training or evaluation result exists. Covers `q1/edm.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, and `q1/screen.py`. Any later change to any of these files requires a written reason recorded in `q1/README.md`, explicit user approval before running, and re-running every evaluation or screen decision already completed."*
   - Commit `q1/README.md` on `q1-uncertainty`.
2. **HARD STOP & Push:**
   - Verify `git status` is clean in `/home/aarnav/attjep-q1` and untouched in `/home/aarnav/attjep` and `/home/aarnav/attjep-next`.
   - Push `q1-uncertainty` (`git push origin q1-uncertainty`).
   - **STOP IMMEDIATELY. Do NOT start the 10k weight screen or any 50k training run.**
3. **Report to the user in this exact 5-part format:**
   1. **CPU Test Results (`1–12`):** pass/fail summary and pytest runtime for all 12 spec tests.
   2. **Measured Numbers (2-Trajectory Benchmark & Disk):** training & eval peak VRAM (`MiB`) and step/traj times across all 6 variants × `{diff, det}` (incl. `Bh` soft vs. hard), projected TUNE-100 / VERDICT-400 eval times, checkpoint & per-run disk (`MiB`), projected Stage 1 disk (`GiB`) vs. `df -h /mnt/c`, and TUNE-100 category-count match (`0` mismatches).
   3. **Scoring-Code Freeze Hash:** frozen commit hash + SHA-256s of `q1/edm.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, and `q1/screen.py`, plus pushed `HEAD` hash on `origin/q1-uncertainty`.
   4. **Deviations or Open Questions:** any resource limit or unexpected issue encountered (zero silent choices).
   5. **Exact Files Changed:** `git diff --name-status fd13a31..HEAD` (confirming `0` edits outside `q1/` and `tests_q1/`).

<!-- ==================== PROMPT END ==================== -->

---

## Part II — Decisions Made by Carbon

Each item was assessed independently against primary papers, DIAMOND's source tree (`/home/aarnav/ext_repos/diamond_job/`), the pilot codebase (`/home/aarnav/attjep/`), and CPU experiments in `/tmp/carbon/`:

1. **Initial Euler sampler noise (`x = sigma_max * randn`, recorded vs. DIAMOND in `q1/README.md`):** **AGREE with Claude's decision** *(with a citation correction)*.  
   - *Evidence:* During training (`SPEC_stage1_mm_stochastic.md:31`; DIAMOND `src/models/diffusion/denoiser.py:64, 68, 76`; JEDI `arXiv:2605.13013` Eq. 7–8, p. 4), `EDMDenoiser` receives `c_in(sigma) * (sg(z_next) + sigma * eps)` whose per-dimension variance is $(1 + \sigma^2)/(\sigma^2 + 1) = 1.0$ for all $\sigma$. Karras et al. EDM (`arXiv:2206.00364`, Alg. 1 line 1, p. 4) initializes reverse Euler sampling at $t_0 = \sigma_{\max}$ via $x_0 \sim \mathcal{N}(0, \sigma_{\max}^2 \mathbf{I})$ (`x = sigma_max * randn`), giving `c_in(5.0) * x` variance $25 / 26 = 0.9615$ (`norm ≈ 15.69` in $\mathbb{R}^{256}$ vs. training's `16.0`). *(Citation refinement: JEDI Alg. 1 line 59, p. 21 writes only "simulating reverse diffusion process with $D_\theta$" and delegates EDM mechanics to Karras et al. `[42]` at Eq. 7, p. 4 — it does not print the sampler loop.)* By contrast, DIAMOND `src/models/diffusion/diffusion_sampler.py:36` writes unscaled `x = torch.randn(...)`, which shrinks `c_in(5.0) * x` to variance $1/26 = 0.0385$ (`26×` smaller than training) and lets `self.inp.bias` (`pilot/models.py:429`) dominate step 1.
2. **`collapse_stats` sample size (`n = 2048, seed = 0` for decision; all `50,000` logged alongside):** **AGREE with Claude's proposal.**  
   - *Evidence:* `pilot_mm/train.py:40–48` defines `collapse_stats(z, n=2048, seed=0)` and `pilot_mm/lm_sweep.py:56, 86–89` calibrated the `< 0.5×` spread/effective-rank collapse filter at `n = 2048, seed = 0` (`D / n = 256 / 2048 = 1/8`). Passing all `100` TUNE episodes (in canonical `configs/mm_val_tune_verdict_split.json["tune"]` order) sliced to frames `501:1001` (`50,000 × 256`) into `collapse_stats(..., n=2048, seed=0)` samples uniformly across all 100 TUNE trajectories (fixing `lm_sweep.py:52`'s 16-trajectory cap while keeping `n = 2048` like-for-like). Direct CPU test in `/tmp/carbon/` confirmed `n = 2048` vs `n = 50,000` gives `eff_rank = 250.91 vs 254.84` (isotropic) and `107.10 vs 108.41` (anisotropic), and logging `n = 50,000` costs `< 40 ms`.
3. **Weight-screen selection metric (majority-vote balanced accuracy vs. `true layout`, `all_visible` tiles, micro-pooled over `T0S_Q1` and `h 1–100`):** **AGREE with Claude's proposal.**  
   - *Evidence:* Matches `SPEC_stage1_mm_stochastic.md:44–46, 62, 67`, `pilot_mm/evaluate.py:36–45, 181` (`_class_add` micro-pooling against `wall = (layout == 0)`), and `scripts/mm_select_step1_lambda.py`. Selecting against `judge on real frame` would reward imitating the judge's `9%` far-tile errors rather than world dynamics, and `T0S_Q1 = (32, 75, 150, 500, 800)` tests Variant `A` across both early and late episode regimes with balanced per-start total tile weights (`107k–121k` visible tiles per start on TUNE-100, `reports/carbon_rereview_q1.md:103–108`).
4. **Risk–coverage curve (judge-corrected BALD primary, vote-entropy curve also stored; `raw error` primary, `balanced error` also stored):** **AGREE with Claude's proposal** *(plus mandatory proportional tie-splitting, `>= 0` BALD clamp, and single-class `NaN` guard for low-coverage balanced error)*.  
   - *Evidence:* `SPEC_stage1_mm_stochastic.md:70` and `PLAN_Q1_uncertainty.md:91, 124`. Because discrete `vote_entropy` $H_2(k/16)$ takes only **9 distinct values** ($|k - 8| \in \{0..8\}$) with >50% of tiles tied at $k \in \{0, 16\}$, continuous judge-corrected BALD $H_2(p_{\text{judge}}) - \frac{1}{16}\sum H_2(q_n)$ is strictly superior as primary ranking, while storing the `vote_entropy` curve requires proportional tie-splitting at coverage cutoffs so ties never depend on trajectory array order. Likewise, `raw error = 1 - raw_acc` is well-defined at every coverage prefix (standard selective risk / AURC), whereas `balanced error = 1 - bal_acc` can hit `0/0 = NaN` at very small coverage prefixes when `72.8%`-free skew yields zero true wall tiles (`reports/carbon_pilot_scoring_review.md` §3).
5. **Vote entropy on raw vote fraction `k / 16` (`0 ln 0 = 0`, in `nats`):** **AGREE with Claude's proposal.**  
   - *Evidence:* `SPEC_stage1_mm_stochastic.md:68` scopes Jeffreys smoothing `p_vote = (k + 0.5) / 17` specifically to *"Brier, log-likelihood and calibration error"* (to prevent $-\ln 0 = \infty$). Applying `(k + 0.5) / 17` to vote entropy would assign unanimous `16/16` agreement a false floor of $H_2(0.5/17) = 0.1327\text{ nats}$ (`19.1%` of $\ln 2$), whereas raw `k / 16` gives exact `0.0` at $k \in \{0, 16\}$ and $\ln 2 \approx 0.6931\text{ nats}$ at $k = 8$.
6. **Test 3 vs. Test 5 (`E` seeding conflict & speed check at `160` futures):** **NO CONFLICT — verified bit-exact and fast on CPU.**  
   - *Evidence:* Keeping `Q1WorldModel.predictor` (`pilot/models.py:214–265`) untouched makes Test 3 (`pred.features(H, A, P, t, OI, gen)`) match `MMWorldModel` bit-for-bit. In `q1/sample.py` (Test 5), drawing `torch.rand((1, 1, T), generator=gen_r, device=H.device, out=scores[r:r+1])` with a per-`(traj_id, start, future, step_i)` generator `gen_r`, applying `cand` (`j <= min(t - W, real_upto)`) + batched `topk(k)` across `R <= 160`, and passing `force_sel=sel` into one batched `pred.features` call (`pilot/models.py:286–290`, valid for `E` because `E`'s `bias` is identically `0` on valid picks and `-inf` on `-1`) matched row-by-row `pred.select(H[r:r+1], ..., gen=gen_r)` with **`0.0` max abs diff on `h`, `sel`, and `selv`** (including partial `< k` candidate steps `t = 18`) while running **`7.5×` faster** on CPU at `R = 160` (`2.44 ms/step` = `0.24 s` per 100-step batch vs. `18.35 ms/step` for per-row `pred.select`; `< 0.7%` of TUNE eval runtime).
7. **Scoring-code freeze scope fix:** **APPLIED** — Step 4 (§4.1) and §1.2, §1.6.6, §1.7, §1.8 now explicitly freeze **`q1/edm.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, and `q1/screen.py`** by commit hash and per-file `sha256` in `q1/README.md` before any stochastic result exists.
8. **Test 12b (Bit-exact forward parity of the `q1/sample.py` shared-memory helper vs. `WindowPredictor.features`):** **AGREE with Claude's addition.**  
   - *Evidence:* `WindowPredictor.features` (`pilot/models.py:273–307` on `main`, `:284–318` on `q1-uncertainty`) packs `mtok` (`mem_z` + `emb.pose` + 25-bucket `age_bucket(t - selc)`), appends `self.null` with `0.0` bias alongside `-inf`-masked invalid slots, applies causal `(valid | eye)` window masking, and runs `blocks -> x[:, -1] -> pads -> ln_f`. Checking only `bias == future_1_bias` (Test 12) would miss an indexing, `null`-token, `pads`, or `-1`-slot bug in a re-implemented helper; asserting bit-for-bit `torch.equal(h_helper, h_features)` in `eval()` mode when each row passes its own `pred.select` `(sel, selv, bias)` across `Bh` and `E`, `< k` valid candidates, and `real_upto` closes that gap completely (and Test 12 also guards per-`(traj, start)` group scoping when `B >= 2`).

---

## Part III — Re-Run Line-by-Line Coverage Check Against Spec v2 (`fd13a31`)

Every line (`1–113`) of `plans/SPEC_stage1_mm_stochastic.md` (`fd13a31`) was re-checked against the updated Part I prompt:

- **Lines `5–9` (Hard rules & `C:` `< 5 GB` disk guard):** Covered verbatim in Part I §0.2–§0.5.
- **Lines `11–24` (Model modules & variants):** Covered verbatim in Part I §1.2–§1.4 & §1.9, **newly tightened** with Karras `3`-step grid formula, `x = sigma_max * randn` initialization (and explicit warning against DIAMOND `diffusion_sampler.py:36`), and dedicated `q1/screen.py` freeze target.
- **Lines `25–50` (Training recipe, losses, `0.3×` encoder LR, `Q1TrajData`, `Bh` chunked backward, rollout stop-grad, weight screen):** Covered verbatim in Part I §1.5–§1.6, **newly tightened** with canonical TUNE episode order, `collapse_stats(..., n=2048, seed=0)` primary + `n=50000` diagnostic logging, and `true layout` `all_visible` micro-pooled `T0S_Q1` `h 1–100` majority-vote balanced accuracy as the exact screen selector.
- **Lines `51–59` (Sampling, `N = 16` futures, side checks, `Bh`/`E` shared-memory diagnostic, `Bh` normal mode, `<= 160` batch cap, batch-independent seeding):** Covered verbatim in Part I §1.1 & §1.7, **newly tightened** with the exact verified `scores[r:r+1]` + batched `topk` + `force_sel` recipe for `E` (and strict ban on `force_sel` for `Bh`).
- **Lines `60–74` (Evaluation starts, `in_window`/`long_term` `c`-split/`never_seen`, pooled primary + `< 1,000` flag, `p_vote`/`p_judge`, `k = 8` tie-break, metrics, 3 references, splits, 2-traj benchmark):** Covered verbatim in Part I §1.8 & §3, **newly tightened** with raw `k / 16` (`0 ln 0 = 0`, `nats`) vote entropy, `>= 0` BALD clamp, dual BALD/vote-entropy & raw/balanced risk–coverage curves with proportional tie-splitting, and bin-10 right-endpoint `[0.9, 1.0]` inclusion.
- **Lines `75–89` (All 12 CPU tests):** Covered verbatim in Part I §2, **newly tightened** in Test 1 (`Var(x_0) = sigma_max^2`), Test 5 (`E` `force_sel` vs. row-by-row `pred.select` equivalence incl. `< k` candidates), Test 7 (`q1/screen.py` decision unit test + tie-invariant risk–coverage), and **Test 12 / Test 12b** (bit-for-bit `torch.equal` parity between the shared-memory helper and `pred.features` with sharing off for `Bh` and `E`, `< k` valid candidates, and `real_upto` set, plus multi-group broadcast scoping).
- **Lines `90–95` (Section 6 PC run order):** Code and CLI commands built now; GPU training execution explicitly held behind Stop 4d (§0.6, §4.2) per user instruction.
- **Lines `97–102` (Section 7 recorded deviations from JEDI & pilot):** **Newly added verbatim** in Part I §1.9 so `q1/README.md` records every bullet of Section 7 plus the DIAMOND sampler initialization fix.

**Remaining uncovered spec points or open ambiguities:** **0 (None).** Part I is 100% self-contained and ready to paste into a fresh Neon session.
