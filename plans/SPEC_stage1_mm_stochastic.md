# Stage 1 build spec: stochastic predictor and uncertainty measurement on Memory Maze

Status: **DRAFT v0** (29 Dec 2026). Written against branch `q1-uncertainty` (from `next-steps` 9b7619e). To be finalised after the audit agent's review of `plans/PLAN_Q1_uncertainty.md` lands; open decisions are marked **D1–D7**. LoopNav is Stage 2 and gets its own spec.

Scope: a JEDI-style latent diffusion predictor that reuses the pilot's encoder, decoder, retrieval and judge; its deterministic twin; and an N-sample uncertainty evaluation on Memory Maze. Nothing in `pilot/`, `pilot_mm/` or `main` is edited; new code imports from them. The pilot's exact code is frozen on branch `pilot-v1` (e8fd2b0).

## 0. Design catch found while reading the code (must be settled first)

All Memory Maze pilot runs used **λ = 0** (selected by the 25 Dec sweep, `reports/REPORT.md`): the predicted latent z-hat was trained only through the image loss (`decoder(z-hat)` vs the next frame) and was **never trained to match the encoder's latent** of the next frame (`pilot_mm/train.py`, `compute_loss`; free-run cosine z-hat vs z: 0.181 for A at 10k, 0.392 for Bh at 50k). A latent diffusion model needs a target latent to denoise towards, which can only be `sg(encoder(x_{t+1}))`. So the stochastic model necessarily adds a latent-space objective that the pilot did not have.

Consequence: comparing the stochastic model against the **existing** pilot checkpoints would mix two changes (stochastic output, and a new latent objective). A fair deterministic-vs-stochastic comparison needs a **new deterministic twin** trained with the same latent objective (regression instead of denoising). Two deterministic references, both recommended (**D1**):
- **Same-weights mean prediction (free):** the trained denoiser run once from sigma_max with the noise set to zero gives its estimate of the average next latent. Paired with the stochastic samples, same weights, no extra training.
- **Separately trained twin:** the same network trained by plain regression with the same latent objective. One extra run per variant and seed (Arsh's GPUs).
The existing λ = 0 pilot checkpoints stay as a third, labelled reference only.

### 0b. Known risk from the pilot: a latent objective hurt images
In the 25 Dec sweep, latent matching at λ = 0.1 and λ = 1 failed the 5% image filter (validation image MSE 0.00342 and 0.00424 vs 0.00185); only λ = 0.01 passed. The diffusion loss is a latent objective, and EDM's loss weighting puts it on a larger scale than plain MSE, so the weight w must be screened, not guessed (D2).

### 0c. Known risk: Memory Maze free-runs have almost no never-seen tiles
From starts t0 = 500–900, only 954 of 2.7 million visible tile instances were never seen in real frames before t0 (`reports/REPORT.md`, sweep result). The main test (confident where memory settles the answer, uncertain where it can't) needs that second group. **D8:** add earlier starts (candidate t0 = 25, 50, 100, 200) and other "memory can't settle it" groups (seen long ago, seen only at a far distance or edge of view). Before fixing the starts, count never-seen visible tiles per start on the validation labels (CPU only) and choose starts that give at least 10,000 never-seen tile instances on TUNE.

## 1. New files

| Path | Contents |
| --- | --- |
| `q1/__init__.py` | Package marker. |
| `q1/edm.py` | EDM preconditioning (c_skip, c_out, c_in, c_noise with sigma_data = 1, since encoder latents are LayerNorm-ed to unit scale), log-normal noise-level sampling, EDM loss weight, Euler sampler, sigma schedule. |
| `q1/denoiser.py` | `DenoisingWindowPredictor`: wraps `pilot.models.WindowPredictor` (composition, no edits). Adds one **target token** after the 16-frame window: `Linear(c_in * z_sigma) + sigma_embed(c_noise)`, with the next step's action and pose embedded as in the window tokens. The causal mask lets it attend to the whole window; cross-attention to the same 8 retrieved memories (`select()` unchanged, called once per imagined step from the window, independent of noise). Output at the target token -> `Linear(DM, DZ)` = F; D = c_skip * z_sigma + c_out * F; the x0-estimate passes through `latent_norm` to stay on the encoder's shell. Also `DenoisingFullPredictor` for C (target token appended to the incremental KV pass). |
| `q1/model.py` | `Q1WorldModel(variant, mode)` mirroring `pilot_mm.models.MMWorldModel`: same `MMEncoder`, `MMDecoder`, `MMTokenEmbed`; `mode = "diff"` (denoiser) or `"det"` (twin: same network, no target token, `LatentHead` regression). |
| `q1/train.py` | Training loop adapted from `pilot_mm/train.py` (same RECIPE: batch 8 trajectories, 128 teacher-forced targets, 16 four-step rollouts, AdamW 3e-4, warmup 1,000, cosine, bf16, grad clip 1, Bh soft-to-hard schedule, j < s rollout masking). Losses in section 2. Logs collapse stats every eval. |
| `q1/sample.py` | Free-run sampler: N samples per start, Euler steps per imagined frame, retrieval recomputed per sample from that sample's own imagined history. Fixed per-sample seeds. |
| `q1/eval_uncertainty.py` | Extends the pilot's free-run evaluation (`pilot_mm/evaluate.py`: same starts 500–900, horizon 100, judge with true pose, same `seen = visible now and age > 0` and never-seen categories, same horizon and age bins). Section 4. |
| `tests_q1/` | CPU unit tests, section 5. |

Variants in Stage 1 (as in the plan): A (no memory), E-real, C, Geom, D, Bh. G is not in the plan.

## 2. Training objective

Per teacher-forced target and per rollout step, with z_next = `sg(encoder(x_{t+1}))`:

- **Stochastic:** sample sigma ~ log-normal (P_mean, P_std), z_sigma = z_next + sigma * eps. Denoiser output D.
  - `L_diff` = EDM-weighted MSE(D, z_next).
  - `L_img` = image MSE(decoder(D), x_{t+1}), the pilot's image term. Both terms are minimised by the posterior mean (in latent and pixel space), so they do not conflict; the image term keeps the encoder and decoder trained as in the pilot.
  - total = `L_img + w * L_diff`.
- **Deterministic twin:** z-hat = LatentHead(h); total = `L_img + w * MSE(z-hat, z_next)`, the same weight w.
- **D2:** w. First log the unweighted size of `L_diff` and `L_img` at initialisation and at 1k steps. Then a pre-registered screen on variant A, seed 0, 10k steps, diffusion mode, w in {0.001, 0.01, 0.1}, reusing the pilot sweep's filters against the λ = 0 pilot A at 10k: no collapse (z std and effective rank at least half), one-step image MSE at most 5% worse. Among passing w, choose by TUNE free-run balanced accuracy (majority vote of N samples); within 1 point, the larger w (more weight on the stochastic objective). The chosen w is fixed for every variant, mode and seed. If no w passes: stop and report, do not widen the grid silently.
- The twin's regression loss uses the same w. Because EDM weighting changes the scale, also log both modes' weighted latent losses side by side so any scale mismatch is visible.
- The target z_next has its gradient stopped, as in the pilot's latent matching; JEDI instead trains the encoder through the denoising loss. Kept stopped here because the image loss already trains the encoder and the pilot showed latent objectives can pull images down; noted as a deviation from JEDI.
- **Rollout feedback (D3):** the latent fed back into the history during training rollouts. JEDI caches the denoiser's x0-estimate from the training pass (one pass, its random sigma). Alternative: a no-grad 3-step sample (matches test time, about 1.5x step cost). Recommend JEDI's choice for fidelity, reported as such.
- The pilot's 16 four-step rollouts already train on the model's own predictions, which plays the role of JEDI's 50/50 input switch; kept as in the pilot so twins stay comparable.

## 3. Sampling

- Euler, 3 steps per imagined frame (JEDI). Karras schedule with rho = 7.
- **D4:** sigma_min, sigma_max, P_mean, P_std. JEDI's paper text does not give them; take JEDI's released code values if available, else EDM defaults (P_mean = -1.2, P_std = 1.2, sigma_min = 0.002, sigma_max = 80). Check by eye on a few decoded samples before full runs.
- Output of each imagined step = the final x0-estimate after `latent_norm`, decoded for the judge and fed back into the history.

## 4. Uncertainty evaluation (Memory Maze)

- N = 16 samples per start (**D5**: fixed before runs).
- Per visible tile per imagined step: p(wall) = share of samples whose judge wall logit > 0 (**D6**: alternative = mean judge probability; recommend the vote share, report both).
- Categories: seen (visible now and seen in a real frame before the start) vs never seen, by horizon bin; seen also by age bin.
- Metrics per category: majority-vote raw and balanced accuracy (comparable with the twin), Brier score, log-likelihood (p clipped to [1/(2N), 1 - 1/(2N)]), expected calibration error over 10 bins, reliability table, mean entropy.
- Two references: true layout, and the judge's reading of the real frame at that step.
- Splits: TUNE 100 / VERDICT 400 from the frozen validation split; TEST 1,000 reported, never used to choose.
- Cost: roughly 48x a deterministic free-run (16 samples x 3 passes). On the 8 GB PC: TUNE and a VERDICT subset only; full VERDICT and TEST on Arsh's GPUs.

## 5. Tests (CPU, before any GPU run)

1. EDM identities: c_skip + c_out reconstruct the input at sigma -> 0; loss weight finite over the sampled sigma range.
2. Shapes and dtypes for every variant in both modes; bf16 autocast path runs.
3. Retrieval unchanged: for fixed inputs, `select()` picks are identical to the pilot's `WindowPredictor` for E, D, Geom and Bh (hard phase); `real_upto` masking preserved.
4. Determinism: fixed seeds give identical samples; different sample seeds give different samples.
5. The target token cannot see the target latent through any other path (masking check).
6. Metric functions on synthetic probabilities (perfectly calibrated, overconfident, constant) give the expected values.
7. No file under `pilot/`, `pilot_mm/` changed (`git diff --stat` check in the test).
8. A 50-step CPU smoke run per mode on 2 trajectories: losses finite and decreasing, collapse stats non-degenerate.

## 6. Stage 1 runs (PC, before 6 Jan)

1. Tests pass; never-seen tile counts per start (D8) on CPU.
2. The D2 screen (A, diffusion mode, w in {0.001, 0.01, 0.1}, 10k steps, seed 0): 3 runs.
3. A and Bh, both modes, 50k steps, seed 0, with the TUNE-split uncertainty evaluation: the first look at H1–H3.
4. Everything else (all variants, seeds, VERDICT and TEST evaluation) on Arsh's GPUs.

## 7. Open decisions

| ID | Decision | Recommendation |
| --- | --- | --- |
| D1 | Deterministic reference | Both: same-weights mean prediction and a separately trained twin |
| D2 | Latent objective weight w | Pre-registered screen {0.001, 0.01, 0.1} on A with the pilot's filters |
| D3 | Latent fed back during training rollouts | JEDI's cached x0-estimate |
| D4 | Noise schedule values | JEDI code values, else EDM defaults |
| D5 | Number of samples | 16 |
| D6 | p(wall) definition | Vote share, mean probability also reported |
| D7 | "JEDI-style" meaning (from the plan) | JEDI's diffusion dynamics on this pipeline |
| D8 | Where memory can't settle the answer, on Memory Maze | Add early starts, chosen by never-seen tile counts |
