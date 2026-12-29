# Stage 1 build spec: stochastic predictor and uncertainty measurement on Memory Maze

Status: **v1 (29 Dec 2026)**, after the audit agent's plan review (`reports/carbon_plan_review_q1.md`, 197e39a), approved by the user, pending the audit agent's re-review. Branch `q1-uncertainty`. Master plan: `plans/PLAN_Q1_uncertainty.md` v2. LoopNav is Stage 2 with its own spec.

**Hard rules for the builder:**
- Nothing under `pilot/`, `pilot_mm/` or on `main` / `pilot-v1` is edited. New code goes in `q1/` and `tests_q1/` and imports old code.
- No training path of any method reads `maze_layout`, ray-cast visibility (`vis`) or oracle picks. They are read only by the oracle variant D (a ceiling) and by evaluation.
- Every choice not fixed here is a stop-and-ask, not a builder's choice. If a number here turns out not to fit (memory, time, disk), stop and report options.
- Disk: the PC has about 15 GB usable on C: (the WSL drive's reported free space is not real). Before each run, estimate its disk use (checkpoints, logs, evaluation outputs) and check free space on C: (`df -h /mnt/c`); if a run would leave less than 5 GB free, stop and ask. Delete nothing without approval.

## 1. Model

| Path | Contents |
| --- | --- |
| `q1/edm.py` | EDM preconditioning (c_skip, c_out, c_in, c_noise; sigma_data = 1, since frame codes pass through LayerNorm without affine), log-normal noise sampling, EDM loss weight, Karras schedule (rho = 7), Euler sampler with S_churn = 0. Noise values (P_mean, P_std, sigma_min, sigma_max): read from JEDI (arXiv 2605.13013) Tables 2–3 and record them with page numbers in `q1/README.md`; if a value is not in the paper, use the EDM default and say so. |
| `q1/denoiser.py` | `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)`: residual MLP with adaptive LayerNorm conditioning on (noise level, context h). Based on the existing `pilot.models.Denoiser` (copied into `q1/`, not edited in place), with EDM preconditioning instead of the cosine schedule. Output = estimate of the clean next code. |
| `q1/model.py` | `Q1WorldModel(variant, mode)`: the same `MMEncoder`, `MMDecoder` and predictor as `pilot_mm.models.MMWorldModel` (`build_predictor`, unchanged retrieval, `real_upto` masking). `mode="diff"`: `EDMDenoiser` on the context h from `predictor.features` (or `full_pass` / `rollout_step` for C). `mode="det"`: the pilot's `LatentHead` regression on h (the twin). |
| `q1/train.py` | Adapted from `pilot_mm/train.py`; section 2. |
| `q1/sample.py` | Section 3. |
| `q1/eval_uncertainty.py` | Section 4. |
| `q1/README.md` | Recorded JEDI values, run commands, measured memory and time per run. |

Variants: A (no memory), E (random; evaluated real-only as E-real), C (full attention), Geom (position-based; default base for the method), D (oracle; ceiling), Bh (content-only; sub-question). Each in `diff` and `det` mode.

## 2. Training

Same recipe as the pilot (`pilot_mm/train.py` RECIPE): batch of 8 whole trajectories, 128 teacher-forced targets and 16 four-step rollouts per trajectory, AdamW 3e-4 (betas 0.9, 0.95, weight decay 0.05), warmup 1,000, cosine to 10%, bf16 autocast, grad clip 1, 50k steps, Bh soft-to-hard schedule, rollout retrieval restricted to real frames before the rollout start (`real_upto = s - 1`), the pilot's per-step batch seeds.

**Losses (z = encoder code, LayerNorm without affine):**
- `L_rec` = image MSE(decoder(z_t), frame_t) on the real frames of all target positions (the same 1,536 frames per step the pilot decoded, but from real codes). Trains encoder and decoder.
- `L_diff` (diff mode) = EDM-weighted MSE(denoiser(z_next + sigma * eps, sigma, h), sg(z_next)), sigma ~ log-normal, over teacher-forced targets and rollout steps (sum of the two means, as the pilot). Trains predictor and denoiser, and the encoder through the context h.
- `L_reg` (det mode) = MSE(LatentHead(h), sg(z_next)), same positions.
- Total = `L_rec + w * L_diff` (or `L_rec + w * L_reg`). No pixel loss on predicted codes.
- Encoder learning rate = 0.3 × base (JEDI), applied as a separate parameter group in both modes.
- Note for the record: in Adam, w mainly sets the encoder's balance between reconstruction and the predictive signal (the predictor and denoiser get only one loss).

**Rollouts:** the 16 four-step rollouts feed back, at each step, the denoiser's one-shot clean estimate from that training pass (diff) or the regression output (det), passed through `latent_norm`, with the gradient stopped between steps (JEDI caches its estimate). This differs from the pilot, which let gradients run through rollout steps; recorded as a deviation.

**Weight screen (before any 50k run), pre-registered:**
1. Log unweighted `L_rec` and `L_diff` at step 0 and 1k.
2. Variant A, diff mode, seed 0, 10k steps, w in {0.001, 0.01, 0.1}.
3. Reference: the pilot's λ = 0 A run at 10k (the 25 Dec sweep snapshot). Re-measure on TUNE, frames 501–1000: code spread (mean per-dimension std), effective rank (`collapse_stats`), and judge accuracy on frames decoded from real codes. (The 86.3% in `reports/REPORT.md` was measured on all 500 validation trajectories, which include VERDICT, so it is not reused.) If the snapshot is missing: stop and ask. Reject a w if its code spread or effective rank falls below half of the reference, or its judge accuracy on frames reconstructed from real codes falls more than 2 points below the reference.
4. Among passing w: highest TUNE free-run balanced accuracy of the majority vote (N = 16, starts as in section 4); within 1 point, the larger w.
5. The chosen w is used for every variant, both modes, every seed. If no w passes: stop and report; do not widen the grid.

Sample pixel MSE is logged but not used to choose (it rewards blur).

## 3. Sampling (imagination)

- N = 16 separate imagined futures per start. Each future keeps its own history (its own previous imagined codes), computes its own context, and for pickers that read the history (Bh, E) fetches its own memories. Retrieval candidates are real frames before the start only.
- Each imagined step: Euler, 3 steps from sigma_max, independent noise per future, fixed seeds per (trajectory, start, future). The output goes through `latent_norm`, is decoded for the judge, and is appended to that future's history.
- Side checks (reported, not used to choose): 5 Euler steps; the "average guess" (one step from sigma_max with zero noise; deterministic) from the same diff model.
- Diagnostic for Bh and E: all 16 futures share the memories fetched by future 1, against each fetching its own. Geom and D fetch from the true pose or the answer key, so their picks are the same for all futures by construction (checked in a test).

## 4. Evaluation (Memory Maze)

- Starts: `T0S_Q1 = (32, 75, 150, 500, 800)`, horizon 100. Also the pilot's (500, 600, 700, 800, 900), reported separately for comparison with the pilot.
- Per visible tile, per imagined step, using `seen_age_freerun` from the pilot:
  - **In window:** last real sighting age 1–16.
  - **Long-term memory:** age > 16, split by coverage share c = fraction of the 16 futures whose fetched real memories (before the start) show the tile: c = 0, 0 < c < 1, c = 1. For A and C (no picks), one unsplit group.
  - **Never seen:** never visible in a real frame before the start.
- Before training, count tile instances per category, horizon band and start on the TUNE labels (CPU) and report them. A cell with fewer than 1,000 instances is reported but not used for conclusions.
- p(wall) = (k + 0.5) / (N + 1), k = futures the judge reads as wall (logit > 0). Also the mean judge probability.
- Scores per category, horizon band and start: majority-vote raw and balanced accuracy; Brier; log-likelihood; 10-bin calibration error and reliability table; vote entropy; disagreement with judge unsureness removed (entropy of the mean judge probability minus mean entropy of each future's judge probability); confidently-wrong rate (at least 15 of 16 wrong); risk–coverage curve ranked by disagreement.
- References: true layout; judge on the real frame; tiles the judge reads correctly on the real frame.
- Splits: TUNE 100 for the weight screen only; VERDICT 400 for all decisions; TEST 1,000 reported, never used to choose.
- Before running on the PC, measure memory and time on 2 trajectories and write them to `q1/README.md`. Full VERDICT and TEST runs go on Arsh's GPUs.

## 5. Tests (CPU, before any GPU run)

1. EDM: preconditioning reproduces the input at small sigma; loss weight finite over the sampled range.
2. Shapes and dtypes for all 6 variants in both modes, including bf16 and C's `full_pass` / `rollout_step` path.
3. Retrieval unchanged: for fixed inputs, picks equal the pilot model's picks for E, Geom, D and Bh (hard phase); `real_upto` masking preserved.
4. Gradient routing: the decoder gets no gradient from `L_diff`; the denoiser and predictor get no gradient from `L_rec`; the target code has no gradient; the encoder group's learning rate is 0.3×.
5. Futures: same seeds give identical futures; different future seeds give different futures; one future's history never contains another's codes; Geom and D picks identical across futures.
6. Categories: on 5 TUNE trajectories at the pilot's starts, seen / never-seen counts match the pilot's `freerun_eval` exactly.
7. Metrics on synthetic inputs (perfectly calibrated, overconfident, constant) give the expected values; no infinite values at k = 0 or 16.
8. No-label check: the training code path never touches `vis`, `layout` or `oracle` except for variant D.
9. No file under `pilot/`, `pilot_mm/` changed (`git diff --stat`).
10. 50-step CPU smoke run per mode on 2 trajectories: losses finite and falling, collapse stats non-degenerate.

## 6. Runs on the PC before 6 Jan (in order)

1. Tests pass; category counts (section 4); memory and time measured.
2. Weight screen: 3 runs (A, diff, 10k).
3. Seed 0, 50k steps, with TUNE and VERDICT evaluation where time allows: A, Geom and Bh, each in diff and det mode (6 runs). Order: A diff, Geom diff, A det, Geom det, Bh diff, Bh det.
4. Everything else (E, C, D; seeds 1–2; TEST) on Arsh's GPUs.

## 7. Recorded deviations from JEDI and from the pilot

- From JEDI: 256-number vector code with LayerNorm instead of a 16×8×8 tensor with tanh clamp; MLP denoiser on the predictor's context instead of a small conv U-Net on 4 stacked frames; a decoder trained on real frames; no reward or termination heads.
- From the pilot: no pixel loss on predicted codes; a latent target; gradient stopped between rollout steps; encoder learning rate 0.3× in both modes.
