# Stage 1 build spec: stochastic predictor and uncertainty measurement on Memory Maze

Status: **v2 (29 Dec 2026), final for building.** v1 followed the audit agent's plan review (`reports/carbon_plan_review_q1.md`, 197e39a); v2 adds the fixes from its re-review (`reports/carbon_rereview_q1.md`, 4c172a4). Changes from v1 are listed in section 8. Branch `q1-uncertainty`. Master plan: `plans/PLAN_Q1_uncertainty.md` v2. LoopNav is Stage 2 with its own spec.

**Hard rules for the builder:**
- Nothing under `pilot/`, `pilot_mm/` or on `main` / `pilot-v1` is edited. New code goes in `q1/` and `tests_q1/` and imports old code.
- No training path of any method reads `maze_layout`, ray-cast visibility (`vis`) or oracle picks. They are read only by the oracle variant D (a ceiling) and by evaluation.
- Every choice not fixed here is a stop-and-ask, not a builder's choice. If a number here turns out not to fit (memory, time, disk), stop and report options.
- Disk: the PC has about 15 GB usable on C: (the WSL drive's reported free space is not real). Before each run, estimate its disk use (checkpoints, logs, evaluation outputs) and check free space on C: (`df -h /mnt/c`); if a run would leave less than 5 GB free, stop and ask. Delete nothing without approval.

## 1. Model

| Path | Contents |
| --- | --- |
| `q1/edm.py` | EDM preconditioning (c_skip, c_out, c_in, c_noise = ln(sigma)/4; sigma_data = 1, as in JEDI), log-normal noise sampling, Karras schedule, Euler sampler. **Fixed values:** training ln(sigma) ~ N(-0.4, 1.2²), clipped to [0.002, 20]; sampler sigma_max = 5, sigma_min = 0.002, rho = 7, 3 steps, S_churn = 0, no offset noise. Source: JEDI does not print these (Tables 2–3, pp. 23–24); its App. B (p. 22) says it uses the DIAMOND library with only the warm-up and sigma_data changed, so these are DIAMOND's values (`diamond/config/trainer.yaml`). Record this in `q1/README.md`. Do **not** use the generic EDM defaults (sigma_max = 80 would start 3-step sampling at a noise level training almost never sees). |
| `q1/denoiser.py` | `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)`: residual MLP with adaptive LayerNorm conditioning on (noise level, context h). Based on the existing `pilot.models.Denoiser` (copied into `q1/`, not edited in place), with EDM preconditioning instead of the cosine schedule. Noise embedding: `sinus(1000 * c_noise)` (the existing frequencies were built for integer steps up to 1,000). Output = c_skip * x + c_out * F, the estimate of the clean next code; `latent_norm` is **not** applied inside the denoiser, only to codes that are fed back or decoded. |
| `q1/model.py` | `Q1WorldModel(variant, mode)`: the same `MMEncoder`, `MMDecoder` and predictor as `pilot_mm.models.MMWorldModel` (`build_predictor`, unchanged retrieval, `real_upto` masking). `mode="diff"`: `EDMDenoiser` on the context h from `predictor.features` (or `full_pass` / `rollout_step` for C). `mode="det"`: the pilot's `LatentHead` regression on h (the twin). |
| `q1/train.py` | Adapted from `pilot_mm/train.py`; section 2. |
| `q1/sample.py` | Section 3. |
| `q1/eval_uncertainty.py` | Section 4. |
| `q1/README.md` | Recorded JEDI values, run commands, measured memory and time per run. |

Variants: A (no memory), E (random; evaluated real-only as E-real), C (full attention), Geom (position-based; default base for the method), D (oracle; ceiling), Bh (content-only; sub-question). Each in `diff` and `det` mode.

## 2. Training

Same recipe as the pilot (`pilot_mm/train.py` RECIPE): batch of 8 whole trajectories, 128 teacher-forced targets and 16 four-step rollouts per trajectory, AdamW 3e-4 (betas 0.9, 0.95, weight decay 0.05), warmup 1,000, cosine to 10%, bf16 autocast, grad clip 1, 50k steps, Bh soft-to-hard schedule, rollout retrieval restricted to real frames before the rollout start (`real_upto = s - 1`), the pilot's per-step batch seeds.

**Losses (z = encoder code, LayerNorm without affine):**
- `L_rec` = image MSE(decoder(z), frame) on the real frames at the target positions, as the sum of two means: teacher-forced targets (t + 1) plus rollout targets (s + i + 1), matching the pilot's `loss_tf + loss_ro`. Trains encoder and decoder.
- `L_diff` (diff mode): x = sg(z_next) + sigma * eps (the target code is detached **both** in the input and in the target); loss = mean of ||F(c_in * x, c_noise, h) - (sg(z_next) - c_skip * x) / c_out||², computed in float32 (EDM's weighted loss in its stable form). Sum of the teacher-forced mean and the rollout mean, as the pilot. Trains predictor and denoiser, and the encoder through the context h only.
- `L_reg` (det mode) = MSE(LatentHead(h), sg(z_next)), same positions.
- Total = `L_rec + w * L_diff` (or `L_rec + w * L_reg`). No pixel loss on predicted codes.
- Encoder learning rate = 0.3 × base (JEDI), in both modes: each parameter group carries `lr_scale` (0.3 for encoder groups, 1.0 for the rest) and every step sets `lr = lr_scale * lr_at(step)`. (The pilot's loop at `pilot_mm/train.py:227–228` overwrites every group's lr each step, so copying it as is would silently drop the 0.3.)
- **Data loading:** a `q1/` loader (`Q1TrajData`) loads training labels with keys `act`, `agent_pos`, `agent_dir` only; the oracle file only for D, the Geom file only for Geom. The pilot's `TrajData` loads `vis` for every variant and returns Geom's picks under the name `oracle` (`pilot_mm/dataset.py:142–172`), so it is not used for training.
- **Bh on 8 GB:** Bh needs the pilot's chunked exact backward in its soft phase. Port it into `q1/train.py` for the new losses, with `real_upto = s - 1` and the rollout stop-grad (the pilot's `loss_backward_exact` is tied to the old head and lacks `real_upto`).
- Note for the record: in Adam, w mainly sets the encoder's balance between reconstruction and the predictive signal (the predictor and denoiser get only one loss).

**Rollouts:** the 16 four-step rollouts feed back, at each step, the denoiser's one-shot clean estimate from that training pass (diff) or the regression output (det), passed through `latent_norm`, with the gradient stopped between steps (JEDI caches its estimate). This differs from the pilot, which let gradients run through rollout steps; recorded as a deviation.

**Weight screen (before any 50k run), pre-registered:**
1. Log unweighted `L_rec` and `L_diff` at step 0 and 1k.
   Reference checkpoint: `runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` (verified present).
2. Variant A, diff mode, seed 0, 10k steps, w in {0.001, 0.01, 0.1}.
3. Reference: the pilot's λ = 0 A run at 10k (the 25 Dec sweep snapshot). Re-measure on TUNE, frames 501–1000: code spread (mean per-dimension std), effective rank (`collapse_stats`), and judge accuracy on frames decoded from real codes. (The 86.3% in `reports/REPORT.md` was measured on all 500 validation trajectories, which include VERDICT, so it is not reused.) If the snapshot is missing: stop and ask. Reject a w if its code spread or effective rank falls below half of the reference, or its judge accuracy on frames reconstructed from real codes falls more than 2 points below the reference.
4. Among passing w: highest TUNE free-run balanced accuracy of the majority vote (N = 16, starts as in section 4); within 1 point, the larger w.
5. The chosen w is used for every variant, both modes, every seed. If no w passes: stop and report; do not widen the grid.

Sample pixel MSE is logged but not used to choose (it rewards blur).

## 3. Sampling (imagination)

- N = 16 separate imagined futures per start. Each future keeps its own history (its own previous imagined codes), computes its own context, and for pickers that read the history (Bh, E) fetches its own memories. Retrieval candidates are real frames before the start only.
- Each imagined step: Euler, 3 steps from sigma_max, independent noise per future, fixed seeds per (trajectory, start, future). The output goes through `latent_norm`, is decoded for the judge, and is appended to that future's history.
- Side checks (reported, not used to choose): 5 Euler steps; two deterministic readings of the same diff model: (a) an "average guess" rollout, one denoiser call at sigma_max with x = 0 at each step, fed back (note: x = 0 is unlike any training input, so this is labelled as such); (b) at each step, `latent_norm` of the mean of the 16 futures' codes, decoded and judged (not fed back).
- Diagnostic for Bh and E: all 16 futures share the memories fetched by future 1, against each fetching its own. For Bh, share future 1's `(sel, selv, bias)` (its learned weights); do not use `force_sel`, which sets the weights to zero (`pilot/models.py:301`).
- Bh is also evaluated in the pilot's "normal" mode (imagined frames allowed as memory candidates), since picking imagined frames was the pilot's observed failure; real-only remains the main mode.
- Batching on the PC: at most 160 futures at once (for example 10 trajectories × 1 start × 16 futures), since 640 at once would not fit C's cache in 8 GB. Random numbers (sampler noise, E's picks) are seeded per (trajectory id, start, future, step), so results do not depend on batch size. Metrics are summed on the fly; no frames or histories are written to disk. Geom and D fetch from the true pose or the answer key, so their picks are the same for all futures by construction (checked in a test).

## 4. Evaluation (Memory Maze)

- Starts: `T0S_Q1 = (32, 75, 150, 500, 800)`, horizon 100. Also the pilot's (500, 600, 700, 800, 900), reported separately for comparison with the pilot.
- Per visible tile, per imagined step, using `seen_age_freerun` from the pilot:
  - **In window:** last real sighting age 1–16.
  - **Long-term memory:** age > 16, split by coverage share c = fraction of the 16 futures whose fetched real memories (before the start) show the tile: c = 0, 0 < c < 1, c = 1. For A and C (no picks), one unsplit group.
  - **Never seen:** never visible in a real frame before the start.
- Tile counts on TUNE (audit agent, `reports/carbon_rereview_q1.md` Task C): never-seen tiles pooled over the 5 starts number 3,963 / 10,573 / 17,953 / 28,137 per horizon band; per start, starts 150, 500 and 800 have under 1,000 never-seen tiles in some bands, and in-window tiles exist only up to horizon 16. So results are reported **pooled over the 5 starts** per category and band (primary), and per start (secondary); any cell under 1,000 instances is reported but not used for conclusions.
- p_vote = (k + 0.5) / (N + 1), k = futures the judge reads as wall (logit > 0): primary for Brier, log-likelihood and calibration error (10 equal bins over [0, 1]). p_judge = mean over futures of the judge's wall probability: reported alongside.
- Majority reading: wall if k > 8, free if k < 8; at k = 8, wall if the mean judge logit over futures > 0.
- Scores per category and band (pooled, then per start): majority-vote raw and balanced accuracy; Brier; log-likelihood; calibration error and reliability table; vote entropy; disagreement with judge unsureness removed (entropy of p_judge minus the mean entropy of each future's judge probability); confidently-wrong rate, primary = share of all tiles in the cell where at least 15 of 16 futures are wrong, plus the share wrong among tiles where at least 15 of 16 agree; risk–coverage curve ranked by disagreement.
- References: true layout; judge on the real frame; tiles the judge reads correctly on the real frame.
- Splits: TUNE 100 for the weight screen only; VERDICT 400 for all decisions; TEST 1,000 reported, never used to choose.
- Before running on the PC, measure memory and time on 2 trajectories and write them to `q1/README.md`. Full VERDICT and TEST runs go on Arsh's GPUs.

## 5. Tests (CPU, before any GPU run)

1. EDM: preconditioning reproduces the input at small sigma; loss weight finite over the sampled range.
2. Shapes and dtypes for all 6 variants in both modes, including bf16 and C's `full_pass` / `rollout_step` path.
3. Retrieval unchanged: for fixed inputs, picks equal the pilot model's picks for E, Geom, D and Bh (hard phase); `real_upto` masking preserved.
4. Gradient routing: the decoder gets no gradient from `L_diff`; the denoiser and predictor get no gradient from `L_rec`; the target code gets no gradient through either the noised input or the target; after one optimizer step, the encoder groups' lr equals 0.3 × the others'.
5. Futures: same seeds give identical futures; different future seeds give different futures; one future's history never contains another's codes; Geom and D picks identical across futures.
6. Categories: on 5 TUNE trajectories at the pilot's starts, seen / never-seen counts match the pilot's `freerun_eval` exactly.
7. Metrics on synthetic inputs (perfectly calibrated, overconfident, constant) give the expected values; no infinite values at k = 0 or 16.
8. No-label check: during training, no `vis` or `layout` key is read from any label file, and the oracle file is opened only for D (spy on the loads).
11. Bh chunked backward: gradients with 1 chunk and with 2 chunks match.
12. Shared-memory diagnostic keeps Bh's weights: the shared `bias` equals future 1's, not zeros.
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
- The noise values come from DIAMOND, which JEDI's implementation uses; JEDI's paper does not print them.

## 8. Changes from v1 (after the audit agent's re-review)

- Noise values fixed to DIAMOND's (JEDI's library); the generic EDM fallback removed.
- Target code detached in the noised input as well as the target; loss in float32, stable form.
- Noise embedding scaled; no `latent_norm` inside the denoiser.
- `L_rec` defined as a sum of two means; encoder lr scale applied every step.
- Training data loader that never reads visibility or layout; Bh chunked backward ported.
- Shared-memory diagnostic keeps Bh's weights; Bh also evaluated in the pilot's normal mode.
- Evaluation batch capped on the PC, seeding independent of batch size, no frames saved.
- Results pooled over starts (primary); vote-based probability primary; tie-break and confidently-wrong definition fixed; two deterministic readings defined.
- Reference checkpoint path fixed.
