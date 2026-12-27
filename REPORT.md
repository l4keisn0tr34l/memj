# Pilot report: selective retrieval of past latents for long-horizon world-model prediction

*Status: complete. All 66 runs finished (42 original + 24 extension), none failed. Part 1: original study. Part 2: JEPA-style and JEDI-like extension, with the cross-architecture answer in 2.3. The answers to the five questions asked before reading the results are after Part 2. Part 3: follow-ups (F-real done; B-content and long history running). Part 4: Memory Maze (in preparation).*

Full generated tables: `results/summary.md` (every category, horizon bin, mode, secondary all-cells tables, per-run meta). Plots: `figures/`. Validation curves: `figures/val_curves/`. Convergence check: `results/convergence.md`.

## Approved changes and decisions (all approved by the user; 0–9 before the full runs, 10–11 during them)

| # | change | approved | why |
|---|---|---|---|
| 0 | Settings left open by the brief: 19×19 map, 7×7 egocentric view (agent at bottom-centre, facing up), actions forward/left/right/stay, prefix 200 + test 100 steps, W=16, k=8, 4-step rollout loss, 4000/200/500 train/val/test episodes per setting; design defaults 1–4 from the Stage 0 handoff (free-running latents, cell categories, greedy oracle, control = redraw cells out of view for W steps) | "go" (2026-12-21) | proposed in Stage 0 |
| 1 | **Every variant gets each step's pose (row, col, heading) as input.** The data-collection policy never attempts a blocked move, so pose follows from the actions alone and reveals nothing about walls during free-running evaluation (unit test `test_no_blocked_moves_pose_follows_actions`). In B, pose also enters the learned query and keys. | user decision 1, option (a) | Without pose, a retrieved egocentric view can't be placed relative to the current view, so D≈A would be uninterpretable. |
| 2 | JEPA-style and JEDI-like variants: A, B, D, E only, revisit setting only, 3 seeds | user | scope of the extension |
| 3 | JEDI-like 4-step rollout loss feeds back the denoiser's one-shot clean-latent estimate at a random noise level | user | full sampling with gradients is too expensive |
| 4 | JEDI-like diffusion: 1000-step (cosine) training schedule, 50-step deterministic DDIM sampling | user | |
| 5 | Readouts: the JEPA/JEDI probe is trained on frozen target-encoder (EMA) latents of real observations. "Sample mean" is reported both as probe(mean of the 8 latents) and as the mean of the 8 probe distributions. "Spread" = share of sample pairs that disagree on a cell. | user | |
| 6 | **Oracle D counts only in-map memory-resolvable cells** when choosing its covering steps. Cells outside the 19×19 map are constant walls, predictable from pose alone. | user (after smoke test) | 24% of memory-resolvable and 71% of novel target cells were out-of-map walls |
| 7 | **All evaluation categories (in-window / memory-resolvable / novel) count in-map cells only.** All-cells numbers are reported as a secondary table. | user (after smoke test) | same reason as 6 |
| 8 | **Training budget: 15k steps for every run.** Afterwards, if any variant's validation loss still fell by more than ~2% over the last 3k steps, I report it and propose resuming ALL runs to 30k. | user | time on this PC (~20 h for the original study at 15k) |
| 10 | **All runs stop at 15k steps; no resume to 30k.** At the decision, every finished run failed the convergence check (validation loss still falling 2.2–5.1% over the last 3k steps). After all runs finished: 63 of 66 fail it (drops 1.8–5.1%). Convergence is a stated limitation. | user (2026-12-23) | time |
| 11 | Two trivial baselines added to the evaluation tables, with no training: predict the most common cell type everywhere, and copy the last real observation | user (2026-12-23) | calibrate where A falls |
| 9 | Run order: original study first (42 runs), then the JEPA/JEDI extension (24 runs), on this PC, 3 runs at a time (4 at a time filled GPU memory with no throughput gain) | user | Arsh's cluster is queued for 3–4 days; Kaggle rejected (bf16 unsupported on T4/P100, weekly GPU cap) |

## Changes that only affect speed or bookkeeping (no design change)
- C and G compute their 4-step training rollouts incrementally (cached real-history keys/values for C, carried hidden state for G) instead of recomputing the whole history. They are mathematically identical; `test_incremental_rollout_matches_recompute` checks this in full fp32. Evaluation uses the full recompute. Reason: recomputing needed 6.8 GB (C) and 6.0 GB (G) of GPU memory.
- Retrieval precision is reported against D's full set of k steps, as the brief defines it. Precision against D's covering steps only, and recall of the covering steps, are reported as extra diagnostics.
- Three runs were interrupted by a Windows-update reboot and resumed from their last checkpoint: dec_control_D_s1 (from step 8000), dec_control_E_s1 (4000), dec_control_F_s1 (2000). Checkpoints store model, optimiser, the numpy batch-sampling state, the random-retrieval generator and the torch/CUDA RNG states, so they see the same batches as an uninterrupted run; work since the last checkpoint was redone. Their train time counts the time up to the checkpoint plus the time after the resume. No other run was resumed; the runs killed when switching from 4 to 3 runs at a time were restarted from scratch.
- All timing and VRAM numbers were measured with 3 runs sharing the GPU (RTX 3060 Ti 8 GB), so the train times are comparable between variants but not to a dedicated GPU.
- Robustness fix made during the extension (2026-12-24, no effect on results): if a run fails after training finished (probe or evaluation), a retry now loads `ckpt_final.pt` and goes straight to the probe/evaluation instead of retraining. Probe and evaluation seed themselves, so the numbers are identical. No run has needed it so far.

---

# Part 1: original study (decoder world model, 7 variants × 2 settings × 3 seeds)

All 42 runs finished; none failed. Numbers are mean ± sd over seeds 0, 1, 2. "Free-running" = condition on the 200-step real prefix, then roll the test segment open-loop with the true actions (memory = real prefix latents + the model's own predicted latents). "Teacher-forced" = one-step prediction with real observations up to t. Accuracy = per-cell accuracy of the predicted 7×7 view, in-map cells only (approved change 7). Horizon bins are steps into the test segment.

Category sizes in the revisit test set (in-map cells over the test segments of 500 episodes): in-window 89.4%, memory-resolvable 9.8% (200,823 cells), novel 0.75% (15,321 cells). Novel cells are few, so novel numbers are noisy, especially in the short bins (at horizon 1 there are only ~15 novel cells in total).

## 1.1 Revisit setting, free-running (main result)

Memory-resolvable cells, accuracy (%) by horizon bin:

| variant | 1 | 2–10 | 11–25 | 26–50 | 51–100 | 1–100 |
|---|---|---|---|---|---|---|
| A window | 53.5 ± 0.3 | 37.0 ± 0.3 | 19.9 ± 0.3 | 16.7 ± 1.0 | 13.9 ± 0.6 | 18.1 ± 0.6 |
| B learned retrieval | 65.0 ± 0.2 | 64.2 ± 0.1 | 62.3 ± 0.2 | 61.7 ± 0.2 | 60.1 ± 0.5 | **61.2 ± 0.3** |
| C full history | 62.3 ± 0.4 | 62.3 ± 0.2 | 61.2 ± 0.2 | 61.6 ± 0.4 | 60.7 ± 0.4 | **61.2 ± 0.4** |
| D oracle retrieval | 66.9 ± 0.5 | 64.9 ± 0.1 | 62.8 ± 0.1 | 61.0 ± 0.5 | 59.3 ± 0.6 | **60.8 ± 0.4** |
| E random retrieval | 54.8 ± 0.7 | 46.9 ± 0.7 | 41.1 ± 0.9 | 40.4 ± 0.4 | 38.6 ± 0.7 | 40.4 ± 0.3 |
| F similarity retrieval | 53.6 ± 0.3 | 50.2 ± 0.6 | 39.8 ± 0.4 | 21.2 ± 0.2 | 17.1 ± 0.8 | 24.8 ± 0.4 |
| G GRU | 54.7 ± 0.4 | 39.7 ± 0.1 | 26.1 ± 0.5 | 24.2 ± 0.5 | 22.1 ± 1.2 | 25.2 ± 0.7 |
| *baseline: copy last real obs* | 35.5 | 23.5 | 19.1 | 20.7 | 21.6 | 21.4 |
| *baseline: majority class* | 23.4 | 22.4 | 22.8 | 22.4 | 22.8 | 22.6 |

The same at exact horizons 1 / 10 / 25 / 50 / 100 (memory cells): A 53.5 / 28.9 / 21.1 / 14.2 / 13.3; B 65.0 / 65.0 / 62.5 / 61.6 / 56.7; C 62.3 / 62.7 / 61.4 / 61.8 / 60.2; D 66.9 / 64.1 / 62.6 / 61.2 / 54.6; E 54.8 / 45.0 / 43.0 / 38.5 / 36.2; F 53.6 / 49.2 / 29.6 / 18.6 / 16.3; G 54.7 / 33.6 / 27.7 / 22.1 / 21.4.

Novel and in-window cells, free-running, 1–100 (exact-horizon tables in `results/summary.md`):

| variant | novel | in-window | all in-map |
|---|---|---|---|
| A | 16.5 ± 0.3 | 23.9 ± 1.0 | 23.3 ± 0.9 |
| B | 40.5 ± 0.6 | 60.2 ± 0.1 | 60.2 ± 0.1 |
| C | 40.3 ± 0.3 | 57.5 ± 0.7 | 57.7 ± 0.6 |
| D | 39.5 ± 0.3 | 62.8 ± 1.0 | 62.4 ± 0.9 |
| E | 23.6 ± 0.4 | 38.8 ± 0.9 | 38.8 ± 0.8 |
| F | 25.2 ± 0.3 | 31.9 ± 0.2 | 31.2 ± 0.2 |
| G | 18.1 ± 0.2 | 28.0 ± 0.5 | 27.6 ± 0.5 |
| *copy last real obs* | 20.6 | 21.5 | 21.5 |
| *majority class* | 23.8 | 22.1 | 22.2 |

Plots: `figures/acc_dec_revisit_free_running.png` (accuracy vs horizon, one panel per category, one line per variant), `figures/acc_dec_revisit_teacher_forced.png`.

## 1.2 Revisit setting, teacher-forced one-step accuracy (1–100)

| variant | memory | novel | in-window |
|---|---|---|---|
| A | 55.5 ± 0.1 | 59.2 ± 0.1 | 95.4 ± 0.1 |
| B | 64.5 ± 0.1 | 57.0 ± 0.2 | 95.4 ± 0.1 |
| C | 63.3 ± 0.1 | 55.8 ± 0.3 | 95.2 ± 0.2 |
| D | 65.5 ± 0.1 | 56.9 ± 0.2 | 95.3 ± 0.2 |
| E | 56.6 ± 0.2 | 58.9 ± 0.1 | 94.8 ± 0.0 |
| F | 55.9 ± 0.2 | 58.6 ± 0.2 | 94.8 ± 0.1 |
| G | 56.0 ± 0.0 | 58.8 ± 0.1 | 95.0 ± 0.3 |
| *copy last real obs* | 40.3 | 44.1 | 45.3 |
| *majority class* | 22.6 | 23.8 | 22.1 |

## 1.3 Retrieval diagnostics (revisit, 1–100, mean over seeds)

| variant | mode | share of retrieved items that are real | precision vs D's set | recall of D's covering steps | useful rate* |
|---|---|---|---|---|---|
| B | free-running | 84.3% | 48.0% | 47.1% | 82.5% |
| B | teacher-forced | 100% | 46.9% | 47.3% | 83.4% |
| D | free-running | 78.5% | 100% | 100% | 70.2% |
| E | free-running | 86.3% | 3.5% | 3.5% | 18.5% |
| F | free-running | **22.3%** | 9.8% | 10.2% | 18.2% |
| F | teacher-forced | 100% | 16.8% | 9.7% | 29.8% |

\*useful rate = share of retrieved steps whose view contained at least one in-map memory-resolvable target cell. F's share of real items by horizon bin: 100% (1–10), 77.9% (11–25), 2.5% (26–50), 0.0% (51–100).

## 1.4 Control setting (memory made uninformative by redrawing cells out of view for W steps)

Free-running, 1–100: memory A 16.7 ± 0.4, B 15.5 ± 0.8, C 16.2 ± 1.2, D 16.0 ± 0.2, E 15.4 ± 0.4, F 16.2 ± 0.4, G 16.5 ± 0.6 (majority baseline 22.7, copy-last 17.8). Novel: A 17.4 ± 0.6, B 14.2 ± 0.7, D 16.3 ± 1.1. In-window: A 21.7 ± 1.5, B 21.0 ± 1.9, D 20.9 ± 0.8.
Teacher-forced memory: every variant 41.9–42.3% (A 42.0 ± 0.1, B 42.0 ± 0.1, D 41.9 ± 0.0).
Paired B − A, free-running 1–100: memory −1.2 ± 0.9 pp (per seed −1.2, −2.3, 0.0); novel −3.2 ± 0.3 pp (−3.6, −3.1, −2.9). The control-setting gap-closure ratios in `results/summary.md` divide by a D − A difference that is within seed noise (−0.7 pp), so **they are not meaningful** and should be ignored.

## 1.5 Answers to the brief's questions

**Does the oracle (D) beat the window model (A) on memory-resolvable cells in free-running rollouts?** Yes, by a wide margin: +42.7 ± 0.5 pp over 1–100 (60.8 vs 18.1), growing from +13.4 pp at horizon 1 to +45.4 pp at 51–100. In teacher-forced mode the gap is +10.1 pp. Memory is a real bottleneck for A here. The control setting confirms the gain comes from the content of memory: when memory is made uninformative, D's gain disappears (−0.7 pp, within noise).

**How much of the D − A gap does B close? Does it beat E, F, C and G?**
- B closes all of it in free-running: B − A = +43.1 ± 0.7 pp vs D − A = +42.7 ± 0.5 pp (closure 1.01; 0.86 at horizon 1, 0.97 at 2–10, ≈1.0 after that). In teacher-forced mode B closes 90% (9.1 of 10.1 pp).
- B beats E (+20.8 ± 0.7 pp), F (+36.4 ± 0.1 pp) and G (+36.0 ± 0.8 pp) on memory cells, free-running 1–100, consistently over seeds.
- **B does not beat C on memory cells**: +0.06 ± 0.34 pp (a tie). B is ahead of C on in-window cells (+2.7 ± 0.6 pp) and teacher-forced memory (+1.3 pp), and C is ahead at the longest horizons (exact h = 100: C 60.2 vs B 56.7). With 300-step episodes, full attention over the whole history is as good as selective retrieval; this pilot cannot tell whether selection wins at longer histories (that's the proposed long-history follow-up).
- Caveats on reading this:
  - **D is not a ceiling.** In free-running, B ≥ D from 26 steps on, and at exact horizon 100 D (54.6) is below both B and C. D's indices are fixed by the true trajectory, and as the rollout proceeds 30% of what D retrieves are the model's own generated latents (share real falls to 70% at 51–100). Its greedy cover is also not optimised for prediction (its useful rate, 70%, is below B's 83%).
  - **Precision against the oracle is a weak measure.** B matches D's accuracy while only 48% of its retrieved steps are in D's set. B retrieves different but equally useful steps; precision against D should not be read as retrieval quality.

**Does B lose accuracy on novel cells compared with A?** Not in free-running: B is +24.0 ± 0.9 pp above A on novel cells (caveat found later: this may partly reflect mixing of two latent spaces, see 1.7), because A's rollout drifts into nonsense (below the majority baseline from somewhere between steps 10 and 25 onwards) and B's does not. In **teacher-forced** mode, yes, slightly: B is −2.2 ± 0.2 pp below A on novel cells, and so are the other variants that attend to long memory (C −3.4, D −2.2). This small trade-off is consistent across seeds. It may reflect capacity (the retrieval variants have 4 self-attention layers to A's 5, to match parameters) or attention to memory distracting from the local prediction; this pilot does not separate the two.

**In the control setting, is B no worse than A?** Slightly worse on novel cells, not clearly on memory cells (free-running 1–100). Memory: −1.2 ± 0.9 pp (per seed −1.2, −2.3, 0.0), small and not consistent across seeds. Novel: −3.2 ± 0.3 pp (per seed −3.6, −3.1, −2.9), consistent. In teacher-forced mode B is within 0.6 pp of A (memory 42.0 vs 42.0, in-window 94.0 vs 94.6). Note that in the control setting every variant's free-running accuracy collapses to 15–17% on memory cells, below the majority-class baseline (22.7%), so all models are poor there and the comparison is between failures.

**Does B's advantage grow or shrink with horizon?** It grows: B − A on memory cells is +11.5 pp at horizon 1, +27.3 at 2–10, +42.4 at 11–25, +45.0 at 26–50, +46.2 at 51–100. Most of the growth is A collapsing: A's memory accuracy falls from 53.5% to 13.9%, while B falls only from 65.0% to 60.1% (56.7% at exactly h = 100). B's advantage over C shrinks with horizon and reverses at the end (+2.7 pp at h = 1, −0.7 pp at 51–100).

**Where A falls relative to the trivial baselines.** (Caveat found later: possibly partly caused by mixing two latent spaces, see 1.7.) In free-running mode A falls below both baselines (majority class 22.6%, copy last real observation 21.4%) on memory cells from somewhere between horizons 10 and 25 onwards, and ends at 13.9% (51–100), around the level of guessing by cell-type frequency. G and F end only slightly above the baselines. In teacher-forced mode every model is far above both baselines (A 55.5% vs 40.3% copy-last on memory cells).

## 1.6 Other observations
- **Random retrieval (E) recovers about half of the gap** (40.4% vs A 18.1%, D 60.8%) in free-running, but only +1.1 pp in teacher-forced mode. Random real latents of the same map, placed using their pose, anchor the rollout against drift; the learned scorer adds another +20.8 pp on top.
- **F fails because its memory fills with its own predictions.** Cosine similarity to the current (generated) latent selects generated latents: by 26–50 steps, 97.5% of F's retrieved items are generated, and F's accuracy falls to A's level. This is the hypothesis the proposed F-real follow-up would test directly.
- **The GRU (G) is little better than A** (25.2% vs 18.1% free-running memory), so a compressed recurrent state does not carry the map in this setup.
- **Cost:** B trains ~35% slower than A (102–111 vs 75–85 min with 3 runs sharing the GPU), C ~10% faster than A thanks to the incremental rollouts, D/E/F ~94 min. Peak training VRAM: A 1.70 GB, B 1.92 GB, C 1.65 GB, D/E 1.76 GB, F 1.88 GB, G 1.17 GB.

## 1.7 Limitations
- **Not converged.** All 42 decoder runs were still improving at 15k steps: validation loss fell 2.2–5.1% over the last 3k steps (`results/convergence.md`). The memory-using variants were improving fastest in the revisit setting (B 4.3%, C 4.1–4.5%, D 4.0–4.7% against A 3.1–3.7%), so the gaps between them and A could widen with more training, and the B vs C vs D ordering could change. By the user's decision, the runs were not extended to 30k.
- One environment, one episode length (300 steps), one W and k. Full history (C) is cheap at this length, so the comparison against selective retrieval is not yet tested where it matters.
- Every variant receives pose as input (approved change 1). This makes the retrieval easier: B's query and keys include pose, so B may be doing little more than a position lookup. The proposed B-content follow-up tests this.
- Novel cells are 0.75% of test cells, so novel-cell numbers have large error bars at short horizons.
- **Two latent spaces in free-running rollouts (found after the study; Part 4.4, section 2.6 e).** In the decoder version
  a prediction z-hat = head(h_t) is appended to the history as it is, and nothing trains it to match the encoder's
  latent of the same frame. Measured on the final checkpoints, z-hat is nearly as far from the real latent of the
  same frame as two unrelated frames are (cos 0.46-0.49; G 0.29), and the decoder reads real latents at only 57-60%
  cell accuracy (G 45%). So in free-running rollouts the window and memory mix real latents (prefix) with z-hat
  (generated steps), and the model was trained on such mixed histories only through 4-step rollouts. Two results may
  be partly caused by this: **A's free-running collapse below the trivial baselines** (A's window fills with z-hat
  after 16 steps, a space it saw only briefly in training), and **B's free-running advantage on novel cells** (B keeps
  attending to real prefix latents, which keeps part of its input in the familiar space; that advantage may then
  reflect latent-space familiarity as well as memory content). Pose input may have helped B bridge the two spaces:
  its retrieval query and keys include pose, which is identical for real and generated steps, while the latents are
  not. The comparison between variants is still like-for-like (every variant has the same mixing), but these two
  conclusions are flagged as possibly confounded. A grid rerun of A, B, D with a latent-matching loss is proposed
  (GRID_LATENT_MATCH_PROPOSAL.md) to check which conclusions survive.
- 3 seeds. Seed-to-seed spread is small (mostly < 1 pp), but 3 seeds cannot detect rare failure modes.

## 1.8 Assessment
There is a clear signal: in free-running rollouts, retrieving real past latents is the difference between a rollout that keeps the map (≈61% on memory-resolvable cells at 1–100 steps) and one that degrades to below trivial baselines (A, G). A learned scorer matches the heuristic oracle and clearly beats random and similarity retrieval. But at this history length it only ties full-history attention, and it pays a small teacher-forced cost on novel cells and in the control setting. The pilot therefore supports the narrower claim "access to real past latents is what prevents drift", not yet "learned *selective* retrieval beats the alternatives". That justifies a larger study only if it targets the open questions:
1. **Longer histories** (e.g. 1000-step prefix), where full attention becomes expensive and selection may matter: A, B, C, D with accuracy, VRAM and time per step.
2. **B-content**: B without pose in the retrieval query/keys, to test whether retrieval works beyond a position lookup.
3. **F-real**: similarity retrieval restricted to real latents, to confirm the pollution explanation.
4. **Train longer** (or until the convergence criterion is met) before drawing conclusions about B vs C vs D.
5. A **standard benchmark** with published numbers (Memory Maze; draft plan in `MEMORY_MAZE_PLAN.md`).

---

# Part 2: JEPA-style and JEDI-like extension (A, B, D, E; revisit; 3 seeds)

"JEDI-like" here means **a predictor with a diffusion head** (user's wording), not a reimplementation of any published JEDI model. All 24 runs finished; none failed. Same data, splits, seeds (0, 1, 2), 15k steps, optimiser and evaluation as Part 1 (revisit setting only, approved change 2).

**How these models are read out.** Neither architecture has a pixel/cell decoder: they predict the latent of the next observation as produced by an EMA target encoder (stop-gradient), with a variance–covariance regulariser against collapse. To score cells, a probe (MLP, 4000 steps, batch 2048, lr 1e-3) is trained *after* the world model on frozen target-encoder latents of real training observations, then applied to the predicted latents (approved change 5). On real latents of test-segment observations this probe reads 97–98% of cells correctly in every run, so the readout is not the bottleneck (it bounds what the tables can show at ≈97–98%). Because the readout differs from the decoder's, absolute numbers should not be compared across architectures; compare variants within an architecture.

## 2.1 JEPA-style (EMA target latents + VC regulariser; online encoder trained, never frozen)

Free-running, memory-resolvable cells (%):

| variant | 1 | 2–10 | 11–25 | 26–50 | 51–100 | 1–100 | per seed (1–100) |
|---|---|---|---|---|---|---|---|
| A window | 51.0 ± 1.7 | 35.7 ± 0.7 | 20.9 ± 0.0 | 20.3 ± 0.8 | 16.0 ± 1.2 | 20.1 ± 0.9 | 19.2 / 19.7 / 21.3 |
| B learned retrieval | 65.1 ± 5.3 | 62.0 ± 5.0 | 58.5 ± 3.8 | 56.8 ± 3.1 | 58.1 ± 3.6 | **58.3 ± 3.7** | 55.2 / 63.5 / 56.2 |
| D oracle retrieval | 77.5 ± 0.6 | 73.4 ± 0.5 | 68.2 ± 0.3 | 64.9 ± 0.8 | 68.1 ± 0.5 | **68.0 ± 0.5** | 68.5 / 67.2 / 68.2 |
| E random retrieval | 51.5 ± 1.2 | 43.8 ± 0.1 | 40.0 ± 0.7 | 41.8 ± 0.6 | 41.0 ± 0.8 | 41.5 ± 0.6 | 42.1 / 41.7 / 40.6 |
| *copy last real obs* | 35.5 | 23.5 | 19.1 | 20.7 | 21.6 | 21.4 | |
| *majority class* | 23.4 | 22.4 | 22.8 | 22.4 | 22.8 | 22.6 | |

Exact horizons 1 / 10 / 25 / 50 / 100 (memory): A 51.0 / 28.8 / 22.5 / 18.3 / 15.1; B 65.1 / 62.9 / 58.0 / 57.0 / 57.3; D 77.5 / 73.7 / 66.0 / 67.9 / 67.7; E 51.5 / 43.3 / 43.6 / 39.8 / 39.9.

Other categories, 1–100 (free-running | teacher-forced):

| variant | memory TF | novel FR | novel TF | in-window FR | in-window TF |
|---|---|---|---|---|---|
| A | 53.0 ± 1.3 | 17.2 ± 1.1 | 56.2 ± 1.4 | 24.4 ± 1.1 | 91.9 ± 0.3 |
| B | 62.2 ± 3.9 | 39.0 ± 1.6 | 53.9 ± 0.0 | 54.1 ± 3.4 | 90.3 ± 0.2 |
| D | 71.9 ± 0.5 | 39.9 ± 0.6 | 55.4 ± 0.1 | 67.0 ± 0.2 | 90.3 ± 0.1 |
| E | 54.1 ± 0.6 | 23.4 ± 0.6 | 56.0 ± 0.9 | 41.0 ± 1.2 | 90.0 ± 0.1 |

Retrieval (B, free-running 1–100): 85.4% of retrieved items real, precision vs D's set 27.5%, recall of D's covering steps 28.8%, useful rate 76.9% (decoder B: 48.0%, 47.1%, 82.5%).

**Does B close the gap to D?** Mostly, not fully. Free-running memory 1–100: D − A = +47.9 ± 1.0 pp, B − A = +38.2 ± 3.9 pp, closure 0.80 (0.53 at horizon 1, 0.70 at 2–10, 0.80–0.82 after). D − B = +9.7 ± 4.2 pp, positive in all three seeds. Teacher-forced the closure is only 0.49 (B − A +9.2 of D − A +18.9 pp). B clearly beats random retrieval (B − E = +16.8 ± 3.7 pp free-running). **B is unstable across seeds here**: seed 1 reaches 63.5% while seeds 0 and 2 reach 55–56%. Seed 1 also has a lower final validation loss (0.252 vs 0.27 teacher-forced latent loss), but its retrieval precision is not higher (25.9% vs 28.3%), so I can't attribute the difference to better selection. With 3 seeds and unconverged training this spread is a caveat on the B number, not on its sign.

Drift trade-off: as for the decoder, B is better than A on novel cells in free-running (+21.8 ± 2.0 pp) and slightly worse teacher-forced (−2.3 ± 1.4 pp; D −0.7, E −0.2).

## 2.2 JEDI-like: a predictor with a diffusion head (the denoiser is conditioned on the predictor's features from the window, plus retrieved latents for B/D/E; JEPA-style target; trained end to end)

The predictor's output conditions a denoiser (MLP, 1.6M parameters, predicts the clean latent; cosine schedule with 1000 training steps; 50-step deterministic DDIM at evaluation, approved change 4). At evaluation 8 futures are sampled per rollout, each rolled out on its own; memory receives that sample's own generated latents. Main table = **per-sample accuracy** (each of the 8 samples scored separately, then averaged).

Free-running, memory-resolvable cells, per-sample accuracy (%):

| variant | 1 | 2–10 | 11–25 | 26–50 | 51–100 | 1–100 | per seed (1–100) |
|---|---|---|---|---|---|---|---|
| A window | 36.0 ± 0.4 | 22.8 ± 0.3 | 16.6 ± 0.4 | 15.8 ± 0.1 | 15.2 ± 0.2 | 16.5 ± 0.2 | 16.6 / 16.3 / 16.7 |
| B learned retrieval | 40.6 ± 0.6 | 35.9 ± 1.5 | 34.4 ± 1.8 | 34.8 ± 1.5 | 34.5 ± 1.6 | **34.8 ± 1.6** | 34.3 / 36.9 / 33.2 |
| D oracle retrieval | 52.5 ± 0.9 | 44.4 ± 0.2 | 40.7 ± 0.3 | 37.2 ± 0.4 | 39.4 ± 0.6 | **39.7 ± 0.4** | 39.3 / 40.3 / 39.5 |
| E random retrieval | 37.1 ± 0.6 | 26.5 ± 0.9 | 22.8 ± 0.8 | 23.1 ± 1.1 | 22.8 ± 1.2 | 23.4 ± 1.0 | 23.5 / 24.6 / 22.1 |
| *copy last real obs* | 35.5 | 23.5 | 19.1 | 20.7 | 21.6 | 21.4 | |
| *majority class* | 23.4 | 22.4 | 22.8 | 22.4 | 22.8 | 22.6 | |

Exact horizons 1 / 10 / 25 / 50 / 100 (memory, per-sample): A 36.0 / 18.7 / 16.6 / 15.1 / 15.0; B 40.6 / 35.3 / 35.7 / 34.5 / 34.0; D 52.5 / 43.0 / 38.5 / 38.2 / 38.1; E 37.1 / 24.3 / 24.4 / 22.8 / 22.2.

Both versions of the sample mean, and the spread between samples (free-running, 1–100):

| variant | memory: per-sample | memory: probe(mean of 8 latents) | memory: mean of 8 probe distributions | spread, memory | spread, novel | spread, in-window |
|---|---|---|---|---|---|---|
| A | 16.5 ± 0.2 | 16.2 ± 0.2 | 18.4 ± 0.3 | 82.7 ± 0.2 | 82.8 ± 0.0 | 80.2 ± 0.3 |
| B | 34.8 ± 1.6 | 45.7 ± 2.1 | 44.0 ± 1.6 | 66.3 ± 1.7 | 70.6 ± 3.1 | 69.3 ± 2.2 |
| D | 39.7 ± 0.4 | 51.3 ± 0.9 | 50.1 ± 0.4 | 63.1 ± 0.5 | 69.3 ± 0.4 | 64.3 ± 1.4 |
| E | 23.4 ± 1.0 | 30.2 ± 2.2 | 29.8 ± 1.6 | 78.4 ± 0.8 | 81.1 ± 0.1 | 77.4 ± 0.8 |

Spread = share of sample pairs that predict a different cell type for the same cell (0 = all 8 samples agree). Per-sample accuracy varies little between the 8 samples (sd ≤ 1.1 pp at 1–100), but the samples disagree on most individual cells.

Other categories, 1–100, per-sample (free-running | teacher-forced):

| variant | memory TF | novel FR | novel TF | in-window FR | in-window TF |
|---|---|---|---|---|---|
| A | 38.7 ± 0.3 | 16.4 ± 0.1 | 41.9 ± 0.4 | 19.3 ± 0.3 | 83.4 ± 0.9 |
| B | 42.4 ± 0.8 | 25.4 ± 2.3 | 40.0 ± 0.4 | 32.8 ± 2.0 | 81.4 ± 0.5 |
| D | 50.4 ± 0.1 | 27.3 ± 0.2 | 39.8 ± 0.2 | 38.7 ± 1.1 | 81.8 ± 0.4 |
| E | 39.5 ± 0.3 | 17.9 ± 0.3 | 40.4 ± 0.2 | 24.3 ± 1.2 | 81.6 ± 0.7 |

Retrieval (B, free-running 1–100): 86.1% real, precision vs D's set 20.8%, recall of D's covering steps 30.4%, useful rate 75.9%.

**Does B close the gap to D?** Partly. Per-sample, free-running memory 1–100: D − A = +23.2 ± 0.6 pp, B − A = +18.2 ± 1.7 pp, closure 0.79 (0.27 at horizon 1, rising to 0.80–0.89 after 25 steps); D − B = +4.9 ± 1.2 pp, positive in every seed. With the sample means the closure is similar: 0.84 for probe(mean latent) (B − A +29.5, D − A +35.1 pp) and 0.81 for the mean of probe distributions (+25.6 of +31.7 pp). Teacher-forced, B closes only 31% (B − A +3.7 of D − A +11.7 pp). B beats E by +11.4 ± 0.6 pp.

**JEDI-like is the weakest architecture here.** Per-sample free-running accuracy on memory cells is about half the decoder's for B and D (34.8 / 39.7 vs 61.2 / 60.8), and its teacher-forced memory accuracy for A (38.7%) is *below* the copy-last baseline (40.3%). Single samples are noisy (high spread); averaging the 8 samples recovers 9–12 pp for B and D but not for A. Retrieval reduces the spread (B 66%, D 63% vs A 83% on memory cells), i.e. the samples agree more when the model has relevant memory. In-window teacher-forced accuracy (81–83%) is well below the decoder and JEPA (90–95%), so the diffusion head loses information even one step ahead. This may be a property of this small MLP denoiser and 15k steps rather than of the approach; I did not tune it (rule 3).

Plots: `figures/acc_jepa_revisit_{free_running,teacher_forced}.png`, `figures/acc_jedi_revisit_{free_running,teacher_forced}.png`, `figures/jedi_spread_revisit.png`.

## 2.3 Summary across architectures: does B close the gap to D?

| architecture | D − A (FR memory, 1–100) | B − A | closure (FR) | D − B (pp, seed sd) | closure (TF) |
|---|---|---|---|---|---|
| decoder | +42.7 | +43.1 | **1.01** | −0.4 ± 0.7 | 0.90 |
| JEPA-style | +47.9 | +38.2 | **0.80** | +9.7 ± 4.2 | 0.49 |
| JEDI-like (per-sample) | +23.2 | +18.2 | **0.79** | +4.9 ± 1.2 | 0.31 |

In the decoder version learned retrieval matches the oracle. In the JEPA-style and JEDI-like versions it does not: it closes about 80% of the gap in free-running rollouts and only 30–50% teacher-forced, and its overlap with the oracle's choices is lower (precision vs D's set 27.5% JEPA, 20.8% JEDI, 48.0% decoder). One plausible reason, not tested here: the decoder's per-cell reconstruction loss gives the retrieval scorer a sharper signal about which past views contain the cells being predicted than a latent-prediction loss does. In all three architectures B beats random retrieval by a wide margin, B stays above the trivial baselines at long horizons while A falls below them, and B costs 1.9–2.3 pp on novel cells teacher-forced.

Note the oracle itself is relatively stronger in the JEPA-style model (D 68.0% vs decoder D 60.8%, with the readout caveat above), so the JEPA-style D sets a higher bar.

## 2.4 Cost (revisit, 3 runs sharing the GPU)

| architecture | variant | train min | eval min | peak train VRAM | total trainable params |
|---|---|---|---|---|---|
| JEPA | A / B / D / E | 79–87 / 105–113 / 90–97 / 90–94 | 0.3–0.6 | 1.70 / 1.99 / 1.76 / 1.76 GB | 3.02M / 3.00M / 2.90M / 2.90M |
| JEDI | A / B / D / E | 92–99 / 115–122 / 101–107 / 93–108 | 2.4–5.8 | 1.76 / 2.05 / 1.82 / 1.82 GB | 4.59M / 4.57M / 4.48M / 4.48M |

Parameter counts exclude the EMA target encoder (a non-trained copy) and the evaluation probe. JEDI's count includes the 1.6M-parameter denoiser. The two shortest JEDI evaluations (B s2, E s2) ran with fewer jobs sharing the GPU at the end of the queue.

## 2.5 Limitations specific to the extension
- Not converged: validation loss still fell 1.8–3.6% (JEPA) and 2.9–3.7% (JEDI) over the last 3k steps; 63 of all 66 runs exceed the 2% criterion (the three that don't are JEPA A s0/s2 and E s2, at 1.8–2.0%).
- Readout by a post-hoc probe, so absolute accuracies are not comparable with the decoder's.
- JEPA-B seed spread (55–64%) is large; more seeds would be needed to pin down the JEPA closure.
- Design details of the extension that I chose and that were not separately approved: VC regulariser weights (variance 1.0, covariance 0.04), EMA momentum 0.996 → 1.0 (cosine), LayerNorm without affine parameters on the encoder output (JEPA/JEDI only), the denoiser predicting the clean latent rather than the noise, and the probe recipe (4000 steps, batch 2048, lr 1e-3). They are identical for every variant within an architecture.

## 2.6 Diagnostics (evaluation only, no retraining; requested by the user)

**EMA note.** The target encoder's momentum follows a cosine schedule from 0.996 to 1.0, so by the end of training
the target encoder no longer updates: it is frozen at the end. That can widen any gap between online and target
latents (the online encoder keeps learning, the target does not).

**(a) Online vs target encoder, same real observations, final checkpoint** (pilot/diag_latent.py,
results/diag_latent.json). Cosine similarity 0.997-0.998, L2 distance 0.68-0.89 in every JEPA and JEDI run. For
scale: latent norm 11.31, L2 between latents of different observations 15.98. The two encoders are nearly
identical.

**(b) Share of real (not generated) items among B's retrievals in free-running rollouts**: decoder 84.3%, JEPA
85.4%, JEDI 86.1%. B draws on real prefix memories at the same rate in all three architectures.

**(c) Re-evaluating A, B and D with every real step (window and memory) encoded by the target encoder**, so memory
holds one latent space (pilot/diag_closure.py). B's closure of the A-D gap, before -> after:

| | free-running | teacher-forced |
|---|---|---|
| JEPA | 0.80 -> 0.80 | 0.49 -> 0.49 |
| JEDI (per sample) | 0.79 -> 0.79 | 0.31 -> 0.31 |

Per-seed accuracies change by at most 0.1 pp. Teacher-forced memory is entirely real latents, yet teacher-forced
closure is the lowest; so mixing online and target latents is not why B falls short of D in these architectures.

**(d) JEDI sample spread (8 samples, one-step teacher-forced).** Mean pairwise L2 between samples 7.5-8.3; sample
to real target 7.8-8.6; mean of the 8 samples to target 5.9-6.6; between different observations 15.96. Cell
disagreement between samples: memory cells 63-83% free-running; teacher-forced 18-20% in-window and 50-60%
memory. The samples are **not** nearly identical: the diffusion head does use the noise, and its samples are too
spread out (each sample is about half as far from the target as an unrelated observation), not collapsed.

**(e) Decoder version: predicted vs real latents (z-hat vs z).** See Part 4.4: on the grid, a one-step prediction
z-hat = head(h_t) is nearly as far from the real latent of the same frame as two unrelated frames are
(cos 0.46-0.49; G 0.29), and the decoder reads real latents at only 57-60% cell accuracy. Free-run histories
and B's memory therefore mix two latent spaces in the decoder version too; retrieval still matched the oracle.

---

# Answers to the five questions asked before reading the results

**1. Every way the runs differ from the prompt.** Not "none". Approved changes: 0–11 in the table at the top (pose as input; in-map categories and oracle; 15k steps without reaching convergence; trivial baselines; JEPA/JEDI scope; JEDI rollout loss, schedule and sampler; probe readout; 3 runs at a time on this PC). Not separately approved, listed for completeness:
- (a) JEPA/JEDI design details listed in 2.5 (regulariser weights, EMA schedule, encoder-output LayerNorm, x0-prediction, probe recipe). Also: the JEDI denoiser is conditioned on the predictor's output features (the transformer that reads the window and, for B/D/E, cross-attends to the retrieved latents), not on the raw window and retrieved latents directly.
- (b) C and G use incremental training rollouts, which are mathematically identical (tested).
- (c) Three decoder control runs resumed from checkpoints after a reboot (D s1 from step 8000, E s1 from 4000, F s1 from 2000), with optimiser and RNG states restored.
- (d) A robustness change to `pilot/train.py` at 07:03 IST on Dec 24 (a retry after a finished training goes straight to evaluation). Three JEPA seed-0 runs (A, B, D) started under the old code, all others under the new; no run used the new path, so the computation is identical.
- (e) All timings were measured with 3 runs sharing one GPU.
- (f) Total parameter counts differ between architectures (decoder 3.35–3.46M, JEPA 2.90–3.02M, JEDI 4.48–4.59M, all within the 1–5M range); within an architecture, variants are matched to within 5%.

**2. Encoder trainable parameters, and whether the encoder changed.** Every run, every variant and architecture: **442,560 trainable encoder parameters** (`requires_grad=True`; nothing frozen). Relative L2 change of the encoder weights between `ckpt_init.pt` (step 0) and `ckpt_final.pt` (step 15,000), per variant (range over 3 seeds):

| architecture | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| decoder, revisit | 2.36–2.39 | 2.41–2.50 | 2.41–2.43 | 2.48–2.58 | 2.39–2.41 | 2.40–2.45 | 2.29–2.31 |
| decoder, control | 2.30–2.32 | 2.24–2.37 | 2.28–2.32 | 2.30–2.41 | 2.30–2.36 | 2.26–2.39 | 2.28–2.33 |
| JEPA-style | 1.70–1.71 | 1.68–1.69 | – | 1.68–1.69 | 1.69–1.70 | – | – |
| JEDI-like | 1.58–1.59 | 1.58–1.59 | – | 1.58–1.59 | 1.58 | – | – |

(Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ of the trained (online) encoder; values above 1 mean the weights moved further than their initial norm. For JEPA/JEDI the EMA target encoder is a non-trained copy that follows the online encoder and is not counted.)

**3. Same data, steps, optimiser and seeds.** Yes. Every run of a setting used the same files (`data/revisit_{train,val,test}.npz` or `data/control_*`; 4000 / 200 / 500 episodes), 15,000 steps, AdamW (lr 3e-4, betas 0.9/0.95, wd 0.05, warm-up 1000, cosine to 10%, clip 1.0, bf16), batch 32 episodes, and seeds 0, 1, 2 (`RECIPE` in `pilot/train.py`; recorded in every `result.json` → `meta.recipe`, `meta.steps`, `meta.seed`).

**4. Free-running fed the model its own predictions, with no ground-truth leakage.** Yes. In free-running mode only the 200 prefix observations are encoded; for each of the 100 test steps the model's predicted latent is appended to the window and to memory, and only the true actions and poses (which follow from the actions alone; approved change 1) are given. `test_free_running_ignores_test_segment_observations` replaces every observation after the prefix with observations from a different episode and checks that every predicted latent is unchanged (and, as a sanity check, that changing one prefix observation does change them), for all 7 variants × 3 architectures. The retrieval logs confirm generated latents were used: the share of real retrieved items drops below 100% after the prefix (e.g. decoder F: 0% real at 51–100 steps).

**5. Retrieval and oracle future-leakage tests.** All passed. The suite was rerun on the final code after all runs finished (`logs/stage2_tests_final.log`, 89 passed); the relevant lines, copied from the log:

```
tests/test_env.py::test_no_blocked_moves_pose_follows_actions[revisit] PASSED
tests/test_env.py::test_oracle_only_uses_steps_older_than_window[revisit] PASSED
tests/test_env.py::test_no_blocked_moves_pose_follows_actions[control] PASSED
tests/test_env.py::test_oracle_only_uses_steps_older_than_window[control] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-A] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-B] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-C] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-D] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-E] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-F] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[dec-G] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-A] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-B] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-C] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-D] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-E] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-F] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jepa-G] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-A] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-B] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-C] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-D] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-E] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-F] PASSED
tests/test_models.py::test_no_future_leakage_teacher_forced[jedi-G] PASSED
tests/test_models.py::test_window_is_strict[dec-A] PASSED
tests/test_models.py::test_window_is_strict[dec-B] PASSED
tests/test_models.py::test_window_is_strict[dec-D] PASSED
tests/test_models.py::test_window_is_strict[dec-E] PASSED
tests/test_models.py::test_window_is_strict[dec-F] PASSED
tests/test_models.py::test_retrieval_candidates_and_early_steps[B] PASSED
tests/test_models.py::test_retrieval_candidates_and_early_steps[D] PASSED
tests/test_models.py::test_retrieval_candidates_and_early_steps[E] PASSED
tests/test_models.py::test_retrieval_candidates_and_early_steps[F] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-A] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-B] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-C] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-D] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-E] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-F] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[dec-G] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-A] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-B] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-C] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-D] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-E] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-F] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jepa-G] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-A] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-B] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-C] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-D] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-E] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-F] PASSED
tests/test_models.py::test_free_running_ignores_test_segment_observations[jedi-G] PASSED
======================== 89 passed in 115.68s (0:01:55) ========================
```
`test_window_is_strict` runs only on the decoder variants; the predictors (window, retrieval, oracle, random, similarity) are the same classes for all three architectures (`build_predictor` in `pilot/models.py` does not depend on the architecture), and the teacher-forced leakage and free-running tests above cover all 21 architecture × variant pairs.

---

# Reproduction

- Environment: Python 3.12.3, torch 2.11.0+cu128 (CUDA 12.8), numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0; RTX 3060 Ti 8 GB under WSL2 (Ubuntu 24.04), NVIDIA driver 621.01. No torch.compile (nvcc unavailable).
- One command per stage (see README.md):
  - Stage 1 data: `scripts/stage1_data.sh`
  - Stage 2 tests: `scripts/stage2_tests.sh` (89 tests, all passed before training, `logs/stage2_tests.log`, and again on the final code, `logs/stage2_tests_final.log`)
  - Stage 3 smoke: `STEPS=1000 scripts/stage3_smoke.sh`
  - Stage 4 full runs: `STEPS=15000 PAR=3 scripts/stage4_full.sh`
  - Stage 5 tables/plots/convergence: `scripts/stage5_report.sh`
- Seeds: training seeds 0, 1, 2 (batch sampling `numpy.default_rng(seed)`, model init `torch.manual_seed(seed)`, random retrieval generator `seed + 4242`, probe `seed + 777`, evaluation `10000 + seed` / `20000 + seed`, validation loss fixed 54321 / 12345). Data: train episodes use env seeds 0–3999, val 1,000,000+, test 2,000,000+ (separate maps).
- Training recipe (identical for every variant, `pilot/train.py` RECIPE): 15,000 steps; batch 32 episodes × 32 teacher-forced targets + 4 rollout starts × 4-step rollouts per episode; AdamW lr 3e-4, betas (0.9, 0.95), weight decay 0.05 (not on biases/norms), 1000-step linear warm-up then cosine to 10%, gradient clip 1.0, bf16 autocast; W = 16, k = 8.
- Models: latent 128, model width 192, 4 heads, RoPE. Encoder (442,560 trainable parameters, never frozen) and decoder (441,927) are shared by all variants. Predictor parameters: A 2,554,560 (5 layers + pad MLP), B 2,536,256, C 2,554,560, D/E/F 2,437,440, G 2,512,056; totals 3.35–3.46M.
- JEPA/JEDI: the encoder adds a LayerNorm without affine parameters on its output; EMA target encoder (momentum 0.996 → 1.0, cosine); VC regulariser variance 1.0, covariance 0.04; JEDI denoiser MLP (hidden 256, 3 adaLN blocks, 1.6M parameters) predicting the clean latent, cosine ᾱ schedule with 1000 steps, 50-step DDIM (η = 0), 8 samples at evaluation; probe 4000 steps, batch 2048, lr 1e-3 on frozen target-encoder latents.
- Encoder training check: every run's encoder changed substantially between `ckpt_init.pt` and `ckpt_final.pt` (relative L2 change: decoder 2.24–2.58, JEPA 1.68–1.71, JEDI 1.58–1.59; per-run values in `results/summary.md`).
- Stage 4 was driven by `scripts/autopilot.sh` after the first launch (it waited for `stage4_full.sh`, reran anything unfinished, then ran Stage 5); logs in `logs/stage4_*.log`, `logs/autopilot.log`, per-run logs in `logs/runs/`.

# Part 3: Follow-ups (approved 2026-12-24)

## 3.1 F-real: similarity retrieval restricted to real prefix steps (evaluation only)
F's candidates restricted to real (prefix) steps in free-running rollouts; same checkpoints
(result_freal.json in runs/dec_*_F_s*). Revisit, free-running, memory cells 1-100: F 24.8% -> F-real
39.9 ± 1.1%, about equal to random retrieval E (40.4%) and far below learned retrieval B (61.2%). By horizon bin
53.6 / 50.2 / 42.3 / 37.0 / 38.2. Novel 30.6%, in-window 46.3%. Precision against D's set 11.4%, useful-retrieval
rate 29.5%. Control setting unchanged (16.4%). Teacher-forced F-real equals F exactly (all candidates are real
there), as it should. So F's weakness in free-running was partly retrieving its own generated steps, but even
restricted to real memories, raw latent similarity is no better than random choice.

## 3.2 B-content: B without pose in its retrieval query and keys (3 seeds x revisit/control; done 25 Dec 02:01 IST)
Same recipe, 15k steps; pose still enters the window and memory tokens, only the scorer's query (z_t + a_t) and keys
(z_j) are pose-free. Full tables: `results/bcontent.md` (`scripts/bcontent_report.py`). Revisit, memory cells,
horizons 1-100, mean ± std over 3 seeds:

| | free-running | teacher-forced | precision vs D's set (FR) | useful rate = precision vs covering set (FR) | share real (FR) |
|---|---|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 56.2 ± 0.1 | 2.8 ± 0.7 | 19.9 ± 2.3 | 98.7 |
| B (pose) | 61.2 ± 0.3 | 64.5 ± 0.1 | 48.0 ± 3.0 | 82.5 ± 0.6 | 84.3 |
| A window | 18.1 ± 0.6 | 55.5 ± 0.1 | - | - | - |
| D oracle | 60.8 ± 0.4 | 65.5 ± 0.1 | 100 | 70.2 | 78.5 |
| E random | 40.4 ± 0.3 | 56.6 ± 0.2 | 3.5 | 18.5 | 86.3 |
| E-real (random, real items only) | 42.0 ± 0.5 | - | - | - | 100 |

Paired per-seed differences, free-running memory 1-100: B without pose − E: -4.2 / -5.8 / -3.1; − E-real: -5.7 /
-6.7 / -5.4; − A: +18.9 / +15.6 / +19.2; − B: -24.2 / -26.5 / -24.8. Teacher-forced − E: -0.0 / -0.4 / -0.7.
Control setting: all of B without pose, B, A, D, E within 15.2-16.7% free-running (memory uninformative), as expected.

**Interpretation.**
- Without pose, learned retrieval is no better than random: it is slightly worse than E in every seed, free-running
  and teacher-forced, and its precision against D's set (2.3-2.8%) is below chance (3.5%).
- Its large gain over A (+17.9 pp) disappears entirely against E-real. All of it comes from having some real
  memories in the context, not from choosing them.
- So in the original study, B's advantage over E (+20.8 pp) relies on pose in the retrieval query and keys.
- The scores are nearly flat. Entropy over all candidates is 0.83-0.84 (B: 0.26), and over the selected 8 it is 0.995
  (B: 0.61). Mean top-1 probability is 0.027 (B: 0.49). The softmax weights are almost uniform, so the predictor
  gets little gradient signal about which item mattered.
- Why it is below random, not just at random: the frozen-checkpoint study (3.4) shows its own picks cover only 26-33%
  of the target's memory cells (weighted coverage), against 55% for random picks. Measured joint coverage over all
  targets agrees: 41% free-running and 31% teacher-forced, against 55% for E. So its 8 items show less of the target
  together than 8 random ones. It also tends to pick prefix steps (98.7% real share), which by itself should help
  (E-real beats E by 1.6 pp), but the low coverage costs more. (Corrected 25 Dec after measuring redundancy: its picks
  are more similar to each other than D's in teacher-forced mode, cosine 0.42-0.50 against 0.32-0.35, but not
  consistently in free-running, 0.32-0.44 against 0.32-0.34. Low coverage is the established cause; overlap is only
  partly supported.)
- The latents do contain the information. A scorer trained directly on the frozen latents finds covering steps 60%
  of the time (random 18.5%). The failure is in the end-to-end learning signal, not in the representation.

**Interaction with the z-hat gap (4.4).**
- Free-running feeds generated latents z-hat back, and on the grid these lie far from encoder latents (cosine about
  0.47). Without pose, the free-run query is built from z-hat while the keys of the prefix are real z, so content
  matching gets harder after the prefix.
- B with pose avoids this, because the pose part of the query is exact whatever the latent.
- But the z-hat gap is not the main cause here. B without pose is already at chance in teacher-forced mode (precision
  2.3%, equal to E on accuracy), where queries are real latents.
- The extra free-running deficit against E (-4.3 pp, against -0.4 pp teacher-forced) is consistent with the gap
  making a poor scorer slightly worse. It is also consistent with low coverage compounding over the rollout.
  These results cannot separate the two. The planned grid latent-matching rerun (A, B, D, B without pose with option
  3) would test the first.
## 3.3 Long history (41x41 map, 1,000-step prefix, 25 age buckets; A, B, C, D): moved to after Memory Maze (user, 25 Dec)

## 3.4 Approved follow-ups on retrieval without pose (user, 25 Dec 2026, about 00:45 IST)
**B-nopose-supervised (Bs, diagnostic).** B without pose plus a ranking loss with weight 1 on detached inputs (only
the scorer qnet/knet is trained by it). Positives = the covering set (every past step j <= t-W that shows at least
one in-map memory cell of the target view), weighted by the share of target memory cells each step shows; soft-target
cross-entropy. Only targets with at least one covering step count. Scorer design chosen from the frozen-checkpoint
study (below): query MLP from the current pose-free token (z_t, a_t), key MLP from the memory step, i.e. the same
design as B without pose. Report: precision against the covering set and D's set, useful-retrieval rate, with E on
the same measures. 3 seeds, revisit, after B-content and before the retrieval fixes.

**Frozen-checkpoint scorer study (CPU).** Scorer designs trained on the frozen B-without-pose checkpoints with the same
covering-set target, evaluated on held-out test episodes (teacher-forced test segment). Designs: current-latent query
(linear, MLP), mean-pooled window query, h_t query (carries pose, flagged), neighbour keys (j-2..j+2), and the B-ctx
query (MLP over [current pose-free token ; learned attention-pool over the window's pose-free tokens]).
Results: `results/scorer_probe_s{0,1,2}.json`.

**Retrieval fixes, each one change relative to B without pose** (grid, decoder, revisit, 3 seeds, same recipe):
- B-soft2hard (Bh): approved as designed. During training the predictor attends over all valid candidates for the
  first 20% of steps (bias log softmax(scores) + log(number kept), so uniform scores give C-like attention), then
  the number kept falls geometrically to 8 between 20% and 50%, then hard top-8 exactly like B; evaluation hard top-8.
- B-util (Bu): the scorer is also trained on predictive utility. Each step, up to 4 teacher-forced targets per episode
  whose next view has at least one in-map memory cell (user change) and at least 16 candidates; candidates = the
  scorer's top 8 + 8 random other valid candidates; u_j = CE(no memory) - CE(memory = {j}) with the current model,
  no gradient (CE = mean per-cell cross-entropy of the decoded next view; the single item gets bias 0);
  target p = softmax(u / tau), tau = max(std of u over the 16, tau_min) (user change); loss KL(p || softmax(scores
  on detached inputs over the 16)), weight 1, trains only qnet/knet. The usual end-to-end gradient into the scorer
  stays. Warm-up (user change): the loss starts once memory is used, see the proposed values below. Mean utility,
  best-of-16 utility, the std and the share of floored targets are logged every 100 steps.
- B-ctx: on hold; runs only if its frozen-study query beats the current design by more than the seed spread,
  reported first. Frozen study, 3 seeds (precision against the covering set / against D's set / weighted coverage):

  | | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | current design | 60.7 / 22.9 / 79.7 | 60.4 / 22.4 / 79.2 | 60.0 / 22.6 / 78.8 |
  | B-ctx | 61.3 / 21.8 / 79.3 | 61.1 / 21.4 / 78.8 | 60.7 / 21.8 / 78.6 |

  B-ctx gains +0.6 / +0.7 / +0.7 pp in covering-set precision. The current design's seed spread is 0.35 pp (std),
  or 0.7 pp (range). But B-ctx is lower in all 3 seeds on precision against D's set (-0.8 to -1.1 pp) and on
  weighted coverage (-0.2 to -0.4 pp). **User (25 Dec): B-ctx is left out of the grid runs.**
- B-ctxkey: dropped (frozen study: no gain at 2.6x the scorer's cost).
- Success criterion (revised by the user, 25 Dec; applies to B-util, B-soft2hard, B-ctx and B-best): a fix "helps"
  only if it beats **E-real** (random real memories) on free-run memory accuracy in all 3 seeds, by more than the seed
  spread. Each fix is also reported as the share of the gap it closes from E-real to the supervised run (Bs), and
  from E-real to D: (X − E-real) / (Bs − E-real) and (X − E-real) / (D − E-real).
- New retrieval measures for every retrieval variant (B, B without pose, the fixes, Bs, D, E, E-real; user, 25 Dec):
  - joint coverage: the share of the target's in-map memory cells shown by at least one of the 8 picks, averaged
    over targets with memory cells;
  - redundancy: the mean pairwise cosine similarity of the 8 picked latents, as stored in the history at that step,
    so in free-running these include generated latents.
  Existing runs were re-evaluated from their final checkpoints with the same seeds, into `result_cov.json` (E-real:
  `result_ereal_cov.json`); `result.json` is untouched. Runs trained from now on report them directly. Brute-force
  unit test: `test_joint_coverage_and_redundancy_match_brute_force`.
- Schedule (a): B-content -> Bs -> Bh and Bu -> (B-ctx if it qualifies) -> B-best (proposed after results) ->
  Memory Maze timing test; long history after Memory Maze.

**Implementation decisions (mine, for approval):**
- tau_min = 0.002 and the warm-up threshold 0.005, from the measured utility scale (`scripts/util_scale.py`,
  `results/util_scale.json`; 1,024 validation targets per checkpoint, nats per cell):

  | checkpoint | best of 16, mean | top-8 mean | random-8 mean | std of u: p10 / median / p90 |
  |---|---|---|---|---|
  | B without pose s0, step 0 | 0.0010 | 0.0000 | 0.0000 | 0.0004 / 0.0005 / 0.0008 |
  | B without pose s2, step 4k | 0.011 | 0.0019 | 0.0000 | 0.0013 / 0.0034 / 0.0129 |
  | B without pose s0, final | 0.019 | 0.0028 | 0.0008 | 0.0014 / 0.0049 / 0.021 |
  | B without pose s1, final | 0.018 | 0.0021 | -0.0028 | 0.0018 / 0.0067 / 0.030 |

  tau_min = 0.002 is 4x the untrained noise level of the std and about the 25th percentile of trained targets, so
  targets whose candidates differ only by noise get a near-uniform target instead of a sharp one.
- Warm-up, as first proposed: an adaptive rule (EMA of the best-of-16 utility > 0.005, cap 20%). **Replaced by
  the user's condition (25 Dec): a fixed 2,000 steps, identical for all seeds.** Utilities are computed and logged
  from step 0; the KL loss is added from step 2,000. tau_min = 0.002 was pre-approved on the condition that it is
  at or below the 25th percentile of the per-target utility std on targets with memory cells. Measured on the three
  final B-without-pose checkpoints (1,024 validation targets each):

  | checkpoint | std p10 | std p25 | std median |
  |---|---|---|---|
  | seed 0 | 0.0014 | 0.0025 | 0.0049 |
  | seed 1 | 0.0018 | 0.0031 | 0.0067 |
  | seed 2 | 0.0019 | 0.0036 | 0.0082 |

  0.002 is below the 25th percentile in every seed, so it only bites when the utilities are flat. Both conditions
  hold, so the B-util runs were released (02:17 IST) without a further round. **Approved by the user (25 Dec):
  tau_min = 0.002, the fixed 2,000-step warm-up and the NaN fix.**
- Bug found and fixed before any B-util run: a row without 16 valid candidates gave an inf KL term, and inf x 0
  gives NaN, which would have corrupted the loss once it switched on. Regression test added. The supervised runs use
  a different, already-masked loss; their logs are finite.
- B-util stays a one-change test (individual utilities, plain top-8, no diversity term; user, 25 Dec). If it ranks
  well but has low joint coverage, a follow-up with diversity-aware selection (greedy by marginal coverage or
  marginal utility given the items already picked) will be proposed, not run.
- VRAM rule (user, 25 Dec): if B-util and B-soft2hard don't fit together, run fewer in parallel; never change the
  batch, model or schedule. The layout used is reported below (two lanes, one seed each).
- B-util results include a plot of the mean utility (and its std) over training.
- Bh runs one seed at a time, with Bu in a second lane: Bh's soft phase needs 4.3 GB and 6.4x B's step time
  (measured, `scripts/time_fixes.py`), so two soft phases at once do not fit in 8 GB. Scheduling only.
- Measured cost per step relative to B without pose: Bu +17%; Bh 6.4x (soft phase), about 1.05x at k = 40, 1x hard.

**VRAM layout used for B-soft2hard and B-util (started 25 Dec 03:45 IST).** Two lanes, one seed at a time in each:
B-soft2hard seed 0, 1, 2 in turn, and B-util seed 0, 1, 2 in turn. With both soft phase and B-util running, the GPU
holds 7.0 of 8.2 GB (7.9 GB while the capped re-evaluation also ran). Batch, model and schedule are unchanged.
Speed while sharing: B-soft2hard read 2.1 s/step over its first 200 steps but ran at 0.53 s/step for the rest of its soft phase; B-util 0.63 s/step. Both lanes finished far sooner than this estimate (see the results below).

**Bs results (supervised diagnostic; 3 seeds, revisit; done 25 Dec 03:45 IST).** Full tables:
`results/retrieval_nopose.md` (`scripts/retrieval_report.py`). Memory cells, horizons 1-100, mean ± std over seeds:

| | free-run | teacher-forced | free-run: precision vs covering set / joint coverage | teacher-forced: same |
|---|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 56.2 ± 0.1 | 19.9 / 41.4 | 14.6 / 31.1 |
| Bs | 45.6 ± 2.4 | 58.8 ± 0.0 | 48.4 / 64.9 | 67.2 / 84.9 |
| E-real | 42.0 ± 0.5 | 56.6 ± 0.2 | 18.8 / 54.2 | 18.5 / 54.8 |
| E | 40.4 ± 0.3 | 56.6 ± 0.2 | 18.5 / 54.9 | 18.5 / 54.8 |
| B (pose) | 61.2 ± 0.3 | 64.5 ± 0.1 | 82.5 / 98.3 | 83.4 / 98.4 |
| D | 60.8 ± 0.4 | 65.5 ± 0.1 | 70.2 / 100 | 70.2 / 100 |

- Per seed, free-run Bs − E-real: +2.5 / +7.5 / +0.8 pp; teacher-forced: +2.5 / +2.3 / +1.9 pp. Bs − B without pose,
  free-run: +8.2 / +14.1 / +6.2 pp.
- With the ranking loss the scorer finds covering steps: 67% teacher-forced (frozen-checkpoint study: 60.7%), joint
  coverage 85%. Teacher-forced memory accuracy beats E-real in every seed.
- In free-running the picks get worse: joint coverage falls from 85% to 65%, covering-set precision from 67% to 48%.
  B with pose keeps 98% in both. Across seeds, free-run accuracy follows free-run coverage (63% / 70% / 61% coverage
  gives +2.5 / +7.5 / +0.8 pp over E-real). This fits the z-hat gap (4.4): a content query built from generated
  latents matches real keys less well. It does not prove it.
- Bs closes 19% of the gap from E-real to D in free-running (45.6 against 42.0 and 60.8).
- Under the success criterion, Bs itself would not count: it beats E-real in all 3 seeds, but seed 2 (+0.8 pp) is
  inside the spread (2.4 pp). Bs is a diagnostic, not a fix, so this only calibrates the bar.
- Scores stay nearly flat (entropy over all candidates 0.87, top-1 probability 0.037). The ranking loss sets the
  order, and with hard top-8 the order is what decides the picks.
- Redundancy is not a clean failure signal. D and B with pose pick latents as similar to each other (cosine 0.32-0.34)
  as Bs does (0.32-0.37), because useful steps tend to show the same region. E picks dissimilar ones (0.12-0.19).
  Joint coverage separates the variants; redundancy does not.

**Seed spread (decided by the user, 25 Dec):** the std of the 3 per-seed paired differences X − E-real. Under it
Bs (normal evaluation) has a spread of 2.8 pp and fails (seed 2: +0.8). The gap toward D stays the main figure; the
ratio toward Bs divides by only 3.6 pp and is reported but not relied on.

**B-soft2hard results (3 seeds, revisit; done 25 Dec 08:15 IST).** Schedule verified in every seed's log: all 300
candidates kept to step 3,000, then a geometric decline to 8 by step 7,500, then hard top-8; no NaN. Real speed was
0.53 s/step in the soft phase and 0.3 s/step after it, so each seed took about 90 min (my estimate of 13:30-14:00
came from an unrepresentative 2.1 s/step reading over the first 200 steps). Memory cells, horizons 1-100:

| | free-run | teacher-forced | free-run: precision vs covering set / joint coverage | teacher-forced: same |
|---|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 56.2 ± 0.1 | 19.9 / 41.4 | 14.6 / 31.1 |
| B-soft2hard | 47.2 ± 1.7 | 58.3 ± 0.8 | 41.1 / 66.7 | 45.9 / 74.1 |
| Bs (supervised) | 45.6 ± 2.4 | 58.8 ± 0.0 | 48.4 / 64.9 | 67.2 / 84.9 |
| E-real | 42.0 ± 0.5 | 56.6 ± 0.2 | 18.8 / 54.2 | 18.5 / 54.8 |
| D | 60.8 ± 0.4 | 65.5 ± 0.1 | 70.2 / 100 | 70.2 / 100 |

- Success criterion: free-run B-soft2hard − E-real = +6.3 / +6.7 / +2.5 pp per seed. Seed spread (std of the paired differences) is 1.9 pp;
  every seed is above it. **B-soft2hard helps by the criterion.**
- Gap closed from E-real: 27% of the way to D; 144% of the way to Bs (it beats the supervised run on average,
  +3.8 / -0.7 / +1.7 pp per seed, so the Bs ratio exceeds 1 and says little).
- Against B without pose: +12.0 / +13.4 / +7.9 pp free-run. Against B with pose: -12.2 / -13.1 / -16.9 pp. Most of
  the gap to pose-based retrieval remains.
- Teacher-forced: +2.4 / +2.4 / +0.3 pp over E-real; seed 2 is weaker on every measure (teacher-forced joint
  coverage 65% against 77% and 81%).
- Its picks hold up better in free-running than the supervised run's: joint coverage falls from 74% (teacher-forced)
  to 67% (free-run), against 85% to 65% for Bs. This is why it matches or beats Bs on free-run accuracy despite a
  worse teacher-forced ranking.
- Scores stay nearly flat after the hard switch (entropy over all candidates 0.84-0.94, top-1 probability
  0.02-0.05), as with Bs: the early soft phase fixes the order, not the peakedness.
- Redundancy 0.34-0.36, the same range as B with pose and D.

**B-util results (3 seeds, revisit; done 25 Dec 08:22 IST).** Loss finite throughout; utility loss on from step
2,000 in every seed. Memory cells, horizons 1-100:

| | free-run | teacher-forced | free-run: covering precision / joint coverage / share real | teacher-forced: covering precision / joint coverage |
|---|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 56.2 ± 0.1 | 19.9 / 41.4 / 98.7 | 14.6 / 31.1 |
| B-util | 37.3 ± 4.1 | 57.9 ± 0.5 | 37.0 / 56.3 / 70.7 | 57.3 / 82.1 |
| B-soft2hard | 47.2 ± 1.7 | 58.3 ± 0.8 | 41.1 / 66.7 / 96.0 | 45.9 / 74.1 |
| E-real | 42.0 ± 0.5 | 56.6 ± 0.2 | 18.8 / 54.2 / 100 | 18.5 / 54.8 |

- Success criterion: free-run B-util − E-real = -1.3 / -2.1 / -10.7 pp. **B-util does not help**; it is below E-real
  in every seed. Gap closed toward D: -25%.
- Utility over training (`figures/butil_utility_over_training.png`): memories do become more useful as training goes
  on. Mean utility over the 16 candidates rises from about 0.001 to 0.004-0.005 nats per cell. The scorer's top 8
  pull away from the 8 random candidates: 0.006-0.009 against 0.0015 over the last third of training. The share of
  targets whose temperature hit the floor falls from about 55% (steps 2k-5k) to 7-11% (last third).
- So the utility signal works in teacher-forced mode: covering precision 57%, joint coverage 82%, close to the
  supervised run (67%, 85%), and teacher-forced accuracy +1.3 pp over E-real.
- It fails in free-running. Joint coverage drops from 82% to 56%, and the picks shift to generated latents: share
  real 75% / 89% / 48% (other learned variants 90-99%). The worst seed (48% real) is the worst on accuracy (-10.7 pp).
  Restricting its memory to real items (below) recovers only part of the loss, so generated picks explain part of
  the failure, not all of it.
- Its scores are almost exactly flat: score std across candidates 0.23 (supervised run 1.56; B-soft2hard 0.9-2.1),
  entropy 0.995. The KL to soft utility targets compresses the scores. My hypothesis (not tested): with margins this
  small, the shift from real to generated latents during free-running easily reorders the candidates. Utilities are
  only ever computed on real histories, so nothing trains the scorer on generated keys.
- Diversity follow-up: not proposed. The rule was "ranks well but low joint coverage". B-util's teacher-forced joint
  coverage is high (82%), and its free-run problem is the shift to generated latents, not redundant picks.

**Real-only re-evaluation (user, 25 Dec; evaluation only, same checkpoints; `result_real.json`).** Free-running
memory candidates restricted to real (prefix) items, as for E-real and F-real. Teacher-forced results are unchanged
(verified identical). Memory cells, free-running 1-100:

| | normal | real only | joint coverage, real only | vs E-real per seed (pp) | spread | beats E-real |
|---|---|---|---|---|---|---|
| Bs | 45.6 ± 2.4 | 47.0 ± 2.0 | 64.9 | +3.7 / +8.4 / +2.9 | 2.4 | yes |
| B-util | 37.3 ± 4.1 | 40.5 ± 2.2 | 58.2 | +0.9 / -0.9 / -4.4 | 2.2 | no |
| B-soft2hard | 47.2 ± 1.7 | 47.7 ± 1.9 | 66.3 | +6.8 / +7.6 / +2.8 | 2.1 | yes |

- B-util-real does not beat B-soft2hard: -5.9 / -8.6 / -7.1 pp against B-soft2hard-real, -5.3 / -7.7 / -6.9 pp
  against B-soft2hard as normally evaluated.
- Real-only helps B-util most (+1.2 to +6.3 pp), Bs less (+1.0 to +2.1), B-soft2hard least (+0.3 to +0.9).
- Even among real items, B-util's free-run picks cover less (55-60%) than B-soft2hard's (63-69%), although its
  teacher-forced coverage is higher (82% against 74%). Its ranking degrades with generated queries more than
  B-soft2hard's does.
- Bs passes the criterion when restricted to real items; under normal evaluation it fails.
- Gap toward D for these rows is secondary: D itself picks about 21% generated items in free-running, so the
  comparison is not like-for-like (see D-real below).

**D-nopose (user, 25 Dec): checked against the code; it is identical to D.**
- In every retrieval variant, a retrieved item reaches the predictor as mem_z(z_j) + pose_embedding(pose_j) +
  age_embedding(t − j) (`pilot/models.py` line 292). Window tokens are z + action + pose (line 151). The pose is the
  true pose, also in free-running.
- B without pose removes pose only from the scorer's query and keys (lines 231-235). Its retrieved items and window
  carry pose exactly as in B and D.
- The oracle branch (lines 221-225) has no query or keys. "Oracle selection, delivered as B without pose receives
  them" is therefore D, on the same code path. Training it would reproduce D's runs.
- Both D and B without pose always deliver 8 items: D fills its greedy cover up to 8 by view overlap
  (`pilot/env.py`). B without pose weights its items by log-softmax of the scores, but these are nearly uniform
  (entropy 0.995), so the delivery is effectively the same as D's bias 0.

**Proposed, awaiting approval (25 Dec, about 08:45 IST):**
(User reply, 25 Dec: B-best and the Memory Maze extra variant are held until the real-only results and the
D-nopose question are in; the grid latent-matching rerun moves to now, with B-soft2hard added. The text below is
the original proposal.)
- B-best: the approved plan defines it as "the helpful variants combined". Only B-soft2hard helps, so B-best is
  B-soft2hard itself, with no new grid runs (saves the 2-3 h budgeted).
- Memory Maze additions: "B-best and the single best fix, without pose" are then the same variant, so one extra
  variant (B-soft2hard without pose, 3 seeds) instead of two. Schedule scaled to Memory Maze's 50k steps: soft for
  the first 20%, down to 8 by 50%. Its soft phase must be timed on Memory Maze first, since attending over all
  ~1,000 frames costs more than over ~230 on the grid.
- GPU idle: the Memory Maze world-model code (model, training, evaluation, judge, probes, oracle) is not written
  yet; only the loader and ray-caster exist. Proposal: move the approved grid latent-matching rerun (A, B, D, B
  without pose x 3 seeds, its own lambda sweep; about 8.5 h GPU) forward to now, while the Memory Maze code is written
  and tested on the CPU. The Memory Maze timing test then starts when the code is ready; if the rerun is still going,
  the test waits for the current batch to finish (at most about 1.5 h).

**Decided by the user (25 Dec, afternoon):**
- D-nopose: D stays the ceiling (it already receives retrieved items exactly as B without pose does). No D-real
  patch, no pose-free runs. Note: D's free-run picks include about 21% generated items, so the real-only rows
  (diagnostic only) are not like-for-like against D.
- B-best = B-soft2hard, no new grid runs. B-util is closed; no further work on it.
- Memory Maze extra variant approved: B-soft2hard without pose, 3 seeds, schedule scaled to 50k (soft for the first
  20%, narrowed to 8 by 50%). Its soft phase over about 1,000 frames is timed in the timing test; if it does not fit
  in VRAM, report before changing anything.
- Priority: Memory Maze is the main deliverable. The latent-matching parts (z-hat head, LayerNorm without affine,
  the loss) are one module shared by the grid and Memory Maze (`pilot/latent_match.py`). When the Memory Maze runs
  are ready they take the GPU: the current grid batch finishes, the rerun pauses, and resumes afterwards.
- Grid latent-matching rerun, λ sweep approved as proposed: λ in {0, 0.1, 1, 10} on A seed 0 (λ = 0 = LayerNorm,
  no latent loss), full 15k schedule stopped at 10k; collapse checks as for Memory Maze (mean per-dimension std of z
  and effective rank of z, reject below half of λ = 0's); image filter: reject if validation cross-entropy at 10k is
  more than 5% above λ = 0's; selection at 10k on validation free-run accuracy (all in-map cells, 1-100); within
  1 pp, the smaller λ; the winner resumes to 15k. Additions (user):
  - for each λ, the z-hat vs z gap (cosine; decoder accuracy on real z vs on z-hat) at 5k and 10k;
  - if no λ that passes the checks clearly shrinks the gap, stop and report before launching the 14 runs;
  - selection uses the validation episodes (200, `revisit_val.npz`), never the test episodes; the gap is also
    measured on validation episodes.
- Rerun order: A and B (all seeds) first, then B-soft2hard, then B without pose, then D, so a paused rerun still
  answers the main question.
- Launch rule for the 14 runs (user, 25 Dec): launched automatically only if all hold at 10k against λ = 0:
  (1) the selected λ is above 0 and passed the collapse and image checks; (2) the free-run cosine between z-hat and
  z improves by at least 0.1; (3) decoder accuracy on real z improves by at least 5 points, and the gap between
  decoder accuracy on z-hat and on real z shrinks. Otherwise stop and report. The per-λ table (5k, 10k) is sent
  either way. Implemented in `pilot/lm_sweep.py` and `scripts/lm_main_launch.sh`.
- How the earlier 0.47 was measured: one-step, teacher-forced (z-hat = head(h_t) from a real history, against the
  encoder latent of the next real frame), 100 test episodes, test segment (4.4). Not on free-run rollouts. The new
  free-run measure (`freerun_gap` in `pilot/diag_zhat.py`) feeds the model's own z-hat back from the end of the prefix,
  as in evaluation, and compares each z-hat with the encoder latent of the real frame, horizons 1-100. On the old
  checkpoints (validation episodes, seed 0): A 0.47 one-step / -0.04 free-run; B 0.47 / 0.15
  (`results/diag_zhat_val_freerun.json`). The free-run cosine mixes two effects: the latent-space mismatch and
  ordinary prediction errors that grow with horizon. Decoder accuracies in condition (3) are one-step, as in 4.4.

**λ sweep result (finished 25 Dec 16:07 IST; table: `results/lm_sweep_table.md`, raw: `results/lm_sweep.json`).**
A seed 0, validation episodes. At 10k:

| | λ = 0 | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|---|
| free-run cosine z-hat vs z, h 1-100 (rule) | 0.077 | 0.528 | 0.680 | 0.592 |
| one-step cosine (reported, not in the rule) | 0.690 | 0.935 | 0.940 | 0.933 |
| decoder accuracy on real z (%) | 69.7 | 88.1 | 89.3 | 80.7 |
| decoder accuracy on z-hat (%) | 92.7 | 92.7 | 91.1 | 78.4 |
| gap between the two (pp) | 22.9 | 4.7 | 1.8 | 2.3 |
| z std per dimension / effective rank | 0.96 / 82.8 | 0.74 / 82.2 | 0.71 / 82.8 | 0.78 / 66.9 |
| validation CE (limit 0.2104) | 0.2004 | 0.2028 | 0.2515 | 0.5661 |
| validation free-run, all in-map, 1-100 (%) | 23.5 | 24.8 | 22.1 | 26.2 |
| validation free-run, memory cells, 1-100 (%) | 18.0 | 19.8 | 19.1 | 22.4 |

- λ = 1 and λ = 10 fail the image filter (validation CE 26% and 182% above λ = 0's); λ = 1 also failed it at 5k.
  λ = 0.1 passes both collapse checks and the image filter, and is selected (only passing λ > 0).
- Launch rule at 10k, λ = 0.1 against λ = 0: free-run cosine +0.45 (≥ 0.1: yes); decoder accuracy on real z +18.4
  points (≥ 5: yes); gap 22.9 → 4.7 pp (shrinks: yes). All four conditions held, so the 14 runs launched
  automatically at 16:08 IST with λ = 0.1 (`logs/lm_main.log`). A seed 0 resumed from its 10k checkpoint (log shows
  steps 10,400+ with the cosine schedule continuing), alongside A seeds 1-2.
- Things to note, not used by any rule:
  - Latents of different frames become more alike: cosine between z of different frames 0.07 (λ = 0) → 0.44
    (λ = 0.1). The collapse checks still pass (std 0.74 vs 0.96; effective rank 82 vs 83). Relative to the
    distance between frames, z-hat is still much closer to its own frame: L2(z-hat, z) / L2(different frames)
    = 0.32 at λ = 0.1 against 0.57 at λ = 0.
  - λ = 10, which fails the image filter, has the highest validation free-run accuracy (26.2%, memory 22.4%).
  - The free-run gain of λ = 0.1 over λ = 0 on this one seed is small: +1.3 points (all), +1.8 (memory cells).
  - The free-run cosine still falls with horizon (0.73 at 1-10, 0.47 at 51-100 for λ = 0.1); part of that is
    ordinary prediction error.

**Memory Maze data fallback (user, 25 Dec).** If Google Drive still blocks the remaining train parts when the Memory
Maze timing test is due, the study uses the trajectories already extracted and checked (currently 11,600, parts
0-3), the same 50k steps and the same 500 held-out validation trajectories. Downloads keep retrying in the
background, but the training set is not changed during a run.

# Part 4: Memory Maze 9x9 (in preparation; no training yet)

## 4.1 Approved by the user (2026-12-24)
- Data: official offline dataset (Google Drive), 9x9, standard 1k eval set; 5k-train subset approved
  (first 5,000 trajectories by sorted file name from train parts 0-1). Full 29k proposed, pending.
- Variants A, B, C, D, E, G, decoder architecture, 3 seeds each, same 50k steps. Run order A, B, D, then C, E, G.
- Encoder: DreamerV2-style CNN (4 conv 4x4 stride 2, 32-64-128-256 channels, linear to 256), 0.95M params,
  trainable, same for all variants. Decoder: 4 transposed convs to 64x64x3, image MSE, 3.8M params. Latent 256-d.
- Predictors as on the grid (192 wide). **Pose (user, 25 Dec, after B-content): agent_pos and agent_dir are input
  to every variant, plus one extra variant "B without pose in the retrieval query and keys" (3 seeds).** Published
  Memory Maze models (the paper's baselines: RSSM, VAE+GRU, etc.) get no pose input, so our absolute numbers are
  not directly comparable with theirs; the comparison between our variants is what the study tests.
- W = 16, k = 8, 25 log-scale age buckets.
- Whole 1,001-frame trajectories, batch 8, 128 teacher-forced next-step targets + 16 four-step rollouts per
  trajectory; AdamW 3e-4, warmup, cosine; 50k steps.
- Paper map probe (walls on maze_layout, objects targets_vec MSE): state = [z_t, h_t] + agent_pos + agent_dir,
  identical for all variants; filtered states; comparability with published numbers only. It favours models
  that keep a running map (RSSM / GRU / full history) over on-demand retrieval.
  Baselines at the same budget: per-frame autoencoder (state [z_t, 0]) and constant (zero input).
- Main metric: view probe, one per variant, trained on that variant's own real-frame latents z_t + agent_pos +
  agent_dir (training split only); paper's 4x1024 MLP (LayerNorm, ELU), Adam 3e-4, 10k steps, batch 1,024.
  Targets: wall/free for each tile the ray-caster marks visible; object presence/position in view.
  Applied to each variant's predicted frames. Upper bound = accuracy on held-out real frames; plateau checked.
- Free-run: five 100-step free-runs from t0 = 500, 600, 700, 800, 900 with true actions, each conditioned on
  all real frames before t0. Categories relative to real data before t0: seen (age buckets since the last real
  sighting) vs never seen; reported by horizon bin. During free-run age >= horizon by construction.
  In-window vs memory categories only in filtered evaluation. Image MSE of predicted frames as secondary.
- Oracle D: greedy cover of the target frame's memory tiles by past steps outside the window (up to k);
  in free-run only real steps before t0.
- Ray-caster: 2-D DDA over maze_layout, 80 deg FOV; own tile excluded everywhere; free tiles only if their floor
  is in view (camera 0.45 tiles high, 5.71 deg pitch); >= 3 of 161 rays per tile. Validated against MuJoCo
  depth renders, 400 frames: recall 0.987, precision 0.904.
- 15x15 later for the never-seen question.
- JEPA/JEDI for Memory Maze only later, with the fixes in JEPA_JEDI_RERUN_PROPOSAL.md; no 32 h grid rerun.

## 4.2 Verified facts about the data
- maze_layout 1 = free, 0 = wall, indexed [y, x]; agent_pos = (x, y) in tile units (tile = floor); agent_dir
  unit vector; camera fovy 80 deg; camera pose equals agent_pos / agent_dir.
- action[t] produced image[t]; action[0] empty (unit test on real data; fails under an off-by-one).
- Objects 0/1/2 are red/green/blue in every episode checked; positions fixed within an episode.
- Paper leaves probe batch size, probe steps and objects-MSE unit unspecified. pydreamer: probe trained
  jointly on detached features; objects MSE = squared Euclidean distance per object (grid units^2), mean
  over objects.

### Approved by the user (2026-12-24, second round)
- Full 9x9 training set (29k), same 50k steps. Conditions: stop and ask if C: free space drops below 25 GB
  at any point; report the drive type and measure data-loading throughput in the timing test; 15x15 data on E:.
- View-probe re-encoding (option a) rejected: re-encoding through each variant's own encoder makes blur
  robustness a confound. Main metric instead: ONE shared, fixed pixel-space judge (small CNN) trained on
  real frames of the training split + agent_pos + agent_dir; predicts wall/free per visible tile, object
  in view and agent-centred position. Applied to every variant's decoded predicted frames. Report its
  accuracy on held-out real frames (ceiling) and on one-step teacher-forced decoded predictions (blur cost).
  Secondary: probe on z applied to z-hat (option b), with transfer measured on one-step predictions.
  Option c (current-frame reconstruction loss) rejected.

### Approved by the user (2026-12-24, third round)
- z-hat gap in Memory Maze: option 3. Latent-matching loss ||head(h_t) - sg(z_{t+1})||^2 next to the image loss,
  with LayerNorm without learnable scale/shift on z (encoder output) and on the head output, so the encoder cannot
  shrink z to game the loss. Loss weight chosen by a short sweep on variant A (about 3 values), judged on validation
  free-run accuracy, then fixed for ALL variants.
- A seed 0 trained to 5k steps first; the z-hat / z gap measured as in the grid diagnostic and sent to the user before
  any other run. A seed 0 then resumes (not retrained).
- Grid: long-history run unchanged. z-hat gap added to the grid discussion (1.7) with the two flagged conclusions;
  a grid rerun of A, B, D x 3 seeds with option 3 proposed, not started.
- All ten choices of 4.3 approved; choice 9's subset rule applies only if we fall back from the full 29k.

### Approved by the user (2026-12-24, fourth round)
- Pose decision and the Memory Maze sweep held until all B-content runs finish. If B-content seeds 1-2 confirm
  seed 0, the intended plan is: Memory Maze main runs WITH agent_pos and agent_dir as input to every variant, plus
  one extra variant, B without pose in its retrieval query and keys (3 seeds).
- Sweep: lambda in {0.01, 0.1, 1} on A seed 0 (full 50k schedule), gap check at 5k, selection at 10k on 500
  held-out validation trajectories (also excluded from the judge), winner resumes. Also logged throughout: z
  variance across frames (mean per-dimension std over a batch) and the image loss; a lambda is rejected if z
  variance collapses or its validation image loss is clearly worse than the lowest-lambda run.
- Grid latent-matching rerun: A, B, D and B without pose, 3 seeds each; after Memory Maze.

### Approved by the user (2026-12-24, fifth round): latent-matching weight sweep
- 4 runs of A seed 0, lambda in {0, 0.01, 0.1, 1}; all four share LayerNorm without learnable scale/shift on z and
  z-hat, so only lambda differs. lambda = 0 is labelled "LayerNorm, no latent loss" (not the grid design, which had
  no LayerNorm). Gap check at 5k
  for all four.
- Collapse checks relative to lambda = 0 at the same step: reject if the mean per-dimension std of z across frames,
  or the effective rank of z over a batch (exp of the entropy of normalised singular values), is below half of
  lambda = 0's. Image sanity filter: reject if validation image MSE at 10k is > 5% above lambda = 0's.
- Selection by judge free-run accuracy on the 500 validation trajectories; if the top two are within 1 pp, the
  smaller lambda.
- **lambda is tuned on variant A only and then applied unchanged to all variants.** It is the one hyperparameter
  of the Memory Maze study chosen on a variant; it was chosen on the no-memory variant, not on B or D.

## 4.3 Choices I made (all ten approved by the user, 2026-12-24)
1. Image loss: MSE on pixels scaled to [0, 1], mean over pixels and channels.
2. Judge architecture: the same CNN layout as the world-model encoder (4 conv 4x4 stride 2,
   32-64-128-256), flatten, concat agent_pos (scaled to [-1, 1]) + agent_dir, MLP 2x512 (LayerNorm, ELU);
   ~1.6M params. One judge, one seed, trained once, then frozen for all variants.
3. Judge training: Adam 3e-4, batch 256 frames sampled uniformly from training-split trajectories and steps,
   20k steps; ceiling measured on the 1k eval trajectories (real frames). Plateau: < 0.2 pp gain over the
   last 2k steps.
4. Judge / view-probe targets: wall/free for the 81 tiles in global coordinates, loss only on ray-cast-visible
   tiles. Object k in view = its tile is ray-cast visible; presence by BCE; position (targets_vec, tile units)
   by MSE only when present. On predicted frames the judge gets the TRUE agent_pos / agent_dir of that step.
5. z-probe (secondary, option b) uses the same targets as the judge.
6. Map probe: trained on filtered states of the training split (steps sampled uniformly), evaluated on the
   eval trajectories, steps 500-1000, as in the paper.
7. Per-frame autoencoder baseline: 3 seeds, 50k steps, batch 8 trajectories, reconstructs 1,536 frames
   per step (as many as the world models decode).
8. Probe plateau criterion: validation accuracy improves by < 0.2 pp over the last 2k of 10k steps.
9. Data: 5k subset = first 5,000 trajectories by sorted file name; files decoded in data-loader workers
   (no decompressed copy; it would be ~360 GB for 29k).
10. Ray-cast labels stored per trajectory; categories and oracle D computed from them at evaluation time.

## 4.4 Diagnostic before training: z-hat vs z on the grid (decoder version, revisit, 3 seeds; CPU, no training)
What goes into the history during rollouts and free-running on the grid: z-hat = head(h_t), the predicted
latent itself, not a re-encoded prediction (pilot/train.py rollout loss; pilot/evaluate.py free-run).
Memory Maze is coded the same way unless the user decides otherwise. One-step teacher-forced predictions on
100 test episodes (pilot/diag_zhat.py, results/diag_zhat.json):

| variant | cos(z-hat, z) | L2(z-hat, z) | L2 consecutive frames | L2 different frames | L2(z-hat, z) / L2 different | decoder acc on z-hat | decoder acc on real z |
|---|---|---|---|---|---|---|---|
| A | 0.48 | 17.3 | 14.2 | 18.7 | 0.93 | 92.5% | 58.3% |
| B | 0.47 | 17.0 | 14.7 | 19.5 | 0.87 | 93.3% | 57.6% |
| C | 0.49 | 16.1 | 13.9 | 18.5 | 0.87 | 93.0% | 60.4% |
| D | 0.46 | 17.6 | 15.7 | 20.9 | 0.84 | 93.3% | 57.7% |
| E | 0.46 | 17.4 | 14.3 | 19.1 | 0.91 | 92.1% | 56.7% |
| G | 0.29 | 20.2 | 9.8 | 14.4 | 1.40 | 92.1% | 45.3% |

z-hat and the real latent of the same frame are nearly as far apart as latents of two different frames, and
further apart than consecutive frames. The decoder (trained only on z-hat) reads real z at 57-60% cell accuracy
(45% for G). So on the grid, free-run histories and B's memory mix two latent spaces (real z for the prefix,
z-hat for generated steps); B's free-run query comes from z-hat tokens, its prefix keys from real z.

## 4.5a Code status (25 Dec, written on the CPU while the grid rerun runs)
- `pilot_mm/models.py`: DreamerV2 encoder (0.95M, trainable, LayerNorm without affine) and decoder (3.82M); the grid
  predictors (pilot/models.py) used unchanged with three swapped parts: Memory Maze token embedding (256-d latent,
  6 actions, continuous pose), mem_z 256 -> 192, 25 age buckets. pilot/ is not edited for Memory Maze.
- `pilot_mm/train.py`: approved recipe (batch 8 whole trajectories, 128 teacher-forced targets + 16 four-step
  rollouts each, AdamW 3e-4, warmup 1,000, cosine, bf16), latent matching via the shared `pilot/latent_match.py`,
  B-soft2hard schedule via the grid's `bh_k` (soft for 20%, k = 8 from 50%). Resumable; z std per dimension and
  effective rank logged every 100 steps.
- `pilot_mm/dataset.py`: the training list is frozen in `data_mm/9x9/manifest.json` (sha256 stored in every
  checkpoint; resume refuses a different list). The loader never lists the train folder.
- `pilot_mm/oracle.py` + `pilot_mm/precompute.py`: categories and oracle sets as on the grid (greedy cover of the
  target frame's memory tiles, most recent wins ties, filled to 8 by view overlap); precomputed for all 11,600
  training and 1,000 evaluation trajectories (0.05 s each).
- `pilot_mm/judge.py`: judge (1.53M parameters) and frame pools; `pilot_mm/evaluate.py`: free-run (five 100-step runs from t0 = 500-900, judge scores by seen-age / never-seen, horizon bins 1-10, 11-25, 26-50, 51-100; age bins 1-25, 26-100, 101-300, 301+ [my choice]) and one-step evaluation with the z-hat gap; `pilot_mm/timing.py`: timing test.
- Tests: `tests_mm/test_mm_models.py` (run separately from tests/, since it sets 25 age buckets for the process), 30 pass (no future leakage for every variant; free-run predictions unchanged when real frames from t0 on are altered; Bc/Bh selections unchanged when
  pose changes, B's change; D only uses candidates <= t-W; free-run oracle only real steps before t0; C/G incremental
  = full recompute; loss = MSE + lambda x latent terms; stop-gradient target; encoder gets gradient; manifest frozen).
- Drive type (checked from Windows): C: is a GIGABYTE NVMe SSD; the WSL disk and the data live there.
- Timing test: chained (`scripts/mm_timing_chain.sh`). logs/PAUSE_GRID set 16:23 IST; it starts when the three
  running grid A jobs finish. B-soft2hard's soft phase (all ~1,000 candidates) is timed first.

- Timing test, first attempt (17:16 IST, failed after 23 s; log kept as logs/mm_timing_try1.log): B-soft2hard's soft
  phase ran out of GPU memory on the full recipe (all ~1,000 candidates, 8 x 128 targets + rollouts). PyTorch raised
  it as a generic CUDA driver error, which the timing script did not catch, so the other variants were not timed;
  the chain then removed the grid pause and the B batch (seeds 0-2) started. PAUSE_GRID was set again at once; the
  running B jobs were kept, as instructed. Fixed: each variant is timed in its own process, the driver error is
  caught, and the chain keeps the grid paused if the test fails. Loader throughput was measured: 42 / 85 / 106
  trajectories/s with 2 / 4 / 6 workers (8 needed per step). Second attempt after the B batch (about 19:15 IST),
  with diagnostic Bh soft runs at half and a quarter of the targets to measure how far the full recipe is over.

### Approved by the user (25 Dec, evening)
- B-soft2hard memory: only fixes that leave the training maths unchanged are acceptable: gradient checkpointing
  and/or chunking the targets with gradients summed so the loss is identical. No reduction in candidates, targets,
  soft-phase length, batch or model. The retry times full-recipe Bh with each exact fix (measurement only; nothing
  adopted). If no exact fix makes it practical on 8 GB, Bh can run unchanged on Arsh's 48/80 GB GPUs.
  Implemented as `pilot_mm.train.loss_backward_exact` (chunks of the 128 targets and of the rollout rows, each
  part's share back-propagated, encoder gradient accumulated and passed back once; optional checkpointing of every
  predictor call). Tested: same loss and gradients as the plain loss for Bh (soft phase), B and D, chunks 1/2/4,
  with and without checkpointing (15 cases).
- Validation: option (a), the last 500 of the 11,600 extracted trajectories by sorted name, excluded from
  training (and from the judge). Frozen in `data_mm/9x9/manifest.json` (sha256 737281bd06f1...): 11,100 training,
  500 validation (20220923T135156 to 20220923T140214), test = the official evaluation split (eval.zip, 1,000
  trajectories, 20220920T134216 to 20220920T140330). No trajectory is in two splits (checked by name).
  Noted: maze layouts repeat across the official splits: of the 982 distinct test layouts, 295 also occur in
  training and 9 in validation (and 140 validation layouts in training). Episodes differ (start, objects, path);
  this is a property of the official dataset, not of our split.

### Approved by the user (25 Dec, evening, second message)
- Bh exact fixes and the splits: approved.
- All Memory Maze test results are also reported separately for test episodes whose maze layout occurs in the
  training split and those whose layout does not (evaluation only). Counted against the 11,100 training
  trajectories: 299 seen-layout episodes (295 distinct layouts) and 701 unseen-layout episodes (687 distinct
  layouts); a few layouts occur in more than one test episode. Lists: `data_mm/9x9/eval_layout_groups.json`.
- Memory Maze launch rule (user's wording): launch the main runs automatically if the selected λ passes the collapse
  checks and the 5% image-MSE filter, AND either (a) λ > 0 and the three conditions hold (free-run cosine z-hat vs z up
  by >= 0.1; judge accuracy on frames decoded from real z up by >= 5 points; the gap between judge accuracy on frames
  decoded from z-hat and from real z shrinks), or (b) the selected λ is 0 and, at λ = 0, that gap is already 5 points
  or less. Otherwise stop and report. Either way, send the per-λ table. Implemented in `pilot_mm/lm_sweep.py`
  (tested on four constructed cases).
- GPU order: timing test -> judge -> Memory Maze λ sweep -> Memory Maze main runs. The grid rerun runs only when no
  Memory Maze job is waiting. The sweep is A only and starts without waiting for the Bh decision.
  Implemented as one chain, `scripts/mm_chain.sh` (logs/mm_chain.log); logs/PAUSE_GRID stays set until the main runs
  end, and is removed whenever the chain stops. Main runs in the approved order A, B, D, then C, E, G, then B without
  pose (3 seeds each); Bh is added once the user decides on the memory fix. Runs at once: as many as fit in 7.6 GB
  with 10% margin by the timing test's peak reserved VRAM (at most 4) [my choice of margin].

### Approved by the user (25 Dec, evening, third message)
- "All approved" (the reply on the seen/unseen counts, the launch rule as implemented, the chain order, and how the
  old ~0.47 cosine was measured: one-step teacher-forced, so not comparable with the free-run 0.08; the grid launch
  rule compared λ = 0.1 with λ = 0 on the same free-run measure).
- Memory Maze addition: E, B without pose (Bc) and Bh (when it runs) are also evaluated with memory restricted to real
  items (E-real, Bc-real, Bh-real), evaluation only, as on the grid. The success bar for the content-only variants
  (Bc, Bh) is E-real, as on the grid. Implemented as `freerun_eval(..., real_only=True)` in `pilot_mm/evaluate.py`:
  in each free-run from t0, retrieval candidates are j <= min(s-1-W, t0-1); each t0 is run separately because the
  shared predictor's restriction is one step index (test: `test_freerun_real_only_memory`, every retrieved item is a
  real step before its own t0; normal mode does retrieve generated items; refused for non-retrieval variants).
- Free-run cosine between z-hat and z is reported for every variant in the main tables (already computed by the
  free-run evaluation per horizon bin).

### Timing test (25 Dec, 19:06-19:12 IST): `results/mm_timing_table.md`, raw `results/mm_timing.json`
- One run at a time fits in 8 GB for every variant (peak reserved 3.1-5.7 GB); two at once do not (7,126 MiB free).
  Time for 50k steps alone: A 3.9 h, B 4.7, C 4.0, D 4.6, E 4.4, G 4.9, Bc 4.6; data wait 0.004 s/step (4 workers).
- Bh full recipe, soft phase at its widest: no fix, checkpointing alone and 2 chunks run out of memory. Exact fixes
  that fit: 4 chunks 1.275 s/step (5.4 GB), checkpointing + 2 chunks 1.351 s/step (6.5 GB), checkpointing + 4 chunks
  2.052 s/step (4.3 GB), 8 chunks 2.436 s/step (3.7 GB). Hard phase 0.331 s/step. Loss identical across fixes.
  Estimated Bh run with 4 chunks: about 8-9 h per seed (soft 10k steps 3.5 h; narrowing 15k about 2.2 h; hard 25k
  2.3 h). Adopting a fix is the user's decision (measurement only so far).
- Estimated main runs on this GPU, one at a time: about 31 h per seed for A, B, C, D, E, G, Bc, about 93 h (3.9
  days) for 3 seeds, plus about 25 h for Bh x 3.

### Approved by the user (25 Dec, evening, fourth message) and how it is implemented
- Bh: the 4-chunk exact fix only while it is needed; unchunked once the candidate count fits (identical maths).
  `pilot_mm/bh_chunks.py` measures Bh's full-recipe step at kept-candidate counts k with 1, 2 and 4 chunks (each in
  its own process, after the sweep while the GPU is free) and records per chunk count the largest k whose peak
  reserved VRAM stays within 6,600 MiB [my choice of budget: the timing test's out-of-memory errors came at 6.75-7.5
  GB reserved; checkpointing + 2 chunks ran at 6.5 GB]. Training (`pilot_mm/train.py`, Bh only) uses the fewest
  chunks whose limit covers the step's k; if a step still runs out of memory it is redone with twice the chunks
  (same batch and draws; recorded in the run's bh_chunk_floor.json and the log). A 3-step Bh smoke run checks the path.
- Main runs: option (c) with Bh seed 0 in the first pass. Order: A, B, D, B without pose, Bh, E, C, G (seed 0), then
  seed 1, then seed 2, in the same order. One run at a time (no pair fits; see below). Arsh's GPUs are not planned.
- Each run is evaluated on the test split right after it finishes (`pilot_mm/test_eval.py`, via
  `pilot_mm/queue.py --post`): free-run and one-step metrics for all 1,000 test episodes and separately for the 299
  seen-layout and 701 unseen-layout episodes; free-run cosine z-hat vs z for every variant; for E, B without pose and
  Bh also the real-items-only free-run (E-real etc.). The judge used and its accuracy on real test-pool frames are
  recorded with each result.
- Pairs in parallel: none fits. With nothing running, PyTorch sees 7,126 MiB free; each process also needs its CUDA
  context (about 0.5 GB; an A run shows 4.4 GB in nvidia-smi against 4.35 GB reserved inside PyTorch plus context).
  Smallest pair, G + A: 3.1 + 4.35 GB reserved + 2 contexts, about 8.5 GB.
- Judge: retrained to a plateau alongside the sweep (`pilot_mm/judge.py --plateau`): stop when tile accuracy on real
  validation frames gains less than 0.1 points per 1,000 steps over the last 5,000 steps, at most 100k steps;
  validation only. Then `pilot_mm/judge_compare.py` compares the 20k and the plateau judge on one-step decoded
  validation frames (frames 501-1000 of all 500 validation trajectories) from the λ = 0 sweep run at 10k, and keeps
  the higher (the 20k judge on a tie); if the plateau judge is better on real frames but worse on decoded ones, the
  20k judge is kept and this is reported. The kept judge is used for the sweep evaluation and all test evaluations.
- Every results table carries the judge's accuracy on real frames and on one-step decoded frames.
- The judge was trained without any augmentation (no blur, no noise, no flips): clean real frames from the frame
  pools, Adam 3e-4 constant, batch 256. Nothing added.
- Chain: `scripts/mm_chain2.sh` took over from `scripts/mm_chain.sh` at 19:32 IST (the old controller was stopped;
  the sweep runs it had started kept running).

### Judge selection result (25 Dec, 20:22 IST; `results/mm_judge_compare.json`)
- Plateau judge: stopped at 47k steps by the rule (validation real-frame tile accuracy 90.54% at 42k -> 91.01% at
  47k, +0.47 points over 5k, just under the 0.5 threshold; it had gained +0.56 over 40k-45k, so the stop is close to
  the threshold). Max 100k not reached.
- Comparison on one-step decoded validation frames (frames 501-1000 of all 500 validation trajectories, λ = 0 sweep
  run at 10k), wall/free accuracy on visible tiles:

  | judge | real val frames | decoded from z-hat | decoded from real z | memory tiles, z-hat | memory tiles, real z |
  |---|---|---|---|---|---|
  | 20k | 87.0 | 85.7 | 84.6 | 78.8 | 79.7 |
  | plateau (47k) | 91.0 | 88.3 | 86.3 | 77.9 | 79.3 |

- Kept: the plateau judge (higher on decoded frames, and on real frames; no flag). Note for the user: on the memory
  tiles of decoded frames (the category retrieval targets; 988 vs 10,773 in-window tile instances in a sample, so a
  small category) the plateau judge is 0.9 points lower on z-hat frames and 0.4 lower on real-z frames. The
  selection rule as worded uses all visible tiles; reported, not acted on.

### Memory Maze λ sweep result (25 Dec, 23:24 IST; `results/mm_lm_sweep_table.md`, raw `results/mm_lm_sweep.json`)
- Judge: the plateau judge. At 10k against λ = 0: λ = 0.1 and λ = 1 fail the 5% image filter (validation image MSE
  0.00342 and 0.00424 vs 0.00185); λ = 0.01 passes. Selection (best judge free-run accuracy, 1-100, validation;
  within 1 point the smaller λ): λ = 0 75.4%, λ = 0.01 75.2% -> **λ = 0 selected**.
- Launch rule: met via (b): λ = 0 passes the collapse checks and the image filter, and at λ = 0 the gap between judge
  accuracy on one-step frames decoded from z-hat (88.4%) and from real z (86.3%) is 2.0 points (<= 5).
  Main runs launched automatically at 23:25 IST with λ = 0 (A seed 0 continues from the sweep's λ = 0 run at 10k).
- Reported, not acted on: λ = 0.01 more than doubles the free-run cosine z-hat vs z (0.397 vs 0.181 at 10k) at the
  same free-run judge accuracy; for λ = 0.1 and 1 the free-run cosine fell between 5k and 10k (0.476 -> 0.286 and
  0.585 -> 0.314). Never-seen tiles are rare in Memory Maze free-runs from t0 >= 500 (954 of 2.7 million visible
  tile instances), so "seen tiles" and "all visible tiles" coincide.
- Bh chunk table: the measurement after the sweep failed (import-order bug in `pilot_mm/bh_chunks.py`: it imported
  pilot.train before pilot_mm set the memory age buckets; fixed). The Bh smoke run (3 steps, soft phase, 4 chunks)
  passed. The table is now measured at the start of Bh seed 0's run, before it uses the GPU (one job at a time, so
  the GPU is free then); without the table Bh would use 4 chunks for every k above 8 (exact, slower).

### My choices (for approval; listed separately as requested)
1. Pose input: agent_pos as sin/cos at periods 18, 9, 4.5, 2.25, 1.125, 0.5625 tiles, plus agent_dir (dx, dy) and
   its double angle; 28 features -> MLP (28 -> 192 -> 192). The grid used one embedding per row/column/heading;
   Memory Maze pose is continuous.
2. Pixels: encoder input scaled to [-0.5, 0.5]; decoder output + 0.5; MSE against pixels in [0, 1] (choice 1 of 4.3).
3. Batches and targets drawn from per-step seeds (seed, step): identical across variants, and a resumed run sees
   exactly the batches of an uninterrupted one. 4 loader workers (throughput measured in the timing test).
4. Free-run oracle (D): tiles to cover = tiles of the target frame seen in real data at a candidate step
   (j <= min(s-1-W, t0-1)); no window exclusion, since the window holds generated frames; same greedy cover and fill.
5. Judge frames: a pool of 64 frames per trajectory (steps uniform, fixed seed) written once; batches sample the
   pool uniformly. Ceiling pool on the eval trajectories uses steps 500-1000.
6. Validation image MSE during training: 32 fixed validation trajectories every 1,000 steps (cheap curve); the
   sweep's image filter at 10k will use the same measure on all 500 validation trajectories at the snapshot.
7. (Superseded by the user's GPU order: the grid stays paused from the timing test until the Memory Maze main runs
   end.)
8. Parallel runs: as many as fit in 7.6 GB with a 10% margin on the timing test's peak reserved VRAM, at most 4
   (in practice 1; see the pairs note above).
9. Bh chunk budget: 6,600 MiB peak reserved (see above).

### Waiting for the user
- My choices 1-9 above.

## 4.5 Open
- Data fallback if Drive keeps blocking: approved, see 3.4 (use the 11,600 extracted trajectories).
- Sweep details for the latent-matching weight (my proposal, pending): see the message of 2026-12-24 and
  MEMORY_MAZE_PLAN.md.


---

## 4.6 Independent audit, baselines, and eval-only fixes (26 Dec 2026, ~11:30 IST)

*Authorized by the user ("analyse carefully and make decisions on your own guiding your fixes"). Zero changes to running GPU training jobs (`mm_D_s0` untouched) or training recipes.*

### Grid latent-matching rerun (`runs_lm`, λ = 0.1, A and B × 3 seeds): `z-hat` gap settled (`results/diag_zhat_lm.json`)
Measured on the final 15k checkpoints (`pilot.diag_zhat --freerun`, CPU):
- **A (`λ = 0.1`, 3 seeds):** one-step `cos(z-hat, z)` rose from `0.481` → `0.952 ± 0.002`; `L2(z-hat, z) / L2(diff)` fell from `0.925` → `0.306`; decoder accuracy on real `z` rose from `58.3%` → `88.4 ± 1.0%` (gap vs `z-hat` `92.9%` shrank from `34.2` → `4.5 pp`). **Yet free-run memory accuracy remained `19.0 ± 0.3%` (vs `18.1 ± 0.6%` original).**
- **B (`λ = 0.1`, 3 seeds):** one-step `cos(z-hat, z)` rose `0.467` → `0.947 ± 0.001`; decoder on real `z` `57.6%` → `87.1 ± 1.2%`; free-run memory `61.4 ± 0.6%` (vs `61.2 ± 0.3%`), novel `41.5 ± 1.3%` (vs `40.5%`).
- **Conclusion:** Closing the one-step latent mismatch does **not** prevent A's collapse and does **not** remove B's novel-cell advantage. Both flagged conclusions in §1.7 are robust to the latent mismatch.
- **Cosine anisotropy caveat:** `λ = 0.1` raises `cos_z_different_frames` from `~0.09` to `0.52–0.57`. Thus A's `freerun_cos_zhat_z (51–100) = 0.595` sits right at the unrelated-frame floor (`0.566`), whereas B's (`0.771`) stays `+0.25` above its floor (`0.520`). Raw free-run cosine should always be read alongside `cos_z_different_frames`.

### Memory Maze trivial baselines & resolution of the `age 301+` anomaly (`results/mm_baselines_audit.json`, `results/mm_baselines_constant.json`)
Computed on CPU across all 1,000 official Memory Maze eval trajectories (5,371,345 visible tile instances), fitting a per-tile `(y, x)` prior strictly on the frozen 11,100-trajectory training split:
- **Global majority (always predict free):** `72.84%` overall (`70.71%` on `age 26–100`, `76.15%` on `age 101–300`, **`85.54%`** on `age 301+`, **`87.38%`** on `never`).
- **Static per-tile `(y, x)` empirical prior** (16/81 LabMaze pillar tiles have `P(wall) >= 0.5`, up to `0.812`; 20/81 corridor intersections have `P(wall) < 0.05`): **`83.15%`** overall (`82.80%` on `age 26–100`, `83.43%` on `age 101–300`, **`87.69%`** on `age 301+`, **`92.73%`** on `never`).
- **Frozen plateau judge on constant grey (0.5) image + true pose** (100 eval episodes): `66.68%` overall (`70.76%` on `age 301+`).
- **Consequences:**
  1. The `age 301+` accuracy jump (`A 84.4%` vs `78.1%` on `age 101–300`) is a **tile-composition / class-imbalance confound**: `age 301+` tiles are `64.0%` border tiles and only `14.5%` walls (vs `29.3%` walls in `age 26–100`).
  2. Both `mm_A_s0` (`78.14%`) and `mm_B_s0` (`80.66%`) score **below** the static per-tile prior (`83.15%`) over `h 1–100`, dropping below it by `h 11–25` (`A 78.8%`, `B 82.7%`) due to blurry free-running frames evaluated by a sharp-frame-only judge. `B > A` remains consistent across every metric (`+2.5 pp` tile acc, `imgmse 0.0155` vs `0.0167`, `obj 81.1%` vs `79.6%`, `vecmse 5.27` vs `6.53`, `cos 0.388` vs `0.315`), single-seed.

### Eval-only & approved baseline additions (zero impact on running training)
- **`pilot_mm/evaluate.py` & `scripts/mm_test_table.py` (additive, backwards-compatible):**
  - Added exact additive confusion rates (`wall_rec_*`, `free_rec_*`, `wall_prec_*`) across all horizon and age bins so `test_eval.combine` pools **class-balanced accuracy** and **wall F1** exactly — eliminating the age-bin class-imbalance confound for `D s0` and all subsequent runs.
  - Added vectorized GPU **retrieval diagnostics** (`retr_frac_real`, `retr_useful_rate`, `retr_joint_cov`, `retr_joint_cov_real`, plus one-step `retr_joint_cov_mem` / `retr_useful_rate_mem`) for retrieval variants (`B, Bc, Bh, D, E`) so content-only runs (`Bc`, `Bh`) diagnose failure/success mechanisms automatically.
- **`pilot_mm/baselines.py` & `pilot_mm/probes.py`:** Implemented the approved constant baselines, per-frame `MMAutoencoder` baseline, blur-free `ZProbe`, and Memory Maze paper `MapProbe` (4×1024 MLP on `[z_t, h_t] + pose`), ready for GPU use once the main queue finishes.
- **Decisions closed:** §4.5a choices 1–9 are already live in `mm_A_s0`/`mm_B_s0`/`mm_D_s0` and recorded as active. Part-7 extraction remains stopped so all runs stay on the frozen 11,100-trajectory manifest without RAM/disk contention.
- **Grid JEDI-like audit note (for future Memory Maze JEDI planning only; `pilot/` left untouched):** `pilot/train.py:88-91` leaks ground-truth `Ht_next` into `xt` during the 4-step rollout loss, and unweighted `x0`-prediction MSE amplifies low-noise DDIM error by `1/sqrt(1 - alpha_bar)`. Neither affects decoder or Memory Maze results.


### Memory Maze test result: `mm_D_s0` (oracle ceiling, 26 Dec 2026, 13:30 IST; `results/mm_test/mm_D_s0.json`)
- **Training & eval:** 287.3 min training (50k steps, `val_tf = 0.00102`, `val_ro = 0.00142`), 11.4 min test eval (all 1,000 episodes, with new balanced accuracy and retrieval diagnostics). `mm_Bc_s0` started automatically at 13:30 IST.
- **Headline numbers (single-seed `s0`, `h 1–100` free-run, all 1,000 test episodes):**
  - **Raw visible-tile accuracy:** `D 87.9%` (`89.1 → 88.1 → 87.8 → 87.7%` across `h 1–10 / 11–25 / 26–50 / 51–100`), vs `B 80.7%` and `A 78.1%` (static tile prior `83.2%`, real-frame judge ceiling `91.0%`).
  - **Class-balanced accuracy & wall F1:** `D 84.9%` (`wall recall 78.2%`, `free recall 91.6%`, `wall F1 77.9%`), monotonically decaying across age bins (`89.1 → 84.6 → 83.8 → 81.0%`).
  - **Other metrics:** image MSE `0.0053` (**3.1× lower** than `A 0.0167`, **2.9× lower** than `B 0.0155`); object-in-view `89.0%` (vs `A 79.6%`, `B 81.1%`); free-run `cos(z-hat, z) = 0.577` (vs `A 0.315`, `B 0.388`).
  - **Layout generalization:** `88.1%` seen-layout vs `87.9%` unseen-layout (`0.2 pp` gap — zero memorization).
  - **Retrieval diagnostics:** `share real 100.0%`, `useful rate 99.8%`, `joint coverage 100.0%`, `one-step mem joint cov 100.0%`.
- **Scientific takeaway:**
  1. **Memory Maze is NOT saturated and the sharp-frame judge is NOT the ceiling bottleneck:** with good retrieval (`D`), 100-step open-loop accuracy stays at `87.7%` (`h 51–100`), beating the `83.2%` static tile prior by `+4.7 pp` and `A` by `+9.8 pp` (with 3.1× lower pixel MSE).
  2. **Major gap left even for pose-conditioned `B`:** unlike the 2D grid (where `B` closed `101%` of `A → D`), on Memory Maze `B` (`80.7%`) closes only **26.5%** of `A (78.1%) → D (87.9%)`! Even with pose, hard top-8 retrieval over `~500–980` continuous-pose frames only reached `~67%` joint coverage (12-ep CPU check) vs `D`'s `100%`. This makes the upcoming `Bc` and `Bh` (soft-to-hard) runs—and our attention-distillation hypothesis `H1`—even more important on Memory Maze!


### Approved by the user (26 Dec 2026, 16:38 IST): external comparison & new baselines
1. **Official Memory Maze offline map probe (`pilot_mm/probes.py`, `scripts/mm_probe_table.py`):** 4 hidden layers × 1,024 units, `LayerNorm` + `SiLU`, input `[h_t, z_t]` + `agent_pos` + `agent_dir`, trained on cached frozen states (11,100 trajs) to validation plateau on the 500 val trajs (< 0.1 pp walls acc per 1k steps over last 5k, max 100k steps), scored on steps 500–1000 of all 1,000 eval trajs (`all / seen / unseen`). Placed alongside verified PDF numbers from Memory Maze Table 4 and S4WM Table 6 as context only (not headline metric), with all three caveats printed underneath. Runs after the Seed-0 pass.
2. **Full attention:** `C` (`FullPredictor`, already in the Seed-0 queue) is sufficient for now; cross-attention-all-candidates (`a2`) deferred until after `C s0` (and to Arsh's GPUs if needed).
3. **Non-learned geometric picker (`Geom`, `pilot_mm/geom.py`):** Unoccluded 80° FOV frustum over the empty 9×9 arena (`never uses maze_layout`), strictly causal target pose `P[t]` (same pose info as `B`'s query), greedy frustum cover (`k = 8`), evaluated in both normal (`j <= s - 1 - W`) and real-only (`j <= min(s - 1 - W, t0 - 1)`) free-run modes. Tested (`test_geom_picker_causal_and_no_maze_layout`).
4. **Execution order:** `Geom` seed 0 + official MapProbes run via `scripts/mm_seed0_post.sh` right after the current Seed-0 pass (`Bc, Bh, E, C, G`), before Seeds 1–2.
5. **Hard rule (user, 26 Dec 2026):** No picker variant may use simulator labels (map, visibility, oracle picks) as a training signal for the main method; supervised answer-key pickers are allowed only as labelled diagnostics / upper bounds.


### Memory Maze test result: `mm_Bc_s0` & Picker Probability Diagnostics (`B s0`, `Bc s0`), 26 Dec 2026, 19:12 IST
- **`mm_Bc_s0` (B without pose in scorer; `results/mm_test/mm_Bc_s0.json`):** 312.0 min train + 24.9 min test eval (normal + `Bc-real` + one-step).
  - Free-run `h 1–100`: raw **`79.9%`** (vs `A 78.1%`, `B 80.7%`, `D 87.9%`; seen `80.3%` / unseen `79.7%`), **`Bc-real = 79.9%`** (`share real = 99.3%`), **balanced accuracy `74.2%`** (`wall recall 61.7%`, `free recall 86.7%`, `wall F1 62.5%`, monotonic by age `86.2 → 73.7 → 71.1 → 67.0%`), image MSE `0.0172` (worse than `A 0.0167`), object-in-view `77.8%`, `cos(z-hat, z) = 0.349`.
  - Retrieval diagnostics: `useful rate = 56.5%`, `joint coverage = 62.1%` (`61.8%` real picks), one-step memory joint coverage `82.0%`. Formal `E-real` comparison waits on `mm_E_s0`.
- **Arsh's pre-top-k picker probability & `D`-best rank diagnostic (`scripts/mm_picker_probs.py`, 102 rollouts across `N ≈ 200, 500, 900`; `results/mm_picker_diag/mm_{B,Bc}_s0.json`):**
  - `B s0`: `H_norm = 0.842`, `top1·N = 15.4`, `mass_useful = 52.4%` vs `37.5%` base (`1.40×`), `D`-best median rank **`80`** (`41` at `h=1` → `134` at `h=100`), `% in top 8 / 20 / 50 = 12.0% / 22.8% / 39.1%` (`24.5%` top-8 at `h=1` → `5.9%` at `h=100`).
  - `Bc s0`: `H_norm = 0.918`, `top1·N = 7.6`, `mass_useful = 45.4%` (`1.21×`; `1.38×` at `h=1` → `1.11×` at `h=100`), `D`-best median rank **`164`** (`56` at `h=1` → `220` at `h=100`), `% in top 8 / 20 / 50 = 5.5% / 11.0% / 21.9%` (`22.5%` top-8 at `h=1` → `3.9%` at `h=100`).
- **`mm_Bh_s0` chunk table measured cleanly (`results/mm_bh_chunks.json`):** `max_k = {1: 128, 2: 512, 4: ∞}` under `6,600 MiB` budget; estimated 50k train time **`9.34 h`** (finishing ~04:35–05:00 IST, 27 Dec).


### Decisive Teacher-Forced vs. Free-Run `D`-Best Rank Check (`B s0`, `Bc s0`; 26 Dec 2026, 19:24 IST)
Run on the exact same 102 rollouts (`scripts/mm_picker_tf_vs_fr.py`, CPU; `results/mm_picker_diag/mm_{B,Bc}_s0_tf_vs_fr.json`):
- **`B s0` (pose):** Teacher-forced stays **flat** (`h 1–100` median **`34`**, Top-8 **`25.1%`** [`24.5 → 26.5%`], Top-20 `39.8%`, Top-50 `57.9%`); free-run collapses to median **`80`** (`134` at `h=100`), Top-8 **`12.0%`** (`5.9%` at `h=100`). On misses (`rank > 8`), Top-1 is **`94.4%` real** (`93.5%` over `h 17–100`, `90.2%` over `h 51–100`).
- **`Bc s0` (no-pose):** Teacher-forced stays **flat** (`h 1–100` median **`59`**, Top-8 **`16.8%`** [`22.5 → 19.6%`], Top-20 `29.2%`, Top-50 `46.7%`); free-run collapses to median **`164`** (`220` at `h=100`), Top-8 **`5.5%`** (`3.9%` at `h=100`). On misses, Top-1 is **`99.4%` real** (`99.2%` over `h 17–100`).
- **Conclusion:** Free-running retrieval collapse is decisively caused by **query drift (`z-hat`)** (already doubling median rank during `h = 1..16` before any imagined keys exist in the candidate pool)—NOT imagined-key pollution, NOT candidate-pool growth, and NOT memory age.


### Approved by the user (26 Dec 2026, 19:38 IST): labelled `λ = 0.01` Seed-0 experiment
- **Motivation:** The original Memory Maze `λ` sweep (`results/mm_lm_sweep_table.md`) correctly selected `λ = 0` under its rule, but that rule evaluated only no-memory variant `A` (where `λ = 0.01` tied `λ = 0` at `75.2%` vs `75.4%`, passed the 5% MSE and collapse filters, and more than doubled FR `cos(z-hat, z)` from `0.181 → 0.397`). Now that the TF-vs-FR check proved `z-hat` query drift drives free-run retrieval collapse in `B` and `Bc`, we test `λ = 0.01` directly on retrieval.
- **Scope & queue order (does NOT disturb the running `λ = 0` Seed-0 pass):**
  - Core runs: **`A, B, Bc` Seed 0 at `λ = 0.01`** (`runs_mm_lam001/`, 50k steps; `A s0` resumes cleanly from its existing 10k sweep checkpoint `runs_mm_sweep/lam0.01/mm_A_s0`, saving ~47 min; ~13.5 h GPU total).
  - Conditional 4th run: **`Bh` Seed 0 at `λ = 0.01`** (+9.5 h) — **propose with evidence and wait for approval** after `mm_Bh_s0` finishes (not auto-added).
  - Queued right **after** `scripts/mm_seed0_post.sh` (`Geom s0` + official `MapProbe` on all 9 `λ = 0` Seed-0 checkpoints) and **before** Seeds 1–2.
- **Validation-only comparison & no-mixed-`λ` seed rule (`pilot_mm/val_eval.py`, `scripts/mm_lam001_table.py`, `scripts/mm_lam001_post.sh`):**
  - Evaluate `λ = 0` vs `λ = 0.01` **strictly on the 500 held-out validation trajectories** (never test): require no representation collapse (`z_std` and `z_effective_rank >= 50%` of `λ = 0`, reporting `cos_z_different_frames` and `FR cos − diff cos`), `A` does not regress `> 1 pp` on val FR raw acc, and `B` or `Bc` improves BOTH val FR accuracy (raw + balanced) AND val FR `D`-best Top-8 recall / median rank.
  - **Seeds must share one `λ` (never mix `λ = 0` Seed 0 with `λ = 0.01` Seeds 1–2).** Nothing auto-starts Seeds 1–2: if `λ = 0.01` wins on validation, stop and propose with GPU costs: **(a)** keep the main 3-seed table at `λ = 0` and report `λ = 0.01` as a separate labelled experiment with its own seeds; or **(b)** switch the main table to `λ = 0.01` and re-run Seed 0 of every variant (incl. `D, E, C, G, Geom, Bh`).
  - Report official test results (`results/mm_test/` vs `results/mm_test_lam001/`), test TF-vs-FR rank diagnostics, and FR cosine for **both** `λ = 0` and `λ = 0.01` side by side (`results/mm_lam001_comparison.md`).
- **Memory Maze sweep anisotropy check (`scripts/mm_sweep_anisotropy.py` → `results/mm_sweep_anisotropy.json`, 16 val trajs, 4,096 random pairs):**
  - At 10k (`A s0`): `λ = 0` has `FR cos = 0.181`, `diff_cos = 0.082`, **margin `+0.099`** (`h 51–100: +0.041`), `1-step = 0.638` (`+0.556`), `eff_rank = 92.2`; `λ = 0.01` has `FR cos = 0.397`, `diff_cos = 0.139`, **margin `+0.258`** (`2.6×` higher; `h 51–100: +0.183`, `4.5×` higher), `1-step = 0.936` (`+0.797`), `eff_rank = 105.8`.
  - For comparison, 50k `λ = 0` final checkpoints have `diff_cos = 0.126–0.141` (`A +0.189`, `Bc +0.210`, `B +0.251`, `D +0.437`; `1-step cos = 0.679–0.684`). Thus `λ = 0.01`'s cosine gain is genuine drift reduction, not anisotropy inflation.


### Independent Audit Refinements & Next-Stage Proposal (27 Dec 2026, ~03:20 IST)
1. **Queue boundary & `PAUSE_GRID` hardening (`scripts/mm_stop_after_seed0.sh`, `scripts/mm_seed0_post.sh`, `scripts/mm_lam001_post.sh`):**
   - `mm_chain2.sh` lacked `set -e` and ran `rm -f logs/PAUSE_GRID` after `pilot_mm.queue`. Added `scripts/mm_stop_after_seed0.sh` to watch `runs_mm/mm_G_s0/post_done` and kill `mm_chain2.sh` **before** `pilot_mm.queue` while asserting `touch logs/PAUSE_GRID` via `EXIT` traps in both post-Seed-0 scripts.
   - Added automatic `test_eval` backfill for `mm_A_s0` and `mm_B_s0` in `scripts/mm_seed0_post.sh` so `results/mm_test_table.md` has complete class-balanced accuracy and retrieval-diagnostic rows for all Seed-0 variants.
2. **Tie-aware max-coverage recall + exact hypergeometric random-chance baseline + `E` support (`scripts/mm_picker_probs.py`, `scripts/mm_picker_tf_vs_fr.py`):**
   - Pre-`t0` memories have on average `11.6` (`median = 5`) frames tied for the exact same maximum target-tile coverage `rc.max()`, while `qnet/knet` have no recency input. On a 12-traj CPU check (`3,594` steps), scoring the best rank among all tied max-coverage memories (alongside single `d_best`) raised TF Top-8 from `25.7% → 57.0%` (med `34 → 6`) on `B s0` and from `16.8% → 44.5%` (med `56 → 11`) on `Bc s0`, while FR dropped to `31.6%` (`B`) and `19.3%` (`Bc`).
   - Added closed-form hypergeometric random-chance Top-`{8,20,50}` baselines alongside single `d_best` and tie-aware recall, plus `E` (`retrieval == "random"`) support (queued automatically in `mm_seed0_post.sh` once `mm_E_s0` finishes).
3. **Tightened `λ = 0.01` validation decision rule (`scripts/mm_lam001_table.py`, `--n_traj 100` on val):**
   - Requires no collapse (`>= 50%` `z_std` and `eff_rank`), **5% one-step image-MSE check** (`onestep imgmse_zhat <= 1.05×`, while free-run image MSE is reported alongside without vetoing since pixel MSE rewards blur), `A` within `-1.0 pp`, **no picker regressing `> 0.5 pp`** (raw or balanced), and **at least one picker gaining `>= +1.0 pp` on both val FR raw and balanced accuracy** with positive `cos_margin` gain and improved FR Top-8 / median rank (`100` val trajectories = `300` rollouts on GPU).
4. **Next-stage proposal written (not started): [LONGER_ROLLOUT_PROPOSAL.md](file:///home/aarnav/attjep/LONGER_ROLLOUT_PROPOSAL.md):**
   - Covers `rollout_len > W` (`L = 24–32`, iso-decoded-frame `nR = 2, L = 32` fitting 8 GB VRAM in `~5.3–5.8 h`, vs expanded budget on 48/80 GB) to resolve the `L = 4 < W = 16` real-window shielding bottleneck, plus the post-Seed-0 **"pose-free claim" framing decision** (`X` and `mtok` still receive ground-truth pose in `Bc`/`Bh`).


### Memory Maze test result: `mm_Bh_s0` & 3-Way Picker Diagnostic (`B` vs. `Bc` vs. `Bh`), 27 Dec 2026, 04:45 IST
- **`mm_Bh_s0` (content-only scorer, soft-to-hard, no pose in query/key; `results/mm_test/mm_Bh_s0.json`):** 540.3 min (`9.00 h`) train + 24.9 min `test_eval` (normal + `Bh-real` + one-step). `mm_E_s0` started automatically at 04:32 IST.
  - **Free-run `h 1–100`:** raw **`80.6%`** (`87.7 / 83.2 / 80.4 / 78.5%` across `h 1–10 / 11–25 / 26–50 / 51–100`; seen `81.0%` / unseen `80.4%`), **`Bh-real = 80.85%`** (`78.9%` at `h 51–100` — **matches pose-conditioned `B s0` (`80.7%`)**; a 0.15 pp difference on one seed is a tie, not a win, and **all learned pickers [`B 80.7%`, `Bh 80.6% / 80.85%`, `Bc 79.9%`] remain below the static tile prior [`83.2%`] in free-run**), **balanced accuracy `75.7%` (`76.0%` real-only)**, wall recall `65.0%` (`65.5%` real-only), wall F1 `64.5%` (monotonic by age `87.3 → 75.4 → 72.5 → 69.0%`), **image MSE `0.0144`** (better than `B 0.0155`, `A 0.0167`, `Bc 0.0172`), object-in-view `80.9%` (`81.2%` real-only), **FR `cos = 0.392` (`0.400` real-only)** with `diff_cos = 0.125` (`FR − diff` margin **`+0.268`**, `eff_rank = 106.2` — above `Bc +0.210` and `B +0.251`), one-step memory accuracy **`80.6%`** (`86.5%` mem joint cov).
  - **Retrieval diagnostics:** `share real = 76.2%`, `useful rate = 57.9%` (`59.1%` real-only), `joint cov = 62.9%` (`54.8%` real picks; **`63.3%` in `Bh-real`**).
- **3-Way Picker Probability & TF-vs-FR Rank Comparison (102 rollouts, exact tie-aware random chance `14.2%`, single `1.85%`):**
  - **`B s0` (pose):** `H_norm = 0.842`, `top1·N = 15.4`, enrich `1.40×` (`1.57 → 1.34×`); **TF tie-aware Top-8 `56.7%` (med `6`) → FR `32.1%` (med `25`, `h=100: 20.6%`)**; single `d_best` TF `25.1%` (med `34`) → FR `12.0%` (med `80`); **tie-aware miss Top-1 imagined `7.47%` (`h 17–100`) / `11.09%` (`h 51–100`)** (single-miss `6.5%` / `9.8%`).
  - **`Bc s0` (content-only scorer, hard, no pose in query/key):** `H_norm = 0.918`, `top1·N = 7.6`, enrich `1.21×` (`1.38 → 1.11×`); **TF tie-aware Top-8 `45.1%` (med `11`) → FR `19.1%` (med `55`, `h=100: 9.8%`)**; single `d_best` TF `16.8%` (med `59`) → FR `5.5%` (med `164`); **tie-aware miss Top-1 imagined `0.78%` (`h 17–100`) / `0.93%` (`h 51–100`)** (single-miss `0.8%` / `0.9%`).
  - **`Bh s0` (content-only scorer, soft-to-hard, no pose in query/key, normal):** `H_norm = 0.888`, `top1·N = 9.7`, enrich `1.26×` (**`1.56×` at `h=1`** `→ 1.14×`); **TF tie-aware Top-8 `62.7%` (med `4`, `4.4×` chance — above pose `B` `56.7%`) → FR `22.9%` (med `58`, collapsing to roughly chance from `~h 60`: `10.8%` over `h 51–100` vs `13.4%` per-step chance [`0.81×`], `9.0%` over `h 70–100` vs `13.0%` chance)**; single `d_best` TF **`29.7%` (med `26`)** → FR `8.6%` (med `152`); **tie-aware miss Top-1 imagined `41.25%` (`h 17–100`) / `53.44%` (`h 51–100`)** (single-miss `37.9%` / `51.5%`).
  - **`Bh s0` (real-only, candidates restricted to `< t0`, `mm_Bh_s0_real_only_tf_vs_fr.json`):** With TF evaluated on the identical full causal real candidate set (`62.7%` / med `4` tie-aware, `29.7%` / med `26` single), FR tie-aware Top-8 rises **`22.9% → 27.7%`** (med `58 → 39`; single `d_best` `8.6% → 10.4%`, med `152 → 117`). At `h 51–100`, restricting to real candidates recovers **`+8.0 pp`**: `10.8%` (`0.81×` chance, med `104`) → **`18.8%` (`1.24×` vs `15.1%` real-only per-step chance, med `62`)**, staying clearly above chance through `h 65` (`24–25%` vs `14–16%`) before decaying to roughly chance across `h 70–100` (`15.8%` vs `14.9%`, `1.06×`) — cleanly separating imagined-key attraction (`+8.0 pp` recovered at `h 51–100`) from residual `z-hat` query drift against real keys (`62.7%` TF → `18.8%` FR-real at `h 51–100`).
  - **Horizon crossover (`Bh` vs `B`):** In free-run, `Bh` starts above `B` only for the first `~15–20` steps (`h 1–10`: `54.5%` vs `52.9%`, tying through `h 35`); from `~h 25–35` onward, **pose-conditioned `B` crosses over and stays clearly above `Bh`** (`h 70–100`: `B 24.9%` [`1.92×` chance] vs `Bh 9.0%` normal / `15.8%` real-only) — direct evidence that pose in `B`'s query anchors retrieval against `z-hat` drift.
- **Scientific verdict & terminology note:** Soft-to-hard (`Bh`, content-only scorer with no pose in query/key) **decisively improves content-scorer training** in teacher-forced mode (`62.7%` TF tie-aware Top-8 vs `Bc 45.1%`, `B 56.7%`). Its free-run collapse to roughly chance from `~h 60` reflects BOTH query drift (`62.7% → 18.8%` FR-real at `h 51–100`) AND `z-hat ↔ z-hat` imagined-key self-attraction (`53.44%` tie-aware-miss / `50.2%` all-step imagined Top-1 at `h 51–100`). Note: `Bc` and `Bh` are **content-only scorers (no pose in query/key)**, never "pose-free", because ground-truth pose still enters window tokens `X`, memory tokens `mtok`, and the Judge/MapProbe (`F1 vs F3` framing open after Seed 0; `F2` parked).


### Memory Maze Seed-0 Results (`mm_E_s0`, `mm_C_s0`) & Updated Local vs. Arsh-GPU Plan (27 Dec 2026, 14:35 IST)
- **`mm_E_s0` (random retrieval, `results/mm_test/mm_E_s0.json`, 1,000 test episodes, `λ = 0`):**
  - Free-run `h 1–100`: **`79.27%` normal** (`86.0 / 80.2 / 78.6 / 78.0%` across `h 1–10 / 11–25 / 26–50 / 51–100`), **`E-real = 79.28%`** (`seen 79.8% / unseen 79.1%`), **balanced accuracy `73.15%` (`73.16%` real-only)**, wall recall `59.75%` (`59.81%` real-only), wall F1 `61.0%`, img MSE `0.0165`, `FR cos = 0.342`, `share real = 95.2%`, `useful rate = 36.7%`, **`joint cov = 67.9%` (`66.3%` real picks — higher than `Bc` `62.1%` and `Bh` `62.9%` due to random pick diversity, despite lower per-pick useful rate)**.
  - **Seed-0 plain verdict vs. `E-real` (`79.28%`):** **B and Bh beat E-real by >1 pp on seed 0 (B `+1.38 pp`, Bh `+1.32 pp` normal / `+1.56 pp` real-only; single seed; Memory Maze seed spread not yet known).** `Bc` (`79.87%`, `+0.58 pp`) does not. On class-balanced accuracy, `Bh` beats `E-real` by **`+2.54 pp` normal (`75.70%` vs `73.16%`) / `+2.87 pp` real-only (`76.02%`)**, and on wall recall by **`+5.21 pp` normal (`64.96%` vs `59.75%`) / `+5.69 pp` real-only (`65.50%` vs `59.81%`)**. The raw `Bh − E` gap narrows from `+3.07 pp` (`h 11–25`) to `+0.48 pp` normal / `+0.89 pp` real-only (`h 51–100`) as query drift sets in. All pickers remain well below the `83.15%` static tile prior.
- **`mm_C_s0` (full causal history attention, `results/mm_test/mm_C_s0.json`, 256.3 min train + 10.4 min eval, `λ = 0`):**
  - Free-run `h 1–100`: **`81.29%` raw** (`87.6 / 83.1 / 80.9 / 79.7%`; `seen 81.6% / unseen 81.2%`), **`76.21%` balanced** (`65.1%` wall rec, `87.3%` free rec, `65.4%` wall F1), `0.0141` img MSE, **`FR cos = 0.418`**.
  - **Key scientific diagnostic:** Even full causal attention over *every* past frame (zero top-8 selection bottleneck) gains only `+0.44 pp` over `Bh-real` (`80.85%`), still falls short of the `83.15%` static tile prior, and trails Oracle `D` (`87.93%` / `84.87%` bal) by **`-6.64 pp`**. This confirms that the primary bottleneck is `rollout_len = 4 < W = 16` short-rollout training + imagination drift, not top-8 capacity.
- **Approved updated execution plan (user & Carbon audit, 27 Dec 2026 — supersedes the earlier local `λ = 0.01` queue above):**
  1. **`λ = 0.01` (`A, B, Bh`) and the longer-rollout test (`L = 32 > W = 16`, [LONGER_ROLLOUT_PROPOSAL.md](file:///home/aarnav/attjep/LONGER_ROLLOUT_PROPOSAL.md)) will NOT run on this PC** — both are deferred to **Arsh's GPUs** after the local Seed-0 + 3-seed `E/Bh` package is delivered.
  2. **Local watcher chain (`scripts/mm_stop_after_seed0.sh --run-seed0-post` → `scripts/mm_seed0_post.sh`):** after `mm_G_s0` finishes (~19:00 IST), run `A/B` backfill (now including **`B-real`** via `REAL_ONLY_RUNS`), `mm_Geom_s0`, 9 × official `MapProbe`, and `mm_E_s0` picker diagnostics (`probs` + `TF-vs-FR`), then run **exactly four Seed 1–2 jobs (`E:1, Bh:1, E:2, Bh:2` at `λ = 0`, same recipe)** through the scoped allowlist gate (`pilot_mm/queue.py --allow_e_bh_seeds_1_2` + pre-job `C: >= 25 GiB` disk check), regenerate the 3-seed paired `E-real vs Bh` table (raw & class-balanced, `mean ± paired std` with `ddof=1`, `>1 pp` verdict), close the gate, and **STOP** (nothing else queued; `logs/PAUSE_GRID` kept).
