# Research ledger: experiments, decisions and verification status

*Snapshot: 26 Dec 2026, about 10:45 IST. All times are IST. Labels are defined in `RESEARCH_HANDOFF.md` §0.*

## How to read this

- "Source" names the file that holds the numbers. `REPORT.md` rounds to 0.1; the JSON files are full precision.
- **"Verified" means the number was produced by the pipeline and cross-checked.** Examples: tests passed, evaluation matches across reruns, the schedule was checked in the logs. No result here has been reproduced by anyone outside this project.
- Every grid run is **unconverged**: 63 of 66 still lost more than 2% of validation loss over their last 3k steps (`results/convergence.md`).

---

## Part I: Experiments

### E1. Grid main study: decoder, 7 variants × 2 settings × 3 seeds (42 runs), 21–23 Dec

**Hypothesis.** Learned retrieval (B) closes the gap between window-only (A) and oracle retrieval (D) on memory-resolvable cells in free-running, without a drift cost on novel cells and without harm in the control setting.

**Setup.**
- 19×19 grid, 7×7 egocentric view, prefix 200 + test 100 steps, W = 16, k = 8, pose input to all variants.
- 15k steps; recipe in `RESEARCH_HANDOFF.md` §4.2.
- Data: `data/revisit_*`, `data/control_*`; 4000 / 200 / 500 episodes.

**Evaluation.**
- Per-cell accuracy, in-map cells only.
- Categories: in-window / memory / novel.
- Horizon bins: 1, 2–10, 11–25, 26–50, 51–100.
- Free-running and teacher-forced.
- Retrieval diagnostics: share of real items, precision against D's set, recall of D's covering steps, useful rate.

**Results.** CONFIRMED. Sources: `results/summary.md`, `results/summary.json`, REPORT Part 1.

Free-running, revisit, 1–100 (%):

| variant | memory | novel | in-window |
|---|---|---|---|
| A | 18.1 ± 0.6 | 16.5 ± 0.3 | 23.9 ± 1.0 |
| B | 61.2 ± 0.3 | 40.5 ± 0.6 | 60.2 ± 0.1 |
| C | 61.2 ± 0.4 | 40.3 ± 0.3 | 57.5 ± 0.7 |
| D | 60.8 ± 0.4 | 39.5 ± 0.3 | 62.8 ± 1.0 |
| E | 40.4 ± 0.3 | 23.6 ± 0.4 | 38.8 ± 0.9 |
| F | 24.8 ± 0.4 | 25.2 ± 0.3 | 31.9 ± 0.2 |
| G | 25.2 ± 0.7 | 18.1 ± 0.2 | 28.0 ± 0.5 |
| majority-class baseline | 22.6 | 23.8 | 22.1 |
| copy-last-observation baseline | 21.4 | 20.6 | 21.5 |

Free-running memory accuracy by horizon bin:
- A: 53.5 → 13.9 (bin 51–100);
- B: 65.0 → 60.1;
- at exact h = 100: B 56.7, C 60.2, D 54.6.

Teacher-forced, memory cells:

| A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|
| 55.5 | 64.5 | 63.3 | 65.5 | 56.6 | 55.9 | 56.0 |

Teacher-forced, novel cells: A 59.2, B 57.0. B is −2.2 ± 0.2 pp, consistent across seeds.

Control setting, free-running memory: every variant 15–17%. Paired B − A:
- memory −1.2 ± 0.9 pp;
- novel −3.2 ± 0.3 pp, consistent.

Retrieval diagnostics, free-running:
- B: 84.3% real, precision against D's set 48.0%, useful rate 82.5%.
- F: 22.3% real overall; 0% real at 51–100.
- D: 78.5% real.

Cost: B trains about 35% slower than A. Peak VRAM 1.2–1.9 GB.

**Interpretation.**
- Access to real past latents prevents the free-running collapse.
- B matches D and ties C at this history length.
- Random real memories (E) recover about half the gap. That is anti-drift anchoring, since E gains only +1.1 pp teacher-forced.
- F fails because its memory fills with its own generated latents.
- G is little better than A.

**Limitations.**
- Unconverged.
- Pose is given everywhere.
- D is not a true ceiling: B ≥ D from h ≈ 26 on, and D retrieves about 30% generated latents by 51–100.
- Novel cells are only 0.75% of targets.
- Possible latent-space confound (E10). E11 now weakens it.

**Verified.**
- 89 unit tests passed before and after training (`logs/stage2_tests_final.log`). They cover no future leakage, strict window, retrieval candidates, free-running ignoring test observations, and incremental = recompute.
- Three control runs (D s1, E s1, F s1) were resumed after a Windows-update reboot, with RNG and optimiser state restored.

### E2. Trivial baselines (evaluation only), 23 Dec

- Majority class and copy-last-observation; numbers in the E1 table.
- **Result.** A falls below both baselines on memory cells from somewhere between h = 10 and h = 25. CONFIRMED.

### E3. JEPA-style extension: A, B, D, E × 3 seeds, revisit (12 runs), 22–24 Dec

**Hypothesis.** B also closes the A→D gap when the model predicts latents instead of observations.

**Setup.**
- EMA target encoder (momentum 0.996 → 1.0), VC regulariser 1.0 / 0.04, online encoder trained, 15k steps.
- Readout: a post-hoc probe on frozen target latents. It reads real latents at 97–98%.

**Results.** CONFIRMED but noisy. REPORT 2.1.

Free-running memory, 1–100:

| variant | mean ± sd | per seed |
|---|---|---|
| A | 20.1 ± 0.9 | |
| B | 58.3 ± 3.7 | 55.2 / 63.5 / 56.2 |
| D | 68.0 ± 0.5 | |
| E | 41.5 ± 0.6 | |

- Closure: 0.80 free-running, 0.49 teacher-forced.
- D − B = +9.7 ± 4.2 pp, positive in every seed.

**Interpretation.**
- B does not fully match D in this architecture.
- HYPOTHESIS, untested: the per-cell loss in the decoder gives the scorer a sharper signal.

**Limitations.**
- Large B seed spread.
- The probe readout makes absolute numbers incomparable with the decoder.
- Unconverged.

### E4. "JEDI-like" extension (predictor with a diffusion head): A, B, D, E × 3 seeds, revisit (12 runs), 22–24 Dec

**Setup.**
- Denoiser: MLP, 1.6M parameters, x0-prediction, cosine 1000-step schedule, 50-step DDIM.
- 8 samples per rollout.
- Rollout loss uses a one-shot x0 estimate at a random noise level.

**Results.** CONFIRMED. REPORT 2.2.

Free-running memory, 1–100, per-sample accuracy:

| variant | per sample | probe(mean of 8 latents) |
|---|---|---|
| A | 16.5 ± 0.2 | 16.2 |
| B | 34.8 ± 1.6 | 45.7 |
| D | 39.7 ± 0.4 | 51.3 |
| E | 23.4 ± 1.0 | 30.2 |

- Closure: 0.79 per sample, 0.31 teacher-forced.
- Teacher-forced memory accuracy for A (38.7%) is below the copy-last baseline (40.3%).
- In-window teacher-forced accuracy is 81–83%; the decoder and JEPA reach 90–95%.
- Spread (the share of sample pairs that disagree on a cell):
  - memory cells: A 83%, B 66%, D 63%;
  - retrieval makes the samples agree more.

**Interpretation.**
- The weakest architecture here.
- The head loses information even one step ahead.
- Samples are too spread out, not collapsed (E9 d).

**Limitations.**
- Tiny, untuned denoiser (by rule: no extra tuning for one architecture).
- Unconverged.

### E5. F-real (evaluation only, existing F checkpoints), 24 Dec

**Hypothesis.** F fails because generated latents pollute its memory.

**Result.** CONFIRMED.
- Free-running memory: F 24.8 → F-real 39.9 ± 1.1, about equal to E (40.4).
- Teacher-forced F-real equals F exactly, as it should.

**Interpretation.**
- Pollution explains part of F's failure.
- Even restricted to real items, raw latent similarity is no better than random.

### E6. B-content (Bc: B without pose in the scorer's query and keys), 3 seeds × revisit/control, done 25 Dec 02:01

**Hypothesis.** B is more than a position lookup.

**Results.** CONFIRMED. Sources: `results/bcontent.md`, REPORT 3.2.

| variant | free-running memory | teacher-forced memory |
|---|---|---|
| Bc | 36.1 ± 1.0 | 56.2 ± 0.1 |
| E | 40.4 | 56.6 |
| E-real | 42.0 ± 0.5 | |
| B (with pose) | 61.2 | |

Paired per-seed differences, free-running:
- Bc − E: −4.2 / −5.8 / −3.1.
- Bc − E-real: −5.7 / −6.7 / −5.4.

Scorer and coverage diagnostics:
- Precision against D's set: 2.3–2.8%, below chance (3.5%).
- Scores are nearly flat: entropy over the selected 8 is 0.995; top-1 probability 0.027.
- Joint coverage: Bc 41% free-running, 31% teacher-forced; E 55%.
- A scorer trained on the frozen Bc latents finds covering steps 60% of the time, against 18.5% for random. So the information is in the latents.

**Interpretation.**
- Without pose, the end-to-end-learned scorer is worse than random.
- B's +20.8 pp over E relies on pose.

**Corrections made during the project.** An early claim that Bc's picks are redundant was only partly supported and was corrected in REPORT. Low coverage is the established cause.

### E7. Frozen-checkpoint scorer study (CPU, Bc checkpoints), 25 Dec

**Question.** Which scorer design would work if trained directly on the covering-set target?

**Results.** CONFIRMED. Source: `results/scorer_probe_s{0,1,2}.json`.

Values are precision against the covering set / precision against D's set / weighted coverage, per seed:

| design | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| current design (query from the current token, MLP) | 60.7 / 22.9 / 79.7 | 60.4 / 22.4 / 79.2 | 60.0 / 22.6 / 78.8 |
| B-ctx | 61.3 / 21.8 / 79.3 | 61.1 / 21.4 / 78.8 | 60.7 / 21.8 / 78.6 |

- B-ctx gains +0.6 to +0.7 pp on covering-set precision but loses on the other two measures.
- **Decision:** B-ctx left out (user). B-ctxkey dropped: no gain at 2.6× the cost.

### E8. Retrieval fixes without pose (grid, decoder, revisit, 3 seeds each), 25 Dec

**Success criterion (user).** A fix "helps" only if it beats **E-real** on free-run memory accuracy in all 3 seeds, by more than the seed spread. The seed spread is the std of the per-seed paired differences.

Sources: `results/retrieval_nopose.md`, REPORT 3.4.

| variant | free-run memory | TF memory | FR / TF joint coverage | per-seed − E-real (FR) | helps? |
|---|---|---|---|---|---|
| Bs (supervised diagnostic) | 45.6 ± 2.4 | 58.8 ± 0.0 | 64.9 / 84.9 | +2.5 / +7.5 / +0.8 (spread 2.8) | no (diagnostic; seed 2 inside the spread) |
| **Bh (soft→hard)** | **47.2 ± 1.7** | 58.3 ± 0.8 | 66.7 / 74.1 | **+6.3 / +6.7 / +2.5 (spread 1.9)** | **yes** |
| Bu (utility) | 37.3 ± 4.1 | 57.9 ± 0.5 | 56.3 / 82.1 | −1.3 / −2.1 / −10.7 | **no (ABANDONED)** |

- Bh closes 27% of the E-real→D gap.
- Bs and Bh both lose coverage when free-running (Bs 85 → 65%, Bh 74 → 67%). B with pose stays at 98%.
- Bu shifts to generated picks during free-running (share real 75 / 89 / 48%). Its scores are almost exactly flat (std 0.23).

Real-only re-evaluation (evaluation only; `result_real.json`), free-running memory:
- Bs-real 47.0 (passes the criterion);
- Bu-real 40.5 (fails);
- Bh-real 47.7 (passes).

**Interpretation.**
- The soft-attention warm-up fixes the ranking well enough to beat random real memories.
- Most of the gap to pose-based retrieval remains.
- HYPOTHESIS, consistent with the data but not proven: content queries built from generated latents match real keys less well.

**Verified.**
- Bh schedule checked in every seed's log.
- A Bu bug that would have produced NaN (inf × 0) was found and fixed before any Bu run, with a regression test.

### E9. JEPA/JEDI diagnostics (evaluation only), 24 Dec

All CONFIRMED.

- **(a) Online vs target encoder.** Cosine 0.997–0.998; L2 0.68–0.89, against 15.98 between different observations. The two encoders are nearly identical.
- **(b) Share of real items in B's retrievals.** Decoder 84.3%, JEPA 85.4%, JEDI 86.1%.
- **(c) Re-evaluation with target-encoder latents everywhere.** Closure unchanged: JEPA 0.80 → 0.80, JEDI 0.79 → 0.79; at most 0.1 pp per seed. Mixing the two encoders is **not** why B falls short of D.
- **(d) JEDI sample spread.**
  - Pairwise L2 between samples: 7.5–8.3.
  - Sample to target: 7.8–8.6.
  - Sample mean to target: 5.9–6.6.
  - Samples are too spread out, not collapsed.

### E10. z-hat gap diagnostic, grid decoder (CPU, existing checkpoints), 24 Dec

**Result.** CONFIRMED. Source: `results/diag_zhat.json`.
- One-step cosine(ẑ, z) 0.46–0.49 (G 0.29).
- The decoder reads real z at 57–60% (G 45%) and ẑ at 92–93%.
- Free-running cosine (validation, seed 0): A −0.04, B 0.15 (`results/diag_zhat_val_freerun.json`).

**Interpretation.** Free-running histories mix two latent spaces. Two conclusions were flagged as possibly confounded:
- A's collapse;
- B's novel-cell advantage.

### E11. Grid latent-matching sweep and rerun (λ · MSE of LayerNormed ẑ vs sg(z)), 25 Dec onwards

**Sweep.** A seed 0, λ ∈ {0, 0.1, 1, 10}, validation set, at 10k steps. CONFIRMED. Sources: `results/lm_sweep_table.md`, `results/lm_sweep.json`.

| measure | λ = 0 | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|---|
| free-run cosine | 0.077 | 0.528 | 0.680 | 0.592 |
| decoder accuracy on real z | 69.7 | 88.1 | 89.3 | 80.7 |
| validation CE (limit 0.2104) | 0.2004 | 0.2028 | 0.2515 (fail) | 0.5661 (fail) |
| validation free-run, all cells | 23.5 | 24.8 | 22.1 | 26.2 |

- **λ = 0.1 selected.** The launch rule held, and the 14 runs launched automatically on 25 Dec at 16:08 IST.
- Noted, not acted on:
  - λ = 10 has the best free-run accuracy but fails the image filter.
  - Latents of different frames become more alike at λ = 0.1: cosine between frames 0.07 → 0.44.

**Rerun.** Order A, B, Bh, Bc, D; 3 seeds each.
- A and B done. **NEW, UNREVIEWED:**

  | variant | original | λ = 0.1 |
  |---|---|---|
  | A, free-running memory | 18.1 | 19.0 ± 0.3 |
  | B, free-running memory | 61.2 | 61.4 ± 0.6 |
  | A, novel | 16.5 | 17.5 |
  | B, novel | 40.5 | 41.5 |

- Bh, Bc, D: **paused, waiting for Memory Maze to finish.**
- Not yet measured: the z-hat gap on the final rerun checkpoints, and the grid rerun report.

### E12. Long history: 41×41 map, 1,000-step prefix, 25 age buckets; A, B, C, D

- **Status: PROPOSED, APPROVED, data generated (`data_long/`), NOT RUN.** Moved after Memory Maze (user, 25 Dec). Estimated about 12 h on this PC.
- Benchmark measured on synthetic data:

  | variant | s/step | peak VRAM |
  |---|---|---|
  | A | 0.17 | 2.5 GB |
  | B | 0.24 | 3.3 GB |
  | C | 0.27 | 4.8 GB |
  | D | 0.21 | 2.6 GB |

  Source: `FOLLOWUP_PROPOSAL.md`.

### E13. Memory Maze infrastructure checks, 23–25 Dec

All CONFIRMED.
- **Ray-caster** validated against MuJoCo depth renders (400 frames): recall 0.987, precision 0.904. Source: `scripts/mm_validate_raycast.py`.
- **Data facts:**
  - action[t] produced image[t];
  - objects red/green/blue;
  - maze_layout indexed [y, x];
  - agent_pos is (x, y).
  These are unit-tested.
- **Timing test, first attempt:** failed with an uncaught OOM (Bh soft phase). The other variants were not timed, and the grid B batch started by accident. It was kept running as instructed. Fixed, and the second attempt passed.
- **Timing table** (`results/mm_timing_table.md`):
  - 50k steps alone: A 3.9 h, B 4.7, C 4.0, D 4.6, E 4.4, G 4.9, Bc 4.6.
  - Bh soft phase at full width: OOM without a fix. 4 chunks: 1.275 s/step.
  - No pair of runs fits in 8 GB.
- **Judge:**
  - 20k-step judge: real validation accuracy 87.0%, decoded from ẑ 85.7%.
  - Plateau judge (47k steps): 91.0%, decoded from ẑ 88.3%.
  - Plateau judge kept.
  - On memory tiles it is 0.9 pp lower on ẑ frames. Reported, not acted on.

### E14. Memory Maze λ sweep, A seed 0, 10k steps, validation, plateau judge (25 Dec, 23:24)

CONFIRMED. Source: `results/mm_lm_sweep_table.md`.

| measure | λ = 0 | λ = 0.01 | λ = 0.1 | λ = 1 |
|---|---|---|---|---|
| free-run cosine | 0.181 | 0.397 | 0.286 | 0.314 |
| one-step cosine | 0.638 | 0.936 | 0.932 | 0.925 |
| judge accuracy, decoded from ẑ / from real z (%) | 88.4 / 86.3 | 88.5 / 89.1 | 86.0 / 87.0 | 85.3 / 86.3 |
| validation image MSE | 0.00185 | 0.00193 | 0.00342 (fail) | 0.00424 (fail) |
| validation free-run accuracy (%) | 75.4 | 75.2 | 74.9 | 76.8 |

- **λ = 0 selected:** within 1 pp of λ = 0.01, so the smaller λ.
- Launch via rule (b): the gap at λ = 0 is 2.0 pp ≤ 5.
- Noted:
  - For λ = 0.1 and λ = 1, the free-run cosine fell between 5k and 10k.
  - Never-seen tiles are rare: 954 of 2.7M.

### E15. Memory Maze main runs: A, B, D, Bc, Bh, E, C, G × 3 seeds, 50k steps, λ = 0 (running since 25 Dec, 23:25)

Done:

| run | status | train time | eval time | result |
|---|---|---|---|---|
| A s0 | done | 220 min (continued from the sweep's 10k checkpoint) | 7.4 min | free-run 1–100: 78.1 |
| B s0 | done | 311 min (50k steps, 0.37 s/step) | about 8 min | free-run 1–100: 80.7 |

Both are SINGLE-SEED. Full table in `RESEARCH_HANDOFF.md` §6.5; sources `results/mm_test/*.json` and `results/mm_test_table.md`.

- D s0: training since 08:31 IST, 26 Dec.
- Remaining first pass (Bc, Bh, E, C, G): ETA about 21:00–22:00 IST, 27 Dec.

### E16. Incidents and failed jobs (not hidden)

- **Laptop rejected.** Only 1.6 GB free disk.
- **Kaggle rejected.** No bf16 on T4/P100, plus a weekly GPU cap.
- **Arsh's cluster:** queued 3–4 days when first asked; not used.
- **Windows-update reboot (23 Dec):** 3 runs resumed from checkpoints.
- **First Memory Maze timing attempt:** uncaught OOM (see E13).
- **`bh_chunks` measurement (25 Dec, 23:24):** import-order bug. Fixed, and the measurement moved to the start of Bh s0. Bh falls back to 4 chunks above k = 8 if the table is missing (exact, slower).
- **Memory Maze data extraction, part 7: FAILED, "Cannot allocate memory", at 00:01 IST, 26 Dec.**
  - The zip was kept.
  - The pipeline has not been restarted, and nobody noticed until this handoff.
  - Training is unaffected: the manifest is frozen at 11,100 training / 500 validation from parts 0–3.
- **Google Drive** temporarily blocked downloads after heavy use (24–25 Dec). That is why only 11,600 trajectories were available when training had to start. The data fallback was approved.

---

## Part II: Decisions log (who, when, why)

| # | decision | by | date | reason |
|---|---|---|---|---|
| 1 | Pose (row, col, heading) as input to every grid variant; the policy never attempts blocked moves | user | 21 Dec | Otherwise D ≈ A is uninterpretable; pose then leaks nothing about walls |
| 2 | JEPA-style and JEDI-like only for A/B/D/E, revisit | user | 21 Dec | scope |
| 3 | JEDI rollout loss uses a one-shot x0 estimate; 1000-step schedule, 50-step DDIM | user | 21 Dec | full sampling with gradients is too expensive |
| 4 | Oracle and categories count in-map cells only; all-cells numbers secondary | user | 21 Dec | out-of-map walls are trivially predictable |
| 5 | 15k steps for all; then no resume to 30k; convergence stated as a limitation | user | 21 / 23 Dec | time |
| 6 | Trivial baselines added | user | 23 Dec | calibrate A |
| 7 | Run on the local PC, 3 jobs at a time (grid) | user | 21–22 Dec | cluster queued, Kaggle rejected |
| 8 | JEPA/JEDI choices by Claude OK'd, except #1 (online/target space), which got a diagnostic | user | 24 Dec | |
| 9 | JEDI described as "a predictor with a diffusion head" | user | 24 Dec | not a reimplementation of published JEDI |
| 10 | Corrected JEPA/JEDI 30k rerun (no EMA, LR sweep, larger denoiser / v-prediction) **not run**; JEPA/JEDI later on Memory Maze only | user | 24 Dec | cost (about 32 h) |
| 11 | Follow-ups: F-real, B-content, long history (41×41, extended age buckets) | user | 24 Dec | |
| 12 | Memory Maze: official offline 9×9 data; full 29k approved with conditions; 50k steps; variants A, B, C, D, E, G; decoder architecture; 3 seeds | user | 24 Dec | standard benchmark (Arsh's request) |
| 13 | Main metric: one shared, frozen pixel-space judge (not per-variant probes; re-encoding rejected as confounded by blur robustness) | user | 24 Dec | |
| 14 | Latent matching (option 3) with LayerNorm without affine; λ swept on A only | user | 24 Dec | z-hat gap |
| 15 | Memory Maze with pose for every variant, plus Bc (and later Bh) | user | 25 Dec | Bc results showed content-only retrieval at chance |
| 16 | E-real as the success bar for content-only fixes; seed spread = std of paired differences | user | 25 Dec | random real memories already help |
| 17 | B-ctx left out; B-ctxkey dropped | user | 25 Dec | frozen study showed no clear gain |
| 18 | tau_min = 0.002, fixed 2,000-step warm-up for Bu | user | 25 Dec | |
| 19 | B-best = Bh; **Bu closed**; D stays the ceiling (no D-real, no D-nopose runs, since D-nopose = D in the code) | user | 25 Dec | |
| 20 | Memory Maze is the main deliverable; grid yields the GPU | user | 25 Dec | |
| 21 | Grid latent-matching rerun: λ sweep {0, 0.1, 1, 10}; launch rule; order A, B, Bh, Bc, D | user | 25 Dec | |
| 22 | Memory Maze validation = last 500 of the 11,600; test = official eval split; seen / unseen-layout split reported | user | 25 Dec | |
| 23 | Memory Maze launch rule (a) / (b) | user | 25 Dec | |
| 24 | Bh exact memory fix: 4 chunks only while needed (adaptive); no reduction of candidates, batch or model | user | 25 Dec | rule 1 |
| 25 | Main-run order A, B, D, Bc, Bh, E, C, G per seed; one run at a time; Arsh's GPUs not planned yet | user | 25 Dec | no pair fits in VRAM |
| 26 | Judge retrained to a plateau; keep whichever judge scores higher on decoded validation frames | user | 25 Dec | |
| 27 | E-real, Bc-real and Bh-real evaluations on Memory Maze; free-run cosine for every variant | user | 25 Dec | |

**Claude's choices still awaiting approval** (REPORT §4.5a, "My choices" 1–9):
1. Continuous pose features.
2. Pixel scaling.
3. Per-step batch seeds; 4 loader workers.
4. Free-run oracle tile rule.
5. Judge frame pools (64 frames per trajectory).
6. Validation-MSE curve on 32 trajectories.
7. Superseded.
8. Parallel-run margin.
9. Bh chunk budget of 6,600 MiB.

The user replied "All approved" to an adjacent message. Claude asked whether that covered these choices; the user has not answered.

### Abandoned or closed (do not treat as current objectives)

| item | why |
|---|---|
| B-util (Bu) | Fails the criterion in all seeds; closed by the user |
| B-ctx, B-ctxkey | No clear gain in the frozen study |
| B-best as a new combination | Only Bh helped, so B-best = Bh |
| D-nopose, D-real runs | D-nopose is identical to D in the code; D stays the ceiling |
| Resume grid runs to 30k | User decision (time) |
| 32 h corrected JEPA/JEDI grid rerun | User decision; JEPA/JEDI to be planned for Memory Maze later |
| Diversity-aware selection follow-up for Bu | Its trigger condition (ranks well but low coverage) was not met |
| Memory Maze without pose as the main setting | Reversed after B-content; pose kept, Bc and Bh added |
| View probe per variant (Memory Maze) | Replaced by the shared judge |
