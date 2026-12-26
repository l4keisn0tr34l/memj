# Open questions, risks and weaknesses

*Snapshot as of 26 Dec 2026, about 10:45 IST. This file is deliberately critical of the project's own assumptions. Labels are defined in `RESEARCH_HANDOFF.md` §0.*

## 1. Unanswered scientific questions

1. **Does learned *selective* retrieval beat full-history attention anywhere?**
   - On the 300-step grid, B ties C (+0.06 ± 0.34 pp), and C is ahead at h = 100 (60.2 vs 56.7).
   - The setting where selection could win, long histories where full attention is expensive, has not been run (long history, E12).
   - Until it is, the supported claim is only "access to real past latents prevents drift", not "selection is better".
2. **Can retrieval work from content alone, without pose?**
   - On the grid, B without pose is worse than random.
   - The best fix, Bh, beats random real memories (E-real) but closes only 27% of the gap to D.
   - What limits it is open. The candidates are:
     - (a) weak end-to-end gradient through a non-differentiable top-k;
     - (b) generated latents used as free-running queries, which match real keys poorly;
     - (c) flat scores, which make the ranking fragile;
     - (d) capacity of the scorer.
   - Frozen-checkpoint studies show the latents contain the information, since a supervised scorer reaches 60% covering precision.
3. **How much of the "memory benefit" is recall, and how much is anti-drift anchoring?**
   - Random real memories (E) recover about half of the A→D gap in free-running, but only +1.1 pp teacher-forced.
   - So a large part of the free-running benefit is that real latents keep the input distribution familiar, not that the right content is recalled.
   - The brief wanted these separated. The memory/novel split separates them only partly, because anchoring helps every category.
4. **Is A's free-running collapse caused by the latent mismatch?**
   - NEW, UNREVIEWED evidence says mostly not: A with latent matching (λ = 0.1) gets 19.0% vs 18.1%.
   - But the free-run cosine at λ = 0.1 was only 0.53, and the z-hat gap on the rerun's final checkpoints has not been measured. Open.
5. **Why does B close the A→D gap fully in the decoder but only about 80% in JEPA-style and JEDI-like models?**
   - Untested hypothesis: a per-cell reconstruction loss gives the scorer a sharper signal.
   - Confounds: the JEPA/JEDI runs were unconverged and untuned, and the JEPA B result has a large seed spread (55–64%).
6. **Does retrieval help on Memory Maze, and by how much?**
   - So far one seed: B − A = +2.6 pp on free-run judge accuracy (1–100).
   - The effect is far smaller than on the grid (+43 pp).
   - Unknown whether the smaller effect is real (3D, blur, judge ceiling) or reflects metric saturation. Every number is between 76% and 90%, and the constant / per-frame autoencoder baselines are not built yet.
7. **Memory Maze age anomaly.** Tiles last seen 301+ steps ago score higher (A 84.4%) than tiles seen 101–300 steps ago (78.1%). Unexplained.
   - Possible reasons, all untested: different tile mixes per age bin (wall vs free, distance), layout regularities, or the scripted planner's revisit pattern.
   - If the age categories are confounded with tile type, the "seen-age" analysis is weaker than it looks.
8. **The forgetting vs drift split is weak on Memory Maze.**
   - Never-seen tiles are almost absent in free-runs from t0 ≥ 500 (954 of 2.7M visible tile instances).
   - So "seen" ≈ "all", and the novel-cell drift check from the grid has no counterpart there.
   - The approved plan says 15×15 is for the never-seen question. It has not been downloaded.
9. **The drift trade-off:** teacher-forced, B is −2.2 pp below A on novel cells (consistent across seeds). Capacity (4 vs 5 self-attention layers) or distraction by memory? Not separated.
10. **The control setting:** every variant collapses to 15–17% free-running, below the majority baseline (22.7%). Comparisons there are between failures, so "B does no harm when memory is useless" is weakly supported.
11. **The z-hat representation trade-off on Memory Maze:**
    - λ = 0.01 more than doubles the free-run cosine at the same judge accuracy.
    - For λ = 0.1 and λ = 1, the free-run cosine fell between 5k and 10k steps.
    - Whether a tighter shared latent space would change the B vs Bc vs Bh comparison on Memory Maze is unknown. λ = 0 was chosen by the rule.

## 2. Methodological flaws and evaluation weaknesses

- **No convergence.** All 66 original grid runs stopped at 15k steps, and 63 still lost more than 2% of validation loss over the last 3k steps. Memory variants were improving fastest, so gaps could widen and the B/C/D ordering could change. Memory Maze convergence has not been checked yet; the curves exist in `train_log.jsonl`.
- **Three seeds.** Seed spread is small for most grid numbers but large for JEPA B and for Bs, Bh and Bu (2–4 pp). The Memory Maze results so far are single-seed.
- **D is not a ceiling.**
  - D's indices come from the true trajectory, and in free-running about 21–30% of what it retrieves are generated latents.
  - Its greedy cover is not optimised for prediction.
  - B ≥ D from h ≈ 26 on the grid. "Closure ≈ 1.0" should not be read as "B is optimal".
- **Precision against D's set is a weak retrieval measure.** B matches D's accuracy while only 48% of its picks are in D's set. Joint coverage is the better measure; it was added later.
- **Pose everywhere.**
  - Grid and Memory Maze both give true pose to every variant.
  - This makes B a pose lookup. It also means Memory Maze numbers are **not comparable with published Memory Maze results**, whose models get images and actions only and train for 1M steps vs our 50k.
  - The "standard benchmark" request is therefore only partly met. The comparison between our variants is valid; comparison with the literature is not.
- **Memory Maze judge.**
  - Trained on clean real frames only (no blur or noise augmentation), then applied to blurry decoded predictions.
  - Ceiling 91.0% on real test frames; one-step decoded frames 88–90%. Part of every free-run number is judge error on blurry frames.
  - The plateau judge was chosen on all visible tiles, but on memory tiles it is 0.9 pp worse than the 20k judge.
- **Layout overlap.** 295 of 982 distinct test layouts appear in training. This is reported (seen-layout 299 episodes vs unseen 701). So far A and B do about equally on both.
- **λ = 0 on Memory Maze is not the grid's original design.** It includes LayerNorm on z and ẑ, so grid and Memory Maze "no latent loss" conditions differ.
- **Memory Maze validation set** = the last 500 of the extracted training files by name. They come from the same official training distribution; 140 validation layouts also occur in training.
- **Grid novel cells** are 0.75% of targets, so short-horizon novel numbers are noisy (about 15 cells at h = 1).
- **Shared GPU timing.** Grid timings were measured with 3 runs sharing the GPU.
- **The λ choice was made on A**, deliberately to avoid tuning on memory variants. A λ that is best for A may not be best for retrieval variants. Grid: λ = 10 had the best free-run accuracy on A but failed the image filter.

## 3. Missing baselines and ablations

- **Memory Maze:**
  - constant and per-frame autoencoder baselines (approved, not written);
  - the paper's map probe (approved, not written);
  - z-probe secondary metric (approved, not written);
  - judge blur-cost report;
  - convergence curves report.
- **Memory Maze:** F (similarity) and the JEPA/JEDI architectures are not in the plan. JEPA/JEDI "later", with the fixes in `JEPA_JEDI_RERUN_PROPOSAL.md`.
- **Grid:**
  - training-time F-real (only the evaluation-time version was run);
  - D-real (rejected by the user; D stays the ceiling);
  - longer training;
  - W and k ablations (only W = 16, k = 8 were ever run);
  - the effect of the 4-step rollout length.
- **Capacity control:** the retrieval variants have 4 self-attention layers to A's 5 (parameter matching). No ablation separates capacity from memory.
- **Bh components:** whether the gain comes from the soft phase itself, its length, or the geometric narrowing was not ablated.
- **The scorer's training signal:** no straight-through or Gumbel top-k, no REINFORCE-style signal, no differentiable sorting. These are unexplored, not rejected.

## 4. Unverified claims to treat with care

| claim | status |
|---|---|
| "B is mostly a position lookup" | Supported: Bc < E. But "mostly" is an interpretation; B with pose might also use content. |
| "The failure without pose is in the learning signal, not the representation" | Supported by the frozen scorer study (60% vs 18.5% covering precision). That study uses teacher-forced queries only. |
| "Generated queries hurt content retrieval in free-running" | HYPOTHESIS. Consistent with the coverage drop for Bs and Bh, but not isolated. |
| "Latent mismatch did not cause A's collapse" | NEW, UNREVIEWED; partial evidence (E11). |
| "Bh helps" | CONFIRMED by the user's criterion on the grid (3 seeds). On Memory Maze, not yet measured. |
| JEPA/JEDI "closure about 0.8" | Unconverged, untuned; least reliable of the architecture numbers (the user's own assessment). |
| Memory Maze B > A | SINGLE-SEED. |

## 5. Engineering and reproducibility risks

- **Single 8 GB GPU.**
  - Memory Maze runs go one at a time, about 4–5 h each, Bh about 10 h.
  - The full 3-seed plan takes days; the first pass ends about 21:00–22:00 IST, 27 Dec.
  - Any OOM must be handled by an exact fix or by asking the user, never by shrinking the design.
- **Memory Maze data pipeline failed** (part 7, "Cannot allocate memory", 00:01 IST, 26 Dec).
  - 22,897 of about 29,000 training files are on disk, including a partial part 7.
  - The approved full-29k plan is stalled.
  - Current runs use the frozen 11,100-trajectory manifest and are unaffected.
  - Restarting extraction competes with training for the 15.9 GB of RAM. Ask the user first.
  - **Decision needed:** whether later seeds or runs should ever switch to more data. That would break comparability with runs already done, so it is probably not.
- **Disk.** C: is at 41 GB free (95% used). The user's rule is to stop and ask if C: free space drops below 25 GB.
- **WSL / Windows reboots** have interrupted runs before. Runs resume from checkpoints; batches come from per-step seeds, so resumed runs see the same data.
- **Automation does not report.** The queues train and evaluate on their own. Regenerating tables, committing, and telling the user are manual. The previous assistant's watchers end with its session.
- **Bh chunk measurement** runs at the start of Bh seed 0. If it fails, Bh falls back to 4 chunks above k = 8: exact, but slower. Check `results/mm_bh_chunks.json` and the Bh train log when Bh starts.
- **Tests** are split between `tests/` (grid; sets 16 age buckets) and `tests_mm/` (sets 25 age buckets per process). Run them separately.

## 6. Threats to novelty

- **No literature search on retrieval-augmented or memory-augmented world models was done in this project.** Retrieval over past latents, top-k memory attention, episodic memory for model-based RL, and memory in video world models are active areas. The contribution has to be positioned against them before anything is claimed.
- **Full attention over 300–1,000 steps is a strong and simple baseline.** If selection never beats it at affordable lengths, the method's selling point is cost, which has not been measured where it matters.
- **The pose-based success is likely unsurprising** (spatial indexing of memories). The interesting part, content-only retrieval in free-running, is where results are weakest.
- **Topics the handoff request names but the project never touched:** the published JEDI paper, "Understanding the Limits of Latent World Models", EDM-based diffusion world models, language guidance, Dreamer-style actor-critic. If the incoming assistant thinks the project should connect to them, it must read them first. Their relation to this work is unknown.
