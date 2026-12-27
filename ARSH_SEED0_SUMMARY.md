# Memory Maze 9×9 — Seed-0 Preliminary Results Summary

*All numbers below are **seed 0 only** (`50,000` training steps, `11,100` training trajectories, `λ = 0`, 16-frame local window `W = 16`, `k = 8` retrieved frames, 4-step training rollouts `L = 4`; single RTX 3060 Ti 8 GB). Memory Maze seed spread is not yet known; `E` and `Bh` seeds 1–2 are currently running locally.*

---

## 1. Main Metric: 100-Step Free-Run Imagination (1,000 Official Test Episodes)

Five 100-step free-run rollouts per episode (`t0 = 500..900`; 5,000 rollouts total), scored by a frozen pixel-space CNN judge (`47,000` steps; **91.0%** wall/free accuracy on visible tiles of real test frames). Both **raw** and **class-balanced** (`0.5 × (wall_rec + free_rec)`) accuracies are reported because tile visibility skews toward free space over time.

| Variant (Seed 0) | `h 1–10` Raw / Bal (%) | `h 11–25` Raw / Bal (%) | `h 26–50` Raw / Bal (%) | `h 51–100` Raw / Bal (%) | **`h 1–100` Raw / Bal (%)** | Seen / Unseen Raw (%) | FR Cos (`ẑ, z`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **G** (GRU recurrent) | 84.89 / 80.73 | 78.48 / 71.46 | 77.07 / 68.61 | 76.61 / 67.18 | **77.83 / 69.53** | 78.2 / 77.7 | 0.110 |
| **A** (Window only, no memory) | 85.62 / 81.73 | 78.83 / 72.84 | 77.20 / 69.91 | 76.92 / 69.32 | **78.14 / 71.23** | 78.6 / 78.0 | 0.315 |
| **E** (Random memory) | 85.96 / 82.21 | 80.18 / 74.45 | 78.61 / 72.23 | 78.00 / 71.42 | **79.27 / 73.15** | 79.8 / 79.1 | 0.342 |
| **E-real** (Random real `< t0`) | 85.93 / 82.16 | 80.11 / 74.38 | 78.60 / 72.17 | 78.06 / 71.49 | **79.28 / 73.16** | 79.8 / 79.1 | 0.342 |
| **Bc** (Content-only scorer, hard) | 86.70 / 83.12 | 81.11 / 75.80 | 79.11 / 73.26 | 78.51 / 72.33 | **79.87 / 74.16** | 80.3 / 79.7 | 0.349 |
| **Bh** (Content-only scorer, soft→hard) | 87.74 / 84.51 | 83.25 / 78.69 | 80.41 / 75.42 | 78.48 / 73.19 | **80.60 / 75.70** | 81.0 / 80.4 | 0.392 |
| **Bh-real** (`Bh`, real `< t0` only) | 87.74 / 84.51 | 83.25 / 78.69 | 80.47 / 75.50 | 78.94 / 73.80 | **80.85 / 76.02** | 81.2 / 80.7 | 0.400 |
| **B** (Learned scorer, pose in Q/K) | 87.39 / 84.08 | 82.67 / 78.20 | 80.16 / 75.25 | 78.97 / 73.99 | **80.66 / 75.94** | 81.0 / 80.5 | 0.388 |
| **B-real** (`B`, real `< t0` only) | 87.39 / 84.08 | 82.67 / 78.20 | 80.18 / 75.27 | 79.06 / 74.03 | **80.72 / 75.97** | 81.1 / 80.6 | 0.389 |
| **C** (Full-history attention) | 87.58 / 84.32 | 83.12 / 78.57 | 80.91 / 75.73 | 79.67 / 74.13 | **81.29 / 76.21** | 81.6 / 81.2 | 0.418 |
| **Geom** (Frustum overlap, pose+FOV)* | 87.26 / 83.80 | 83.82 / 79.40 | 82.77 / 77.90 | 82.19 / 77.17 | **83.09 / 78.35** | 83.4 / 83.0 | 0.443 |
| **Geom-real** (`Geom`, real `< t0` only)* | 87.26 / 83.80 | 83.84 / 79.42 | 82.97 / 78.21 | 82.73 / 77.96 | **83.41 / 78.82** | 83.7 / 83.3 | 0.454 |
| **D** (Oracle visibility ceiling) | 89.07 / 86.18 | 88.06 / 85.07 | 87.82 / 84.68 | 87.72 / 84.65 | **87.93 / 84.87** | 88.1 / 87.9 | 0.577 |
| *Baseline: always free* | — | — | — | — | *72.8 / 50.0* | — | — |
| *Baseline: static tile prior* | — | — | — | — | ***83.2** / —* | — | — |

*\*`Geom` is a non-learned geometric baseline that uses exact agent position and heading at every step (no maze layout) to select overlapping camera frustums — privileged pose information that the content-only pickers (`Bc`, `Bh`) are not allowed to use in their query/key scorer. Note also that in this initial sweep, pose still enters window and memory tokens (`X`, `mtok`) for all variants; a fully pose-free (`F1`) control is queued for the cluster stage.*

---

## 2. Key Takeaways (Honest Assessment, Seed 0 Only)

1. **Static prior reality check:** On seed 0, **every learned model — including full-history attention `C` (81.29%) — remains below the static tile prior (83.2%)**. `Geom-real` (**83.41%**) vs. the static prior (**83.2%**) is a **tie on one seed** (not a win); oracle `D` (**87.93%**) is the only model clearly above it.
2. **Retrieval quality is the primary bottleneck:** Oracle `D` beats no-memory `A` by **+9.8 pp raw / +13.6 pp balanced**, and beats full-history `C` by **+6.64 pp raw / +8.66 pp balanced**. Keeping retrieval drift-free with exact pose+FOV (`Geom-real`) closes **about one third** of the gap from `C` toward `D` (**+2.12 of 6.64 pp raw**; **+2.61 of 8.66 pp balanced**), confirming that cleaner memory selection helps even over full attention once rollouts run long.
3. **Why the learned content picker stalls — imagination query drift + imagined-key self-attraction (102-rollout rank diagnostic):**
   - `B` and `Bh` beat `E-real` (`79.28%`) by `> 1 pp` on seed 0 (`B`: `+1.38 pp` normal / `+1.43 pp` real-only; `Bh`: `+1.32 pp` normal / `+1.56 pp` real-only; balanced `+2.54 / +2.87 pp`; single seed, spread not yet known).
   - With real frames (teacher-forced), soft-to-hard content-only **`Bh` outperforms pose-based `B`** (**62.7%** vs. **56.7%** tie-aware Top-8 hit rate; median rank **4** vs. **6**; exact random chance **14.2%**, empirical `E` **13.7–14.0%**).
   - During free-run imagination, `Bh` beats `B` only for the first `~15–20` steps, then **collapses to roughly chance by `~h 60`** (**8.8%** at `h 100`), with **53.4%** of its `h 51–100` tied-misses picking its own imagined frames (`Bh-real` improves to **27.7%** overall FR Top-8 and **12.7%** at `h 100`, while pose-anchored `B` stays ~2× chance at **20.6%**). Training currently rolls out only `L = 4 < W = 16` steps, so the scorer rarely trains on drifted queries.

---

## 3. Official Offline MapProbe — Under Investigation

Our audit of the offline Memory Maze MapProbe (`4 × 1024` MLP) identified two bugs in our initial probe training script:
1. **Loss-scale drowning on a shared trunk:** wall BCE (averaged over 81 cells, `~0.44`) was summed directly with unmasked object MSE (`~24.0 → 12.5`) on one shared trunk, creating a **~27× gradient-norm imbalance** that froze the walls head near the constant map while fitting objects.
2. **Premature early stop:** the validation plateau rule halted training at **6,000 steps** (the earliest checkable step) before the walls head broke out of the constant saddle.

The probe forward/target/eval pipeline itself passes a CPU known-answer check (**98.1%** walls accuracy when given the true map; **~80.8%** Constant baseline on random noise). MapProbe numbers are therefore withheld here; a corrected probe (separate walls/objects MLPs matching `pydreamer`, fixed training step budget, and natural raw 3×360 GRU states for `G`) is implemented on the `next-steps` branch and will be re-run before reporting any MapProbe comparison alongside Memory Maze Table 4 / S4WM Table 6 (with training-budget, trajectory-count, and pose-input caveats noted).

---

## 4. Next Steps & Cluster GPU Request

- **Running now locally (finishing ~29 Dec):** `E` and `Bh` seeds 1–2 (`λ = 0`, `L = 4`) to measure 3-seed paired spread (`Bh` vs. `E-real`).
- **Prepared for 48 GB / 80 GB GPUs (`next-steps` branch, setup + run scripts ready):**
  1. **Zero-training drift-mitigation eval** on `Bh s0–s2` (disjoint `TUNE=100 / VERDICT=400 / TEST=1,000` split: `NormBank + Div-MMR`, `Prefix-TTT`, `Tape-Bayes` vs. `Bh-real` and `E-div-real`).
  2. **Longer training rollouts (`L = 32 > W = 16`)** across all six variants (`A, E, Bh, C, D, Geom`) with pre-rollout real-only candidate masking (`j < s`) and a locked `λ ∈ {0, 0.01}` validation screen, followed by `Drift-Distill` and the fully pose-free (`F1`) control.
