# Reports (snapshot, refreshed 27 Dec 2026 03:54 IST)

- **PLAIN_SUMMARY.md**: start here. What we did and found, in plain language, without tables.
- **REPORT.md**: the full write-up.
  - Part 1: grid study (decoder world model, 7 variants x 2 settings x 3 seeds).
  - Part 2: JEPA-style and JEDI-like extension, including 2.6 diagnostics.
  - Part 3: follow-ups (F-real, B-content, long history).
  - Part 4: Memory Maze (in preparation).
- **summary.md**: every results table (all variants, settings, horizons, categories).
- **convergence.md**: the convergence check for every run.
- **bcontent.md**: B without pose vs B, A, D, E (when available).
- **retrieval_nopose.md**: B without pose, the supervised check and the fixes vs E-real, D, B (joint coverage, redundancy, criterion).
- **lm_sweep_table.md**: the latent-matching weight sweep (per-λ table at 5k and 10k, checks, launch rule).
- **mm_timing_table.md**: Memory Maze timing test (step time and peak VRAM per variant; Bh with each exact memory fix).
- **mm_test_table.md**: Memory Maze test results (official eval split), updated as each main run finishes.
- **mm_probe_table.md**: Official Memory Maze offline MapProbe context comparison (when generated).
- **mm_lm_sweep_table.md**: Memory Maze latent-matching sweep (per-λ table, checks, launch rule).
- **mm_lam001_comparison.md**: Validation-only decision & side-by-side test comparison for λ = 0 vs λ = 0.01 (when generated).
- **figures/**: accuracy-by-horizon plots, example episodes, validation curves, JEDI spread, picker diagnostics.
- **proposals/**: follow-up and rerun proposals, Memory Maze plan, and longer-rollout training proposal.

Times are in IST. Copies of the files at the repository root and in results/; refresh with scripts/refresh_reports.sh.
