#!/usr/bin/env bash
# Copy the current report, results tables, proposals and figures into reports/ (one folder to read everything).
set -e
cd /home/aarnav/attjep
rm -rf reports && mkdir -p reports/figures reports/proposals
cp REPORT.md PLAIN_SUMMARY.md reports/
cp results/summary.md results/convergence.md reports/
[ -f results/bcontent.md ] && cp results/bcontent.md reports/ || true
[ -f results/retrieval_nopose.md ] && cp results/retrieval_nopose.md reports/ || true
[ -f results/lm_sweep_table.md ] && cp results/lm_sweep_table.md reports/ || true
[ -f results/mm_timing_table.md ] && cp results/mm_timing_table.md reports/ || true
[ -f results/mm_test_table.md ] && cp results/mm_test_table.md reports/ || true
[ -f results/mm_probe_table.md ] && cp results/mm_probe_table.md reports/ || true
[ -f results/mm_lm_sweep_table.md ] && cp results/mm_lm_sweep_table.md reports/ || true
[ -f results/mm_lam001_comparison.md ] && cp results/mm_lam001_comparison.md reports/ || true
cp results/scorer_probe_s*.json results/util_scale.json reports/ 2>/dev/null || true
cp -r figures/. reports/figures/
cp FOLLOWUP_PROPOSAL.md JEPA_JEDI_RERUN_PROPOSAL.md GRID_LATENT_MATCH_PROPOSAL.md GRID_BC_SUPERVISED_PROPOSAL.md GRID_RETRIEVAL_FIXES_PROPOSAL.md MEMORY_MAZE_PLAN.md reports/proposals/
[ -f LONGER_ROLLOUT_PROPOSAL.md ] && cp LONGER_ROLLOUT_PROPOSAL.md reports/proposals/ || true
cat > reports/README.md <<MD
# Reports (snapshot, refreshed $(TZ=Asia/Kolkata date '+%d %b %Y %H:%M IST'))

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
MD
