# Memory Maze test results (official eval split, 1,000 episodes)

Judge: runs_mm/judge_plateau/judge.pt (47000 steps). Wall/free accuracy on visible tiles of real test frames (steps 500-1000): 91.0%. One-step decoded accuracy per variant: column 'one-step, from z-hat' below. Values: seed mean (per seed in brackets).

## Free-run, all episodes: judge wall/free accuracy on visible tiles (%) by horizon, and more

| variant | seeds | h 1-10 | h 11-25 | h 26-50 | h 51-100 | h 1-100 | seen 101-300 steps ago | seen 301+ ago | object in view | image MSE | cosine z-hat vs z, 1-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A window | 0,1 | 85.6 (85.6, 85.7) | 79.0 (78.8, 79.1) | 77.5 (77.2, 77.8) | 77.2 (76.9, 77.5) | 78.4 (78.1, 78.6) | 78.3 (78.1, 78.6) | 84.7 (84.4, 84.9) | 77.6 (79.6, 75.6) | 0.0174 (0.0167, 0.0180) | 0.301 (0.315, 0.286) |
| B learned (pose) | 0,1 | 87.4 (87.4, 87.4) | 82.6 (82.7, 82.6) | 80.2 (80.2, 80.3) | 79.1 (79.0, 79.1) | 80.7 (80.7, 80.8) | 80.2 (80.2, 80.3) | 86.0 (86.1, 85.9) | 81.6 (81.1, 82.2) | 0.0145 (0.0155, 0.0135) | 0.401 (0.388, 0.414) |
| D oracle | 0,1 | 89.1 (89.1, 89.1) | 88.1 (88.1, 88.1) | 87.8 (87.8, 87.8) | 87.7 (87.7, 87.7) | 87.9 (87.9, 87.9) | 88.3 (88.3, 88.3) | 91.7 (91.6, 91.9) | 88.9 (89.0, 88.9) | 0.0053 (0.0053, 0.0052) | 0.578 (0.577, 0.579) |
| Geom frustum (pose+FOV) | 0 | 87.3 | 83.8 | 82.8 | 82.2 | 83.1 | 82.5 | 86.4 | 81.3 | 0.0113 | 0.443 |
| Bc content-only scorer (no pose in query/key) | 0 | 86.7 | 81.1 | 79.1 | 78.5 | 79.9 | 79.6 | 85.7 | 77.8 | 0.0172 | 0.349 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 0,1,2 | 87.6 (87.7, 87.7, 87.4) | 83.2 (83.2, 83.3, 83.0) | 80.4 (80.4, 80.6, 80.3) | 78.8 (78.5, 79.1, 78.9) | 80.8 (80.6, 81.0, 80.7) | 80.1 (79.8, 80.3, 80.0) | 85.9 (86.0, 85.8, 86.0) | 80.7 (80.9, 80.8, 80.4) | 0.0146 (0.0144, 0.0151, 0.0145) | 0.396 (0.392, 0.406, 0.389) |
| E random | 0,1,2 | 85.9 (86.0, 85.9, 85.9) | 80.0 (80.2, 79.8, 80.1) | 78.5 (78.6, 78.3, 78.6) | 77.9 (78.0, 77.7, 78.1) | 79.2 (79.3, 79.0, 79.3) | 78.9 (79.1, 78.7, 79.1) | 85.0 (85.1, 85.0, 84.9) | 79.6 (80.0, 80.3, 78.5) | 0.0165 (0.0165, 0.0160, 0.0170) | 0.337 (0.342, 0.342, 0.326) |
| C full history | 0 | 87.6 | 83.1 | 80.9 | 79.7 | 81.3 | 80.7 | 86.0 | 81.4 | 0.0141 | 0.418 |
| G GRU | 0 | 84.9 | 78.5 | 77.1 | 76.6 | 77.8 | 77.9 | 84.5 | 77.5 | 0.0205 | 0.110 |
| *baseline: always free* | — | — | — | — | — | 72.8 | 76.2 | 85.5 | — | — | — |
| *baseline: static tile prior* | — | — | — | — | — | 83.2 | 83.4 | 87.7 | — | — | — |

## Free-run class-balanced accuracy & wall F1 (%) — unconfounded across age bins

| variant | bal acc h 1-100 | wall rec | free rec | wall F1 | bal age 1-25 | bal age 26-100 | bal age 101-300 | bal age 301+ |
|---|---|---|---|---|---|---|---|---|
| A window | 71.0 (71.2, 70.7) | 54.8 (56.1, 53.5) | 87.2 (86.4, 88.0) | 57.9 (58.2, 57.6) | 85.2 (85.3, 85.2) | 70.3 (70.5, 70.1) | 67.5 (67.9, 67.1) | 61.7 (62.2, 61.2) |
| B learned (pose) | 76.0 (75.9, 76.1) | 65.7 (65.6, 65.8) | 86.3 (86.3, 86.3) | 64.9 (64.8, 65.0) | 87.0 (87.0, 87.0) | 75.6 (75.5, 75.6) | 73.2 (73.1, 73.3) | 69.6 (69.6, 69.5) |
| D oracle | 85.0 (84.9, 85.1) | 78.5 (78.2, 78.9) | 91.4 (91.6, 91.3) | 78.0 (77.9, 78.0) | 89.2 (89.1, 89.3) | 84.7 (84.6, 84.8) | 84.0 (83.8, 84.1) | 81.4 (81.0, 81.7) |
| Geom frustum (pose+FOV) | 78.3 | 68.0 | 88.7 | 68.6 | 87.2 | 78.5 | 75.3 | 68.3 |
| Bc content-only scorer (no pose in query/key) | 74.2 | 61.7 | 86.7 | 62.5 | 86.2 | 73.7 | 71.1 | 67.0 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 75.9 (75.7, 76.3, 75.8) | 65.3 (65.0, 66.1, 65.0) | 86.5 (86.4, 86.5, 86.6) | 64.8 (64.5, 65.3, 64.7) | 87.2 (87.3, 87.3, 87.1) | 75.6 (75.4, 76.0, 75.5) | 72.8 (72.5, 73.3, 72.6) | 68.9 (69.0, 69.2, 68.4) |
| E random | 73.5 (73.2, 73.3, 74.1) | 61.1 (59.7, 60.8, 62.7) | 85.9 (86.6, 85.8, 85.5) | 61.5 (61.0, 61.1, 62.2) | 85.7 (85.6, 85.7, 85.7) | 72.9 (72.6, 72.8, 73.5) | 70.5 (70.1, 70.1, 71.3) | 66.1 (65.8, 65.6, 66.8) |
| C full history | 76.2 | 65.1 | 87.3 | 65.4 | 87.5 | 75.9 | 73.1 | 69.5 |
| G GRU | 69.5 | 51.3 | 87.7 | 55.7 | 83.7 | 69.0 | 65.8 | 60.4 |

## Free-run retrieval diagnostics, h 1-100 (%)

| variant | share real | useful rate | joint coverage (all) | joint coverage (real picks) | one-step mem joint cov |
|---|---|---|---|---|---|
| B learned (pose) | 97.7 (97.2, 98.2) | 60.7 (60.6, 60.8) | 66.4 (66.4, 66.4) | 65.6 (65.5, 65.8) | 84.2 (84.7, 83.6) |
| D oracle | 100.0 (100.0, 100.0) | 99.8 (99.8, 99.8) | 100.0 (100.0, 100.0) | 100.0 (100.0, 100.0) | 100.0 (100.0, 100.0) |
| Geom frustum (pose+FOV) | 72.5 | 69.2 | 73.6 | 62.3 | 60.7 |
| Bc content-only scorer (no pose in query/key) | 99.3 | 56.5 | 62.1 | 61.8 | 82.0 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 82.5 (76.2, 86.2, 85.2) | 58.5 (57.9, 58.7, 59.0) | 63.3 (62.9, 63.6, 63.3) | 57.4 (54.8, 59.1, 58.3) | 86.9 (86.5, 87.1, 87.0) |
| E random | 95.2 (95.2, 95.2, 95.2) | 36.7 (36.7, 36.7, 36.7) | 67.9 (67.9, 67.9, 67.9) | 66.3 (66.3, 66.3, 66.3) | 66.7 (66.7, 66.7, 66.7) |

## Free-run h 1-100 by layout group (seen-layout 299 episodes, unseen-layout 701)

| variant | accuracy, all | seen-layout | unseen-layout | cosine, all | cosine seen-layout | cosine unseen-layout |
|---|---|---|---|---|---|---|
| A window | 78.4 (78.1, 78.6) | 78.8 (78.6, 79.1) | 78.2 (78.0, 78.4) | 0.301 (0.315, 0.286) | 0.305 (0.319, 0.291) | 0.299 (0.314, 0.284) |
| B learned (pose) | 80.7 (80.7, 80.8) | 81.0 (81.0, 81.0) | 80.6 (80.5, 80.6) | 0.401 (0.388, 0.414) | 0.401 (0.389, 0.413) | 0.401 (0.387, 0.415) |
| D oracle | 87.9 (87.9, 87.9) | 88.1 (88.1, 88.1) | 87.9 (87.9, 87.9) | 0.578 (0.577, 0.579) | 0.575 (0.575, 0.575) | 0.579 (0.578, 0.580) |
| Geom frustum (pose+FOV) | 83.1 | 83.4 | 83.0 | 0.443 | 0.443 | 0.443 |
| Bc content-only scorer (no pose in query/key) | 79.9 | 80.3 | 79.7 | 0.349 | 0.352 | 0.347 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.8 (80.6, 81.0, 80.7) | 81.1 (81.0, 81.2, 81.1) | 80.6 (80.4, 80.8, 80.5) | 0.396 (0.392, 0.406, 0.389) | 0.397 (0.397, 0.404, 0.392) | 0.395 (0.391, 0.407, 0.387) |
| E random | 79.2 (79.3, 79.0, 79.3) | 79.7 (79.8, 79.5, 79.9) | 79.0 (79.1, 78.8, 79.1) | 0.337 (0.342, 0.342, 0.326) | 0.340 (0.345, 0.346, 0.329) | 0.335 (0.340, 0.340, 0.325) |
| C full history | 81.3 | 81.6 | 81.2 | 0.418 | 0.419 | 0.418 |
| G GRU | 77.8 | 78.2 | 77.7 | 0.110 | 0.113 | 0.108 |

## One-step (frames 501-1000, teacher-forced): judge accuracy (%) by category, z-hat gap

| variant | one-step, from z-hat | in window | memory | novel | from real z | gap z-hat - real z (pp) | cosine z-hat vs z | memory, seen-layout | memory, unseen-layout |
|---|---|---|---|---|---|---|---|---|---|
| A window | 89.8 (89.8, 89.8) | 90.8 (90.8, 90.8) | 79.6 (79.6, 79.7) | 88.8 (87.4, 90.2) | 87.5 (87.6, 87.5) | 2.3 (2.2, 2.3) | 0.683 (0.684, 0.682) | 80.1 (80.1, 80.1) | 79.4 (79.4, 79.5) |
| B learned (pose) | 90.0 (90.0, 90.0) | 90.9 (90.9, 90.9) | 80.4 (80.3, 80.4) | 89.4 (90.2, 88.6) | 87.8 (87.5, 88.1) | 2.1 (2.4, 1.9) | 0.689 (0.680, 0.697) | 80.7 (80.7, 80.8) | 80.2 (80.2, 80.3) |
| D oracle | 90.1 (90.1, 90.1) | 90.9 (90.9, 90.9) | 81.4 (81.5, 81.3) | 87.8 (86.2, 89.4) | 87.4 (87.4, 87.4) | 2.7 (2.7, 2.7) | 0.683 (0.682, 0.684) | 81.7 (81.8, 81.6) | 81.2 (81.3, 81.1) |
| Geom frustum (pose+FOV) | 89.8 | 90.8 | 79.8 | 89.0 | 87.1 | 2.7 | 0.672 | 80.3 | 79.6 |
| Bc content-only scorer (no pose in query/key) | 89.9 | 90.8 | 80.0 | 89.8 | 87.3 | 2.5 | 0.679 | 80.4 | 79.9 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 90.0 (90.0, 89.9, 89.9) | 90.9 (90.9, 90.9, 90.8) | 80.5 (80.6, 80.5, 80.5) | 88.9 (89.4, 87.8, 89.4) | 87.4 (87.2, 87.6, 87.3) | 2.6 (2.9, 2.3, 2.5) | 0.694 (0.688, 0.700, 0.696) | 80.9 (80.9, 80.9, 80.8) | 80.4 (80.4, 80.3, 80.4) |
| E random | 89.8 (89.7, 89.8, 89.8) | 90.7 (90.7, 90.8, 90.7) | 79.5 (79.5, 79.6, 79.6) | 89.3 (89.0, 87.8, 91.1) | 87.5 (87.4, 87.9, 87.1) | 2.3 (2.3, 1.9, 2.6) | 0.677 (0.675, 0.687, 0.668) | 80.0 (80.1, 80.0, 80.0) | 79.3 (79.2, 79.4, 79.4) |
| C full history | 89.9 | 90.8 | 80.4 | 88.2 | 88.0 | 1.9 | 0.699 | 80.8 | 80.3 |
| G GRU | 89.5 | 90.5 | 79.3 | 89.0 | 83.8 | 5.7 | 0.410 | 79.6 | 79.1 |

## Memory restricted to real items before t0 (evaluation only): free-run h 1-100

| variant | normal | real only | real only, seen 101-300 ago | real only, seen 301+ ago | cosine, real only | real only, seen-layout | real only, unseen-layout |
|---|---|---|---|---|---|---|---|
| B learned (pose) | 80.7 (80.7, 80.8) | 80.8 (80.7, 80.8) | 80.3 (80.2, 80.3) | 86.1 (86.3, 85.9) | 0.402 (0.389, 0.415) | 81.1 (81.1, 81.1) | 80.6 (80.6, 80.7) |
| Geom frustum (pose+FOV) | 83.1 | 83.4 | 83.0 | 86.4 | 0.454 | 83.7 | 83.3 |
| Bc content-only scorer (no pose in query/key) | 79.9 | 79.9 | 79.6 | 85.6 | 0.349 | 80.3 | 79.7 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.8 (80.6, 81.0, 80.7) | 80.9 (80.8, 81.1, 80.8) | 80.3 (80.2, 80.5, 80.2) | 86.0 (86.0, 86.0, 86.1) | 0.401 (0.400, 0.410, 0.393) | 81.2 (81.2, 81.3, 81.2) | 80.8 (80.7, 80.9, 80.6) |
| E random | 79.2 (79.3, 79.0, 79.3) | 79.2 (79.3, 79.0, 79.3) | 79.0 (79.1, 78.8, 79.1) | 84.9 (85.0, 84.8, 84.7) | 0.337 (0.342, 0.343, 0.327) | 79.7 (79.8, 79.5, 79.9) | 79.0 (79.1, 78.8, 79.1) |

## Seed-0 learned pickers vs. E-real (normal & real-only, free-run h 1-100)

| variant (seed 0) | normal (%) | Δ vs E-real (pp) | real-only (%) | Δ real-only vs E-real (pp) | beats E-real by > 1 pp? |
|---|---:|---:|---:|---:|---|
| E random | 79.27 | -0.01 | 79.28 | +0.00 | baseline |
| B learned (pose) | 80.66 | +1.38 | 80.72 | +1.43 | yes |
| Bc content-only scorer (no pose in query/key) | 79.87 | +0.58 | 79.87 | +0.58 | no |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.60 | +1.32 | 80.85 | +1.56 | yes |

**Seed-0 plain verdict:** B and Bh beat E-real (79.28%) by >1 pp on seed 0 (B (+1.43 pp), Bh (+1.56 pp); single seed; Memory Maze seed spread not yet known).

## Paired E-real vs. Bh (content-only scorer, no pose in query/key) across seeds (λ = 0, free-run h 1-100)

| seed | E-real raw (%) | Bh normal raw (%) | Δ raw normal (pp) | Bh real-only raw (%) | Δ raw real-only (pp) | E-real bal (%) | Bh normal bal (%) | Δ bal normal (pp) | Bh real-only bal (%) | Δ bal real-only (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 79.28 | 80.60 | +1.32 | 80.85 | +1.56 | 73.16 | 75.70 | +2.54 | 76.02 | +2.87 |
| 1 | 79.03 | 80.95 | +1.92 | 81.05 | +2.02 | 73.29 | 76.30 | +3.01 | 76.35 | +3.06 |
| 2 | 79.34 | 80.71 | +1.37 | 80.80 | +1.46 | 74.07 | 75.77 | +1.70 | 75.89 | +1.82 |
| **Mean ± paired std (ddof=1)** | 79.22 | 80.75 | **+1.54 ± 0.34** | 80.90 | **+1.68 ± 0.30** | 73.51 | 75.92 | **+2.42 ± 0.66** | 76.09 | **+2.58 ± 0.67** |

**Paired E-real vs. Bh >1 pp verdict (3 seeds (0,1,2) — complete, ddof=1):** raw Bh normal = `+1.54 ± 0.34 pp` (>1 pp in all seeds: YES), raw Bh real-only = `+1.68 ± 0.30 pp` (>1 pp in all seeds: YES); balanced Bh normal = `+2.42 ± 0.66 pp`, balanced Bh real-only = `+2.58 ± 0.67 pp`.

Success bar for the content-only scorer variants (Bc, Bh; no pose in query/key): beat E-real on free-run accuracy (1-100) in every seed by more than the seed spread (sample std, ddof=1, of the per-seed paired differences X - E-real).

- Bc content-only scorer (no pose in query/key) - E-real per seed (0): +0.6 pp; spread (ddof=1) nan pp; meets the bar: not yet (needs 3 seeds)
- Bh content-only scorer, soft-to-hard (no pose in query/key) - E-real per seed (0,1,2): +1.3, +1.9, +1.4 pp; spread (ddof=1) 0.34 pp; meets the bar: yes

## Picker rank diagnostic (Seed 0, 102 test rollouts): tie-aware max-coverage & single d_best vs. random chance / E

| variant | TF tie-aware Top-8 / Med | FR tie-aware Top-8 / Med | FR tie-aware h=1 → h=100 | TF single d_best Top-8 / Med | FR single d_best Top-8 / Med | Tied-miss Top-1 imag (h 51-100) |
|---|---:|---:|---:|---:|---:|---:|
| B learned (pose) | 56.7% / 6 | 32.1% / 25 | 56.9% → 20.6% | 25.1% / 34 | 12.0% / 80 | 11.1% |
| Bc content-only scorer (no pose in query/key) | 45.1% / 11 | 19.1% / 55 | 48.0% → 9.8% | 16.8% / 59 | 5.5% / 164 | 0.9% |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 62.7% / 4 | 22.9% / 58 | 62.7% → 8.8% | 29.7% / 26 | 8.6% / 152 | 53.4% |
| Bh content-only scorer, soft-to-hard (real-only) | 62.7% / 4 | 27.7% / 39 | 62.7% → 12.7% | 29.7% / 26 | 10.4% / 117 | 0.0% |
| E random (empirical) | 13.7% / 56 | 14.0% / 55 | 18.6% → 17.6% | 1.7% / 216 | 1.9% / 215 | 12.9% |
| *exact random chance (hypergeometric, mean 11.5 ties)* | 14.2% / E=119 | 14.2% / E=119 | — | 1.85% / — | 1.85% / — | — |
