# Memory Maze test results (official eval split, 1,000 episodes)

Judge: runs_mm/judge_plateau/judge.pt (47000 steps). Wall/free accuracy on visible tiles of real test frames (steps 500-1000): 91.0%. One-step decoded accuracy per variant: column 'one-step, from z-hat' below. Values: seed mean (per seed in brackets).

## Free-run, all episodes: judge wall/free accuracy on visible tiles (%) by horizon, and more

| variant | seeds | h 1-10 | h 11-25 | h 26-50 | h 51-100 | h 1-100 | seen 101-300 steps ago | seen 301+ ago | object in view | image MSE | cosine z-hat vs z, 1-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A window | 0 | 85.6 | 78.8 | 77.2 | 76.9 | 78.1 | 78.1 | 84.4 | 79.6 | 0.0167 | 0.315 |
| B learned (pose) | 0 | 87.4 | 82.7 | 80.2 | 79.0 | 80.7 | 80.2 | 86.1 | 81.1 | 0.0155 | 0.388 |
| D oracle | 0 | 89.1 | 88.1 | 87.8 | 87.7 | 87.9 | 88.3 | 91.6 | 89.0 | 0.0053 | 0.577 |
| *baseline: always free* | — | — | — | — | — | 72.8 | 76.2 | 85.5 | — | — | — |
| *baseline: static tile prior* | — | — | — | — | — | 83.2 | 83.4 | 87.7 | — | — | — |

## Free-run class-balanced accuracy & wall F1 (%) — unconfounded across age bins

| variant | bal acc h 1-100 | wall rec | free rec | wall F1 | bal age 1-25 | bal age 26-100 | bal age 101-300 | bal age 301+ |
|---|---|---|---|---|---|---|---|---|
| D oracle | 84.9 | 78.2 | 91.6 | 77.9 | 89.1 | 84.6 | 83.8 | 81.0 |

## Free-run retrieval diagnostics, h 1-100 (%)

| variant | share real | useful rate | joint coverage (all) | joint coverage (real picks) | one-step mem joint cov |
|---|---|---|---|---|---|
| D oracle | 100.0 | 99.8 | 100.0 | 100.0 | 100.0 |

## Free-run h 1-100 by layout group (seen-layout 299 episodes, unseen-layout 701)

| variant | accuracy, all | seen-layout | unseen-layout | cosine, all | cosine seen-layout | cosine unseen-layout |
|---|---|---|---|---|---|---|
| A window | 78.1 | 78.6 | 78.0 | 0.315 | 0.319 | 0.314 |
| B learned (pose) | 80.7 | 81.0 | 80.5 | 0.388 | 0.389 | 0.387 |
| D oracle | 87.9 | 88.1 | 87.9 | 0.577 | 0.575 | 0.578 |

## One-step (frames 501-1000, teacher-forced): judge accuracy (%) by category, z-hat gap

| variant | one-step, from z-hat | in window | memory | novel | from real z | gap z-hat - real z (pp) | cosine z-hat vs z | memory, seen-layout | memory, unseen-layout |
|---|---|---|---|---|---|---|---|---|---|
| A window | 89.8 | 90.8 | 79.6 | 87.4 | 87.6 | 2.2 | 0.684 | 80.1 | 79.4 |
| B learned (pose) | 90.0 | 90.9 | 80.3 | 90.2 | 87.5 | 2.4 | 0.680 | 80.7 | 80.2 |
| D oracle | 90.1 | 90.9 | 81.5 | 86.2 | 87.4 | 2.7 | 0.682 | 81.8 | 81.3 |
