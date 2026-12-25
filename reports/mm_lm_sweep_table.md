# Memory Maze lambda sweep (A seed 0, 500 validation trajectories)

Judge used: the plateau judge (47000 steps; runs_mm/judge_plateau/judge.pt). Wall/free accuracy on visible tiles: real validation frames 91.0%; one-step decoded validation frames of the λ = 0 run at 10k 88.3% (decoded from z-hat), 86.3% (decoded from real z). Per-λ one-step decoded accuracy is in the table below.

## At 5k

| measure | λ = 0 | λ = 0.01 | λ = 0.1 | λ = 1 |
|---|---|---|---|---|
| one-step cosine z-hat vs z (reported, not in the rule) | 0.586 | 0.927 | 0.937 | 0.950 |
| free-run cosine z-hat vs z, h 1-100 (rule) | 0.134 | 0.322 | 0.476 | 0.585 |
| free-run cosine, h 1-10 | 0.405 | 0.734 | 0.750 | 0.806 |
| free-run cosine, h 51-100 | 0.091 | 0.245 | 0.420 | 0.554 |
| judge accuracy, frames decoded from z-hat (%), one-step | 86.7 | 86.9 | 81.8 | 81.1 |
| judge accuracy, frames decoded from real z (%), one-step | 84.5 | 87.9 | 83.0 | 82.2 |
| gap between the two, absolute (pp) | 2.2 | 1.0 | 1.2 | 1.1 |
| z std per dimension (collapse check) | 0.945 | 0.924 | 0.817 | 0.731 |
| z effective rank (collapse check) | 83.0 | 92.9 | 71.2 | 72.9 |
| validation image MSE, teacher-forced (5% filter) | 0.00241 | 0.00254 | 0.00498 | 0.01082 |
| judge free-run accuracy, visible tiles, h 1-100 (%) (selection) | 74.4 | 75.6 | 76.5 | 72.7 |
| judge free-run accuracy, seen tiles, h 1-100 (%) | 74.4 | 75.6 | 76.5 | 72.7 |
| free-run image MSE, h 1-100 | 0.01507 | 0.02105 | 0.02175 | 0.02651 |

## At 10k

| measure | λ = 0 | λ = 0.01 | λ = 0.1 | λ = 1 |
|---|---|---|---|---|
| one-step cosine z-hat vs z (reported, not in the rule) | 0.638 | 0.936 | 0.932 | 0.925 |
| free-run cosine z-hat vs z, h 1-100 (rule) | 0.181 | 0.397 | 0.286 | 0.314 |
| free-run cosine, h 1-10 | 0.481 | 0.778 | 0.727 | 0.706 |
| free-run cosine, h 51-100 | 0.123 | 0.322 | 0.189 | 0.247 |
| judge accuracy, frames decoded from z-hat (%), one-step | 88.4 | 88.5 | 86.0 | 85.3 |
| judge accuracy, frames decoded from real z (%), one-step | 86.3 | 89.1 | 87.0 | 86.3 |
| gap between the two, absolute (pp) | 2.0 | 0.6 | 1.0 | 0.9 |
| z std per dimension (collapse check) | 0.956 | 0.923 | 0.923 | 0.926 |
| z effective rank (collapse check) | 91.9 | 105.5 | 76.1 | 80.7 |
| validation image MSE, teacher-forced (5% filter) | 0.00185 | 0.00193 | 0.00342 | 0.00424 |
| judge free-run accuracy, visible tiles, h 1-100 (%) (selection) | 75.4 | 75.2 | 74.9 | 76.8 |
| judge free-run accuracy, seen tiles, h 1-100 (%) | 75.4 | 75.2 | 74.9 | 76.8 |
| free-run image MSE, h 1-100 | 0.01596 | 0.02184 | 0.02249 | 0.01808 |

## Checks at the last step (against λ = 0)

- λ = 0: passes
- λ = 0.01: passes
- λ = 0.1: fails: image filter: val image MSE 0.00342 > 1.05 x 0.00185
- λ = 1: fails: image filter: val image MSE 0.00424 > 1.05 x 0.00185

Selected: λ = 0 (best judge free-run accuracy (validation, all visible tiles, 1-100) at the last step among passing; within 1 pp the smaller)

## Launch rule

user 25 Dec: selected lambda passes collapse + 5% image-MSE filter AND ((a) lambda > 0 and the three conditions hold, or (b) selected lambda = 0 and the lambda = 0 gap is <= 5 points)

- selected lambda passed the collapse checks and the 5% image-MSE filter: yes
- (a) lambda > 0: no
- (a) free-run cosine(z-hat, z) up by >= 0.1: no
- (a) judge accuracy on frames decoded from real z up by >= 5 points: no
- (a) gap judge acc(decoded z-hat) - acc(decoded real z) shrinks: no
- (b) selected lambda is 0: yes
- (b) at lambda = 0 the gap is already <= 5 points: yes

Launch: yes, via b
