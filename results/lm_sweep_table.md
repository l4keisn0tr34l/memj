# Grid lambda sweep (A seed 0, validation episodes)

## At 5k

| measure | λ = 0 | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|---|
| one-step cosine z-hat vs z (not used for the rule) | 0.625 | 0.895 | 0.903 | 0.929 |
| free-run cosine z-hat vs z, h 1-100 | 0.066 | 0.433 | 0.549 | 0.579 |
| free-run cosine, h 1-10 | 0.224 | 0.637 | 0.693 | 0.772 |
| free-run cosine, h 51-100 | 0.042 | 0.373 | 0.512 | 0.529 |
| decoder accuracy on z-hat (%), one-step | 90.8 | 90.9 | 84.3 | 72.4 |
| decoder accuracy on real z (%), one-step | 67.5 | 87.0 | 83.2 | 74.2 |
| gap between acc(z-hat) and acc(real z), absolute (pp) | 23.4 | 3.9 | 1.1 | 1.8 |
| cosine between z of different frames | 0.039 | 0.342 | 0.334 | 0.371 |
| z std per dimension (collapse check) | 0.973 | 0.799 | 0.804 | 0.784 |
| z effective rank (collapse check) | 82.2 | 81.8 | 76.3 | 53.3 |
| validation CE (image filter) | 0.2452 | 0.2505 | 0.4383 | 0.7298 |
| validation free-run accuracy, all in-map, h 1-100 (%) (selection) | 23.4 | 25.0 | 25.4 | 25.2 |
| validation free-run accuracy, memory cells, h 1-100 (%) | 18.4 | 18.8 | 21.6 | 22.0 |

## At 10k

| measure | λ = 0 | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|---|
| one-step cosine z-hat vs z (not used for the rule) | 0.690 | 0.935 | 0.940 | 0.933 |
| free-run cosine z-hat vs z, h 1-100 | 0.077 | 0.528 | 0.680 | 0.592 |
| free-run cosine, h 1-10 | 0.247 | 0.732 | 0.782 | 0.781 |
| free-run cosine, h 51-100 | 0.056 | 0.467 | 0.655 | 0.545 |
| decoder accuracy on z-hat (%), one-step | 92.7 | 92.7 | 91.1 | 78.4 |
| decoder accuracy on real z (%), one-step | 69.7 | 88.1 | 89.3 | 80.7 |
| gap between acc(z-hat) and acc(real z), absolute (pp) | 22.9 | 4.7 | 1.8 | 2.3 |
| cosine between z of different frames | 0.066 | 0.444 | 0.471 | 0.380 |
| z std per dimension (collapse check) | 0.959 | 0.736 | 0.712 | 0.779 |
| z effective rank (collapse check) | 82.8 | 82.2 | 82.8 | 66.9 |
| validation CE (image filter) | 0.2004 | 0.2028 | 0.2515 | 0.5661 |
| validation free-run accuracy, all in-map, h 1-100 (%) (selection) | 23.5 | 24.8 | 22.1 | 26.2 |
| validation free-run accuracy, memory cells, h 1-100 (%) | 18.0 | 19.8 | 19.1 | 22.4 |

## Checks at 10k (against λ = 0)

- λ = 0: passes
- λ = 0.1: passes
- λ = 1: fails: image filter: val CE 0.2515 > 1.05 x 0.2004
- λ = 10: fails: image filter: val CE 0.5661 > 1.05 x 0.2004

Selected: λ = 0.1 (best validation free-run accuracy (all in-map, 1-100) at 10k among passing; within 1 pp the smaller)

## Launch rule

- selected lambda > 0 and passed the collapse and image checks: yes
- free-run cosine(z-hat, z) up by >= 0.1: yes
- decoder accuracy on real z up by >= 5 points: yes
- gap decoder acc(z-hat) - acc(real z) shrinks: yes

Launch: yes
