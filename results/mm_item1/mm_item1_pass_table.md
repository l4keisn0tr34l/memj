# Item 1 Zero-Training Pass Results (Official T0S = 500–900, Bh s0–s2 + E Controls)

Seeds: `[0, 1, 2]` | Disjoint Val split (`configs/mm_val_tune_verdict_split.json`, sha256 `efacbe762589`): **TUNE = `100`** (hyperparameter choice ONLY), **VERDICT = `400`** (pass/fail verdict & baselines ONLY) | Test episodes: `1000` (reported alongside, NEVER used to choose). Judge: `/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` (47000 steps).

**Stage 0 gate:** PASSED — Bh-real TEST s0 h1–100 raw 80.843 % (ref 80.847), balanced 76.018 % (ref 76.024), tolerance ±0.1 pp.

E-div-real generator seeds: `{"0": 1000, "1": 1001, "2": 1002}`.

## (a) VERDICT-Split Anatomy Re-Measure (`Bh` normal, averaged over seeds)

| Horizon | `||q(z_real)||` | `||q(z_hat)||` | Query norm drop (%) | `||k_real||` / `||k_imag||` | Per-step imag−real logit gap | Burst med gap (frames) | `% med gap ≤ 3` | Unique clusters (gap≥10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h1_10 | 7.92 | 7.09 | -10.5% | 10.81 / nan | +nan | 10.7 | 40.9% | 4.54 |
| h11_25 | 7.89 | 6.52 | -17.3% | 10.81 / 9.29 | +0.466 | 16.3 | 36.9% | 4.66 |
| h26_50 | 7.90 | 6.15 | -22.2% | 10.81 / 9.03 | +0.581 | 15.7 | 38.1% | 4.62 |
| h51_100 | 7.92 | 5.92 | -25.4% | 10.81 / 8.73 | +0.880 | 7.0 | 44.5% | 4.32 |
| h1_100 | 7.91 | 6.18 | -21.9% | 10.81 / 8.88 | +0.750 | 9.7 | 41.4% | 4.47 |

Global `h 51–100` mean-shift logit bias `(E[k_imag] − E[k_real]) · E[q_fr] / √dq = +0.819`.

## Pass/Fail Table (locked pass mark on **VERDICT `h 51–100`**, paired by seed)

Rule: VERDICT h51-100, paired by seed over exactly 3 seeds: (a) bal > Bh_real in all 3 seeds AND mean paired gain > 2 x SD (ddof=1) of the per-seed gains AND mean paired gain >= 0.5 pp; (b) hit rate > Bh_real in all 3 seeds; (c) in each of the 3 seeds, bal > whichever of E_div_real_E / E_div_real_Bh has the higher bal in that seed (per-seed maximum). Winner among passing methods: largest mean bal gain over Bh_real.

Stronger E-div-real control per seed (used for c): `{"0": "E_div_real_Bh", "1": "E_div_real_Bh", "2": "E_div_real_E"}`. Rule applicable (exactly 3 seeds): `True`. **Winner: `none`**.

| Method | Selected Params (TUNE) | Val `h51–100` Hit / Chance (%) | Val `h51–100` Joint Cov (%) | Val `h51–100` Raw / Bal (%) | Bal gain vs Bh_real per seed (pp) | mean ± SD (pp) | **VAL VERDICT** | Test `h51–100` Hit / Chance (%) | Test `h51–100` Raw / Bal (%) | Test `h1–100` Raw / Bal (%) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| Bh_normal | `—` | 15.5 / 13.7 | 55.3 | 78.93 / 73.73 | — | — | baseline / control | 16.3 / 13.6 | 78.82 / 73.58 | 80.75 / 75.92 |
| Bh_real | `—` | 19.9 / 14.7 | 55.2 | 79.15 / 74.00 | — | — | baseline / control | 20.9 / 14.6 | 79.10 / 73.90 | 80.90 / 76.09 |
| E_div_real_E | `—` | 14.9 / 14.7 | 70.2 | 78.19 / 72.28 | — | — | baseline / control | 14.9 / 14.6 | 78.03 / 71.95 | 79.24 / 73.54 |
| E_div_real_Bh | `—` | 14.9 / 14.7 | 70.2 | 77.91 / 72.28 | — | — | baseline / control | 14.9 / 14.6 | 77.74 / 72.03 | 78.95 / 73.51 |
| NormBank_DivMMR_normal | `{"tau": 0.2, "delta_min": 10, "lambda_div": 0.5}` | 13.0 / 13.7 | 67.5 | 78.37 / 73.09 | -1.20, -0.61, -0.92 | -0.91 ± 0.30 | FAIL (a all:✗, a 2SD:✗, a ≥0.5pp:✗, b hit:✗, c Ediv:✗) | 13.0 / 13.6 | 78.14 / 72.78 | 79.74 / 74.69 |
| NormBank_DivMMR_real | `{"tau": 0.2, "delta_min": 10, "lambda_div": 0.5}` | 16.7 / 14.7 | 64.9 | 78.56 / 73.21 | -0.89, -0.68, -0.80 | -0.79 ± 0.10 | FAIL (a all:✗, a 2SD:✗, a ≥0.5pp:✗, b hit:✗, c Ediv:✗) | 16.7 / 14.6 | 78.34 / 72.95 | 79.85 / 74.77 |
| Prefix_TTT_normal | `{"mu": 50.0, "horizon_split": false}` | 7.1 / 13.7 | 51.5 | 77.99 / 72.33 | -2.35, -1.15, -1.53 | -1.68 ± 0.61 | FAIL (a all:✗, a 2SD:✗, a ≥0.5pp:✗, b hit:✗, c Ediv:✗) | 7.0 / 13.6 | 77.76 / 72.06 | 79.43 / 74.04 |
| Prefix_TTT_real | `{"mu": 200.0, "horizon_split": false}` | 15.4 / 14.7 | 55.2 | 78.65 / 73.00 | -1.06, -0.98, -0.97 | -1.00 ± 0.05 | FAIL (a all:✗, a 2SD:✗, a ≥0.5pp:✗, b hit:✗, c Ediv:✗) | 15.4 / 14.6 | 78.43 / 72.67 | 79.89 / 74.49 |
| Tape_Bayes | `{"gamma": 0.5, "tau_m": 0.1, "alpha_jump": 0.2, "null_q": 0.9, "delta_min": 6}` | 12.4 / 14.7 | 52.6 | 77.56 / 73.01 | -1.14, -0.93, -0.90 | -0.99 ± 0.13 | FAIL (a all:✗, a 2SD:✗, a ≥0.5pp:✗, b hit:✗, c Ediv:✗) | 12.8 / 14.6 | 77.41 / 72.80 | 79.05 / 74.66 |

## Per-Horizon Breakdown (Test Split, Selected Hyperparameters)

| Method | `h1–10` Hit / Bal (%) | `h11–25` Hit / Bal (%) | `h26–50` Hit / Bal (%) | `h51–100` Hit / Bal (%) |
|---|---:|---:|---:|---:|
| Bh_normal | 61.2 / 84.43 | 43.3 / 78.81 | 26.7 / 75.50 | 16.3 / 73.58 |
| Bh_real | 61.2 / 84.43 | 43.4 / 78.81 | 27.9 / 75.52 | 20.9 / 73.90 |
| E_div_real_E | 14.9 / 82.18 | 14.9 / 74.69 | 14.8 / 72.58 | 14.9 / 71.95 |
| E_div_real_Bh | 14.9 / 82.00 | 14.9 / 74.51 | 14.8 / 72.47 | 14.9 / 72.03 |
| NormBank_DivMMR_normal | 40.5 / 83.34 | 27.5 / 76.62 | 17.7 / 73.90 | 13.0 / 72.78 |
| NormBank_DivMMR_real | 40.5 / 83.34 | 27.6 / 76.62 | 18.9 / 73.91 | 16.7 / 72.95 |
| Prefix_TTT_normal | 30.3 / 82.93 | 21.3 / 75.99 | 13.5 / 73.32 | 7.0 / 72.06 |
| Prefix_TTT_real | 35.3 / 83.12 | 24.1 / 76.29 | 17.3 / 73.60 | 15.4 / 72.67 |
| Tape_Bayes | 45.1 / 83.64 | 26.9 / 76.60 | 14.9 / 73.64 | 12.8 / 72.80 |
