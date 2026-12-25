# Retrieval without pose: revisit, decoder, 3 seeds (mean ± std over seeds, %)

## free-running, horizons 1-100

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 20.6 ± 1.1 | 35.5 ± 0.6 |
| Bs (supervised, diagnostic) | 45.6 ± 2.4 | 31.5 ± 1.5 | 45.0 ± 2.3 |
| B-util | 37.3 ± 4.1 | 27.8 ± 1.9 | 37.2 ± 2.7 |
| B-soft2hard | 47.2 ± 1.7 | 32.1 ± 3.0 | 45.1 ± 1.5 |
| B (pose) | 61.2 ± 0.3 | 40.5 ± 0.6 | 60.2 ± 0.1 |
| A window | 18.1 ± 0.6 | 16.5 ± 0.3 | 23.9 ± 1.0 |
| D oracle | 60.8 ± 0.4 | 39.5 ± 0.3 | 62.8 ± 1.0 |
| E random | 40.4 ± 0.3 | 23.6 ± 0.4 | 38.8 ± 0.9 |
| E-real | 42.0 ± 0.5 | 23.9 ± 0.6 | 39.9 ± 0.9 |

## teacher-forced, horizons 1-100

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 56.2 ± 0.1 | 58.9 ± 0.3 | 94.8 ± 0.1 |
| Bs (supervised, diagnostic) | 58.8 ± 0.0 | 57.6 ± 0.1 | 95.0 ± 0.0 |
| B-util | 57.9 ± 0.5 | 57.9 ± 0.1 | 94.9 ± 0.1 |
| B-soft2hard | 58.3 ± 0.8 | 58.0 ± 0.2 | 94.9 ± 0.2 |
| B (pose) | 64.5 ± 0.1 | 57.0 ± 0.2 | 95.4 ± 0.1 |
| A window | 55.5 ± 0.1 | 59.2 ± 0.1 | 95.4 ± 0.1 |
| D oracle | 65.5 ± 0.1 | 56.9 ± 0.2 | 95.3 ± 0.2 |
| E random | 56.6 ± 0.2 | 58.9 ± 0.1 | 94.8 ± 0.0 |
| E-real | 56.6 ± 0.2 | 58.9 ± 0.1 | 94.8 ± 0.0 |

## free-running, memory cells by horizon bin

| variant | 1-1 | 2-10 | 11-25 | 26-50 | 51-100 | 1-100 |
|---|---|---|---|---|---|---|
| B without pose | 54.7 ± 0.6 | 43.5 ± 0.4 | 35.8 ± 0.7 | 35.2 ± 0.8 | 34.7 ± 1.4 | 36.1 ± 1.0 |
| Bs (supervised, diagnostic) | 56.7 ± 0.3 | 52.9 ± 0.6 | 47.4 ± 1.7 | 44.7 ± 2.2 | 43.8 ± 3.0 | 45.6 ± 2.4 |
| B-util | 56.5 ± 0.8 | 49.9 ± 1.7 | 41.1 ± 2.3 | 36.6 ± 3.8 | 33.8 ± 5.4 | 37.3 ± 4.1 |
| B-soft2hard | 56.2 ± 1.3 | 53.6 ± 1.8 | 47.9 ± 2.6 | 46.2 ± 1.4 | 46.0 ± 1.6 | 47.2 ± 1.7 |
| B (pose) | 65.0 ± 0.2 | 64.2 ± 0.1 | 62.3 ± 0.2 | 61.7 ± 0.2 | 60.1 ± 0.5 | 61.2 ± 0.3 |
| A window | 53.5 ± 0.3 | 37.0 ± 0.3 | 19.9 ± 0.3 | 16.7 ± 1.0 | 13.9 ± 0.6 | 18.1 ± 0.6 |
| D oracle | 66.9 ± 0.5 | 64.9 ± 0.1 | 62.8 ± 0.1 | 61.0 ± 0.5 | 59.3 ± 0.6 | 60.8 ± 0.4 |
| E random | 54.8 ± 0.7 | 46.9 ± 0.7 | 41.1 ± 0.9 | 40.4 ± 0.4 | 38.6 ± 0.7 | 40.4 ± 0.3 |
| E-real | 54.8 ± 0.7 | 46.9 ± 0.7 | 41.1 ± 0.9 | 41.1 ± 0.4 | 41.4 ± 0.6 | 42.0 ± 0.5 |

## retrieval, free-running, 1-100 (redundancy is a cosine, not %)

| variant | precision vs D's set | useful rate (precision vs covering set) | joint coverage | redundancy (mean pair cos) | share real |
|---|---|---|---|---|---|
| B without pose | 2.8 ± 0.7 | 19.9 ± 2.3 | 41.4 ± 5.0 | 0.443 / 0.416 / 0.319 | 98.7 ± 1.0 |
| Bs (supervised, diagnostic) | 16.8 ± 1.7 | 48.4 ± 3.7 | 64.9 ± 3.7 | 0.369 / 0.370 / 0.319 | 89.6 ± 4.8 |
| B-util | 12.8 ± 1.8 | 37.0 ± 3.6 | 56.3 ± 3.8 | 0.397 / 0.391 / 0.500 | 70.7 ± 17.0 |
| B-soft2hard | 15.3 ± 4.1 | 41.1 ± 3.3 | 66.7 ± 2.4 | 0.353 / 0.356 / 0.339 | 96.0 ± 1.9 |
| B (pose) | 48.0 ± 3.0 | 82.5 ± 0.6 | 98.3 ± 0.2 | 0.339 / 0.331 / 0.342 | 84.3 ± 0.6 |
| D oracle | 100.0 ± 0.0 | 70.2 ± 0.0 | 100.0 ± 0.0 | 0.343 / 0.334 / 0.320 | 78.5 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.5 ± 0.0 | 54.9 ± 0.2 | 0.130 / 0.127 / 0.119 | 86.3 ± 0.0 |
| E-real | 3.2 ± 0.0 | 18.8 ± 0.0 | 54.2 ± 0.2 | 0.189 / 0.176 / 0.160 | 100.0 ± 0.0 |

## retrieval, teacher-forced, 1-100 (redundancy is a cosine, not %)

| variant | precision vs D's set | useful rate (precision vs covering set) | joint coverage | redundancy (mean pair cos) | share real |
|---|---|---|---|---|---|
| B without pose | 2.3 ± 0.2 | 14.6 ± 1.4 | 31.1 ± 3.4 | 0.422 / 0.503 / 0.457 | 100.0 ± 0.0 |
| Bs (supervised, diagnostic) | 26.1 ± 0.1 | 67.2 ± 0.3 | 84.9 ± 0.1 | 0.397 / 0.392 / 0.395 | 100.0 ± 0.0 |
| B-util | 26.2 ± 1.3 | 57.3 ± 1.2 | 82.1 ± 1.2 | 0.402 / 0.423 / 0.408 | 100.0 ± 0.0 |
| B-soft2hard | 19.9 ± 7.9 | 45.9 ± 7.5 | 74.1 ± 6.8 | 0.377 / 0.389 / 0.360 | 100.0 ± 0.0 |
| B (pose) | 46.9 ± 3.1 | 83.4 ± 0.4 | 98.4 ± 0.1 | 0.352 / 0.347 / 0.355 | 100.0 ± 0.0 |
| D oracle | 100.0 ± 0.0 | 70.2 ± 0.0 | 100.0 ± 0.0 | 0.347 / 0.343 / 0.315 | 100.0 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.5 ± 0.0 | 54.8 ± 0.1 | 0.185 / 0.172 / 0.155 | 100.0 ± 0.0 |
| E-real | 3.5 ± 0.0 | 18.5 ± 0.0 | 54.8 ± 0.1 | 0.185 / 0.172 / 0.155 | 100.0 ± 0.0 |

## score peakedness (teacher-forced, test segment; per seed; 1.0 = uniform)

| variant | entropy, all candidates | entropy, selected 8 | mean top-1 prob (uniform 0.0044) |
|---|---|---|---|
| B (pose) | 0.264 / 0.262 / 0.265 | 0.617 / 0.610 / 0.619 | 0.4934 / 0.4994 / 0.4944 |
| B without pose | 0.844 / 0.827 / 0.830 | 0.995 / 0.996 / 0.996 | 0.0272 / 0.0294 / 0.0270 |
| Bs (supervised, diagnostic) | 0.866 / 0.865 / 0.866 | 0.989 / 0.989 / 0.989 | 0.0372 / 0.0374 / 0.0368 |
| B-util | 0.994 / 0.995 / 0.995 | 0.999 / 0.999 / 0.999 | 0.0079 / 0.0075 / 0.0077 |
| B-soft2hard | 0.892 / 0.839 / 0.940 | 0.987 / 0.980 / 0.994 | 0.0333 / 0.0495 / 0.0203 |

## paired differences per seed, free-running memory 1-100 (pp)

- Bs (supervised, diagnostic) − E-real: +2.5, +7.5, +0.8 (mean +3.6)
- Bs (supervised, diagnostic) − B without pose: +8.2, +14.1, +6.2 (mean +9.5)
- Bs (supervised, diagnostic) − E random: +4.1, +8.3, +3.1 (mean +5.2)
- Bs (supervised, diagnostic) − D oracle: -16.2, -12.4, -17.1 (mean -15.2)
- Bs (supervised, diagnostic) − B (pose): -16.0, -12.4, -18.6 (mean -15.7)

- B-util − E-real: -1.3, -2.1, -10.7 (mean -4.7)
- B-util − B without pose: +4.4, +4.5, -5.3 (mean +1.2)
- B-util − E random: +0.2, -1.3, -8.4 (mean -3.1)
- B-util − D oracle: -20.0, -22.0, -28.6 (mean -23.6)
- B-util − B (pose): -19.8, -22.0, -30.1 (mean -24.0)
- B-util − Bs (supervised, diagnostic): -3.8, -9.6, -11.5 (mean -8.3)

- B-soft2hard − E-real: +6.3, +6.7, +2.5 (mean +5.2)
- B-soft2hard − B without pose: +12.0, +13.4, +7.9 (mean +11.1)
- B-soft2hard − E random: +7.8, +7.6, +4.8 (mean +6.8)
- B-soft2hard − D oracle: -12.4, -13.1, -15.4 (mean -13.7)
- B-soft2hard − B (pose): -12.2, -13.1, -16.9 (mean -14.1)
- B-soft2hard − Bs (supervised, diagnostic): +3.8, -0.7, +1.7 (mean +1.6)

## success criterion against E-real and gap closed

- Bs (supervised, diagnostic): X − E-real per seed +2.5, +7.5, +0.8 pp; seed spread 2.82 pp; beats E-real in all 3 seeds by more than the spread: **no**; gap closed toward D oracle: +0.19
- B-util: X − E-real per seed -1.3, -2.1, -10.7 pp; seed spread 4.23 pp; beats E-real in all 3 seeds by more than the spread: **no**; gap closed toward Bs (supervised, diagnostic): -1.31; gap closed toward D oracle: -0.25
- B-soft2hard: X − E-real per seed +6.3, +6.7, +2.5 pp; seed spread 1.90 pp; beats E-real in all 3 seeds by more than the spread: **yes**; gap closed toward Bs (supervised, diagnostic): +1.44; gap closed toward D oracle: +0.27

## real-only memory in free-running (evaluation only; same checkpoints)

| variant | memory 1-100, normal | memory 1-100, real only | joint coverage, real only | vs E-real per seed (pp) | spread | beats E-real |
|---|---|---|---|---|---|---|
| Bs (supervised, diagnostic) | 45.6 ± 2.4 | 47.0 ± 2.0 | 64.9 ± 3.7 | +3.7, +8.4, +2.9 | 2.44 | yes |
| B-util | 37.3 ± 4.1 | 40.5 ± 2.2 | 58.2 ± 2.5 | +0.9, -0.9, -4.4 | 2.19 | no |
| B-soft2hard | 47.2 ± 1.7 | 47.7 ± 1.9 | 66.3 ± 2.3 | +6.8, +7.6, +2.8 | 2.11 | yes |

- B-util (real only) − B-soft2hard (real only): -5.9, -8.6, -7.1
- B-util (real only) − B-soft2hard (normal): -5.3, -7.7, -6.9

