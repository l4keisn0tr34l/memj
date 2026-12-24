
## revisit (B without pose: 3/3 seeds; mean ± std over seeds, %)

**free-running, horizons 1-100**

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 36.1 ± 1.0 | 20.6 ± 1.1 | 35.5 ± 0.6 |
| B (pose) | 61.2 ± 0.3 | 40.5 ± 0.6 | 60.2 ± 0.1 |
| A window | 18.1 ± 0.6 | 16.5 ± 0.3 | 23.9 ± 1.0 |
| D oracle | 60.8 ± 0.4 | 39.5 ± 0.3 | 62.8 ± 1.0 |
| E random | 40.4 ± 0.3 | 23.6 ± 0.4 | 38.8 ± 0.9 |

**teacher-forced, horizons 1-100**

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 56.2 ± 0.1 | 58.9 ± 0.3 | 94.8 ± 0.1 |
| B (pose) | 64.5 ± 0.1 | 57.0 ± 0.2 | 95.4 ± 0.1 |
| A window | 55.5 ± 0.1 | 59.2 ± 0.1 | 95.4 ± 0.1 |
| D oracle | 65.5 ± 0.1 | 56.9 ± 0.2 | 95.3 ± 0.2 |
| E random | 56.6 ± 0.2 | 58.9 ± 0.1 | 94.8 ± 0.0 |

**free-running, memory cells by horizon bin**

| variant | 1-1 | 2-10 | 11-25 | 26-50 | 51-100 | 1-100 |
|---|---|---|---|---|---|---|
| B without pose | 54.7 ± 0.6 | 43.5 ± 0.4 | 35.8 ± 0.7 | 35.2 ± 0.8 | 34.7 ± 1.4 | 36.1 ± 1.0 |
| B (pose) | 65.0 ± 0.2 | 64.2 ± 0.1 | 62.3 ± 0.2 | 61.7 ± 0.2 | 60.1 ± 0.5 | 61.2 ± 0.3 |
| A window | 53.5 ± 0.3 | 37.0 ± 0.3 | 19.9 ± 0.3 | 16.7 ± 1.0 | 13.9 ± 0.6 | 18.1 ± 0.6 |
| D oracle | 66.9 ± 0.5 | 64.9 ± 0.1 | 62.8 ± 0.1 | 61.0 ± 0.5 | 59.3 ± 0.6 | 60.8 ± 0.4 |
| E random | 54.8 ± 0.7 | 46.9 ± 0.7 | 41.1 ± 0.9 | 40.4 ± 0.4 | 38.6 ± 0.7 | 40.4 ± 0.3 |

**retrieval, free-running, 1-100**

| variant | precision vs oracle set | useful rate | share real |
|---|---|---|---|
| B without pose | 2.8 ± 0.7 | 19.9 ± 2.3 | 98.7 ± 1.0 |
| B (pose) | 48.0 ± 3.0 | 82.5 ± 0.6 | 84.3 ± 0.6 |
| D oracle | 100.0 ± 0.0 | 70.2 ± 0.0 | 78.5 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.5 ± 0.0 | 86.3 ± 0.0 |

**retrieval, teacher-forced, 1-100**

| variant | precision vs oracle set | useful rate | share real |
|---|---|---|---|
| B without pose | 2.3 ± 0.2 | 14.6 ± 1.4 | 100.0 ± 0.0 |
| B (pose) | 46.9 ± 3.1 | 83.4 ± 0.4 | 100.0 ± 0.0 |
| D oracle | 100.0 ± 0.0 | 70.2 ± 0.0 | 100.0 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.5 ± 0.0 | 100.0 ± 0.0 |

**E restricted to real (prefix) items only (E-real), free-running 1-100**

| variant | memory | novel | in_window | share real |
|---|---|---|---|---|
| E random | 40.4 ± 0.3 | 23.6 ± 0.4 | 38.8 ± 0.9 | 86.3 ± 0.0 |
| E-real | 42.0 ± 0.5 | 23.9 ± 0.6 | 39.9 ± 0.9 | 100.0 ± 0.0 |
| B without pose | 36.1 ± 1.0 | 20.6 ± 1.1 | 35.5 ± 0.6 | 98.7 ± 1.0 |

- free-running: B without pose − E-real, memory 1-100: -5.7, -6.7, -5.4 (mean -5.9)

**retrieval score peakedness (teacher-forced, test segment; 1.0 = uniform)**

| variant | entropy over all candidates (norm.) | entropy over selected k (norm.) | score std | mean top-1 prob (uniform = 0.0044) |
|---|---|---|---|---|
| B without pose (3 seeds) | 0.844 / 0.827 / 0.830 | 0.995 / 0.996 / 0.996 | 2.8 / 3.4 / 4.1 | 0.027 / 0.029 / 0.027 |
| B (pose) (3 seeds) | 0.264 / 0.262 / 0.265 | 0.617 / 0.610 / 0.619 | 40.7 / 37.3 / 40.7 | 0.493 / 0.499 / 0.494 |

**paired differences per seed, memory cells 1-100 (pp)**

- free-running: B without pose − E random: -4.2, -5.8, -3.1 (mean -4.3)
- free-running: B without pose − A window: +18.9, +15.6, +19.2 (mean +17.9)
- free-running: B without pose − B (pose): -24.2, -26.5, -24.8 (mean -25.2)
- teacher-forced: B without pose − E random: -0.0, -0.4, -0.7 (mean -0.4)
- teacher-forced: B without pose − A window: +0.9, +0.6, +0.6 (mean +0.7)
- teacher-forced: B without pose − B (pose): -8.2, -8.4, -8.6 (mean -8.4)


## control (B without pose: 3/3 seeds; mean ± std over seeds, %)

**free-running, horizons 1-100**

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 15.2 ± 0.5 | 13.9 ± 0.4 | 20.1 ± 0.5 |
| B (pose) | 15.5 ± 0.8 | 14.2 ± 0.7 | 21.0 ± 1.9 |
| A window | 16.7 ± 0.4 | 17.4 ± 0.6 | 21.7 ± 1.5 |
| D oracle | 16.0 ± 0.2 | 16.3 ± 1.1 | 20.9 ± 0.8 |
| E random | 15.4 ± 0.4 | 14.6 ± 0.9 | 19.7 ± 0.4 |

**teacher-forced, horizons 1-100**

| variant | memory | novel | in_window |
|---|---|---|---|
| B without pose | 42.0 ± 0.1 | 45.9 ± 0.3 | 94.0 ± 0.1 |
| B (pose) | 42.0 ± 0.1 | 46.2 ± 0.2 | 94.0 ± 0.1 |
| A window | 42.0 ± 0.1 | 46.3 ± 0.2 | 94.6 ± 0.1 |
| D oracle | 41.9 ± 0.0 | 46.2 ± 0.1 | 93.9 ± 0.0 |
| E random | 42.0 ± 0.1 | 46.2 ± 0.2 | 93.9 ± 0.0 |

**free-running, memory cells by horizon bin**

| variant | 1-1 | 2-10 | 11-25 | 26-50 | 51-100 | 1-100 |
|---|---|---|---|---|---|---|
| B without pose | 40.1 ± 0.6 | 23.5 ± 0.3 | 15.6 ± 0.5 | 13.9 ± 0.4 | 13.5 ± 0.8 | 15.2 ± 0.5 |
| B (pose) | 40.3 ± 0.5 | 23.5 ± 0.1 | 15.9 ± 0.2 | 14.0 ± 0.8 | 14.0 ± 1.1 | 15.5 ± 0.8 |
| A window | 39.9 ± 0.4 | 23.4 ± 0.1 | 16.2 ± 0.5 | 15.5 ± 0.4 | 15.6 ± 0.7 | 16.7 ± 0.4 |
| D oracle | 40.3 ± 0.5 | 23.8 ± 0.2 | 17.1 ± 0.7 | 14.7 ± 0.2 | 14.2 ± 0.3 | 16.0 ± 0.2 |
| E random | 40.8 ± 0.6 | 23.3 ± 0.3 | 15.7 ± 1.2 | 13.7 ± 0.5 | 13.8 ± 0.5 | 15.4 ± 0.4 |

**retrieval, free-running, 1-100**

| variant | precision vs oracle set | useful rate | share real |
|---|---|---|---|
| B without pose | 3.6 ± 0.2 | 19.5 ± 0.7 | 97.4 ± 3.7 |
| B (pose) | 2.9 ± 0.4 | 16.9 ± 0.8 | 96.0 ± 3.1 |
| D oracle | 100.0 ± 0.0 | 70.1 ± 0.0 | 78.4 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.3 ± 0.1 | 86.3 ± 0.0 |

**retrieval, teacher-forced, 1-100**

| variant | precision vs oracle set | useful rate | share real |
|---|---|---|---|
| B without pose | 3.5 ± 0.8 | 18.2 ± 2.2 | 100.0 ± 0.0 |
| B (pose) | 3.0 ± 0.4 | 16.7 ± 1.1 | 100.0 ± 0.0 |
| D oracle | 100.0 ± 0.0 | 70.1 ± 0.0 | 100.0 ± 0.0 |
| E random | 3.5 ± 0.0 | 18.2 ± 0.0 | 100.0 ± 0.0 |

**E restricted to real (prefix) items only (E-real), free-running 1-100**

| variant | memory | novel | in_window | share real |
|---|---|---|---|---|
| E random | 15.4 ± 0.4 | 14.6 ± 0.9 | 19.7 ± 0.4 | 86.3 ± 0.0 |
| E-real | 15.3 ± 0.4 | 14.2 ± 0.7 | 19.6 ± 0.2 | 100.0 ± 0.0 |
| B without pose | 15.2 ± 0.5 | 13.9 ± 0.4 | 20.1 ± 0.5 | 97.4 ± 3.7 |

- free-running: B without pose − E-real, memory 1-100: -0.1, -0.6, +0.5 (mean -0.1)

**paired differences per seed, memory cells 1-100 (pp)**

- free-running: B without pose − E random: -0.1, -0.9, +0.5 (mean -0.2)
- free-running: B without pose − A window: -1.5, -2.3, -0.8 (mean -1.5)
- free-running: B without pose − B (pose): -0.3, +0.0, -0.8 (mean -0.3)
- teacher-forced: B without pose − E random: -0.0, -0.2, +0.2 (mean -0.0)
- teacher-forced: B without pose − A window: -0.0, -0.0, -0.1 (mean -0.1)
- teacher-forced: B without pose − B (pose): +0.2, -0.1, +0.0 (mean +0.0)

