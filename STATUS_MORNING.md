# Overnight Status — 27 Dec 2026 14:38 IST

- **Supervisor state:** `SUPERVISOR_STOPPED (watcher chain active)` (current/last step: `step1_mm_G_s0_training`)
- **Failure / halt reason:** `None`
- **Guardrails:** `logs/PAUSE_GRID`=present, `logs/ALLOW_MM_SEEDS_1_2`=absent (general seeds 1-2 gated), `logs/ALLOW_MM_E_BH_SEEDS_1_2`=inactive
- **Local plan:** Seed-0 pass (`A..G`) → `mm_seed0_post.sh` (`A/B` backfill, `Geom s0`, 9 `MapProbe`s) → `E s0` picker diags → **Seeds 1–2 of `E` and `Bh` only (`E:1, Bh:1, E:2, Bh:2`, `λ=0`)** → **STOP** (nothing else queued; `λ=0.01` & longer rollouts deferred to Arsh's GPUs).
- **Hardware:** GPU `66%` util, `3954/8192 MiB`, `62.6 °C` | Disk free: repo `820.8 GB`, C: `33.5 GB`
- **Currently training:** `runs_mm/mm_G_s0` at step `4600` (loss `0.00638203788548708`, stalled `0s`)

## Completed Milestones (IST)

| Milestone | Status | Completed Time (IST) |
|---|---|---|
| mm_A_s0 (λ=0) | DONE | 26 Dec 2026 03:12 IST |
| mm_B_s0 (λ=0) | DONE | 26 Dec 2026 08:31 IST |
| mm_D_s0 (λ=0) | DONE | 26 Dec 2026 13:30 IST |
| mm_Bc_s0 (λ=0) | DONE | 26 Dec 2026 19:07 IST |
| mm_Bh_s0 (λ=0) | DONE | 27 Dec 2026 04:32 IST |
| mm_E_s0 (λ=0) | DONE | 27 Dec 2026 09:44 IST |
| mm_C_s0 (λ=0) | DONE | 27 Dec 2026 14:10 IST |
| mm_G_s0 (λ=0) | pending | — |
| mm_Geom_s0 (λ=0) | pending | — |
| Seed-0 Post (backfill + Geom + 9 MapProbes) | pending | — |
| E s0 Picker Diagnostics (probs + TF-vs-FR) | pending | — |
| mm_E_s1 (λ=0, approved E/Bh s1-2) | pending | — |
| mm_Bh_s1 (λ=0, approved E/Bh s1-2) | pending | — |
| mm_E_s2 (λ=0, approved E/Bh s1-2) | pending | — |
| mm_Bh_s2 (λ=0, approved E/Bh s1-2) | pending | — |
| Final 3-seed E vs Bh Complete (STOPPED) | pending | — |

---

# Memory Maze test results (official eval split, 1,000 episodes)

Judge: runs_mm/judge_plateau/judge.pt (47000 steps). Wall/free accuracy on visible tiles of real test frames (steps 500-1000): 91.0%. One-step decoded accuracy per variant: column 'one-step, from z-hat' below. Values: seed mean (per seed in brackets).

## Free-run, all episodes: judge wall/free accuracy on visible tiles (%) by horizon, and more

| variant | seeds | h 1-10 | h 11-25 | h 26-50 | h 51-100 | h 1-100 | seen 101-300 steps ago | seen 301+ ago | object in view | image MSE | cosine z-hat vs z, 1-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A window | 0 | 85.6 | 78.8 | 77.2 | 76.9 | 78.1 | 78.1 | 84.4 | 79.6 | 0.0167 | 0.315 |
| B learned (pose) | 0 | 87.4 | 82.7 | 80.2 | 79.0 | 80.7 | 80.2 | 86.1 | 81.1 | 0.0155 | 0.388 |
| D oracle | 0 | 89.1 | 88.1 | 87.8 | 87.7 | 87.9 | 88.3 | 91.6 | 89.0 | 0.0053 | 0.577 |
| Bc content-only scorer (no pose in query/key) | 0 | 86.7 | 81.1 | 79.1 | 78.5 | 79.9 | 79.6 | 85.7 | 77.8 | 0.0172 | 0.349 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 0 | 87.7 | 83.2 | 80.4 | 78.5 | 80.6 | 79.8 | 86.0 | 80.9 | 0.0144 | 0.392 |
| E random | 0 | 86.0 | 80.2 | 78.6 | 78.0 | 79.3 | 79.1 | 85.1 | 80.0 | 0.0165 | 0.342 |
| C full history | 0 | 87.6 | 83.1 | 80.9 | 79.7 | 81.3 | 80.7 | 86.0 | 81.4 | 0.0141 | 0.418 |
| *baseline: always free* | — | — | — | — | — | 72.8 | 76.2 | 85.5 | — | — | — |
| *baseline: static tile prior* | — | — | — | — | — | 83.2 | 83.4 | 87.7 | — | — | — |

## Free-run class-balanced accuracy & wall F1 (%) — unconfounded across age bins

| variant | bal acc h 1-100 | wall rec | free rec | wall F1 | bal age 1-25 | bal age 26-100 | bal age 101-300 | bal age 301+ |
|---|---|---|---|---|---|---|---|---|
| D oracle | 84.9 | 78.2 | 91.6 | 77.9 | 89.1 | 84.6 | 83.8 | 81.0 |
| Bc content-only scorer (no pose in query/key) | 74.2 | 61.7 | 86.7 | 62.5 | 86.2 | 73.7 | 71.1 | 67.0 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 75.7 | 65.0 | 86.4 | 64.5 | 87.3 | 75.4 | 72.5 | 69.0 |
| E random | 73.2 | 59.7 | 86.6 | 61.0 | 85.6 | 72.6 | 70.1 | 65.8 |
| C full history | 76.2 | 65.1 | 87.3 | 65.4 | 87.5 | 75.9 | 73.1 | 69.5 |

## Free-run retrieval diagnostics, h 1-100 (%)

| variant | share real | useful rate | joint coverage (all) | joint coverage (real picks) | one-step mem joint cov |
|---|---|---|---|---|---|
| D oracle | 100.0 | 99.8 | 100.0 | 100.0 | 100.0 |
| Bc content-only scorer (no pose in query/key) | 99.3 | 56.5 | 62.1 | 61.8 | 82.0 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 76.2 | 57.9 | 62.9 | 54.8 | 86.5 |
| E random | 95.2 | 36.7 | 67.9 | 66.3 | 66.7 |

## Free-run h 1-100 by layout group (seen-layout 299 episodes, unseen-layout 701)

| variant | accuracy, all | seen-layout | unseen-layout | cosine, all | cosine seen-layout | cosine unseen-layout |
|---|---|---|---|---|---|---|
| A window | 78.1 | 78.6 | 78.0 | 0.315 | 0.319 | 0.314 |
| B learned (pose) | 80.7 | 81.0 | 80.5 | 0.388 | 0.389 | 0.387 |
| D oracle | 87.9 | 88.1 | 87.9 | 0.577 | 0.575 | 0.578 |
| Bc content-only scorer (no pose in query/key) | 79.9 | 80.3 | 79.7 | 0.349 | 0.352 | 0.347 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.6 | 81.0 | 80.4 | 0.392 | 0.397 | 0.391 |
| E random | 79.3 | 79.8 | 79.1 | 0.342 | 0.345 | 0.340 |
| C full history | 81.3 | 81.6 | 81.2 | 0.418 | 0.419 | 0.418 |

## One-step (frames 501-1000, teacher-forced): judge accuracy (%) by category, z-hat gap

| variant | one-step, from z-hat | in window | memory | novel | from real z | gap z-hat - real z (pp) | cosine z-hat vs z | memory, seen-layout | memory, unseen-layout |
|---|---|---|---|---|---|---|---|---|---|
| A window | 89.8 | 90.8 | 79.6 | 87.4 | 87.6 | 2.2 | 0.684 | 80.1 | 79.4 |
| B learned (pose) | 90.0 | 90.9 | 80.3 | 90.2 | 87.5 | 2.4 | 0.680 | 80.7 | 80.2 |
| D oracle | 90.1 | 90.9 | 81.5 | 86.2 | 87.4 | 2.7 | 0.682 | 81.8 | 81.3 |
| Bc content-only scorer (no pose in query/key) | 89.9 | 90.8 | 80.0 | 89.8 | 87.3 | 2.5 | 0.679 | 80.4 | 79.9 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 90.0 | 90.9 | 80.6 | 89.4 | 87.2 | 2.9 | 0.688 | 80.9 | 80.4 |
| E random | 89.7 | 90.7 | 79.5 | 89.0 | 87.4 | 2.3 | 0.675 | 80.1 | 79.2 |
| C full history | 89.9 | 90.8 | 80.4 | 88.2 | 88.0 | 1.9 | 0.699 | 80.8 | 80.3 |

## Memory restricted to real items before t0 (evaluation only): free-run h 1-100

| variant | normal | real only | real only, seen 101-300 ago | real only, seen 301+ ago | cosine, real only | real only, seen-layout | real only, unseen-layout |
|---|---|---|---|---|---|---|---|
| Bc content-only scorer (no pose in query/key) | 79.9 | 79.9 | 79.6 | 85.6 | 0.349 | 80.3 | 79.7 |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.6 | 80.8 | 80.2 | 86.0 | 0.400 | 81.2 | 80.7 |
| E random | 79.3 | 79.3 | 79.1 | 85.0 | 0.342 | 79.8 | 79.1 |

## Seed-0 learned pickers vs. E-real (normal & real-only, free-run h 1-100)

| variant (seed 0) | normal (%) | Δ vs E-real (pp) | real-only (%) | Δ real-only vs E-real (pp) | beats E-real by > 1 pp? |
|---|---:|---:|---:|---:|---|
| E random | 79.27 | -0.01 | 79.28 | +0.00 | baseline |
| B learned (pose) | 80.66 | +1.38 | — | — | yes |
| Bc content-only scorer (no pose in query/key) | 79.87 | +0.58 | 79.87 | +0.58 | no |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 80.60 | +1.32 | 80.85 | +1.56 | yes |

**Seed-0 plain verdict:** B and Bh beat E-real (79.28%) by >1 pp on seed 0 (B (+1.38 pp), Bh (+1.56 pp); single seed; Memory Maze seed spread not yet known).

## Paired E-real vs. Bh (content-only scorer, no pose in query/key) across seeds (λ = 0, free-run h 1-100)

| seed | E-real raw (%) | Bh normal raw (%) | Δ raw normal (pp) | Bh real-only raw (%) | Δ raw real-only (pp) | E-real bal (%) | Bh normal bal (%) | Δ bal normal (pp) | Bh real-only bal (%) | Δ bal real-only (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 79.28 | 80.60 | +1.32 | 80.85 | +1.56 | 73.16 | 75.70 | +2.54 | 76.02 | +2.87 |

**Paired E-real vs. Bh >1 pp verdict (seed 0 only):** raw Bh normal = `+1.32 pp`, raw Bh real-only = `+1.56 pp`; balanced Bh normal = `+2.54 pp`, balanced Bh real-only = `+2.87 pp` (single seed; Memory Maze seed spread not yet known).

Success bar for the content-only scorer variants (Bc, Bh; no pose in query/key): beat E-real on free-run accuracy (1-100) in every seed by more than the seed spread (sample std, ddof=1, of the per-seed paired differences X - E-real).

- Bc content-only scorer (no pose in query/key) - E-real per seed (0): +0.6 pp; spread (ddof=1) nan pp; meets the bar: not yet (needs 3 seeds)
- Bh content-only scorer, soft-to-hard (no pose in query/key) - E-real per seed (0): +1.3 pp; spread (ddof=1) nan pp; meets the bar: not yet (needs 3 seeds)

## Picker rank diagnostic (Seed 0, 102 test rollouts): tie-aware max-coverage & single d_best vs. random chance / E

| variant | TF tie-aware Top-8 / Med | FR tie-aware Top-8 / Med | FR tie-aware h=1 → h=100 | TF single d_best Top-8 / Med | FR single d_best Top-8 / Med | Tied-miss Top-1 imag (h 51-100) |
|---|---:|---:|---:|---:|---:|---:|
| B learned (pose) | 56.7% / 6 | 32.1% / 25 | 56.9% → 20.6% | 25.1% / 34 | 12.0% / 80 | 9.8% (single) |
| Bc content-only scorer (no pose in query/key) | 45.1% / 11 | 19.1% / 55 | 48.0% → 9.8% | 16.8% / 59 | 5.5% / 164 | 0.9% (single) |
| Bh content-only scorer, soft-to-hard (no pose in query/key) | 62.7% / 4 | 22.9% / 58 | 62.7% → 8.8% | 29.7% / 26 | 8.6% / 152 | 53.4% |
| Bh content-only scorer, soft-to-hard (real-only) | 62.7% / 4 | 27.7% / 39 | 62.7% → 12.7% | 29.7% / 26 | 10.4% / 117 | 0.0% |
| *exact random chance (hypergeometric, mean 11.5 ties)* | 14.2% / E=119 | 14.2% / E=119 | — | 1.85% / — | 1.85% / — | — |

---

## Needs Your Decision
1. **3-seed `E-real` vs. `Bh` verdict (`λ = 0`, above):** once `E s1, Bh s1, E s2, Bh s2` finish, all local runs STOP (nothing else queued; `logs/ALLOW_MM_SEEDS_1_2` remains absent).
2. **Arsh's GPU queue (NOT run on this PC):** hand off the `λ = 0.01` experiment (`A B Bh`) and the iso-frame longer training rollout test (`L = 32 > W = 16`, [LONGER_ROLLOUT_PROPOSAL.md](LONGER_ROLLOUT_PROPOSAL.md)) to Arsh's GPUs.
3. **Post-Seed-0 pose framing (`F1` vs. `F3` only; `F2` is parked):** choose between **(F1)** truly pose-free visual world model (remove pose from `X`, `mtok`, and scorer) and **(F3)** privileged-pose training → pose-free deployment, informed by `E-real` (3 seeds), `Geom`, `C`, `G`, and `MapProbe`.
4. **Any failure above (if halted):** review the exact failure reason before restarting.
