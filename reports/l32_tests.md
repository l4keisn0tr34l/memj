# L32: longer training rollouts for Memory Maze: tests of the code change

Branch `icwm-l32` (worktree /home/aarnav/attjep-l32), based on the frozen pilot e8fd2b0. Times in IST.

## The change (pilot_mm/train.py only)

- New flags `--rollout_starts` and `--rollout_len`, defaulting to the recipe values (16, 4). They override
  `R["rollout_starts"]` and `R["rollout_len"]`, and meta.json records them (in `recipe`, and as `args`).
- If either flag differs from the default, the run is named `mm_<V>_L<len>_s<seed>` (e.g. `mm_A_L32_s0`), so no existing run is overwritten.
- Nothing else changed. Loss, gradient flow through the whole rollout (no new detach), Bh schedule, optimiser,
  steps and seeding are the same. `git diff --stat e8fd2b0 -- pilot pilot_mm`: only `pilot_mm/train.py`, 7 insertions, 3 deletions.
- Side effect: meta.json `args` of every new run, default ones included, has two extra keys (`rollout_starts`,
  `rollout_len`). A strict meta diff against a seed-0 run (like the icwm chain's `meta_check`) will list them.
- **Val loss at L32 is not comparable with the L4 runs.** `val_loss` uses the run's R. At L32 the validation
  rollouts are 2 x 32 steps per trajectory, instead of 16 x 4, so `loss_ro` and `loss` average over much longer horizons.
  `loss_tf` (the teacher-forced part) is comparable.

Tests 1-3: `scripts/l32_tests.py`, CPU only (GPU hidden), run 2 Jan 2027 17:52-18:00 IST. Raw output: logs_l32/l32_tests_cpu.json (not committed).
The old code is loaded from the git blob `e8fd2b0:pilot_mm/train.py` into the same package. R and the run name are read
from the new `main()` itself: it runs with the given argv and is stopped at its first data access. They are not
rebuilt by the test.

## Test 1: default flags are bit-identical to e8fd2b0 (PASSED)

- With default argv (`--variant {A,Bh} --seed 0 --steps 50000 --lm 0`), `main()` builds an R equal to e8fd2b0's RECIPE
  and the run name equal to the old one (`mm_A_s0`, `mm_Bh_s0`).
- Fixed batch from the train split (2 trajectories), rng `default_rng([0, 0, 11])`, the same initial weights, and
  `torch.manual_seed`. Old and new loss and **every gradient tensor are `torch.equal`**:

| case | gradient tensors | result |
|---|---|---|
| A, `compute_loss`, full 1,001-frame trajectories | 107 | bit-identical |
| Bh soft (all candidates kept), `compute_loss`, 300-frame slice | 139 | bit-identical |
| Bh hard (k = 8), `compute_loss`, 300-frame slice | 139 | bit-identical |
| Bh soft, production 4-chunk `loss_backward_exact` path | 139 | bit-identical |

- Run single-threaded. At 4 CPU threads the *same* code run twice already differs by ~2e-7 relative in the gradient of
  `encoder.conv.0.weight`, because multithreaded CPU conv backward is not bit-reproducible. The loss was equal.

## Test 2: --rollout_starts 2 --rollout_len 32 (PASSED)

- Run names from `main()`: `mm_A_L32_s0`, `mm_Bh_L32_s0`. R differs from RECIPE only in rollout_starts = 2, rollout_len = 32.
- Starts are drawn with `rng.integers(0, T - L)`, so they lie in [0, T-32) = [0, 968] for T = 1,001. A 1e6-draw sample gave min 0, max 968.
  Every start in the instrumented runs was in range, and the last target `s + 32 <= 1000` exists.
- Instrumented A forward (batch 8, full trajectories): 32 rollout calls of 16 rows each, i.e. **2 rollouts of 32 steps per trajectory**.
  Rollout step i queries t = s + i. **Decoded frames per step: 1,536** (8 x (128 + 2 x 32)), unchanged from 8 x (128 + 16 x 4).
  Bh (batch 2, 300-frame slice) gives the same 192 decoded frames per trajectory and the same window counts.
- **When the 16-frame window first holds only predicted frames.** The window at query t is t-15..t
  (`WindowPredictor.features`). At rollout step i the history holds real frames up to s and predicted frames s+1..s+i,
  because step i writes its prediction to s+i+1. So the window s+i-15..s+i holds min(i, 16) predicted frames.
  Measured by comparing the window frames the predictor receives with the real encodings: predicted frames per window by step
  = 0, 1, ..., 15, 16, 16, ... **The first all-predicted window is at the 17th step, i = 16** (asserted; at i = 15 real frame s is still in the window).
  The predicted frames in the history were exactly s+1..s+i at every step (asserted).
- Extra for Bh: retrieval candidates are j <= t - 16 = s + i - 16. So from i = 17 on, Bh's memory can also retrieve
  frames predicted earlier in the same rollout (j = s+1, ...). At L4 this never happened.

## Test 3: Bh at L32, 2 (and 4) chunks give the same loss and gradients as 1 chunk (PASSED)

Setup: `mm_Bh` model in train mode (the soft phase is active only in training), batch 2, 300-frame slice, R from `main()` at 2 x 32.
k_train was set by hand, and the number of kept candidates per query was asserted in every call:
soft k_train = T = 300 (keeps 300), narrowing k_train = 64 (keeps 64), hard k_train = None (keeps 8).
Compared: `loss_backward_exact` with 1, 2 and 4 chunks (the chunk table gives 4 chunks for the whole soft phase), each
against 1 chunk and against production's 1-chunk path `compute_loss(...).backward()`.

Error per gradient tensor: ||g_a - g_b|| / max(||g_a||, 1e-6 x ||g_total||).
The floor matters for one tensor only, `predictor.knet.2.bias`. Its true gradient is exactly 0: it adds q.b to the scores,
which is the same for every candidate of a query, and softmax and top-k ignore a constant shift. Its computed gradient is rounding
noise (~3e-14 in fp32, ~5e-23 in fp64; total gradient norm 0.53), so its plain relative error is noise over noise (~1.1, in
every comparison and in fp64 too). The first fp32 run flagged exactly this tensor. The fp64 rerun below shows it is not a chunking error.

Tolerances: **fp32: loss relative 1e-6, gradient error 1e-5. fp64: 1e-12 and 1e-10.**

| dtype | phase | kept | max loss rel. diff | max gradient error (all 5 comparisons) | result |
|---|---|---|---|---|---|
| fp32 (4 threads) | soft | 300 | 4.8e-8 | 5.0e-6 | pass |
| fp32 (4 threads) | narrowing | 64 | 4.8e-8 | 5.0e-6 | pass |
| fp32 (4 threads) | hard | 8 | 3.6e-8 | 4.3e-6 | pass |
| fp64 | soft | 300 | 0 | 8.2e-15 | pass |
| fp64 | narrowing | 64 | 0 | 8.2e-15 | pass |
| fp64 | hard | 8 | 0 | 8.2e-15 | pass |

In fp64, 1-chunk `loss_backward_exact` and `compute_loss().backward()` are exactly equal (error 0). The fp32 numbers
include the 4-thread run-to-run noise described under test 1.

## Test 4: GPU smoke, 200 steps at --rollout_starts 2 --rollout_len 32 (PASSED)

Command (chain env: MM_DATA, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, /home/aarnav/attjep/.venv):
`python -m pilot_mm.train --variant {A,Bh} --seed 0 --steps 200 --lm 0 --rollout_starts 2 --rollout_len 32 --out /tmp/l32smoke`.
With --steps 200 the Bh schedule runs soft (steps 0-39), narrowing (40-99) and hard (100-199) in the 50k run's proportions. The first 100 steps include warmup, and the total includes start-up and the final val pass.

| variant | s/step, steps 1-100 | s/step, whole run (train_seconds/200) | peak VRAM allocated (MiB) | peak nvidia-smi used (MiB) | OOM fallback fired | 50k h at steps 1-100 rate | 50k h at whole-run rate (incl. start-up, val) |
|---|---|---|---|---|---|---|---|
| A | 1.035 | 1.051 | 4024 | 5270 | no | 14.4 | 14.6 |
| Bh | 4.245 | 2.984 | 6126 | 7516 | no | 59.0 | 41.4 |

Bh logged steps (k_train, chunks): step 0: k 1001, chunks 4; step 100: k 8, chunks 1

meta.json: recipe rollout_starts/rollout_len = 2/32 and args record both flags; run names mm_A_L32_s0, mm_Bh_L32_s0.
Scoring path: `pilot_mm.test_eval <run> --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt --n 2` ran on both smoke checkpoints; modes A: freerun, onestep; Bh: freerun, onestep, freerun_real_only (Bh gets the real-only mode).
Seed-0 reference at L4 (16 x 4, 50k steps): mm_A_s0 4.71 h (0.324 s/step median), peak 4,273 MiB; mm_Bh_s0 8.94 h, peak 6,414 MiB. For Bh the steps 1-100 rate covers soft + narrowing only (slower than hard).

/tmp/l32smoke was deleted after this summary; numbers are in logs_l32/smoke_results.json (not committed).

