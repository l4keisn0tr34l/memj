# L32 code review (Claude): origin/icwm-l32 @ 2fab3c5 vs e8fd2b0

Read-only review, 2 Jan 2027 (18:45-19:05 IST). No GPU use. Reviewed: `git diff e8fd2b0 origin/icwm-l32` (pilot_mm/train.py,
scripts/l32_tests.py, reports/l32_tests.md incl. test 4), and the uncommitted job files in /home/aarnav/attjep-l32/logs_l32/
(l32_run.sh, disk_watchdog.sh, smoke_wait.sh, smoke_summary.py). The train.py diff in 2fab3c5 is byte-identical to the one in
f02ff10, which CPU tests 1-3 ran on (same diff sha256). 2fab3c5 only adds the test 4 section of reports/l32_tests.md.

**Verdict: FIX FIRST.** train.py and the comparability checks pass. Before launch, l32_run.sh needs one edit (FIX 1 below)
to meet item 4 ("cannot overwrite existing results"). The edit does not touch training code, so no re-test is needed.

## 1. Default flags: training unchanged (PASS)

- The only code change is 10 lines in `pilot_mm/train.py` (7 added, 3 removed). `R = dict(RECIPE, rollout_starts=..., rollout_len=...)`
  with argparse defaults taken from RECIPE (16, 4), so the default R equals RECIPE. `run_name` returns `mm_{V}_s{seed}` unless a
  rollout flag differs.
- Seeding, the data order (`ds.loader(train, seed, start, ...)`), the per-step rng `default_rng([seed, step, 11])` and the order of
  the draws (t, then s) are untouched. With default flags, the rollout-start draw keeps size `B*16` and range `T-4`, so every step
  makes the same random draws.
- Test 1 (single thread, old train.py loaded from the e8fd2b0 blob): loss and all 107 (A) / 139 (Bh) gradient tensors are
  `torch.equal`, for A, Bh soft, Bh hard and the production 4-chunk exact path. R and the run name are read from `main()` itself.
- Only side effect: meta.json `args` gains two keys. l32_run.sh's `meta_check` allows exactly those keys.

## 2. --rollout_starts 2 --rollout_len 32 (PASS)

- `rows = arange(B).repeat_interleave(2)` gives 2 rollouts per trajectory. The loop runs 32 steps. Starts come from
  `rng.integers(0, T-32)`, i.e. [0, 968], and the last target `s+32 <= 1000` exists. Decoded frames per step:
  8 x (128 + 2 x 32) = 1,536. Test 2 measured all of these.
- Gradient flow is the pilot's. `Hr[rr, s+i+1] = zhat[:,0].to(Hr.dtype)` has no detach, in both `compute_loss` and
  `loss_backward_exact`. In the exact path, `Hd` is detached from the encoder but requires grad, and the gradient is passed back
  once through `H.backward(Hd.grad)`.
- Bh schedule: `bh_k(step, steps, T, R)` reads only soft_end, hard_from, k and W, so it is unchanged. Chunking: NR = 16 rows is
  divisible by every chunk count the code can reach (1, 2, 4, 8), and M = 128. Test 3 shows 1, 2 and 4 chunks are exact at 2 x 32
  (fp64 gradient error 8e-15) in the soft, narrowing and hard phases. The chunk table (results/mm_bh_chunks.json) is byte-identical to
  main's, so Bh will not run the measurement subprocess.
- Resume (**checked by reading only; not run**): the run dir is `runs_mm/mm_{V}_L32_s0`, and R is rebuilt from argv. l32_run.sh's retries pass the same `$FLAGS`, so a
  resume gets the same R, name, rng, loader offset and chunk floor. This path is not exercised by test 4 (200 steps < ckpt_every 500).
  It is checked by reading only. The resume code itself is the one mm_A_s0 used (stopped at 10k and resumed), and only R's two
  keys are new.
- Optional hardening (not required): the checkpoint does not store the rollout settings, and the resume asserts check only lm,
  variant and n_train. A run resumed with `--rollout_starts 4 --rollout_len 32` would silently continue mm_A_L32_s0, because the
  name encodes only L. Fix: add `rollout=(R["rollout_starts"], R["rollout_len"])` to the `save()` dict and
  `assert tuple(ck.get("rollout", (16, 4))) == (R["rollout_starts"], R["rollout_len"])` in the resume block. Not needed for this job,
  because the script always passes fixed flags.

## 3. Validation loss uses 32-step rollouts (PASS: nothing depends on it)

- In train.py, `val_loss` output is only logged. There is no early stopping, no best-checkpoint selection and no LR-on-plateau.
  test_eval always loads `ckpt_final.pt`.
- Other readers of the `val` rows: `pilot/lm_sweep.py` (reads `loss_tf` only; grid/sweep tooling), `pilot/convergence.py` (plots),
  and `scripts/mm_overnight_health.py` (NaN health check). None of them is run by l32_run.sh. The judge's own `val` is separate.
- Caveat for reports: L32 `val.loss_ro` and `val.loss` are not comparable with the L4 runs (smoke: 0.0197 after 200 steps is a
  32-step average). `val.loss_tf` is comparable. reports/l32_tests.md already says this.

## 4. l32_run.sh and helpers (one fix needed; the rest PASS)

Matches the chain and seed 0:
- Env: MM_DATA=/home/aarnav/attjep/data_mm/9x9, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, the same venv.
- Train flags: `--seed 0 --steps 50000 --lm 0 --out runs_mm` plus the two rollout flags. The other args (workers 4, val_every 1000,
  ckpt_every 500) are defaults, as in seed 0's meta.json. The manifest resolves to /home/aarnav/attjep/data_mm/9x9/manifest.json
  (sha 737281bd06f1), as in seed 0.
- Judge: /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt, sha256-identical to the chain's `runs_mm/judge_plateau/judge.pt`
  (390caf45...). Scoring: `pilot_mm.test_eval <run> --judge ... --out results/mm_test`, as in the chain. Bh is in
  `REAL_ONLY_RUNS`, so it gets `freerun_real_only`, and the script fails loudly if that mode is missing. Test 4 confirmed the modes
  (A: freerun, onestep; Bh: + freerun_real_only). `data_mm` in the worktree is a symlink to main's, and eval_layout_groups.json is
  identical.
- Picker: `scripts/mm_picker_tf_vs_fr.py runs_mm/mm_Bh_L32_s0 [--real_only]` with defaults (split eval, n_traj 34, dev cpu). Seed 0's
  two Bh JSONs (written at 073e054) record split eval, 102 rollouts, and tags `mm_Bh_s0` / `mm_Bh_s0_real_only`. The script has not
  changed since 073e054. The E baseline is None in both, because mm_E_s0_tf_vs_fr.json does not exist, so the output is like for like.
- Disk watchdog: runs in its own session (setsid) and refuses to run if it shares the chain's PGID. It sends SIGSTOP to the
  chain's PGID plus the process tree below 25 GiB, and the start gate needs 27 GiB. It never kills or deletes. C: free now: 55.8 GiB.
- Lock: `$(git rev-parse --git-dir)/index.lock` = /home/aarnav/attjep/.git/worktrees/attjep-l32/index.lock, i.e. the worktree's
  own lock. Commits use explicit paths (`git commit -- files`), so anything else staged is not swept in. results/ is not gitignored.
- GPU gate: no compute app (nvidia-smi `--query-compute-apps` works here: it listed the smoke's pid), < 1500 MiB used, and no
  python process matching the pilot/q1/item1 patterns (python only, per the pgrep pitfall). It waits up to 30 min before each
  train and score start. Any other python on the GPU is caught by the compute-app and memory checks.
- No overwrite of existing results: seed-0 names are never written (the L32 run dirs are new, in the worktree's own runs_mm/,
  not main's). A variant with `results/mm_test/mm_{V}_L32_s0.json` is skipped, and train.py returns early if train_done.json exists.

**FIX 1 (required for item 4).** `picker()` has no existence check. Re-running l32_run.sh after a finished job re-runs both
picker modes and overwrites the committed `results/mm_picker_diag/mm_Bh_L32_s0{,_real_only}_tf_vs_fr.json` and figure. At 4 CPU
threads the output is not guaranteed bit-identical. The fix must still commit an output left uncommitted by an earlier
partial run (for example, normal done and real_only failed, or a failed commit). Exact edit in `picker()`:

```bash
  for mode in normal real_only; do
    stem=$name$([ $mode = real_only ] && echo _real_only)
    if [ -f "results/mm_picker_diag/${stem}_tf_vs_fr.json" ]; then
      ev "picker $mode: ${stem}_tf_vs_fr.json exists; not recomputed"
    else
      ... existing ev / run / rc check / "picker $mode done" lines, unchanged ...
    fi
    files+=("results/mm_picker_diag/${stem}_tf_vs_fr.json")
    [ -f "figures/mm_picker_diag/${stem}_tf_vs_fr_rank.png" ] && files+=("figures/mm_picker_diag/${stem}_tf_vs_fr_rank.png")
  done
  [ -z "$(git status --porcelain -- "${files[@]}")" ] && { ev "picker: outputs already committed"; return 0; }
  commit_push "Memory Maze mm_Bh_L32_s0: picker diagnostics (normal and real-only)" "${files[@]}"
```

(The `return 1` inside the failure branch stays.)

Push: `commit_push` retries a plain `git push` 3 times, then sends an alert and keeps the commit locally. **Keep this as it is.**
Do not add an automatic `git pull --rebase` to the job. It runs between the A and Bh arms, so a pull could change `pilot_mm/`
under the Bh run. It could also change l32_run.sh while bash is executing it. Nothing else pushes to icwm-l32. A manual
pull and push after the job is the safe way to handle a push failure.

Also worth doing (not blocking): commit logs_l32/l32_run.sh and its helpers to icwm-l32, so the launched job's exact code is recorded.

## 5. Comparability of mm_{A,Bh}_L32_s0 with mm_{A,Bh}_s0 (PASS, with notes)

- Same training code apart from the flags. Seed 0's runs used older commits. mm_A_s0's first 10k steps ran at about afcb2f6
  (lambda sweep, `runs_mm_sweep/lam0`; its first meta row records steps 50000, lm 0 and the same recipe), and the rest at about
  0254724 (25 Dec). Bh ran at about 23f320d (26 Dec). From afcb2f6 to e8fd2b0, the only training-path changes are the Bh
  chunk-table auto-measure block (needs the table to be missing; it exists) and Geom additions (dataset `with_geom`, the Geom entry
  in VARIANTS, and the Geom branch in train.py). None of these apply to A or Bh. pilot/ is unchanged.
- Scoring code: mm_Bh_s0 was scored at 7c944fe (26 Dec). From there to e8fd2b0, evaluate.py, judge.py and models.py are unchanged.
  test_eval.py only added B to `REAL_ONLY_RUNS` and changed its docstring. The recorded judge is `runs_mm/judge_plateau/judge.pt`,
  47,000 steps, 299 seen / 701 unseen episodes. The job uses the same judge file (sha-identical).
- **Use the 27 Dec re-score of mm_A_s0 as the reference.** The copy of `results/mm_test/mm_A_s0.json` in icwm-l32's tree (from
  e8fd2b0) is the 25 Dec score (3934959), made with an older evaluate.py. It lacks 180 freerun fields (free_rec_* recall
  breakdowns) that mm_A_L32_s0 will have. The 27 Dec re-score, made with e8fd2b0 code (committed on icwm-seeds as e7f438e,
  and present in /home/aarnav/attjep), has every one of those fields. All values shared with the 25 Dec file are identical
  (checked: 0 of the common freerun keys differ). So nothing needs re-scoring, but tables comparing A at L32 with L4 must read the
  re-score. Bh's picker JSONs are identical in icwm-l32 and main. The E baseline field is None for both seed 0 and L32 (no
  mm_E_s0_tf_vs_fr.json in either tree when run), so the two are like for like.
- Same init (`torch.manual_seed(0)` before model build), the same data order, manifest, torch 2.11.0+cu128, LR schedule, steps,
  batch, the 1:1 loss weighting (mean over TF + mean over rollout steps), judge, test set and picker rollouts.
- Differences that come from the design itself: 16 rollout starts per step instead of 128; starts drawn from [0, 968] instead of
  [0, 996]; the Bh `gen` draws follow a different call pattern; GPU nondeterminism (cuDNN) applies to both, as before.
- mm_A_s0 was trained in two segments (the lambda-sweep stop at 10k, then resumed). mm_A_L32_s0 will run in one piece unless a
  retry resumes. The resume restores all RNG states, so this is not a confound beyond GPU nondeterminism.
- Bh retrieving its own predictions from rollout step i = 17 on (candidates j <= s+i-16): I see no reason this breaks the
  comparison. Candidates take the real pose and action rows (P[rows], A[rows]) whether the frame is real or predicted, which is
  what the normal-mode free-run evaluation does. This is what the L32 Bh-vs-Bh-real-only comparison is meant to probe. Report it
  as a design difference, not a confound. The real-only picker diagnostic measures it.
- Single seed per arm: read any L32-vs-L4 gap against the seed-0 vs seed-1 spread (icwm A/C replicates), not as a significant result.

## Test 4 numbers (from reports/l32_tests.md @ 2fab3c5 and logs_l32/smoke_results.json)

| variant | s/step 1-100 | s/step whole 200 | peak alloc MiB | peak nvidia-smi MiB | OOM fallback | 50k estimate |
|---|---|---|---|---|---|---|
| A | 1.035 | 1.051 | 4,024 | 5,270 | no | ~14.5 h (L4: 4.71 h) |
| Bh | 4.245 | 2.984 | 6,126 | 7,516 of 8,192 | no | ~41 h (the 200-step smoke has the 50k run's phase proportions); L4: 8.94 h |

- Bh used 4 chunks at step 0 (soft, k = 1001) and 1 chunk at step 100 (hard, k = 8), as the table predicts. Peak allocation
  (6,126 MiB) is below mm_Bh_s0's 6,414 MiB. The exact OOM fallback (up to 8 chunks) is still there.
- Both smoke checkpoints went through test_eval with the real judge (--n 2), with the expected modes.
- **Cost, for scheduling:** the same decoded frames cost about 3.2x (A) and about 4.6x (Bh) the L4 time, because 32 sequential
  rollout calls of 16 rows replace 4 calls of 128 rows. The whole job is about 14.5 h + about 41 h + scoring (about 0.5 h)
  + CPU picker: **about 56 h (about 2.3 days) of GPU**. Launched at about 19:30 IST on 2 Jan, it finishes about 03:30 IST on 5 Jan. Every other GPU job waits for it. This is not a code issue, but worth a conscious go/no-go.
