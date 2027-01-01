# Audit: `pilot_mm/item1_eval.py` (zero-training drift fixes), before the GPU run

> **Update (1 Jan 2027): all proposed fixes were applied on `icwm-item1`, together with the new locked pass mark and the Stage 0 gate; see "Fixes applied" at the end. The findings below describe the code as first audited (`cfa61f8`).**

**Date:** 1 Jan 2027 · **Audited:** `origin/next-steps` @ `cfa61f8` (worktree `/home/aarnav/attjep-item1`, branch `icwm-item1`) · **Reference:** `e8fd2b0` (code that trained Bh/E s0–s2)
**Mode:** audit only. CPU only (`CUDA_VISIBLE_DEVICES=""`, `nice -n 19`, `OMP_NUM_THREADS=2`). No code changed. Checkpoints, judge and data were read by absolute path from `/home/aarnav/attjep`. Scratch scripts are in `/tmp/claude-1000/s/981139713693/scratchpad/`.

## Verdict: not ready to run as is. One blocker, then two cheap safeguards

| # | Severity | Finding |
|---|---|---|
| B1 | **BLOCKER** | **Tape-Bayes crashes under CUDA bf16 autocast**, about 3.5 h into the run, and no results are saved. `torch.quantile` at `item1_eval.py:502` receives a bf16 tensor: `_normbank_scores` (`:308`) is an `einsum`, which CUDA autocast runs in bf16, and `quantile` has no CUDA autocast rule. The result is `RuntimeError: quantile() input tensor must be either float or double dtype`. I reproduced this on CPU with the CUDA autocast op set emulated. Casting the input to float (`vr.float()`) fixes it (tested). The CPU smoke run misses it because autocast is off on CPU (`:341`, `:556`). |
| S1 | High | **Nothing is written until the very end** (`:1120–1127`). Any crash, OOM or Colab disconnect in a ~9–10 h run loses everything. Proposal: dump each finished block (baselines, each method's tune log and VERDICT pool, each TEST spec) to JSON as it completes, and skip blocks that are already done on restart. |
| S2 | High | **The baseline is never checked against the official numbers, and TEST runs last.** Proposal: a gate that runs Bh-real on TEST for s0 first (~9 min on the 3060 Ti) and aborts unless it matches `results/mm_test/mm_Bh_s0.json` (see §4). |

All fixes here are proposals only. Nothing was edited.

---

## 1. Code match vs `e8fd2b0`

`item1_eval.py` imports (`:48–55`): `pilot_mm.{dataset, data, evaluate, judge, models, oracle, test_eval, val_split}`, and through `pilot_mm/models.py` it also imports `pilot.models` and `pilot.latent_match`.

| Module | Diff vs `e8fd2b0` | Effect on forward pass / evaluation |
|---|---|---|
| `pilot_mm/evaluate.py`, `judge.py`, `models.py`, `data.py`, `raycast.py`, `pilot/latent_match.py` | none | none |
| `pilot/models.py` | `:177–178` `real_upto` can be a per-row tensor, and a new `window_dropout` (default 0.0). `:222–232` tensor `real_upto` in `select`, plus oracle `max_j` clamp (D/Geom only). `:285–288` window dropout, active only when `self.training and window_dropout > 0` | **None in eval.** With an int or `None` `real_upto`, the candidate mask is the same as before. Window dropout is off in `eval()`. |
| `pilot_mm/dataset.py` | `:86–98`, `:142–181` add `geom_frustum` / `vis_packed` options (default off) | none (item1 uses `with_oracle=False` and the defaults) |
| `pilot_mm/oracle.py` | `:96–140` adds `greedy_cover_step_masked` and `rollout_oracle_masked` | none (item1 imports only the unchanged `seen_age_freerun`) |
| `pilot_mm/test_eval.py` | `:73` groups path built from `ds.ROOT` | none (item1 imports only the unchanged `selected_judge_path`, `:44–46`) |
| `pilot_mm/val_split.py` | new file | split logic only (§3) |

**item1's own re-implementation of the forward pass.** `_features_with_custom_mem` (`:139–188`) re-implements `WindowPredictor.features` (`pilot/models.py:274–318`) with an externally supplied `(sel, selv, bias)`. `_select_topk_from_scores` and `_log_weight_bias` (`:198–212`) re-implement `select` (`pilot/models.py:255–271`, hard-k branch).
- **fp32 check:** on the first 3 TEST episodes, item1's `baseline` gives the same 90 shared metrics as the official `freerun_eval`, bit for bit in normal mode and within 1.8e-8 in real-only mode (summation order).
- **bf16 check:** see §4. It matches once CUDA's fp32 promotion of `log_softmax` is emulated.
- `test_item1_custom_mem_matches_window_predictor_exact` passes (3/3 of the item1 and split tests pass on CPU).

**Intended departures from the trained forward pass** (method components, not bugs, but worth knowing):
- Tape-Bayes adds a non-zero logit bias on the **null token** (`:518–520`, `:177`). The model was trained with 0 there (`pilot/models.py:307`).
- NormBank, Div-MMR and Prefix-TTT change the scores, and therefore the attention bias `log_softmax(vals)+log k` (`:201`), as well as the set of picks.
- The anatomy pass (`collect_anatomy`) does not change the picks.

## 2. Leakage: methods use only real frames before t0, with no pose or simulator labels

**No leakage found in any retrieval method.**

- **Candidates.** Every method restricts to `j ≤ s−1−W` (`:625`). The real-only methods add `j ≤ t0−1` (`:626–627`).
  - `H = Hreal[rows].clone()` (`:605`) holds real *future* frames at positions ≥ s. They are never read: candidates stop at s−1−W, and the window stops at t = s−1 (`:164`).
  - Positions t0..s−1 are overwritten with ẑ before they can be read (`:706`).
  - `H_norm` (`:607`) also holds real future latents at ≥ s. In Div-MMR, `max_sim` and `eff` are computed over all T, but they only matter through `avail ⊆ cand` (`:240`, `:264`), so the future entries are never used.
- **NormBank** (`:299–308`): uses only the learned content q/k. The key mean is taken over `cand` only.
- **E-div-real** (`:277–296`): uses only the RNG and `jmax = min(s−1−W, t0−1)`.
- **Prefix-TTT** (`:312–385`):
  - Calibration rollouts start at t = 200, 260, 320 and 380 and run 100 steps, so the highest target frame is 479 and the highest read index is 478 (assert at `:330`). The real-only calibration also restricts to `≤ t_cal−1` (`:357–358`).
  - The fit uses q(ẑ) → q(z_real) pairs inside [0, 479] only. It runs once per batch, before the evaluation rollout, and is independent of t0. Since 479 < 500 ≤ t0, it is causal for every t0.
- **Tape-Bayes** (`:388–521`, `:609–656`):
  - The jump graph uses keys of real frames `0..t0−1` only (`:425–437`).
  - Propagation uses the true action `a_{s−1}` (`:654`), which the model itself receives as input, and `A[j]` for `j < t0`. The belief is masked to `cand_real` (`:487`).
  - The null threshold is a quantile over `cand_real` scores (`:500–502`).
  - No pose is used, and no layout or visibility.
- **Pose and labels appear only where the official evaluation also uses them:**
  - The model's own window and memory tokens use the true pose `P` (`:163`, `:175`), exactly as trained and as in `freerun_eval`.
  - The judge scores with `P[rows, s]` (`:710`).
  - `vis`, `wall` and `seen` (`:588–592`, `:711–759`) are used only for scoring.
- **Anatomy** (`:661–702`): `q_tf` reads real frames after t0 (`Hreal[rows]` at `s−1`, `:662`). This is a diagnostic only. It runs after `sel` is fixed and does not feed any choice.

## 3. Split discipline and the pass mark

- **The split file is sound.** `configs/mm_val_tune_verdict_split.json` passes `verify_val_split` against the live manifest (`val_split.py:26–40`): TUNE 100 and VERDICT 400 are disjoint, together they equal `man["val"]`, they share nothing with train or eval, and the sha is `efacbe762589`. All six checkpoints carry the same manifest sha.
- **Tuning uses TUNE only.** `_tune_on_val` is called only with `tune_data` (`:1053`, `:1055`, `:1064`, `:1072`). The key is (h51–100 balanced accuracy, h51–100 hit rate), compared as a tuple (`:963–966`), which matches docstring `:24–25`. NormBank is tuned in two stages: τ first with no diversity, then the Div-MMR grid at that τ (`:1052–1055`).
- **The verdict uses VERDICT only.** Baselines, controls and the winning configs are all scored on `verdict_data` (`:1020–1077`). `evaluate_pass_mark` reads only `val_res` (`:1080`).
- **TEST never selects.** It runs only after `sel_params` and `verdicts` are fixed (`:1083–1098`).
- **The pass mark matches the docstring exactly.** Docstring `:26–29` is implemented at `:836–847`: hit > Bh_real, AND bal > Bh_real, AND bal > max(E_div_real_E, E_div_real_Bh). All three are means over seeds on VERDICT h51–100, and the unit test covers the "stronger control" case.
- **Points to be aware of (not violations):**
  - There is **no rule for choosing one winner**. The code gives PASS/FAIL for each of the 5 method rows and stops. If several pass, the choice is not specified.
  - The comparisons are **strict `>` on 3-seed means with no noise margin**, across 5 candidates. For scale, the official Bh TEST h51–100 balanced accuracy across seeds is 73.19 / 74.09 / 73.47 (SD ≈ 0.46 pp), so a noise-level gain can PASS.
  - **Layout overlap between splits** (episodes are disjoint; some layouts are shared). Unique layouts: TUNE 100, VERDICT 397, TEST 982. TUNE∩TEST = 3, VERDICT∩TEST = 6, TUNE∩VERDICT = 1. VERDICT shares 114 layouts with train and TUNE shares 26, much like TEST's "seen" group. This is minor.

## 4. Baseline sanity: does the script's Bh-real TEST reproduce `mm_Bh_s0.json`?

**Expected to match on GPU, but the full 1,000-episode GPU reproduction was not run** (GPU busy, CPU only). The evidence is that item1's baseline equals the official `freerun_eval` on the first 3 TEST episodes, in normal and real-only mode, for all 90 shared metric keys:

| Precision | Result |
|---|---|
| fp32 | identical (max difference 1.8e-8) |
| bf16, CUDA emulated (CPU autocast, plus `log_softmax`/`softmax` promoted to fp32 as CUDA's autocast does) | identical (max 1.5e-8). For example, real-only h1–100 raw accuracy is 81.895 vs 81.895, and h51–100 joint coverage is 58.976 vs 58.976. |
| bf16, naive CPU autocast (no fp32 promotion) | differs by up to 2.3 pp in joint coverage and 0.7 pp in raw accuracy. The cause is item1 leaving the scores in bf16 (`:635`, no `.float()`; the official code has it at `pilot/models.py:244`), so `log_softmax` runs in bf16. **On CUDA, autocast promotes `log_softmax` to fp32, so this should not occur.** Adding `.float()` at `:635` (and `:649`) makes the CPU emulation match as well (tested). |

Remaining risk on the GPU: `topk` runs on bf16 scores, while the official code runs it on the same values cast to fp32. The values are equal, so only tie-break order could differ. Batch composition also differs (see below). Both effects should be at most a few hundredths of a pp. Only the gate S2 can settle this.

**GPU gate targets** (`freerun_real_only.all`, h1–100, raw / balanced accuracy, %):

| | raw | balanced | h51–100 raw / balanced |
|---|---|---|---|
| s0 | 80.847 | 76.024 | 78.941 / 73.797 |
| s1 | 81.053 | 76.354 | 79.294 / 74.205 |
| s2 | 80.801 | 75.892 | 79.072 / 73.709 |

Balanced accuracy = ½(`wall_rec_all` + `free_rec_all`). That is `_bal_from` at `:111–114`, the same formula as `scripts/mm_test_table.py`.

**How item1's Bh-real TEST differs from `test_eval`:**
- **Episodes.** item1 uses `man["eval"]`, all 1,000, in manifest order (`:999`). The official run splits them into seen (299) and unseen (701) and pools with `combine` (`test_eval.py:32–41`, `:88–94`). Because `combine` pools as sum-of-numerators over sum-of-denominators, the pooled numbers are identical. item1 does not report seen/unseen.
- **Starts, horizon, bins.** Both use the same `T0S = (500..900)`, `HORIZON = 100` and `HBINS`, imported from `evaluate.py:25–27`.
- **Real-only batching.** item1 restricts per row (`cand_real`) with all 5 starts in one pass of 8 trajectories × 5 = 40 rows. The official code runs one t0 per pass with `real_upto = s0−1` and 40 trajectories (`evaluate.py:71–79`). The math is the same; only batch composition, and therefore GPU kernel rounding, differs.
- **Metric definitions.** `tile_all`, the `_class_add` confusion counts, `retr_joint_cov(_real)`, `retr_frac_real`, `imgmse` and `cos_zhat_z` (`:765–773`) are copied from `evaluate.py:166–199`. Not computed: age, seen/never-seen, object and vector metrics.
- **Not validated by this check:** `set_hit_rate` and `chance_hit_rate` (`:733–771`) are new to item1 and have no counterpart in `mm_Bh_s0.json`, yet they are half of the pass mark.
  - Their definition matches the docstring: a row counts only if it has ≥ 1 seen tile. The ties are the max-coverage frames among real candidates `j < min(s−W, t0)`, and chance is exact hypergeometric over `N_cand`, which includes imagined candidates for the "normal" methods.
  - For the normal methods, imagined picks can never be hits by construction, so their hit rate is not directly comparable to the real-only rows.
  - **`set_hit_rate` is conservative for methods that may pick imagined frames** (Bh_normal, NormBank_DivMMR_normal, Prefix_TTT_normal). A hit needs one of the 8 picks to be a *real* frame tied for maximum coverage. Every slot spent on an imagined frame (index ≥ t0) can only lower the chance of a hit, even when that imagined frame shows the right tiles. So for these methods the hit rate is a lower bound on retrieval quality, and it gets stricter at longer horizons, where more imagined candidates exist. Their chance line is also lower, because `N_cand` counts the imagined candidates. This only makes pass-mark test (b) harder for the normal methods; it cannot make a method pass wrongly. Joint coverage (`retr_joint_cov_*`) also counts imagined picks only through real visibility, so the same caveat applies.
- **Missing safety asserts.** item1 does not check the checkpoint's or the judge's manifest sha. Compare `test_eval.py:60` and `:68` with `item1_eval.py:117–136`.

## 5. CPU smoke run

- **The docstring's command fails:** `item1_eval.py: error: unrecognized arguments: --n_val 2`. The docstring line `:33` is wrong: the flags are `--n_tune` and `--n_verdict` (`:978–979`).
- **The smoke run that was done** (exit 0, 5.1 min, output in `/tmp/item1_smoke/`):
  ```
  --seeds 0 --n_tune 2 --n_verdict 2 --n_test 2 --fast_grid --dev cpu --out_dir /tmp/item1_smoke \
  --runs_root /home/aarnav/attjep/runs_mm --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt
  ```
  - I ran it through a shim that only pins torch to 2 threads, because `:990` forces `torch.set_num_threads(4)` and overrides `OMP_NUM_THREADS`.
  - `--runs_root` and `--judge` had to be absolute: the worktree has its own `runs_mm/` (only `mm_D_s0` metadata) and no `judge_selected.json`.
  - All 9 rows were produced. The only warning is `Mean of empty slice` at `:1030`. It is expected, because imagined keys cannot exist for h1–10 (they appear only from i ≥ W+1), so that anatomy cell is NaN by construction.
- **Runs only under bf16 emulation** (it cannot run on CPU otherwise): every method ran under bf16 autocast, including `collect_anatomy=True`. Only Tape-Bayes fails (**B1**).
- **Launcher (`scripts/run_item1_eval.sh`) issues:**
  - It passes no `--judge`. `selected_judge_path()` is relative to the working directory and falls back to `runs_mm/judge/judge.pt` if `runs_mm/judge_selected.json` is missing. That is the *non-plateau* judge, not the plateau judge (47k steps) that the official numbers used. **Pass `--judge` explicitly.**
  - `RUNS_ROOT` and `DATA_ROOT` are relative and the script `cd`s into the repo. In this worktree they need absolute paths or per-entry read-only symlinks, because `runs_mm/` already exists there as a real directory.
  - It `touch`es `logs/PAUSE_GRID` and never removes it.

**Run-time estimate for the full run** (3 seeds, full grids, TUNE + VERDICT + TEST):
- **Evaluation count.** Per seed: TUNE has 40 configs × 100 = 4,000 episode-evals (NormBank 2×11, Prefix-TTT 2×6, Tape-Bayes 6). VERDICT has 9 × 400 = 3,600. TEST has 9 × 1,000 = 9,000. That is **16,600 per seed, 49,800 in total.** Prefix-TTT calibration adds about 0.8× on its 4,000 episodes per seed, about +9,600, for **≈ 59,400 episode-equivalents**.
- **Rate.** The official normal free-run (same batching: 8 trajectories × 5 starts) took 8.7 min per 1,000 episodes on this 3060 Ti (`logs`: "mm_Bh_s0 freerun done (8.7 min)"). npz decoding is only 0.044 s per episode on this CPU. The hit-rate Python loop costs about 2 ms per step, or about 0.4 min per 1,000 episodes.
- **RTX 3060 Ti (idle): ≈ 9–10 h** (range 8–11 h). Without B1 fixed, it crashes at the first Tape-Bayes call, after ≈ 3.5 h (≈ 24,600 episode-equivalents).
- **Colab L4: ≈ 8–12 h, not measured.** The workload is small-batch and launch- and host-bound, so the L4's extra tensor throughput helps little, and Colab's slower vCPUs hurt the per-row Python loops. Add time to stage about 1,500 episodes (~5 GB), the train label parts (~750 MB, needed by `load_labels` for the val split), 6 checkpoints and the judge. Because of S1, one disconnect loses the whole run.

## 6. Other things that look wrong or fragile

1. **Scores stay in bf16 in every method** (`:635`, `:638`/`:308`, `:649`, `:652`).
   - For the baseline this does not matter on CUDA (§4).
   - For NormBank, cos/τ is stored in bf16: at τ = 0.05 the scores reach about 20, where bf16 resolves about 0.125, i.e. about 0.006 in cosine. That creates artificial top-k ties broken by index.
   - Proposal: `.float()` on all score tensors.
2. **E-div-real picks are identical across seeds and weight sets.** `gen_seed = 0` is used for every call (`:538`, `:555`). So `E_div_real_E` and `E_div_real_Bh` have the same hit rate and coverage (smoke: 16.6 / 16.6 and 68.3 / 68.3), with zero seed variance in the picks. This is a valid paired control, but its seed SD understates the pick noise.
3. **Fixed Tape-Bayes constants.** `p_off`, `p_reenter`, the local transition weights (0.85/0.10/0.05 vs 0.25/0.50/0.25, `:470–472`), the nonlocal jump radius 5 (`:431`) and τ = 0.10 for the content scores (`:652`) are fixed and not in the grid. This is a design choice, noted for the record.
4. **Tape-Bayes is not covered by the smoke run.** The null-bias path (`:518–520`) and `delta_min = 0` run without error in fp32 only. B1 blocks them under bf16.
5. **Per-row Python loops with `.item()` and `.cpu()` syncs** run every step in the hit rate (`:737–759`), the anatomy (`:673–702`) and the Tape-Bayes quantile (`:500–502`). They are correct, but they are the main reason the GPU will be host-bound.
6. **Pass-mark noise.** See §3: strict `>` with no margin, 5 candidates, 3 seeds.

## Proposed changes (awaiting approval; none made)

1. **B1:** `torch.quantile(vr.float(), ...)` at `:502`. Better, `.float()` on all score tensors (`:308`, `:635`, `:649`).
2. **S1:** write each finished block to disk incrementally, and resume by skipping blocks already done.
3. **S2:** a first stage that runs Bh-real on TEST for s0 and compares it to `mm_Bh_s0.json`, aborting if it is off by more than about 0.05 pp on h1–100 raw or balanced accuracy.
4. Launcher: pass `--judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` and absolute `--runs_root` and `--data_root`. Add manifest-sha asserts for the checkpoints and judge.
5. Fix the docstring smoke command (`:33`, `--n_val` → `--n_tune/--n_verdict`).
6. Decide, as a design question for you, whether the pass mark gets a noise margin and how a single winner is picked if several pass.

---

## Fixes applied (1 Jan 2027, approved by the user; not run on the GPU yet)

### Locked pass mark (fixed before any results; also in the `item1_eval.py` docstring and `PASS_MARK_RULE`)
Measured on VERDICT (400), h51–100, paired by seed (seed s of a method uses the Bh seed-s weights; its pair is Bh_real seed s). A method passes only if all three hold:
- **(a)** its balanced accuracy beats Bh_real in **all 3 seeds**, **and** the mean paired gain is greater than **2 × the SD (ddof = 1)** of the per-seed gains, **and** the mean paired gain is **≥ 0.5 pp** (added after Neon's review, 1 Jan 2027; `PASS_MIN_MEAN_GAIN_PP`);
- **(b)** its hit rate beats Bh_real in **all 3 seeds**;
- **(c)** in **each of the 3 seeds**, its balanced accuracy beats **whichever E-div-real control is higher in that seed**, i.e. max(E_div_real_E, E_div_real_Bh) taken per seed. This is the strict reading, confirmed by the user on 1 Jan 2027; it replaces an earlier draft that picked one control by its mean over seeds.

If several methods pass, the winner is the one with the **largest mean balanced gain** over Bh_real. Every method's results (per-seed gains, mean ± SD, which of a/b/c failed) are reported either way. The rule needs exactly 3 seeds; with fewer, nothing can pass. Code: `evaluate_pass_mark`; output keys `verdicts.methods`, `verdicts.winner`, and `verdicts.stronger_e_div_real_per_seed` (which control was higher in each seed).

### Stage 0 gate
Runs first: Bh-real on the full TEST split (1,000 episodes) for Bh seed 0. It must reproduce **80.847 / 76.024** (raw / balanced, h1–100) within **±0.1 pp**, or the script writes `stage0_gate.json` and exits with code 3 before any tuning. The Stage 0 result is cached and reused as the TEST `Bh_real` seed-0 entry. Also available on its own: `--stage0_only` / `scripts/run_item1_eval.sh --stage0-only`. `--skip_stage0` is for smoke runs only and is stamped in the output.

### Other fixes
| Fix | Where |
|---|---|
| `.float()` on every selection score (baseline, NormBank, Div-MMR, Prefix-TTT calibration and correction, Tape-Bayes scores, anatomy), inside `_select_topk_from_scores` / `_select_div_mmr`, and on the Tape-Bayes `quantile` input (B1) | `item1_eval.py` |
| Resume: each (split, method, config, seed) result is written atomically to `<out_dir>/parts/` as soon as it finishes. A part is reused only if its signature matches, so a rerun skips finished parts (S1). After Neon's review the signature covers: the SHA-256 of `item1_eval.py` and of every module it imports that computes results (`pilot/models.py`, `pilot/latent_match.py`, `pilot/env.py`, `pilot_mm/{models, evaluate, judge, data, dataset, oracle, val_split, geom, raycast}.py`); the checkpoint path and **SHA-256**; the judge path and SHA-256; the episode-list sha; method, params, generator seed and anatomy flag; device, **GPU name**, **torch and CUDA version**; batch size, T0S and horizon. Any change means recompute. | `PartCache`, `_eval_seeds` |
| `--judge` is required (no cwd-relative fallback). Both launchers pass the plateau judge explicitly: `run_item1_eval.sh` (`JUDGE`, absolute `RUNS_ROOT` / `DATA_ROOT`) and `remote_run_plan.sh` (`JUDGE_PATH`, also for its `val_eval` / `test_eval` calls). A judge outside a `judge_plateau/` directory is an **error** (the script exits before loading checkpoints or writing anything) unless `--allow_nonplateau_judge` is passed; the flag is recorded in the output (`judge.nonplateau_allowed`). | `main`, `scripts/` |
| Manifest-sha asserts for all checkpoints and for the judge | `_load_model`, `_load_judge` |
| E-div-real generator seed = 1000 + training seed: fixed, logged in `e_div_real_gen_seeds`, and the same for the E and Bh weights of one seed, so the two controls stay paired | `e_div_gen_seed` |
| Docstring smoke command fixed (`--n_tune/--n_verdict`, `--skip_stage0`, explicit `--judge`). CPU thread count follows `OMP_NUM_THREADS`. | docstring, `main` |
| Tests: new pass mark (all branches and the winner), Stage 0 thresholds, E-div seeds, cache resume and invalidation, Tape-Bayes with bf16 scores | `tests_mm/test_next_steps.py` |

### Verification (CPU only)
- Unit tests pass.
- Smoke run (seed 0, 2/2/2 episodes, fast grid, `--skip_stage0`): exit 0. The same command rerun skipped all 25 parts and recomputed none.
- Stage 0 on a 2-episode TEST list (in-memory truncation): with the real reference it FAILED as expected (exit 3, before any tuning). With the reference set to the 2-episode value it PASSED, and the Stage 0 part was reused by the TEST step. Its TEST numbers equal the smoke run's.
- Tape-Bayes under imitated CUDA bf16 now runs (it crashed before).
- After Neon's fixes: 25/25 tests pass in `tests_mm/test_next_steps.py` + `tests_mm/test_mm_eval_extras.py`. New tests cover the 0.5 pp minimum (consistent +0.4 pp fails; exactly +0.5 pp passes), the signature's code, checkpoint and environment fields, and the non-plateau-judge error. The old smoke parts were all recomputed under the new signature (25 done, 0 skipped), and the rerun skipped all 25.
- Expected GPU time is unchanged (≈ 9–10 h on an idle 3060 Ti), plus about 9 min for Stage 0 up front, which is then reused.
