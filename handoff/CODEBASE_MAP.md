# Codebase map

*Snapshot as of 26 Dec 2026, about 10:45 IST. This document stands alone: the incoming assistant may have neither the machine nor the repository.*

## Where it lives
- **Working copy:** `attjep/` in the user's home directory on their PC (Windows + WSL2 Ubuntu 24.04).
- **Mirror:** a private GitHub repository owned by the user. The repository contains code, reports and small results. It does **not** contain data, checkpoints or most run folders.
- **Size:**
  - about 5,400 lines of Python in `pilot/` and `pilot_mm/`, plus scripts and tests;
  - data and runs: about 92 GB, almost all of it Memory Maze trajectories in `data_mm/`.

## Environment
- **Hardware:** RTX 3060 Ti 8 GB (PyTorch sees about 7.1 GB free with nothing running), 16 CPUs, 15.9 GB RAM.
- **Disk:**
  - C: NVMe, 41 GB free. User rule: stop and ask below 25 GB.
  - The WSL disk lives on C:.
  - D: holds the Memory Maze zips.
- **Main environment `.venv`:** Python 3.12.3, torch 2.11.0+cu128 (CUDA 12.8), numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0. NVIDIA driver 621.01. No torch.compile (nvcc unavailable). Setup commands are in `README.md`.
- **`.venv_mm`:** memory-maze 1.0.3, dm_control 1.0.54, mujoco 4.2.0, labmaze 1.0.6, gym 0.26.2. Used only for rendering and ray-caster validation (MUJOCO_GL=egl works).

## Top-level documents

| file | content |
|---|---|
| `claude_code_prompt_retrieval_pilot.md` | The original brief: hard rules, stages 0–5, variants A–G, metrics. **Read it first.** |
| `stage0_handoff.md` | Laptop-to-PC handoff; Stage 0 design defaults |
| `STAGE0_PC_REPORT.md` | Preflight report on the PC |
| `REPORT.md` | **Authoritative technical record**: every approved change, all results (Parts 1–4), Claude's pending choices |
| `PLAIN_SUMMARY.md` | Plain-language summary for the user and Arsh (last updated 25 Dec; Memory Maze results not yet in it) |
| `DATASET.md` | Grid world dataset description |
| `MEMORY_MAZE_PLAN.md` | Memory Maze benchmark facts (paper numbers, protocol) and the user's decisions, rounds 1–6 |
| `FOLLOWUP_PROPOSAL.md`, `GRID_*_PROPOSAL.md`, `JEPA_JEDI_RERUN_PROPOSAL.md` | Proposals with costs. Each one's status is in `REPORT.md` and `handoff/RESEARCH_LEDGER.md` (the JEPA/JEDI rerun was not run) |
| `reports/` | Copy of the reports and result tables for easy reading (refreshed by `scripts/refresh_reports.sh`) |
| `handoff/` | This handoff |

## Grid study: `pilot/`

| module | role |
|---|---|
| `conventions.py` | Single source of truth for the window / memory index convention: candidates j ≤ t − W for target t + 1 |
| `env.py` | Grid world: map generation, scripted policy (never blocked), egocentric view, cell categories, oracle sets (greedy cover), control redraws |
| `data.py` | Stage 1 data generation, statistics, renders. Long-history data (`data_long/`) from the same code with a 41×41 map and a 1,000-step prefix |
| `models.py` | Encoder / decoder; `TokenEmbed` (z + action + pose); `WindowPredictor` (A, B, B-content, D, E, F with `select()`: candidate mask, scorer, top-k, log-weight bias, Bh soft phase, `real_upto` restriction); `FullPredictor` (C, with incremental rollouts); `GRUPredictor` (G); `Denoiser` + DDIM (JEDI-like); `WorldModel` (dec / jepa / jedi; EMA; optional latent-matching head) |
| `latent_match.py` | Latent-matching LayerNorm and loss, shared with Memory Maze |
| `train.py` | Identical recipe (`RECIPE`), the Bh schedule `bh_k`, the Bs ranking loss, the Bu utility loss, checkpoint and resume (RNG states saved), JEPA/JEDI probe training, evaluation at the end of each run |
| `evaluate.py` | Free-running and teacher-forced evaluation; per-category, per-horizon accuracy; retrieval diagnostics (real share, precision, recall, useful rate, joint coverage, redundancy); real-only mode |
| `runqueue.py` | Runs N jobs at a time; skips finished ones; honours `logs/PAUSE_GRID` |
| `report.py`, `convergence.py`, `baselines.py` | Stage 5 tables and plots, convergence check, trivial baselines |
| `diag_*.py`, `scorer_probe.py`, `lm_sweep.py` | Evaluation-only diagnostics, the frozen scorer study, and the grid λ-sweep decision |

**Variant codes in run names:**
- `dec_{revisit,control}_{A..G}_s{0,1,2}` in `runs/`;
- `jepa_revisit_*` and `jedi_revisit_*` in `runs/`;
- `Bc` (B-content), `Bs`, `Bh`, `Bu` in `runs_followup/`;
- the latent-matching rerun in `runs_lm/`;
- the latent-matching sweep in `runs_lm_sweep/`.

**Files in each run folder:**
- `ckpt_init.pt`, `ckpt_final.pt`;
- `result.json`: free-running and teacher-forced bins, exact horizons, counts, and `meta` (recipe, seed, parameter counts, encoder change, timing, VRAM);
- `train_log.jsonl`;
- extra evaluations: `result_freal.json`, `result_cov.json`, `result_real.json`, `result_ereal_cov.json`.

## Memory Maze: `pilot_mm/`

| module | role |
|---|---|
| `data.py` | Extracts official zips into per-trajectory files; converts actions; computes ray-cast visibility labels |
| `raycast.py` | 2-D DDA ray-caster (80° FOV, 161 rays, floor-in-view rule, ≥ 3 rays per tile, own tile excluded) |
| `oracle.py`, `precompute.py` | Categories and oracle sets D (training / filtered: greedy cover of memory tiles; free-run: real steps before t0 only); precomputed to `data_mm/9x9/oracle_{train,eval}.npz` |
| `dataset.py` | **Frozen manifest** `data_mm/9x9/manifest.json` (11,100 training / 500 validation / 1,000 evaluation; sha256 stored in every checkpoint; resume refuses a different list); per-step seeded batch sampler; seen / unseen-layout groups |
| `models.py` | DreamerV2-style encoder (0.95M, LayerNorm without affine) and decoder (3.82M); continuous pose features; wraps the grid predictors with 25 age buckets |
| `train.py` | Recipe (batch 8 trajectories, 128 teacher-forced targets, 16 × 4-step rollouts, 50k steps); latent matching; Bh adaptive exact chunking (`loss_backward_exact`, `bh_chunks`, `bh_chunk_floor.json`); resumable; logs z std and effective rank |
| `bh_chunks.py` | Measures the Bh step at various kept-candidate counts and chunk counts; writes `results/mm_bh_chunks.json` (runs automatically at the start of Bh seed 0 if missing) |
| `judge.py`, `judge_compare.py` | Shared pixel-space judge (1.53M), frame pools, plateau training, selection between the 20k and plateau judges → `runs_mm/judge_selected.json` |
| `evaluate.py` | Free-run evaluation (t0 = 500..900, 100 steps; horizon and seen-age bins; image MSE; cosine of ẑ vs z; real-only mode for E, Bc, Bh) and one-step evaluation (in-window / memory / novel tiles; judge on frames decoded from ẑ vs from real z) |
| `test_eval.py` | Test-split evaluation of a finished run (all / seen-layout / unseen-layout) → `results/mm_test/<run>.json` |
| `lm_sweep.py` | λ-sweep table and launch rule |
| `timing.py` | Timing test |
| `queue.py` | Main-run queue with a `--post` hook (runs `test_eval` after each run; one retry; writes a `post_done` marker) |

**Run folders:**
- `runs_mm/mm_<variant>_s<seed>/` holds `ckpt_*.pt`, `meta.json`, `train_log.jsonl`, `train_done.json`, `post_done`;
- `runs_mm/judge*`: the judges;
- `runs_mm_sweep/lam*`: the λ sweep.

## Scripts (`scripts/`)

**Stage drivers (grid):** `stage1_data.sh` … `stage5_report.sh`, `autopilot.sh`.

**Chains (each documents its own order at the top):**
- `followup_chain*.sh`, `lm_sweep_chain.sh`, `lm_main_launch.sh` (grid);
- `mm_timing_chain.sh`, `mm_chain.sh`, **`mm_chain2.sh`** (currently controls Memory Maze, and removes `logs/PAUSE_GRID` when it ends);
- `mm_full_data.sh` (data download and extraction; **failed on part 7**).

**Tables:**
- `lm_sweep_table.py`, `mm_lm_sweep_table.py`, **`mm_test_table.py`** (builds `results/mm_test_table.md` from `results/mm_test/*.json`);
- `bcontent_report.py`, `retrieval_report.py`;
- `refresh_reports.sh` (copies everything into `reports/`).

**One-off measurements:** `bench_long_history.py`, `time_fixes.py`, `util_scale.py`, `mm_validate_raycast.py`, `mm_category_shares.py`.

## Tests
- `tests/`: grid environment and model tests. 89 passed on the final grid code (`logs/stage2_tests_final.log`). Includes `test_mm_data.py` and `test_mm_raycast.py` for Memory Maze data and ray-caster.
- `tests_mm/test_mm_models.py`: 52 pass. Run it **separately** from `tests/`, because each suite fixes the number of age buckets for its process.
- Main things checked:
  - no future leakage (teacher-forced, every variant and architecture);
  - free-running predictions unchanged when post-prefix observations are replaced;
  - strict window;
  - retrieval candidate masks;
  - oracle uses past steps only;
  - incremental rollouts equal full recompute;
  - exact chunked loss and gradients equal the plain loss;
  - real-only memory restriction;
  - manifest frozen;
  - judge plateau rule;
  - Bh chunk rule;
  - joint coverage and redundancy match brute force.

## Data

| path | content |
|---|---|
| `data/` (46 MB) | Grid revisit and control `.npz` (obs, act, pose, categories, oracle indices) |
| `data_long/` (86 MB) | Long-history grid data |
| `data_mm/9x9/` (about 88 GB) | `train/` (22,897 extracted trajectories, of which the manifest uses 11,100 for training and 500 for validation); `eval/` (1,000); labels; oracle sets; judge frame pools; layout groups |

## Logs and timestamps
`logs/` holds per-run logs and the chain and queue logs. The queue logs (`mm_main_queue.log`, `lm_main_queue.log`, `mm_full_data.log`) use **UTC**; the chain logs (`mm_chain.log`, `lm_main.log`) use **IST**. Always report times in IST.

## How the code maps to the design
- **Brief variants A–G:** `build_predictor` in `pilot/models.py` (grid) and `pilot_mm/models.py` (Memory Maze, same classes).
- **"Free-running memory = real prefix + own predicted latents, origin logged":** `pilot/evaluate.py` and `pilot_mm/evaluate.py`, checked by the free-running isolation tests.
- **"Identical recipe for all":** a single `RECIPE` dict per study, recorded in every result's `meta`.
- **"Encoder never frozen":** encoder parameters have `requires_grad=True` in every run, and the relative weight change is recorded per run.
- **Known deviations** from the brief: see `RESEARCH_HANDOFF.md` §5 and `REPORT.md` "Answers to the five questions".
