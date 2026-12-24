# Retrieval pilot: does selective retrieval of past latents help long-horizon world-model prediction?

Everything lives in this folder. The design, decisions and results are in `REPORT.md`, and the original brief is `claude_code_prompt_retrieval_pilot.md`.

## Setup (once)
```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install numpy matplotlib pytest pyyaml tqdm
```

## One command per stage
| stage | command | output |
|---|---|---|
| 1 data | `scripts/stage1_data.sh` | `data/*.npz`, `data/stats.json`, `figures/example_*.png` |
| 2 tests | `scripts/stage2_tests.sh` | `logs/stage2_tests.log` |
| 3 smoke test | `STEPS=1000 scripts/stage3_smoke.sh` | `runs_smoke/`, `logs/stage3_smoke.log` |
| 4 full runs | `STEPS=<budget> PAR=4 scripts/stage4_full.sh` | `runs/<arch>_<setting>_<variant>_s<seed>/result.json` |
| 5 report | `scripts/stage5_report.sh` | `results/summary.md`, `results/summary.json`, `figures/acc_*.png` |

Stage 4 can be rerun at any time. Finished runs are skipped, and interrupted runs resume from `ckpt_latest.pt`.
To run a single job: `.venv/bin/python -m pilot.train --arch dec --variant B --setting revisit --seed 0 --steps <budget>`.

## Code map
- `pilot/conventions.py`: the window and memory index convention shared by everything.
- `pilot/env.py`: the grid world, the scripted policy (never attempts a blocked move), cell categories, oracle sets and control-setting redraws.
- `pilot/data.py`: dataset generation, statistics and renders.
- `pilot/models.py`: encoder, decoder/probe, predictors A–G, JEPA head and JEDI-like denoiser.
- `pilot/train.py`: the shared training recipe (`RECIPE`), probe training, and evaluation called at the end of each run.
- `pilot/evaluate.py`: free-running and teacher-forced evaluation, per-category accuracy and retrieval diagnostics.
- `pilot/runqueue.py`: runs a set of jobs, N at a time.
- `pilot/report.py`: aggregates results into tables and plots.
- `tests/`: environment tests (labels, oracle, control redraws, no blocked moves) and model tests (shapes, future leakage, window strictness, retrieval masks, scorer gradients, free-running isolation, incremental-rollout equivalence).
