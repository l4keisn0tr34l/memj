#!/usr/bin/env bash
# Stage 5: aggregate results, tables and plots (figures/), numbers for REPORT.md (results/summary.md)
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pilot.baselines --data data --out runs_baselines
.venv/bin/python -m pilot.report --runs runs --out results
.venv/bin/python -m pilot.convergence --runs runs --out results --figs figures/val_curves
