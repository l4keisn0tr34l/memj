#!/usr/bin/env bash
# Stage 1: generate both datasets (revisit + control), stats in data/stats.json, example renders in figures/
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pilot.data --out data --workers 14 | tee logs/stage1_data.log
