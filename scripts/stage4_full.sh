#!/usr/bin/env bash
# Stage 4: full runs. Original study (7 variants x 3 seeds x 2 settings), then the JEPA-style and JEDI-like
# extension (A,B,D,E x 3 seeds, revisit). Re-running skips finished runs and resumes interrupted ones.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:?set STEPS (fixed in Stage 3, see REPORT.md)}
PAR=${PAR:-3}
.venv/bin/python -m pilot.runqueue --study original --steps "$STEPS" --parallel "$PAR" 2>&1 | tee -a logs/stage4_original.log
.venv/bin/python -m pilot.runqueue --study extension --steps "$STEPS" --parallel "$PAR" 2>&1 | tee -a logs/stage4_extension.log
