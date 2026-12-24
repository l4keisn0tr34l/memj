#!/usr/bin/env bash
# Stage 2: unit tests (shapes, future leakage, window strictness, retrieval masks, control redraws, no blocked moves)
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pytest -v tests/ 2>&1 | tee logs/stage2_tests.log
