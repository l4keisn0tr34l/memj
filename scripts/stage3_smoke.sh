#!/usr/bin/env bash
# Stage 3: brief solo training of every variant on a 500-episode slice, evaluation on 100 test episodes.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:-1500}
run() { .venv/bin/python -m pilot.train --arch "$1" --variant "$2" --setting "$3" --seed 0 --steps "$STEPS" \
          --train_episodes 500 --eval_episodes 100 --val_every 500 --out runs_smoke 2>&1 | tail -1; }
for v in A B C D E F G; do run dec $v revisit; done
run dec A control
for arch in jepa jedi; do for v in A B D E; do run $arch $v revisit; done; done
