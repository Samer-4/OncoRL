#!/usr/bin/env bash
# Sequential (toxicity-led) coordinated MATD3 at kappa = 10, seeds 0-4 (research only). Trains ONLY the new arm; the
# comparators are reused unchanged after bit-for-bit verification (results/v2rl/coordinated_k10/verification):
#   A TD3                              results/v2rl/pilot/td3_clean_k10/seed_0..4
#   B MATD3 hard-min, executed critic  results/v2rl/pilot/matd3-hard_min-exec_clean_k10/seed_0..4
# Everything except the agent block is identical to configs/v2rl/pilot.yaml (see configs/v2rl/coordinated_k10.yaml).
set -euo pipefail
export PYTHON="${PYTHON:-.venv/bin/python}"  # the project virtualenv (has oncorl installed)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
CFG=configs/v2rl/coordinated_k10.yaml
LOGS=results/v2rl/coordinated_k10/logs
mkdir -p "$LOGS"
printf '%s\n' 0 1 2 3 4 | xargs -P "${PARALLEL:-5}" -I{} sh -c \
  '"${PYTHON:-.venv/bin/python}" scripts/v2rl_train.py --config '"$CFG"' --seed {} > '"$LOGS"'/train_s{}.log 2>&1'
