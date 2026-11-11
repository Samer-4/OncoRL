#!/usr/bin/env bash
# Reproduce every result under results/ahn_setting*/ from scratch (CPU only).
# Measured on an 8-core Apple M1 laptop: 18-29 min of training per setting with 5 seeds in parallel
# (about 2 h 15 min for all five settings including evaluation).
#
#   bash scripts/reproduce_all.sh                    # all five settings
#   SETTINGS="1 3" JOBS=3 bash scripts/reproduce_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
JOBS=${JOBS:-5}
SETTINGS=${SETTINGS:-"1 2 3 4 5"}
mkdir -p results/logs

$PY scripts/check_env.py > results/logs/check_env.log
for s in $SETTINGS; do
  $PY scripts/run_baselines.py --config "configs/ahn_setting${s}.yaml" 2>&1 | tee "results/logs/baselines_setting${s}.log"
done
for s in $SETTINGS; do
  $PY scripts/train_td3.py --config "configs/ahn_setting${s}.yaml" --jobs "$JOBS" 2>&1 | tee "results/logs/train_setting${s}.log"
  $PY scripts/evaluate.py --config "configs/ahn_setting${s}.yaml" 2>&1 | tee "results/logs/evaluate_setting${s}.log"
done
