#!/usr/bin/env bash
# kappa = 10 five-seed comparison (clean training noise), 8 runs in parallel. Seeds already present from the pilot
# (TD3 0-1, hard-min 0-1, gap 0) are reused: the current code reproduces them bit-for-bit (checked).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
CFG=configs/v2rl/pilot.yaml
LOGS=results/v2rl/pilot/logs
mkdir -p "$LOGS"
jobs=()
for s in 2 3 4; do jobs+=("td3 hard_min raw_and_min $s"); jobs+=("matd3 hard_min raw_and_min $s"); done
for s in 1 2 3 4; do jobs+=("matd3 hard_min_gap raw_and_min $s"); done
for s in 0 1 2 3 4; do jobs+=("matd3 hard_min executed $s"); jobs+=("matd3 hard_min_gap executed $s"); done
printf '%s\n' "${jobs[@]}" | xargs -P 8 -L 1 sh -c \
  'python scripts/v2rl_train.py --config '"$CFG"' --seed "$3" --set agent.type="$0" --set agent.combiner="$1" \
     --set agent.critic_input="$2" --set noise.level=clean > '"$LOGS"'/k10_"$0"_"$1"_"$2"_s"$3".log 2>&1'
