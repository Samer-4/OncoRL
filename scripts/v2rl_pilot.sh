#!/usr/bin/env bash
# Bounded pilot: TD3 vs hard-min MATD3 x {clean, medium} training noise x seeds {0, 1}, run in parallel.
# Research only. Then: python scripts/v2rl_evaluate.py --config configs/v2rl/pilot.yaml --runs results/v2rl/pilot/*/seed_*
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
CFG=configs/v2rl/pilot.yaml
LOGS=results/v2rl/pilot/logs
mkdir -p "$LOGS"
pids=()
for agent in "agent.type=td3" "agent.type=matd3"; do
  for noise in clean medium; do
    for seed in 0 1; do
      tag="$(echo "$agent" | cut -d= -f2)_${noise}_s${seed}"
      python scripts/v2rl_train.py --config "$CFG" --seed "$seed" --set "$agent" --set agent.combiner=hard_min \
        --set noise.level="$noise" > "$LOGS/$tag.log" 2>&1 &
      pids+=($!)
    done
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
