#!/usr/bin/env bash
# History-aware study at kappa = 10 (research only). Trains ONLY the two new arms; the original arms are reused
# unchanged from results/v2rl/pilot (td3_clean_k10, matd3-hard_min_clean_k10, seeds 0-4):
#   B  history-aware TD3                 agent.observation=history_v1, type td3
#   D  history-aware MATD3 (hard-min)    agent.observation=history_v1, type matd3, combiner hard_min, critic raw_and_min
# Everything else (simulator, reward, constraint kappa = 10, Lagrangian schedule, hyperparameters, 3000 episodes,
# clean training noise, selection patients 0-24) is identical to configs/v2rl/pilot.yaml, as used by the originals.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
CFG=configs/v2rl/pilot.yaml
OUT=results/v2rl/history_k10
LOGS=$OUT/logs
mkdir -p "$LOGS"
jobs=()
for s in 0 1 2 3 4; do jobs+=("td3 $s"); jobs+=("matd3 $s"); done
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL:-10}" -L 1 sh -c \
  'python scripts/v2rl_train.py --config '"$CFG"' --seed "$1" --set output_dir='"$OUT"' --set agent.type="$0" \
     --set agent.combiner=hard_min --set agent.critic_input=raw_and_min --set agent.observation=history_v1 \
     --set noise.level=clean > '"$LOGS"'/hist_"$0"_s"$1".log 2>&1'
