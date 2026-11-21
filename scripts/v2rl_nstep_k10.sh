#!/usr/bin/env bash
# n-step critic-target study at kappa = 10 (research only). Trains ONLY the two n = 3 arms (seeds 0-4); the n = 1
# baselines are reused unchanged after bit-for-bit verification (results/v2rl/nstep_k10/verification):
#   TD3, n = 1                  results/v2rl/pilot/td3_clean_k10/seed_0..4                    (configs/v2rl/pilot.yaml)
#   coordinated MATD3, n = 1    results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0..4 (configs/v2rl/coordinated_k10.yaml)
# Each n = 3 arm uses its baseline's config file with exactly two overrides: agent.n_step=3 and output_dir.
set -euo pipefail
export PYTHON="${PYTHON:-.venv/bin/python}"  # the project virtualenv (has oncorl installed)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
OUT=results/v2rl/nstep_k10
LOGS=$OUT/logs
mkdir -p "$LOGS"
jobs=()
for s in 0 1 2 3 4; do
  jobs+=("configs/v2rl/pilot.yaml td3 $s")
  jobs+=("configs/v2rl/coordinated_k10.yaml seq $s")
done
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL:-10}" -L 1 sh -c \
  '"$PYTHON" scripts/v2rl_train.py --config "$0" --seed "$2" --set output_dir='"$OUT"' --set agent.n_step=3 \
     --set noise.level=clean > '"$LOGS"'/n3_"$1"_s"$2".log 2>&1'
