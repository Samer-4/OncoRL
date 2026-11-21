#!/usr/bin/env bash
# Structured dose-effect critic: online runs (research only; simulated patients).
#   bash scripts/v2rl_structured_online.sh canary   # seed-0 canaries, 1,000 episodes, TD3 and MATD3 in parallel
#   bash scripts/v2rl_structured_online.sh full     # ONLY after canary-evaluate passed: 5 seeds x 2 learners
# Every seed is reported whatever its outcome; failed seeds are never replaced. Math libraries: 1 thread/process.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/v2rl/structured_critic/online
mkdir -p "$OUT/logs"
case "${1:-}" in
  canary)
    [ -f "$OUT/canary_preregistration.json" ] || { echo "HALT: canary not registered"; exit 1; }
    rm -f "$OUT/logs/canary_failures.log"
    printf '%s\n' "td3 td3s_clean_k10" "matd3 matd3_seqs-adj20_clean_k10" | xargs -P 2 -L 1 sh -c \
      "\"$PY\" scripts/v2rl_train.py --config configs/v2rl/structured_\$0_canary.yaml --seed 0 --run-name \$1 \
       > $OUT/logs/canary_\$0.log 2>&1 || echo \"canary \$0 FAILED\" >> $OUT/logs/canary_failures.log"
    if [ -s "$OUT/logs/canary_failures.log" ]; then cat "$OUT/logs/canary_failures.log"; exit 1; fi
    echo "canaries complete" ;;
  full)
    "$PY" - <<'EOF'
import json, sys
r = json.load(open("results/v2rl/structured_critic/online/canary_result.json"))
sys.exit(0 if r["passed"] else "HALT: the canary did not pass")
EOF
    rm -f "$OUT/logs/train_failures.log"
    for s in 0 1 2 3 4; do echo "td3 td3s_clean_k10 $s"; echo "matd3 matd3_seqs-adj20_clean_k10 $s"; done | \
      xargs -P "${PARALLEL:-10}" -L 1 sh -c \
      "\"$PY\" scripts/v2rl_train.py --config configs/v2rl/structured_\$0_k10.yaml --seed \$2 --run-name \$1 \
       > $OUT/logs/train_\$0_s\$2.log 2>&1 || echo \"\$0 seed \$2 FAILED\" >> $OUT/logs/train_failures.log"
    if [ -s "$OUT/logs/train_failures.log" ]; then echo "TRAINING FAILURES (reported, not replaced):"; cat "$OUT/logs/train_failures.log"; fi
    echo "full runs complete" ;;
  *) echo "usage: $0 canary|full"; exit 2 ;;
esac
