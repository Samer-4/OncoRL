#!/usr/bin/env bash
# Post-training evaluation of the structured-critic runs (research only; simulated patients).
#   1. evaluate A2 / C2 (best.pt and last.pt; validation 25-99 and 100-199; clean and medium), established protocol
#   2. merge with the saved evaluation of A1, C1 and the rules (results/v2rl/bounded_k10/eval, read only)
#   3. report: arms, contrasts (both intervals), interaction, every seed, training health, simulator cost
#   4. critic decision quality after online learning (new cohort 9)
# Every completed seed is evaluated; a missing seed is reported, never replaced.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/v2rl/structured_critic/online
stamp() { echo "[$(date +%T)] $*"; }
RUNS=""
for d in td3s_clean_k10 matd3_seqs-adj20_clean_k10; do
  for s in 0 1 2 3 4; do
    if [ -f "$OUT/$d/seed_$s/best.pt" ] && [ -f "$OUT/$d/seed_$s/train_summary.json" ]; then RUNS="$RUNS $OUT/$d/seed_$s";
    else echo "MISSING (reported, not replaced): $d seed $s"; fi
  done
done
stamp "evaluating:$RUNS"
$PY scripts/v2rl_coordinated.py evaluate --part agents --workers 8 --out $OUT/eval_parts/structured --runs $RUNS
$PY scripts/v2rl_coordinated.py merge --parts results/v2rl/bounded_k10/eval $OUT/eval_parts/structured --out $OUT/eval
stamp "evaluation merged"
$PY scripts/v2rl_structured_report.py --eval $OUT/eval --out $OUT/report
stamp "report written"
$PY scripts/v2rl_structured_posttrain.py --out $OUT/posttrain
stamp "post-training critic diagnostic done"
