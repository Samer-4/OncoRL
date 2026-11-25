#!/usr/bin/env bash
# ANC-first study at kappa = 10 (docs/anc_first_k10_specification.md). Research only; simulated patients.
#
#   scripts/anc_first_k10.sh train      # 4 arms x 5 seeds (resumes interrupted runs; skips finished ones)
#   scripts/anc_first_k10.sh dselect    # arm D: pre-registered delta_up selection on train patients 0-99
#   scripts/anc_first_k10.sh evaluate   # every arm, validation 25-99 / 100-199, clean / medium, best (+ last on 100-199)
#   scripts/anc_first_k10.sh probe      # critic dose-direction probe (validation 100-149, clean)
#   scripts/anc_first_k10.sh report     # statistics, diagnostics, figures, trajectories
#   scripts/anc_first_k10.sh manifest   # SHA-256 of the gitignored study artifacts
#
# PARALLEL (default 6) training processes; WORKERS (default 7) evaluation processes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/anc_first_k10
CLI="$PY -m oncorl.v2rl.contrib.anc_first"
PARALLEL="${PARALLEL:-6}"
WORKERS="${WORKERS:-7}"
ARMS="lex pcc sep shield"
SEEDS="0 1 2 3 4"
stamp() { echo "[$(date +%T)] $*"; }

train_one() {  # arm seed
  local arm=$1 seed=$2 dir=$OUT/runs/${1}_k10/seed_$2
  mkdir -p $OUT/logs
  if [ -f "$dir/train_summary.json" ]; then echo "done: $arm seed $seed"; return 0; fi
  local resume=""
  [ -f "$dir/trainer_state.json" ] && resume="--resume"
  $CLI train --config configs/anc_first/${arm}_k10.yaml --seed "$seed" --out $OUT/runs/${arm}_k10 $resume \
    >> $OUT/logs/train_${arm}_s${seed}.log 2>&1
}
export -f train_one
export OUT CLI

case "${1:-}" in
  train)
    stamp "training: arms [$ARMS] x seeds [$SEEDS], $PARALLEL in parallel"
    for s in $SEEDS; do for a in $ARMS; do echo "$a $s"; done; done | xargs -P "$PARALLEL" -n 2 bash -c 'train_one "$0" "$1"'
    stamp "training finished"
    ;;
  dselect)
    $CLI select-delta --workers "$WORKERS" --out $OUT/arm_d_selection
    ;;
  evaluate)
    D=$($PY -c "import json;print(json.load(open('$OUT/arm_d_selection/selected_delta.json'))['selected_delta_up_mg'])")
    for a in $ARMS; do
      [ -f $OUT/eval_parts/${a}_k10/episodes.csv ] || $CLI evaluate --kind anc_first --runs $OUT/runs/${a}_k10 \
        --group ${a}_k10 --workers "$WORKERS" --out $OUT/eval_parts/${a}_k10
    done
    [ -f $OUT/eval_parts/td3_stable_k10/episodes.csv ] || $CLI evaluate --kind rate_limited \
      --runs results/v2rl/pilot/td3_clean_k10 --group td3_stable_k10 --delta "$D" --workers "$WORKERS" \
      --out $OUT/eval_parts/td3_stable_k10
    # secondary diagnostic: the same limit on structured TD3 and coordinated MATD3
    [ -f $OUT/eval_parts/td3s_stable_k10/episodes.csv ] || $CLI evaluate --kind rate_limited \
      --runs results/v2rl/structured_critic/online/td3s_clean_k10 --group td3s_stable_k10 --delta "$D" \
      --sources report --workers "$WORKERS" --out $OUT/eval_parts/td3s_stable_k10
    [ -f $OUT/eval_parts/matd3_seq_stable_k10/episodes.csv ] || $CLI evaluate --kind rate_limited \
      --runs results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10 --group matd3_seq_stable_k10 --delta "$D" \
      --sources report --workers "$WORKERS" --out $OUT/eval_parts/matd3_seq_stable_k10
    ;;
  probe)
    $CLI probe --workers "$WORKERS" --out $OUT/probe
    ;;
  report)
    $CLI report --out $OUT/report
    ;;
  manifest)  # SHA-256 of every gitignored study artifact (checkpoints, buffers, raw logs and evaluation rows)
    git ls-files --others --ignored --exclude-standard "$OUT" | grep -v '/logs/' | LC_ALL=C sort \
      | xargs shasum -a 256 > $OUT/ARTIFACTS.sha256
    stamp "$(wc -l < $OUT/ARTIFACTS.sha256) artifacts listed in $OUT/ARTIFACTS.sha256"
    ;;
  *)
    echo "usage: $0 train|dselect|evaluate|probe|report|manifest" >&2; exit 2;;
esac
