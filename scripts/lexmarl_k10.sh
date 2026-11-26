#!/usr/bin/env bash
# Lexicographic multi-agent study at kappa = 10 (docs/lexmarl_specification.md). Research only; simulated patients.
#
#   scripts/lexmarl_k10.sh train           # 6 arms x 5 seeds (resumes interrupted runs; skips finished ones)
#   scripts/lexmarl_k10.sh select          # historical and patient-level checkpoint selection for every arm
#   scripts/lexmarl_k10.sh evaluate        # validation 25-99 / 100-199, clean / medium; primary, last, secondary rule
#   scripts/lexmarl_k10.sh counterfactual  # specialist replacements for MA, MAn and SDC
#   scripts/lexmarl_k10.sh probe           # critic dose-direction probe (validation 100-149, clean)
#   scripts/lexmarl_k10.sh report          # statistics, diagnostics, figures, trajectories
#   scripts/lexmarl_k10.sh manifest        # SHA-256 of the gitignored study artifacts
#
# PARALLEL (default 7) training processes; WORKERS (default 7) evaluation processes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/lexmarl_k10
CLI="$PY -m oncorl.v2rl.contrib.lexmarl"
PARALLEL="${PARALLEL:-7}"
WORKERS="${WORKERS:-7}"
ARMS="lmatd3_clean lmatd3_noise sdc_clean lex_clean lex_noise td3_k4"
SEEDS="0 1 2 3 4"
stamp() { echo "[$(date +%T)] $*"; }

train_one() {  # arm seed
  local arm=$1 seed=$2
  local runs=$OUT/runs/${arm}_k10
  [ "$arm" = td3_k4 ] && runs=$OUT/runs/td3_k4
  local dir=$runs/seed_$seed
  mkdir -p $OUT/logs
  if [ -f "$dir/train_summary.json" ]; then echo "done: $arm seed $seed"; return 0; fi
  if [ "$arm" = td3_k4 ]; then
    $CLI train-k4 --seed "$seed" --out "$runs" >> $OUT/logs/train_${arm}_s${seed}.log 2>&1
  else
    local resume=""
    [ -f "$dir/trainer_state.json" ] && resume="--resume"
    $CLI train --config configs/lexmarl/${arm}_k10.yaml --seed "$seed" --out "$runs" $resume \
      >> $OUT/logs/train_${arm}_s${seed}.log 2>&1
  fi
}
export -f train_one
export OUT CLI

case "${1:-}" in
  train)
    stamp "training: arms [$ARMS] x seeds [$SEEDS], $PARALLEL in parallel"
    for s in $SEEDS; do for a in $ARMS; do echo "$a $s"; done; done | xargs -P "$PARALLEL" -n 2 bash -c 'train_one "$0" "$1"'
    stamp "training finished"
    ;;
  select)
    for a in lmatd3_clean sdc_clean lex_clean; do $CLI select --runs $OUT/runs/${a}_k10 --kind lexmarl --workers "$WORKERS"; done
    for a in lmatd3_noise lex_noise; do
      $CLI select --runs $OUT/runs/${a}_k10 --kind lexmarl --train-noise mixture --workers "$WORKERS"
    done
    $CLI select --runs $OUT/runs/td3_k4 --kind k4 --workers "$WORKERS"
    for a in lex pcc sep shield; do  # patient-level rule on the historical ANC-first logs (no retraining)
      $CLI select --runs results/studies/anc_first_k10/runs/${a}_k10 --kind anc_first_log --workers "$WORKERS"
    done
    ;;
  evaluate)
    mkdir -p $OUT/logs
    for a in lmatd3_clean lmatd3_noise sdc_clean; do
      [ -f $OUT/eval_parts/${a}/episodes.csv ] || $CLI evaluate --kind lexmarl --runs $OUT/runs/${a}_k10 \
        --group ${a}_k10 --workers "$WORKERS" --out $OUT/eval_parts/${a} >> $OUT/logs/eval_${a}.log 2>&1
    done
    for a in lex_clean lex_noise; do
      [ -f $OUT/eval_parts/${a}/episodes.csv ] || $CLI evaluate --kind anc_first --runs $OUT/runs/${a}_k10 \
        --group ${a}_k10 --workers "$WORKERS" --out $OUT/eval_parts/${a} >> $OUT/logs/eval_${a}.log 2>&1
    done
    [ -f $OUT/eval_parts/td3_k4/episodes.csv ] || $CLI evaluate --kind historical --runs $OUT/runs/td3_k4 \
      --group td3_k4 --primary historical --hist-sources report confirm --workers "$WORKERS" \
      --out $OUT/eval_parts/td3_k4 >> $OUT/logs/eval_td3_k4.log 2>&1
    ;;
  counterfactual)
    for a in lmatd3_clean lmatd3_noise; do
      [ -f $OUT/counterfactual/${a}/episodes.csv ] || $CLI counterfactual --runs $OUT/runs/${a}_k10 --group ${a}_k10 \
        --arm lmatd3 --workers "$WORKERS" --out $OUT/counterfactual/${a} >> $OUT/logs/cf_${a}.log 2>&1
    done
    [ -f $OUT/counterfactual/sdc_clean/episodes.csv ] || $CLI counterfactual --runs $OUT/runs/sdc_clean_k10 \
      --group sdc_clean_k10 --arm sdc --workers "$WORKERS" --out $OUT/counterfactual/sdc_clean \
      >> $OUT/logs/cf_sdc_clean.log 2>&1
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
    echo "usage: $0 train|select|evaluate|counterfactual|probe|report|manifest" >&2; exit 2;;
esac
