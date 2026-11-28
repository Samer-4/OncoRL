#!/usr/bin/env bash
# External literature benchmark (docs/research/external_benchmark_specification.md; report:
# docs/research/external_benchmark_report.md). Research only; simulated patients. Every step is resumable: finished
# runs, shards and tables are skipped.
#
#   scripts/external_benchmark.sh tests            # benchmark gates (tests/test_extbench.py)
#   scripts/external_benchmark.sh smoke            # Stage 1: every arm on 2 dev patients; short RTD3 / FF runs
#   scripts/external_benchmark.sh construct        # MCTS offline tables (grade; tc mu 0.05, 0.2), NTNOC library, nominal plan
#   scripts/external_benchmark.sh tune             # Stage 2: RTD3 configurations C0-C3 x seeds 0,1 x 1000 episodes
#   scripts/external_benchmark.sh screen           # Stage 2: MCTS-T mu and planning budget on dev patients 25-49
#   scripts/external_benchmark.sh stage2-select    # writes results/studies/external_benchmark/stage2/choices.json
#   scripts/external_benchmark.sh train            # Stage 3: RTD3 and FF, seeds 0-4 x 3000 episodes (winner config)
#   scripts/external_benchmark.sh select           # patient-level checkpoint choice for the RTD3 / FF sensitivity arms
#   scripts/external_benchmark.sh validate         # Stage 3: every arm on validation 100-199 (medium, clean; low/high cheap arms)
#   scripts/external_benchmark.sh freeze           # Stage 4: write the held-out pre-registration (hashes) -- once
#   scripts/external_benchmark.sh heldout          # Stage 4: one-shot held-out evaluation in the pre-registered order
#   scripts/external_benchmark.sh analyze          # statistics, tables and figures
#   scripts/external_benchmark.sh manifest         # SHA-256 of the gitignored raw rows, checkpoints and tables
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/external_benchmark
W="${WORKERS:-6}"
X="$PY -m oncorl.v2rl.contrib.extbench"
mkdir -p $OUT/logs
CHEAP="LXn,TD3,frontier,pubfrontier,FIXED100,RTD3,FF,OC_N,OC_NN"
case "${1:-}" in
  tests) $PY -m pytest tests/test_extbench.py ;;
  smoke)
    for a in LXn TD3 frontier OC_N OC_NN ORACLE MCTS_G; do
      $X evaluate --arms $a --set dev --noise medium --n-patients 2 --out $OUT/smoke --workers 2 --over n_sim=50
    done ;;
  construct)
    $X mcts-offline --objective grade > $OUT/logs/mcts_offline_grade.log 2>&1 &
    $X mcts-offline --objective tc --mu 0.05 > $OUT/logs/mcts_offline_tc005.log 2>&1 &
    $X mcts-offline --objective tc --mu 0.2 > $OUT/logs/mcts_offline_tc02.log 2>&1 &
    $X oc-library --workers 4 > $OUT/logs/oc_library.log 2>&1
    wait ;;
  tune)
    tr() { local c=$1 s=$2; shift 2; $X rtd3-train --config configs/extbench/rtd3.yaml --seed "$s" \
             --out $OUT/stage2/rtd3_tune/$c/seed_$s --set episodes=1000 --set "tag=\"$c\"" "$@" \
             > $OUT/logs/tune_${c}_s$s.log 2>&1 & }
    for s in 0 1; do
      tr C0 $s
      tr C1 $s --set actor_lr=0.001 --set critic_lr=0.001
      tr C2 $s --set 'rnn="gru"'
      tr C3 $s --set exploration_noise=0.15
    done
    wait ;;
  screen)
    for mu in 0.05 0.2; do
      $X evaluate --arms MCTS_T --set dev --noise medium --n-patients 25 --out $OUT/stage2/eval --workers $W \
        --over mu=$mu --suffix _mu$mu
    done
    $X evaluate --arms MCTS_G --set dev --noise medium --n-patients 25 --out $OUT/stage2/eval --workers $W
    $X evaluate --arms frontier,LXn --set dev --noise medium --n-patients 25 --out $OUT/stage2/eval --workers $W ;;
  stage2-select) $X stage2-select ;;
  train)
    for s in 0 1 2 3 4; do
      $X rtd3-train --config $OUT/stage2/rtd3_winner.yaml --seed $s --out $OUT/runs/rtd3/seed_$s \
        > $OUT/logs/train_rtd3_s$s.log 2>&1 &
    done
    for s in 0 1 2 3 4; do
      $X rtd3-train --config $OUT/stage2/rtd3_winner.yaml --seed $s --out $OUT/runs/ff/seed_$s \
        --set 'rnn="none"' --set 'tag="ff"' > $OUT/logs/train_ff_s$s.log 2>&1 &
    done
    wait ;;
  select) $X rtd3-select ;;
  validate)
    $X evaluate --arms $CHEAP,ORACLE --set validation --noise medium,clean --out $OUT/eval --workers $W
    $X evaluate --arms LXn,TD3,frontier,RTD3,FF --set validation --noise low,high --out $OUT/eval --workers $W
    $X evaluate --arms MCTS_G,MCTS_T --set validation --noise medium --out $OUT/eval --workers $W ;;
  freeze) $X heldout-register ;;
  heldout)
    $X evaluate --arms LXn,frontier,pubfrontier,FIXED100,TD3,ORACLE --set heldout --noise medium --out $OUT/eval --workers $W
    $X evaluate --arms RTD3,FF --set heldout --noise medium --out $OUT/eval --workers $W
    $X evaluate --arms MCTS_G,MCTS_T --set heldout --noise medium --out $OUT/eval --workers $W
    $X evaluate --arms OC_N,OC_NN --set heldout --noise medium --out $OUT/eval --workers $W
    $X evaluate --arms $CHEAP,ORACLE --set heldout --noise clean --out $OUT/eval --workers $W
    $X evaluate --arms MCTS_G,MCTS_T --set heldout --noise clean --out $OUT/eval --workers $W
    $X evaluate --arms LXn,TD3,frontier,RTD3,FF --set heldout --noise low,high --out $OUT/eval --workers $W ;;
  analyze) $X analyze ;;
  manifest)
    git ls-files --others --ignored --exclude-standard "$OUT" | grep -v '/logs/' | LC_ALL=C sort \
      | xargs shasum -a 256 > $OUT/ARTIFACTS.sha256
    echo "$(wc -l < $OUT/ARTIFACTS.sha256) artifacts listed in $OUT/ARTIFACTS.sha256" ;;
  *) sed -n 2,20p "$0" >&2; exit 2 ;;
esac
