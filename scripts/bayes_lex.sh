#!/usr/bin/env bash
# Bayesian-informed lexicographic TD3 study (docs/research/bayes_lex_specification.md; report:
# docs/research/bayes_lex_report.md). Research only; simulated patients. Every step is resumable: finished runs,
# shards and tables are skipped.
#
#   scripts/bayes_lex.sh tests        # study gates (tests/test_bayeslex.py)
#   scripts/bayes_lex.sh smoke        # 40-episode correctness smoke of both Bayesian arms (not evidence)
#   scripts/bayes_lex.sh train        # full scale: BLX, BTD3, TD3n x seeds 0-4 x 3000 episodes (job queue)
#   scripts/bayes_lex.sh select       # checkpoint choices (native rule per learner family; sensitivity rule)
#   scripts/bayes_lex.sh frontier     # dense rule frontier: tuning on training patients, coverage on validation
#   scripts/bayes_lex.sh dev          # development evaluation (validation patients 25-99)
#   scripts/bayes_lex.sh validate     # validation analysis (validation patients 100-199)
#   scripts/bayes_lex.sh freeze       # test pre-registration (hashes) -- once
#   scripts/bayes_lex.sh test         # one-shot test evaluation in the pre-registered order
#   scripts/bayes_lex.sh analyze      # statistics, tables and figures
#   scripts/bayes_lex.sh manifest     # SHA-256 of the gitignored raw rows and checkpoints
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
OUT=results/studies/bayes_lex
W="${WORKERS:-6}"
X="$PY -m oncorl.v2rl.contrib.bayeslex"
mkdir -p $OUT/logs
case "${1:-}" in
  tests) $PY -m pytest tests/test_bayeslex.py ;;
  train)
    jobs=""
    for s in 0 1 2 3 4; do jobs="$jobs blx:$s btd3:$s"; done
    for s in 0 1 2 3 4; do jobs="$jobs td3n:$s"; done
    for j in $jobs; do
      a=${j%%:*}; s=${j##*:}
      if [ -f "$OUT/runs/$a/seed_$s/train_summary.json" ]; then continue; fi
      echo "$a $s"
    done | xargs -P "$W" -L 1 sh -c \
      "$X train --config configs/bayeslex/\$0.yaml --seed \$1 --resume >> $OUT/logs/train_\$0_s\$1.log 2>&1"
    ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
