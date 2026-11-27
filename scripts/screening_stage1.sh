#!/usr/bin/env bash
# Isolated architecture screening, Stage 1 (docs/screening_specification.md). Research only; simulated patients.
#
#   scripts/screening_stage1.sh gates      # correctness, isolation and leakage tests (Stage 0)
#   scripts/screening_stage1.sh stage0     # controlled problem + 50-episode OncoRL smoke runs (seed 99)
#   scripts/screening_stage1.sh train      # 7 sandboxes x 3 seeds x 300 episodes (resource-aware launcher; resumable)
#   scripts/screening_stage1.sh post       # per run: patient-level selection, screening evaluation, interventions
#   scripts/screening_stage1.sh probe      # critic dose-direction probe (Q-critic sandboxes)
#   scripts/screening_stage1.sh report     # tables, learning curves, classification
#   scripts/screening_stage1.sh manifest   # SHA-256 of the gitignored artifacts
#
# WORKERS (default 3) concurrent jobs. A single sandbox run can be resumed directly, e.g.
#   .venv/bin/python -m oncorl.v2rl.contrib.screening train --config configs/screening/stage1/s3.yaml --seed 1 \
#       --out results/studies/screening_stage1/runs/s3_lex_masac
# (it resumes automatically from its last checkpoint when trainer_state.json exists).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/screening_stage1
CLI="$PY -m oncorl.v2rl.contrib.screening"
WORKERS="${WORKERS:-3}"
mkdir -p $OUT/logs
case "${1:-}" in
  gates)    $PY -m pytest tests/test_screening.py ;;
  stage0)   $CLI stage0 >> $OUT/logs/stage0.log 2>&1 ;;
  train)    $CLI campaign --phase train --workers "$WORKERS" >> $OUT/logs/campaign_train.log 2>&1 ;;
  post)     $CLI campaign --phase post --workers "$WORKERS" >> $OUT/logs/campaign_post.log 2>&1 ;;
  probe)    $CLI campaign --phase probe --workers "$WORKERS" >> $OUT/logs/campaign_probe.log 2>&1 ;;
  report)   $CLI report --out $OUT/report ;;
  manifest)
    git ls-files --others --ignored --exclude-standard "$OUT" | grep -v '/logs/' | LC_ALL=C sort \
      | xargs shasum -a 256 > $OUT/ARTIFACTS.sha256
    echo "$(wc -l < $OUT/ARTIFACTS.sha256) artifacts listed in $OUT/ARTIFACTS.sha256" ;;
  *) echo "usage: $0 gates|stage0|train|post|probe|report|manifest" >&2; exit 2 ;;
esac
