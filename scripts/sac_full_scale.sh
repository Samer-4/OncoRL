#!/usr/bin/env bash
# Full-scale lexicographic SAC / multi-agent SAC (docs/sac_full_scale_specification.md). Research only; simulated
# patients.
#
#   scripts/sac_full_scale.sh gates      # screening gates + study tests (run the full suite separately)
#   scripts/sac_full_scale.sh parity     # configuration parity audit
#   scripts/sac_full_scale.sh verify     # Arm A reuse verification (config, integrity, bit-identical reproduction)
#   scripts/sac_full_scale.sh smoke      # 50-episode Stage 3 smoke runs (seed 99)
#   scripts/sac_full_scale.sh train      # Arms B, C: 2 x 5 seeds x 3000 episodes (resource-aware launcher; resumable)
#   scripts/sac_full_scale.sh post       # per run: patient-level selection, evaluation, specialist interventions
#   scripts/sac_full_scale.sh probe      # critic dose-direction probe (per seed) and its summary
#   scripts/sac_full_scale.sh report     # tables, figures, primary family, claims
#   scripts/sac_full_scale.sh manifest   # SHA-256 of the gitignored artifacts
#
# WORKERS (default 4) concurrent jobs. A single training run resumes from its last checkpoint, e.g.
#   .venv/bin/python -m oncorl.v2rl.contrib.screening train --config configs/screening/stage3/s3.yaml --seed 1 \
#       --out results/studies/sac_full_scale/runs/s3_lex_masac_stage3
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/sac_full_scale
CLI="$PY -m oncorl.v2rl.contrib.sac_full"
WORKERS="${WORKERS:-4}"
mkdir -p $OUT/logs
case "${1:-}" in
  gates)    $PY -m pytest tests/test_screening.py tests/test_sac_full.py ;;
  parity)   $CLI parity ;;
  verify)   $CLI verify-arm-a >> $OUT/logs/verify_arm_a.log 2>&1 ;;
  smoke)    $CLI smoke >> $OUT/logs/smoke.log 2>&1 ;;
  train)    $CLI campaign --phase train --workers "$WORKERS" >> $OUT/logs/campaign_train.log 2>&1 ;;
  post)     $CLI campaign --phase post --workers "$WORKERS" >> $OUT/logs/campaign_post.log 2>&1 ;;
  probe)    $CLI campaign --phase probe --workers "$WORKERS" >> $OUT/logs/campaign_probe.log 2>&1
            $CLI probe-summary >> $OUT/logs/probe_summary.log 2>&1 ;;
  report)   $CLI report --out $OUT/report ;;
  manifest)
    git ls-files --others --ignored --exclude-standard "$OUT" | grep -v '/logs/' | LC_ALL=C sort \
      | xargs shasum -a 256 > $OUT/ARTIFACTS.sha256
    echo "$(wc -l < $OUT/ARTIFACTS.sha256) artifacts listed in $OUT/ARTIFACTS.sha256" ;;
  *) echo "usage: $0 gates|parity|verify|smoke|train|post|probe|report|manifest" >&2; exit 2 ;;
esac
