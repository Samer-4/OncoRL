#!/usr/bin/env bash
# Post-training pipeline for the n-step study (research only): evaluation, verification, calibration, diagnostics,
# report. Waits until all ten n = 3 training runs have finished.
set -euo pipefail
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
OUT=results/v2rl/nstep_k10
A1=results/v2rl/pilot/td3_clean_k10
A3=$OUT/td3-n3_clean_k10
C1=results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10
C3=$OUT/matd3_seq-adj20-n3_clean_k10
until [ "$(cat $OUT/logs/n3_*.log | grep -c '"run_dir"')" = "10" ]; do
  if grep -qE "Traceback|Error" $OUT/logs/n3_*.log; then echo "TRAINING ERROR"; exit 1; fi
  sleep 15
done
echo "[$(date +%T)] training complete"
RUNS=""; IRUNS=()
for s in 0 1 2 3 4; do
  RUNS="$RUNS $A1/seed_$s $A3/seed_$s $C1/seed_$s $C3/seed_$s"
  IRUNS+=("A1=$A1/seed_$s" "A3=$A3/seed_$s" "C1=$C1/seed_$s" "C3=$C3/seed_$s")
done
$PY scripts/v2rl_coordinated.py evaluate --part agents --workers 8 --out $OUT/eval_parts/n3 \
  --runs $A3/seed_0 $A3/seed_1 $A3/seed_2 $A3/seed_3 $A3/seed_4 $C3/seed_0 $C3/seed_1 $C3/seed_2 $C3/seed_3 $C3/seed_4
echo "[$(date +%T)] n=3 evaluation done"
$PY scripts/v2rl_coordinated.py evaluate --part agents --workers 8 --out $OUT/eval_parts/spotcheck --runs $A1/seed_0 $C1/seed_0
$PY scripts/v2rl_nstep.py verify --new $OUT/eval_parts/spotcheck/episodes.csv \
  --old results/v2rl/coordinated_k10/eval/episodes.csv --out $OUT/verification/eval_spotcheck.json
$PY scripts/v2rl_coordinated.py merge --parts results/v2rl/coordinated_k10/eval $OUT/eval_parts/n3 --out $OUT/eval
echo "[$(date +%T)] merged"
$PY scripts/v2rl_nstep.py intervene --workers 8 --out $OUT/intervention --runs "${IRUNS[@]}"
echo "[$(date +%T)] intervention done"
$PY scripts/v2rl_nstep.py calibrate --eval $OUT/eval --out $OUT/calibration --runs $RUNS
$PY scripts/v2rl_nstep.py ndiag --out $OUT/ndiag --runs $RUNS
$PY scripts/v2rl_coordinated.py probe --eval $OUT/eval --out $OUT/probe --runs $RUNS
echo "[$(date +%T)] diagnostics done"
$PY scripts/v2rl_nstep_report.py --eval $OUT/eval --out $OUT/report
echo "[$(date +%T)] PIPELINE COMPLETE"
