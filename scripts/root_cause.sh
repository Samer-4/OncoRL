#!/usr/bin/env bash
# Root-cause investigation (docs/root_cause_specification.md, docs/root_cause_report.md). Research only; simulated
# patients. Every step writes into results/studies/root_cause/<step>/ and is independent of the others, except that
# `headroom`-style tables read the oracle output and `c2` evaluation reads its own training runs.
#
#   scripts/root_cause.sh tests          # tooling gates (replica = DosingEnv, closed form, boundary actor, ...)
#   scripts/root_cause.sh env-audit      # Phase 1.1
#   scripts/root_cause.sh fairness       # Phase 1.2
#   scripts/root_cause.sh reversal       # Phase 1.3 (checkpoint curve: ~19k evaluation episodes)
#   scripts/root_cause.sh rules          # Phase 1.4 (richer rule frontier, tuned on training patients only)
#   scripts/root_cause.sh oracle         # Phase 2.1 (100 development pairs x 4 budgets)
#   scripts/root_cause.sh planner        # Phase 2.2 (48 pairs x clean/medium x 3 variants)
#   scripts/root_cause.sh identify       # Phase 2.3
#   scripts/root_cause.sh hierarchical   # Phase 3
#   scripts/root_cause.sh c1 | c2        # Phase 5 corrections (pre-registered)
#   scripts/root_cause.sh manifest       # SHA-256 of the gitignored raw rows and checkpoints
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=results/studies/root_cause
WORKERS="${WORKERS:-6}"
mkdir -p $OUT/logs
case "${1:-}" in
  tests) $PY -m pytest tests/test_rootcause.py ;;
  env-audit|fairness|reversal|rules|oracle|planner|identify|hierarchical|c1|c2)
    $PY -m oncorl.v2rl.contrib.rootcause "$1" --workers "$WORKERS" >> $OUT/logs/$1.log 2>&1 ;;
  manifest)
    git ls-files --others --ignored --exclude-standard "$OUT" | grep -v '/logs/' | LC_ALL=C sort \
      | xargs shasum -a 256 > $OUT/ARTIFACTS.sha256
    echo "$(wc -l < $OUT/ARTIFACTS.sha256) artifacts listed in $OUT/ARTIFACTS.sha256" ;;
  *) echo "usage: $0 tests|env-audit|fairness|reversal|rules|oracle|planner|identify|hierarchical|c1|c2|manifest" >&2
     exit 2 ;;
esac
