#!/usr/bin/env bash
# Action-boundary study at kappa = 10 (research only; simulated patients; no clinical claim).
# Runs ONLY after the preflight gates and the pre-registered canary have passed; halts on any failure.
#   1. assert preflight_report.json and canary_result.json both say passed
#   2. train the bounded arm B1 = matd3_seq_bounded, n = 1, seeds 0-4, config configs/v2rl/bounded_k10.yaml UNCHANGED
#   3. verify: each seed's replay buffer passes the replay-integrity check; seed 0's first 1000 episodes reproduce
#      the canary exactly; every historical result file still matches the frozen manifest
#   4. evaluate B1 (best.pt and last.pt; validation 25-99 and 100-199; clean and medium) and merge it with the saved
#      evaluation of TD3 n=1 (A1), coordinated MATD3 n=1 (C1) and the rules (results/v2rl/coordinated_k10/eval, read
#      only, never regenerated)
#   5. diagnostics for B1 with the same protocols as A1/C1: critic deviation audit, smoothing gap, on-policy
#      calibration, gradient/saturation probe
#   6. the pre-registered audit cohort (evaluated exactly once)
#   7. report (tables, figures)
# Every seed is reported whatever its outcome; seeds are never replaced.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"   # the project virtualenv (has oncorl installed)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
OUT=results/v2rl/bounded_k10
CFG=configs/v2rl/bounded_k10.yaml
B1=$OUT/matd3_seqb-adj20_clean_k10
A1=results/v2rl/pilot/td3_clean_k10
C1=results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10
LOGS=$OUT/logs
mkdir -p "$LOGS"
stamp() { echo "[$(date +%T)] $*"; }

$PY - <<'EOF'
import json, sys
from pathlib import Path
if not json.load(open("results/v2rl/bounded_k10/preflight/preflight_report.json"))["passed"]:
    sys.exit("HALT: preflight did not pass")
c = Path("results/v2rl/bounded_k10/canary")
as_run = json.load(open(c / "canary_result.json"))
if as_run["passed"]:
    sys.exit(print("preflight and canary passed"))
# The as-run canary failed. The ONLY admitted continuation is the one the USER explicitly authorised on 2026-11-15
# (canary/user_decision.json): failure on C6 alone, caused by the documented parser defect
# (implementation_erratum.json), with the unchanged registered criteria re-applied (canary_result_corrected.json).
failed = sorted(k for k, v in as_run["criteria"].items() if not v["passed"])
decision = c / "user_decision.json"
corr = c / "canary_result_corrected.json"
if (failed == ["C6"] and (c / "implementation_erratum.json").exists() and corr.exists()
        and json.load(open(corr))["passed"] and decision.exists()
        and json.load(open(decision))["decision"].startswith("Option 1")):
    sys.exit(print("canary as run FAILED on C6 (documented parser defect); corrected evaluation passed; "
                   "continuation explicitly authorised by the user (canary/user_decision.json)"))
sys.exit(f"HALT: canary failed on {failed} and no user authorisation covers it")
EOF

stamp "training B1 seeds 0-4"
rm -f "$LOGS/train_failures.log"
printf '%s\n' 0 1 2 3 4 | xargs -P "${PARALLEL:-5}" -I{} sh -c \
  "\"$PY\" scripts/v2rl_train.py --config $CFG --seed {} > $LOGS/train_s{}.log 2>&1 || echo 'seed {} FAILED' >> $LOGS/train_failures.log"
if [ -s "$LOGS/train_failures.log" ]; then stamp "TRAINING FAILURE (reported, not replaced):"; cat "$LOGS/train_failures.log"; exit 1; fi
stamp "training complete"

$PY - <<'EOF'
import hashlib, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "scripts")
from v2rl_preflight import replay_integrity
out = Path("results/v2rl/bounded_k10")
res = {"replay_integrity": {}, "canary_reproduced": {}}
for s in range(5):
    r = replay_integrity(out / "matd3_seqb-adj20_clean_k10" / f"seed_{s}")
    res["replay_integrity"][s] = r
canary, full = out / "canary" / "seed_0", out / "matd3_seqb-adj20_clean_k10" / "seed_0"
for f in ("episodes.csv", "updates.csv", "selection.csv"):
    a = pd.read_csv(canary / f).drop(columns="elapsed_s", errors="ignore")
    b = pd.read_csv(full / f).drop(columns="elapsed_s", errors="ignore")
    b = b[b.episode < 1000].reset_index(drop=True)
    res["canary_reproduced"][f] = bool(a.equals(b))
man = json.loads(Path("results/v2rl/bounded_k10/verification/baseline_manifest.json").read_text())
changed = [p for p, m in man["files"].items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != m["sha256"]]
res["historical_files_changed"] = changed
Path(out / "verification" / "post_training.json").write_text(json.dumps(res, indent=2, default=str))
ok = all(v["applicable"] and not v["problems"] for v in res["replay_integrity"].values()) and \
    all(res["canary_reproduced"].values()) and not changed
print("post-training verification", "PASSED" if ok else "FAILED", json.dumps(res["canary_reproduced"]),
      "changed:", changed[:5])
sys.exit(0 if ok else 1)
EOF
stamp "verification done"

$PY scripts/v2rl_coordinated.py evaluate --part agents --workers 8 --out $OUT/eval_parts/b1 \
  --runs $B1/seed_0 $B1/seed_1 $B1/seed_2 $B1/seed_3 $B1/seed_4
$PY scripts/v2rl_coordinated.py merge --parts results/v2rl/coordinated_k10/eval $OUT/eval_parts/b1 --out $OUT/eval
stamp "evaluation merged"

DRUNS=(); RUNS=""
for s in 0 1 2 3 4; do DRUNS+=("B1=$B1/seed_$s"); RUNS="$RUNS $A1/seed_$s $C1/seed_$s $B1/seed_$s"; done
$PY scripts/v2rl_audit.py deviations --workers 8 --out $OUT/audit/deviations_b1 --runs "${DRUNS[@]}"
$PY scripts/v2rl_audit.py smoothing --workers 8 --out $OUT/audit/smoothing_b1 --runs "${DRUNS[@]}"
$PY scripts/v2rl_nstep.py calibrate --eval $OUT/eval --out $OUT/calibration --runs $RUNS
$PY scripts/v2rl_coordinated.py probe --eval $OUT/eval --out $OUT/probe --runs $RUNS
stamp "diagnostics done"

$PY scripts/v2rl_audit_cohort.py evaluate --out $OUT/audit_cohort --workers 8
stamp "audit cohort evaluated (once)"

$PY scripts/v2rl_bounded_report.py --eval $OUT/eval --out $OUT/report
stamp "PIPELINE COMPLETE"
