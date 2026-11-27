"""Command line of the root-cause investigation (docs/root_cause_specification.md, docs/root_cause_report.md).
Research only; simulated patients.

    python -m oncorl.v2rl.contrib.rootcause env-audit        # Phase 1.1
    python -m oncorl.v2rl.contrib.rootcause fairness         # Phase 1.2
    python -m oncorl.v2rl.contrib.rootcause reversal         # Phase 1.3 (training logs + checkpoint curve)
    python -m oncorl.v2rl.contrib.rootcause rules            # Phase 1.4 (richer rule frontier)
    python -m oncorl.v2rl.contrib.rootcause oracle           # Phase 2.1 (+ oracle-vs-policies table)
    python -m oncorl.v2rl.contrib.rootcause planner          # Phase 2.2
    python -m oncorl.v2rl.contrib.rootcause identify         # Phase 2.3 (+ critic dose shape)
    python -m oncorl.v2rl.contrib.rootcause hierarchical     # Phase 3
    python -m oncorl.v2rl.contrib.rootcause c1|c2            # Phase 5 corrections
"""

from __future__ import annotations

import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m oncorl.v2rl.contrib.rootcause")
    p.add_argument("cmd", choices=("env-audit", "fairness", "reversal", "rules", "oracle", "planner", "identify",
                                   "hierarchical", "c1", "c2"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    import pandas as pd

    from . import boundary, envaudit, fairness, headroom, identify, oracle, planner, reversal, ruleaudit

    if a.cmd == "env-audit":
        envaudit.run()
    elif a.cmd == "fairness":
        fairness.run()
    elif a.cmd == "reversal":
        res = reversal.run(evaluate=False)
        ep = reversal.checkpoint_curve(workers=a.workers)
        reversal.adj_table(ep).to_csv(reversal.OUT / "checkpoint_adj.csv", index=False)
        del res
    elif a.cmd == "rules":
        ruleaudit.run(workers=a.workers)
    elif a.cmd == "oracle":
        oracle.run("confirm", 0, 100, (10.0, 5.0, 15.0, 20.0), workers=a.workers)
        headroom.oracle_vs_policies()
    elif a.cmd == "planner":
        planner.run("confirm", 48, ("clean", "medium"), ("privileged", "belief", "prior"), 10.0, workers=a.workers)
        headroom.planner_vs_policies(planner.OUT / "planner_confirm_48.csv")
    elif a.cmd == "identify":
        identify.run(workers=a.workers)
        identify.critic_dose_shape()
    elif a.cmd == "hierarchical":
        oracle.run_hierarchical(12, 10.0, workers=a.workers)
    elif a.cmd == "c1":
        bd = boundary.run_c1(workers=a.workers)
        boundary.c1_stats(bd).to_csv(boundary.OUT / "c1_stats.csv", index=False)
    elif a.cmd == "c2":
        ep = boundary.run_c2(workers=min(3, a.workers))
        boundary.c2_stats(ep).to_csv(boundary.OUT / "c2_stats.csv", index=False)
        boundary.per_seed(ep).to_csv(boundary.OUT / "c2_per_seed.csv", index=False)
    pd.set_option("display.width", 200)
    return 0


if __name__ == "__main__":
    sys.exit(main())
