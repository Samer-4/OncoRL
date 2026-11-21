#!/usr/bin/env python
"""Critic decision quality AFTER online learning (research only; simulated patients; diagnostic, no training).

    python scripts/v2rl_structured_posttrain.py --out results/v2rl/structured_critic/online/posttrain

For every trained policy (A1, C1 originals; A2, C2 structured; seeds 0-4; best.pt), its own critic is scored on
patient-paired counterfactuals of its own continuation policy. The patients are NEW: draw_patient(20261112,
"structured_posttrain", cohort_index=9, i), i = 0..23, ANC model i % 4; indices 0-8 are already used; the test
cohort is never built. The validated simulator (v2rl_offline_critic.gen_task) is used unchanged.
Metrics (material pairs |dG| >= 0.005): higher-/lower-is-better recall, balanced accuracy, gradient-direction
balanced accuracy, decision regret of the critic's argmax over the candidate doses, and always-highest regret.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_critic_fix as cf  # noqa: E402
import v2rl_offline_critic as oc  # noqa: E402
import v2rl_structured_critic as sc  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

COHORT = (9, "structured_posttrain", 24)
RUNS = {"A1": "results/v2rl/pilot/td3_clean_k10", "C1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10",
        "A2": "results/v2rl/structured_critic/online/td3s_clean_k10",
        "C2": "results/v2rl/structured_critic/online/matd3_seqs-adj20_clean_k10"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/v2rl/structured_critic/online/posttrain")
    ap.add_argument("--deadline-s", type=float, default=420)
    a = ap.parse_args()
    t0 = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    sc.USED = set(range(9))  # cohorts 0-8 are taken; 9 is new
    runs = [(arm, f"{RUNS[arm]}/seed_{s}") for arm in RUNS for s in range(5)]
    data = out / "posttrain_rows.csv.gz"
    if data.exists():
        rows = pd.read_csv(data)
    else:
        rows, st, meta = sc.generate(t0, [(COHORT, 0)], a.deadline_s, 8, runs)
        rows["arm_label"] = rows.run.map({f"{RUNS[k]}/seed_{s}": k for k in RUNS for s in range(5)})
        rows.to_csv(data, index=False, float_format="%.9g")
        (out / "generation_meta.json").write_text(json.dumps({**meta, "elapsed_s": time.time() - t0,
                                                              "max_restore_err": float(rows.restore_err.max())},
                                                             indent=2, default=str))
    obs = [f"o{k}" for k in range(27)]
    res, per = [], []
    for label in RUNS:
        sv = []
        for s in range(5):
            run = f"{RUNS[label]}/seed_{s}"
            df = rows[rows.run == run]
            if df.empty:
                continue
            lr = load_learner(ROOT / run / "best.pt")
            sv.append(oc.critic_outputs(lr.critic1, lr.critic2, oc._Data(df, obs)))
        sv = pd.concat(sv, ignore_index=True)
        p = cf._pair_frame(sv)
        pm = p[p.dG.abs() >= oc.MATERIAL]
        reg = cf._regret(sv)
        res.append({"arm": label, **cf._bal(pm), **sc._grad_bal(sc._grad_states(sv)),
                    "regret_critic": float(reg.critic.mean()), "regret_always_highest": float(reg.always_highest.mean()),
                    "regret_own": float(reg.own_dose.mean()), "slope_corr": sc._slope_corr(sv)})
        for (arm, seed), g in pm.groupby(["arm", "seed"]):
            per.append({"arm": label, "seed": seed, **cf._bal(g)})
    res, per = pd.DataFrame(res), pd.DataFrame(per)
    res.to_csv(out / "critic_quality.csv", index=False, float_format="%.5g")
    per.to_csv(out / "critic_quality_per_seed.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    print(per.pivot_table(index="seed", columns="arm", values="balanced_acc").round(3).to_string())
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
