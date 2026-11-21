#!/usr/bin/env python
"""Probe MATD3 actor-gradient behaviour of trained checkpoints on their own replay data (diagnostic only).

    python scripts/v2rl_gradient_probe.py --runs results/v2rl/pilot/matd3*/seed_* --out results/v2rl/pilot/eval

For each run, load ``last.pt`` and a sample of observations from ``last_buffer.npz``. Evaluate the current actors and
compute, for each actor, the mean |dQ1/da| on states where its proposal binds (it is the min) and where it does not.
Do this under both the hard-min gradient path and the straight-through soft-min path (tau from the run config). Under
the hard-min, a correct critic should give the non-binding actor ~0 gradient, because its proposal has no effect on the
executed dose. A large non-binding gradient would mean the critic attributes value to an action that the environment
ignores (spurious credit).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.learners import load_learner


def probe(run: Path, n: int = 4096, seed: int = 0) -> list[dict]:
    lr = load_learner(run / "last.pt")
    z = np.load(run / "last_buffer.npz")
    obs = z["obs"][: int(z["size"])]
    idx = np.random.default_rng(seed).choice(len(obs), size=min(n, len(obs)), replace=False)
    o = torch.as_tensor(obs[idx])
    with torch.no_grad():
        acts = lr.actions(o)
    rows = []
    for combine in ("hard_min", "softmin_st"):
        a = acts.clone().requires_grad_(True)
        q = lr.critic1(lr.critic_input(o, a, combine=combine))
        g = torch.autograd.grad(q.sum(), a)[0].abs().numpy()
        onc_binds = (acts[:, 0] < acts[:, 1]).numpy()
        row = {"run": f"{run.parent.name}/{run.name}", "combiner_trained": lr.spec.combiner, "grad_path": combine,
               "frac_oncology_binding": float(onc_binds.mean()),
               # exact ties (typically both actors saturated at the tanh bound) count as "toxicity binding" here;
               # at a tie the hard-min splits the gradient 0.5/0.5, so they appear as small non-binding gradient
               "frac_tie": float((acts[:, 0] == acts[:, 1]).numpy().mean()),
               "mean_gap_mg": float((acts[:, 0] - acts[:, 1]).abs().mean() * 50.0)}
        for j, name in enumerate(("oncology", "toxicity")):
            b = onc_binds if j == 0 else ~onc_binds
            row[f"{name}_binding"] = float(g[b, j].mean()) if b.any() else np.nan
            row[f"{name}_nonbinding"] = float(g[~b, j].mean()) if (~b).any() else np.nan
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.DataFrame([r for run in args.runs for r in probe(Path(run))])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "gradient_probe.csv", index=False, float_format="%.4g")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
