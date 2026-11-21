#!/usr/bin/env python
"""Supplementary figures for the n-step study (research only): per-seed training dynamics of the coordinated arms
(the clipped max-dose collapse), the frontier with every seed visible, and dose timing of the stably trained seeds
(POST HOC: coordinated n = 3 seeds 0, 2, 3, i.e. the seeds with at least one feasible selection checkpoint, and the
same seed numbers of the other arms)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2rl_nstep_report import COLORS, GROUPS, KEY, NAMES  # noqa: E402

OUT = Path("results/v2rl/nstep_k10/report")
ROOTS = {"C1": "results/v2rl/coordinated_k10", "C3": "results/v2rl/nstep_k10"}


def collapse_figure() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
    for L in ("C1", "C3"):
        for s in range(5):
            run = Path(ROOTS[L]) / GROUPS[L] / f"seed_{s}"
            u, e = pd.read_csv(run / "updates.csv"), pd.read_csv(run / "episodes.csv")
            ls = "-" if L == "C3" else ":"
            u2 = u[u.episode <= 600]
            axs[0].plot(u2.episode, u2.frac_clip_high.rolling(5, min_periods=1).mean(), ls, color=COLORS[L], lw=1.2,
                        label=NAMES[L] if s == 0 else None)
            axs[1].plot(e.episode, e.lam, ls, color=COLORS[L], lw=1.0, label=NAMES[L] if s == 0 else None)
            axs[2].plot(u.episode, u.actor_grad_norm_toxicity.rolling(20, min_periods=1).mean(), ls, color=COLORS[L],
                        lw=1.0, label=NAMES[L] if s == 0 else None)
    axs[0].set_title("replay states with request clipped at 100 mg/m²")
    axs[0].axvline(100, color="0.6", lw=0.8)
    axs[1].set_title("Lagrange multiplier λ (per seed)")
    axs[2].set_title("toxicity-actor gradient norm (per seed)")
    for ax in axs:
        ax.set_xlabel("episode")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "coordinated_collapse.png", dpi=130)
    plt.close(fig)


def stable_seed_dosing() -> None:
    v = pd.read_csv("results/v2rl/nstep_k10/eval/visits.csv.gz", low_memory=False)
    ep = pd.read_csv("results/v2rl/nstep_k10/eval/episodes.csv", low_memory=False)
    fx = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
    tert = pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("tert")
    m = v[(v.source == "report") & (v.noise == "clean") & v.group.isin(GROUPS.values())].copy()
    m["arm"] = m.group.map({g: L for L, g in GROUPS.items()})
    m["seed"] = m.policy.str.extract(r"seed_(\d)")[0].astype(int)
    m = m[m.seed.isin([0, 2, 3])].join(tert, on=KEY).sort_values(["policy", *KEY, "visit"])
    m["course"] = m.groupby(["policy", *KEY]).dose.transform(lambda d: (d > 0).cumsum().shift(fill_value=0)) + 1
    t = m[m.course <= 8].groupby(["arm", "tert", "course"], observed=True).dose.mean().reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, tr in zip(axs, ("zero-tox", "mid", "high")):
        for L in GROUPS:
            s = t[(t.arm == L) & (t.tert == tr)]
            ax.plot(s.course, s.dose, "-o", color=COLORS[L], ms=4, label=NAMES[L])
        ax.set_title(f"{tr} third · seeds 0, 2, 3 (post hoc) · clean")
        ax.set_xlabel("course")
    axs[0].set_ylabel("mean administered dose (mg/m²)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "dose_by_course_stable_seeds_posthoc.png", dpi=130)
    plt.close(fig)
    t.to_csv(OUT / "dose_by_course_stable_seeds_posthoc.csv", index=False, float_format="%.4g")
    d = m[m.dose > 0]
    w = d.groupby(["arm", "seed", "policy", *KEY]).apply(lambda x: pd.Series({
        "early_share": x[x.course <= 3].dose.sum() / x.dose.sum(), "dose_weighted_day": np.average(x.visit_day,
                                                                                                    weights=x.dose)}))
    w.groupby(["arm", "seed"]).mean().reset_index().to_csv(OUT / "front_loading_by_seed.csv", index=False,
                                                           float_format="%.4g")


if __name__ == "__main__":
    collapse_figure()
    stable_seed_dosing()
    print("wrote supplementary figures to", OUT)
