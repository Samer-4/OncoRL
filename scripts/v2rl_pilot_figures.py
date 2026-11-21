#!/usr/bin/env python
"""Pilot summary figures and tables from the evaluation directories (research only).

    python scripts/v2rl_pilot_figures.py --pilot results/v2rl/pilot

This reads <pilot>/eval, <pilot>/eval_fixed_frontier and <pilot>/eval_ablations (each optional except eval) and
writes to <pilot>/eval/:
* ``frontier.png``: seed-averaged agents vs the constant-dose frontier, pooled over ANC sets, clean and medium;
* ``paired_vs_fixed65.png``: paired differences of each agent group against ``fixed_65`` (matched toxicity),
  with patient-cluster bootstrap CIs;
* ``dose_by_visit_groups.png``: mean executed dose by visit, seed-averaged groups, clean observations;
* ``paired_all.csv``: paired comparisons over all evaluated policies.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from oncorl.v2rl.analysis import paired_comparisons  # noqa: E402

COLORS = {"td3_clean_k10": "#1f77b4", "td3_medium_k10": "#17becf", "matd3-hard_min_clean_k10": "#d62728",
          "matd3-hard_min_medium_k10": "#ff9896", "matd3-hard_min_gap_clean_k10": "#9467bd",
          "matd3-softmin_st_clean_k10": "#2ca02c", "matd3-softmin_st_gap_clean_k10": "#bcbd22"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default="results/v2rl/pilot")
    a = ap.parse_args()
    pilot = Path(a.pilot)
    eps, vis = [], []
    for d in ("eval", "eval_fixed_frontier", "eval_ablations"):
        if (pilot / d / "episodes.csv").exists():
            eps.append(pd.read_csv(pilot / d / "episodes.csv"))
            vis.append(pd.read_csv(pilot / d / "visits.csv.gz"))
    ep, vi = pd.concat(eps), pd.concat(vis)
    out = pilot / "eval"
    pc = paired_comparisons(ep, 2000)
    pc.to_csv(out / "paired_all.csv", index=False, float_format="%.5g")

    # frontier
    grp = ep.groupby(["policy_group", "kind", "noise"])[["tumour_control", "dsn_days"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, noise in zip(axes, ("clean", "medium")):
        g = grp[grp.noise == noise]
        fx = g[g.policy_group.str.match(r"^(fixed_|no_treatment)")].copy()
        fx["dose"] = fx.policy_group.map(lambda s: 0.0 if s == "no_treatment" else float(s[6:]))
        fx = fx.sort_values("dose")
        ax.plot(fx.dsn_days, fx.tumour_control, "-s", color="grey", ms=4, label="constant dose (0–100 mg/m²)")
        for _, r in fx.iterrows():
            ax.annotate(f"{r.dose:g}", (r.dsn_days, r.tumour_control), fontsize=7, xytext=(3, -9),
                        textcoords="offset points")
        for name, mk in (("label_reduction", "^"), ("nadir_guided", "v")):
            r = g[g.policy_group == name]
            ax.plot(r.dsn_days, r.tumour_control, mk, color="k", label=name)
        for name, c in COLORS.items():
            r = g[g.policy_group == name]
            if len(r):
                ax.plot(r.dsn_days, r.tumour_control, "o", color=c, ms=8, label=name)
        ax.axvline(10, ls="--", lw=0.8, color="k")
        ax.set_xlim(-1, 25)
        ax.set_title(f"{noise} evaluation observations")
        ax.set_xlabel("mean days ANC < 0.5 over 0–189 d (κ = 10 dashed)")
    axes[0].set_ylabel("mean −log(SLD189/SLD0) (higher = more shrinkage)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Pilot (validation patients 100–199 × 4 ANC models; agents averaged over training seeds)")
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=140)
    plt.close(fig)

    # paired vs fixed_65
    p = pc[(pc.B == "fixed_65") & pc.A.isin(COLORS)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = (("delta_tumour_control", "dtc_ci_lo", "dtc_ci_hi", "Δ tumour control"),
              ("delta_dsn_days", "ddsn_ci_lo", "ddsn_ci_hi", "Δ severe-neutropenia days"))
    for k, (col, lo, hi, title) in enumerate(panels):
        ax = axes[k]
        rows = p.sort_values(["A", "noise"]).reset_index(drop=True)
        for i, r in rows.iterrows():
            ax.errorbar(r[col], i, xerr=[[r[col] - r[lo]], [r[hi] - r[col]]], fmt="o" if r.noise == "clean" else "s",
                        color=COLORS[r.A], capsize=3)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r.A} [{r.noise}]" for _, r in rows.iterrows()], fontsize=7)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{title} vs fixed_65 (paired; 95% CI)")
    fig.tight_layout()
    fig.savefig(out / "paired_vs_fixed65.png", dpi=140)
    plt.close(fig)

    # dose by visit
    v = vi[(vi.noise == "clean")].copy()
    v["group"] = v.policy.str.replace(r"/seed_\d+$", "", regex=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, g in v.groupby("group"):
        if name in COLORS or name in ("fixed_65", "nadir_guided"):
            m = g[g.visit < 9].groupby("visit")["dose"].mean()
            ax.plot(m.index, m.values, marker="o", ms=3, color=COLORS.get(name, "grey"),
                    ls="-" if name in COLORS else ":", label=name)
    ax.set_xlabel("visit index (0 = day 0; 21 d apart unless held)")
    ax.set_ylabel("mean executed dose, mg/m² (holds = 0)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dose_by_visit_groups.png", dpi=140)
    plt.close(fig)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
