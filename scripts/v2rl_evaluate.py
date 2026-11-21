#!/usr/bin/env python
"""Evaluate trained v2 RL agents and the reference baselines on identical held-out validation patients.

    python scripts/v2rl_evaluate.py --config configs/v2rl/pilot.yaml --runs results/v2rl/pilot/*/seed_* \
        --out results/v2rl/pilot/eval --workers 8

Every policy is run on the same reporting patients (validation patients 100–199 by default, disjoint from the
checkpoint-selection patients 0–24). All four ANC configurations and every noise level in ``eval.noise_levels``
are covered, with identical observation-noise seeds (common random numbers). The test cohort is never used.

Outputs, in --out:
* ``episodes.csv``, ``visits.csv.gz``;
* ``summary.csv``: per policy × noise × ANC set, plus pooled rows, with patient-cluster bootstrap CIs;
* ``noise_degradation.csv``: paired differences between each noise level and clean;
* ``matd3_actions.csv``, ``paired_comparisons.csv`` (seed-averaged agents vs agents and baselines);
* figures: ``tradeoff_<noise>.png``, ``dose_by_visit.png``, ``training_curves.png``, ``matd3_training.png``.

Research only. Nothing here is a dosing recommendation.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from oncorl.v2rl.analysis import cluster_boot, paired_comparisons  # noqa: E402
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.data import report_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy, FixedDose, baseline_policies  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402

_CACHE: dict = {}


def _policy(spec):
    if spec not in _CACHE:
        if spec[0] == "baseline":
            _CACHE[spec] = next(p for p in baseline_policies() if p.name == spec[1])
        elif spec[0] == "fixed":
            _CACHE[spec] = FixedDose(float(spec[2]))
        else:
            _CACHE[spec] = AgentPolicy(load_learner(Path(spec[1]) / f"{spec[3]}.pt"), spec[2])
    return _CACHE[spec]


def _work(args):
    exp_path, spec, level, idx = args
    exp = load_experiment(exp_path)
    key = report_keys(exp, level)[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = _policy(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    out["policy_group"] = spec[1] if spec[0] in ("baseline", "fixed") else spec[2].rsplit("/", 1)[0]
    out["kind"] = "baseline" if spec[0] == "fixed" else spec[0]
    return out, visits




def summarise(ep: pd.DataFrame, kappa: float, n_boot: int) -> pd.DataFrame:
    rows = []
    for (pol, noise), g0 in ep.groupby(["policy", "noise"], sort=False):
        for anc, g in [("all", g0), *g0.groupby("anc_set")]:
            ci_t = cluster_boot(g, "tumour_control", n_boot)
            ci_d = cluster_boot(g, "dsn_days", n_boot)
            rows.append({
                "policy": pol, "group": g["policy_group"].iloc[0], "kind": g["kind"].iloc[0], "noise": noise,
                "anc_set": anc, "n": len(g),
                "tumour_control_mean": g["tumour_control"].mean(), "tc_ci_lo": ci_t[0], "tc_ci_hi": ci_t[1],
                "pct_change_median": g["pct_change_d189"].median(),
                "dsn_mean": g["dsn_days"].mean(), "dsn_ci_lo": ci_d[0], "dsn_ci_hi": ci_d[1],
                "constraint_met_mean_dsn<=kappa": bool(g["dsn_days"].mean() <= kappa),
                "pct_episodes_dsn>kappa": 100 * g["dsn_exceeds_kappa"].mean(),
                "pct_prolonged_severe>7d": 100 * g["prolonged_severe"].mean(),
                "anc_nadir_median": g["anc_nadir"].median(), "cum_dose_mean": g["cum_dose"].mean(),
                "n_doses_mean": g["n_doses"].mean(), "forced_holds_mean": g["forced_holds"].mean(),
                "requested_holds_mean": g["requested_holds"].mean(),
                "pct_progression_obs": 100 * g["progression_obs"].mean(),
                "pct_30pct_decrease_true": 100 * g["pr_true_any"].mean(),
            })
    return pd.DataFrame(rows)


def noise_degradation(ep: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for pol, g in ep.groupby("policy", sort=False):
        clean = g[g.noise == "clean"].set_index(["patient_id", "anc_set"])
        for level in [lv for lv in g.noise.unique() if lv != "clean"]:
            other = g[g.noise == level].set_index(["patient_id", "anc_set"])
            d = pd.DataFrame({"tc": other["tumour_control"] - clean["tumour_control"],
                              "dsn": other["dsn_days"] - clean["dsn_days"]}).dropna().reset_index()
            ci_t, ci_d = cluster_boot(d, "tc", n_boot), cluster_boot(d, "dsn", n_boot)
            rows.append({"policy": pol, "noise": level, "n_pairs": len(d), "delta_tumour_control": d.tc.mean(),
                         "dtc_ci": f"[{ci_t[0]:.3f}, {ci_t[1]:.3f}]", "delta_dsn_days": d.dsn.mean(),
                         "ddsn_ci": f"[{ci_d[0]:.2f}, {ci_d[1]:.2f}]"})
    return pd.DataFrame(rows)




def matd3_actions(vis: pd.DataFrame) -> pd.DataFrame:
    v = vis[vis["ceiling"].notna()]
    rows = []
    for (pol, noise), g in v.groupby(["policy", "noise"], sort=False):
        rows.append({"policy": pol, "noise": noise, "mean_oncology_proposal": g.oncology_proposal.mean(),
                     "mean_ceiling": g.ceiling.mean(), "mean_request": g.request.mean(),
                     "mean_executed_dose": g.dose.mean(), "override_rate": g.ceiling_binding.mean(),
                     "mean_abs_disagreement": (g.oncology_proposal - g.ceiling).abs().mean(),
                     "proposal_at_max_frac": (g.oncology_proposal >= 99).mean(),
                     "proposal_at_zero_frac": (g.oncology_proposal <= 1).mean(),
                     "ceiling_at_max_frac": (g.ceiling >= 99).mean(), "ceiling_at_zero_frac": (g.ceiling <= 1).mean(),
                     "safety_hold_frac": (g.hold_reason == "anc_below_threshold").mean(),
                     "requested_hold_frac": (g.hold_reason == "below_min_dose").mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ plots
def plot_tradeoff(summary: pd.DataFrame, kappa: float, out: Path) -> None:
    for noise, s in summary.groupby("noise"):
        sets = ["all", *sorted(x for x in s.anc_set.unique() if x != "all")]
        fig, axes = plt.subplots(1, len(sets), figsize=(4 * len(sets), 4), sharey=True)
        for ax, anc in zip(np.atleast_1d(axes), sets):
            g = s[s.anc_set == anc]
            for _, r in g.iterrows():
                base = r["kind"] == "baseline"
                ax.errorbar(r.dsn_mean, r.tumour_control_mean,
                            xerr=[[r.dsn_mean - r.dsn_ci_lo], [r.dsn_ci_hi - r.dsn_mean]],
                            yerr=[[r.tumour_control_mean - r.tc_ci_lo], [r.tc_ci_hi - r.tumour_control_mean]],
                            fmt="s" if base else "o", color="grey" if base else None, ms=5, capsize=2,
                            label=r.policy)
            ax.axvline(kappa, ls="--", lw=0.8, color="k")
            ax.set_title(anc)
            ax.set_xlabel("mean days ANC < 0.5 (0–189 d)")
        np.atleast_1d(axes)[0].set_ylabel("mean tumour control −log(SLD189/SLD0)")
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7)
        fig.suptitle(f"Tumour control vs severe neutropenia ({noise} observations; validation 100–199)")
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
        fig.savefig(out / f"tradeoff_{noise}.png", dpi=130)
        plt.close(fig)


def plot_dose_by_visit(vis: pd.DataFrame, out: Path) -> None:
    v = vis[vis.noise == "clean"].copy()
    v["day_bin"] = (v.visit_day // 7) * 7
    fig, ax = plt.subplots(figsize=(8, 4))
    for pol, g in v.groupby("policy"):
        m = g.groupby("day_bin")["dose"].mean()
        ax.plot(m.index, m.values, marker=".", label=pol, lw=1)
    ax.set_xlabel("visit day (weekly bins)")
    ax.set_ylabel("mean executed dose (mg/m²; holds = 0)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "dose_by_visit.png", dpi=130)
    plt.close(fig)


def plot_training(runs: list[Path], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for r in runs:
        ep = pd.read_csv(r / "episodes.csv")
        lab = f"{r.parent.name}/{r.name}"
        roll = ep.rolling(100, min_periods=20)
        axes[0, 0].plot(ep.episode, roll.tumour_control.mean(), lw=1, label=lab)
        axes[0, 1].plot(ep.episode, roll.dsn_days.mean(), lw=1, label=lab)
        axes[1, 0].plot(ep.episode, ep.lam, lw=1, label=lab)
        sel = pd.read_csv(r / "selection.csv")
        axes[1, 1].plot(sel.episode, sel.sel_tumour_control, marker="o", ms=3, lw=1, label=lab)
    axes[0, 0].set_title("training tumour control (rolling 100 episodes)")
    axes[0, 1].set_title("training DSN days (rolling 100)")
    axes[1, 0].set_title("Lagrange multiplier λ")
    axes[1, 1].set_title("selection-set tumour control")
    axes[1, 1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=130)
    plt.close(fig)


def plot_matd3_training(runs: list[Path], out: Path) -> None:
    runs = [r for r in runs if "matd3" in r.parent.name]
    if not runs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for r in runs:
        ep = pd.read_csv(r / "episodes.csv")
        up = pd.read_csv(r / "updates.csv")
        lab = f"{r.parent.name}/{r.name}"
        roll = ep.rolling(100, min_periods=20)
        axes[0, 0].plot(ep.episode, roll.mean_proposal.mean(), lw=1, label=lab + " proposal")
        axes[0, 0].plot(ep.episode, roll.mean_ceiling.mean(), lw=1, ls="--", label=lab + " ceiling")
        axes[0, 1].plot(ep.episode, roll.mean_dose_given.mean(), lw=1, label=lab)
        axes[0, 2].plot(ep.episode, roll.override_rate.mean(), lw=1, label=lab)
        ur = up.rolling(50, min_periods=10)
        axes[1, 0].plot(up.episode, ur.dq_da_oncology.mean(), lw=1, label=lab + " oncology")
        axes[1, 0].plot(up.episode, ur.dq_da_toxicity.mean(), lw=1, ls="--", label=lab + " toxicity")
        axes[1, 1].plot(up.episode, ur.q1_mean.mean(), lw=1, label=lab)
        axes[1, 2].plot(up.episode, ur.act_sat_high_oncology.mean(), lw=1, label=lab + " onc@max")
        axes[1, 2].plot(up.episode, ur.act_sat_low_toxicity.mean(), lw=1, ls="--", label=lab + " ceil@0")
    titles = ["proposal (solid) / ceiling (dashed), mg/m²", "executed dose per visit", "override rate (ceiling binds)",
              "|∂Q/∂a| per actor (critic 1)", "mean Q1", "saturation fractions"]
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t, fontsize=9)
    axes[0, 0].legend(fontsize=5)
    axes[1, 0].legend(fontsize=5)
    axes[1, 2].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out / "matd3_training.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--extra-fixed", nargs="*", type=float, default=[],
                    help="additional constant doses (mg/m2), e.g. to trace the constant-dose frontier")
    args = ap.parse_args()
    exp = load_experiment(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in args.runs]
    specs = [] if args.no_baselines else [("baseline", p.name) for p in baseline_policies()]
    specs += [("fixed", f"fixed_{d:g}", d) for d in args.extra_fixed]
    specs += [("agent", str(r), f"{r.parent.name}/{r.name}", args.checkpoint) for r in runs]
    n_keys = len(report_keys(exp, exp.eval.noise_levels[0]))
    tasks = [(args.config, s, lv, i) for s in specs for lv in exp.eval.noise_levels for i in range(n_keys)]
    print(f"{len(specs)} policies x {len(exp.eval.noise_levels)} noise levels x {n_keys} episodes = {len(tasks)}")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(_work, tasks, chunksize=8)
    ep = pd.DataFrame([r[0] for r in res])
    vis = pd.DataFrame([v for r in res for v in r[1]])
    assert "test" not in "".join(ep.patient_id.str[:4].unique())
    ep.to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    vis.to_csv(out / "visits.csv.gz", index=False, float_format="%.6g")
    summ = summarise(ep, exp.reward.kappa_days, exp.eval.bootstrap_samples)
    summ.to_csv(out / "summary.csv", index=False, float_format="%.5g")
    noise_degradation(ep, exp.eval.bootstrap_samples).to_csv(out / "noise_degradation.csv", index=False,
                                                             float_format="%.5g")
    matd3_actions(vis).to_csv(out / "matd3_actions.csv", index=False, float_format="%.4g")
    if runs:
        paired_comparisons(ep, exp.eval.bootstrap_samples).to_csv(out / "paired_comparisons.csv", index=False,
                                                                  float_format="%.5g")
    plot_tradeoff(summ, exp.reward.kappa_days, out)
    plot_dose_by_visit(vis, out)
    if runs:
        plot_training(runs, out)
        plot_matd3_training(runs, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
