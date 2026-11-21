#!/usr/bin/env python
"""Tables and figures for the sequential coordinated MATD3 experiment at kappa = 10 (research only).

    python scripts/v2rl_coordinated_report.py --eval results/v2rl/coordinated_k10/eval \
        --out results/v2rl/coordinated_k10/report

Arms: A single-agent TD3; B hard-min MATD3 with the executed-dose critic; C sequential coordinated MATD3; D the tuned
ANC-guided titration rule (kappa 10; never re-tuned). Pre-specified primary comparisons (clean observations, best.pt,
validation patients 100-199): P1 = C - B, P2 = C - A, P3 = C - D. Everything else is secondary.

Uncertainty: hierarchical bootstrap. Patients (all four ANC rows of a patient together) are resampled once per
replicate and shared by every arm and rule (paired); each learned arm's five seeds are resampled independently.

Matched toxicity: adj = TC - F(DSN), F the straight line through the tuned titration rules for kappa 10 and 15 on the
same patients (re-estimated in every replicate). F(d) is the TC of the randomised mixture of the two rules whose
expected DSN is d. The audit reports alternative frontiers, slope sensitivity and the raw contrasts alongside.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GROUPS = {"A": "td3_clean_k10", "B": "matd3-hard_min-exec_clean_k10", "C": "matd3_seq-adj20_clean_k10"}
NAMES = {"A": "A TD3", "B": "B MATD3 hard-min (exec critic)", "C": "C coordinated MATD3", "D": "D titrate-k10 rule"}
RULE = "tuned_titrate_k10"
FRONTIERS = {"titrate": ("tuned_titrate_k10", "tuned_titrate_k15"), "taper": ("tuned_taper_k10", "tuned_taper_k15"),
             "fixed": ("tuned_fixed_k10", "tuned_fixed_k15")}
CONTRASTS = [("P1", "C", "B"), ("P2", "C", "A"), ("P3", "C", "D"), ("ref", "B", "A")]
ANC = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
KEY = ["patient_id", "anc_set"]
COLORS = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c", "D": "#555555"}
KAPPA = 10.0


# ------------------------------------------------------------------------------------------------ bootstrap
class Panel:
    """Aligned per-episode matrices (patients x seeds) for every arm and rule on one patient set / condition."""

    def __init__(self, ep: pd.DataFrame, groups: dict[str, str], rules: list[str], cols=("tumour_control",
                                                                                            "dsn_days")):
        self.cols = cols
        idx = None
        piv = {}
        for L, g in groups.items():
            e = ep[ep.group == g]
            if e.empty:
                continue
            piv[L] = {c: e.pivot_table(index=KEY, columns="seed", values=c) for c in cols}
            i = piv[L][cols[0]].dropna().index
            idx = i if idx is None else idx.intersection(i)
        rp = {}
        for r in rules:
            e = ep[ep.group == r].set_index(KEY)
            if e.empty:
                continue
            rp[r] = e
            idx = e.index if idx is None else idx.intersection(e.index)
        idx = idx.sort_values()
        self.index = idx
        self.arms = {L: {c: p[c].loc[idx].to_numpy() for c in cols} for L, p in piv.items()}
        self.rules = {r: {c: e.loc[idx, c].to_numpy() for c in cols} for r, e in rp.items()}
        pats = idx.get_level_values(0)
        self.rows_of = [np.where(pats == p)[0] for p in pats.unique()]

    def resample(self, rng):
        return np.concatenate([self.rows_of[i] for i in rng.integers(0, len(self.rows_of), len(self.rows_of))])


def _line(rr, lo, hi, d):
    (t0, d0), (t1, d1) = rr[lo], rr[hi]
    return t0 + (d - d0) * (t1 - t0) / (d1 - d0)


def _metrics(panel: Panel, rows, seeds, slope_scale: float = 1.0) -> dict:
    lev = {}
    for L, m in panel.arms.items():
        s = slice(None) if seeds is None else seeds[L]
        lev[L] = (m["tumour_control"][rows][:, s].mean(), m["dsn_days"][rows][:, s].mean())
    rr = {r: (v["tumour_control"][rows].mean(), v["dsn_days"][rows].mean()) for r, v in panel.rules.items()}
    if RULE in rr:
        lev["D"] = rr[RULE]
    out = {}
    for L, (tc, ds) in lev.items():
        out[f"{L}:tc"], out[f"{L}:dsn"] = tc, ds
        for fname, (lo, hi) in FRONTIERS.items():
            if lo in rr and hi in rr:
                if fname == "titrate" and slope_scale != 1.0:
                    (t0, d0), (t1, d1) = rr[lo], rr[hi]
                    out[f"{L}:adj"] = tc - (t0 + (ds - d0) * slope_scale * (t1 - t0) / (d1 - d0))
                else:
                    out[f"{L}:adj" if fname == "titrate" else f"{L}:adj_{fname}"] = tc - _line(rr, lo, hi, ds)
    for name, x, y in CONTRASTS:
        if x in lev and y in lev:
            out[f"{name}:dtc"] = lev[x][0] - lev[y][0]
            out[f"{name}:ddsn"] = lev[x][1] - lev[y][1]
            for suf in ("adj", "adj_taper", "adj_fixed"):
                if f"{x}:{suf}" in out and f"{y}:{suf}" in out:
                    out[f"{name}:d{suf}"] = out[f"{x}:{suf}"] - out[f"{y}:{suf}"]
    return out


def boot(panel: Panel, n: int, rng, slope_scale: float = 1.0) -> pd.DataFrame:
    allr = np.arange(len(panel.index))
    point = _metrics(panel, allr, None, slope_scale)
    reps = []
    for _ in range(n):
        rows = panel.resample(rng)
        seeds = {L: rng.integers(0, m["tumour_control"].shape[1], m["tumour_control"].shape[1])
                 for L, m in panel.arms.items()}
        reps.append(_metrics(panel, rows, seeds, slope_scale))
    R = pd.DataFrame(reps)
    out = []
    for k, v in point.items():
        lo, hi = np.nanpercentile(R[k], [2.5, 97.5])
        out.append({"metric": k, "point": v, "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def _fmt(p, lo, hi, d=3):
    return f"{p:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="results/v2rl/coordinated_k10/eval")
    ap.add_argument("--out", default="results/v2rl/coordinated_k10/report")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--runs-root-a", default="results/v2rl/pilot")
    ap.add_argument("--runs-root-b", default="results/v2rl/pilot")
    ap.add_argument("--runs-root-c", default="results/v2rl/coordinated_k10")
    ap.add_argument("--intervention", nargs="*", default=["results/v2rl/coordinated_k10/intervention"])
    a = ap.parse_args()
    a.runs_root = {"A": a.runs_root_a, "B": a.runs_root_b, "C": a.runs_root_c}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261115)
    ep = pd.read_csv(Path(a.eval) / "episodes.csv", low_memory=False)
    vis = pd.read_csv(Path(a.eval) / "visits.csv.gz", low_memory=False)
    rules = sorted(ep[ep.kind != "agent"].group.unique())
    # susceptibility thirds (analysis label only; DSN under fixed 100 mg/m^2, same patient x ANC model, clean)
    su = {}
    for src in ("report", "confirm"):
        f = ep[(ep.source == src) & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
        su[src] = pd.qcut(f.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("tert")

    # ------------------------------------------------ 1. levels and contrasts (pooled and by ANC model)
    rows = []
    for (src, noise), e in ep.groupby(["source", "noise"]):
        for ckpt in ("best", "last"):
            if ckpt == "last" and src != "report":
                continue
            groups = {L: (g if ckpt == "best" else f"{g}@last") for L, g in GROUPS.items()}
            for anc in ["all", *ANC]:
                ee = e if anc == "all" else e[e.anc_set == anc]
                pnl = Panel(ee, groups, rules)
                b = boot(pnl, a.boot if anc == "all" else 500, rng)
                b = b.assign(source=src, noise=noise, ckpt=ckpt, anc_set=anc)
                rows.append(b)
    res = pd.concat(rows)
    res.to_csv(out / "levels_and_contrasts.csv", index=False, float_format="%.5g")
    # frontier slope sensitivity (primary condition only)
    prim = ep[(ep.source == "report") & (ep.noise == "clean")]
    sens = []
    for sc in (0.5, 1.0, 1.5):
        b = boot(Panel(prim, GROUPS, rules), 1000, rng, slope_scale=sc)
        sens.append(b[b.metric.str.endswith(":dadj")].assign(slope_scale=sc))
    pd.concat(sens).to_csv(out / "frontier_slope_sensitivity.csv", index=False, float_format="%.5g")

    # ------------------------------------------------ 2. susceptibility thirds (paired), tolerant subgroup
    trows = []
    for src in ("report", "confirm"):
        for noise in ("clean", "medium"):
            e = ep[(ep.source == src) & (ep.noise == noise)].join(su[src], on=KEY)
            for t in ("zero-tox", "mid", "high"):
                pnl = Panel(e[e.tert == t], GROUPS, rules, cols=("tumour_control", "dsn_days", "cum_dose"))
                b = boot(pnl, 1000, rng)
                # cumulative dose contrasts
                lev = {L: m["cum_dose"].mean() for L, m in pnl.arms.items()}
                lev["D"] = pnl.rules[RULE]["cum_dose"].mean() if RULE in pnl.rules else np.nan
                b = b.assign(source=src, noise=noise, tert=t)
                for L, v in lev.items():
                    b = pd.concat([b, pd.DataFrame([{"metric": f"{L}:cum_dose", "point": v, "lo": np.nan,
                                                     "hi": np.nan, "source": src, "noise": noise, "tert": t}])])
                trows.append(b)
    pd.concat(trows).to_csv(out / "susceptibility_thirds.csv", index=False, float_format="%.5g")
    # cumulative-dose contrast with CI in the zero-toxicity third (hierarchical bootstrap)
    e = ep[(ep.source == "report") & (ep.noise == "clean")].join(su["report"], on=KEY)
    z = e[e.tert == "zero-tox"]
    pnl = Panel(z, GROUPS, rules, cols=("cum_dose", "dsn_days"))
    reps = []
    for _ in range(2000):
        r_ = pnl.resample(rng)
        s_ = {L: rng.integers(0, m["cum_dose"].shape[1], m["cum_dose"].shape[1]) for L, m in pnl.arms.items()}
        reps.append({f"{x}-{y}": pnl.arms[x]["cum_dose"][r_][:, s_[x]].mean() - (
            pnl.arms[y]["cum_dose"][r_][:, s_[y]].mean() if y in pnl.arms else pnl.rules[RULE]["cum_dose"][r_].mean())
            for _, x, y in CONTRASTS})
    R = pd.DataFrame(reps)
    pd.DataFrame([{"contrast": c, "point": (pnl.arms[c.split("-")[0]]["cum_dose"].mean() - (
        pnl.arms[c.split("-")[1]]["cum_dose"].mean() if c.split("-")[1] in pnl.arms else
        pnl.rules[RULE]["cum_dose"].mean())), "lo": np.percentile(R[c], 2.5), "hi": np.percentile(R[c], 97.5)}
        for c in R.columns]).to_csv(out / "zero_tox_cum_dose_contrasts.csv", index=False, float_format="%.5g")

    # ------------------------------------------------ 3. compliance by seed and ANC model; best vs last
    comp = []
    for (src, noise, grp), g in ep[ep.kind == "agent"].groupby(["source", "noise", "group"]):
        for seed, gs in g.groupby("seed"):
            r = {"source": src, "noise": noise, "group": grp, "seed": seed, "tc": gs.tumour_control.mean(),
                 "dsn": gs.dsn_days.mean(), "meets_kappa": gs.dsn_days.mean() <= KAPPA,
                 "pct_episodes_gt_kappa": 100 * (gs.dsn_days > KAPPA).mean(), "cum_dose": gs.cum_dose.mean(),
                 "requested_holds": gs.requested_holds.mean(), "forced_holds": gs.forced_holds.mean()}
            for anc, ga in gs.groupby("anc_set"):
                r[f"dsn_{anc}"] = ga.dsn_days.mean()
            comp.append(r)
    pd.DataFrame(comp).to_csv(out / "compliance_by_seed.csv", index=False, float_format="%.4g")

    # ------------------------------------------------ 4. dose trajectories and the two actors' recommendations
    v = vis[(vis.source == "report")].copy()
    v["arm"] = v.group.map({g: L for L, g in GROUPS.items()} | {RULE: "D"})
    v = v[v.arm.notna()].join(su["report"], on=KEY)
    v = v.sort_values(["policy", "noise", *KEY, "visit"])
    v["course"] = v.groupby(["policy", "noise", *KEY]).dose.transform(
        lambda d: (d > 0).cumsum().shift(fill_value=0)) + 1
    v["held"] = v.dose == 0
    agg = {"request": ("request", "mean"), "dose_given": ("dose", "mean"), "hold_rate": ("held", "mean"),
           "n": ("request", "size")}
    traj = v.groupby(["noise", "arm", "tert", "course"], observed=True).agg(**agg).reset_index()
    traj.to_csv(out / "dose_trajectory_by_course.csv", index=False, float_format="%.4g")
    c = v[v.arm == "C"]
    if "seq_d_tox" in c:
        cc = c.assign(onc_up=c.seq_d_adj > 0.05, onc_down=c.seq_d_adj < -0.05, adj_at_bound=c.seq_d_adj.abs() >= 19.8,
                      clipped_high=(c.seq_d_tox + c.seq_d_adj) > 100, clipped_low=(c.seq_d_tox + c.seq_d_adj) < 0)
        rec = cc.groupby(["noise", "tert", "course"], observed=True).agg(
            d_tox=("seq_d_tox", "mean"), d_adj=("seq_d_adj", "mean"), d_req=("seq_d_req", "mean"),
            pct_onc_up=("onc_up", "mean"), pct_onc_down=("onc_down", "mean"), pct_adj_at_bound=("adj_at_bound", "mean"),
            pct_clipped_high=("clipped_high", "mean"), pct_clipped_low=("clipped_low", "mean"),
            n=("seq_d_req", "size")).reset_index()
        rec.to_csv(out / "coordinated_actor_recommendations.csv", index=False, float_format="%.4g")
        cc["seed"] = cc.policy.str.extract(r"seed_(\d+)")[0]
        cc.groupby(["noise", "seed"]).agg(
            d_tox=("seq_d_tox", "mean"), d_adj=("seq_d_adj", "mean"), sd_adj=("seq_d_adj", "std"),
            pct_onc_up=("onc_up", "mean"), pct_onc_down=("onc_down", "mean"), pct_adj_at_bound=("adj_at_bound", "mean"),
            pct_clipped_high=("clipped_high", "mean"), pct_clipped_low=("clipped_low", "mean")).reset_index().to_csv(
            out / "coordinated_actor_recommendations_by_seed.csv", index=False, float_format="%.4g")
    b_ = v[v.arm == "B"]
    b_.assign(ceiling_binds=b_.ceiling < b_.oncology_proposal).groupby(["noise", "tert", "course"], observed=True).agg(
        proposal=("oncology_proposal", "mean"), ceiling=("ceiling", "mean"), request=("request", "mean"),
        pct_ceiling_binds=("ceiling_binds", "mean")).reset_index().to_csv(out / "exec_matd3_actor_recommendations.csv",
                                                                          index=False, float_format="%.4g")

    # ------------------------------------------------ 5. early treatment delays (clean and medium, report patients)
    first = v[v.dose > 0].groupby(["noise", "arm", "policy", *KEY]).visit_day.min().rename("first_dose_day")
    early = v[v.visit_day < 42].groupby(["noise", "arm", "policy", *KEY]).agg(
        early_requested_holds=("hold_reason", lambda x: (x == "below_min_dose").sum()),
        early_forced_holds=("hold_reason", lambda x: (x == "anc_below_threshold").sum()))
    ed = early.join(first).reset_index().join(su["report"], on=KEY)
    ed.groupby(["noise", "arm", "tert"], observed=True).agg(
        first_dose_day=("first_dose_day", "mean"),
        pct_first_dose_delayed=("first_dose_day", lambda x: 100 * (x > 0).mean()),
        early_requested_holds=("early_requested_holds", "mean"), early_forced_holds=("early_forced_holds", "mean")
    ).reset_index().to_csv(out / "early_delays.csv", index=False, float_format="%.4g")

    # ------------------------------------------------ 6. training dynamics (constraint optimisation)
    dyn, curves = [], []
    for L, g in GROUPS.items():
        root = Path(a.runs_root.get(L, ""))
        for s in range(5):
            run = root / g / f"seed_{s}"
            if not (run / "episodes.csv").exists():
                continue
            te = pd.read_csv(run / "episodes.csv")
            te = te[~te.warmup]
            se = pd.read_csv(run / "selection.csv")
            sf = run / "train_summary.json"
            summ = json.loads((sf if sf.exists() else run / "trainer_state.json").read_text())
            late = te[te.episode >= 1500]
            dyn.append({"arm": L, "seed": s, "best_episode": summ.get("best_episode"),
                        "final_lambda": float(np.mean(summ.get("lam", [np.nan]))),
                        "lambda_median_ep1500plus": late.lam.median(),
                        "pct_eps_lambda_lt_0.02": 100 * (late.lam < 0.02).mean(),
                        "train_dsn_ep1500plus": late.dsn_days.mean(), "train_tc_ep1500plus": late.tumour_control.mean(),
                        "train_requested_holds_ep1500plus": late.requested_holds.mean(),
                        "n_selection_evals": len(se), "n_feasible_selection_evals": int(se.sel_feasible.sum()),
                        "sel_tc_best": float(se.loc[se.episode == summ.get("best_episode"),
                                                    "sel_tumour_control"].iloc[0])
                        if (se.episode == summ.get("best_episode")).any() else np.nan,
                        "sel_tc_last": float(se.sel_tumour_control.iloc[-1]),
                        "sel_dsn_last": float(se.sel_dsn.iloc[-1])})
            te = te.assign(block=te.episode // 100)
            curves.append(te.groupby("block").agg(lam=("lam", "mean"), dsn=("dsn_days", "mean"),
                                                  tc=("tumour_control", "mean")).reset_index().assign(arm=L, seed=s))
    if dyn:
        pd.DataFrame(dyn).to_csv(out / "training_dynamics.csv", index=False, float_format="%.4g")
        cv = pd.concat(curves)
        cv.to_csv(out / "training_curves.csv", index=False, float_format="%.4g")
        fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
        for L in GROUPS:
            m = cv[cv.arm == L].groupby("block")[["lam", "dsn", "tc"]].mean()
            for ax, col in zip(axs, ("lam", "dsn", "tc")):
                ax.plot(m.index * 100, m[col], color=COLORS[L], label=NAMES[L])
        axs[0].set_title("Lagrange multiplier λ (training)")
        axs[1].set_title("training DSN (exploring policy)")
        axs[1].axhline(KAPPA, color="0.5", lw=0.8)
        axs[2].set_title("training tumour control")
        for ax in axs:
            ax.set_xlabel("episode")
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "training_dynamics.png", dpi=130)
        plt.close(fig)

    # ------------------------------------------------ 7. figures
    _figures(ep, res, traj, out, su)
    for d in a.intervention:
        if (Path(d) / "intervention_summary.csv").exists():
            _intervention_figure(Path(d), out)
    print("wrote", out)


def _intervention_figure(d: Path, out: Path) -> None:
    S = pd.read_csv(d / "intervention_summary.csv")
    subs = ["zero-tox", "mid", "high", "tolerant-looking", "severe draw seen"]
    arms = list(S.arm.unique())
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for j, tp in enumerate(("dose2", "dose4")):
        for i, (col, lab) in enumerate((("d_tc", "realised ΔTC (day 189)"), ("dQ1", "critic-predicted ΔQ1"))):
            ax = axs[i, j]
            for k, arm in enumerate(arms):
                g = S[(S.arm == arm) & (S.timepoint == tp)].set_index("subset").reindex(subs)
                x = np.arange(len(subs)) + (k - (len(arms) - 1) / 2) * 0.25
                ax.errorbar(x, g[col], yerr=[g[col] - g[f"{col}_lo"], g[f"{col}_hi"] - g[col]], fmt="o", capsize=3,
                            label=arm)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_title(f"{lab} · one dose → 100 mg/m² at the {tp[-1]}th dose" if tp == "dose4" else
                         f"{lab} · one dose → 100 mg/m² at the 2nd dose")
            ax.set_xticks(np.arange(len(subs)), subs, rotation=15)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{d.name}.png", dpi=130)
    plt.close(fig)


def _figures(ep, res, traj, out, su):
    # frontier: TC vs DSN (clean and medium, report patients, best.pt), seeds as small dots
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, noise in zip(axs, ("clean", "medium")):
        e = ep[(ep.source == "report") & (ep.noise == noise)]
        tit = e[e.group.str.startswith("tuned_titrate")].groupby("group")[["dsn_days", "tumour_control"]].mean()
        tit = tit.sort_values("dsn_days")
        ax.plot(tit.dsn_days, tit.tumour_control, "k--o", ms=4, label="tuned ANC titration (κ5–20)")
        for fam, mk in (("tuned_taper", "s"), ("tuned_fixed", "^")):
            f = e[e.group.str.startswith(fam)].groupby("group")[["dsn_days", "tumour_control"]].mean().sort_values(
                "dsn_days")
            ax.plot(f.dsn_days, f.tumour_control, ":", marker=mk, color="0.6", ms=4,
                    label=fam.replace("tuned_", "tuned "))
        for L, g in GROUPS.items():
            s = e[e.group == g].groupby("seed")[["dsn_days", "tumour_control"]].mean()
            ax.scatter(s.dsn_days, s.tumour_control, color=COLORS[L], alpha=0.45, s=18)
            ax.scatter(s.dsn_days.mean(), s.tumour_control.mean(), color=COLORS[L], marker="D", s=90, edgecolor="k",
                       label=NAMES[L], zorder=5)
        ax.axvline(KAPPA, color="0.5", lw=0.8)
        ax.set_title(f"{noise} observations · validation 100–199 · best.pt")
        ax.set_xlabel("mean DSN (days)")
        ax.set_xlim(0, 17)
    axs[0].set_ylabel("tumour control  −log(SLD189/SLD0)")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=130)
    plt.close(fig)
    # dose by course and susceptibility third (clean)
    t = traj[(traj.noise == "clean") & (traj.course <= 8)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, tert in zip(axs, ("zero-tox", "mid", "high")):
        for L in ("A", "B", "C", "D"):
            s = t[(t.arm == L) & (t.tert == tert)]
            ax.plot(s.course, s.dose_given, "-o", color=COLORS[L], ms=4, label=NAMES[L])
        ax.set_title(f"{tert} third · administered dose (clean)")
        ax.set_xlabel("course")
    axs[0].set_ylabel("mg/m² (holds count as 0)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dose_by_course.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
