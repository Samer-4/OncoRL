#!/usr/bin/env python
"""Tables and figures for the history-aware TD3 vs MATD3 study at κ = 10 (research only).

    python scripts/v2rl_history_report.py --study results/v2rl/history_k10

Reads <study>/eval/episodes.csv and visits.csv.gz (from ``v2rl_study.py history-evaluate``) and the run directories,
and writes to <study>/report/.

Pre-specified contrasts (primary: clean, best.pt, reporting patients 100-199; everything else is secondary):
  P1 = B − A  (TD3-history − TD3),  P2 = D − C  (MATD3-history − MATD3),  P3 = D − B  (MATD3-history − TD3-history).
For reference, C − A (original MATD3 − original TD3) is also shown.

Uncertainty: hierarchical bootstrap. Patients (all four ANC rows of a patient together) are resampled once per
replicate and shared by every arm and rule (paired); each learned arm's 5 seeds are resampled independently.

Matched toxicity ("frontier-adjusted" tumour control): adj(arm) = TC(arm) − F(DSN(arm)), with F the straight line
through the two tuned ANC-titration rules (κ10, κ15; parameters from the κ = 10 study, NOT re-tuned) on the same
patients. F(d) is the tumour control of the randomised mixture of the two rules whose expected DSN is d, so adj is the
tumour-control gap to an implementable rule policy at equal mean DSN. Unlike the κ = 10 report (mixture weight fixed at
its point estimate), the weight is re-estimated inside every bootstrap replicate, so DSN uncertainty enters the
interval. A contrast of adj between two arms compares them at matched toxicity. DSN outside the two rules' range is
extrapolation and is flagged.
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

ARMS = {"td3_clean_k10": "A TD3", "td3-hist_clean_k10": "B TD3-history",
        "matd3-hard_min_clean_k10": "C MATD3", "matd3-hard_min-hist_clean_k10": "D MATD3-history"}
LETTER = {v[0]: k for k, v in ARMS.items()}
CONTRASTS = [("P1", "B", "A"), ("P2", "D", "C"), ("P3", "D", "B"), ("ref", "C", "A")]
ANC = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
KEY = ["patient_id", "anc_set"]
RULE_LO, RULE_HI = "tuned_titrate_k10", "tuned_titrate_k15"
COLORS = {"A": "#1f77b4", "B": "#17becf", "C": "#d62728", "D": "#ff7f0e"}


# ------------------------------------------------------------------------------------------------ bootstrap core
class Panel:
    """Aligned per-episode matrices for one (source, noise, ckpt, ANC subset)."""

    def __init__(self, ep: pd.DataFrame, groups: dict[str, str], rules: list[str]):
        self.mats: dict[str, dict[str, np.ndarray]] = {}
        idx = None
        pivs = {}
        for letter, grp in groups.items():
            g = ep[ep.group == grp]
            if g.empty:
                continue
            pivs[letter] = {c: g.pivot_table(index=KEY, columns="seed", values=c) for c in ("tumour_control", "dsn_days")}
            i = pivs[letter]["tumour_control"].dropna().index
            idx = i if idx is None else idx.intersection(i)
        rpiv = {}
        for r in rules:
            g = ep[ep.group == r].set_index(KEY)
            if g.empty:
                continue
            rpiv[r] = g
            idx = g.index if idx is None else idx.intersection(g.index)
        idx = idx.sort_values()
        self.index = idx
        for letter, p in pivs.items():
            self.mats[letter] = {c: p[c].loc[idx].to_numpy() for c in p}
        self.rules = {r: {c: g.loc[idx, c].to_numpy() for c in ("tumour_control", "dsn_days")} for r, g in rpiv.items()}
        pats = idx.get_level_values(0)
        self.rows_of = [np.where(pats == p)[0] for p in pats.unique()]

    def resample(self, rng):
        p = rng.integers(0, len(self.rows_of), len(self.rows_of))
        return np.concatenate([self.rows_of[i] for i in p])


def _stats(panel: Panel, rows, seeds: dict[str, np.ndarray] | None):
    out = {}
    for letter, m in panel.mats.items():
        s = slice(None) if seeds is None else seeds[letter]
        tc = m["tumour_control"][rows][:, s].mean()
        ds = m["dsn_days"][rows][:, s].mean()
        out[letter] = (tc, ds)
    rr = {r: (v["tumour_control"][rows].mean(), v["dsn_days"][rows].mean()) for r, v in panel.rules.items()}
    return out, rr


def _adj(tc, ds, rr):
    (t0, d0), (t1, d1) = rr[RULE_LO], rr[RULE_HI]
    return tc - (t0 + (ds - d0) * (t1 - t0) / (d1 - d0))


def boot_panel(panel: Panel, n: int, rng) -> pd.DataFrame:
    """Point estimates and 95% CIs for every arm level, adj, and contrast (raw ΔTC, ΔDSN, Δadj)."""
    all_rows = np.arange(len(panel.index))

    def metrics(arms, rr):
        m = {}
        for L, (tc, ds) in arms.items():
            m[f"{L}:tc"], m[f"{L}:dsn"] = tc, ds
            if RULE_LO in rr and RULE_HI in rr:
                m[f"{L}:adj"] = _adj(tc, ds, rr)
        for name, x, y in CONTRASTS:
            if x in arms and y in arms:
                m[f"{name}:dtc"] = arms[x][0] - arms[y][0]
                m[f"{name}:ddsn"] = arms[x][1] - arms[y][1]
                if f"{x}:adj" in m:
                    m[f"{name}:dadj"] = m[f"{x}:adj"] - m[f"{y}:adj"]
        return m

    point = metrics(*_stats(panel, all_rows, None))
    reps = []
    for _ in range(n):
        rows = panel.resample(rng)
        seeds = {L: rng.integers(0, m["tumour_control"].shape[1], m["tumour_control"].shape[1])
                 for L, m in panel.mats.items()}
        reps.append(metrics(*_stats(panel, rows, seeds)))
    rep = pd.DataFrame(reps)
    rr_pt = _stats(panel, all_rows, None)[1]
    out = []
    for k, v in point.items():
        lo, hi = np.percentile(rep[k], [2.5, 97.5])
        r = {"metric": k, "point": v, "lo": lo, "hi": hi}
        if k.endswith(":adj") and RULE_LO in rr_pt:
            d = point[k.replace(":adj", ":dsn")]
            r["extrapolated"] = not (rr_pt[RULE_LO][1] <= d <= rr_pt[RULE_HI][1])
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default="results/v2rl/history_k10")
    ap.add_argument("--orig", default="results/v2rl/pilot")
    ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    study = Path(a.study)
    out = study / "report"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261115)
    ep = pd.read_csv(study / "eval" / "episodes.csv", low_memory=False)
    ep["ablate"] = ep["ablate"].fillna("")
    vis = pd.read_csv(study / "eval" / "visits.csv.gz", low_memory=False)
    vis["seed"] = vis.policy.str.extract(r"seed_(\d+)")[0].astype(float)
    kappa = a.kappa

    # ---------------------------------------------------------------- 1. levels and contrasts
    lev_rows, con_rows = [], []
    for (src, noise), e in ep[ep.ablate == ""].groupby(["source", "noise"]):
        for ckpt in ("best", "last"):
            groups = {L: (g if ckpt == "best" else f"{g}@last") for L, g in LETTER.items()}
            if ckpt == "last" and src != "report":
                continue
            for anc in ["all", *ANC]:
                ee = e if anc == "all" else e[e.anc_set == anc]
                panel = Panel(ee, groups, [RULE_LO, RULE_HI])
                if not panel.mats:
                    continue
                b = boot_panel(panel, a.boot if anc == "all" else max(500, a.boot // 4), rng)
                b[["thing", "stat"]] = b.metric.str.split(":", expand=True)
                for _, r in b.iterrows():
                    row = {"source": src, "noise": noise, "ckpt": ckpt, "anc_set": anc, "stat": r.stat,
                           "point": r.point, "lo": r.lo, "hi": r.hi}
                    if r.thing in panel.mats:
                        row["arm"] = ARMS[LETTER[r.thing]]
                        if r.stat == "adj":
                            row["extrapolated"] = r.get("extrapolated")
                        lev_rows.append(row)
                    else:
                        name = r.thing
                        x, y = next((x, y) for n_, x, y in CONTRASTS if n_ == name)
                        row.update(contrast=name, x=ARMS[LETTER[x]], y=ARMS[LETTER[y]])
                        con_rows.append(row)
    lev = pd.DataFrame(lev_rows)
    con = pd.DataFrame(con_rows)
    lev.to_csv(out / "arm_levels.csv", index=False, float_format="%.4g")
    con.to_csv(out / "contrasts.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 2. compliance and secondary outcomes
    main_ep = ep[(ep.ablate == "")]
    comp = []
    for (src, noise, grp), g in main_ep.groupby(["source", "noise", "group"]):
        base = grp.replace("@last", "")
        if base not in ARMS and not grp.startswith(("tuned_titrate", "fixed_100", "no_treatment", "nadir")):
            continue
        name = ARMS.get(base, grp) + ("@last" if grp.endswith("@last") else "")
        for anc in ["all", *ANC]:
            gg = g if anc == "all" else g[g.anc_set == anc]
            r = {"source": src, "noise": noise, "policy": name, "anc_set": anc, "tumour_control": gg.tumour_control.mean(),
                 "dsn": gg.dsn_days.mean(), "pct_episodes_dsn_gt_kappa": 100 * (gg.dsn_days > kappa).mean(),
                 "pct_prolonged_gt7d": 100 * gg.prolonged_severe.mean(), "cum_dose": gg.cum_dose.mean(),
                 "n_doses": gg.n_doses.mean(), "forced_holds": gg.forced_holds.mean(),
                 "requested_holds": gg.requested_holds.mean(), "pct_progression": 100 * gg.progression_obs.mean()}
            if base in ARMS:
                sd = gg.groupby("seed").dsn_days.mean()
                st = gg.groupby("seed").tumour_control.mean()
                r.update(seeds_mean_dsn_le_kappa=int((sd <= kappa).sum()), n_seeds=int(sd.size),
                         seed_tc_sd=st.std(), seed_dsn_sd=sd.std(),
                         **{f"seed{int(s)}_dsn": v for s, v in sd.items()},
                         **{f"seed{int(s)}_tc": v for s, v in st.items()})
            comp.append(r)
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "outcomes_and_compliance.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 3. actor control, doses and holds (best.pt)
    v = vis[vis.group.isin(ARMS) & (vis.source == "report")].copy()
    v["arm"] = v.group.map(ARMS)
    mat = v[v.ceiling.notna()].copy()
    mat["tox_controls"] = mat.ceiling < mat.oncology_proposal
    mat["onc_controls"] = mat.oncology_proposal < mat.ceiling
    mat["tie"] = mat.oncology_proposal == mat.ceiling
    mat["nonforced"] = mat.hold_reason != "anc_below_threshold"
    ac = []
    for keys, g in mat.groupby(["noise", "arm"]):
        for anc in ["all", *ANC]:
            gg = g if anc == "all" else g[g.anc_set == anc]
            nf = gg[gg.nonforced]
            ps = nf.groupby("seed").tox_controls.mean()
            ac.append({"noise": keys[0], "arm": keys[1], "anc_set": anc,
                       "pct_tox_controls": 100 * nf.tox_controls.mean(), "pct_onc_controls": 100 * nf.onc_controls.mean(),
                       "pct_tie": 100 * nf.tie.mean(), "pct_tox_controls_seed_min": 100 * ps.min(),
                       "pct_tox_controls_seed_max": 100 * ps.max(),
                       "mean_gap_mg": (nf.oncology_proposal - nf.ceiling).abs().mean(),
                       **{f"pct_tox_controls_seed{int(s)}": 100 * x for s, x in ps.items()}})
    pd.DataFrame(ac).to_csv(out / "actor_control.csv", index=False, float_format="%.4g")
    by_visit = (mat[mat.nonforced].groupby(["noise", "arm", "visit"]).tox_controls.mean().mul(100)
                .rename("pct_tox_controls").reset_index())
    by_visit.to_csv(out / "actor_control_by_visit.csv", index=False, float_format="%.4g")

    v["day_bin"] = (v.visit_day // 21 * 21).astype(int)  # 21-day windows (holds shift visits by 7 d)
    traj = v.groupby(["noise", "arm", "day_bin"]).agg(request=("request", "mean"), dose_given=("dose", "mean"),
                                                       hold_rate=("held", "mean"), n=("request", "size")).reset_index()
    traj.to_csv(out / "dose_trajectory.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 4. adaptation to patient-specific toxicity
    clean_rep = main_ep[(main_ep.source == "report") & (main_ep.noise == "clean")]
    susc = clean_rep[clean_rep.group == "fixed_100"].set_index(KEY).dsn_days.rename("susc")  # policy-independent
    tert = pd.qcut(susc.rank(method="first"), 3, labels=["low", "mid", "high"]).rename("tertile")
    ad = []
    for grp, arm in ARMS.items():
        for noise in ("clean", "medium"):
            g = main_ep[(main_ep.group == grp) & (main_ep.source == "report") & (main_ep.noise == noise)]
            g = g.join(tert, on=KEY).join(susc, on=KEY)
            for t, gt in g.groupby("tertile", observed=True):
                ad.append({"noise": noise, "arm": arm, "tertile": t, "tumour_control": gt.tumour_control.mean(),
                           "dsn": gt.dsn_days.mean(), "cum_dose": gt.cum_dose.mean(),
                           "pct_dsn_gt_kappa": 100 * (gt.dsn_days > kappa).mean(),
                           "forced_holds": gt.forced_holds.mean()})
            # individualisation: within-ANC-model Spearman correlation of cumulative dose with susceptibility
            rho = [gg.groupby("seed").apply(lambda x: x.cum_dose.rank().corr(x.susc.rank())).mean()
                   for _, gg in g.groupby("anc_set")]
            sd = [gg.groupby("seed").cum_dose.std().mean() for _, gg in g.groupby("anc_set")]
            ad.append({"noise": noise, "arm": arm, "tertile": "all", "spearman_cumdose_vs_susc": float(np.mean(rho)),
                       "within_model_sd_cum_dose": float(np.mean(sd))})
    adapt = pd.DataFrame(ad)
    # tertile contrasts (raw, paired, hierarchical) for P1/P2/P3
    tc_rows = []
    for noise in ("clean", "medium"):
        e = main_ep[(main_ep.source == "report") & (main_ep.noise == noise)].join(tert, on=KEY)
        for t in ("low", "mid", "high"):
            panel = Panel(e[e.tertile == t], LETTER, [RULE_LO, RULE_HI])
            b = boot_panel(panel, 1000, rng)
            for name, x, y in CONTRASTS[:3]:
                rr = {s: b[b.metric == f"{name}:{s}"].iloc[0] for s in ("dtc", "ddsn")}
                tc_rows.append({"noise": noise, "tertile": t, "contrast": name, "dtc": rr["dtc"].point,
                                "dtc_lo": rr["dtc"].lo, "dtc_hi": rr["dtc"].hi, "ddsn": rr["ddsn"].point,
                                "ddsn_lo": rr["ddsn"].lo, "ddsn_hi": rr["ddsn"].hi})
    pd.DataFrame(tc_rows).to_csv(out / "adaptation_tertile_contrasts.csv", index=False, float_format="%.4g")
    # responsiveness: dose request change after a course vs that course's measured nadir depth (per seed slope)
    rs = []
    for (noise, arm), g in v[v.obs_n_doses_frac > 0].groupby(["noise", "arm"]):
        g = g.assign(change=g.request - 100 * g.obs_last_dose_frac)
        slopes, slopes_min = [], []
        for _, gs in g.groupby("seed"):
            slopes.append(np.polyfit(gs.obs_toxh_depth_last, gs.change, 1)[0])
            slopes_min.append(np.polyfit(np.log(np.maximum(gs.obs_tox_min_anc_course * 5, 1e-3)), gs.change, 1)[0])
        rs.append({"noise": noise, "arm": arm, "slope_change_per_unit_log_depth": np.mean(slopes),
                   "slope_seed_min": np.min(slopes), "slope_seed_max": np.max(slopes),
                   "slope_change_per_unit_log_course_min": np.mean(slopes_min),
                   "mean_change_after_severe_draw": g[g.obs_tox_n_below_severe_course > 0].change.mean(),
                   "mean_change_no_severe_draw": g[g.obs_tox_n_below_severe_course == 0].change.mean()})
    pd.DataFrame(rs).to_csv(out / "adaptation_responsiveness.csv", index=False, float_format="%.4g")
    adapt.to_csv(out / "adaptation_tertiles.csv", index=False, float_format="%.4g")

    # ablations: agent − ablated variant (clean, reporting, best.pt), paired by episode and seed
    ab = []
    clean = ep[(ep.source == "report") & (ep.noise == "clean")]
    for grp, arm in ARMS.items():
        full = clean[(clean.group == grp)].set_index([*KEY, "seed"])
        for abl in ("tox", "onc", "hist"):
            vv = clean[clean.group == f"{grp}|no-{abl}"].set_index([*KEY, "seed"])
            if vv.empty:
                continue
            r = {"arm": arm, "ablation": abl}
            for col, tag in (("tumour_control", "dtc"), ("dsn_days", "ddsn")):
                d = (full[col] - vv[col]).rename("d").reset_index()
                panel_d = d.pivot_table(index=KEY, columns="seed", values="d")
                pats = panel_d.index.get_level_values(0)
                rows_of = [np.where(pats == p)[0] for p in pats.unique()]
                m = panel_d.to_numpy()
                est = [m[np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])][
                    :, rng.integers(0, m.shape[1], m.shape[1])].mean() for _ in range(1000)]
                r.update({f"full_minus_ablated_{tag}": m.mean(), f"{tag}_lo": np.percentile(est, 2.5),
                          f"{tag}_hi": np.percentile(est, 97.5)})
            ab.append(r)
    pd.DataFrame(ab).to_csv(out / "ablations.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 5. checkpoint-selection audit
    au = []
    for grp, arm in ARMS.items():
        root = (study if "-hist" in grp else Path(a.orig)) / grp
        for sd in sorted(root.glob("seed_*")):
            s = int(sd.name.split("_")[1])
            sel = pd.read_csv(sd / "selection.csv")
            summ = json.loads((sd / "train_summary.json").read_text())
            best = sel[sel.episode == summ["best_episode"]].iloc[0]
            r = {"arm": arm, "seed": s, "best_episode": summ["best_episode"], "sel_tc_best": best.sel_tumour_control,
                 "sel_dsn_best": best.sel_dsn, "sel_tc_last": sel.iloc[-1].sel_tumour_control,
                 "sel_dsn_last": sel.iloc[-1].sel_dsn, "n_feasible_evals": int(sel.sel_feasible.sum()),
                 "final_lambda": float(np.mean(summ["lam"]))}
            for ck, gname in (("best", grp), ("last", f"{grp}@last")):
                g = ep[(ep.group == gname) & (ep.source == "report") & (ep.noise == "clean") & (ep.ablate == "")
                       & (ep.seed == s)]
                r[f"report_tc_{ck}"], r[f"report_dsn_{ck}"] = g.tumour_control.mean(), g.dsn_days.mean()
            au.append(r)
    pd.DataFrame(au).to_csv(out / "checkpoint_audit.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, noise in zip(axes, ("clean", "medium")):
        e = main_ep[(main_ep.source == "report") & (main_ep.noise == noise)]
        tun = e[e.group.str.startswith("tuned_titrate")].groupby("group")[["dsn_days", "tumour_control"]].mean()
        tun = tun.sort_values("dsn_days")
        ax.plot(tun.dsn_days, tun.tumour_control, "k--o", ms=4, label="tuned ANC titration (κ5-20)")
        for grp, arm in ARMS.items():
            g = e[e.group == grp].groupby("seed")[["dsn_days", "tumour_control"]].mean()
            ax.scatter(g.dsn_days, g.tumour_control, color=COLORS[arm[0]], alpha=0.45, s=18)
            ax.scatter(g.dsn_days.mean(), g.tumour_control.mean(), color=COLORS[arm[0]], s=90, marker="D",
                       edgecolor="k", label=arm)
        ax.axvline(kappa, color="grey", lw=0.8)
        ax.set_title(f"{noise} observations · validation 100-199")
        ax.set_xlabel("mean DSN (days)")
    axes[0].set_ylabel("tumour control −log(SLD189/SLD0)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=130)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    t = traj[traj.noise == "clean"]
    for arm, g in t.groupby("arm"):
        axes[0].plot(g.day_bin, g.request, marker="o", color=COLORS[arm[0]], label=arm)
        axes[1].plot(g.day_bin, 100 * g.hold_rate, marker="o", color=COLORS[arm[0]], label=arm)
    axes[0].set(title="mean requested dose (clean)", xlabel="visit day (21-d bins)", ylabel="mg/m²")
    axes[1].set(title="% visits held (clean)", xlabel="visit day (21-d bins)", ylabel="%")
    axes[0].legend(fontsize=8)
    bv = by_visit[by_visit.noise == "clean"]
    for arm, g in bv.groupby("arm"):
        axes[2].plot(g.visit, g.pct_tox_controls, marker="o", color=COLORS[arm[0]], label=arm)
    axes[2].set(title="MATD3: % visits where toxicity ceiling binds (clean)", xlabel="visit index", ylabel="%")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "doses_and_control.png", dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
