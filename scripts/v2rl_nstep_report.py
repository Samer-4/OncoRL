#!/usr/bin/env python
"""Tables and figures for the n-step critic-target study at kappa = 10 (research only).

    python scripts/v2rl_nstep_report.py --eval results/v2rl/nstep_k10/eval --out results/v2rl/nstep_k10/report

Arms: A1 TD3 n=1 (verified baseline), A3 TD3 n=3, C1 coordinated MATD3 n=1 (verified baseline), C3 coordinated MATD3
n=3, and D the tuned titrate-kappa10 rule (never re-tuned). Pre-specified primary contrasts (clean, best.pt,
validation patients 100-199), on matched-toxicity tumour control (adj) and on raw TC and DSN:
  E_TD3 = A3 - A1,  E_MAT = C3 - C1,  INT = E_MAT - E_TD3 (does coordinated MATD3 benefit more?),
  and each n=3 arm against the rule (its adj; the rule's adj is 0 by construction).
Secondary: X3 = C3 - A3, X1 = C1 - A1, medium noise, last.pt, patients 25-99, ANC models, susceptibility thirds.

Uncertainty: hierarchical bootstrap. Patients (all four ANC rows together) are resampled once per replicate and
shared by every arm and rule. Seeds are PAIRED within an algorithm (seed k of n=1 and of n=3 share initial weights
and the training-patient sequence): one draw of 5 seed indices is applied to both A1 and A3, another to C1 and C3.
An unpaired version (independent seed draws per arm) is reported as a sensitivity analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2rl_coordinated_report import Panel  # noqa: E402

GROUPS = {"A1": "td3_clean_k10", "A3": "td3-n3_clean_k10", "C1": "matd3_seq-adj20_clean_k10",
          "C3": "matd3_seq-adj20-n3_clean_k10"}
NAMES = {"A1": "TD3, n=1", "A3": "TD3, n=3", "C1": "coordinated MATD3, n=1", "C3": "coordinated MATD3, n=3",
         "D": "titrate-κ10 rule"}
PAIRS = {"A1": "A", "A3": "A", "C1": "C", "C3": "C"}  # seed-pairing families
RULE = "tuned_titrate_k10"
FRONTIERS = {"adj": ("tuned_titrate_k10", "tuned_titrate_k15"), "adj_taper": ("tuned_taper_k10", "tuned_taper_k15"),
             "adj_fixed": ("tuned_fixed_k10", "tuned_fixed_k15")}
DIFFS = [("E_TD3", "A3", "A1"), ("E_MAT", "C3", "C1"), ("X3", "C3", "A3"), ("X1", "C1", "A1")]
ANC = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
KEY = ["patient_id", "anc_set"]
COLORS = {"A1": "#9ecae1", "A3": "#08519c", "C1": "#a1d99b", "C3": "#006d2c", "D": "#555555"}
KAPPA = 10.0


def _metrics(p: Panel, rows, seeds, slope_scale: float = 1.0) -> dict:
    lev = {}
    for L, m in p.arms.items():
        s = slice(None) if seeds is None else seeds[L]
        lev[L] = (m["tumour_control"][rows][:, s].mean(), m["dsn_days"][rows][:, s].mean())
    rr = {r: (v["tumour_control"][rows].mean(), v["dsn_days"][rows].mean()) for r, v in p.rules.items()}
    if RULE in rr:
        lev["D"] = rr[RULE]
    out = {}
    for L, (tc, ds) in lev.items():
        out[f"{L}:tc"], out[f"{L}:dsn"] = tc, ds
        for name, (lo, hi) in FRONTIERS.items():
            if lo in rr and hi in rr:
                (t0, d0), (t1, d1) = rr[lo], rr[hi]
                sc = slope_scale if name == "adj" else 1.0
                out[f"{L}:{name}"] = tc - (t0 + (ds - d0) * sc * (t1 - t0) / (d1 - d0))
    stats = [k.split(":")[1] for k in out if k.startswith("A1:")]
    for name, x, y in DIFFS:
        if x in lev and y in lev:
            for st in stats:
                out[f"{name}:d{st}"] = out[f"{x}:{st}"] - out[f"{y}:{st}"]
    if all(L in lev for L in ("A1", "A3", "C1", "C3")):
        for st in stats:
            out[f"INT:d{st}"] = out[f"E_MAT:d{st}"] - out[f"E_TD3:d{st}"]
    return out


def boot(p: Panel, n: int, rng, paired: bool = True, slope_scale: float = 1.0) -> pd.DataFrame:
    point = _metrics(p, np.arange(len(p.index)), None, slope_scale)
    reps = []
    for _ in range(n):
        rows = p.resample(rng)
        fam = {}
        seeds = {}
        for L, m in p.arms.items():
            k = m["tumour_control"].shape[1]
            if paired:
                if PAIRS[L] not in fam:
                    fam[PAIRS[L]] = rng.integers(0, k, k)
                seeds[L] = fam[PAIRS[L]]
            else:
                seeds[L] = rng.integers(0, k, k)
        reps.append(_metrics(p, rows, seeds, slope_scale))
    R = pd.DataFrame(reps)
    return pd.DataFrame([{"metric": k, "point": v, "lo": np.nanpercentile(R[k], 2.5),
                          "hi": np.nanpercentile(R[k], 97.5)} for k, v in point.items()])


def _paired_boot_diff(df: pd.DataFrame, col: str, x: str, y: str, n: int, rng) -> tuple[float, float, float]:
    """mean(col | arm x) - mean(col | arm y) on the same patients; patients resampled, seeds paired by index."""
    piv = {a: df[df.arm == a].pivot_table(index=KEY, columns="seed", values=col) for a in (x, y)}
    idx = piv[x].index.intersection(piv[y].index)
    X, Y = piv[x].loc[idx].to_numpy(), piv[y].loc[idx].to_numpy()
    pats = idx.get_level_values(0)
    groups = [np.where(pats == q)[0] for q in pats.unique()]
    point = np.nanmean(X) - np.nanmean(Y)
    reps = []
    for _ in range(n):
        r = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        s = rng.integers(0, X.shape[1], X.shape[1])
        sy = s if PAIRS.get(x) == PAIRS.get(y) else rng.integers(0, Y.shape[1], Y.shape[1])
        reps.append(np.nanmean(X[np.ix_(r, s)]) - np.nanmean(Y[np.ix_(r, sy)]))
    return float(point), float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="results/v2rl/nstep_k10/eval")
    ap.add_argument("--out", default="results/v2rl/nstep_k10/report")
    ap.add_argument("--intervention", default="results/v2rl/nstep_k10/intervention")
    ap.add_argument("--calibration", default="results/v2rl/nstep_k10/calibration")
    ap.add_argument("--ndiag", default="results/v2rl/nstep_k10/ndiag")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--runs-root", nargs=4, default=["results/v2rl/pilot", "results/v2rl/nstep_k10",
                                                     "results/v2rl/coordinated_k10", "results/v2rl/nstep_k10"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261116)
    ep = pd.read_csv(Path(a.eval) / "episodes.csv", low_memory=False)
    vis = pd.read_csv(Path(a.eval) / "visits.csv.gz", low_memory=False)
    rules = sorted(ep[ep.kind != "agent"].group.unique())
    su = {}
    for src in ("report", "confirm"):
        f = ep[(ep.source == src) & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
        su[src] = pd.qcut(f.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("tert")

    # ------------------------------------------------ 1. levels and contrasts
    res = []
    for (src, noise), e in ep.groupby(["source", "noise"]):
        for ckpt in ("best", "last"):
            if ckpt == "last" and src != "report":
                continue
            groups = {L: (g if ckpt == "best" else f"{g}@last") for L, g in GROUPS.items()}
            for anc in ["all", *ANC]:
                ee = e if anc == "all" else e[e.anc_set == anc]
                b = boot(Panel(ee, groups, rules), a.boot if anc == "all" else 500, rng)
                res.append(b.assign(source=src, noise=noise, ckpt=ckpt, anc_set=anc, seeds="paired"))
                if anc == "all" and src == "report" and noise == "clean" and ckpt == "best":
                    bu = boot(Panel(ee, groups, rules), a.boot, rng, paired=False)
                    res.append(bu.assign(source=src, noise=noise, ckpt=ckpt, anc_set=anc, seeds="unpaired"))
    res = pd.concat(res)
    res.to_csv(out / "levels_and_contrasts.csv", index=False, float_format="%.5g")
    # POST-HOC sensitivity (not pre-specified): runs that never produced a feasible selection checkpoint are dropped
    # together with their seed-paired partner of the same algorithm, keeping the seed pairing intact.
    never = []
    for (L, g), root in zip(GROUPS.items(), a.runs_root):
        for s_ in range(5):
            se = Path(root) / g / f"seed_{s_}" / "selection.csv"
            if se.exists() and int(pd.read_csv(se).sel_feasible.sum()) == 0:
                never.append((L, s_))
    (out / "never_feasible_runs.json").write_text(json.dumps([{"arm": L, "seed": s_} for L, s_ in never]))
    if never:
        drop = {(gname, s_) for L, s_ in never for L2, gname in GROUPS.items() if PAIRS[L2] == PAIRS[L]}
        mask = pd.Series([(g, s_) in drop or (g.replace("@last", ""), s_) in drop for g, s_ in zip(ep.group, ep.seed)],
                         index=ep.index)
        eps = ep[~mask]
        sres = []
        for (src, noise), e in eps.groupby(["source", "noise"]):
            for ckpt in ("best", "last"):
                if ckpt == "last" and src != "report":
                    continue
                groups = {L: (g if ckpt == "best" else f"{g}@last") for L, g in GROUPS.items()}
                b = boot(Panel(e, groups, rules), a.boot, rng)
                sres.append(b.assign(source=src, noise=noise, ckpt=ckpt, anc_set="all", seeds="paired",
                                     excluded=";".join(f"{g}:{s_}" for g, s_ in sorted(drop))))
        pd.concat(sres).to_csv(out / "levels_and_contrasts_sensitivity_posthoc.csv", index=False, float_format="%.5g")
    prim = ep[(ep.source == "report") & (ep.noise == "clean")]
    sens = []
    for sc in (0.5, 1.0, 1.5):
        b = boot(Panel(prim, GROUPS, rules), 1000, rng, slope_scale=sc)
        sens.append(b[b.metric.str.endswith(":dadj") | (b.metric.str.endswith(":adj") & ~b.metric.str.startswith("D"))]
                    .assign(slope_scale=sc))
    pd.concat(sens).to_csv(out / "frontier_slope_sensitivity.csv", index=False, float_format="%.5g")

    # ------------------------------------------------ 2. susceptibility thirds and tolerant dosing
    trows = []
    for noise in ("clean", "medium"):
        e = ep[(ep.source == "report") & (ep.noise == noise)].join(su["report"], on=KEY)
        for t in ("zero-tox", "mid", "high"):
            et = e[e.tert == t]
            b = boot(Panel(et, GROUPS, rules), 1000, rng)
            b = b[~b.metric.str.contains("adj")]
            cd = Panel(et, GROUPS, rules, cols=("cum_dose", "dsn_days"))
            for L, m in cd.arms.items():
                b = pd.concat([b, pd.DataFrame([{"metric": f"{L}:cum_dose", "point": m["cum_dose"].mean()}])])
            trows.append(b.assign(noise=noise, tert=t))
    pd.concat(trows).to_csv(out / "susceptibility_thirds.csv", index=False, float_format="%.5g")
    z = ep[(ep.source == "report") & (ep.noise == "clean")].join(su["report"], on=KEY)
    z = z[(z.tert == "zero-tox") & z.group.isin(GROUPS.values())].assign(
        arm=lambda d: d.group.map({g: L for L, g in GROUPS.items()}))
    zc = []
    present = set(z.arm.unique())
    for name, x, y in DIFFS:
        if not {x, y} <= present:
            continue
        for col in ("cum_dose", "tumour_control"):
            p_, lo, hi = _paired_boot_diff(z, col, x, y, 2000, rng)
            zc.append({"contrast": name, "x": x, "y": y, "metric": col, "point": p_, "lo": lo, "hi": hi})
    pd.DataFrame(zc).to_csv(out / "zero_tox_contrasts.csv", index=False, float_format="%.5g")

    # ------------------------------------------------ 3. compliance; early-cycle behaviour; dose trajectories
    comp = []
    for (src, noise, grp), g in ep[ep.kind == "agent"].groupby(["source", "noise", "group"]):
        for seed, gs in g.groupby("seed"):
            r = {"source": src, "noise": noise, "group": grp, "seed": seed, "tc": gs.tumour_control.mean(),
                 "dsn": gs.dsn_days.mean(), "meets_kappa": gs.dsn_days.mean() <= KAPPA,
                 "cum_dose": gs.cum_dose.mean(), "requested_holds": gs.requested_holds.mean()}
            for anc, ga in gs.groupby("anc_set"):
                r[f"dsn_{anc}"] = ga.dsn_days.mean()
            comp.append(r)
    pd.DataFrame(comp).to_csv(out / "compliance_by_seed.csv", index=False, float_format="%.4g")
    v = vis[vis.source == "report"].copy()
    v["arm"] = v.group.map({g: L for L, g in GROUPS.items()} | {RULE: "D"})
    v = v[v.arm.notna()].join(su["report"], on=KEY).sort_values(["policy", "noise", *KEY, "visit"])
    v["course"] = v.groupby(["policy", "noise", *KEY]).dose.transform(
        lambda d: (d > 0).cumsum().shift(fill_value=0)) + 1
    v["held"] = v.dose == 0
    traj = v.groupby(["noise", "arm", "tert", "course"], observed=True).agg(
        request=("request", "mean"), dose_given=("dose", "mean"), hold_rate=("held", "mean"),
        n=("request", "size")).reset_index()
    traj.to_csv(out / "dose_trajectory_by_course.csv", index=False, float_format="%.4g")
    first = v[v.dose > 0].groupby(["noise", "arm", "policy", *KEY]).visit_day.min().rename("first_dose_day")
    early = v[v.course <= 3].groupby(["noise", "arm", "policy", *KEY]).agg(
        dose_courses_1_3=("dose", "sum"), holds_courses_1_3=("held", "sum"))
    ed = early.join(first).reset_index().join(su["report"], on=KEY)
    ed.groupby(["noise", "arm", "tert"], observed=True).agg(
        dose_courses_1_3=("dose_courses_1_3", "mean"), holds_courses_1_3=("holds_courses_1_3", "mean"),
        pct_first_dose_delayed=("first_dose_day", lambda x: 100 * (x > 0).mean())).reset_index().to_csv(
        out / "early_cycles.csv", index=False, float_format="%.4g")

    # ------------------------------------------------ 4. critic calibration (intervention + on-policy)
    ip = Path(a.intervention) / "intervention_rows.csv"
    if ip.exists():
        iv = pd.read_csv(ip, low_memory=False)
        iv = iv[iv.eligible == True]  # noqa: E712
        crow = []
        for tp in ("dose2", "dose4"):
            for sub_kind, sub_val in (("all", None), ("susceptibility", "zero-tox"), ("observed", "tolerant-looking"),
                                      ("susceptibility", "high")):
                d = iv[iv.timepoint == tp]
                if sub_val is not None:
                    d = d[(d.susceptibility if sub_kind == "susceptibility" else d.observed_at_visit) == sub_val]
                d = d.assign(up_err=d.up_dQ1 - d.up_d_G, down_err=d.down_dQ1 - d.down_d_G,
                             rank_up=d.rank_up_vs_own_correct.astype(float),
                             rank_down=d.rank_own_vs_down_correct.astype(float),
                             rank_updown=d.rank_up_vs_down_correct.astype(float))
                for col in ("up_dQ1", "up_d_G", "up_err", "down_dQ1", "down_d_G", "down_err", "rank_up", "rank_down",
                            "rank_updown"):
                    valid = d[d.up_valid == True] if col.startswith(("up", "rank_up")) and col != "rank_updown" else (  # noqa: E712
                        d[d.down_valid == True] if col.startswith(("down", "rank_down")) else  # noqa: E712
                        d[(d.up_valid == True) & (d.down_valid == True)])  # noqa: E712
                    for name, x, y in [("level", L, None) for L in GROUPS] + [(n_, x, y) for n_, x, y in DIFFS[:2]]:
                        if y is None:
                            vv = valid[valid.arm == x][col]
                            crow.append({"timepoint": tp, "subset": sub_val or "all", "metric": col, "contrast": x,
                                         "point": vv.mean(), "lo": np.nan, "hi": np.nan, "n": len(vv)})
                        else:
                            if not ((valid.arm == x).any() and (valid.arm == y).any()):
                                continue
                            p_, lo, hi = _paired_boot_diff(valid, col, x, y, 1000, rng)
                            crow.append({"timepoint": tp, "subset": sub_val or "all", "metric": col, "contrast": name,
                                         "point": p_, "lo": lo, "hi": hi, "n": int((valid.arm == x).sum())})
        pd.DataFrame(crow).to_csv(out / "counterfactual_calibration.csv", index=False, float_format="%.5g")
    cp = Path(a.calibration) / "onpolicy_calibration.csv"
    if cp.exists():
        oc = pd.read_csv(cp)
        oc["arm"] = oc.group.map({g: L for L, g in GROUPS.items()})
        oc.groupby(["noise", "subset", "arm"])[["bias", "rmse", "pearson", "spearman", "within_visit_spearman"]].agg(
            ["mean", "min", "max"]).to_csv(out / "onpolicy_calibration_summary.csv", float_format="%.4g")

    # ------------------------------------------------ 5. training dynamics
    dyn, curves = [], []
    for (L, g), root in zip(GROUPS.items(), a.runs_root):
        for s in range(5):  # noqa: B007
            run = Path(root) / g / f"seed_{s}"
            if not (run / "train_summary.json").exists():  # completed runs only
                continue
            te = pd.read_csv(run / "episodes.csv")
            te = te[~te.warmup]
            se = pd.read_csv(run / "selection.csv")
            summ = json.loads((run / "train_summary.json").read_text())
            late = te[te.episode >= 1500]
            dyn.append({"arm": L, "seed": s, "best_episode": summ["best_episode"],
                        "lambda_median_late": late.lam.median(), "train_dsn_late": late.dsn_days.mean(),
                        "train_tc_late": late.tumour_control.mean(), "n_feasible_selection": int(se.sel_feasible.sum()),
                        "sel_tc_best": float(se.loc[se.episode == summ["best_episode"], "sel_tumour_control"].iloc[0])})
            u = pd.read_csv(run / "updates.csv")
            ub = u.assign(block=u.episode // 100).groupby("block")[["critic1_loss", "q1_mean", "target_mean"]].mean()
            cb = te.assign(block=te.episode // 100).groupby("block").agg(lam=("lam", "mean"), dsn=("dsn_days", "mean"),
                                                                         tc=("tumour_control", "mean"))
            curves.append(cb.join(ub).reset_index().assign(arm=L, seed=s))
    pd.DataFrame(dyn).to_csv(out / "training_dynamics.csv", index=False, float_format="%.4g")
    cv = pd.concat(curves) if curves else pd.DataFrame(columns=["arm", "block", "lam", "dsn", "critic1_loss",
                                                                   "q1_mean"])
    cv.to_csv(out / "training_curves.csv", index=False, float_format="%.4g")

    _figures(ep, traj, cv, out, a)
    print("wrote", out)


def _figures(ep, traj, cv, out, a):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, noise in zip(axs, ("clean", "medium")):
        e = ep[(ep.source == "report") & (ep.noise == noise)]
        tit = e[e.group.str.startswith("tuned_titrate")].groupby("group")[["dsn_days", "tumour_control"]].mean()
        tit = tit.sort_values("dsn_days")
        ax.plot(tit.dsn_days, tit.tumour_control, "k--o", ms=4, label="tuned ANC titration (κ5–20)")
        for L, g in GROUPS.items():
            s = e[e.group == g].groupby("seed")[["dsn_days", "tumour_control"]].mean()
            ax.scatter(s.dsn_days, s.tumour_control, color=COLORS[L], alpha=0.5, s=18)
            ax.scatter(s.dsn_days.mean(), s.tumour_control.mean(), color=COLORS[L], marker="D", s=90, edgecolor="k",
                       label=NAMES[L], zorder=5)
        ax.axvline(KAPPA, color="0.5", lw=0.8)
        ax.set_title(f"{noise} observations · validation 100–199 · best.pt")
        ax.set_xlabel("mean DSN (days)")
        ax.set_xlim(0, 25)
    axs[0].set_ylabel("tumour control  −log(SLD189/SLD0)")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=130)
    plt.close(fig)
    t = traj[(traj.noise == "clean") & (traj.course <= 8)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, tert in zip(axs, ("zero-tox", "mid", "high")):
        for L in ("A1", "A3", "C1", "C3", "D"):
            s = t[(t.arm == L) & (t.tert == tert)]
            ax.plot(s.course, s.dose_given, "-o", color=COLORS[L], ms=4, label=NAMES[L])
        ax.set_title(f"{tert} third · administered dose (clean)")
        ax.set_xlabel("course")
    axs[0].set_ylabel("mg/m² (holds count as 0)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dose_by_course.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    for L in GROUPS:
        m = cv[cv.arm == L].groupby("block")[["lam", "dsn", "critic1_loss", "q1_mean"]].mean()
        for ax, col in zip(axs, ("lam", "dsn", "critic1_loss", "q1_mean")):
            ax.plot(m.index * 100, m[col], color=COLORS[L], label=NAMES[L])
    for ax, ttl in zip(axs, ("λ (training)", "training DSN", "critic-1 loss", "mean Q1 on replay batches")):
        ax.set_title(ttl)
        ax.set_xlabel("episode")
    axs[1].axhline(KAPPA, color="0.5", lw=0.8)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "training_dynamics.png", dpi=130)
    plt.close(fig)
    cp = Path(a.calibration) / "onpolicy_calibration_binned.csv"
    ip = Path(a.intervention) / "intervention_summary.csv"
    if cp.exists() and ip.exists():
        b = pd.read_csv(cp)
        b["arm"] = b.group.map({g: L for L, g in GROUPS.items()})
        S = pd.read_csv(ip)
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
        for L in GROUPS:
            m = b[b.arm == L].groupby("qbin")[["q1", "G"]].mean()
            axs[0].plot(m.q1, m.G, "-o", color=COLORS[L], ms=4, label=NAMES[L])
        lim = [min(b.q1.min(), b.G.min()), max(b.q1.max(), b.G.max())]
        axs[0].plot(lim, lim, ":", color="0.5")
        axs[0].set_xlabel("critic Q1(o, π(o)) (decile mean)")
        axs[0].set_ylabel("realised return-to-go G (decile mean)")
        axs[0].set_title("on-policy calibration (clean, validation)")
        subs = ["zero-tox", "mid", "high", "tolerant-looking"]
        for j, (tag, ttl) in enumerate((("up", "dose → 100 mg/m² (2nd dose)"), ("down", "dose − 20 mg/m² (2nd dose)"))):
            ax = axs[1 + j]
            for k, L in enumerate(GROUPS):
                arm = {"A1": "A1", "A3": "A3", "C1": "C1", "C3": "C3"}[L]
                g = S[(S.arm == arm) & (S.timepoint == "dose2")].set_index("subset").reindex(subs)
                x = np.arange(len(subs)) + (k - 1.5) * 0.18
                ax.errorbar(x, g[f"{tag}_d_G"], yerr=[g[f"{tag}_d_G"] - g[f"{tag}_d_G_lo"],
                                                      g[f"{tag}_d_G_hi"] - g[f"{tag}_d_G"]], fmt="o", color=COLORS[L],
                            capsize=2, label=f"{NAMES[L]} realised" if j == 0 else None)
                ax.scatter(x, g[f"{tag}_dQ1"], marker="x", color=COLORS[L], s=40,
                           label=f"{NAMES[L]} critic" if j == 0 else None)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xticks(np.arange(len(subs)), subs, rotation=12)
            ax.set_title(f"realised ΔG (o) vs critic ΔQ1 (x): {ttl}")
        axs[1].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "critic_calibration.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
