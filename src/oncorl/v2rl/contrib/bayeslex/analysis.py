"""Statistics, tables and figures of the Bayesian lexicographic study (spec §8-§11; research only; simulated patients).

Canonical estimators (``extbench.stats``: hierarchical patient x seed bootstrap with the canonical random-number
order, seed-level t, both-intervals calling). Every learned arm is its own seed family (independent training runs);
deterministic rules are replicated over the five seed labels. Secondary metrics that the panel does not carry
(P(DSN > 10), cumulative dose) are estimated by the same panel machinery with the metric in the ``tumour_control``
column, so their intervals use the identical bootstrap and seed-level t.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from oncorl.v2rl.contrib.extbench import rules as XR
from oncorl.v2rl.contrib.extbench import stats as ST
from oncorl.v2rl.stats import Panel

from . import arms as AR
from . import evaluate as E
from . import frontier as FR

OUT = Path("results/studies/bayes_lex/report")
SEEDS = list(AR.SEEDS)
# the pre-registered panel (spec §2); the checkpoint-rule sensitivity arms (*_alt) are analysed in their own panel so
# that they do not change the primary panel's bootstrap random-number sequence
ORDER = ("TD3n", "LXn", "BTD3", "BLX", "RULE", "TD3c")
SENSITIVITY = ("TD3n_alt", "BTD3_alt", "BLX_alt")
SEEDED = ("TD3n", "LXn", "BTD3", "BLX", "TD3c", "TD3n_alt", "BTD3_alt", "BLX_alt")
FAMILY = 4
N_BOOT = 2000
SECONDARY = (("BLX", "TD3n"), ("LXn", "TD3n"), ("LXn", "RULE"), ("BTD3", "RULE"), ("TD3n", "RULE"),
             ("BLX", "TD3c"), ("LXn", "BTD3"))
COLORS = {"LXn": "#2a78d6", "TD3n": "#eb6834", "BLX": "#1baf7a", "BTD3": "#eda100", "TD3c": "#6250d6",
          "RULE": "#333333"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e5e0"
TOX_MARGIN_DSN, TOX_MARGIN_VIOL = 1.0, 0.05


# ------------------------------------------------------------------------------------------------ panel rows
def view(ep: pd.DataFrame, set_name: str, noise: str, frontier: list[str], order=ORDER):
    """(panel rows, present arm labels, completion table) for one set x noise."""
    d = ep[(ep.set == set_name) & (ep.noise == noise)].copy()
    d["source"] = set_name
    comp = XR.comparator_group()
    rules = d[d.arm.isin(frontier)].assign(group=lambda x: x.arm, seed=-1)
    missing = set(frontier) - set(rules.arm)
    if missing:
        return None, [], pd.DataFrame([{"set": set_name, "noise": noise, "arm": "frontier", "complete": False,
                                        "missing": ",".join(sorted(missing))}])
    n = len(rules[rules.arm == comp])
    out, present, compl = [rules], [], []
    for lab in order:
        x = rules[rules.arm == comp] if lab == "RULE" else d[d.arm == lab]
        if x.empty:
            continue
        if lab in SEEDED:
            ok = bool(x.groupby("seed").size().reindex(SEEDS).fillna(0).eq(n).all())
            rows = x.assign(group=f"arm_{lab}")
        else:
            ok = len(x) == n
            rows = ST.replicate_deterministic(x.assign(group=f"arm_{lab}"), SEEDS)
        compl.append({"set": set_name, "noise": noise, "arm": lab, "complete": ok, "rows": len(x),
                      "expected_per_seed": n})
        if ok:
            out.append(rows)
            present.append(lab)
    return pd.concat(out, ignore_index=True), present, pd.DataFrame(compl)


def panel(rows: pd.DataFrame, present, frontier, contrasts=(), tc_col=None, dsn_col=None) -> Panel:
    r = rows.copy()
    if tc_col is not None:
        r["tumour_control"] = r[tc_col].astype(float)
    if dsn_col is not None:
        r["dsn_days"] = r[dsn_col].astype(float)
    cons = [(x, y) for x, y in contrasts if x in present and y in present] or [(present[0], "D")]
    de = ST.design({lab: f"arm_{lab}" for lab in present}, {lab: lab.lower() for lab in present}, cons,
                   list(frontier), XR.comparator_group(), name="bayes_lex")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Panel(r, de)


def _augment(rows: pd.DataFrame, fixed100: pd.DataFrame | None) -> pd.DataFrame:
    r = rows.copy()
    r["viol"] = (r.dsn_days > 10.0).astype(float)
    if fixed100 is not None and len(fixed100):
        tol = fixed100.assign(tolerant=fixed100.dsn_days <= 10.0).set_index(["patient_id", "anc_set"]).tolerant
        r["tolerant"] = [bool(tol.get((p, a), False)) for p, a in zip(r.patient_id, r.anc_set)]
    return r


# ------------------------------------------------------------------------------------------------ estimators
def interaction(p: Panel, n_boot: int = N_BOOT) -> dict:
    """(BLX - LXn) - (BTD3 - TD3n) on adj: hierarchical bootstrap and Welch-type seed interval (independent arms)."""
    need = ("BLX", "LXn", "BTD3", "TD3n")
    if not all(a in p.arms for a in need):
        return {}
    point, R = ST.boot_replicates(p, n_boot)
    f = lambda d: (d["BLX:adj"] - d["LXn:adj"]) - (d["BTD3:adj"] - d["TD3n:adj"])  # noqa: E731
    est, diff = f(point), f(R)
    ps = p.per_seed()
    v = [ps[a]["adj"].to_numpy() for a in need]
    se2 = [x.var(ddof=1) / len(x) for x in v]
    se = math.sqrt(sum(se2))
    df = sum(se2) ** 2 / sum(s ** 2 / (len(x) - 1) for s, x in zip(se2, v))
    q = sps.t.ppf(0.975, df)
    mean = sum(sign * x.mean() for sign, x in zip((1, -1, -1, 1), v))
    return {"contrast": "(BLX-LXn)-(BTD3-TD3n)", "metric": "adj", "point": est,
            "boot_lo95": float(np.nanpercentile(diff, 2.5)), "boot_hi95": float(np.nanpercentile(diff, 97.5)),
            "t_lo95": mean - q * se, "t_hi95": mean + q * se}


def metric_contrasts(rows, present, frontier, contrasts, col: str, label: str) -> pd.DataFrame:
    """Contrasts of an arbitrary per-episode metric (in the tc slot) with the canonical intervals (95 %)."""
    p = panel(rows, present, frontier, contrasts, tc_col=col)
    c = ST.contrast_report(p, contrasts, N_BOOT, family_size=1)
    return c[c.metric == "tc"].assign(metric=label)


def metric_arms(rows, present, frontier, col: str, label: str) -> pd.DataFrame:
    p = panel(rows, present, frontier, tc_col=col)
    a = ST.arm_report(p, N_BOOT)
    return a[["arm", "tc", "tc_lo", "tc_hi"]].rename(columns={"tc": label, "tc_lo": f"{label}_lo",
                                                               "tc_hi": f"{label}_hi"})


def pareto(points: pd.DataFrame, x: str, y: str) -> list[str]:
    """Groups on the upper-left Pareto boundary (lower x, higher y)."""
    s = points.sort_values([x, y], ascending=[True, False])
    out, best = [], -np.inf
    for g, yy in zip(s.index, s[y]):
        if yy > best + 1e-12:
            out.append(g)
            best = yy
    return out


# ------------------------------------------------------------------------------------------------ one view
def analyse(ep: pd.DataFrame, set_name: str, noise: str, confirmatory: bool) -> dict:
    fr = FR.frontier_rules(noise)
    rows, present, comp = view(ep, set_name, noise, fr)
    res = {"completion": comp}
    if rows is None or not present:
        return res
    fx = ep[(ep.set == set_name) & (ep.noise == noise) & (ep.arm == "FIXED100")]
    rows = _augment(rows, fx)
    cons = [c for c in AR.CONFIRMATORY if c[0] in present and c[1] in present]
    p = panel(rows, present, fr, cons + list(SECONDARY))
    arms = ST.arm_report(p, N_BOOT)
    for col, lab in (("viol", "viol_share"), ("cum_dose", "cum_dose")):
        arms = arms.merge(metric_arms(rows, present, fr, col, lab), on="arm", how="left")
    res["arms"] = arms
    res["frontier_points"] = pd.DataFrame(p.frontier_points(), columns=["tc", "dsn"]).sort_values("dsn")
    c1 = ST.contrast_report(p, cons, N_BOOT, family_size=FAMILY) if cons else pd.DataFrame()
    c1 = c1.assign(family="confirmatory" if confirmatory else "confirmatory-family (secondary view)")
    sec = [c for c in SECONDARY if c[0] in present and c[1] in present]
    c2 = ST.contrast_report(p, sec, N_BOOT, family_size=1).assign(family="secondary") if sec else pd.DataFrame()
    res["contrasts"] = pd.concat([c1, c2], ignore_index=True)
    supported = dict(zip(arms.arm, arms.supported))
    if len(res["contrasts"]):
        res["contrasts"]["claim"] = [
            (r.decision if (supported.get(r.x, True) and supported.get(r.y, True)) else
             "withheld (outside frontier support)") if r.metric == "adj" else ""
            for r in res["contrasts"].itertuples()]
    tox = [c for c in [("BLX", "LXn"), ("BTD3", "TD3n"), ("BLX", "BTD3")] if c[0] in present and c[1] in present]
    if tox:
        v = metric_contrasts(rows, present, fr, tox, "viol", "viol_share")
        dsn = res["contrasts"][(res["contrasts"].metric == "dsn") & res["contrasts"].contrast.isin(
            [f"{x}-{y}" for x, y in tox])].drop_duplicates("contrast")
        cd = metric_contrasts(rows, present, fr, tox, "cum_dose", "cum_dose")
        res["toxicity"] = pd.concat([dsn, v, cd], ignore_index=True)
        crit = {}
        for x, y in tox:
            d = dsn[dsn.contrast == f"{x}-{y}"].iloc[0]
            w = v[v.contrast == f"{x}-{y}"].iloc[0]
            crit[f"{x}-{y}"] = {"dsn_upper": max(d.boot_hi95, d.t_hi95), "viol_upper": max(w.boot_hi95, w.t_hi95),
                                "comparable_toxicity": bool(max(d.boot_hi95, d.t_hi95) < TOX_MARGIN_DSN and
                                                            max(w.boot_hi95, w.t_hi95) < TOX_MARGIN_VIOL)}
        res["toxicity_criterion"] = crit
    res["interaction"] = interaction(p)
    # matched violation rate (secondary): G through the Pareto-efficient rule points (+ comparator)
    vr = list(dict.fromkeys(FR.viol_rules(noise) + fr))
    have = [g for g in vr if g in set(ep[(ep.set == set_name) & (ep.noise == noise)].arm)]
    rr = ep[(ep.set == set_name) & (ep.noise == noise) & ep.arm.isin(have)]
    pts = rr.assign(viol=rr.dsn_days > 10).groupby("arm")[["viol", "tumour_control"]].mean()
    gv = list(dict.fromkeys(pareto(pts, "viol", "tumour_control") + [XR.comparator_group()]))
    if len(gv) >= 2:
        extra = rr[rr.arm.isin(gv) & ~rr.arm.isin(fr)].assign(group=lambda x: x.arm, seed=-1, source=set_name)
        rows_v = pd.concat([rows[~rows.group.isin(fr)], rows[rows.group.isin(gv)], _augment(extra, None)],
                           ignore_index=True)
        pv = panel(rows_v, present, gv, cons, dsn_col="viol")
        av = ST.arm_report(pv, N_BOOT)[["arm", "adj", "adj_lo", "adj_hi", "supported"]]
        res["adj_viol"] = av.rename(columns={"adj": "adj_v", "adj_lo": "adj_v_lo", "adj_hi": "adj_v_hi",
                                             "supported": "supported_v"})
        cv = ST.contrast_report(pv, cons, N_BOOT, family_size=1)
        res["contrasts_viol"] = cv[cv.metric == "adj"]
        res["viol_frontier"] = gv
    # continuity: adj against the S21 TN frontier
    tn = XR.frontier_groups()
    if set(tn) <= set(ep[(ep.set == set_name) & (ep.noise == noise)].arm):
        r_tn, pr_tn, _ = view(ep, set_name, noise, tn)
        if r_tn is not None:
            a_tn = ST.arm_report(panel(r_tn, pr_tn, tn), N_BOOT)
            res["adj_tn"] = a_tn[["arm", "adj", "adj_lo", "adj_hi", "supported"]]
    # subgroups (descriptive): tolerant = DSN <= 10 under FIXED100 on the same episode key
    if "tolerant" in rows:
        sg = []
        for flag, name in ((True, "tolerant"), (False, "sensitive")):
            sub = rows[rows.tolerant == flag]
            if sub.empty:
                continue
            for col, lab in (("tumour_control", "tc"), ("dsn_days", "dsn"), ("viol", "viol_share"),
                             ("cum_dose", "cum_dose")):
                a = metric_arms(sub, present, fr, col, lab).assign(subgroup=name, n_rows=len(
                    sub[sub.group == fr[0]]))
                sg.append(a.melt(id_vars=["arm", "subgroup", "n_rows"], var_name="stat"))
            for col, lab in (("tumour_control", "tc"), ("viol", "viol_share"), ("cum_dose", "cum_dose"),
                             ("dsn_days", "dsn")):
                cc = metric_contrasts(sub, present, fr, [c for c in [("BLX", "LXn"), ("BTD3", "TD3n"),
                                                                      ("BLX", "BTD3"), ("BLX", "RULE"),
                                                                      ("LXn", "RULE")]
                                                         if c[0] in present and c[1] in present], col, lab)
                res.setdefault("subgroup_contrasts", []).append(cc.assign(subgroup=name))
        res["subgroups"] = pd.concat(sg, ignore_index=True).pivot_table(
            index=["subgroup", "arm", "n_rows"], columns="stat", values="value").reset_index()
        res["subgroup_contrasts"] = pd.concat(res["subgroup_contrasts"], ignore_index=True)
    return res


# ------------------------------------------------------------------------------------------------ prediction error
def prediction_error(set_name: str, noise: str) -> pd.DataFrame:
    rows = []
    for arm in ("BLX", "BTD3"):
        v = E.load_visits(E.OUT, arm, set_name)
        if v.empty or "pred_ln_nadir" not in v:
            continue
        v = v[(v.noise == noise) & v.pred_ln_nadir.notna()].copy()
        v["course"] = v.groupby(["seed", "patient_id", "anc_set"]).cumcount() + 1
        for sub, g in [("all", v)] + [(f"course {c}", v[v.course == c]) for c in (1, 2, 3, 4, 6, 8)]:
            if g.empty:
                continue
            per_seed = g.groupby("seed").apply(lambda x: math.sqrt(((x.pred_ln_nadir - x.true_ln_nadir) ** 2).mean()))
            sev = g.groupby("seed").apply(lambda x: (x.pred_sev - x.true_sev).abs().mean())
            q = sps.t.ppf(0.975, max(len(per_seed) - 1, 1))
            rows.append({"set": set_name, "noise": noise, "arm": arm, "subset": sub, "n": len(g),
                         "rmse_ln_nadir": per_seed.mean(), "rmse_lo": per_seed.mean() - q * per_seed.std(ddof=1) /
                         math.sqrt(len(per_seed)), "rmse_hi": per_seed.mean() + q * per_seed.std(ddof=1) /
                         math.sqrt(len(per_seed)), "mae_severe_days": sev.mean(),
                         "bias_ln_nadir": float((g.pred_ln_nadir - g.true_ln_nadir).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ run
def _save(res: dict, tag: str) -> None:
    for k, v in res.items():
        if isinstance(v, pd.DataFrame) and len(v):
            v.to_csv(OUT / f"{k}_{tag}.csv", index=False)
    j = {k: v for k, v in res.items() if isinstance(v, (dict, list)) and not isinstance(v, pd.DataFrame)}
    if j:
        (OUT / f"extras_{tag}.json").write_text(json.dumps(j, indent=2, default=float))


def run(views=(("test", "medium"), ("test", "clean"), ("test", "high"), ("test", "low"), ("validation", "medium"),
               ("validation", "clean"), ("dev", "medium")), log=print) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    ep = E.load_all(E.OUT)
    allres = {}
    for s, nz in views:
        if ep.empty or not ((ep.set == s) & (ep.noise == nz)).any():
            continue
        tag = f"{s}_{nz}"
        log(f"analysing {tag}")
        res = analyse(ep, s, nz, confirmatory=(s, nz) == ("test", "medium"))
        pe = prediction_error(s, nz)
        if len(pe):
            res["prediction_error"] = pe
        _save(res, tag)
        allres[tag] = res
    return allres


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_training(path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for lab, group in (("TD3n", "td3n"), ("BTD3", "btd3"), ("BLX", "blx")):
        sels = []
        for s in SEEDS:
            f = AR.RUNS / group / f"seed_{s}" / "selection.csv"
            if f.exists():
                sels.append(pd.read_csv(f).assign(seed=s))
        if not sels:
            continue
        d = pd.concat(sels)
        for ax, col, ttl in zip(axes, ("sel_tumour_control", "sel_dsn", "sel_viol_share"),
                                ("selection TC", "selection mean DSN (days)", "selection P(DSN > 10)")):
            for _, g in d.groupby("seed"):
                ax.plot(g.episode + 1, g[col], color=COLORS[lab], lw=0.8, alpha=0.35)
            m = d.groupby("episode")[col].mean()
            ax.plot(m.index + 1, m.values, color=COLORS[lab], lw=2, label=lab)
            ax.set_title(ttl, fontsize=9, color=INK)
    lx = AR.XA.LXN_RUNS
    sels = [pd.read_csv(lx / f"seed_{s}" / "selection.csv").assign(seed=s) for s in SEEDS
            if (lx / f"seed_{s}" / "selection.csv").exists()]
    if sels:
        d = pd.concat(sels)
        for ax, col in zip(axes, ("sel_tumour_control", "sel_dsn", "sel_viol_share")):
            m = d.groupby("episode")[col].mean()
            ax.plot(m.index + 1, m.values, color=COLORS["LXn"], lw=2, label="LXn (frozen)")
    for ax in axes:
        _style(ax)
        ax.set_xlabel("training episode", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_tradeoff(res: dict, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    a, fp = res.get("arms"), res.get("frontier_points")
    if a is None:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(fp.dsn, fp.tc, "-", color=MUTED, lw=1.2, label="dense rule frontier")
    ax.plot(fp.dsn, fp.tc, "o", color=MUTED, ms=3)
    for r in a.itertuples():
        if r.arm.endswith("_alt"):
            continue
        c = COLORS.get(r.arm, MUTED)
        # absolute-TC intervals mostly reflect between-patient heterogeneity shared by all arms (inference uses the
        # paired contrasts), so only the DSN interval is drawn
        ax.errorbar(r.dsn, r.tc, xerr=[[r.dsn - r.dsn_lo], [r.dsn_hi - r.dsn]], fmt="o", color=c, ms=7,
                    mec="white", mew=1.2, lw=1.2, label=r.arm)
    ax.set_xlabel("mean severe-neutropenia days (DSN)", fontsize=9)
    ax.set_ylabel("tumour control (TC)", fontsize=9)
    ax.set_title(title, fontsize=10, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_forest(res: dict, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    c = res.get("contrasts")
    if c is None or c.empty:
        return
    c = c[c.metric == "adj"].drop_duplicates("contrast")
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(c) + 1.2))
    ax.axvspan(-ST.MARGIN, ST.MARGIN, color="#f2f1ec", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, r in enumerate(c.itertuples()):
        y = len(c) - i
        conf = r.family.startswith("confirmatory")
        lo, hi = (r.boot_lo_adj, r.boot_hi_adj) if conf else (r.boot_lo95, r.boot_hi95)
        ax.hlines(y, lo, hi, color=INK if conf else MUTED, lw=2)
        ax.plot(r.point, y, "o", color=INK if conf else MUTED, ms=6, mec="white", mew=1.2)
        ax.text(1.02, y, r.claim if conf else r.unadjusted_call, transform=ax.get_yaxis_transform(), fontsize=7,
                va="center", color=INK)
    ax.set_yticks(range(len(c), 0, -1))
    ax.set_yticklabels(c.contrast, fontsize=8)
    ax.set_xlabel("Δ matched-toxicity tumour control (adj); confirmatory: Bonferroni m = 4", fontsize=8)
    ax.set_title(title, fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_subgroups(res: dict, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    s = res.get("subgroups")
    if s is None or s.empty:
        return
    arms = [a for a in ("TD3n", "LXn", "BTD3", "BLX", "RULE") if a in set(s.arm)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, stat, ttl in zip(axes, ("tc", "viol_share", "cum_dose"), ("TC", "P(DSN > 10)", "cumulative dose")):
        for j, sg in enumerate(("tolerant", "sensitive")):
            for i, a in enumerate(arms):
                r = s[(s.subgroup == sg) & (s.arm == a)]
                if r.empty:
                    continue
                x = j * (len(arms) + 1) + i
                v, lo, hi = r[stat].iloc[0], r[f"{stat}_lo"].iloc[0], r[f"{stat}_hi"].iloc[0]
                ax.bar(x, v, color=COLORS.get(a, MUTED), width=0.8, label=a if j == 0 else None)
                ax.vlines(x, lo, hi, color=INK, lw=1)
        ax.set_xticks([(len(arms) - 1) / 2, len(arms) + 1 + (len(arms) - 1) / 2])
        ax.set_xticklabels(["tolerant", "sensitive"], fontsize=8)
        ax.set_title(ttl, fontsize=9, color=INK)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_prediction(pe: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    if pe is None or pe.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for arm in ("BLX", "BTD3"):
        g = pe[(pe.arm == arm) & pe.subset.str.startswith("course")]
        if g.empty:
            continue
        x = g.subset.str.split().str[1].astype(int)
        ax.errorbar(x, g.rmse_ln_nadir, yerr=[g.rmse_ln_nadir - g.rmse_lo, g.rmse_hi - g.rmse_ln_nadir], fmt="o-",
                    color=COLORS[arm], lw=1.5, ms=5, label=arm)
    ax.set_xlabel("course", fontsize=9)
    ax.set_ylabel("RMSE of ln(course nadir)", fontsize=9)
    ax.set_title("posterior predictive nadir error (test, medium)", fontsize=10, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figures(allres: dict) -> None:
    fig_training(OUT / "fig_training_curves.png")
    for tag, res in allres.items():
        fig_tradeoff(res, OUT / f"fig_tradeoff_{tag}.png", f"TC vs toxicity ({tag.replace('_', ', ')})")
        fig_forest(res, OUT / f"fig_forest_{tag}.png", f"adj contrasts ({tag.replace('_', ', ')})")
        fig_subgroups(res, OUT / f"fig_subgroups_{tag}.png", f"subgroups ({tag.replace('_', ', ')})")
    if "test_medium" in allres:
        fig_prediction(allres["test_medium"].get("prediction_error"), OUT / "fig_prediction_error.png")


# ------------------------------------------------------------------------------------------------ training diagnostics
def training_summary() -> pd.DataFrame:
    """Per run: wall time, late-training episode outcomes (last 500 episodes), gradient / critic statistics,
    filter cost and posterior statistics, checkpoint choices (spec §5 monitoring)."""
    runs = [(lab, g, s, AR.RUNS / g / f"seed_{s}") for lab, (g, _) in AR.NEW.items() for s in SEEDS]
    runs += [("LXn", "lex_noise_k10", s, AR.XA.LXN_RUNS / f"seed_{s}") for s in SEEDS]
    rows = []
    for lab, _, s, run in runs:
        if not (run / "train_summary.json").exists():
            rows.append({"arm": lab, "seed": s, "finished": False})
            continue
        summ = json.loads((run / "train_summary.json").read_text())
        ep = pd.read_csv(run / "episodes.csv")
        up = pd.read_csv(run / "updates.csv")
        late, lu = ep[ep.episode >= ep.episode.max() - 499], up[up.episode >= up.episode.max() - 499]
        r = {"arm": lab, "seed": s, "finished": True, "episodes": int(summ["episode"]),
             "wall_h": summ.get("wall_s", float("nan")) / 3600, "late_tc": late.tumour_control.mean(),
             "late_dsn": late.dsn_days.mean(), "late_viol_share": float((late.dsn_days > 10).mean()),
             "late_cum_dose": late.cum_dose.mean()}
        grad = [c for c in lu.columns if "actor_grad_norm" in c]
        crit = [c for c in lu.columns if c in ("qt1_grad_norm", "critic1_grad_norm")]
        r.update(actor_grad_norm=lu[grad[0]].mean() if grad else np.nan,
                 critic_grad_norm=lu[crit[0]].mean() if crit else np.nan,
                 act_sat_high=lu[[c for c in lu.columns if c.startswith("act_sat_high")][0]].mean(),
                 feasible_frac=lu.feasible_frac.mean() if "feasible_frac" in lu else np.nan,
                 nonfinite=bool(~np.isfinite(lu.select_dtypes("number").to_numpy()).all()))
        if "bel_filter_s" in ep:
            r.update(filter_s_per_episode=ep.bel_filter_s.mean(), resamples=ep.bel_n_resample.mean(),
                     distinct_final=ep.bel_distinct_final.mean(), ess_frac_final=ep.bel_ess_frac_final.mean(),
                     loo_share=float((ep.bel_excluded > 0).mean()))
        ch = run / "selection_choice.json"
        if ch.exists():
            c = json.loads(ch.read_text())
            r.update(pls_episode=c["pls_episode"], historical_episode=c["historical_episode"],
                     pls_reason=c["pls_reason"])
        if "lam" in summ:
            r["final_lambda"] = float(np.mean(summ["lam"]))
        rows.append(r)
    return pd.DataFrame(rows)
