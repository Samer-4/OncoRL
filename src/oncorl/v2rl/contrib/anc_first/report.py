"""Report of the ANC-first study: statistics, patient-level outcomes, diagnostics, flags, figures and trajectories.

Inputs: the saved comparator evaluation (``results/v2rl/structured_critic/online/eval``: original TD3, structured TD3,
coordinated MATD3, tuned rules, fixed 100) and the study's own evaluation parts (``eval_parts/*``), the training logs
(``runs/*``), arm D's selection and the critic probe. Statistics use the canonical package (``oncorl.v2rl.stats``:
polyline frontier, hierarchical bootstrap and seed-level t, both-intervals calling rule). Outputs are small tables,
figures and a JSON summary under ``--out``.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sps

from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table, per_seed_table

COMP = Path("results/v2rl/structured_critic/online/eval")
STUDY_FILE = Path("configs/studies/anc_first_k10.yaml")
BUDGET = 10.0
EQUIV = 0.05
N_BOOT = 2000
PRIMARY = ("LX-D", "PC-D", "SH-D", "SD-D")
VIEWS = (("report", "clean", "best"), ("report", "medium", "best"), ("confirm", "clean", "best"),
         ("confirm", "medium", "best"), ("report", "clean", "last"), ("report", "medium", "last"))
RULES = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20", "fixed_100")
ORDER = ("A1", "A2", "C1", "LX", "PC", "SC", "SH", "SD")
COLORS = dict(zip(ORDER, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")))
COLORS["D"] = "#555555"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e0"


def design() -> StudyDesign:
    return StudyDesign.from_dict(yaml.safe_load(STUDY_FILE.read_text())["statistics"]["design"])


# ------------------------------------------------------------------------------------------------ loading
def load(study: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = design()
    comp_groups = {d.arms[k] for k in ("A1", "A2", "C1")}
    comp_groups |= {g + "@last" for g in comp_groups} | set(RULES)
    ep = pd.read_csv(COMP / "episodes.csv")
    ep = ep[ep.group.isin(comp_groups) & ep.source.isin(["report", "confirm"])]
    vis = pd.read_csv(COMP / "visits.csv.gz", low_memory=False)
    vis = vis[vis.group.isin(comp_groups) & vis.source.isin(["report", "confirm"])]
    eps, viss = [ep], [vis]
    for part in sorted((study / "eval_parts").glob("*")):
        if (part / "episodes.csv").exists():
            eps.append(pd.read_csv(part / "episodes.csv"))
            viss.append(pd.read_csv(part / "visits.csv.gz", low_memory=False))
    ep, vis = pd.concat(eps, ignore_index=True), pd.concat(viss, ignore_index=True)
    vis["held"] = vis["held"].astype(str) == "True"
    return ep, vis


def view(df: pd.DataFrame, src: str, noise: str, ckpt: str) -> pd.DataFrame:
    d = df[(df.source == src) & (df.noise == noise)]
    rules = d.group.isin(RULES)
    learned = d.group.str.endswith("@last") if ckpt == "last" else ~d.group.str.contains("@")
    return d[rules | (learned & ~rules)]


def view_design(ckpt: str) -> StudyDesign:
    return design() if ckpt == "best" else design().with_group_suffix("@last")


def label_of(group: str) -> str | None:
    g = group.replace("@last", "")
    inv = {v: k for k, v in design().arms.items()}
    return inv.get(g, "D" if g == "tuned_titrate_k10" else None)


# ------------------------------------------------------------------------------------------------ statistics
def equivalence(row) -> str:
    if row.called in ("higher", "lower"):
        return row.called
    inside = (-EQUIV <= row.boot_lo and row.boot_hi <= EQUIV and -EQUIV <= row.t_lo and row.t_hi <= EQUIV)
    return f"equivalent within ±{EQUIV:g}" if inside else "inconclusive"


def stats_view(ep: pd.DataFrame, src: str, noise: str, ckpt: str):
    v = view(ep, src, noise, ckpt)
    v = v[v.group != "fixed_100"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = Panel(v, view_design(ckpt))
        boot = bootstrap(p, N_BOOT)  # one bootstrap for both tables (identical numbers; tables.py docstring)
        ct = contrast_table(p, N_BOOT, boot=boot)
        at = arm_table(p, N_BOOT, boot=boot)
        ps = per_seed_table(p)
    ct["verdict"] = ct.apply(equivalence, axis=1)
    for t in (ct, at, ps):
        t.insert(0, "view", f"{src}/{noise}/{ckpt}")
    return ct, at, ps


def bonferroni(ps: pd.DataFrame, k: int = len(PRIMARY)) -> pd.DataFrame:
    rows = []
    for c in PRIMARY:
        x = c.split("-")[0]
        a = ps[ps.arm == x].adj.to_numpy()
        if len(a) < 2:
            continue
        half = sps.t.ppf(1 - 0.05 / (2 * k), len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
        rows.append({"contrast": c, "mean_seed_adj": a.mean(), "t_lo_bonf": a.mean() - half,
                     "t_hi_bonf": a.mean() + half, "excludes_0": bool(a.mean() - half > 0 or a.mean() + half < 0)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ patient level
def visit_metrics(vis: pd.DataFrame) -> pd.DataFrame:
    """Per episode: mean |change| between consecutive administered doses, share of >= 25 mg/m² rises, reversals."""
    v = vis[~vis.held & (vis.dose > 0)].sort_values(["policy", "source", "noise", "patient_id", "anc_set", "visit"])
    g = v.groupby(["policy", "source", "noise", "patient_id", "anc_set"], sort=False)
    v = v.assign(dd=g.dose.diff())
    out = v.groupby(["policy", "source", "noise", "patient_id", "anc_set"]).agg(
        mean_abs_dchange=("dd", lambda s: s.abs().mean()), share_big_rise=("dd", lambda s: (s.dropna() >= 25).mean()))
    return out.reset_index()


def sensitivity_groups(ep: pd.DataFrame) -> pd.DataFrame:
    f = ep[ep.group == "fixed_100"][["source", "noise", "patient_id", "anc_set", "dsn_days"]]
    f = f.rename(columns={"dsn_days": "dsn_fixed100"})
    f["sensitivity"] = pd.cut(f.dsn_fixed100, [-0.1, 0.01, 15, 1e9], labels=["tolerant", "intermediate", "sensitive"])
    return f


def patient_level(ep: pd.DataFrame, vis: pd.DataFrame, src: str, noise: str, ckpt: str):
    v = view(ep, src, noise, ckpt).copy()
    vm = visit_metrics(view(vis, src, noise, ckpt))
    v = v.merge(vm, on=["policy", "source", "noise", "patient_id", "anc_set"], how="left")
    v = v.merge(sensitivity_groups(ep), on=["source", "noise", "patient_id", "anc_set"], how="left")
    v["label"] = v.group.map(label_of)
    v = v[v.label.notna() | v.group.isin(RULES)]
    v["viol"] = (v.dsn_days > BUDGET).astype(float)
    v["excess"] = (v.dsn_days - BUDGET).clip(lower=0)
    v["nadir_lt02"] = (v.anc_nadir < 0.2).astype(float)
    v["visits"] = v.n_doses + v.forced_holds + v.requested_holds
    v["req_hold_share"] = v.requested_holds / v.visits
    cols = ["tumour_control", "dsn_days", "viol", "excess", "prolonged_severe", "longest_severe_run_days",
            "nadir_lt02", "anc_nadir", "cum_dose",
            "mean_abs_dchange", "share_big_rise", "requested_holds", "forced_holds", "req_hold_share", "n_doses"]
    lab = v[v.label.notna()]
    per_seed = lab.groupby(["label", "seed"])[cols].mean().reset_index()
    agg = per_seed.groupby("label")[cols].mean()
    rng = per_seed.groupby("label")[cols].agg(lambda c: f"{c.min():.3g}–{c.max():.3g}" if len(c) > 1 else "")
    grp = lab.groupby(["label", "sensitivity"], observed=True)[["cum_dose", "dsn_days", "tumour_control", "viol"]] \
        .mean().unstack("sensitivity")
    grp.columns = [f"{a}_{b}" for a, b in grp.columns]
    return v, agg.join(grp), rng, per_seed


def metric_contrasts(v: pd.DataFrame, src: str, noise: str, ckpt: str) -> pd.DataFrame:
    """Contrasts of patient-level metrics with both intervals. The metric replaces tumour control in a Panel, so the
    patient/seed bootstrap and the seed-level t are the canonical ones; only the 'tc' rows (= the metric) are kept.
    Subgroup metrics restrict every arm and every frontier rule to the same patient x ANC pairs. Episodes with fewer
    than two administered doses count as 0 mg/m² change in ``mean_abs_dchange`` here."""
    d = view_design(ckpt)
    pairs = [("LX", "A1"), ("PC", "A1"), ("SH", "A1"), ("SD", "A1"), ("SC", "A1"), ("PC", "SC"), ("LX", "D"),
             ("PC", "D"), ("SH", "D"), ("SD", "D"), ("A1", "D"), ("A2", "D"), ("C1", "D")]
    dd = StudyDesign(**{**d.to_dict(), "contrasts": pairs, "name": "anc_first_patient_metrics"})
    base = v[v.group != "fixed_100"]
    metrics = {"viol_share": ("viol", None), "excess_days": ("excess", None),
               "prolonged": ("prolonged_severe", None), "nadir_lt02": ("nadir_lt02", None),
               "mean_abs_dchange": ("mean_abs_dchange", None), "req_hold_share": ("req_hold_share", None),
               "dsn_sensitive": ("dsn_days", "sensitive"), "cum_dose_sensitive": ("cum_dose", "sensitive"),
               "viol_sensitive": ("viol", "sensitive"), "tc_sensitive": ("tumour_control", "sensitive"),
               "cum_dose_tolerant": ("cum_dose", "tolerant"), "tc_tolerant": ("tumour_control", "tolerant")}
    out = []
    for name, (col, subset) in metrics.items():
        x = (base if subset is None else base[base.sensitivity == subset]).copy()
        x["tumour_control"] = x[col].fillna(0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct = contrast_table(Panel(x, dd), N_BOOT)
        out.append(ct[ct.metric == "tc"].assign(metric=name))
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "view", f"{src}/{noise}/{ckpt}")
    return res


# ------------------------------------------------------------------------------------------------ training
ARM_DIRS = {"LX": "lex_k10", "PC": "pcc_k10", "SC": "sep_k10", "SH": "shield_k10"}


def training_diagnostics(study: Path, ep_eval: pd.DataFrame, vis_eval: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rule_dose = view(ep_eval, "report", "clean", "best")
    rule_dose = rule_dose[rule_dose.group == "tuned_titrate_k10"].cum_dose.mean()
    for lab, d in ARM_DIRS.items():
        for run in sorted((study / "runs" / d).glob("seed_*")):
            if not (run / "train_summary.json").exists():
                continue
            e, u = pd.read_csv(run / "episodes.csv"), pd.read_csv(run / "updates.csv")
            sel = pd.read_csv(run / "selection.csv")
            summ = json.loads((run / "train_summary.json").read_text())
            cfg = yaml.safe_load((run / "arm_config.yaml").read_text())
            seed = int(run.name.split("_")[1])
            learn = e[~e.warmup]
            last1000 = learn[learn.episode >= learn.episode.max() - 999]
            late_u = u[u.episode >= u.episode.quantile(0.8)]
            best = sel[sel.episode == summ["best_episode"]].iloc[0]
            r = {"arm": lab, "seed": seed, "best_episode": summ["best_episode"], "wall_min": summ["wall_s"] / 60,
                 "train_env_steps": int(e.env_steps.sum()), "final_dual": summ["dual"],
                 "sel_feasible_checkpoints": int(sel.sel_feasible.sum()), "sel_checkpoints": len(sel),
                 "late_dsn_train": last1000.dsn_days.mean(), "late_viol_train": last1000.viol_days.mean(),
                 "late_dose_change": last1000.mean_abs_dose_change.mean(),
                 "late_sat": float((late_u.act_sat_low + late_u.act_sat_high).mean()),
                 "late_actor_grad": float(late_u.actor_grad_norm.mean()),
                 "zero_grad_share_late": float((late_u.actor_grad_norm < 1e-7).mean()),
                 "late_qt_td_abs": float(late_u.qt_td_abs.mean()), "late_qt_twin_gap": float(late_u.qt_twin_gap.mean()),
                 "late_phat_mae_days": float(late_u.phat_mae_days.mean())}
            if "qx_td_abs" in late_u:
                r.update(late_qx_td_abs=float(late_u.qx_td_abs.mean()),
                         late_qx_twin_gap=float(late_u.qx_twin_gap.mean()))
            if "feasible_frac" in late_u:
                r["late_feasible_frac"] = float(late_u.feasible_frac.mean())
            if "ceiling_mean" in late_u:
                r.update(late_ceiling=float(late_u.ceiling_mean.mean()),
                         late_ceiling_zero=float(late_u.ceiling_zero_frac.mean()))
            # flags (docs/anc_first_k10_specification.md section 7)
            rh_share = best.sel_requested_holds / max(1e-9, best.sel_requested_holds + best.sel_n_doses)
            flags = []
            if best.sel_cum_dose < 100 or rh_share >= 0.5:
                flags.append("zero_dose_collapse")
            if e.tail(250).frac_request_ge99.mean() >= 0.9:
                flags.append("max_dose_collapse")
            if r["late_sat"] > 0.5:
                flags.append("actor_saturation")
            if r["zero_grad_share_late"] > 0.25:
                flags.append("vanishing_gradient")
            if lab in ("PC", "SC"):
                cap = float(cfg["dual_max"])
                at = ((last1000.dual >= cap - 1e-9) | (last1000.dual <= 1e-12)).mean()
                r["dual_at_bound_share"] = float(at)
                if at >= 0.25:
                    flags.append("multiplier_divergence")
            pol = f"{d}/seed_{seed}"
            ev = ep_eval[(ep_eval.policy == pol) & (ep_eval.source == "report") & (ep_eval.noise == "clean")]
            vv = vis_eval[(vis_eval.policy == pol) & (vis_eval.source == "report") & (vis_eval.noise == "clean")]
            if len(ev):
                visits = ev.n_doses + ev.forced_holds + ev.requested_holds
                r["eval_req_hold_share"] = float((ev.requested_holds / visits).mean())
                r["eval_cum_dose_vs_rule"] = float(ev.cum_dose.mean() / rule_dose)
                if r["eval_req_hold_share"] > 0.25 or r["eval_cum_dose_vs_rule"] < 0.5:
                    flags.append("trivial_satisfaction")
                first = vv[vv.visit == 0].set_index(["patient_id", "anc_set"])
                tr = ev.set_index(["patient_id", "anc_set"]).tumour_return
                r["qt_bias_first_visit"] = float((first.af_qt - tr.reindex(first.index)).mean())
                if r["qt_bias_first_visit"] > 0.1:
                    flags.append("critic_overestimation")
                if lab == "SH":
                    r["eval_shield_hold_share"] = float((vv.af_ceiling < 5).mean())
                    r["eval_mean_ceiling"] = float(vv.af_ceiling.mean())
                    if r["eval_shield_hold_share"] > 0.25 or r["eval_mean_ceiling"] < 30:
                        flags.append("excessive_shield_intervention")
            r["flags"] = ";".join(flags)
            rows.append(r)
    return pd.DataFrame(rows)


def shield_calibration(vis: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    v = vis[(vis.group == "shield_k10") & (vis.source == "report") & (vis.noise == "clean")].copy()
    if v.empty:
        return pd.DataFrame(), {}
    dosed = v[v.dose > 0].copy()
    dosed["decile"] = pd.qcut(dosed.af_pred_severe_mean.rank(method="first"), 10, labels=False)
    tab = dosed.groupby("decile").agg(n=("severe_days", "size"), pred_mean=("af_pred_severe_mean", "mean"),
                                      pred_upper=("af_pred_severe_upper", "mean"), realised=("severe_days", "mean"),
                                      realised_any=("severe_days", lambda s: (s > 0).mean())).reset_index()
    tab["abs_err"] = (tab.pred_mean - tab.realised).abs()
    # P-hat calibration: estimated vs true severe days before each visit
    v = v.sort_values(["policy", "patient_id", "anc_set", "visit"])
    v["true_past"] = v.groupby(["policy", "patient_id", "anc_set"]).severe_days.cumsum() - v.severe_days
    summ = {"visits": int(len(v)), "dosed_visits": int(len(dosed)),
            "intervention_share_ceiling_lt100": float((v.af_ceiling < 99.999).mean()),
            "shield_hold_share": float((v.af_ceiling < 5).mean()), "mean_ceiling": float(v.af_ceiling.mean()),
            "request_over_ceiling_share": float((v.request > v.af_ceiling + 1e-6).mean()),
            "false_safe_share": float((dosed.severe_days > dosed.af_allowance_days + 1.0).mean()),
            "realised_over_allowance_share": float((dosed.severe_days > dosed.af_allowance_days).mean()),
            "calibration_max_decile_abs_err": float(tab.abs_err.max()),
            "calibration_within_1day_all_deciles": bool((tab[tab.n >= 50].abs_err <= 1.0).all()),
            "upper_covers_realised_share": float((dosed.severe_days <= dosed.af_pred_severe_upper).mean()),
            "phat_mae_days": float((v.af_phat_days - v.true_past).abs().mean()),
            "phat_bias_days": float((v.af_phat_days - v.true_past).mean())}
    return tab, summ


def lex_calibration(vis: pd.DataFrame, ep: pd.DataFrame) -> dict:
    v = vis[(vis.group == "lex_k10") & (vis.source == "report") & (vis.noise == "clean")]
    if v.empty:
        return {}
    first = v[v.visit == 0].merge(ep[["policy", "patient_id", "anc_set", "source", "noise", "dsn_days"]],
                                  on=["policy", "patient_id", "anc_set", "source", "noise"])
    return {"pred_final_dsn_first_visit": float(first.af_pred_final_dsn.mean()),
            "realised_dsn": float(first.dsn_days.mean()),
            "gate_infeasible_share_all_visits": float(v.af_gate_infeasible.mean()),
            "corr_pred_realised_first_visit": float(np.corrcoef(first.af_pred_final_dsn, first.dsn_days)[0, 1])}



# ------------------------------------------------------------------------------------------------ frontier sensitivity
def intermediate_kappa_rules(kappas=(4, 5, 6, 7, 8, 9, 10, 15, 20)) -> dict[float, str]:
    """Titration rules selected on TRAINING patients 0-99 by the historical procedure (scripts/v2rl_study.py tune:
    max mean tumour control subject to mean DSN <= kappa), read from the saved tuning table; no new tuning."""
    t = pd.read_csv("results/v2rl/study_k10/tuning_table.csv")
    t = t[t.kind == "titrate"]
    out = {}
    for k in kappas:
        f = t[t.dsn <= k].sort_values("tumour_control", ascending=False)
        if len(f):
            out[float(k)] = f.iloc[0].policy
    return out


def upper_hull(points: list[tuple[str, float, float]]) -> list[str]:
    """Names of the points on the upper concave envelope of (dsn, tc), increasing in both."""
    pts = sorted(points, key=lambda p: (p[1], -p[2]))
    pareto, best = [], -np.inf
    for p in pts:
        if p[2] > best:
            pareto.append(p)
            best = p[2]
    hull: list = []
    for p in pareto:
        while len(hull) >= 2:
            (_, x1, y1), (_, x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[2] - y1) - (y2 - y1) * (p[1] - x1) >= 0:  # middle point not above the chord
                hull.pop()
            else:
                break
        hull.append(p)
    return [h[0] for h in hull]


def frontier_sensitivity(ep: pd.DataFrame, study: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """POST-HOC (decided after the arms were seen to lie between the kappa-5 and kappa-10 rule points): adj under
    (a) a denser out-of-sample frontier (rules tuned on training patients for kappa 4-10, 15, 20) and (b) a hindsight
    frontier, the upper concave envelope of all 24 grid rules evaluated on the same evaluation patients."""
    gpath = study / "rules_grid" / "episodes.csv"
    if not gpath.exists():
        return pd.DataFrame(), pd.DataFrame(), {}
    grid = pd.read_csv(gpath)
    # determinism check: grid rows of the four historical tuned rules equal the stored comparator rows
    tuned = json.loads(Path("results/v2rl/study_k10/tuned_baselines.json").read_text())
    check = {}
    for g in RULES[:4]:
        a = ep[ep.group == g].set_index(["source", "noise", "patient_id", "anc_set"]).tumour_control
        b = grid[grid.group == f"grid_{tuned[g]['name']}"].set_index(
            ["source", "noise", "patient_id", "anc_set"]).tumour_control
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        check[g] = {"rows": int(len(j)), "max_abs_diff": float((j.a - j.b).abs().max())}
    picks = intermediate_kappa_rules()
    dense = list(dict.fromkeys(f"grid_{n}" for n in picks.values()))
    d0 = design()
    arms_rows, con_rows = [], []
    for src, noise, ckpt in VIEWS:
        v = view(ep, src, noise, ckpt)
        v = v[~v.group.isin(RULES)]
        gv = grid[(grid.source == src) & (grid.noise == noise)]
        dd = d0 if ckpt == "best" else d0.with_group_suffix("@last")
        means = gv.groupby("group")[["dsn_days", "tumour_control"]].mean()
        hull = upper_hull([(g, r.dsn_days, r.tumour_control) for g, r in means.iterrows()])
        for name, rules, ref in (("dense_tuned", dense, f"grid_{picks[10.0]}"),
                                 ("hindsight_envelope", hull, min(hull, key=lambda g: abs(means.loc[g].dsn_days -
                                                                                          means.loc[f"grid_{picks[10.0]}"].dsn_days)))):
            contrasts = [(x, "A1") for x in ("LX", "PC", "SH", "SD", "SC", "A2", "C1")] + \
                [(x, "D") for x in ("LX", "PC", "SH", "SD", "SC", "A1", "A2", "C1")]
            de = StudyDesign(**{**dd.to_dict(), "name": f"anc_first_{name}", "frontier_rules": tuple(rules),
                                "rule": ref, "contrasts": contrasts})
            x = pd.concat([v, gv[gv.group.isin(rules)]], ignore_index=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pnl = Panel(x, de)
                boot = bootstrap(pnl, N_BOOT)
                at = arm_table(pnl, N_BOOT, boot=boot)
                ct = contrast_table(pnl, N_BOOT, boot=boot)
            ct["verdict"] = ct.apply(equivalence, axis=1)
            tag = f"{src}/{noise}/{ckpt}"
            arms_rows.append(at.assign(view=tag, frontier=name, frontier_rules=";".join(rules), reference=ref))
            con_rows.append(ct[ct.metric == "adj"].assign(view=tag, frontier=name))
    meta = {"intermediate_kappa_rules": {str(k): v for k, v in picks.items()}, "grid_reproduces_tuned_rules": check}
    return pd.concat(arms_rows, ignore_index=True), pd.concat(con_rows, ignore_index=True), meta


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_tradeoff(at: pd.DataFrame, ps: pd.DataFrame, ep: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    _style(ax)
    v = view(ep, "report", "clean", "best")
    pts = sorted([(v[v.group == g].dsn_days.mean(), v[v.group == g].tumour_control.mean()) for g in RULES[:4]])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS["D"], lw=1.5, ls="--", zorder=1,
            label="tuned titration rules κ5–κ20 (frontier)")
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=26, color=COLORS["D"], zorder=2)
    for L in ORDER:
        s = ps[ps.arm == L]
        if s.empty:
            continue
        ax.scatter(s.dsn, s.tc, s=14, color=COLORS[L], alpha=0.45, lw=0, zorder=3)
        a = at[at.arm == L].iloc[0]
        ax.scatter([a.dsn], [a.tc], s=70, color=COLORS[L], edgecolor="white", lw=1.5, zorder=4,
                   label=f"{L}: {design().display_name(L)}")
    d = at[at.arm == "D"].iloc[0]
    ax.scatter([d.dsn], [d.tc], s=90, marker="D", color=COLORS["D"], edgecolor="white", lw=1.5, zorder=5,
               label="D: titrate-κ10 rule")
    ax.set_xlabel("mean days of severe neutropenia (DSN)", color=INK, fontsize=9)
    ax.set_ylabel("mean tumour control", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_forest(ct: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    c = ct[(ct.metric == "adj") & ct.contrast.str.match(r"^(LX|PC|SH|SD|SC|A1|A2|C1)-(D|A1)$")].copy()
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(c) + 1.2))
    _style(ax)
    y = np.arange(len(c))
    for i, r in enumerate(c.itertuples()):
        col = COLORS.get(r.contrast.split("-")[0], INK)
        ax.plot([r.boot_lo, r.boot_hi], [i + 0.12, i + 0.12], color=col, lw=2, solid_capstyle="round")
        ax.plot([r.t_lo, r.t_hi], [i - 0.12, i - 0.12], color=col, lw=1, alpha=0.7)
        ax.scatter([r.point], [i], s=28, color=col, edgecolor="white", lw=1, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvspan(-EQUIV, EQUIV, color=GRID, alpha=0.5, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.contrast}  ({r.verdict})" for r in c.itertuples()], fontsize=7, color=INK)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj); thick = bootstrap 95%, thin = seed-level t 95%;"
                  f" shaded = ±{EQUIV:g}", fontsize=7, color=INK)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_allocation(agg: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    labs = [L for L in ("D",) + ORDER if L in agg.index]
    groups = ("tolerant", "intermediate", "sensitive")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    specs = (("cum_dose", "cumulative dose (mg/m²)"), ("dsn_days", "severe-neutropenia days"),
             ("tumour_control", "tumour control"))
    w = 0.8 / len(labs)
    for ax, (m, name) in zip(axes, specs):
        _style(ax)
        for j, L in enumerate(labs):
            vals = [agg.loc[L, f"{m}_{g}"] if f"{m}_{g}" in agg else np.nan for g in groups]
            ax.bar(np.arange(3) + (j - len(labs) / 2 + 0.5) * w, vals, width=w * 0.9, color=COLORS[L], label=L)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(groups, fontsize=8)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
    axes[0].legend(fontsize=7, frameon=False, ncol=3)
    fig.suptitle("Allocation by patient sensitivity (DSN under fixed 100 mg/m²; validation 100–199, clean, best.pt)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_patient_metrics(agg: pd.DataFrame, per_seed: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    labs = [L for L in ("D",) + ORDER if L in agg.index]
    specs = (("mean_abs_dchange", "mean |change| between doses (mg/m²)"), ("viol", "share of patients with DSN > 10"),
             ("prolonged_severe", "share with prolonged severe neutropenia"), ("nadir_lt02", "share with nadir < 0.2"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (m, name) in zip(axes, specs):
        _style(ax)
        ax.bar(range(len(labs)), [agg.loc[L, m] for L in labs], color=[COLORS[L] for L in labs], width=0.7)
        for i, L in enumerate(labs):
            s = per_seed[per_seed.label == L][m]
            if len(s) > 1:
                ax.scatter([i] * len(s), s, s=8, color=INK, zorder=3, lw=0)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_title(name, fontsize=8, color=INK, loc="left")
    fig.suptitle("Patient-level outcomes (bars: arm mean; dots: seeds; validation 100–199, clean, best.pt)", fontsize=9,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_training(study: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax in axes:
        _style(ax)
    for lab, d in ARM_DIRS.items():
        for run in sorted((study / "runs" / d).glob("seed_*")):
            if not (run / "episodes.csv").exists():
                continue
            e = pd.read_csv(run / "episodes.csv")
            u = pd.read_csv(run / "updates.csv")
            roll = e.dsn_days.rolling(100).mean()
            axes[0].plot(e.episode, roll, color=COLORS[lab], lw=0.8, alpha=0.8)
            if lab in ("PC", "SC"):
                axes[1].plot(e.episode, e.dual, color=COLORS[lab], lw=0.8, alpha=0.8)
            if lab == "LX":
                axes[2].plot(u.episode, u.feasible_frac.rolling(50).mean(), color=COLORS[lab], lw=0.8)
            if lab == "SH":
                axes[3].plot(e.episode, e.mean_ceiling.rolling(50).mean(), color=COLORS[lab], lw=0.8)
    axes[0].axhline(BUDGET, color=MUTED, lw=1, ls="--")
    titles = ("training DSN (100-episode mean)", "multiplier: PC ν (magenta), SC λ (green)",
              "LX: share of states predicted feasible", "SH: mean shield ceiling (mg/m²)")
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("training episode", fontsize=8)
    handles = [plt.Line2D([], [], color=COLORS[k], lw=2, label=k) for k in ARM_DIRS]
    axes[0].legend(handles=handles, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_shield(tab: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    if tab.empty:
        return
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _style(ax)
    m = max(tab.pred_upper.max(), tab.realised.max()) * 1.1
    ax.plot([0, m], [0, m], color=MUTED, lw=1, ls="--", label="perfect calibration")
    ax.plot(tab.pred_mean, tab.realised, marker="o", ms=5, color=COLORS["SH"], lw=1.5, label="ensemble mean")
    ax.plot(tab.pred_upper, tab.realised, marker="s", ms=4, color=COLORS["SH"], lw=1, alpha=0.5,
            label="conservative (mean + 1 sd)")
    ax.set_xlabel("predicted severe days in the next interval (decile mean)", fontsize=8)
    ax.set_ylabel("realised severe days (decile mean)", fontsize=8)
    ax.set_title("Shield calibration (SH, validation 100–199, clean)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ trajectories
def _simulate(spec: dict, idx: int):
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.env import DosingEnv
    from oncorl.v2rl.evaluation.plan import historical_patient_set
    from oncorl.v2rl.rollout import run_episode

    from .evaluate import build_policy

    exp = load_experiment("configs/v2rl/pilot.yaml")
    key = historical_patient_set("report", exp).keys(exp, "clean")[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = build_policy(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    recs = getattr(pol, "records", []) or []
    for v, r in zip(visits, recs):
        v.update(r)
    return env, out, visits


def trajectory_specs(study: Path, delta: float) -> dict[str, dict]:
    tuned = json.loads(Path("results/v2rl/study_k10/tuned_baselines.json").read_text())
    specs = {"D": {"kind": "rule", "params": tuned["tuned_titrate_k10"], "name": "D", "group": "D"},
             "A1": {"kind": "rate_limited", "run": "results/v2rl/pilot/td3_clean_k10/seed_0", "ckpt": "best",
                    "delta_up": math.inf, "name": "A1", "group": "A1"},
             "SD": {"kind": "rate_limited", "run": "results/v2rl/pilot/td3_clean_k10/seed_0", "ckpt": "best",
                    "delta_up": delta, "name": "SD", "group": "SD"}}
    for lab, d in ARM_DIRS.items():
        if (study / "runs" / d / "seed_0" / "best.pt").exists():
            specs[lab] = {"kind": "anc_first", "run": str(study / "runs" / d / "seed_0"), "ckpt": "best",
                          "name": lab, "group": lab}
    return specs


def select_trajectories(ep: pd.DataFrame) -> dict[str, list[tuple[str, int]]]:
    """Documented, non-cherry-picked selection (report set, clean, seed 0):
    * typical sensitive: the patient x ANC pair whose fixed-100 DSN is the median among sensitive pairs;
    * typical tolerant: the pair whose fixed-100 tumour control is the median among tolerant pairs;
    * per new arm, its worst-toxicity episode (maximum DSN) and its worst under-treatment of a tolerant pair
      (minimum cumulative dose)."""
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.evaluation.plan import historical_patient_set

    exp = load_experiment("configs/v2rl/pilot.yaml")
    keys = historical_patient_set("report", exp).keys(exp, "clean")
    index = {(k.draw.patient_id, k.anc_set): i for i, k in enumerate(keys)}
    f = view(ep, "report", "clean", "best")
    fx = f[f.group == "fixed_100"].copy()
    sens = fx[fx.dsn_days >= 15].sort_values(["dsn_days", "patient_id", "anc_set"])
    tol = fx[fx.dsn_days == 0].sort_values(["tumour_control", "patient_id", "anc_set"])
    pick = lambda d: (d.iloc[(len(d) - 1) // 2].patient_id, d.iloc[(len(d) - 1) // 2].anc_set)  # noqa: E731
    sel = {"typical sensitive": [pick(sens)], "typical tolerant": [pick(tol)]}
    tol_keys = set(zip(tol.patient_id, tol.anc_set))
    for lab, d in ARM_DIRS.items():
        e = f[f.policy == f"{d}/seed_0"]
        if e.empty:
            continue
        worst = e.sort_values(["dsn_days", "patient_id"], ascending=[False, True]).iloc[0]
        et = e[[(p, a) in tol_keys for p, a in zip(e.patient_id, e.anc_set)]]
        under = et.sort_values(["cum_dose", "patient_id"]).iloc[0]
        sel[f"{lab} worst toxicity"] = [(worst.patient_id, worst.anc_set)]
        sel[f"{lab} worst under-treatment (tolerant)"] = [(under.patient_id, under.anc_set)]
    return {k: [(p, a, index[(p, a)]) for p, a in v] for k, v in sel.items()}


def fig_trajectories(cases: dict, specs: dict, arms: list[str], out: Path, title: str) -> list[dict]:
    import matplotlib.pyplot as plt

    from oncorl.v2rl.env import DT_DAYS

    rows = []
    n = len(cases) * len(arms)
    fig, axes = plt.subplots(3, n, figsize=(2.3 * n, 6.4), sharex=True, sharey="row", squeeze=False)
    col = 0
    for case, items in cases.items():
        pid, anc, idx = items[0]
        for lab in arms:
            if lab not in specs:
                col += 1
                continue
            env, out_, visits = _simulate(specs[lab], idx)
            t = np.arange(1, len(env.anc_true_series) + 1) * DT_DAYS
            a0, a1, a2 = axes[0, col], axes[1, col], axes[2, col]
            for ax in (a0, a1, a2):
                _style(ax)
            c = COLORS.get(lab, INK)
            days = [v["visit_day"] for v in visits]
            a0.bar(days, [v["dose"] for v in visits], width=4, color=c, label="administered")
            if "af_ceiling" in visits[0] and min(v["af_ceiling"] for v in visits) < 99.999:  # shield arm only
                a0.scatter(days, [v["af_ceiling"] for v in visits], marker="_", s=60, color=INK, label="shield ceiling")
            held = [v["visit_day"] for v in visits if v["held"]]
            a0.scatter(held, [2] * len(held), marker="x", s=14, color=INK, label="hold")
            a0.set_ylim(0, 105)
            a1.plot(t, env.anc_true_series, color=c, lw=1)
            labs = [d for d in env.labs if d.value is not None]
            a1.scatter([d.day for d in labs], [d.value for d in labs], s=8, color=INK, zorder=3)
            a1.axhline(0.5, color="#e34948", lw=0.8, ls="--")
            a1.axhline(1.5, color=MUTED, lw=0.8, ls=":")
            a1.set_yscale("log")
            sd = [(d, tr / env.sld0_true) for d, tr, _ in env.scans]
            a2.plot([s[0] for s in sd], [s[1] for s in sd], marker="o", ms=3, color=c, lw=1)
            a0.set_title(f"{case}\n{lab}: DSN {out_['dsn_days']:.1f} d, TC {out_['tumour_control']:.2f}", fontsize=7,
                         color=INK, loc="left")
            rows.append({"case": case, "arm": lab, "patient_id": pid, "anc_set": anc, **{k: out_[k] for k in (
                "dsn_days", "tumour_control", "cum_dose", "anc_nadir", "n_doses", "forced_holds", "requested_holds")}})
            col += 1
    axes[0, 0].set_ylabel("dose (mg/m²)", fontsize=8)
    axes[1, 0].set_ylabel("ANC ×10⁹/L (log; dots measured)", fontsize=8)
    axes[2, 0].set_ylabel("true SLD / baseline", fontsize=8)
    for ax in axes[2]:
        ax.set_xlabel("day", fontsize=8)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return rows


# ------------------------------------------------------------------------------------------------ main
def shield_by_view(vis: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    """Shield calibration, intervention and withholding for best.pt and last.pt, clean and medium (reporting set)."""
    rows = []
    for noise in ("clean", "medium"):
        for ck, g in (("best", "shield_k10"), ("last", "shield_k10@last")):
            x = vis[(vis.group == g) & (vis.source == "report") & (vis.noise == noise)].sort_values(
                ["policy", "patient_id", "anc_set", "visit"]).copy()
            if x.empty:
                continue
            x["true_past"] = x.groupby(["policy", "patient_id", "anc_set"]).severe_days.cumsum() - x.severe_days
            d = x[x.dose > 0].copy()
            d["q"] = pd.qcut(d.af_pred_severe_mean.rank(method="first"), 5, labels=False)
            t = d.groupby("q").agg(pred=("af_pred_severe_mean", "mean"), real=("severe_days", "mean"))
            e = ep[(ep.group == g) & (ep.source == "report") & (ep.noise == noise)]
            rows.append({"noise": noise, "ckpt": ck, "shield_hold_share": float((x.af_ceiling < 5).mean()),
                         "ceiling_lt100_share": float((x.af_ceiling < 99.999).mean()),
                         "mean_ceiling": float(x.af_ceiling.mean()),
                         "false_safe_share": float((d.severe_days > d.af_allowance_days + 1.0).mean()),
                         "upper_covers_share": float((d.severe_days <= d.af_pred_severe_upper).mean()),
                         "max_quintile_abs_err": float((t.pred - t.real).abs().max()),
                         "top_quintile_pred": float(t.pred.iloc[-1]), "top_quintile_real": float(t.real.iloc[-1]),
                         "phat_mae_days": float((x.af_phat_days - x.true_past).abs().mean()),
                         "phat_bias_days": float((x.af_phat_days - x.true_past).mean()),
                         "requested_holds_per_episode": float(e.requested_holds.mean()),
                         "cum_dose": float(e.cum_dose.mean()), "tumour_control": float(e.tumour_control.mean())})
    return pd.DataFrame(rows)


def main_posthoc(a) -> int:
    """Supplementary analyses written after the main report: the post-hoc frontier sensitivity (needs
    ``rules_grid``; skipped if already written) and the shield's calibration / withholding by checkpoint and noise."""
    study, out = Path(a.study), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep, vis = load(study)
    shield_by_view(vis, ep).to_csv(out / "shield_by_view.csv", index=False)
    if (out / "posthoc_frontier_contrasts.csv").exists():
        print("posthoc frontier tables already present; shield_by_view.csv written", flush=True)
        return 0
    fa, fc, meta = frontier_sensitivity(ep, study)
    if fa.empty:
        print("rules_grid evaluation missing", flush=True)
        return 1
    fa.to_csv(out / "posthoc_frontier_arms.csv", index=False)
    fc.to_csv(out / "posthoc_frontier_contrasts.csv", index=False)
    (out / "posthoc_frontier_meta.json").write_text(json.dumps(meta, indent=2))
    print(fc[fc.view == "report/clean/best"][["frontier", "contrast", "point", "boot_lo", "boot_hi", "t_lo", "t_hi",
                                               "verdict"]].to_string(index=False))
    return 0


def main(a) -> int:
    import matplotlib

    matplotlib.use("Agg")
    study, out = Path(a.study), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep, vis = load(study)
    cts, ats, pss, bonf, pls, mcs = [], [], [], [], [], []
    for src, noise, ckpt in VIEWS:
        ct, at, ps = stats_view(ep, src, noise, ckpt)
        cts.append(ct)
        ats.append(at)
        pss.append(ps)
        if (src, noise, ckpt) == ("report", "clean", "best"):
            bonf = bonferroni(ps)
            fig_tradeoff(at, ps, ep, out / "fig_tradeoff_report_clean.png",
                         "Tumour control vs severe neutropenia (validation 100–199, clean, best.pt)")
            fig_forest(ct, out / "fig_contrasts_report_clean.png", "adj contrasts: validation 100–199, clean, best.pt")
        if (src, noise, ckpt) == ("report", "medium", "best"):
            fig_forest(ct, out / "fig_contrasts_report_medium.png", "adj contrasts: validation 100–199, medium noise")
        v, agg, rng, per_seed = patient_level(ep, vis, src, noise, ckpt)
        pls.append(agg.reset_index().assign(view=f"{src}/{noise}/{ckpt}"))
        if ckpt == "best" and src == "report":
            mcs.append(metric_contrasts(v, src, noise, ckpt))
        if (src, noise, ckpt) == ("report", "clean", "best"):
            rng.to_csv(out / "patient_level_seed_ranges_report_clean.csv")
            per_seed.to_csv(out / "patient_level_per_seed_report_clean.csv", index=False)
            fig_allocation(agg, out / "fig_allocation_report_clean.png")
            fig_patient_metrics(agg, per_seed, out / "fig_patient_metrics_report_clean.png")
    pd.concat(cts).to_csv(out / "contrasts.csv", index=False)
    pd.concat(ats).to_csv(out / "arms.csv", index=False)
    pd.concat(pss).to_csv(out / "per_seed.csv", index=False)
    pd.concat(pls).to_csv(out / "patient_level.csv", index=False)
    pd.concat(mcs).to_csv(out / "patient_metric_contrasts.csv", index=False)
    bonf.to_csv(out / "primary_bonferroni.csv", index=False)
    diag = training_diagnostics(study, ep, vis)
    diag.to_csv(out / "training_diagnostics.csv", index=False)
    tab, shield = shield_calibration(vis)
    tab.to_csv(out / "shield_calibration_deciles.csv", index=False)
    fig_shield(tab, out / "fig_shield_calibration.png")
    fig_training(study, out / "fig_training.png")
    lex = lex_calibration(vis, ep)
    # secondary: the rate limit on structured TD3 and coordinated MATD3 (paired with their unmodified checkpoints)
    sec = []
    for base, lim in (("td3s_clean_k10", "td3s_stable_k10"), ("matd3_seq-adj20_clean_k10", "matd3_seq_stable_k10"),
                      ("td3_clean_k10", "td3_stable_k10")):
        for noise in ("clean", "medium"):
            v = view(ep, "report", noise, "best")
            b, li = v[v.group == base], v[v.group == lim]
            if b.empty or li.empty:
                continue
            fr = v[v.group.isin(RULES[:4])]
            pts = [(fr[fr.group == g].tumour_control.mean(), fr[fr.group == g].dsn_days.mean()) for g in RULES[:4]]
            from oncorl.v2rl.stats import polyline

            for name, d in (("base", b), ("limited", li)):
                s = d.groupby("seed")[["tumour_control", "dsn_days", "cum_dose"]].mean()
                s["adj"] = [t - polyline(x, pts)[0] for t, x in zip(s.tumour_control, s.dsn_days)]
                sec.append({"base": base, "noise": noise, "version": name, "tc": s.tumour_control.mean(),
                            "dsn": s.dsn_days.mean(), "adj": s.adj.mean(), "adj_seed_sd": s.adj.std(ddof=1),
                            "cum_dose": s.cum_dose.mean()})
    pd.DataFrame(sec).to_csv(out / "rate_limit_across_architectures.csv", index=False)
    # trajectories
    sel_path = study / "arm_d_selection" / "selected_delta.json"
    delta = json.loads(sel_path.read_text())["selected_delta_up_mg"] if sel_path.exists() else math.inf
    delta = math.inf if delta == "inf" else float(delta)
    specs = trajectory_specs(study, delta)
    cases = select_trajectories(ep)
    shared = {k: v for k, v in cases.items() if k.startswith("typical")}
    traj = fig_trajectories(shared, specs, ["D", "A1", "SD", "LX", "PC", "SC", "SH"],
                            out / "fig_trajectories_typical.png",
                            "Typical sensitive and tolerant patients (seed 0; selection rule in report.py)")
    for lab in ARM_DIRS:
        fail = {k: v for k, v in cases.items() if k.startswith(lab + " ")}
        if fail and lab in specs:
            traj += fig_trajectories(fail, specs, [lab, "D"], out / f"fig_trajectories_failures_{lab}.png",
                                     f"{lab}: worst-toxicity and worst under-treatment episodes (seed 0) vs the rule")
    pd.DataFrame(traj).to_csv(out / "trajectory_cases.csv", index=False)
    fa, fc, fmeta = frontier_sensitivity(ep, study)
    if len(fa):
        fa.to_csv(out / "posthoc_frontier_arms.csv", index=False)
        fc.to_csv(out / "posthoc_frontier_contrasts.csv", index=False)
    json.dump({"shield": shield, "lex": lex, "posthoc_frontier": fmeta if len(fa) else {},
               "trajectory_selection": {k: [list(x) for x in v] for k, v in cases.items()},
               "delta_up": delta if math.isfinite(delta) else "inf"},
              open(out / "summary.json", "w"), indent=2, default=str)
    print(pd.concat(cts).query("view == 'report/clean/best' and metric == 'adj'")[
        ["contrast", "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "verdict"]].to_string(index=False))
    return 0
