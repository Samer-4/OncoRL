"""Report of the lexicographic multi-agent study: statistics, patient-level outcomes, specialist diagnostics,
counterfactuals, selection, flags, frontier sensitivity, figures and trajectories (spec §7–§10).

Inputs: the saved comparator evaluation (``results/v2rl/structured_critic/online/eval``: A1, A2, C1, tuned rules,
fixed 100), the historical LX rows (``results/studies/anc_first_k10/eval_parts/lex_k10``), the study's evaluation
parts, counterfactuals, runs and probe, and the ANC-first titration grid (frontier sensitivity). Statistics use the
canonical package (``oncorl.v2rl.stats``: polyline frontier, hierarchical bootstrap, seed-level t, both-intervals rule)
with one shared bootstrap per view.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from oncorl.v2rl.contrib.anc_first.report import intermediate_kappa_rules, upper_hull
from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table, per_seed_table

COMP = Path("results/v2rl/structured_critic/online/eval")
LXH = Path("results/studies/anc_first_k10/eval_parts/lex_k10")
GRID = Path("results/studies/anc_first_k10/rules_grid/episodes.csv")
BUDGET = 10.0
EQUIV = 0.05
N_BOOT = 2000
K_PRIMARY = 7
FRONTIER = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
RULES = FRONTIER + ("fixed_100",)
GROUPS = {"A1": "td3_clean_k10", "A2": "td3s_clean_k10", "C1": "matd3_seq-adj20_clean_k10", "LXh": "lex_k10",
          "K4": "td3_k4", "LX": "lex_clean_k10", "LXn": "lex_noise_k10", "MA": "lmatd3_clean_k10",
          "MAn": "lmatd3_noise_k10", "SDC": "sdc_clean_k10"}
NEW = ("LX", "LXn", "MA", "MAn", "SDC")
ORDER = ("A1", "A2", "C1", "LXh", "K4", "LX", "LXn", "MA", "MAn", "SDC")
FAMILIES = {"A1": "A", "A2": "A", "K4": "A", "C1": "C", "LXh": "LX", "LX": "LX", "LXn": "LX", "MA": "MA", "MAn": "MA",
            "SDC": "SDC"}
NAMES = {"A1": "original TD3", "A2": "structured TD3", "C1": "coordinated MATD3", "LXh": "LX (historical)",
         "K4": "TD3 κ=4", "LX": "lexicographic TD3", "LXn": "LX noise-trained", "MA": "lexicographic MATD3",
         "MAn": "MATD3 noise-trained", "SDC": "single-agent decomposed", "D": "titrate κ10 rule"}
CONTRASTS = [("LXh", "K4"), ("MA", "LX"), ("LXn", "LX"), ("MAn", "LXn"), ("MA", "D"), ("LXn", "D"), ("MAn", "D"),
             ("MA", "SDC"), ("SDC", "LX"), ("K4", "D"), ("LX", "D"), ("SDC", "D"), ("LXh", "D"), ("MAn", "MA"),
             ("LX", "K4"), ("LX", "A1"), ("MA", "A1"), ("K4", "A1"), ("MA", "A2"), ("MA", "C1"), ("LX", "LXh"),
             ("LXn", "A1"), ("MAn", "A1")]
PRIMARY = (("P1", "LXh", "K4", "hist", "report", "clean"), ("P2", "MA", "LX", "pls", "report", "clean"),
           ("P3", "LXn", "LX", "pls", "report", "medium"), ("P4", "MAn", "LXn", "pls", "report", "medium"),
           ("P5", "MA", "D", "pls", "report", "clean"), ("P6", "LXn", "D", "pls", "report", "medium"),
           ("P7", "MAn", "D", "pls", "report", "medium"))
VIEWS = (("pls", "report", "clean"), ("pls", "report", "medium"), ("pls", "confirm", "clean"),
         ("pls", "confirm", "medium"), ("last", "report", "clean"), ("last", "report", "medium"),
         ("hist", "report", "clean"), ("hist", "report", "medium"), ("hist", "confirm", "clean"),
         ("hist", "confirm", "medium"))
COLORS = {"A1": "#7a7a7a", "A2": "#b0a58f", "C1": "#9fb7a6", "LXh": "#c9a14a", "K4": "#e34948", "LX": "#eda100",
          "LXn": "#eb6834", "MA": "#2a78d6", "MAn": "#6250d6", "SDC": "#1baf7a", "D": "#333333"}
INK, MUTED, GRIDC = "#222222", "#6b6b6b", "#e4e4e0"
CF_LABELS = {"o_ceiling": "Oc", "x_100": "X100", "x_rule": "Xrule", "x_grid": "Xgrid"}


# ------------------------------------------------------------------------------------------------ loading
def _read(part: Path, visits: bool):
    if not (part / "episodes.csv").exists():
        return None, None
    ep = pd.read_csv(part / "episodes.csv")
    vis = pd.read_csv(part / "visits.csv.gz", low_memory=False) if visits else None
    return ep, vis


def load(study: Path, visits: bool = True) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    keep = set(GROUPS[k] for k in ("A1", "A2", "C1"))
    keep |= {g + "@last" for g in keep} | set(RULES)
    ep = pd.read_csv(COMP / "episodes.csv")
    ep = ep[ep.group.isin(keep) & ep.source.isin(["report", "confirm"])]
    eps, viss = [ep], []
    if visits:
        v = pd.read_csv(COMP / "visits.csv.gz", low_memory=False)
        viss.append(v[v.group.isin(keep) & v.source.isin(["report", "confirm"])])
    parts = [LXH] + sorted((study / "eval_parts").glob("*")) + sorted((study / "counterfactual").glob("*"))
    for part in parts:
        e, v = _read(part, visits)
        if e is not None:
            eps.append(e)
            if visits:
                viss.append(v)
    ep = pd.concat(eps, ignore_index=True)
    vis = None
    if visits:
        vis = pd.concat(viss, ignore_index=True)
        vis["held"] = vis["held"].astype(str) == "True"
    return ep, vis


def _complete(rows: pd.DataFrame, n_keys: int) -> bool:
    c = rows.groupby("seed").size()
    return len(c) >= 2 and bool((c == n_keys).all())


def label_groups(kind: str, label: str) -> list[str]:
    g = GROUPS[label]
    if kind == "pls":
        return [g]
    if kind == "last":
        return [g + "@last"]
    if label == "K4":
        return [g + "@hist"]
    if label in NEW:
        return [g + "@hist", g]  # per seed: the historical-rule checkpoint where it differs, else the shared one
    return [g]


def view_rows(ep: pd.DataFrame, kind: str, src: str, noise: str, labels=ORDER, extra: dict | None = None):
    """Rows of one view with each arm's group renamed ``arm_<label>`` and the frontier/fixed rules unchanged.
    ``extra`` maps further labels to group names (counterfactual variants)."""
    d = ep[(ep.source == src) & (ep.noise == noise)]
    rules = d[d.group.isin(RULES)]
    n_keys = len(rules[rules.group == "tuned_titrate_k10"])
    out, present = [rules], []
    mapping = {lab: label_groups(kind, lab) for lab in labels}
    for lab, g in (extra or {}).items():
        mapping[lab] = [g]
    for lab, groups in mapping.items():
        if kind == "hist" and lab in NEW and src != "report":
            continue  # historical-rule checkpoints of new arms are evaluated on the reporting set only
        if len(groups) == 2:  # hist view of a new arm: per-seed fallback
            a, b = d[d.group == groups[0]], d[d.group == groups[1]]
            rows = pd.concat([a, b[~b.seed.isin(set(a.seed))]], ignore_index=True)
        else:
            rows = d[d.group == groups[0]]
        if rows.empty or not _complete(rows, n_keys):
            continue
        out.append(rows.assign(group=f"arm_{lab}", label=lab))
        present.append(lab)
    return pd.concat(out, ignore_index=True), present


def make_design(present: list[str], contrasts=None, families=None, name="lexmarl_view") -> StudyDesign:
    fam = {**FAMILIES, **(families or {})}
    cons = [(x, y) for x, y in (contrasts or CONTRASTS) if x in present and (y == "D" or y in present)]
    return StudyDesign(name=name, arms={lab: f"arm_{lab}" for lab in present},
                       families={lab: fam[lab] for lab in present}, contrasts=cons,
                       names={k: v for k, v in NAMES.items() if k in present or k == "D"})


def equivalence(row) -> str:
    if row.called in ("higher", "lower"):
        return row.called
    inside = (-EQUIV <= row.boot_lo and row.boot_hi <= EQUIV and -EQUIV <= row.t_lo and row.t_hi <= EQUIV)
    return f"equivalent within ±{EQUIV:g}" if inside else "inconclusive"


def stats(rows: pd.DataFrame, design: StudyDesign, tag: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = Panel(rows[rows.group != "fixed_100"], design)
        boot = bootstrap(p, N_BOOT)
        ct = contrast_table(p, N_BOOT, boot=boot)
        at = arm_table(p, N_BOOT, boot=boot)
        ps = per_seed_table(p)
    ct["verdict"] = ct.apply(equivalence, axis=1)
    for t in (ct, at, ps):
        t.insert(0, "view", tag)
    return ct, at, ps


def seed_interval(ps: pd.DataFrame, x: str, y: str, level: float) -> tuple[float, float, float, str]:
    """Seed-level t interval for adj(x) − adj(y) (y may be the rule: one-sample), paired within a family, else Welch;
    the same construction as the canonical seed-level t, at any level."""
    a = ps[ps.arm == x].set_index("seed").adj
    if y == "D":
        n = len(a)
        half = sps.t.ppf(0.5 + level / 2, n - 1) * a.std(ddof=1) / math.sqrt(n)
        return a.mean(), a.mean() - half, a.mean() + half, "one-sample t vs rule"
    b = ps[ps.arm == y].set_index("seed").adj
    if FAMILIES[x] == FAMILIES[y] and set(a.index) == set(b.index):
        dlt = (a - b.reindex(a.index))
        n = len(dlt)
        half = sps.t.ppf(0.5 + level / 2, n - 1) * dlt.std(ddof=1) / math.sqrt(n)
        return dlt.mean(), dlt.mean() - half, dlt.mean() + half, "paired t (seeds)"
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    m = a.mean() - b.mean()
    half = sps.t.ppf(0.5 + level / 2, df) * se
    return m, m - half, m + half, "Welch t (seeds)"


# ------------------------------------------------------------------------------------------------ patient level
def visit_metrics(vis: pd.DataFrame) -> pd.DataFrame:
    key = ["policy", "source", "noise", "patient_id", "anc_set"]
    v = vis.sort_values(key + ["visit"])
    adm = v[~v.held & (v.dose > 0)].copy()
    adm["dd"] = adm.groupby(key, sort=False).dose.diff()
    m1 = adm.groupby(key).agg(mean_abs_dchange=("dd", lambda s: s.abs().mean()),
                              share_big_rise=("dd", lambda s: (s.dropna() >= 25).mean()))
    v = v.assign(recovered=(v.anc_visit_true >= 1.5).astype(float),
                 vol_hold=(v.hold_reason == "below_min_dose").astype(float))

    def premature(g):  # a trailing run of >= 2 voluntary holds starting with >= 2 cycles (42 days) left
        h = g.vol_hold.to_numpy()[::-1]
        run = int(np.argmin(h)) if (h == 0).any() else len(h)
        if run < 2:
            return 0.0
        start_day = g.visit_day.to_numpy()[len(h) - run]
        return float(start_day <= 168.0 - 42.0)

    m2 = v.groupby(key).agg(anc_recovered_share=("recovered", "mean"))
    m3 = v.groupby(key)[["vol_hold", "visit_day"]].apply(premature).rename("premature_stop")
    return m1.join(m2, how="outer").join(m3, how="outer").reset_index()


def sensitivity_groups(ep: pd.DataFrame) -> pd.DataFrame:
    f = ep[ep.group == "fixed_100"][["source", "noise", "patient_id", "anc_set", "dsn_days"]]
    f = f.rename(columns={"dsn_days": "dsn_fixed100"})
    f["sensitivity"] = pd.cut(f.dsn_fixed100, [-0.1, 0.01, 15, 1e9], labels=["tolerant", "intermediate", "sensitive"])
    return f


PM_COLS = ["tumour_control", "dsn_days", "viol", "excess", "prolonged_severe", "longest_severe_run_days", "nadir_lt02",
           "anc_nadir", "cum_dose", "mean_abs_dchange", "share_big_rise", "req_hold_share", "forced_holds",
           "anc_recovered_share", "premature_stop", "n_doses"]


def patient_frame(rows: pd.DataFrame, vis: pd.DataFrame, ep_all: pd.DataFrame) -> pd.DataFrame:
    pols = set(rows.policy)
    vm = visit_metrics(vis[vis.policy.isin(pols) & vis.source.isin(set(rows.source)) & vis.noise.isin(set(rows.noise))])
    v = rows.merge(vm, on=["policy", "source", "noise", "patient_id", "anc_set"], how="left")
    v = v.merge(sensitivity_groups(ep_all), on=["source", "noise", "patient_id", "anc_set"], how="left")
    v["viol"] = (v.dsn_days > BUDGET).astype(float)
    v["excess"] = (v.dsn_days - BUDGET).clip(lower=0)
    v["nadir_lt02"] = (v.anc_nadir < 0.2).astype(float)
    v["req_hold_share"] = v.requested_holds / (v.n_doses + v.forced_holds + v.requested_holds)
    return v


def patient_summary(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = v[v.label.notna()]
    per_seed = lab.groupby(["label", "seed"])[PM_COLS].mean().reset_index()
    agg = per_seed.groupby("label")[PM_COLS].mean()
    grp = lab.groupby(["label", "sensitivity"], observed=True)[["cum_dose", "dsn_days", "tumour_control", "viol"]] \
        .mean().unstack("sensitivity")
    grp.columns = [f"{a}_{b}" for a, b in grp.columns]
    rules = v[v.group.isin(["tuned_titrate_k10"])]
    if len(rules):
        r = rules[PM_COLS].mean().rename("D")
        rg = rules.groupby("sensitivity", observed=True)[["cum_dose", "dsn_days", "tumour_control", "viol"]].mean()
        for s in rg.index:
            for c in rg.columns:
                r[f"{c}_{s}"] = rg.loc[s, c]
        agg = pd.concat([agg.join(grp), r.to_frame().T])
    else:
        agg = agg.join(grp)
    return agg, per_seed


METRICS = {"viol_share": ("viol", None), "excess_days": ("excess", None), "prolonged": ("prolonged_severe", None),
           "nadir_lt02": ("nadir_lt02", None), "mean_abs_dchange": ("mean_abs_dchange", None),
           "req_hold_share": ("req_hold_share", None), "premature_stop": ("premature_stop", None),
           "anc_recovered_share": ("anc_recovered_share", None), "forced_holds": ("forced_holds", None),
           "cum_dose": ("cum_dose", None), "dsn_sensitive": ("dsn_days", "sensitive"),
           "cum_dose_sensitive": ("cum_dose", "sensitive"), "tc_sensitive": ("tumour_control", "sensitive"),
           "cum_dose_tolerant": ("cum_dose", "tolerant"), "tc_tolerant": ("tumour_control", "tolerant")}
METRIC_PAIRS = [("MA", "LX"), ("MA", "SDC"), ("SDC", "LX"), ("LXn", "LX"), ("MAn", "LXn"), ("MAn", "MA"),
                ("LX", "D"), ("MA", "D"), ("LXn", "D"), ("MAn", "D"), ("LXh", "K4"), ("LX", "K4"), ("K4", "D")]


def metric_contrasts(v: pd.DataFrame, present: list[str], tag: str) -> pd.DataFrame:
    """Patient-level metrics with both intervals (the metric replaces tumour control in a Panel; only its 'tc' rows
    are kept). Subgroup metrics restrict every arm and frontier rule to the same patient x ANC pairs."""
    dd = make_design(present, METRIC_PAIRS, name="lexmarl_patient_metrics")
    base = v[v.group != "fixed_100"]
    out = []
    for name, (col, subset) in METRICS.items():
        x = (base if subset is None else base[base.sensitivity == subset]).copy()
        x["tumour_control"] = x[col].astype(float).fillna(0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct = contrast_table(Panel(x, dd), N_BOOT)
        out.append(ct[ct.metric == "tc"].assign(metric=name))
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "view", tag)
    return res


# ------------------------------------------------------------------------------------------------ specialists
def specialist_diagnostics(vis: pd.DataFrame, rows: pd.DataFrame, ep_all: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Per arm and seed: ceiling, fraction, binding, holds by cause, executed infeasibility, ceiling tracking of the
    critic boundary, patient specificity of the ceiling (rank correlation of patient-mean ceiling with fixed-100 DSN).
    LX-type arms report their gate's executed infeasibility."""
    sens = sensitivity_groups(ep_all)
    out = []
    for lab in sorted(set(rows.label.dropna())):
        pols = set(rows[rows.label == lab].policy)
        x = vis[vis.policy.isin(pols) & vis.source.isin(set(rows.source)) & vis.noise.isin(set(rows.noise))]
        if x.empty:
            continue
        for pol, g in x.groupby("policy"):
            seed = int(rows[rows.policy == pol].seed.iloc[0])
            rec = {"view": tag, "label": lab, "seed": seed, "decisions": len(g),
                   "mandatory_hold_share": float((g.hold_reason == "anc_below_threshold").mean()),
                   "voluntary_hold_share": float((g.hold_reason == "below_min_dose").mean())}
            if "mx_ceiling" in g and g.mx_ceiling.notna().any():
                dosed = g[g.dose > 0]
                gm = g.merge(sens, on=["source", "noise", "patient_id", "anc_set"], how="left")
                pm = gm.groupby(["patient_id", "anc_set"]).agg(c=("mx_ceiling", "mean"), s=("dsn_fixed100", "first"))
                rec.update({
                    "mean_ceiling": float(g.mx_ceiling.mean()), "mean_frac": float(g.mx_frac.mean()),
                    "x_hold_share": float((g.mx_ceiling < 5).mean()),
                    "o_hold_share": float(((g.mx_request < 5) & (g.mx_ceiling >= 5)).mean()),
                    "frac_gt098_dosed": float((dosed.mx_frac > 0.98).mean()) if len(dosed) else np.nan,
                    "o_material_below_ceiling": float(((g.mx_ceiling - g.mx_request) > 5).mean()),
                    "ceiling_infeasible_share": float(g.mx_ceiling_infeasible.mean()),
                    "exec_infeasible_share": float(g.mx_exec_infeasible.mean()),
                    "track_err_dc": float((g.mx_ceiling - g.mx_grid_ceiling_dc).abs().mean()),
                    "track_err_any": float((g.mx_ceiling - g.mx_grid_ceiling_any).abs().mean()),
                    "ceiling_lt_100_share": float((g.mx_ceiling < 99).mean()),
                    "ceiling_sensitive": float(gm[gm.sensitivity == "sensitive"].mx_ceiling.mean()),
                    "ceiling_tolerant": float(gm[gm.sensitivity == "tolerant"].mx_ceiling.mean()),
                    "ceiling_spearman_fixed100_dsn": float(sps.spearmanr(pm.c, pm.s).correlation)})
            if "af_pred_final_dsn" in g and g.af_pred_final_dsn.notna().any():
                rec["exec_infeasible_share"] = float(g.af_gate_infeasible.mean())
            out.append(rec)
    return pd.DataFrame(out)


def first_visit_overestimation(vis: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Mean first-visit Q_T minus the realised tumour return, per arm and seed (critic-overestimation flag)."""
    out = []
    for lab in sorted(set(rows.label.dropna())):
        r = rows[rows.label == lab]
        x = vis[vis.policy.isin(set(r.policy)) & (vis.visit == 0) & vis.source.isin(set(r.source)) &
                vis.noise.isin(set(r.noise))]
        col = "mx_qt" if "mx_qt" in x and x.mx_qt.notna().any() else ("af_qt" if "af_qt" in x else None)
        if col is None or x[col].isna().all():
            continue
        m = x[["policy", "patient_id", "anc_set", col]].merge(r[["policy", "patient_id", "anc_set", "tumour_return",
                                                                 "seed"]], on=["policy", "patient_id", "anc_set"])
        for s, g in m.groupby("seed"):
            out.append({"label": lab, "seed": int(s), "first_visit_qt_minus_return": float((g[col] -
                                                                                            g.tumour_return).mean())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ training, flags
ARM_RUNS = {"LX": "lex_clean_k10", "LXn": "lex_noise_k10", "MA": "lmatd3_clean_k10", "MAn": "lmatd3_noise_k10",
            "SDC": "sdc_clean_k10", "K4": "td3_k4"}


def training_diagnostics(study: Path, spec_diag: pd.DataFrame, pm_seed: pd.DataFrame,
                         over: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lab, d in ARM_RUNS.items():
        for run in sorted((study / "runs" / d).glob("seed_*")):
            s = int(run.name.split("_")[1])
            if not (run / "updates.csv").exists():
                continue
            u, e = pd.read_csv(run / "updates.csv"), pd.read_csv(run / "episodes.csv")
            ts = json.loads((run / "train_summary.json").read_text()) if (run / "train_summary.json").exists() else {}
            ch = json.loads((run / "selection_choice.json").read_text()) if (run / "selection_choice.json").exists() \
                else {}
            late = u[u.episode >= u.episode.quantile(0.8)]
            tail = e[e.episode >= e.episode.max() - 249]
            rec = {"label": lab, "seed": s, "episodes": int(e.episode.max() + 1),
                   "transitions": int(e["env_steps"].sum()) if "env_steps" in e else np.nan,
                   "wall_min": ts.get("wall_s", ts.get("wall_s_this_invocation", np.nan)) / 60.0,
                   "pls_episode": ch.get("pls_episode"), "historical_episode": ch.get("historical_episode")}
            if lab == "K4":
                rec["transitions"] = int((e.n_doses + e.forced_holds + e.requested_holds).sum())
                rec["wall_min"] = float(e.groupby(e.episode // 250).elapsed_s.max().sum()) / 60.0  # chunked resume
                sat = (late.act_sat_low_dose + late.act_sat_high_dose).mean()
                rec.update(sat_written=sat, sat_bound_aware=np.nan,
                           vanishing=float((late.actor_grad_norm_dose.dropna() < 1e-7).mean()),
                           max_dose_share=float((tail.mean_request >= 99).mean()), final_lambda=float(e.lam.iloc[-1]))
            elif lab in ("LX", "LXn"):
                sat = (late.act_sat_low + late.act_sat_high).mean()
                rec.update(sat_written=sat, sat_bound_aware=np.nan,
                           vanishing=float((late.actor_grad_norm.dropna() < 1e-7).mean()),
                           max_dose_share=float(tail.frac_request_ge99.mean()),
                           late_feasible_frac=float(late.feasible_frac.mean()))
            else:
                sat_c = (late.ceil_sat_high + late.ceil_sat_low).mean()
                sat_f = (late.frac_sat_high + late.frac_sat_low).mean()
                rec.update(sat_written=max(sat_c, sat_f), sat_written_ceiling=sat_c, sat_written_fraction=sat_f,
                           sat_bound_aware=max(late.c_preact_beyond.mean(), late.f_preact_beyond.mean()),
                           vanishing=float(max((late.x_grad_norm.dropna() < 1e-7).mean(),
                                               (late.o_grad_norm.dropna() < 1e-7).mean())),
                           max_dose_share=float(tail.frac_request_ge99.mean()),
                           late_x_infeasible=float(late.x_infeasible_frac.mean()),
                           late_no_freedom=float(late.no_freedom_frac.mean()),
                           late_frac_at_ceiling=float(late.frac_at_ceiling.mean()),
                           late_x_grad=float(late.x_grad_norm.mean()), late_o_grad=float(late.o_grad_norm.mean()),
                           explore_gap_mg=float(tail.explore_gap_mg.mean()))
            if (run / "selection_pls.csv").exists() and ch:
                sp = pd.read_csv(run / "selection_pls.csv").set_index("episode")
                r = sp.loc[ch["pls_episode"]]
                rec.update(sel_cum_dose=float(r.sel_cum_dose), sel_req_hold_share=float(r.sel_req_hold_share))
            rows.append(rec)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    sd = spec_diag.set_index(["label", "seed"]) if len(spec_diag) else pd.DataFrame()
    pms = pm_seed.set_index(["label", "seed"])
    ov = over.set_index(["label", "seed"]) if len(over) else pd.DataFrame()
    flags = []
    for _, r in t.iterrows():
        k = (r.label, r.seed)
        f = []
        if r.get("sel_cum_dose", np.inf) < 100 or r.get("sel_req_hold_share", 0) >= 0.5:
            f.append("zero-dose collapse")
        if r.max_dose_share >= 0.9:
            f.append("maximum-dose collapse")
        if r.sat_written > 0.5:
            f.append("actor saturation (as written)")
        if r.sat_bound_aware == r.sat_bound_aware and r.sat_bound_aware > 0.5:
            f.append("actor saturation (bound-aware)")
        if r.vanishing > 0.25:
            f.append("vanishing gradient")
        if k in sd.index:
            s = sd.loc[k]
            if s.get("mean_ceiling", np.inf) < 30 or s.get("x_hold_share", 0) > 0.25:
                f.append("toxicity-specialist collapse")
            if s.get("frac_gt098_dosed", 0) > 0.95:
                f.append("oncology at ceiling")
        if k in pms.index:
            p = pms.loc[k]
            if p.premature_stop > 0.20:
                f.append("premature budget exhaustion")
            if p.req_hold_share > 0.25:
                f.append("excessive voluntary holds")
        if k in ov.index and ov.loc[k].first_visit_qt_minus_return > 0.1:
            f.append("critic overestimation")
        flags.append("; ".join(f))
    t["flags"] = flags
    return t


DISQUALIFYING = ("zero-dose collapse", "maximum-dose collapse", "vanishing gradient", "toxicity-specialist collapse")


def disqualified(flags: pd.DataFrame, label: str, bound_aware: bool) -> list[str]:
    """Seeds' disqualifying flags for one arm (foundation rule; spec §9 and amendment A1)."""
    out = []
    for _, r in flags[flags.label == label].iterrows():
        fl = [x.strip() for x in r["flags"].split(";") if x.strip()]
        sat = "actor saturation (bound-aware)" if (bound_aware and label in ("MA", "MAn", "SDC")) \
            else "actor saturation (as written)"
        bad = [x for x in fl if x in DISQUALIFYING or x == sat]
        if bad:
            out.append(f"seed {r.seed}: {', '.join(bad)}")
    return out


# ------------------------------------------------------------------------------------------------ frontier
def frontier_sensitivity(ep: pd.DataFrame) -> pd.DataFrame:
    """adj under (a) the dense frontier of rules tuned on training patients for κ 4–10, 15, 20 and (b) the hindsight
    upper concave envelope of the 24 grid rules on the same patients (the ANC-first sensitivity, pre-specified here)."""
    if not GRID.exists():
        return pd.DataFrame()
    grid = pd.read_csv(GRID)
    picks = intermediate_kappa_rules()
    dense = list(dict.fromkeys(f"grid_{n}" for n in picks.values()))
    out = []
    for kind, src, noise in (("hist", "report", "clean"), ("hist", "report", "medium"), ("pls", "report", "clean"),
                             ("pls", "report", "medium"), ("hist", "confirm", "clean")):
        rows, present = view_rows(ep, kind, src, noise)
        rows = rows[~rows.group.isin(RULES)]
        gv = grid[(grid.source == src) & (grid.noise == noise)]
        means = gv.groupby("group")[["dsn_days", "tumour_control"]].mean()
        hull = upper_hull([(g, r.dsn_days, r.tumour_control) for g, r in means.iterrows()])
        ref10 = f"grid_{picks[10.0]}"
        for name, fr, ref in (("dense_tuned", dense, ref10),
                              ("hindsight_envelope", hull, min(hull, key=lambda g: abs(means.loc[g].dsn_days -
                                                                                      means.loc[ref10].dsn_days)))):
            de = StudyDesign(**{**make_design(present).to_dict(), "frontier_rules": tuple(fr), "rule": ref,
                                "name": f"lexmarl_{name}"})
            x = pd.concat([rows, gv[gv.group.isin(fr)]], ignore_index=True)
            ct, at, _ = stats(x, de, f"{kind}/{src}/{noise}")
            out.append(ct[ct.metric == "adj"].assign(frontier=name, frontier_rules=";".join(fr)))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_tradeoff(at: pd.DataFrame, rows: pd.DataFrame, ps: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _style(ax)
    rules = rows[rows.group.isin(FRONTIER)].groupby("group")[["dsn_days", "tumour_control"]].mean().sort_values(
        "dsn_days")
    ax.plot(rules.dsn_days, rules.tumour_control, color=COLORS["D"], lw=1.2, ls="--", marker="s", ms=4,
            label="tuned titration frontier (κ5–κ20)")
    for g, r in rules.iterrows():
        ax.annotate(g.replace("tuned_titrate_k", "κ"), (r.dsn_days, r.tumour_control), fontsize=7, color=MUTED,
                    xytext=(3, -9), textcoords="offset points")
    for _, r in at.iterrows():
        lab = r.arm
        if lab not in COLORS or lab == "D":
            continue
        s = ps[ps.arm == lab]
        ax.scatter(s.dsn, s.tc, s=12, color=COLORS[lab], alpha=0.35, linewidths=0)
        ax.errorbar(r.dsn, r.tc, xerr=[[r.dsn - r.dsn_lo], [r.dsn_hi - r.dsn]],
                    yerr=[[r.tc - r.tc_lo], [r.tc_hi - r.tc]], fmt="o", ms=6, color=COLORS[lab], mec="white",
                    mew=1.0, elinewidth=1, capsize=0, label=f"{lab} {NAMES.get(lab, lab)}")
    ax.set_xlabel("mean days of severe neutropenia (DSN)", fontsize=9, color=INK)
    ax.set_ylabel("mean tumour control", fontsize=9, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_forest(prim: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    _style(ax)
    y = np.arange(len(prim))[::-1]
    for yi, (_, r) in zip(y, prim.iterrows()):
        ax.plot([r.t_lo_bonf, r.t_hi_bonf], [yi - 0.18] * 2, color=MUTED, lw=1, label="seed t, Bonferroni" if yi ==
                y[0] else None)
        ax.plot([r.boot_lo, r.boot_hi], [yi + 0.18] * 2, color="#2a78d6", lw=2.2, label="bootstrap 95%" if yi == y[0]
                else None)
        ax.plot([r.t_lo, r.t_hi], [yi] * 2, color=INK, lw=1.2, label="seed t 95%" if yi == y[0] else None)
        ax.scatter([r.point], [yi], color=INK, s=18, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    for v in (-EQUIV, EQUIV):
        ax.axvline(v, color=GRIDC, lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['id']}  {r['contrast']}  ({r['view']})" for _, r in prim.iterrows()], fontsize=7)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)", fontsize=8, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Primary contrasts P1–P7", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_training(study: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, col, lab in zip(axes, ("sel_tumour_control", "sel_dsn", "sel_viol_share"),
                            ("selection TC", "selection DSN (days)", "share DSN > 10 days")):
        _style(ax)
        for arm, d in ARM_RUNS.items():
            frames = []
            for run in sorted((study / "runs" / d).glob("seed_*")):
                f = run / ("selection_patient_metrics.csv" if arm == "K4" else "selection.csv")
                if f.exists():
                    frames.append(pd.read_csv(f))
            if not frames:
                continue
            m = pd.concat(frames).groupby("episode")[col].mean()
            ax.plot(m.index + 1, m.values, color=COLORS[arm], lw=1.4, label=arm)
        ax.set_title(lab, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("training episode", fontsize=8, color=INK)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Selection-set metrics during training (mean over seeds; noise-trained arms on the mixture set)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_specialists(sd: pd.DataFrame, cf: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    for ax in axes:
        _style(ax)
    arms = [a for a in ("MA", "MAn", "SDC") if a in set(sd.label)]
    w = 0.25
    for i, a in enumerate(arms):
        s = sd[sd.label == a]
        axes[0].bar(np.arange(2) + (i - 1) * w, [s.ceiling_sensitive.mean(), s.ceiling_tolerant.mean()], width=w,
                    color=COLORS[a], label=a)
        axes[1].bar(np.arange(3) + (i - 1) * w, [s.frac_gt098_dosed.mean(), s.o_material_below_ceiling.mean(),
                                                  s.x_hold_share.mean()], width=w, color=COLORS[a], label=a)
    axes[0].set_xticks(range(2), ["sensitive", "tolerant"], fontsize=8)
    axes[0].set_title("mean ceiling by sensitivity group (mg/m²)", fontsize=8, color=INK, loc="left")
    axes[1].set_xticks(range(3), ["dose at ceiling\n(f > 0.98)", "O > 5 mg/m²\nbelow ceiling", "X-hold\n(c < 5)"],
                       fontsize=7)
    axes[1].set_title("share of decisions", fontsize=8, color=INK, loc="left")
    axes[0].legend(fontsize=7, frameon=False)
    if len(cf):
        c = cf[cf.view.str.endswith("clean")]
        axes[2].barh(range(len(c)), c.point, xerr=[c.point - c.boot_lo, c.boot_hi - c.point], color="#2a78d6",
                     height=0.6, error_kw={"elinewidth": 1, "ecolor": INK})
        axes[2].set_yticks(range(len(c)), c.contrast, fontsize=7)
        axes[2].axvline(0, color=MUTED, lw=0.8)
        axes[2].set_title("adj: learned − replacement (clean)", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_patient_metrics(agg: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    cols = [("viol", "share DSN > 10"), ("prolonged_severe", "prolonged severe"), ("nadir_lt02", "nadir < 0.2"),
            ("mean_abs_dchange", "mean |Δdose|"), ("cum_dose_tolerant", "dose, tolerant"),
            ("cum_dose_sensitive", "dose, sensitive")]
    arms = [a for a in ("D", "A1", "K4", "LX", "SDC", "MA", "LXn", "MAn") if a in agg.index]
    fig, axes = plt.subplots(1, len(cols), figsize=(12, 3.0))
    for ax, (c, t) in zip(axes, cols):
        _style(ax)
        if c not in agg:
            continue
        ax.bar(range(len(arms)), [agg.loc[a, c] for a in arms], color=[COLORS.get(a, INK) for a in arms])
        ax.set_xticks(range(len(arms)), arms, fontsize=7, rotation=45)
        ax.set_title(t, fontsize=8, color=INK, loc="left")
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
    for v, r in zip(visits, getattr(pol, "records", []) or []):
        v.update(r)
    return env, out, visits


def trajectory_specs(study: Path) -> dict[str, dict]:
    specs = {}
    for lab, kind in (("LX", "anc_first"), ("MA", "lexmarl"), ("LXn", "anc_first"), ("MAn", "lexmarl")):
        run = study / "runs" / ARM_RUNS[lab] / "seed_0"
        ch = run / "selection_choice.json"
        if ch.exists():
            ep_ = json.loads(ch.read_text())["pls_episode"]
            specs[lab] = {"kind": kind, "run": str(run), "ckpt": f"ep_{ep_:04d}", "name": lab, "group": lab}
    return specs


def select_trajectories(ep: pd.DataFrame) -> dict[str, tuple]:
    """Documented, non-cherry-picked cases (report set, clean, seed 0): the median sensitive pair and the median
    tolerant pair by fixed-100 outcome; MA's worst-toxicity episode and MA's lowest-dose tolerant episode."""
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.evaluation.plan import historical_patient_set

    exp = load_experiment("configs/v2rl/pilot.yaml")
    keys = historical_patient_set("report", exp).keys(exp, "clean")
    index = {(k.draw.patient_id, k.anc_set): i for i, k in enumerate(keys)}
    f = ep[(ep.source == "report") & (ep.noise == "clean")]
    fx = f[f.group == "fixed_100"]
    sens = fx[fx.dsn_days >= 15].sort_values(["dsn_days", "patient_id", "anc_set"])
    tol = fx[fx.dsn_days == 0].sort_values(["tumour_control", "patient_id", "anc_set"])

    def mid(d):
        r = d.iloc[(len(d) - 1) // 2]
        return r.patient_id, r.anc_set

    sel = {"median sensitive": mid(sens), "median tolerant": mid(tol)}
    e = f[f.policy == f"{GROUPS['MA']}/seed_0"]
    if len(e):
        w = e.sort_values(["dsn_days", "patient_id"], ascending=[False, True]).iloc[0]
        sel["MA worst toxicity"] = (w.patient_id, w.anc_set)
        tk = set(zip(tol.patient_id, tol.anc_set))
        et = e[[(p, a) in tk for p, a in zip(e.patient_id, e.anc_set)]]
        if len(et):
            u = et.sort_values(["cum_dose", "patient_id"]).iloc[0]
            sel["MA lowest-dose tolerant"] = (u.patient_id, u.anc_set)
    return {k: (p, a, index[(p, a)]) for k, (p, a) in sel.items()}


def fig_trajectories(cases: dict, specs: dict, out_dir: Path) -> list[dict]:
    """One figure per case (columns: LX, MA, LXn, MAn; rows: dose and specialist decisions, ANC, tumour, budget)."""
    import matplotlib.pyplot as plt

    from oncorl.v2rl.env import DT_DAYS

    arms = [a for a in ("LX", "MA", "LXn", "MAn") if a in specs]
    n = len(arms)
    rows = []
    for case, (pid, anc, idx) in cases.items():
        fig, axes = plt.subplots(4, n, figsize=(2.6 * n + 0.8, 8.0), sharex=True, sharey="row", squeeze=False)
        col = 0
        for lab in arms:
            env, o, visits = _simulate(specs[lab], idx)
            t = np.arange(1, len(env.anc_true_series) + 1) * DT_DAYS
            ax0, ax1, ax2, ax3 = axes[:, col]
            for ax in (ax0, ax1, ax2, ax3):
                _style(ax)
            c = COLORS[lab]
            days = [v["visit_day"] for v in visits]
            ax0.bar(days, [v["dose"] for v in visits], width=4, color=c, label="administered")
            if "mx_ceiling" in visits[0]:
                ax0.scatter(days, [v["mx_ceiling"] for v in visits], marker="_", s=70, color=INK,
                            label="X ceiling", zorder=3)
                ax0.scatter(days, [v["mx_request"] for v in visits], marker=".", s=18, color="#e34948",
                            label="O request = f·c", zorder=4)
            held = [v["visit_day"] for v in visits if v["held"]]
            ax0.scatter(held, [2] * len(held), marker="x", s=14, color=INK, label="hold")
            ax0.set_ylim(0, 108)
            ax1.plot(t, env.anc_true_series, color=c, lw=1)
            labs = [d for d in env.labs if d.value is not None]
            ax1.scatter([d.day for d in labs], [d.value for d in labs], s=8, color=INK, zorder=3)
            ax1.axhline(0.5, color="#e34948", lw=0.8, ls="--")
            ax1.axhline(1.5, color=MUTED, lw=0.8, ls=":")
            ax1.set_yscale("log")
            sd = [(d, tr / env.sld0_true) for d, tr, _ in env.scans]
            ax2.plot([s[0] for s in sd], [s[1] for s in sd], marker="o", ms=3, color=c, lw=1)
            sev = np.asarray(env.anc_true_series) < 0.5
            ax3.plot(t, BUDGET - np.cumsum(sev) * DT_DAYS, color=c, lw=1.2, label="true remaining budget")
            ph = [v.get("mx_phat_days", v.get("af_phat_days")) for v in visits]
            if all(p is not None for p in ph):
                ax3.scatter(days, [BUDGET - p for p in ph], s=10, color=INK, label="estimated (B − 7·P̂)", zorder=3)
            ax3.axhline(0, color="#e34948", lw=0.8, ls="--")
            ax0.set_title(f"{case}\n{lab}: DSN {o['dsn_days']:.1f} d, TC {o['tumour_control']:.2f}", fontsize=7,
                          color=INK, loc="left")
            rows.append({"case": case, "arm": lab, "patient_id": pid, "anc_set": anc, **{k: o[k] for k in (
                "dsn_days", "tumour_control", "cum_dose", "anc_nadir", "n_doses", "forced_holds", "requested_holds")}})
            col += 1
        axes[0, 0].set_ylabel("dose (mg/m²)", fontsize=8)
        axes[1, 0].set_ylabel("ANC ×10⁹/L (log; dots measured)", fontsize=8)
        axes[2, 0].set_ylabel("true SLD / baseline", fontsize=8)
        axes[3, 0].set_ylabel("remaining DSN budget (days)", fontsize=8)
        for ax in axes[3]:
            ax.set_xlabel("day", fontsize=8)
        axes[0, 1 if n > 1 else 0].legend(fontsize=6, frameon=False, loc="upper right")
        axes[3, 0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"{case} ({pid}, {anc}): report set, clean, seed 0, patient-level-rule checkpoints", fontsize=9,
                     color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_trajectories_{case.replace(' ', '_').replace('-', '_')}.png", dpi=140)
        plt.close(fig)
    return rows


# ------------------------------------------------------------------------------------------------ hypotheses
def _called(ct: pd.DataFrame, view: str, contrast: str, metric: str = "adj") -> tuple[str, str, float]:
    r = ct[(ct.view == view) & (ct.contrast == contrast) & (ct.metric == metric)]
    if r.empty:
        return "missing", "missing", float("nan")
    return r.iloc[0].called, r.iloc[0].verdict, float(r.iloc[0].point)


def evaluate_hypotheses(prim: pd.DataFrame, ct: pd.DataFrame, at: pd.DataFrame, ps: pd.DataFrame,
                        mc: pd.DataFrame, cf: pd.DataFrame, flags: pd.DataFrame, fs: pd.DataFrame,
                        probe: pd.DataFrame | None) -> dict:
    """The pre-registered decision rules of spec §9 (with amendment A1), applied mechanically to the tables."""
    P = {r["id"]: r for _, r in prim.iterrows()}
    res: dict = {}

    def pc(pid):
        return P[pid].called if pid in P else "missing"

    def pv(pid):
        return P[pid].verdict if pid in P else "missing"

    # H1
    a = at[at.view == "hist/report/clean"].set_index("arm")
    gap = float(a.loc["K4", "dsn"] - a.loc["LXh", "dsn"]) if {"K4", "LXh"} <= set(a.index) else float("nan")
    h1 = ("not explained by lower toxicity" if pc("P1") == "higher" else
          "explained by lower toxicity" if pc("P1") == "lower" or pv("P1").startswith("equivalent") else
          "inconclusive")
    sens = {}
    if len(fs):
        for fr in ("dense_tuned", "hindsight_envelope"):
            r = fs[(fs.frontier == fr) & (fs.view == "hist/report/clean") & (fs.contrast == "LXh-K4")]
            if len(r):
                sens[fr] = {"point": float(r.point.iloc[0]), "called": r.called.iloc[0], "verdict": r.verdict.iloc[0]}
    res["H1"] = {"verdict": h1, "P1": pv("P1"), "dsn_K4_minus_LXh": gap,
                 "frontier_dependence_stated": bool(abs(gap) > 1.5), "frontier_sensitivity": sens}
    # H2
    v1 = "pls/report/clean"
    m = mc[(mc.view == v1) & (mc.contrast == "MA-LX")].set_index("metric")
    worse = [k for k in ("viol_share", "excess_days", "prolonged", "nadir_lt02") if k in m.index and
             m.loc[k, "called"] == "higher"]
    pss = ps[ps.view == v1]
    lx_mean = float(pss[pss.arm == "LX"].adj.mean()) if (pss.arm == "LX").any() else float("nan")
    n_above = int((pss[pss.arm == "MA"].adj > lx_mean).sum())
    cfc = cf[(cf.view == v1) & (cf.arm == "MA")] if len(cf) else pd.DataFrame()

    def cfcall(contrast, metric="adj"):
        r = cfc[(cfc.contrast == contrast) & (cfc.metric == metric)] if len(cfc) else cfc
        return r.called.iloc[0] if len(r) else "missing"

    o_contrib = cfcall("MA-MAOc") == "higher"
    x_contrib = cfcall("MA-MAX100") == "higher" or cfcall("MA-MAX100", "viol_share") == "lower"
    crit = {"a_P2_called_positive": pc("P2") == "higher", "b_no_patient_level_deterioration": not worse,
            "c_seed_consistency_4_of_5": n_above >= 4, "d_oncology_contributes": o_contrib,
            "d_toxicity_contributes": x_contrib, "e_P4_not_called_negative": pc("P4") != "lower"}
    supported = all(crit.values())
    spec_call = _called(ct, v1, "MA-SDC")[0]
    robust = bool(P["P2"].robust_within_study) if "P2" in P else False
    if pc("P2") == "lower":
        h2 = "refuted"
    elif supported and spec_call == "higher" and robust:
        h2 = "strongly supported"
    elif supported:
        h2 = "supported"
    elif pv("P2").startswith("equivalent"):
        h2 = "not supported (equivalent within ±0.05)"
    elif pc("P2") != "higher":
        h2 = "not supported (inconclusive)"
    else:
        h2 = "not supported (criteria unmet: " + ", ".join(k for k, v in crit.items() if not v) + ")"
    res["H2"] = {"verdict": h2, "criteria": crit, "worse_metrics": worse, "MA_seeds_above_LX_mean": n_above,
                 "MA_minus_SDC": _called(ct, v1, "MA-SDC"), "P2": pv("P2"),
                 "counterfactual_calls": {c: cfcall(c) for c in ("MA-MAOc", "MA-MAX100", "MA-MAXrule", "MA-MAXgrid")},
                 "MA_minus_X100_viol_share": cfcall("MA-MAX100", "viol_share")}
    # H3, H4
    n3 = sum(pc(x) == "higher" for x in ("P3", "P6"))
    res["H3"] = {"verdict": "restored" if n3 == 2 else "partly restored" if n3 == 1 else "not restored",
                 "P3": pv("P3"), "P6": pv("P6"), "clean_cost_LXn_minus_LX": _called(ct, v1, "LXn-LX")}
    res["H4"] = {"verdict": "supported" if pc("P4") == "higher" else "not supported", "P4": pv("P4")}
    # H5
    h5 = {}
    if probe is not None and len(probe):
        for _, r in probe.iterrows():
            h5[f"{r.a} minus {r.b}"] = {"point": float(r.point), "lo": float(r.lo), "hi": float(r.hi),
                                        "verdict": "improved" if r.lo > 0 else "worse" if r.hi < 0 else
                                        "no detectable difference"}
    res["H5"] = h5
    # H6
    h6 = {}
    for con, view in (("MA-LX", v1), ("LXn-LX", "pls/report/medium"), ("MAn-LXn", "pls/report/medium")):
        mm = mc[(mc.view == view) & (mc.contrast == con)].set_index("metric")
        h6[f"{con} ({view})"] = {k: (mm.loc[k, "called"], float(mm.loc[k, "point"])) for k in
                                ("prolonged", "nadir_lt02", "mean_abs_dchange") if k in mm.index}
    res["H6"] = h6
    # foundation
    dq = {lab: disqualified(flags, lab, True) for lab in NEW} if len(flags) else {}
    dq_w = {lab: disqualified(flags, lab, False) for lab in NEW} if len(flags) else {}
    clean_ok = _called(ct, v1, "LXn-LX")[0] != "lower"
    noise_pref = res["H3"]["verdict"] != "not restored" and clean_ok
    ma_pref_clean, ma_pref_noise = h2.startswith(("supported", "strongly")), res["H4"]["verdict"] == "supported"
    if noise_pref:
        cand = "MAn" if ma_pref_noise else "LXn"
    else:
        cand = "MA" if ma_pref_clean else "LX"
    res["foundation"] = {"candidate_before_flags": cand, "disqualifying_flags_bound_aware": dq.get(cand, []),
                         "disqualifying_flags_as_written": dq_w.get(cand, []),
                         "recommended": cand if not dq.get(cand) else None,
                         "noise_trained_preferred": noise_pref, "multi_agent_preferred_clean": ma_pref_clean,
                         "multi_agent_preferred_noise": ma_pref_noise, "all_disqualifications_bound_aware": dq,
                         "all_disqualifications_as_written": dq_w}
    return res


# ------------------------------------------------------------------------------------------------ main
def _row(ct: pd.DataFrame, contrast: str, metric: str = "adj") -> dict:
    r = ct[(ct.contrast == contrast) & (ct.metric == metric)]
    return r.iloc[0].to_dict() if len(r) else {}


def main(a) -> int:
    study, out = Path(a.study), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep, vis = load(study, visits=True)
    cts, ats, pss, store = [], [], [], {}
    for kind, src, noise in VIEWS:
        rows, present = view_rows(ep, kind, src, noise)
        if len(present) < 1:
            continue
        tag = f"{kind}/{src}/{noise}"
        ct, at, ps = stats(rows, make_design(present), tag)
        cts.append(ct), ats.append(at), pss.append(ps)
        store[tag] = (rows, present, ct, at, ps)
        print(f"view {tag}: arms {present}", flush=True)
    ct_all, at_all, ps_all = (pd.concat(x, ignore_index=True) for x in (cts, ats, pss))
    ct_all.to_csv(out / "contrasts.csv", index=False)
    at_all.to_csv(out / "arms.csv", index=False)
    ps_all.to_csv(out / "per_seed.csv", index=False)

    # primary family P1-P7 with Bonferroni
    prim = []
    for pid, x, y, kind, src, noise in PRIMARY:
        tag = f"{kind}/{src}/{noise}"
        if tag not in store:
            continue
        _, present, ct, _, ps = store[tag]
        r = _row(ct, f"{x}-{y}")
        if not r:
            continue
        m95, lo95, hi95, kd = seed_interval(ps, x, y, 0.95)
        mb, lob, hib, _ = seed_interval(ps, x, y, 1 - 0.05 / K_PRIMARY)
        prim.append({"id": pid, "contrast": f"{x}-{y}", "view": tag, **{k: r[k] for k in (
            "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "t_kind", "called", "verdict")},
            "t_lo_check": lo95, "t_hi_check": hi95, "t_lo_bonf": lob, "t_hi_bonf": hib,
            "bonferroni_excludes_0": bool(lob > 0 or hib < 0),
            "robust_within_study": bool(r["called"] in ("higher", "lower") and (lob > 0 or hib < 0))})
    prim = pd.DataFrame(prim)
    prim.to_csv(out / "primary_contrasts.csv", index=False)
    if len(prim):
        dev = float(np.max(np.abs(np.r_[prim.t_lo - prim.t_lo_check, prim.t_hi - prim.t_hi_check])))
        print(f"seed-t reconstruction max deviation from canonical: {dev:.2e}", flush=True)

    # patient level, specialists, overestimation
    pm_tabs, pm_seed_tabs, mc_tabs, sd_tabs, ov_tabs = [], [], [], [], []
    for tag in ("pls/report/clean", "pls/report/medium", "hist/report/clean"):
        if tag not in store:
            continue
        rows, present, *_ = store[tag]
        v = patient_frame(rows, vis, ep)
        agg, per_seed = patient_summary(v)
        pm_tabs.append(agg.assign(view=tag))
        pm_seed_tabs.append(per_seed.assign(view=tag))
        mc_tabs.append(metric_contrasts(v, present, tag))
        sd_tabs.append(specialist_diagnostics(vis, rows[rows.label.notna()], ep, tag))
        if tag == "pls/report/clean":
            ov_tabs.append(first_visit_overestimation(vis, rows[rows.label.notna()]))
    pm = pd.concat(pm_tabs)
    pm.to_csv(out / "patient_level.csv")
    pm_seed = pd.concat(pm_seed_tabs, ignore_index=True)
    pm_seed.to_csv(out / "patient_level_per_seed.csv", index=False)
    mc = pd.concat(mc_tabs, ignore_index=True)
    mc.to_csv(out / "patient_metric_contrasts.csv", index=False)
    sd = pd.concat(sd_tabs, ignore_index=True)
    sd.to_csv(out / "specialist_diagnostics.csv", index=False)
    ov = pd.concat(ov_tabs, ignore_index=True) if ov_tabs else pd.DataFrame()
    ov.to_csv(out / "critic_overestimation.csv", index=False)

    # counterfactual specialist replacements
    cf_tabs = []
    for arm in ("MA", "MAn", "SDC"):
        g = GROUPS[arm]
        variants = {f"{arm}{CF_LABELS[k]}": f"{g}~{k}" for k in CF_LABELS if (ep.group == f"{g}~{k}").any()}
        if not variants:
            continue
        for noise in ("clean", "medium"):
            rows, present = view_rows(ep, "pls", "report", noise, labels=(arm,), extra=variants)
            if arm not in present or len(present) < 2:
                continue
            fam = {lab: FAMILIES[arm] for lab in present}
            cons = [(arm, v) for v in present if v != arm] + [(v, "D") for v in present]
            de = StudyDesign(name="lexmarl_counterfactual", arms={lab: f"arm_{lab}" for lab in present},
                             families=fam, contrasts=cons)
            ct, at, _ = stats(rows, de, f"pls/report/{noise}")
            v = patient_frame(rows, vis, ep)
            vv = v.copy()
            vv["tumour_control"] = vv.viol
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv = contrast_table(Panel(vv[vv.group != "fixed_100"], de), N_BOOT)
            cv = cv[cv.metric == "tc"].assign(metric="viol_share", view=f"pls/report/{noise}")
            cv["verdict"] = cv.apply(equivalence, axis=1)
            cf_tabs.append(pd.concat([ct[ct.metric.isin(["adj", "tc", "dsn"])], cv]).assign(arm=arm))
            agg, _ = patient_summary(v)
            agg.assign(view=f"pls/report/{noise}", counterfactual_of=arm).to_csv(
                out / f"counterfactual_patient_{arm}_{noise}.csv")
            at.assign(counterfactual_of=arm).to_csv(out / f"counterfactual_arms_{arm}_{noise}.csv", index=False)
    cf = pd.concat(cf_tabs, ignore_index=True) if cf_tabs else pd.DataFrame()
    cf.to_csv(out / "counterfactual_contrasts.csv", index=False)

    # training diagnostics and flags
    flags = training_diagnostics(study, sd[sd.view == "pls/report/clean"] if len(sd) else sd,
                                 pm_seed[pm_seed.view == "pls/report/clean"], ov)
    flags.to_csv(out / "training_diagnostics.csv", index=False)

    # selection summaries
    sel_rows = []
    for lab, d in ARM_RUNS.items():
        f = study / "runs" / d / "selection_summary.csv"
        if f.exists():
            sel_rows.append(pd.read_csv(f).assign(label=lab))
    sel = pd.concat(sel_rows, ignore_index=True) if sel_rows else pd.DataFrame()
    sel.to_csv(out / "selection_summary.csv", index=False)

    # frontier sensitivity
    fs = frontier_sensitivity(ep)
    fs.to_csv(out / "frontier_sensitivity.csv", index=False)

    # figures
    for tag in ("pls/report/clean", "pls/report/medium", "hist/report/clean"):
        if tag in store:
            rows, present, ct, at, ps = store[tag]
            fig_tradeoff(at, rows, ps, out / f"fig_tradeoff_{tag.replace('/', '_')}.png",
                         f"Matched-toxicity trade-off, {tag} (seed means faint; arm means with bootstrap 95%)")
    if len(prim):
        fig_forest(prim, out / "fig_primary_contrasts.png")
    fig_training(study, out / "fig_training.png")
    if len(sd):
        fig_specialists(sd[sd.view == "pls/report/clean"],
                        cf[(cf.metric == "adj") & (cf.arm == "MA") & ~cf.contrast.str.endswith("-D")] if len(cf)
                        else cf, out / "fig_specialists.png")
    fig_patient_metrics(pm[pm.view == "pls/report/clean"].drop(columns="view"), out / "fig_patient_metrics.png")
    specs = trajectory_specs(study)
    traj = []
    if specs:
        traj = fig_trajectories(select_trajectories(ep), specs, out)
    pd.DataFrame(traj).to_csv(out / "trajectory_cases.csv", index=False)

    probe_path = study / "probe" / "probe_differences.csv"
    probe = pd.read_csv(probe_path) if probe_path.exists() else None
    hyp = evaluate_hypotheses(prim, ct_all, at_all, ps_all, mc, cf, flags, fs, probe) if len(prim) == K_PRIMARY \
        else {"note": "incomplete primary family"}
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=2, default=str))
    summary = {"primary": prim.to_dict(orient="records") if len(prim) else [],
               "views": {k: v[1] for k, v in store.items()},
               "flags": flags[["label", "seed", "flags"]].to_dict(orient="records") if len(flags) else [],
               "disqualified_bound_aware": {lab: disqualified(flags, lab, True) for lab in NEW} if len(flags) else {},
               "disqualified_as_written": {lab: disqualified(flags, lab, False) for lab in NEW} if len(flags) else {}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(prim.to_string(index=False) if len(prim) else "no primary contrasts", flush=True)
    return 0
