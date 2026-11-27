"""Report of the full-scale SAC / multi-agent SAC study (docs/sac_full_scale_specification.md §5–§7).

Inputs: the saved comparator evaluation (``results/v2rl/structured_critic/online/eval``: A1, A2, HM, C1, CB, CS, tuned
rules, fixed 100), the historical LX rows (``anc_first_k10/eval_parts/lex_k10``), the ``lexmarl_k10`` evaluation parts
(LX, LXn = Arm A, MA, MAn), this study's evaluation parts and interventions (Arms B, C), runs, probe and launcher
records, and the ANC-first titration grid (frontier sensitivity). Statistics use the canonical package
(``oncorl.v2rl.stats``: polyline frontier, hierarchical bootstrap, seed-level t, both-intervals rule) with one shared
bootstrap per view; the primary family adds a Bonferroni seed-level interval and the two alternative frontiers.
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
from oncorl.v2rl.contrib.lexmarl.report import (
    COMP,
    GRID,
    LXH,
    PM_COLS,
    equivalence,
    patient_frame,
    patient_summary,
    sensitivity_groups,
    specialist_diagnostics,
)
from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table, per_seed_table

from .plan import ARM_A, ARMS, LEXMARL, SEEDS, STUDY

N_BOOT = 2000
K_PRIMARY = 5
BUDGET = 10.0
FRONTIER = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
RULES = FRONTIER + ("fixed_100",)
GROUPS = {"A1": "td3_clean_k10", "A2": "td3s_clean_k10", "HM": "matd3-hard_min-exec_clean_k10",
          "C1": "matd3_seq-adj20_clean_k10", "CB": "matd3_seqb-adj20_clean_k10", "CS": "matd3_seqs-adj20_clean_k10",
          "LXh": "lex_k10", "LX": "lex_clean_k10", "MA": "lmatd3_clean_k10", "MAn": "lmatd3_noise_k10",
          "LXn": "lex_noise_k10", "SAC": ARMS["B"].group, "MASAC": ARMS["C"].group}
COMP_ARMS = ("A1", "A2", "HM", "C1", "CB", "CS")
NEW = ("LX", "LXn", "MA", "MAn", "SAC", "MASAC")  # arms with a patient-level primary checkpoint, @hist and @last
ORDER = COMP_ARMS + ("LXh", "LX", "MA", "MAn", "LXn", "SAC", "MASAC")
FAMILIES = {"A1": "A", "A2": "A", "HM": "HM", "C1": "C1", "CB": "CB", "CS": "CS", "LXh": "LX", "LX": "LX",
            "LXn": "LX", "MA": "MA", "MAn": "MA", "SAC": "SAC", "MASAC": "MASAC"}
NAMES = {"A1": "original TD3", "A2": "structured-critic TD3", "HM": "hard-min MATD3", "C1": "coordinated MATD3",
         "CB": "bounded coordinated MATD3", "CS": "structured coordinated MATD3", "LXh": "lex TD3 (historical sel.)",
         "LX": "lex TD3", "MA": "lex MATD3", "MAn": "lex MATD3 noise-trained", "LXn": "lex TD3 noise-trained (Arm A)",
         "SAC": "lex SAC (Arm B)", "MASAC": "lex multi-agent SAC (Arm C)", "D": "titrate κ10 rule"}
TRAINING = {**{k: "clean / pooled Lagrangian" for k in COMP_ARMS}, "LXh": "clean / lexicographic",
            "LX": "clean / lexicographic", "MA": "clean / lexicographic", "MAn": "mixture / lexicographic",
            "LXn": "mixture / lexicographic", "SAC": "mixture / lexicographic", "MASAC": "mixture / lexicographic",
            "D": "tuned on training patients"}
PRIMARY = (("P1", "MASAC", "D"), ("P2", "MASAC", "LXn"), ("P3", "MASAC", "SAC"), ("P4", "SAC", "LXn"),
           ("P5", "SAC", "D"))
ACHIEVEMENTS = {"A": "P1", "B": "P2", "C": "P3"}
CONTRASTS = [(x, y) for _, x, y in PRIMARY] + \
    [(n, c) for n in ("MASAC", "SAC") for c in COMP_ARMS + ("LXh", "LX", "MA", "MAn")] + \
    [("LXn", "D"), ("MAn", "D"), ("LX", "D"), ("MAn", "LXn"), ("LXn", "LX"), ("MA", "D")]
VIEWS = (("pls", "report", "medium"), ("pls", "report", "clean"), ("pls", "confirm", "medium"),
         ("pls", "confirm", "clean"), ("last", "report", "medium"), ("last", "report", "clean"),
         ("hist", "report", "medium"), ("hist", "report", "clean"))
PRIMARY_VIEW = "pls/report/medium"
COLORS = {"LXn": "#eb6834", "SAC": "#2a78d6", "MASAC": "#1baf7a", "MAn": "#6250d6", "D": "#333333"}
FAINT = "#b9b9b4"
INK, MUTED, GRIDC = "#222222", "#6b6b6b", "#e4e4e0"
CF = {"o_ceiling": "MASAC_Oc", "x_100": "MASAC_X100"}


# ------------------------------------------------------------------------------------------------ loading
def _parts() -> list[Path]:
    out = [LXH] + [LEXMARL / "eval_parts" / p for p in ("lex_clean", "lex_noise", "lmatd3_clean", "lmatd3_noise")]
    for sub in ("eval", "counterfactual"):
        out += sorted(p for p in (STUDY / sub).glob("*/seed_*") if (p / "episodes.csv").exists())
    return out


VISIT_COLS = {"policy", "group", "source", "noise", "seed", "patient_id", "anc_set", "visit", "visit_day", "dose",
              "held", "hold_reason", "anc_visit_true", "anc_visit_measured", "severe_days", "dt_days"}


def _visit_col(c: str) -> bool:  # the columns the patient-level, specialist and trajectory analyses read
    return c in VISIT_COLS or c.startswith(("sc_", "mx_", "af_"))


def load(visits: bool = True) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    keep = {GROUPS[k] for k in COMP_ARMS}
    keep |= {g + "@last" for g in keep} | set(RULES)
    ep = pd.read_csv(COMP / "episodes.csv")
    ep = ep[ep.group.isin(keep) & ep.source.isin(["report", "confirm"])]
    eps, viss = [ep], []
    if visits:
        v = pd.read_csv(COMP / "visits.csv.gz", low_memory=False, usecols=_visit_col)
        viss.append(v[v.group.isin(keep) & v.source.isin(["report", "confirm"])])
    for part in _parts():
        if not (part / "episodes.csv").exists():
            continue
        eps.append(pd.read_csv(part / "episodes.csv"))
        if visits:
            viss.append(pd.read_csv(part / "visits.csv.gz", low_memory=False, usecols=_visit_col))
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
    return [g + "@hist", g] if label in NEW else [g]


def view_rows(ep: pd.DataFrame, kind: str, src: str, noise: str, labels=ORDER, extra: dict | None = None):
    """Rows of one view with each arm's group renamed ``arm_<label>`` (frontier and fixed rules unchanged)."""
    d = ep[(ep.source == src) & (ep.noise == noise)]
    rules = d[d.group.isin(RULES)]
    n_keys = len(rules[rules.group == "tuned_titrate_k10"])
    out, present = [rules], []
    mapping = {lab: label_groups(kind, lab) for lab in labels}
    for lab, g in (extra or {}).items():
        mapping[lab] = [g]
    for lab, groups in mapping.items():
        if kind == "hist" and lab in NEW and src != "report":
            continue
        if len(groups) == 2:  # per seed: the historical-rule checkpoint where it differs, else the shared one
            a, b = d[d.group == groups[0]], d[d.group == groups[1]]
            rows = pd.concat([a, b[~b.seed.isin(set(a.seed))]], ignore_index=True)
        else:
            rows = d[d.group == groups[0]]
        if rows.empty or not _complete(rows, n_keys):
            continue
        out.append(rows.assign(group=f"arm_{lab}", label=lab))
        present.append(lab)
    return pd.concat(out, ignore_index=True), present


def make_design(present: list[str], contrasts=None, families=None, name="sac_full_view") -> StudyDesign:
    fam = {**FAMILIES, **(families or {})}
    cons = [(x, y) for x, y in (contrasts or CONTRASTS) if x in present and (y == "D" or y in present)]
    return StudyDesign(name=name, arms={lab: f"arm_{lab}" for lab in present},
                       families={lab: fam[lab] for lab in present}, contrasts=cons,
                       names={k: v for k, v in NAMES.items() if k in present or k == "D"})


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


def seed_interval(ps: pd.DataFrame, x: str, y: str, level: float, fam=None) -> tuple[float, float, float, str]:
    """Seed-level t interval of adj(x) − adj(y) at any level (the canonical construction: one-sample against the
    rule, paired within a seed family, otherwise Welch)."""
    fam = fam or FAMILIES
    a = ps[ps.arm == x].set_index("seed").adj
    if y == "D":
        n = len(a)
        half = sps.t.ppf(0.5 + level / 2, n - 1) * a.std(ddof=1) / math.sqrt(n)
        return a.mean(), a.mean() - half, a.mean() + half, "one-sample t vs rule"
    b = ps[ps.arm == y].set_index("seed").adj
    if fam[x] == fam[y] and set(a.index) == set(b.index):
        dlt = a - b.reindex(a.index)
        n = len(dlt)
        half = sps.t.ppf(0.5 + level / 2, n - 1) * dlt.std(ddof=1) / math.sqrt(n)
        return dlt.mean(), dlt.mean() - half, dlt.mean() + half, "paired t (seeds)"
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    m = a.mean() - b.mean()
    half = sps.t.ppf(0.5 + level / 2, df) * se
    return m, m - half, m + half, "Welch t (seeds)"


def _row(ct: pd.DataFrame, contrast: str, metric: str = "adj") -> dict:
    r = ct[(ct.contrast == contrast) & (ct.metric == metric)]
    return r.iloc[0].to_dict() if len(r) else {}


# ------------------------------------------------------------------------------------------------ frontier
def frontier_sensitivity(ep: pd.DataFrame, views=(("pls", "report", "medium"), ("pls", "report", "clean"),
                                                  ("hist", "report", "medium"), ("hist", "report", "clean"))):
    """adj under (a) the dense frontier of rules tuned on training patients (κ 4–10, 15, 20) and (b) the hindsight
    upper concave envelope of the 24 grid rules on the same patients (method of ``lexmarl``)."""
    if not GRID.exists():
        return pd.DataFrame()
    grid = pd.read_csv(GRID)
    picks = intermediate_kappa_rules()
    dense = list(dict.fromkeys(f"grid_{n}" for n in picks.values()))
    out = []
    for kind, src, noise in views:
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
                                "name": f"sac_full_{name}"})
            x = pd.concat([rows, gv[gv.group.isin(fr)]], ignore_index=True)
            ct, _, _ = stats(x, de, f"{kind}/{src}/{noise}")
            out.append(ct[ct.metric == "adj"].assign(frontier=name, frontier_rules=";".join(fr)))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ primary family
def primary_family(store: dict, fs: pd.DataFrame, tag: str = PRIMARY_VIEW) -> pd.DataFrame:
    _, present, ct, _, ps = store[tag]
    out = []
    for pid, x, y in PRIMARY:
        r = _row(ct, f"{x}-{y}")
        if not r:
            continue
        _, lo95, hi95, _ = seed_interval(ps, x, y, 0.95)
        _, lob, hib, _ = seed_interval(ps, x, y, 1 - 0.05 / K_PRIMARY)
        rec = {"id": pid, "contrast": f"{x}-{y}", "view": tag,
               **{k: r[k] for k in ("point", "boot_lo", "boot_hi", "t_lo", "t_hi", "t_kind", "called", "verdict")},
               "t_lo_check": lo95, "t_hi_check": hi95, "t_lo_bonf": lob, "t_hi_bonf": hib,
               "bonf_direction": "higher" if lob > 0 else ("lower" if hib < 0 else "none")}
        for name in ("dense_tuned", "hindsight_envelope"):
            f = fs[(fs.view == tag) & (fs.frontier == name) & (fs.contrast == f"{x}-{y}")] if len(fs) else fs
            rec[f"{name}_point"] = float(f.point.iloc[0]) if len(f) else np.nan
            rec[f"{name}_called"] = str(f.called.iloc[0]) if len(f) else "missing"
        rec["claim"], rec["claim_detail"] = claim_level(rec)
        a = ps[ps.arm == x].set_index("seed").adj
        rec["seeds_x"] = ";".join(f"{s}:{v:+.3f}" for s, v in a.items())
        if y != "D":
            b = ps[ps.arm == y].set_index("seed").adj
            rec["seeds_y"] = ";".join(f"{s}:{v:+.3f}" for s, v in b.items())
            sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        else:
            sd = a.std(ddof=1)
        rec["effect_size_seed_d"] = float(r["point"] / sd) if sd > 0 else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def claim_level(rec: dict) -> tuple[str, str]:
    """Spec §6: established / supported but sensitive / not established / contradicted."""
    called = rec["called"]
    if called == "lower":
        return "contradicted", "called lower than the comparator"
    if called != "higher":
        return "not established", ("both intervals within ±0.05 (equivalent)" if rec["verdict"].startswith("equiv")
                                   else "inconclusive (not equivalence)")
    fails = []
    if rec["bonf_direction"] != "higher":
        fails.append("Bonferroni seed-level interval includes 0")
    for name in ("dense_tuned", "hindsight_envelope"):
        if rec[f"{name}_called"] != "higher":
            fails.append(f"not called under the {name.replace('_', ' ')} frontier")
    if not fails:
        return "established", "called, Bonferroni-robust and called under both alternative frontiers"
    return "supported but sensitive", "; ".join(fails)


# ------------------------------------------------------------------------------------------------ robustness
def per_anc_model(store: dict, tags=(PRIMARY_VIEW, "pls/report/clean")) -> pd.DataFrame:
    out = []
    for tag in tags:
        if tag not in store:
            continue
        rows, present, *_ = store[tag]
        cons = [(x, y) for _, x, y in PRIMARY] + [("LXn", "D"), ("MAn", "D")]
        if not any(x in present and (y == "D" or y in present) for x, y in cons):
            continue
        de = make_design(present, cons)
        for anc in sorted(rows.anc_set.unique()):
            ct, at, _ = stats(rows[rows.anc_set == anc], de, tag)
            out.append(ct[ct.metric.isin(["adj", "tc", "dsn"])].assign(anc_set=anc))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


METRICS = {"viol_share": ("viol", None), "excess_days": ("excess", None), "prolonged": ("prolonged_severe", None),
           "nadir_lt02": ("nadir_lt02", None), "mean_abs_dchange": ("mean_abs_dchange", None),
           "req_hold_share": ("req_hold_share", None), "premature_stop": ("premature_stop", None),
           "anc_recovered_share": ("anc_recovered_share", None), "forced_holds": ("forced_holds", None),
           "cum_dose": ("cum_dose", None), "dsn_sensitive": ("dsn_days", "sensitive"),
           "tc_sensitive": ("tumour_control", "sensitive"), "viol_sensitive": ("viol", "sensitive"),
           "cum_dose_tolerant": ("cum_dose", "tolerant"), "tc_tolerant": ("tumour_control", "tolerant")}


def metric_contrasts(v: pd.DataFrame, present: list[str], tag: str) -> pd.DataFrame:
    """Patient-level safety metrics with both intervals for the primary pairs (the metric replaces tumour control
    in a Panel; subgroup metrics restrict every arm and rule to the same patient × ANC pairs)."""
    dd = make_design(present, [(x, y) for _, x, y in PRIMARY] + [("LXn", "D"), ("MAn", "D"), ("MASAC", "MAn")],
                     name="sac_full_patient_metrics")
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
    res["verdict"] = res.apply(equivalence, axis=1)
    res.insert(0, "view", tag)
    return res


# ------------------------------------------------------------------------------------------------ specialists
def masac_specialists(vis: pd.DataFrame, rows: pd.DataFrame, ep_all: pd.DataFrame, tag: str,
                      label: str = "MASAC") -> pd.DataFrame:
    """Per seed: ceilings, fractions, executed doses, holds by specialist, binding, infeasibility and patient
    specificity of the ceiling (sensitivity groups; rank correlation of patient-mean ceiling with fixed-100 DSN)."""
    sens = sensitivity_groups(ep_all)
    r = rows[rows.label == label]
    x = vis[vis.policy.isin(set(r.policy)) & vis.source.isin(set(r.source)) & vis.noise.isin(set(r.noise))]
    out = []
    for pol, g in x.groupby("policy"):
        dosed = g[g.dose > 0]
        gm = g.merge(sens, on=["source", "noise", "patient_id", "anc_set"], how="left")
        pm = gm.groupby(["patient_id", "anc_set"]).agg(c=("sc_ceiling", "mean"), s=("dsn_fixed100", "first"))
        out.append({
            "view": tag, "label": label, "seed": int(r[r.policy == pol].seed.iloc[0]), "decisions": len(g),
            "mean_ceiling": float(g.sc_ceiling.mean()), "mean_frac": float(g.sc_frac.mean()),
            "mean_request": float(g.sc_request.mean()), "mean_dose_dosed": float(dosed.dose.mean()),
            "x_hold_share": float((g.sc_ceiling < 5).mean()),
            "o_hold_share": float(((g.sc_request < 5) & (g.sc_ceiling >= 5)).mean()),
            "mandatory_hold_share": float((g.hold_reason == "anc_below_threshold").mean()),
            "voluntary_hold_share": float((g.hold_reason == "below_min_dose").mean()),
            "frac_gt098_dosed": float((dosed.sc_frac > 0.98).mean()) if len(dosed) else np.nan,
            "o_material_below_ceiling": float(((g.sc_ceiling - g.sc_request) > 5).mean()),
            "ceiling_lt_100_share": float((g.sc_ceiling < 99).mean()),
            "ceiling_infeasible_share": float(g.sc_ceiling_infeasible.mean()),
            "exec_infeasible_share": float(g.sc_exec_infeasible.mean()),
            "ceiling_sensitive": float(gm[gm.sensitivity == "sensitive"].sc_ceiling.mean()),
            "ceiling_intermediate": float(gm[gm.sensitivity == "intermediate"].sc_ceiling.mean()),
            "ceiling_tolerant": float(gm[gm.sensitivity == "tolerant"].sc_ceiling.mean()),
            "ceiling_spearman_fixed100_dsn": float(sps.spearmanr(pm.c, pm.s).correlation)})
    return pd.DataFrame(out)


CRITIC_COLS = {"sc": ("sc_qt", "sc_qc"), "af": ("af_qt", "af_qx"), "mx": ("mx_qt", "mx_qc")}


def critic_errors(vis: pd.DataFrame, rows: pd.DataFrame, tag: str) -> pd.DataFrame:
    """First-visit critic values against the realised episode returns (γ = 1 per cycle, so both are undiscounted
    sums of the same reward components): tumour critic Q_T1 − tumour return and toxicity critic Q_C1 − cost return,
    with their correlations across patient-episodes, per arm and seed."""
    out = []
    for lab in sorted(set(rows.label.dropna())):
        r = rows[rows.label == lab]
        x = vis[vis.policy.isin(set(r.policy)) & (vis.visit == 0) & vis.source.isin(set(r.source)) &
                vis.noise.isin(set(r.noise))]
        cols = next((c for c in CRITIC_COLS.values() if c[0] in x and x[c[0]].notna().any()), None)
        if cols is None:
            continue
        m = x[["policy", "patient_id", "anc_set", *cols]].merge(
            r[["policy", "patient_id", "anc_set", "tumour_return", "cost_return", "seed"]],
            on=["policy", "patient_id", "anc_set"])
        for s, g in m.groupby("seed"):
            out.append({"view": tag, "label": lab, "seed": int(s), "episodes": len(g),
                        "qt_minus_tumour_return": float((g[cols[0]] - g.tumour_return).mean()),
                        "qt_abs_error": float((g[cols[0]] - g.tumour_return).abs().mean()),
                        "qt_corr": float(np.corrcoef(g[cols[0]], g.tumour_return)[0, 1]),
                        "qc_minus_cost_return": float((g[cols[1]] - g.cost_return).mean()),
                        "qc_abs_error": float((g[cols[1]] - g.cost_return).abs().mean()),
                        "qc_corr": float(np.corrcoef(g[cols[1]], g.cost_return)[0, 1])})
    return pd.DataFrame(out)


def interventions(ep: pd.DataFrame, vis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MASAC against its two paired specialist replacements (oncology := ceiling, toxicity := 100)."""
    g = GROUPS["MASAC"]
    extra = {lab: f"{g}~{k}" for k, lab in CF.items() if (ep.group == f"{g}~{k}").any()}
    cts, pms = [], []
    if not extra:
        return pd.DataFrame(), pd.DataFrame()
    for noise in ("medium", "clean"):
        rows, present = view_rows(ep, "pls", "report", noise, labels=("MASAC",), extra=extra)
        if "MASAC" not in present or len(present) < 2:
            continue
        fam = {lab: "MASAC" for lab in present}
        cons = [("MASAC", v) for v in present if v != "MASAC"] + [(v, "D") for v in present]
        de = StudyDesign(name="sac_full_interventions", arms={lab: f"arm_{lab}" for lab in present}, families=fam,
                         contrasts=cons)
        ct, at, _ = stats(rows, de, f"pls/report/{noise}")
        v = patient_frame(rows, vis, ep)
        vv = v.copy()
        vv["tumour_control"] = vv.viol
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = contrast_table(Panel(vv[vv.group != "fixed_100"], de), N_BOOT)
        cv = cv[cv.metric == "tc"].assign(metric="viol_share", view=f"pls/report/{noise}")
        cv["verdict"] = cv.apply(equivalence, axis=1)
        cts.append(pd.concat([ct[ct.metric.isin(["adj", "tc", "dsn"])], cv]))
        agg, _ = patient_summary(v)
        pms.append(agg.assign(view=f"pls/report/{noise}"))
    return (pd.concat(cts, ignore_index=True) if cts else pd.DataFrame(),
            pd.concat(pms) if pms else pd.DataFrame())


SCREEN = Path("results/studies/screening_stage1/report")


def screening_persistence(ct_all: pd.DataFrame, at_all: pd.DataFrame) -> pd.DataFrame:
    """Stage 1 screening (3 seeds x 300 episodes; validation 25-99, medium, patient-level rule; reference S0) against
    the full-scale arms on the same partition and noise (not independent: it chose the shortlist) and on the primary
    reporting set."""
    f = SCREEN / "classification.csv"
    if not f.exists():
        return pd.DataFrame()
    c = pd.read_csv(f).set_index("sandbox")
    out = []
    for lab, sb in (("SAC", "S1"), ("MASAC", "S3")):
        rec = {"arm": lab, "sandbox": sb, "stage1_class": c.loc[sb, "class"],
               "stage1_adj": float(c.loc[sb, "adj_medium_pls"]), "stage1_minus_S0": float(c.loc[sb, "adj_minus_S0"]),
               "stage1_seed_adj": c.loc[sb, "seed_adj"]}
        for view in ("pls/confirm/medium", "pls/report/medium"):
            a = at_all[(at_all.view == view) & (at_all.arm == lab)]
            r = ct_all[(ct_all.view == view) & (ct_all.contrast == f"{lab}-LXn") & (ct_all.metric == "adj")]
            key = view.split("/")[1]
            rec[f"full_{key}_adj"] = float(a.adj.iloc[0]) if len(a) else np.nan
            if len(r):
                r = r.iloc[0]
                rec.update({f"full_{key}_minus_LXn": float(r.point), f"full_{key}_boot": f"[{r.boot_lo:+.3f}, "
                            f"{r.boot_hi:+.3f}]", f"full_{key}_t": f"[{r.t_lo:+.3f}, {r.t_hi:+.3f}]",
                            f"full_{key}_called": r.called})
        out.append(rec)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ training, compute
def _launcher_walls() -> dict:
    f = STUDY / "launcher_summary.json"
    out = {}
    if f.exists():
        for camp in json.loads(f.read_text()).get("campaigns", []):
            for j in camp["jobs"]:
                if j["name"].startswith("train/") and j.get("wall_s"):
                    out[j["name"]] = (float(j["wall_s"]), float(j.get("paused_s", 0.0)))
    return out


def training_table() -> pd.DataFrame:
    walls = _launcher_walls()
    runs = [("LXn", ARM_A["runs"], "lexmarl"), ("MAn", LEXMARL / "runs" / "lmatd3_noise_k10", "lexmarl")]
    runs += [(a.label, a.runs, "screening") for a in ARMS.values()]
    rows = []
    for lab, d, kind in runs:
        for s in SEEDS:
            rd = d / f"seed_{s}"
            if not (rd / "train_summary.json").exists() or not (rd / "episodes.csv").exists():
                continue
            ts = json.loads((rd / "train_summary.json").read_text())
            e = pd.read_csv(rd / "episodes.csv")
            u = pd.read_csv(rd / "updates.csv")
            ch = json.loads((rd / "selection_choice.json").read_text()) if (rd / "selection_choice.json").exists() \
                else {}
            late = u[u.episode >= u.episode.quantile(0.8)]
            tail = e[e.episode >= e.episode.max() - 249]
            n_ep = int(e.episode.max() + 1)
            if kind == "screening":
                crit, act = int(e.critic_updates.iloc[-1]), int(e.actor_updates.iloc[-1])
            else:  # lexmarl trainer: cumulative critic updates, one actor update per policy delay (2)
                crit, act = int(e["updates"].iloc[-1]), int(e["updates"].iloc[-1]) // 2
            wall, paused = walls.get(f"train/{lab}/seed_{s}", (ts.get("wall_s", np.nan), 0.0))
            rec = {"label": lab, "seed": s, "episodes": n_ep, "transitions": int(e.env_steps.sum()),
                   "patient_days": 189 * n_ep, "critic_updates": crit, "actor_updates": act,
                   "wall_min": wall / 60.0, "paused_min": paused / 60.0,
                   "campaign": "this study" if kind == "screening" else "lexmarl_k10 (reused)",
                   "pls_episode": ch.get("pls_episode"), "historical_episode": ch.get("historical_episode"),
                   "pls_reason": ch.get("pls_reason"), "max_dose_share_last250": float(tail.frac_request_ge99.mean()),
                   "req_hold_share_last250": float((tail.requested_holds / tail.env_steps).mean()),
                   "train_dsn_last250": float(tail.dsn_days.mean()), "train_tc_last250": float(tail.tumour_control
                                                                                               .mean()),
                   "nonfinite": bool(not np.isfinite(e.select_dtypes("number").values).all())}
            for col in ("alpha", "alpha_x", "alpha_o", "entropy", "entropy_x", "entropy_o", "actor_grad_norm",
                        "x_grad_norm", "o_grad_norm", "act_sat", "act_sat_low", "act_sat_high", "ceil_sat", "frac_sat",
                        "ceil_sat_high", "ceil_sat_low", "frac_sat_high", "frac_sat_low", "feasible_frac",
                        "x_infeasible_frac", "no_freedom_frac", "frac_at_ceiling", "ceiling_mean", "frac_mean",
                        "qt_td_abs", "qc_td_abs", "qx_td_abs", "qt_twin_gap", "phat_mae_days", "dq_da_t", "dq_da_c",
                        "dq_da_x"):
                if col in late:
                    rec[f"late_{col}"] = float(late[col].mean())
            for col in ("actor_grad_norm", "x_grad_norm", "o_grad_norm"):
                if col in late:
                    rec[f"zero_grad_share_{col}"] = float((late[col].dropna() < 1e-7).mean())
            if (rd / "selection_pls.csv").exists() and ch:
                sp = pd.read_csv(rd / "selection_pls.csv").set_index("episode")
                r = sp.loc[ch["pls_episode"]]
                rec.update(sel_tc=float(r.sel_tumour_control), sel_dsn=float(r.sel_dsn),
                           sel_viol_share=float(r.sel_viol_share), sel_cum_dose=float(r.sel_cum_dose),
                           sel_req_hold_share=float(r.sel_req_hold_share),
                           pls_feasible_checkpoints=int(sp.pls_feasible.sum()) if "pls_feasible" in sp else np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)


def flags_for(tr: pd.DataFrame, spec: pd.DataFrame, pm_seed: pd.DataFrame) -> pd.DataFrame:
    """Screening collapse flags (spec §7 of the screening study), applied per seed."""
    out = []
    sp = spec.set_index(["label", "seed"]) if len(spec) else pd.DataFrame()
    pm = pm_seed.set_index(["label", "seed"]) if len(pm_seed) else pd.DataFrame()
    for _, r in tr.iterrows():
        k, f = (r["label"], r["seed"]), []
        if r["nonfinite"]:
            f.append("non-finite")
        if r["max_dose_share_last250"] >= 0.9:
            f.append("maximum-dose collapse")
        if k in pm.index and (pm.loc[k, "cum_dose"] < 100 or pm.loc[k, "req_hold_share"] >= 0.5):
            f.append("zero-dose collapse")
        if k in sp.index and (sp.loc[k, "x_hold_share"] > 0.25 or sp.loc[k, "mean_ceiling"] < 30):
            f.append("toxicity-specialist collapse")
        if k in sp.index and sp.loc[k].get("frac_gt098_dosed", 0) > 0.95:
            f.append("oncology at ceiling")
        if k in pm.index and pm.loc[k, "premature_stop"] > 0.20:
            f.append("premature budget exhaustion")
        if k in pm.index and pm.loc[k, "req_hold_share"] > 0.25:
            f.append("excessive voluntary holds")
        for col in ("zero_grad_share_actor_grad_norm", "zero_grad_share_x_grad_norm", "zero_grad_share_o_grad_norm"):
            if col in r and r[col] == r[col] and r[col] > 0.25:
                f.append("vanishing gradient")
        out.append({"label": r["label"], "seed": r["seed"], "flags": "; ".join(dict.fromkeys(f))})
    return pd.DataFrame(out)


def seed_consistency(ps: pd.DataFrame, tag: str) -> pd.DataFrame:
    out = []
    lxn = ps[ps.arm == "LXn"].adj.mean() if (ps.arm == "LXn").any() else np.nan
    for lab in ("LXn", "SAC", "MASAC", "MAn"):
        a = ps[ps.arm == lab].adj
        if a.empty:
            continue
        out.append({"view": tag, "label": lab, "seeds": len(a), "adj_mean": a.mean(), "adj_sd": a.std(ddof=1),
                    "adj_min": a.min(), "adj_max": a.max(), "seeds_above_rule": int((a > 0).sum()),
                    "seeds_above_LXn_mean": int((a > lxn).sum()) if lab != "LXn" else np.nan})
    return pd.DataFrame(out)


def resource_summary(tr: pd.DataFrame) -> dict:
    out = {}
    for f in sorted(STUDY.glob("resources*.csv")):  # training log, then one per post/probe campaign
        r = pd.read_csv(f)
        tag = f.stem
        for col in ("free_level", "swap_used_mb", "load1", "active", "paused"):
            if col in r:
                out[f"{tag}_{col}_min"], out[f"{tag}_{col}_max"] = float(r[col].min()), float(r[col].max())
        out[f"{tag}_samples"] = int(len(r))
        out[f"{tag}_hours"] = float((r.t.max() - r.t.min()) / 3600.0) if "t" in r and len(r) > 1 else 0.0
    th = STUDY / "thermal.csv"
    if th.exists():
        x = pd.read_csv(th)
        out["thermal_samples"] = int(len(x))
        out["thermal_warnings"] = int((~x.pmset_therm.astype(str).str.contains("No thermal warning level")).sum())
    s = STUDY / "launcher_summary.json"
    if s.exists():
        camps = json.loads(s.read_text()).get("campaigns", [])
        out["campaigns"] = [{"finished_utc": c.get("finished_utc"), "jobs": len(c.get("jobs", [])),
                             "failed": sum(j["status"] in ("failed", "interrupted") for j in c.get("jobs", [])),
                             "incidents": len(c.get("incidents", []))} for c in camps]
    new = tr[tr.campaign == "this study"]
    if len(new):
        out["new_runs"] = int(len(new))
        out["new_cpu_hours"] = float(new.wall_min.sum() / 60.0)
        out["new_paused_hours"] = float(new.paused_min.sum() / 60.0)
        out["new_transitions"] = int(new.transitions.sum())
        out["new_patient_days"] = int(new.patient_days.sum())
        out["new_critic_updates"] = int(new.critic_updates.sum())
        out["new_actor_updates"] = int(new.actor_updates.sum())
    return out


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRIDC, linewidth=0.6)
    ax.set_axisbelow(True)


def _color(lab: str) -> str:
    return COLORS.get(lab, FAINT)


def fig_tradeoff(at: pd.DataFrame, rows: pd.DataFrame, ps: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    _style(ax)
    fr = rows[rows.group.isin(FRONTIER)].groupby("group")[["dsn_days", "tumour_control"]].mean()
    fr = fr.loc[[g for g in FRONTIER if g in fr.index]]
    ax.plot(fr.dsn_days, fr.tumour_control, "-", color=INK, lw=1.2, marker="s", ms=4, label="tuned rules κ5–κ20")
    for g, r in fr.iterrows():
        ax.annotate(g.replace("tuned_titrate_", ""), (r.dsn_days, r.tumour_control), fontsize=7, color=MUTED,
                    xytext=(3, -9), textcoords="offset points")
    a = at.set_index("arm")
    for lab in [x for x in ORDER if x in a.index]:
        c = _color(lab)
        s = ps[ps.arm == lab]
        main = lab in COLORS
        if main:
            ax.scatter(s.dsn, s.tc, s=14, color=c, alpha=0.35, edgecolor="none")
        ax.errorbar(a.loc[lab, "dsn"], a.loc[lab, "tc"],
                    xerr=[[a.loc[lab, "dsn"] - a.loc[lab, "dsn_lo"]], [a.loc[lab, "dsn_hi"] - a.loc[lab, "dsn"]]],
                    yerr=[[a.loc[lab, "tc"] - a.loc[lab, "tc_lo"]], [a.loc[lab, "tc_hi"] - a.loc[lab, "tc"]]],
                    fmt="o", ms=6 if main else 4, color=c, ecolor=c, elinewidth=1, capsize=0,
                    markeredgecolor="white", markeredgewidth=1, label=f"{lab}: {NAMES[lab]}" if main else None,
                    zorder=3 if main else 2)
        if not main:
            ax.annotate(lab, (a.loc[lab, "dsn"], a.loc[lab, "tc"]), fontsize=6.5, color=MUTED, xytext=(3, 3),
                        textcoords="offset points")
    ax.set_xlabel("mean days of severe neutropenia (DSN)", color=INK, fontsize=9)
    ax.set_ylabel("mean tumour control", color=INK, fontsize=9)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_forest(prim: pd.DataFrame, fs: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    _style(ax)
    y = np.arange(len(prim))[::-1]
    for yi, (_, r) in zip(y, prim.iterrows()):
        ax.plot([r.boot_lo, r.boot_hi], [yi + 0.12] * 2, color=INK, lw=2)
        ax.plot([r.t_lo, r.t_hi], [yi - 0.02] * 2, color=MUTED, lw=1.2)
        ax.plot([r.t_lo_bonf, r.t_hi_bonf], [yi - 0.16] * 2, color=MUTED, lw=1, ls=":")
        ax.plot(r.point, yi + 0.12, "o", color=INK, ms=5)
        for name, mk in (("dense_tuned", "^"), ("hindsight_envelope", "v")):
            v = r[f"{name}_point"]
            if v == v:
                ax.plot(v, yi + 0.12, mk, color=MUTED, ms=4, mfc="white")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.id} {r.contrast}" for _, r in prim.iterrows()], fontsize=8)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)", fontsize=9, color=INK)
    ax.set_title("Primary contrasts (validation 100–199, medium noise)\nthick: patient bootstrap 95%; thin: seed t "
                 "95%; dotted: seed t 99% (Bonferroni); ▲ dense, ▼ hindsight frontier",
                 fontsize=7.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_learning(out: Path) -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [("LXn", ARM_A["runs"])] + [(a.label, a.runs) for a in ARMS.values()]
    sel = []
    for lab, d in runs:
        for s in SEEDS:
            f = d / f"seed_{s}" / "selection.csv"
            if f.exists():
                sel.append(pd.read_csv(f).assign(label=lab, seed=s))
    if not sel:
        return pd.DataFrame()
    sel = pd.concat(sel, ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, col, name in zip(axes, ("sel_tumour_control", "sel_dsn", "sel_viol_share"),
                             ("tumour control", "mean DSN (days)", "share DSN > 10 days")):
        _style(ax)
        for lab, _ in runs:
            g = sel[sel.label == lab]
            if g.empty:
                continue
            for _, gs in g.groupby("seed"):
                ax.plot(gs.episode + 1, gs[col], color=_color(lab), lw=0.6, alpha=0.35)
            m = g.groupby("episode")[col].mean()
            ax.plot(m.index + 1, m.values, color=_color(lab), lw=2, label=lab)
        ax.set_title(f"selection set: {name}", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("training episodes", fontsize=8, color=INK)
    axes[2].axhline(0.10, color=MUTED, lw=0.8, ls="--")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return sel


def fig_specialists(sd: pd.DataFrame, cf: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = sd[sd.label == "MASAC"]
    if m.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax = axes[0]
    _style(ax)
    cols = ["ceiling_sensitive", "ceiling_intermediate", "ceiling_tolerant"]
    for i, (_, r) in enumerate(m.sort_values("seed").iterrows()):
        ax.plot(range(3), r[cols].values, "-o", color=COLORS["MASAC"], lw=1, ms=4, alpha=0.8,
                label="MASAC seeds" if i == 0 else None)
    man = sd[sd.label == "MAn"]
    for i, (_, r) in enumerate(man.sort_values("seed").iterrows()):
        if all(c in r and r[c] == r[c] for c in ("ceiling_sensitive", "ceiling_tolerant")):
            ax.plot([0, 2], [r.ceiling_sensitive, r.ceiling_tolerant], "--", color=COLORS["MAn"], lw=0.8, alpha=0.8,
                    label="MAn seeds" if i == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["sensitive", "intermediate", "tolerant"], fontsize=8)
    ax.set_ylabel("mean ceiling (mg/m²)", fontsize=8, color=INK)
    ax.set_title("toxicity-specialist ceiling by patient sensitivity", fontsize=8.5, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    _style(ax)
    c = cf[(cf.metric == "adj") & cf.contrast.str.startswith("MASAC-")] if len(cf) else cf
    if len(c):
        lab = [f"{r.contrast.replace('MASAC-', 'MASAC − ')} ({r['view'].split('/')[-1]})" for _, r in c.iterrows()]
        y = np.arange(len(c))[::-1]
        for yi, (_, r) in zip(y, c.iterrows()):
            ax.plot([r.boot_lo, r.boot_hi], [yi, yi], color=INK, lw=2)
            ax.plot([r.t_lo, r.t_hi], [yi - 0.15] * 2, color=MUTED, lw=1)
            ax.plot(r.point, yi, "o", color=INK, ms=5)
        ax.set_yticks(y)
        ax.set_yticklabels(lab, fontsize=7.5)
        ax.axvline(0, color=INK, lw=0.8)
    ax.set_title("learned specialist minus replacement (adj)", fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def select_cases(ep: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Documented, non-cherry-picked cases (validation 100–199, medium noise): the median sensitive and the median
    tolerant patient × ANC pair by fixed-100 DSN (ties: lower patient id)."""
    s = sensitivity_groups(ep)
    s = s[(s.source == "report") & (s.noise == "medium")]
    out = {}
    for grp in ("sensitive", "tolerant"):
        g = s[s.sensitivity == grp].sort_values(["dsn_fixed100", "patient_id", "anc_set"])
        if len(g):
            r = g.iloc[(len(g) - 1) // 2]
            out[grp] = (str(r.patient_id), str(r.anc_set))
    return out


def fig_trajectories(vis: pd.DataFrame, rows: pd.DataFrame, cases: dict, out_dir: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = []
    labs = [("D", "tuned_titrate_k10")] + [(lab, None) for lab in ("LXn", "SAC", "MASAC")]
    for name, (pid, anc) in cases.items():
        fig, axes = plt.subplots(3, len(labs), figsize=(11, 6.2), sharex=True, sharey="row")
        for j, (lab, grp) in enumerate(labs):
            if grp:
                pol = rows[rows.group == grp].policy.iloc[0]
            else:
                r = rows[(rows.label == lab) & (rows.seed == 0)]
                if r.empty:
                    continue
                pol = r.policy.iloc[0]
            v = vis[(vis.policy == pol) & (vis.source == "report") & (vis.noise == "medium") &
                    (vis.patient_id == pid) & (vis.anc_set == anc)].sort_values("visit")
            if v.empty:
                continue
            e = rows[(rows.policy == pol) & (rows.patient_id == pid) & (rows.anc_set == anc)].iloc[0]
            recs.append({"case": name, "patient_id": pid, "anc_set": anc, "arm": lab, "policy": pol,
                         "tumour_control": float(e.tumour_control), "dsn_days": float(e.dsn_days),
                         "cum_dose": float(e.cum_dose)})
            c = _color(lab)
            ax = axes[0, j]
            _style(ax)
            ax.bar(v.visit_day, v.dose, width=3, color=c, label="dose given")
            if lab == "MASAC" and "sc_ceiling" in v and v.sc_ceiling.notna().any():  # toxicity-specialist ceiling
                ax.step(v.visit_day, v.sc_ceiling, where="post", color=INK, lw=0.8, ls="--", label="ceiling")
                ax.legend(fontsize=6.5, frameon=False)
            ax.set_title(f"{lab}: TC {e.tumour_control:.2f}, DSN {e.dsn_days:.1f} d", fontsize=8, color=INK,
                         loc="left")
            ax = axes[1, j]
            _style(ax)
            ax.plot(v.visit_day, v.anc_visit_true, "-o", color=c, lw=1, ms=3, label="true")
            ax.plot(v.visit_day, v.anc_visit_measured, "x", color=MUTED, ms=3, label="measured")
            ax.axhline(1.5, color=MUTED, lw=0.7, ls="--")
            if j == 0:
                ax.legend(fontsize=6.5, frameon=False)
            ax = axes[2, j]
            _style(ax)
            # severe days accrue over the interval after each visit: plot at the interval's end, from (0, 0)
            ax.plot(np.r_[0.0, v.visit_day + v.dt_days], np.r_[0.0, v.severe_days.cumsum()], color=c, lw=1.5)
            ax.axhline(BUDGET, color=MUTED, lw=0.7, ls="--")
            ax.set_xlabel("day", fontsize=8)
        axes[0, 0].set_ylabel("dose (mg/m²)", fontsize=8)
        axes[1, 0].set_ylabel("ANC at visit (10⁹/L)", fontsize=8)
        axes[2, 0].set_ylabel("cumulative severe days", fontsize=8)
        fig.suptitle(f"Median {name} case: patient {pid}, ANC model {anc}, medium noise, seed 0",
                     fontsize=9, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_trajectory_{name}.png", dpi=150)
        plt.close(fig)
    return recs


# ------------------------------------------------------------------------------------------------ main
def main(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep, vis = load(visits=True)
    cts, ats, pss, store = [], [], [], {}
    for kind, src, noise in VIEWS:
        rows, present = view_rows(ep, kind, src, noise)
        if not present:
            continue
        tag = f"{kind}/{src}/{noise}"
        ct, at, ps = stats(rows, make_design(present), tag)
        cts.append(ct), ats.append(at), pss.append(ps)
        store[tag] = (rows, present, ct, at, ps)
        print(f"view {tag}: arms {present}", flush=True)
    ct_all, at_all, ps_all = (pd.concat(x, ignore_index=True) for x in (cts, ats, pss))
    at_all["training"] = at_all.arm.map(TRAINING)
    ct_all.to_csv(out / "contrasts.csv", index=False)
    at_all.to_csv(out / "arms.csv", index=False)
    ps_all.to_csv(out / "per_seed.csv", index=False)

    fs = frontier_sensitivity(ep)
    fs.to_csv(out / "frontier_sensitivity.csv", index=False)
    prim = primary_family(store, fs) if PRIMARY_VIEW in store else pd.DataFrame()
    prim.to_csv(out / "primary_contrasts.csv", index=False)
    sec = primary_family(store, fs, "pls/report/clean") if "pls/report/clean" in store else pd.DataFrame()
    sec.to_csv(out / "secondary_clean_contrasts.csv", index=False)
    if len(prim):
        dev = float(np.max(np.abs(np.r_[prim.t_lo - prim.t_lo_check, prim.t_hi - prim.t_hi_check])))
        print(f"seed-t reconstruction max deviation from canonical: {dev:.2e}", flush=True)
    anc = per_anc_model(store)
    anc.to_csv(out / "per_anc_model.csv", index=False)
    sc = pd.concat([seed_consistency(store[t][4], t) for t in store if t.startswith(("pls/report", "last/report",
                                                                                     "hist/report"))],
                   ignore_index=True)
    sc.to_csv(out / "seed_consistency.csv", index=False)

    pm_tabs, pm_seed_tabs, mc_tabs, sd_tabs, ce_tabs = [], [], [], [], []
    for tag in (PRIMARY_VIEW, "pls/report/clean"):
        if tag not in store:
            continue
        rows, present, *_ = store[tag]
        v = patient_frame(rows, vis, ep)
        agg, per_seed = patient_summary(v)
        pm_tabs.append(agg.assign(view=tag))
        pm_seed_tabs.append(per_seed.assign(view=tag))
        mc_tabs.append(metric_contrasts(v, present, tag))
        lab_rows = rows[rows.label.notna()]
        sd_tabs.append(specialist_diagnostics(vis, lab_rows[lab_rows.label.isin(["MA", "MAn"])], ep, tag))
        if "MASAC" in present:
            sd_tabs.append(masac_specialists(vis, lab_rows, ep, tag))
        ce_tabs.append(critic_errors(vis, lab_rows[lab_rows.label.isin(["LXn", "MAn", "SAC", "MASAC"])], tag))
    pm = pd.concat(pm_tabs)
    pm.to_csv(out / "patient_level.csv")
    pm_seed = pd.concat(pm_seed_tabs, ignore_index=True)
    pm_seed.to_csv(out / "patient_level_per_seed.csv", index=False)
    mc = pd.concat(mc_tabs, ignore_index=True)
    mc.to_csv(out / "patient_metric_contrasts.csv", index=False)
    sd = pd.concat(sd_tabs, ignore_index=True)
    sd.to_csv(out / "specialist_diagnostics.csv", index=False)
    ce = pd.concat(ce_tabs, ignore_index=True)
    ce.to_csv(out / "critic_errors.csv", index=False)

    cf, cf_pm = interventions(ep, vis)
    cf.to_csv(out / "intervention_contrasts.csv", index=False)
    cf_pm.to_csv(out / "intervention_patient_level.csv")
    hist_cf = LEXMARL / "report" / "counterfactual_contrasts.csv"
    if hist_cf.exists():
        h = pd.read_csv(hist_cf)
        h[h.arm.isin(["MA", "MAn"])].to_csv(out / "historical_matd3_interventions.csv", index=False)

    screening_persistence(ct_all, at_all).to_csv(out / "screening_persistence.csv", index=False)
    tr = training_table()
    tr.to_csv(out / "training_diagnostics.csv", index=False)
    flags = flags_for(tr, sd[sd.view == PRIMARY_VIEW] if len(sd) else sd,
                      pm_seed[pm_seed.view == PRIMARY_VIEW])
    flags.to_csv(out / "flags.csv", index=False)
    res = resource_summary(tr)
    (out / "resources_summary.json").write_text(json.dumps(res, indent=2))
    compute = tr.groupby("label")[["episodes", "transitions", "patient_days", "critic_updates", "actor_updates",
                                   "wall_min"]].agg(["mean", "sum"])
    compute.columns = [f"{x}_{y}" for x, y in compute.columns]
    compute.to_csv(out / "compute.csv")

    probe = {}
    for name in ("probe_summary", "probe_differences"):
        f = STUDY / "probe" / f"{name}.csv"
        if f.exists():
            pd.read_csv(f).to_csv(out / f"{name}.csv", index=False)
            probe[name] = pd.read_csv(f).to_dict(orient="records")

    for tag in (PRIMARY_VIEW, "pls/report/clean"):
        if tag in store:
            rows, present, ct, at, ps = store[tag]
            fig_tradeoff(at, rows, ps, out / f"fig_tradeoff_{tag.replace('/', '_')}.png",
                         f"Matched-toxicity trade-off, {tag} (seed means faint; arm means with bootstrap 95%)")
    if len(prim):
        fig_forest(prim, fs, out / "fig_primary_contrasts.png")
    sel = fig_learning(out / "fig_learning_curves.png")
    if len(sel):
        sel.to_csv(out / "learning_curves.csv", index=False)
    if len(sd):
        fig_specialists(sd[sd.view == PRIMARY_VIEW], cf, out / "fig_specialists.png")
    traj = []
    if PRIMARY_VIEW in store:
        traj = fig_trajectories(vis, store[PRIMARY_VIEW][0], select_cases(ep), out)
    pd.DataFrame(traj).to_csv(out / "trajectory_cases.csv", index=False)

    achievements = {}
    for k, pid in ACHIEVEMENTS.items():
        r = prim[prim.id == pid] if len(prim) else prim
        achievements[k] = ({"contrast": r.contrast.iloc[0], "claim": r.claim.iloc[0],
                            "detail": r.claim_detail.iloc[0], "point": float(r.point.iloc[0])} if len(r)
                           else {"claim": "missing"})
    summary = {"primary": prim.to_dict(orient="records") if len(prim) else [],
               "secondary_clean": sec.to_dict(orient="records") if len(sec) else [],
               "achievements": achievements, "views": {k: v[1] for k, v in store.items()},
               "flags": flags.to_dict(orient="records"), "resources": res, "probe": probe,
               "patient_level_columns": PM_COLS}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(prim[["id", "contrast", "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called", "claim"]].to_string(
        index=False) if len(prim) else "no primary contrasts", flush=True)
    return 0
