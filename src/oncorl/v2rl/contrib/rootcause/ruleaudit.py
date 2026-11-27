"""Phase 1.4: is the tuned-rule frontier an adequate baseline? (research only; simulated patients)

The published comparator frontier is the titration family ``titrate(start, down, up)`` with the escalation test
"all measured draws >= 1.0", tuned on training patients 0-99 (clean) for E[DSN] <= kappa. Here two richer, equally
simple measured-information families are tuned the SAME way (training patients only; no validation outcome is used):

* ``T``  generalised titration: start, down, up and the escalation threshold theta (0.75, 1.0, 1.5, 2.0);
* ``N``  nadir-proportional: next dose = dose x (target / lowest measured draw of the course)^beta.

Selected rules are evaluated (bit-identical replica of ``DosingEnv``) on validation 25-99 and 100-199, clean and
medium, and every arm's matched-toxicity adj is recomputed against the richer frontier with the canonical statistics.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
from pathlib import Path

import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.evaluation.plan import historical_patient_set

from . import fastsim as F

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/rules")
KAPPAS = (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0)


def grid() -> list[tuple[str, int, tuple]]:
    out = []
    for s, d, u, th in itertools.product((50, 60, 70, 80, 90, 100), (10, 20, 30), (0, 10, 20), (0.75, 1.0, 1.5, 2.0)):
        if u == 0 and th != 1.0:
            continue  # theta is irrelevant without escalation
        out.append((f"T_s{s}_d{d}_u{u}_th{th:g}", F.RULE_TITRATE, (s, d, u, 25.0, th)))
    for s, tg, b in itertools.product((60, 70, 80, 90, 100), (0.25, 0.5, 0.75, 1.0, 1.5), (0.25, 0.5, 0.75, 1.0)):
        out.append((f"N_s{s}_t{tg:g}_b{b:g}", F.RULE_NADIR, (s, tg, b, 25.0, 0.0)))
    return out


_FP: dict = {}


def _patients(keys, exp):
    for k in keys:
        kk = (k.draw.patient_id, k.anc_set)
        if kk not in _FP:
            _FP[kk] = F.fast_patient(k.draw, k.anc_set, exp.env.ozawa_circ0)
    return [_FP[(k.draw.patient_id, k.anc_set)] for k in keys]


def _eval_rule(task):
    name, rule, prm, which, noise = task
    exp = load_experiment(BASE)
    if which == "tune":
        keys = train_keys(exp, 0, 100, noise, replicate=0)
    else:
        keys = historical_patient_set(which, exp).keys(exp, noise)
    fps = _patients(keys, exp)
    rows = []
    for k, fp in zip(keys, fps):
        r = F.simulate_rule(fp, rule, prm, k.noise(exp.noise.master_seed))
        rows.append({"group": name, "patient_id": k.draw.patient_id, "anc_set": k.anc_set, "noise": noise,
                     "source": which, **r})
    return rows


def tune(workers=6) -> pd.DataFrame:
    tasks = [(n, r, p, "tune", "clean") for n, r, p in grid()]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_eval_rule, tasks, chunksize=4)
    ep = pd.DataFrame([r for rs in res for r in rs])
    s = ep.groupby("group").agg(tc=("tumour_control", "mean"), dsn=("dsn_days", "mean"),
                               viol=("dsn_days", lambda x: float((x > 10).mean()))).reset_index()
    s["family"] = s.group.str[0]
    return s


def select(tuned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam in ("T", "N", "TN"):
        pool = tuned[tuned.family.isin(list(fam))]
        for k in KAPPAS:
            ok = pool[pool.dsn <= k]
            if ok.empty:
                continue
            r = ok.sort_values(["tc", "dsn"], ascending=[False, True]).iloc[0]
            rows.append({"family": fam, "kappa": k, "group": r.group, "tune_tc": r.tc, "tune_dsn": r.dsn})
    return pd.DataFrame(rows)


def evaluate(selected: pd.DataFrame, workers=6) -> pd.DataFrame:
    g = {n: (r, p) for n, r, p in grid()}
    names = sorted(set(selected.group))
    tasks = [(n, *g[n], src, nz) for n in names for src in ("confirm", "report") for nz in ("clean", "medium")]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_eval_rule, tasks, chunksize=1)
    ep = pd.DataFrame([r for rs in res for r in rs])
    ep["seed"], ep["kind"], ep["policy"] = -1, "rule", ep["group"]
    return ep


def frontier_points(ep: pd.DataFrame, groups) -> list[tuple[float, float]]:
    x = ep[ep.group.isin(groups)].groupby("group")[["dsn_days", "tumour_control"]].mean()
    return sorted(zip(x.dsn_days, x.tumour_control))


def recompute_adj(rule_ep: pd.DataFrame, selected: pd.DataFrame, family: str = "TN") -> pd.DataFrame:
    """adj of every arm against (a) the published titration frontier and (b) the richer family's frontier, canonical
    statistics (Panel; patient bootstrap and seed t), primary checkpoints, validation 100-199 and 25-99."""
    import warnings

    from oncorl.v2rl.contrib.sac_full import report as R
    from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table

    ep_all, _ = R.load(visits=False)
    sel = selected[selected.family == family]
    k10 = sel[sel.kappa == 10.0].group.iloc[0]
    rich = list(dict.fromkeys(sel.group))
    out = []
    for src in ("report", "confirm"):
        for noise in ("medium", "clean"):
            rows, present = R.view_rows(ep_all, "pls", src, noise)
            rows = rows[~rows.group.isin(R.RULES)]
            rr = rule_ep[(rule_ep.source == src) & (rule_ep.noise == noise) & rule_ep.group.isin(rich)]
            for name, fr_rules, ref, extra in (("published titration", R.FRONTIER, "tuned_titrate_k10", None),
                                               (f"rich {family}", tuple(rich), k10, rr)):
                base = R.make_design(present).to_dict()
                de = StudyDesign(**{**base, "frontier_rules": tuple(fr_rules), "rule": ref,
                                    "name": "rootcause_rules"})
                if extra is None:
                    x = pd.concat([rows, ep_all[(ep_all.source == src) & (ep_all.noise == noise) &
                                                ep_all.group.isin(R.FRONTIER)]], ignore_index=True)
                else:
                    x = pd.concat([rows, extra], ignore_index=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = Panel(x, de)
                    b = bootstrap(p, 1000)
                    at = arm_table(p, 1000, boot=b)
                    ct = contrast_table(p, 1000, boot=b)
                at = at.assign(view=f"pls/{src}/{noise}", frontier=name)
                ct = ct[(ct.metric == "adj") & ct.contrast.str.endswith("-D")].assign(view=f"pls/{src}/{noise}",
                                                                                      frontier=name)
                out.append(at.merge(ct[["contrast", "boot_lo", "boot_hi", "t_lo", "t_hi", "called"]].assign(
                    arm=ct.contrast.str[:-2]).drop(columns="contrast"), on="arm", how="left",
                    suffixes=("", "_vsD")))
    return pd.concat(out, ignore_index=True)


def run(out: Path = OUT, workers=6) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tuned = tune(workers)
    tuned.to_csv(out / "tuned_grid.csv", index=False)
    sel = select(tuned)
    sel.to_csv(out / "selected_rules.csv", index=False)
    ep = evaluate(sel, workers)
    ep.to_csv(out / "rule_episodes.csv", index=False)
    adj = recompute_adj(ep, sel)
    adj.to_csv(out / "adj_vs_frontiers.csv", index=False)
    return {"tuned": tuned, "selected": sel, "episodes": ep, "adj": adj}
