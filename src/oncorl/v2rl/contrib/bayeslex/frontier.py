"""Dense reference frontier of the Bayesian lexicographic study (spec §8; research only; simulated patients).

The S21 frontier (root-cause TN selections, kappa 4-20) did not reach below ~4 severe days, so the champion's operating
point was outside its support. Here a denser grid of the same generalised titration family is tuned the same way on
TRAINING patients only (tune set: training patients 0-199 x 4 ANC models), separately at every evaluation noise
level, and selected on a dense kappa grid down to 0.5 days. A second selection on P(DSN > 10) supports the
matched-violation analysis. The coverage and density of the selected frontier are checked on development patients
(validation 25-99) before the freeze; failing gaps get deterministic kappa midpoints (still tuned on training
patients).

Rules are simulated with the replica (``rootcause.fastsim``, bit-identical to ``DosingEnv`` with
:class:`~oncorl.v2rl.contrib.extbench.rules.TitrateTheta`; spot-checked by the tests).
"""

from __future__ import annotations

import itertools
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.extbench import rules as XR
from oncorl.v2rl.contrib.rootcause import fastsim as F

from . import patients as P

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/bayes_lex/frontier")
KAPPAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0,
          18.0, 20.0)
ALPHAS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
LEVELS = ("medium", "clean", "high", "low")
SPAN = (1.0, 15.0)
GAP_LOW, GAP_HIGH, GAP_SPLIT = 1.0, 2.5, 6.0


def rule_name(s, d, u, th, floor) -> str:
    base = f"T_s{s:g}_d{d:g}_u{u:g}_th{th:g}"
    return base if floor == 25 else f"{base}_f{floor:g}"


def rule_params(name: str) -> dict:
    """``T_s40_d20_u10_th1.5_f10`` -> TitrateTheta parameters (floor 25 when no ``_f`` suffix)."""
    floor = 25.0
    if "_f" in name:
        name, f = name.rsplit("_f", 1)
        floor = float(f)
    return {**XR.parse_group(name), "floor": floor}


def grid() -> list[str]:
    out = []
    for s, floor, d, u, th in itertools.product((20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100), (10, 25),
                                                (10, 20, 30), (0, 10, 20), (0.75, 1.0, 1.5, 2.0)):
        if floor > s or (u == 0 and th != 1.0):
            continue
        out.append(rule_name(s, d, u, th, floor))
    return out


_FP: dict = {}


def _fps(keys, exp):
    for k in keys:
        kk = (k.draw.patient_id, k.anc_set)
        if kk not in _FP:
            _FP[kk] = F.fast_patient(k.draw, k.anc_set, exp.env.ozawa_circ0)
    return [_FP[(k.draw.patient_id, k.anc_set)] for k in keys]


def simulate(name: str, keys, exp) -> list[dict]:
    p = rule_params(name)
    prm = (p["start"], p["down"], p["up"], p["floor"], p["theta"])
    rows = []
    for k, fp in zip(keys, _fps(keys, exp)):
        r = F.simulate_rule(fp, F.RULE_TITRATE, prm, k.noise(exp.noise.master_seed))
        rows.append({"group": name, "patient_id": k.draw.patient_id, "anc_set": k.anc_set, **r})
    return rows


def _tune_task(task):
    names, set_name, level = task
    exp = load_experiment(BASE)
    keys = P.keys(exp, set_name, level)
    out = []
    for n in names:
        ep = pd.DataFrame(simulate(n, keys, exp))
        out.append({"group": n, "tc": ep.tumour_control.mean(), "dsn": ep.dsn_days.mean(),
                    "viol": float((ep.dsn_days > 10).mean()), "cum_dose": ep.cum_dose.mean(), "n": len(ep)})
    return out


def tune(level: str, workers: int = 2, names=None, set_name: str = "tune") -> pd.DataFrame:
    names = list(names or grid())
    chunks = [names[i:i + 15] for i in range(0, len(names), 15)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_tune_task, [(c, set_name, level) for c in chunks], chunksize=1)
    return pd.DataFrame([r for rs in res for r in rs])


def select(tuned: pd.DataFrame, kappas=KAPPAS, alphas=ALPHAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rk, ra = [], []
    for k in kappas:
        ok = tuned[tuned.dsn <= k]
        if len(ok):
            r = ok.sort_values(["tc", "dsn", "group"], ascending=[False, True, True]).iloc[0]
            rk.append({"kappa": k, "group": r.group, "tune_tc": r.tc, "tune_dsn": r.dsn, "tune_viol": r.viol})
    for a in alphas:
        ok = tuned[tuned.viol <= a + 1e-12]
        if len(ok):
            r = ok.sort_values(["tc", "viol", "group"], ascending=[False, True, True]).iloc[0]
            ra.append({"alpha": a, "group": r.group, "tune_tc": r.tc, "tune_dsn": r.dsn, "tune_viol": r.viol})
    return pd.DataFrame(rk), pd.DataFrame(ra)


def coverage(points: pd.DataFrame) -> dict:
    """Span and density of frontier points (columns group, dsn) on development patients (spec §8)."""
    d = np.sort(points.dsn.values)
    gaps = np.diff(d)
    mids = (d[:-1] + d[1:]) / 2
    bad = [(float(a), float(b)) for a, b, g, m in zip(d[:-1], d[1:], gaps, mids)
           if g > (GAP_LOW if m < GAP_SPLIT else GAP_HIGH)]
    return {"dsn_min": float(d[0]), "dsn_max": float(d[-1]), "span_ok": bool(d[0] <= SPAN[0] and d[-1] >= SPAN[1]),
            "gaps_ok": not bad, "bad_gaps": bad, "n_points": int(len(d))}


def build(level: str, workers: int = 2, log=print, max_rounds: int = 3) -> dict:
    """Tune (training patients), select, check coverage on dev (medium and clean views use their own level), add
    kappa midpoints for failing gaps, and write ``frontier_<level>.json``."""
    OUT.mkdir(parents=True, exist_ok=True)
    f_tuned = OUT / f"tuned_grid_{level}.csv"
    if f_tuned.exists():
        tuned = pd.read_csv(f_tuned)
    else:
        tuned = tune(level, workers)
        tuned.to_csv(f_tuned, index=False)
        log(f"tuned {len(tuned)} rules at {level}")
    comparator = XR.comparator_group()
    exp = load_experiment(BASE)
    dev_keys = P.keys(exp, "dev", level)
    kappas = list(KAPPAS)
    rounds = []
    for rnd in range(max_rounds + 1):
        sel_k, sel_a = select(tuned, kappas)
        fr = list(dict.fromkeys(list(sel_k.group) + [comparator]))
        pts = pd.DataFrame([{"group": g, "dsn": pd.DataFrame(simulate(g, dev_keys, exp)).dsn_days.mean()}
                            for g in fr])
        cov = coverage(pts)
        rounds.append({"round": rnd, "kappas": kappas, "frontier": fr, **cov})
        log(f"[{level}] round {rnd}: {len(fr)} rules, dev DSN {cov['dsn_min']:.2f}-{cov['dsn_max']:.2f}, "
            f"span ok {cov['span_ok']}, gaps ok {cov['gaps_ok']} {cov['bad_gaps']}")
        if cov["gaps_ok"] or rnd == max_rounds:
            break
        # deterministic midpoints of the TUNE kappa grid around each failing dev gap
        tune_dsn = dict(zip(sel_k.group, sel_k.tune_dsn))
        add = set()
        for a, b in cov["bad_gaps"]:
            ga = pts.loc[(pts.dsn - a).abs().idxmin(), "group"]
            gb = pts.loc[(pts.dsn - b).abs().idxmin(), "group"]
            lo, hi = sorted([tune_dsn.get(ga, a), tune_dsn.get(gb, b)])
            add.add(round((lo + hi) / 2, 3))
        new = sorted(set(kappas) | add)
        if new == kappas:
            break
        kappas = new
    sel_k.to_csv(OUT / f"selected_kappa_{level}.csv", index=False)
    sel_a.to_csv(OUT / f"selected_viol_{level}.csv", index=False)
    out = {"level": level, "tune_set": "training patients 0-199 x 4 ANC models", "grid_size": len(tuned),
           "comparator": comparator, "frontier": rounds[-1]["frontier"],
           "viol_rules": list(dict.fromkeys(sel_a.group)), "rounds": rounds}
    (OUT / f"frontier_{level}.json").write_text(json.dumps(out, indent=2))
    return out


def frontier_rules(level: str) -> list[str]:
    return json.loads((OUT / f"frontier_{level}.json").read_text())["frontier"]


def viol_rules(level: str) -> list[str]:
    return json.loads((OUT / f"frontier_{level}.json").read_text())["viol_rules"]
