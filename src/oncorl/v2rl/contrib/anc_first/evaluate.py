"""Evaluation adapter for the ANC-first study (deterministic; common random numbers; canonical record schema).

Each task is one episode: (base experiment config, policy spec, source, noise level, episode index). It builds the
episode key from the *historical* patient set (``oncorl.v2rl.evaluation.historical_patient_set``), a fresh
``DosingEnv`` from the experiment, and runs ``oncorl.v2rl.rollout.run_episode`` with the experiment's noise seed and
κ, recording the canonical observed features. The episode and visit rows have the canonical columns of
``oncorl.v2rl.evaluation.recorders`` plus ``af_*`` analysis columns. Policy specs:

* ``{"kind": "anc_first", "run": <seed dir>, "ckpt": "best", "name", "group", "seed"}``
* ``{"kind": "rate_limited", "run": <historical seed dir>, "ckpt", "delta_up", "name", "group", "seed"}``
* ``{"kind": "rule", "params": <tuned rule dict>, "name", "group"}``

The test cohort and the audit cohort cannot be reached: ``historical_patient_set`` refuses them.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.io import FLOAT_FORMAT
from oncorl.v2rl.evaluation.plan import RECORD_FEATURES, historical_patient_set
from oncorl.v2rl.rollout import run_episode

_CACHE: dict = {}
DELTAS = (0.0, 5.0, 10.0, 20.0, 40.0, math.inf)


def _learner(kind: str, run: str, ckpt: str):
    key = (kind, run, ckpt)
    if key not in _CACHE:
        path = Path(run) / f"{ckpt}.pt"
        if kind == "anc_first":
            from .learner import AncFirstLearner

            _CACHE[key] = AncFirstLearner.load(path)
        else:
            from oncorl.v2rl.learners import load_learner

            _CACHE[key] = load_learner(path)
    return _CACHE[key]


def build_policy(spec: dict[str, Any]):
    from .policy import AncFirstPolicy, RateLimitedPolicy

    k = spec["kind"]
    if k == "anc_first":
        return AncFirstPolicy(_learner(k, spec["run"], spec["ckpt"]), spec["name"])
    if k == "rate_limited":
        return RateLimitedPolicy(_learner("historical", spec["run"], spec["ckpt"]), spec["name"],
                                 float(spec["delta_up"]))
    if k == "rule":
        from oncorl.v2rl.policies import make_policy

        return make_policy(spec["params"])
    raise ValueError(f"unknown policy kind {k!r}")


def run_task(task: tuple) -> tuple[dict, list[dict]]:
    config, spec, source, noise, idx = task
    exp = load_experiment(config)
    key = historical_patient_set(source, exp).keys(exp, noise)[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = build_policy(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days,
                              record_features=RECORD_FEATURES)
    for v, r in zip(visits, getattr(pol, "records", []) or []):
        v.update(r)
    ckpt = spec.get("ckpt", "") if spec["kind"] != "rule" else ""
    out.update(policy=spec["name"], group=spec["group"], kind=spec["kind"], source=source,
               seed=spec.get("seed", -1), ckpt=ckpt)
    for v in visits:
        v.update(policy=spec["name"], group=spec["group"], source=source, ckpt=ckpt)
    return out, visits


def n_episodes(config: str, source: str, noise: str) -> int:
    exp = load_experiment(config)
    return len(historical_patient_set(source, exp).keys(exp, noise))


def tasks_for(config: str, specs: list[dict], sources, noises) -> list[tuple]:
    out = []
    for spec in specs:
        for src in sources:
            for noise in noises:
                out += [(config, spec, src, noise, i) for i in range(n_episodes(config, src, noise))]
    return out


def run_tasks(tasks: list[tuple], workers: int = 1, chunksize: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(run_task, tasks, chunksize=chunksize)
    else:
        res = [run_task(t) for t in tasks]
    return pd.DataFrame([r[0] for r in res]), pd.DataFrame([v for r in res for v in r[1]])


def write_tables(ep: pd.DataFrame, vis: pd.DataFrame, out: str | Path) -> Path:
    out = Path(out)
    if (out / "episodes.csv").exists():
        raise FileExistsError(f"{out} already holds an evaluation; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    ep.to_csv(out / "episodes.csv", index=False, float_format=FLOAT_FORMAT)  # %.6g, as the canonical writer
    vis.to_csv(out / "visits.csv.gz", index=False, compression="gzip", float_format=FLOAT_FORMAT)
    return out


# ---------------------------------------------------------------------------------------------------- specs
def anc_first_specs(runs_dir: str | Path, group: str, ckpt: str = "best") -> list[dict]:
    specs = []
    for d in sorted(Path(runs_dir).glob("seed_*")):
        if not (d / f"{ckpt}.pt").exists():
            continue
        s = int(d.name.split("_")[1])
        suffix = "" if ckpt == "best" else f"@{ckpt}"
        specs.append({"kind": "anc_first", "run": str(d), "ckpt": ckpt, "name": f"{group}/seed_{s}{suffix}",
                      "group": f"{group}{suffix}", "seed": s})
    return specs


def rate_limited_specs(runs_dir: str | Path, group: str, delta_up: float, ckpt: str = "best") -> list[dict]:
    specs = []
    for d in sorted(Path(runs_dir).glob("seed_*")):
        if not (d / f"{ckpt}.pt").exists():
            continue
        s = int(d.name.split("_")[1])
        suffix = "" if ckpt == "best" else f"@{ckpt}"
        specs.append({"kind": "rate_limited", "run": str(d), "ckpt": ckpt, "delta_up": float(delta_up),
                      "name": f"{group}/seed_{s}{suffix}", "group": f"{group}{suffix}", "seed": s})
    return specs


def tuned_rule_specs(tuned_path: str | Path, groups=("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15",
                                                     "tuned_titrate_k20")) -> list[dict]:
    tuned = json.loads(Path(tuned_path).read_text())
    return [{"kind": "rule", "params": tuned[g], "name": tuned[g]["name"], "group": g} for g in groups]


# ---------------------------------------------------------------------------------------------------- arm D selection
def select_delta(config: str, base_runs: str | Path, tuned_path: str | Path, workers: int,
                 deltas=DELTAS, source: str = "tune", noise: str = "clean") -> tuple[pd.DataFrame, float]:
    """Pre-registered Δ_up selection on development patients only (default: train 0-99, the rule-tuning set).

    Criterion: the highest mean over seeds of adj = TC − F(DSN), with F the polyline through the tuned titration rules
    evaluated on the same patients; ties go to the larger Δ. Returns (per-seed table, selected Δ)."""
    from oncorl.v2rl.stats import polyline

    if source not in ("tune", "project", "selection"):
        raise ValueError("Δ selection is restricted to development patient sets")
    specs = []
    for dlt in deltas:
        tag = "inf" if math.isinf(dlt) else f"{dlt:g}"
        specs += rate_limited_specs(base_runs, f"dsel_{tag}", dlt)
    rules = tuned_rule_specs(tuned_path)
    ep, _ = run_tasks(tasks_for(config, specs + rules, [source], [noise]), workers)
    pts = [(ep[ep.group == r["group"]].tumour_control.mean(), ep[ep.group == r["group"]].dsn_days.mean())
           for r in rules]
    rows = []
    for spec in specs:
        e = ep[ep.policy == spec["name"]]
        tc, dsn = e.tumour_control.mean(), e.dsn_days.mean()
        f, inside = polyline(dsn, pts)
        rows.append({"delta_up": spec["delta_up"], "seed": spec["seed"], "tc": tc, "dsn": dsn, "adj": tc - f,
                     "supported": inside, "cum_dose": e.cum_dose.mean(), "n": len(e)})
    tab = pd.DataFrame(rows)
    means = tab.groupby("delta_up").adj.mean()
    best = means.max()
    chosen = float(max(d for d, v in means.items() if np.isclose(v, best, rtol=0, atol=1e-12)))
    frontier = pd.DataFrame([{"group": r["group"], "tc": p[0], "dsn": p[1]} for r, p in zip(rules, pts)])
    tab.attrs["frontier"] = frontier
    return tab, chosen
