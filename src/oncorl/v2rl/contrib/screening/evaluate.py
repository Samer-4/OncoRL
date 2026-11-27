"""Evaluation adapter of the screening study (deterministic; common random numbers; canonical record schema).

Same construction as ``oncorl.v2rl.contrib.lexmarl.evaluate``: each task is one episode (base config, policy spec,
source, noise level, index); the episode key comes from the historical patient set, so the sealed test and the audit
cohorts cannot be reached. Policy specs (``ckpt`` = ``best``, ``last`` or ``ep_XXXX``):

* ``{"kind": "anc_first", ...}``  S0 (ANC-first LX learner);
* ``{"kind": "lexmarl", ..., "o_mode", "x_mode"}``  S6 (lexicographic MATD3; interventions via ``LexMarlPolicy``);
* ``{"kind": "screening", ..., "o_mode", "x_mode"}``  S1–S5;
* ``{"kind": "rule", "params", ...}``.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any

import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.lexmarl.evaluate import ckpt_path, rule_params
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.io import FLOAT_FORMAT
from oncorl.v2rl.evaluation.plan import RECORD_FEATURES, historical_patient_set
from oncorl.v2rl.rollout import run_episode

BASE_CONFIG = "configs/v2rl/pilot.yaml"
_CACHE: dict = {}


def load_learner(kind: str, run: str, ckpt: str):
    key = (kind, run, ckpt)
    if key not in _CACHE:
        path = ckpt_path(run, ckpt)
        if kind == "anc_first":
            from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner

            _CACHE[key] = AncFirstLearner.load(path)
        elif kind == "lexmarl":
            from oncorl.v2rl.contrib.lexmarl.learner import LexMatd3Learner

            _CACHE[key] = LexMatd3Learner.load(path)
        elif kind == "screening":
            from .learners import load

            _CACHE[key] = load(path)
        else:
            raise ValueError(f"unknown learner kind {kind!r}")
    return _CACHE[key]


def build_policy(spec: dict[str, Any]):
    k = spec["kind"]
    if k == "rule":
        from oncorl.v2rl.policies import make_policy

        return make_policy(spec["params"])
    lr = load_learner(k, spec["run"], spec["ckpt"])
    om, xm = spec.get("o_mode", "learned"), spec.get("x_mode", "learned")
    if k == "anc_first":
        from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy

        return AncFirstPolicy(lr, spec["name"])
    if k == "lexmarl":
        from oncorl.v2rl.contrib.lexmarl.policy import LexMarlPolicy

        return LexMarlPolicy(lr, spec["name"], o_mode=om, x_mode=xm,
                             rule_params=rule_params() if xm == "rule" else None)
    from .policy import ScreeningPolicy

    return ScreeningPolicy(lr, spec["name"], o_mode=om, x_mode=xm)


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
    meta = {"policy": spec["name"], "group": spec["group"], "source": source, "seed": spec.get("seed", -1),
            "ckpt": spec.get("ckpt", ""), "sandbox": spec.get("sandbox", "")}
    out.update(kind=spec["kind"], **meta)
    for v in visits:
        v.update(meta)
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
    tmp = out / "episodes.csv.tmp"
    vis.to_csv(out / "visits.csv.gz", index=False, compression="gzip", float_format=FLOAT_FORMAT)
    ep.to_csv(tmp, index=False, float_format=FLOAT_FORMAT)
    tmp.replace(out / "episodes.csv")  # episodes.csv appears last: its presence marks a complete evaluation
    return out
