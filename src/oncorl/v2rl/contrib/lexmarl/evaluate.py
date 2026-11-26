"""Evaluation adapter of the lexicographic multi-agent study (deterministic; common random numbers; canonical schema).

Same construction as ``oncorl.v2rl.contrib.anc_first.evaluate``: each task is one episode (base config, policy spec,
source, noise level, index); the episode key comes from the *historical* patient set, so the test and audit cohorts
cannot be reached. Policy specs (``ckpt`` is ``best``, ``last`` or ``ep_XXXX`` = ``snapshots/ep_XXXX.pt``):

* ``{"kind": "lexmarl", "run", "ckpt", "name", "group", "seed", "o_mode", "x_mode"}``: MA / SDC (and variants);
* ``{"kind": "anc_first", "run", "ckpt", ...}``: LX checkpoints (ANC-first learner);
* ``{"kind": "historical", "run", "ckpt", ...}``: frozen ``oncorl.v2rl-learner/1`` checkpoints (K4);
* ``{"kind": "rule", "params", "name", "group"}``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.io import FLOAT_FORMAT
from oncorl.v2rl.evaluation.plan import RECORD_FEATURES, historical_patient_set
from oncorl.v2rl.rollout import run_episode

BASE_CONFIG = "configs/v2rl/pilot.yaml"
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
_CACHE: dict = {}


def ckpt_path(run: str | Path, ckpt: str) -> Path:
    run = Path(run)
    if ckpt in ("best", "last"):
        return run / f"{ckpt}.pt"
    if ckpt.startswith("ep_"):
        return run / "snapshots" / f"{ckpt}.pt"
    raise ValueError(f"unknown checkpoint {ckpt!r}")


def _learner(kind: str, run: str, ckpt: str):
    key = (kind, run, ckpt)
    if key not in _CACHE:
        path = ckpt_path(run, ckpt)
        if kind == "lexmarl":
            from .learner import LexMatd3Learner

            _CACHE[key] = LexMatd3Learner.load(path)
        elif kind == "anc_first":
            from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner

            _CACHE[key] = AncFirstLearner.load(path)
        else:
            from oncorl.v2rl.learners import load_learner

            _CACHE[key] = load_learner(path)
    return _CACHE[key]


def rule_params(name: str = "tuned_titrate_k10") -> dict:
    return json.loads(Path(TUNED).read_text())[name]


def build_policy(spec: dict[str, Any]):
    k = spec["kind"]
    if k == "lexmarl":
        from .policy import LexMarlPolicy

        xm = spec.get("x_mode", "learned")
        return LexMarlPolicy(_learner(k, spec["run"], spec["ckpt"]), spec["name"], o_mode=spec.get("o_mode", "learned"),
                             x_mode=xm, rule_params=rule_params() if xm == "rule" else None)
    if k == "anc_first":
        from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy

        return AncFirstPolicy(_learner(k, spec["run"], spec["ckpt"]), spec["name"])
    if k == "historical":
        from oncorl.v2rl.policies import AgentPolicy

        return AgentPolicy(_learner(k, spec["run"], spec["ckpt"]), spec["name"])
    if k == "rule":
        from oncorl.v2rl.policies import make_policy

        return make_policy(spec["params"])
    raise ValueError(f"unknown policy kind {k!r}")


def run_task(task: tuple) -> tuple[dict, list[dict]]:
    config, spec, source, noise, idx = task
    exp = load_experiment(config)
    if isinstance(source, tuple):  # ("selection", train_noise, levels): selection episodes of a training condition
        from .selection import selection_keys_for

        key = selection_keys_for(exp, source[1], tuple(source[2]))[idx]
        source = f"selection_{source[1]}"
    else:
        key = historical_patient_set(source, exp).keys(exp, noise)[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = build_policy(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days,
                              record_features=RECORD_FEATURES)
    for v, r in zip(visits, getattr(pol, "records", []) or []):
        v.update(r)
    ckpt = spec.get("ckpt", "")
    out.update(policy=spec["name"], group=spec["group"], kind=spec["kind"], source=source,
               seed=spec.get("seed", -1), ckpt=ckpt)
    for v in visits:
        v.update(policy=spec["name"], group=spec["group"], source=source, ckpt=ckpt, seed=spec.get("seed", -1))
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
    ep.to_csv(out / "episodes.csv", index=False, float_format=FLOAT_FORMAT)
    vis.to_csv(out / "visits.csv.gz", index=False, compression="gzip", float_format=FLOAT_FORMAT)
    return out
