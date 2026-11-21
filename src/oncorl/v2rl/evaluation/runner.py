"""Evaluation runner for learned agents and rule-based policies.

One task is one episode: (policy, source, noise level, episode index). :func:`run_task` does exactly what the
historical ``scripts/v2rl_coordinated.py:_eval_one`` did, with the plan's explicit settings in place of the
hard-coded ``configs/v2rl/pilot.yaml``:

1. build the episode key for (source, noise, index) from the plan's patient set;
2. build a fresh ``DosingEnv`` from the experiment's environment and reward specs;
3. build the policy: a fresh :class:`~oncorl.v2rl.evaluation.recorders.AgentRecorder` around a cached learner, or a
   cached rule policy (``make_policy``), which ``run_episode`` resets every episode;
4. run ``oncorl.v2rl.rollout.run_episode`` with the experiment's noise master seed and κ, recording the plan's
   observed features per visit;
5. annotate the records.

Determinism and pairing: every random number in an episode comes from the patient draw and the observation-noise
seed sequence, which are fixed by the key. Learned policies act deterministically (no exploration), so results do
not depend on task order, worker count or process. Policies keep the historical interface, ``act(env)``, and the
runner gives them nothing more.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.rollout import run_episode

from .plan import EvaluationPlan, PatientSet
from .recorders import AgentRecorder, annotate

_LEARNERS: dict = {}
_RULES: dict = {}


def _learner(run: str, ckpt: str):
    from oncorl.v2rl.learners import load_learner

    key = (run, ckpt)
    if key not in _LEARNERS:
        _LEARNERS[key] = load_learner(Path(run) / f"{ckpt}.pt")
    return _LEARNERS[key]


def _rule(spec: dict):
    from oncorl.v2rl.policies import make_policy

    k = json.dumps(spec, sort_keys=True)
    if k not in _RULES:
        _RULES[k] = make_policy(spec)
    return _RULES[k]


@dataclass(frozen=True)
class TaskContext:
    """What every task needs besides its policy: the config path, the patient sets and the recorded features."""

    config: str
    patient_sets: tuple[PatientSet, ...]
    record_features: tuple[str, ...]

    def patient_set(self, name: str) -> PatientSet:
        for ps in self.patient_sets:
            if ps.name == name:
                return ps
        raise KeyError(name)


def run_task(task: tuple) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray | None]:
    """One episode. ``task = (context, spec, source, noise, index, keep_observations)``, where ``spec`` is the plain
    policy dict of :meth:`PolicySpec.task_spec`. Returns (episode row, visit rows, observations or None)."""
    ctx, spec, source, noise, idx, keep_obs = task
    exp = load_experiment(ctx.config)
    key = ctx.patient_set(source).keys(exp, noise)[idx]
    env = DosingEnv(exp.env, exp.reward)
    obs = None
    if spec["kind"] == "agent":
        pol = AgentRecorder(_learner(spec["run"], spec.get("ckpt", "best")), spec["name"])
    else:
        pol = _rule(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days,
                              record_features=ctx.record_features)
    annotate(out, visits, spec, source, pol.comp if spec["kind"] == "agent" else None)
    if spec["kind"] == "agent" and keep_obs:
        obs = np.stack(pol.obs).astype(np.float32)
    return out, visits, obs


@dataclass
class EvaluationResult:
    """Episode rows, visit rows and (for report-source agents) the observations they acted on."""

    episodes: pd.DataFrame
    visits: pd.DataFrame
    observations: dict[str, np.ndarray] = field(default_factory=dict)
    obs_index: pd.DataFrame | None = None
    n_tasks: int = 0


def build_tasks(plan: EvaluationPlan) -> tuple[TaskContext, list[tuple]]:
    exp = plan.load_experiment()
    ctx = TaskContext(plan.config, tuple(plan.patient_sets(exp).values()), plan.record_features)
    return ctx, [(ctx, p.task_spec(), src, noise, i, keep) for p, src, noise, i, keep in plan.tasks(exp)]


def collect(tasks: list[tuple], results: list[tuple]) -> EvaluationResult:
    """Assemble the tables exactly as the historical ``cmd_evaluate`` did."""
    ep = pd.DataFrame([r[0] for r in results])
    vis = pd.DataFrame([v for r in results for v in r[1]])
    meta, store = [], {}
    for t, r in zip(tasks, results):
        if r[2] is None:
            continue
        spec, noise = t[1], t[3]
        g = spec["group"]
        store.setdefault(g, []).append(r[2])
        for j in range(len(r[2])):
            meta.append({"group": g, "policy": spec["name"], "seed": spec["seed"], "noise": noise,
                         "patient_id": r[0]["patient_id"], "anc_set": r[0]["anc_set"], "visit": j})
    index = None
    if store:
        index = pd.DataFrame(meta).assign(row=lambda d: d.groupby("group").cumcount())
    return EvaluationResult(ep, vis, {g: np.concatenate(a) for g, a in store.items()}, index, len(tasks))


def run_plan(plan: EvaluationPlan, workers: int = 1, chunksize: int = 8,
             map_fn: Callable | None = None) -> EvaluationResult:
    """Run every task of ``plan``; ``workers > 1`` uses spawned processes (results are identical either way)."""
    ctx, tasks = build_tasks(plan)
    if map_fn is not None:
        results = list(map_fn(run_task, tasks))
    elif workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.map(run_task, tasks, chunksize=chunksize)
    else:
        results = [run_task(t) for t in tasks]
    return collect(tasks, results)
