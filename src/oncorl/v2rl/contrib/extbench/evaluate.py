"""Resumable, deterministic evaluation harness of the external benchmark (research only; simulated patients).

One task = one episode (policy spec, patient set, noise level, episode index) simulated by the unmodified
``DosingEnv`` through ``oncorl.v2rl.rollout.run_episode`` (common random numbers: the episode key fixes the patient,
the ANC model and the observation-noise stream, identically for every policy). Results are written per shard
(arm, seed, set, noise) in chunks of ``CHUNK`` episodes, so an interrupted run resumes at the first missing chunk.

Policy spec kinds (plain dicts, picklable):

* ``anc_first``   frozen lexicographic TD3 checkpoints (the champion; ``oncorl.v2rl.contrib.lexmarl.evaluate``);
* ``historical``  frozen ``oncorl.v2rl`` learners (standard population-constrained TD3);
* ``titrate``     :class:`~.rules.TitrateTheta` (the optimised rule and the frontier rules);
* ``rtd3``        recurrent TD3 checkpoints (:mod:`.rtd3`);
* ``mcts``        Bayesian data assimilation + MCTS (:mod:`.mcts`);
* ``ocmpc``       classical optimal control (:mod:`.optctrl`);
* ``oracle``      PRIVILEGED full-information greedy plan (root-cause oracle); never a deployable policy.

Every deployable competitor is an ``ObservedPolicy`` (decides from ``MeasuredView`` only) or a learned agent that
reads the same measured observation vector as the champion; the per-decision wall time is recorded.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.io import FLOAT_FORMAT
from oncorl.v2rl.rollout import run_episode

from . import patients as P

BASE = "configs/v2rl/pilot.yaml"
CHUNK = 40
OUTCOME_KEEP = ("patient_id", "anc_set", "noise", "tumour_control", "dsn_days", "log_ratio_d189", "pct_change_d189",
                "anc_nadir", "prolonged_severe", "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds",
                "requested_holds", "n_visits", "tumour_return", "cost_return")
VISIT_KEEP = ("visit", "visit_day", "dt_days", "request", "dose", "held", "hold_reason", "anc_visit_measured",
              "anc_visit_true", "severe_days")


class TimedPolicy:
    """Wraps a policy and records the wall time of every decision (inference / planning latency)."""

    def __init__(self, policy):
        self.policy, self.name, self.times = policy, policy.name, []

    def reset(self):
        self.times = []
        self.policy.reset()

    def act(self, env):
        t = time.perf_counter()
        out = self.policy.act(env)
        self.times.append(time.perf_counter() - t)
        return out


def build_policy(spec: dict[str, Any], key=None, exp=None):
    """Policy for one episode. ``key`` is passed ONLY to the privileged oracle."""
    k = spec["kind"]
    if k in ("anc_first", "historical"):
        from oncorl.v2rl.contrib.lexmarl.evaluate import build_policy as lex_build

        return lex_build({**spec, "name": spec["arm"]})
    if k == "titrate":
        from .rules import TitrateTheta

        return TitrateTheta(**spec["params"], name=spec["group"])
    if k == "rtd3":
        from .rtd3 import RecurrentPolicy, load_cached

        return RecurrentPolicy(load_cached(spec["run"], spec["ckpt"]), spec["arm"])
    if k == "mcts":
        from .mcts import MaierMCTSPolicy

        return MaierMCTSPolicy(spec["params"], seed=int(spec.get("seed", 0)), name=spec["arm"])
    if k == "ocmpc":
        from .optctrl import OptimalControlPolicy

        return OptimalControlPolicy(spec["params"], seed=int(spec.get("seed", 0)), name=spec["arm"])
    if k == "oracle":
        from .oracle import OraclePolicy

        return OraclePolicy(key, exp, float(spec.get("budget", 10.0)), name=spec["arm"])
    raise ValueError(f"unknown policy kind {k!r}")


def run_task(task: tuple) -> tuple[dict, list[dict]]:
    spec, set_name, noise, idx, n_patients = task
    exp = load_experiment(BASE)
    key = P.keys(exp, set_name, noise, n_patients=n_patients)[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = TimedPolicy(build_policy(spec, key if spec["kind"] == "oracle" else None, exp))
    t0 = time.perf_counter()
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    wall = time.perf_counter() - t0
    row = {k: out[k] for k in OUTCOME_KEEP if k in out}
    row.update(arm=spec["arm"], group=spec.get("group", spec["arm"]), kind=spec["kind"], seed=int(spec.get("seed", -1)),
               ckpt=str(spec.get("ckpt", "")), set=set_name, source=set_name, episode_index=idx,
               decision_ms_mean=1000 * float(np.mean(pol.times)), decision_ms_max=1000 * float(np.max(pol.times)),
               episode_wall_s=wall)
    extra = getattr(pol.policy, "episode_stats", None)
    if callable(extra):
        row.update(extra())
    vis = []
    recs = getattr(pol.policy, "records", None) or []
    for i, v in enumerate(visits):
        r = {k: v[k] for k in VISIT_KEEP}
        r.update(arm=spec["arm"], seed=row["seed"], patient_id=row["patient_id"], anc_set=row["anc_set"],
                 noise=noise, set=set_name)
        if i < len(recs):
            r.update(recs[i])
        vis.append(r)
    return row, vis


def shard_dir(out: Path, spec: dict, set_name: str, noise: str) -> Path:
    return Path(out) / spec["arm"] / f"{set_name}_{noise}" / f"seed_{int(spec.get('seed', -1))}"


def n_keys(set_name: str, noise: str, n_patients: int | None = None) -> int:
    exp = load_experiment(BASE)
    return len(P.keys(exp, set_name, noise, n_patients=n_patients))


def evaluate_shard(spec: dict, set_name: str, noise: str, out: Path, workers: int = 1,
                   n_patients: int | None = None, log=print) -> pd.DataFrame:
    """Evaluate one shard (resumable by chunk). Returns its episode table."""
    d = shard_dir(out, spec, set_name, noise)
    final = d / "episodes.csv"
    if final.exists():
        return pd.read_csv(final)
    d.mkdir(parents=True, exist_ok=True)
    n = n_keys(set_name, noise, n_patients)
    chunks = [(s, min(n, s + CHUNK)) for s in range(0, n, CHUNK)]
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        for a, b in chunks:
            f = d / f"chunk_{a:05d}.csv"
            if f.exists():
                continue
            tasks = [(spec, set_name, noise, i, n_patients) for i in range(a, b)]
            res = pool.map(run_task, tasks, chunksize=1) if pool else [run_task(t) for t in tasks]
            vis = pd.DataFrame([v for r in res for v in r[1]])
            tmp_v = d / f".chunk_{a:05d}_visits.csv.gz"
            vis.to_csv(tmp_v, index=False, compression="gzip", float_format=FLOAT_FORMAT)
            os.replace(tmp_v, d / f"chunk_{a:05d}_visits.csv.gz")
            tmp = d / f".chunk_{a:05d}.csv"
            pd.DataFrame([r[0] for r in res]).to_csv(tmp, index=False, float_format=FLOAT_FORMAT)
            os.replace(tmp, f)
            log(f"  {spec['arm']} s{spec.get('seed', -1)} {set_name}/{noise}: {b}/{n} ({time.time() - t0:.0f}s)")
    finally:
        if pool:
            pool.close()
            pool.join()
    ep = pd.concat([pd.read_csv(d / f"chunk_{a:05d}.csv") for a, _ in chunks], ignore_index=True)
    vis = pd.concat([pd.read_csv(d / f"chunk_{a:05d}_visits.csv.gz", low_memory=False) for a, _ in chunks],
                    ignore_index=True)
    if len(ep) != n or ep.episode_index.tolist() != list(range(n)):
        raise RuntimeError(f"{d}: incomplete or misordered shard")
    vis.to_csv(d / "visits.csv.gz", index=False, compression="gzip", float_format=FLOAT_FORMAT)
    ep.to_csv(final, index=False, float_format=FLOAT_FORMAT)
    for a, _ in chunks:
        (d / f"chunk_{a:05d}.csv").unlink()
        (d / f"chunk_{a:05d}_visits.csv.gz").unlink()
    return ep


def load_all(out: Path, set_name: str | None = None) -> pd.DataFrame:
    parts = sorted(Path(out).glob("*/*/seed_*/episodes.csv"))
    eps = [pd.read_csv(p) for p in parts]
    ep = pd.concat(eps, ignore_index=True) if eps else pd.DataFrame()
    if set_name is not None and len(ep):
        ep = ep[ep.set == set_name]
    return ep
