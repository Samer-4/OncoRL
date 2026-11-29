"""Resumable, deterministic evaluation harness of the Bayesian lexicographic study (research only; simulated patients).

One task = one episode (policy spec, patient set, noise level, episode index) in the unmodified ``DosingEnv``, with
common random numbers (the episode key fixes the patient, the ANC model and the observation-noise stream for every
policy). Learned arms are written per shard (arm, seed, set, noise) in chunks of ``CHUNK`` episodes, so an
interrupted run resumes at the first missing chunk. Rules (the comparator, the frontier rules and FIXED100) are
simulated by the bit-identical replica (``frontier.simulate``; equivalence tested), which writes the same outcome
columns.

For policies with a belief (the Bayesian arms), every administered dose is scored after the step: the belief's
posterior predictive of that dose at its decision (``predict_executed``) against the interval-minimum ANC of the
replica of the TRUE patient under the executed doses (privileged; scoring only, never seen by a policy). The replica's
total severe days must equal the environment's DSN (checked per episode).

Spec kinds: ``anc_first`` / ``historical`` (frozen S21 learners), ``bayeslex`` (runs of this study),
``replica_rule``.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.extbench.diagnostics import _forced_step
from oncorl.v2rl.contrib.extbench.mcts import env_consts
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.io import FLOAT_FORMAT

from . import patients as P

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/bayes_lex/eval")
CHUNK = 40
OUTCOME_KEEP = ("patient_id", "anc_set", "noise", "tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds", "requested_holds")
VISIT_KEEP = ("visit_day", "dt_days", "request", "dose", "held", "hold_reason", "anc_visit_measured", "anc_visit_true",
              "severe_days")
_LEARNERS: dict = {}


def _learner(spec):
    k = (spec["run"], spec["ckpt"])
    if k not in _LEARNERS:
        from .train import load, load_run_config

        rc = load_run_config(spec["config"])
        _LEARNERS[k] = (rc, load(rc, Path(spec["run"]) / spec["ckpt"]))
    return _LEARNERS[k]


def build_policy(spec: dict[str, Any]):
    k = spec["kind"]
    if k in ("anc_first", "historical"):
        from oncorl.v2rl.contrib.lexmarl.evaluate import build_policy as lex_build

        return lex_build({**spec, "name": spec["arm"]})
    if k == "bayeslex":
        from .train import make_policy

        rc, lr = _learner(spec)
        return make_policy(rc, lr, spec["arm"], record=True)
    raise ValueError(f"unknown learned-policy kind {k!r}")


def run_task(task: tuple) -> tuple[dict, list[dict]]:
    spec, set_name, noise, idx, n_patients = task
    exp = load_experiment(BASE)
    key = P.keys(exp, set_name, noise, n_patients=n_patients)[idx]
    env = DosingEnv(exp.env, exp.reward)
    pol = build_policy(spec)
    score = hasattr(pol, "predict_executed")
    consts = env_consts()
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    pol.reset()
    if score:
        fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)  # TRUE patient: scoring only
        Strue = F.init_state(fp.p)
    visits, times, done, t0 = [], [], False, time.perf_counter()
    while not done:
        ts = time.perf_counter()
        onc, cap, _ = pol.act(env)
        times.append(time.perf_counter() - ts)
        _, comps, done, info = env.step(onc, cap)
        v = {k: info[k] for k in VISIT_KEEP}
        if score:
            m = _forced_step(Strue, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, info["dose"], consts)
            if info["dose"] > 0:
                pl, ps = pol.predict_executed(info["dose"])
                v.update(pred_ln_nadir=pl, true_ln_nadir=math.log(max(m, 1e-3)), pred_sev=ps,
                         true_sev=info["severe_days"])
        visits.append(v)
    out = env.outcome(exp.reward.kappa_days)
    row = {k: out[k] for k in OUTCOME_KEEP}
    row.update(arm=spec["arm"], group=spec.get("group", spec["arm"]), kind=spec["kind"], seed=int(spec.get("seed", -1)),
               ckpt=str(spec.get("ckpt", "")), set=set_name, episode_index=idx, n_visits=len(visits),
               decision_ms_mean=1000 * float(np.mean(times)), decision_ms_max=1000 * float(np.max(times)),
               episode_wall_s=time.perf_counter() - t0)
    if score:
        row["replica_dsn_match"] = bool(abs(Strue[F.SEVERE] * 0.25 - out["dsn_days"]) < 1e-9)
    stats = getattr(pol, "episode_stats", None)
    if callable(stats):
        row.update(stats())
    recs = getattr(pol, "records", None) or []
    for i, v in enumerate(visits):
        v.update(arm=spec["arm"], seed=row["seed"], patient_id=row["patient_id"], anc_set=row["anc_set"], noise=noise,
                 set=set_name, visit=i)
        if i < len(recs):
            v.update({k: x for k, x in recs[i].items() if not isinstance(x, (list, dict))})
    return row, visits


def shard_dir(out: Path, spec: dict, set_name: str, noise: str) -> Path:
    return Path(out) / spec["arm"] / f"{set_name}_{noise}" / f"seed_{int(spec.get('seed', -1))}"


def _write(df: pd.DataFrame, path: Path, **kw) -> None:
    tmp = path.with_name("." + path.name)
    df.to_csv(tmp, index=False, float_format=FLOAT_FORMAT, **kw)
    os.replace(tmp, path)


def evaluate_rule(spec: dict, set_name: str, noise: str, out: Path = OUT,
                  n_patients: int | None = None) -> pd.DataFrame:
    from .frontier import simulate

    d = shard_dir(out, spec, set_name, noise)
    final = d / "episodes.csv"
    if final.exists():
        return pd.read_csv(final)
    d.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(BASE)
    keys = P.keys(exp, set_name, noise, n_patients=n_patients)
    if spec["group"] == "FIXED100":
        from oncorl.v2rl.contrib.bayeslex import frontier as FR

        rows = []
        for k, fp in zip(keys, FR._fps(keys, exp)):
            r = F.simulate_rule(fp, F.RULE_TITRATE, (100.0, 0.0, 0.0, 100.0, 1.0), k.noise(exp.noise.master_seed))
            rows.append({"group": "FIXED100", "patient_id": k.draw.patient_id, "anc_set": k.anc_set, **r})
    else:
        rows = simulate(spec["group"], keys, exp)
    ep = pd.DataFrame(rows)
    ep = ep.assign(arm=spec["arm"], kind="replica_rule", seed=-1, set=set_name, noise=noise,
                   episode_index=range(len(ep)))
    _write(ep, final)
    return ep


def evaluate_shard(spec: dict, set_name: str, noise: str, out: Path = OUT, workers: int = 1,
                   n_patients: int | None = None, log=print) -> pd.DataFrame:
    """Evaluate one learned-arm shard (resumable by chunk). Returns its episode table."""
    if spec["kind"] == "replica_rule":
        return evaluate_rule(spec, set_name, noise, out, n_patients)
    d = shard_dir(out, spec, set_name, noise)
    final = d / "episodes.csv"
    if final.exists():
        return pd.read_csv(final)
    d.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(BASE)
    n = len(P.keys(exp, set_name, noise, n_patients=n_patients))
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
            _write(pd.DataFrame([v for r in res for v in r[1]]), d / f"chunk_{a:05d}_visits.csv.gz",
                   compression="gzip")
            _write(pd.DataFrame([r[0] for r in res]), f)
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
    if "replica_dsn_match" in ep and not ep.replica_dsn_match.all():
        raise RuntimeError(f"{d}: the true-patient replica diverged from the environment")
    _write(vis, d / "visits.csv.gz", compression="gzip")
    _write(ep, final)
    for a, _ in chunks:
        (d / f"chunk_{a:05d}.csv").unlink()
        (d / f"chunk_{a:05d}_visits.csv.gz").unlink()
    return ep


def load_all(out: Path = OUT, set_name: str | None = None) -> pd.DataFrame:
    parts = sorted(Path(out).glob("*/*/seed_*/episodes.csv"))
    ep = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    if set_name is not None and len(ep):
        ep = ep[ep.set == set_name]
    return ep


def load_visits(out: Path = OUT, arm: str | None = None, set_name: str | None = None) -> pd.DataFrame:
    pat = f"{arm or '*'}/{(set_name + '_*') if set_name else '*'}/seed_*/visits.csv.gz"
    parts = sorted(Path(out).glob(pat))
    return pd.concat([pd.read_csv(p, low_memory=False) for p in parts], ignore_index=True) if parts else pd.DataFrame()
