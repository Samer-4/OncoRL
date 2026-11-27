"""Phase 2.1 / Phase 3: full-information schedule optimisation (diagnostic reference; research only).

PRIVILEGED: the optimiser knows the patient's parameters and simulates the exact dynamics (clean measurements, so the
mandatory hold uses the true visit ANC). Nothing here is a deployable policy.

Per patient x ANC model and per-patient budget B (DSN <= B days), plans are request vectors over visits
(a request below 5 mg/m2 is a hold; a forced hold consumes the visit):

* ``greedy``     maximum feasible dosing: at each visit the highest dose on a 0.5 mg/m2 grid for which the plan
                 with no further doses keeps DSN <= B (feasibility of some completion), front-loading the budget;
* ``uniform``    dynamic budget allocation, even: the same, with the budget released as B * (k + 1) / 8 by visit k;
* ``optimised``  differential evolution over 12 continuous requests (penalised DSN excess), seeded with the
                 greedy, uniform and constant plans, then a coordinate refinement (steps 20 -> 0.5 mg/m2);
                 best of all candidates. An approximate optimiser: not a proven global optimum or bound.

Every reported plan is re-simulated with ``DosingEnv`` (``verify``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.evaluation.plan import historical_patient_set

from . import fastsim as F

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/oracle")
N_VAR = 12
GRID = np.arange(100.0, 4.99, -0.5)


def _sim(fp, req):
    return F.simulate_plan(fp, req)


def greedy(fp, B: float, release=None) -> np.ndarray:
    """Front-loaded maximum feasible dosing (``release`` = budget available by visit k, default B)."""
    plan = np.zeros(F.MAX_VISITS)
    for k in range(F.MAX_VISITS):
        cap = B if release is None else release(k)
        chosen = 0.0
        lo, hi = 0, len(GRID) - 1  # GRID descending; feasibility is checked from the top (not assumed monotone)
        for d in GRID:
            plan[k] = d
            if _sim(fp, plan).dsn <= cap + 1e-9:
                chosen = d
                break
        plan[k] = chosen
        if _sim(fp, plan[: k + 1]).n_doses == 0 and k > 2 and chosen == 0.0 and cap >= B:
            pass
        del lo, hi
    return plan


def objective(fp, B, x):
    r = _sim(fp, x)
    return -r.tc + 5.0 * max(0.0, r.dsn - B)


def refine(fp, B, x, steps=(20.0, 10.0, 5.0, 2.5, 1.0, 0.5)):
    x = np.array(x, float)
    best = objective(fp, B, x)
    for st in steps:
        improved = True
        while improved:
            improved = False
            for i in range(len(x)):
                for dlt in (st, -st):
                    y = x.copy()
                    y[i] = np.clip(y[i] + dlt, 0.0, 100.0)
                    if 0 < y[i] < 5:
                        y[i] = 0.0 if dlt < 0 else 5.0
                    v = objective(fp, B, y)
                    if v < best - 1e-12:
                        x, best, improved = y, v, True
    return x, best


def optimise(fp, B, seeds, rng_seed=0, maxiter=40):
    init = np.array([s[:N_VAR] for s in seeds] + [np.full(N_VAR, c) for c in (100, 80, 60, 40)])
    pop = max(30, len(init))
    rng = np.random.default_rng(rng_seed)
    extra = rng.uniform(0, 100, size=(pop - len(init), N_VAR))
    res = differential_evolution(lambda x: objective(fp, B, x), [(0.0, 100.0)] * N_VAR, init=np.vstack([init, extra]),
                                 maxiter=maxiter, tol=1e-8, seed=rng_seed, polish=False, mutation=(0.5, 1.0),
                                 recombination=0.7)
    cands = [res.x] + [s[:N_VAR] for s in seeds]
    best = None
    for c in cands:
        x, v = refine(fp, B, c)
        if best is None or v < best[1]:
            best = (x, v)
    return np.r_[best[0], np.zeros(F.MAX_VISITS - N_VAR)], int(res.nfev)


def verify(key, exp, plan) -> dict:
    from oncorl.v2rl.env import DosingEnv

    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    done, k = False, 0
    while not done:
        _, _, done, _ = env.step(float(plan[k]) if k < len(plan) else 0.0)
        k += 1
    return env.outcome()


def solve_pair(task) -> list[dict]:
    source, idx, budgets = task
    exp = load_experiment(BASE)
    key = historical_patient_set(source, exp).keys(exp, "clean")[idx]
    fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
    rows = []
    for B in budgets:
        g = greedy(fp, B)
        u = greedy(fp, B, release=lambda k, B=B: B * min(1.0, (k + 1) / 8.0))
        opt, nfev = optimise(fp, B, [g, u], rng_seed=idx)
        for name, plan in (("greedy", g), ("uniform", u), ("optimised", opt)):
            out = verify(key, exp, plan)
            r = _sim(fp, plan)
            rows.append({"source": source, "idx": idx, "patient_id": key.draw.patient_id, "anc_set": key.anc_set,
                         "budget": B, "method": name, "tc": out["tumour_control"], "dsn": out["dsn_days"],
                         "cum_dose": out["cum_dose"], "n_doses": out["n_doses"], "forced": out["forced_holds"],
                         "requested_holds": out["requested_holds"], "nadir": out["anc_nadir"],
                         "prolonged": out["prolonged_severe"], "replica_tc_diff": abs(r.tc - out["tumour_control"]),
                         "feasible": out["dsn_days"] <= B + 1e-9, "nfev": nfev if name == "optimised" else 0,
                         "doses": json.dumps([round(float(d), 2) for d in r.doses]),
                         "days": json.dumps([float(d) for d in r.days])})
    return rows


def run(source="confirm", start=0, n_pairs=100, budgets=(10.0, 5.0, 15.0, 20.0), workers=6,
        out: Path = OUT) -> pd.DataFrame:
    import multiprocessing as mp

    out.mkdir(parents=True, exist_ok=True)
    tasks = [(source, i, budgets) for i in range(start, start + n_pairs)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(solve_pair, tasks, chunksize=1)
    df = pd.DataFrame([r for rs in res for r in rs])
    df.to_csv(out / f"oracle_{source}_{start}_{start + n_pairs}.csv", index=False)
    return df


# ------------------------------------------------------------------------------------------------ hierarchical
def hierarchical_plan(fp, B: float, fracs) -> np.ndarray:
    """Strategic allocation + oncology inverse. At visit k the remaining budget is R_k = B - DSN(prefix, no further
    doses); the allocation is b_k = fracs[k] * R_k; the oncology specialist takes the largest dose (bisection on a
    0.5 mg/m2 grid) whose incremental DSN over the WHOLE remaining horizon, DSN(prefix + d) - DSN(prefix), is <= b_k
    (no double counting of future toxicity: the increment includes the dose's delayed effect on later courses)."""
    plan = np.zeros(F.MAX_VISITS)
    for k in range(len(fracs)):
        base = _sim(fp, plan[:k]).dsn
        b = fracs[k] * max(0.0, B - base)
        lo, hi = 0, len(GRID) - 1  # GRID descending: index 0 = 100
        plan[k] = GRID[0]
        if _sim(fp, plan[: k + 1]).dsn - base <= b + 1e-9:
            continue
        plan[k] = GRID[-1]
        if _sim(fp, plan[: k + 1]).dsn - base > b + 1e-9:
            plan[k] = 0.0
            continue
        while hi - lo > 1:  # invariant: GRID[lo] infeasible, GRID[hi] feasible
            mid = (lo + hi) // 2
            plan[k] = GRID[mid]
            if _sim(fp, plan[: k + 1]).dsn - base <= b + 1e-9:
                hi = mid
            else:
                lo = mid
        plan[k] = GRID[hi]
    return plan


def solve_hierarchical(task) -> dict:
    source, idx, B = task
    exp = load_experiment(BASE)
    key = historical_patient_set(source, exp).keys(exp, "clean")[idx]
    fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
    nvis = 10

    def obj(fr):
        r = _sim(fp, hierarchical_plan(fp, B, fr))
        return -r.tc + 5.0 * max(0.0, r.dsn - B)

    init = np.vstack([np.ones(nvis), np.full(nvis, 0.5), 1.0 / np.arange(8, 8 - nvis, -1).clip(1),
                      np.random.default_rng(idx).uniform(0, 1, (12, nvis))])
    res = differential_evolution(obj, [(0.0, 1.0)] * nvis, init=init, maxiter=8, seed=idx, polish=False, tol=1e-8)
    plan = hierarchical_plan(fp, B, res.x)
    out = verify(key, exp, plan)
    g = verify(key, exp, greedy(fp, B))
    return {"idx": idx, "patient_id": key.draw.patient_id, "anc_set": key.anc_set, "budget": B,
            "hier_tc": out["tumour_control"], "hier_dsn": out["dsn_days"], "greedy_tc": g["tumour_control"],
            "greedy_dsn": g["dsn_days"], "fracs": json.dumps([round(float(x), 3) for x in res.x]),
            "nfev": int(res.nfev)}


def run_hierarchical(n_pairs=20, B=10.0, workers=6, out: Path = OUT) -> pd.DataFrame:
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(solve_hierarchical, [("confirm", i * 5, B) for i in range(n_pairs)], chunksize=1)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "hierarchical_oracle.csv", index=False)
    return df
