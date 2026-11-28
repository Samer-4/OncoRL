"""Root-cause diagnostic: does Bayesian data assimilation improve patient-specific toxicity prediction? (spec §1 RQ5)

Research only; simulated patients. The optimised rule (deterministic, measured-only) is played in ``DosingEnv``; a
shadow Maier particle filter (the MCTS arms' belief, unchanged) assimilates the same measured record at every visit.
Before each executed dose it predicts the interval-minimum ANC (the course nadir) of that dose:

* **prior predictive:** a SEPARATE copy of the 1000 prior particles, propagated under the executed doses and never
  reweighted or resampled (uniform weights);
* **posterior predictive:** the same particles with their assimilated weights.

The realised course nadir comes from the replica of the TRUE patient (privileged; used for scoring only, never by a
policy). Metrics: RMSE of log nadir (weighted mean of particle log nadirs), grade accuracy, Brier score of grade 4,
and the predicted probability that the patient's total DSN stays within 10 days (posterior, at each visit) against
the realised DSN under the rule.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.observation import MeasuredView

from . import mcts as M
from . import patients as P
from . import rules as RU

OUT = Path("results/studies/external_benchmark/report")


def _forced_step(S, P, phi, gam, ok, osl, dose, consts) -> float:
    """Advance one visit interval with the EXECUTED dose (no hold logic); returns the interval-minimum ANC."""
    horizon, eval_day, cycle, hold = consts[:4]
    vd = S[F.T] / 24.0
    old = S[F.MINANC]
    S[F.MINANC] = 1e9
    if dose > 0:
        F.administer(S, P, dose)
        wait = cycle
    else:
        wait = hold
    end = eval_day if vd + wait >= horizon - 1e-9 else vd + wait
    F.advance_days(S, P, phi, gam, ok, osl, end)
    m = S[F.MINANC]
    S[F.MINANC] = min(old, m)
    return m


def _predict(b: M.ParticleBelief, dose: float, consts, weights: np.ndarray) -> tuple[float, float]:
    """(weighted mean log nadir of the next interval, P(grade 4)) for ``dose`` from the current particle states."""
    lg = np.empty(b.M)
    for i in range(b.M):
        r = b.idx[i]
        m = _forced_step(b.S[i].copy(), b.PA[r], b.PHI[r], b.GAM[r], b.OK[r], b.OS[r], dose, consts)
        lg[i] = math.log(max(m, 1e-6))
    return float(weights @ lg), float(weights @ (lg < math.log(0.5)))


def _episode(task) -> list[dict]:
    set_name, noise, idx, n_patients = task
    exp = load_experiment("configs/v2rl/pilot.yaml")
    key = P.keys(exp, set_name, noise, n_patients=n_patients)[idx]
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    g = RU.comparator_group()
    rule = RU.TitrateTheta(**RU.parse_group(g))
    rule.reset()
    fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
    Strue = F.init_state(fp.p)
    pol = M.MaierMCTSPolicy.__new__(M.MaierMCTSPolicy)  # reuse only its assimilation logic (no planning)
    pol.p, pol.consts = {"mode": "darl"}, M.env_consts()
    pol.rng = np.random.default_rng(0)
    pol.belief = M.ParticleBelief(pol.rng)
    prior = M.ParticleBelief(np.random.default_rng(1))  # never assimilates: the population prior under the doses
    prev_day = 0.0
    pol.last_visit, pol.last_dose = None, 0.0
    rows, done = [], False
    while not done:
        view = MeasuredView.from_env(env)
        pol._assimilate(view)
        if pol.last_visit is not None:  # propagate the prior copy through the same executed interval, no weights
            executed = next((x for d, x in view.doses if abs(d - prev_day) < 1e-9), 0.0)
            for i in range(prior.M):
                r = prior.idx[i]
                _forced_step(prior.S[i], prior.PA[r], prior.PHI[r], prior.GAM[r], prior.OK[r], prior.OS[r],
                             executed, pol.consts)
        prev_day = view.t
        pol.last_visit = view.t
        dose_req, _, _ = rule.act_observed(view)
        b = pol.belief
        meas = view.visit_anc
        dose_exec = 0.0 if (meas is not None and meas < exp.env.anc_hold_threshold) or dose_req < 5.0 else dose_req
        if dose_exec > 0:
            uni = np.full(prior.M, 1.0 / prior.M)
            prior_mu, prior_p4 = _predict(prior, dose_exec, pol.consts, uni)
            post_mu, post_p4 = _predict(b, dose_exec, pol.consts, b.weights())
        _, _, done, info = env.step(dose_req)
        m = _forced_step(Strue, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, info["dose"],
                         pol.consts)  # replica of the TRUE patient under the executed dose (scoring only)
        if info["dose"] > 0:
            true_lg = math.log(max(m, 1e-6))
            rows.append({"patient_id": key.draw.patient_id, "anc_set": key.anc_set, "noise": noise,
                         "visit_day": view.t, "dose": info["dose"], "n_doses_before": view.n_doses,
                         "true_log_nadir": true_lg, "true_grade": M.grade(m), "prior_log_nadir": prior_mu,
                         "post_log_nadir": post_mu, "prior_p4": prior_p4, "post_p4": post_p4,
                         "ess": b.ess_log[-1] if b.ess_log else float(b.M)})
    out = env.outcome()
    match = abs(Strue[F.SEVERE] * 0.25 - out["dsn_days"]) < 1e-9  # replica of the true patient tracked the env
    for r in rows:
        r.update(replica_dsn_match=bool(match), realised_dsn=out["dsn_days"])
    return rows


def run(set_name: str = "dev", noise: str = "medium", n_patients: int = 25, workers: int = 4) -> pd.DataFrame:
    exp = load_experiment("configs/v2rl/pilot.yaml")
    n = len(P.keys(exp, set_name, noise, n_patients=n_patients))
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_episode, [(set_name, noise, i, n_patients) for i in range(n)], chunksize=1)
    df = pd.DataFrame([r for rs in res for r in rs])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"da_prediction_{set_name}_{noise}.csv", index=False)
    summ = []
    for k, g in [("all", df)] + [(f"course {c + 1}", df[df.n_doses_before == c]) for c in range(0, 8, 2)]:
        if g.empty:
            continue
        t4 = (g.true_grade == 4).astype(float)
        summ.append({"subset": k, "n": len(g),
                     "rmse_prior": float(np.sqrt(((g.prior_log_nadir - g.true_log_nadir) ** 2).mean())),
                     "rmse_post": float(np.sqrt(((g.post_log_nadir - g.true_log_nadir) ** 2).mean())),
                     "brier4_prior": float(((g.prior_p4 - t4) ** 2).mean()),
                     "brier4_post": float(((g.post_p4 - t4) ** 2).mean()),
                     "grade_acc_prior": float((g.prior_log_nadir.map(lambda v: M.grade(math.exp(v))) ==
                                               g.true_grade).mean()),
                     "grade_acc_post": float((g.post_log_nadir.map(lambda v: M.grade(math.exp(v))) ==
                                              g.true_grade).mean()),
                     "mean_ess": float(g.ess.mean())})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / f"da_prediction_summary_{set_name}_{noise}.csv", index=False)
    return s
