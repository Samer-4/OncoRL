"""Phase 2.2: measured-information model-predictive planner (diagnostic; research only).

The patient is simulated by ``DosingEnv``; the planner sees only what an RL policy can measure: lab draws (with the
episode's noise and missingness), observed scans, its own dosing record and the visit's mandatory-hold outcome. It
never sees the patient's parameters, true ANC, future noise or which ANC model generated the patient.

* **Belief.** Particles = training-cohort patients x the four ANC models (population prior from permitted training
  data). Each particle is simulated under the doses actually executed. Weights: log-normal likelihood of every
  measured lab (sd = max(noise sd, 0.15)) and of the observed tumour ratio SLD/SLD0 at scans
  (sd = max(0.17 * scan sd / 0.205, 0.10)), with the floors acting as model-error tempering.
* **Plans.** Dose now d0 in {0, 30, 45, 60, 75, 90, 100} and a constant continuation c in {0, 40, 60, 80, 100}
  (re-planned at every visit); forward simulation of the top-32 particles without measurement noise.
* **Decision.** Maximise E[TC] subject to P(total DSN <= B) >= 0.9 under the belief; if no plan qualifies, maximise
  that probability.

Variants: ``belief`` (full updating), ``prior`` (no updating: the population prior throughout) and ``privileged``
(a single particle equal to the true patient; isolates the plan family from the information limit).
"""

from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import cohort
from oncorl.v2rl.evaluation.plan import historical_patient_set

from . import fastsim as F

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/planner")
D0 = (0.0, 30.0, 45.0, 60.0, 75.0, 90.0, 100.0)
CONT = (0.0, 40.0, 60.0, 80.0, 100.0)
TOP_K = 32
PRIOR_PATIENTS = (500, 700)  # training-cohort indices used as the prior sample


class Particles:
    def __init__(self, fps: list[F.FastPatient]):
        self.fps = fps
        self.S = [F.init_state(fp.p) for fp in fps]
        self.logw = np.zeros(len(fps))

    def anc(self):
        return np.array([F.anc_now(s) for s in self.S])

    def advance(self, dose: float, visit_day: float, wait: float, end_day: float, lab_days, scan_days):
        """Advance every particle with the executed dose; returns {day: anc array} at lab days and {day: sld ratio}."""
        labs, scans = {}, {}
        stops = sorted(set([d for d in lab_days if visit_day < d < end_day + 1e-9] +
                           [d for d in scan_days if visit_day < d <= end_day + 1e-9] + [end_day]))
        if dose > 0:
            for s, fp in zip(self.S, self.fps):
                F.administer(s, fp.p, dose)
        for stop in stops:
            for s, fp in zip(self.S, self.fps):
                F.advance_days(s, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, stop)
            if stop in lab_days or abs(stop - end_day) < 1e-9:
                labs[stop] = self.anc()
            if any(abs(stop - d) < 1e-9 for d in scan_days):
                scans[stop] = np.array([F.sld_rel(s, fp) for s, fp in zip(self.S, self.fps)])
        return labs, scans

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()


def _prior(exp, n_lo=PRIOR_PATIENTS[0], n_hi=PRIOR_PATIENTS[1]):
    draws = cohort("train", exp.cohort_master_seed)[n_lo:n_hi]
    return [F.fast_patient(d, a, exp.env.ozawa_circ0) for d in draws for a in exp.env.anc_sets]


def _decide(parts: Particles, B: float, env_c: dict, use_weights: bool) -> tuple[float, dict]:
    w = parts.weights() if use_weights else np.full(len(parts.fps), 1.0 / len(parts.fps))
    idx = np.argsort(-w)[:TOP_K] if use_weights else np.random.default_rng(0).choice(len(w), TOP_K, replace=False)
    ws = w[idx] / w[idx].sum()
    best, best_key = None, None
    stats = {}
    for d0 in D0:
        for c in CONT:
            req = np.array([d0] + [c] * (F.MAX_VISITS - 1))
            tc = np.empty(len(idx))
            dsn = np.empty(len(idx))
            for j, i in enumerate(idx):
                fp = parts.fps[i]
                tc[j], dsn[j] = F.run_from_state(parts.S[i], fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, req,
                                                 len(req), *env_c)
            etc, pf = float(ws @ tc), float(ws @ (dsn <= B + 1e-9))
            stats[(d0, c)] = (etc, pf)
            key = (pf >= 0.9, etc if pf >= 0.9 else pf, etc)
            if best_key is None or key > best_key:
                best, best_key = (d0, c), key
    return best[0], {"plan_c": best[1], "e_tc": stats[best][0], "p_feasible": stats[best][1],
                     "ess": float(1.0 / np.sum(w ** 2))}


def run_episode(task) -> dict:
    source, idx, noise, variant, B = task
    from oncorl.v2rl.env import DosingEnv

    exp = load_experiment(BASE)
    key = historical_patient_set(source, exp).keys(exp, noise)[idx]
    nz = key.noise(exp.noise.master_seed)
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, nz)
    if variant == "privileged":
        parts = Particles([F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)])
    else:
        parts = Particles(_prior(exp))
    s = exp.env
    env_c = (s.horizon_days, s.evaluation_day, s.cycle_days, s.hold_days, s.max_dose, s.min_administered_dose,
             s.anc_hold_threshold)
    sig_a = max(nz.level.anc_log_sd, 0.15)
    sig_s = max(0.17 * nz.level.scan_log_sd / 0.205, 0.10)
    scan_days = [d for d in F.scan_days() if d > 0]
    t0_obs = env.t0_obs
    used_labs = set()
    used_scans = set()

    def update(labs_p, scans_p):
        if variant != "belief":
            return
        for lab in env.labs:
            if lab.value is None or lab.day in used_labs or lab.day not in labs_p:
                continue
            used_labs.add(lab.day)
            parts.logw += -0.5 * ((math.log(lab.value) - np.log(np.maximum(labs_p[lab.day], 1e-6))) / sig_a) ** 2
        for d, _true, o in env.scans:
            if d in scans_p and d not in used_scans and o is not None:
                used_scans.add(d)
                parts.logw += -0.5 * ((math.log(o / t0_obs) - np.log(scans_p[d])) / sig_s) ** 2

    update({0.0: parts.anc()}, {})
    decisions = []
    done = False
    while not done:
        vd = env.t
        if variant == "privileged":
            dose_req, info = _decide(parts, B, env_c, True)
        else:
            dose_req, info = _decide(parts, B, env_c, variant == "belief")
        _, _, done, step = env.step(dose_req)
        dose = step["dose"]
        wait = s.cycle_days if dose > 0 else s.hold_days
        end = s.evaluation_day if done else vd + wait
        lab_days = [vd + d for d in s.lab_days_after_visit if dose > 0 and d < wait]
        labs_p, scans_p = parts.advance(dose, vd, wait, end, lab_days, scan_days)
        update(labs_p, scans_p)
        decisions.append({"day": vd, "request": dose_req, "dose": dose, **info})
    out = env.outcome()
    return {"source": source, "idx": idx, "noise": noise, "variant": variant, "budget": B,
            "patient_id": key.draw.patient_id, "anc_set": key.anc_set, **{k: out[k] for k in (
                "tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir",
                "prolonged_severe")},
            "mean_ess": float(np.mean([d["ess"] for d in decisions])),
            "doses": ";".join(f"{d['dose']:.0f}" for d in decisions)}


def run(source="confirm", n_pairs=100, noises=("clean", "medium"), variants=("belief", "prior", "privileged"),
        B=10.0, workers=6, out: Path = OUT) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(source, i, nz, v, B) for v in variants for nz in noises for i in range(n_pairs)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(run_episode, tasks, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"planner_{source}_{n_pairs}.csv", index=False)
    return df
