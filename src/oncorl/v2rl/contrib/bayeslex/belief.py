"""Bayesian belief features for the Bayesian-informed TD3 arms (research only; simulated patients).

The belief is the external benchmark's verified particle filter (``extbench.mcts.ParticleBelief``: 1000 prior particles
= training patients 500-749 x the four ANC models, log-normal likelihoods of every measured ANC draw, sd 0.20, and of
every observed scan, sd 0.205, multinomial resampling when ESS < M/2, no rejuvenation), used UNCHANGED in its
mathematics. Two additions, neither of which changes a number the filter produces:

* :class:`DedupBelief` propagates each distinct particle once. After resampling, copies of a particle share their
  prior row and their full simulator state (propagation is deterministic), so propagating one representative and
  scattering it back is exact (bit-identical states, weights and resampling draws; tested).
* **Leave-one-out prior** for training episodes: when the training patient is one of the prior patients, its four
  particles start with zero weight, so the filter can never identify a training patient's own parameters. Evaluation
  patients (validation and test cohorts) are disjoint from the prior by construction.

The :class:`BeliefTracker` turns the posterior into :data:`FEATURES`, computed at each visit from ``MeasuredView``
only (measurements dated on or before the visit; the executed doses of the clinic's own record). Action-conditioned
quantities are evaluated at fixed reference doses (:data:`REF_DOSES`), so the actor sees a posterior dose-response
curve for the decision it is about to take and never a prediction that depends on its own (unknown) action or on any
later measurement. Nothing here reads the patient's parameters, true states, ANC model, noise realisation or the true
cumulative toxicity.
"""

from __future__ import annotations

import math
import zlib

import numba as nb
import numpy as np

from oncorl.v2rl.contrib.extbench import mcts as M
from oncorl.v2rl.contrib.rootcause import fastsim as F

REF_DOSES = (25.0, 50.0, 75.0, 100.0)
BUDGET_DAYS = 10.0
LN_FLOOR = math.log(1e-3)
FEATURES = tuple(
    [f"bel_lognadir_d{int(d)}" for d in REF_DOSES]          # posterior mean ln(next-course nadir) / 3
    + [f"bel_sev_d{int(d)}" for d in REF_DOSES]             # posterior mean severe days in the next course / 7
    + ["bel_sd_lognadir_d100",                               # posterior sd of ln nadir at 100 mg/m2 / 3
       "bel_sens_mean", "bel_sens_sd",                       # patient sensitivity: ln first-course nadir at 100 / 3
       "bel_p_tolerant",                                     # P(DSN <= 10 under 100 mg/m2 at every visit)
       "bel_tumour_resp",                                    # posterior mean TC under 100 mg/m2 at every visit
       "bel_dsn_past_frac",                                  # posterior mean accrued severe days / B
       "bel_budget_left",                                    # posterior mean (B - accrued severe days)+ / B
       "bel_ess_frac"])                                      # effective number of distinct particles / M
N_FEATURES = len(FEATURES)


# ------------------------------------------------------------------------------------------------ numba kernel
@nb.njit(cache=True)
def predict_next(SA, reps, PA, PHI, GAM, OK, OS, rows, doses, horizon, eval_day, cycle, hold, out_min, out_sev):
    """For each distinct particle u (state ``SA[reps[u]]``, prior row ``rows[u]``) and each dose: administer the dose
    now (no hold logic) and advance one visit interval (21-day course; the course that reaches the horizon runs to
    the outcome day). Records the interval-minimum ANC and the severe days (6-h resolution) of that interval. The
    particle states are not modified."""
    U = reps.shape[0]
    for u in range(U):
        r = rows[u]
        for k in range(doses.shape[0]):
            S = SA[reps[u]].copy()
            vd = S[F.T] / 24.0
            sev0 = S[F.SEVERE]
            S[F.MINANC] = 1e9
            d = doses[k]
            if d > 0.0:
                F.administer(S, PA[r], d)
                wait = cycle
            else:
                wait = hold
            end = eval_day if vd + wait >= horizon - 1e-9 else vd + wait
            F.advance_days(S, PA[r], PHI[r], GAM[r], OK[r], OS[r], end)
            out_min[u, k] = S[F.MINANC]
            out_sev[u, k] = (S[F.SEVERE] - sev0) * 0.25


# ------------------------------------------------------------------------------------------------ prior caches
_CACHE: dict = {}


def prior_patient_ids() -> np.ndarray:
    """Patient id of every prior particle row (training patients 500-749, patient-major, ANC-model-minor)."""
    if "ids" not in _CACHE:
        from oncorl.v2rl.config import load_experiment
        from oncorl.v2rl.data import cohort

        exp = load_experiment(M.BASE)
        lo, hi = M.PRIOR_RANGE
        draws = cohort("train", exp.cohort_master_seed)[lo:hi]
        _CACHE["ids"] = np.array([d.patient_id for d in draws for _ in exp.env.anc_sets])
    return _CACHE["ids"]


def _predict_rows(S, reps, rows, doses) -> tuple[np.ndarray, np.ndarray]:
    PA, PHI, GAM, OK, OS = M.population(*M.PRIOR_RANGE)
    horizon, eval_day, cycle, hold = M.env_consts()[:4]
    out_min = np.zeros((len(reps), len(doses)))
    out_sev = np.zeros((len(reps), len(doses)))
    predict_next(S, np.asarray(reps, np.int64), PA, PHI, GAM, OK, OS, np.asarray(rows, np.int64),
                 np.asarray(doses, np.float64), horizon, eval_day, cycle, hold, out_min, out_sev)
    return out_min, out_sev


def prior_tables() -> dict[str, np.ndarray]:
    """Per prior row, computed once per process from the population model alone (no patient data):

    * ``t0_min``, ``t0_sev`` (rows x REF_DOSES): first-course nadir and severe days from the baseline state;
    * ``sens``: ln first-course nadir at 100 mg/m2 (sensitivity of the particle's neutrophils to the drug);
    * ``dsn100``, ``tc100``: severe days and tumour control under 100 mg/m2 at every visit (DosingEnv visit logic,
      mandatory hold on the particle's own ANC)."""
    if "tables" not in _CACHE:
        PA, PHI, GAM, OK, OS = M.population(*M.PRIOR_RANGE)
        n = PA.shape[0]
        S0 = np.stack([F.init_state(PA[i]) for i in range(n)])
        mn, sv = _predict_rows(S0, np.arange(n), np.arange(n), REF_DOSES)
        c = M.env_consts()
        dsn100, tc100 = np.zeros(n), np.zeros(n)
        for i in range(n):
            S = S0[i].copy()
            done = False
            while not done:
                _, done, _ = M.sim_visit(S, PA[i], PHI[i], GAM[i], OK[i], OS[i], 100.0, *c)
            tc100[i], dsn100[i] = M.outcome(S, PA[i])
        _CACHE["tables"] = {"t0_min": mn, "t0_sev": sv, "sens": np.log(np.maximum(mn[:, -1], 1e-3)),
                            "dsn100": dsn100, "tc100": tc100}
    return _CACHE["tables"]


# ------------------------------------------------------------------------------------------------ the filter
class DedupBelief(M.ParticleBelief):
    """``ParticleBelief`` with exact de-duplicated propagation and an optional leave-one-out prior."""

    def __init__(self, rng: np.random.Generator, exclude_patient_id: str | None = None):
        super().__init__(rng)
        self.excluded = 0
        if exclude_patient_id is not None:
            mask = prior_patient_ids() == exclude_patient_id
            self.logw[mask] = -np.inf
            self.excluded = int(mask.sum())

    def advance(self, dose: float, stops: list[float], scan_days: set, labs: dict, scans: dict, sld0_obs: float):
        """Identical to ``ParticleBelief.advance`` except that each distinct particle is propagated once."""
        uniq, first, inv = np.unique(self.idx, return_index=True, return_inverse=True)
        st = np.array(stops, dtype=np.float64)
        flags = np.array([any(abs(s - d) < 1e-9 for d in scan_days) for s in stops])
        U = len(uniq)
        S_u = self.S[first].copy()
        out_anc_u = np.zeros((U, len(stops)))
        out_sld_u = np.ones((U, len(stops)))
        out_min_u = np.zeros(U)
        M.propagate_all(S_u, self.PA[uniq], self.PHI[uniq], self.GAM[uniq], self.OK[uniq], self.OS[uniq],
                        float(dose), st, flags, out_anc_u, out_sld_u, out_min_u)
        self.S = S_u[inv]
        out_anc, out_sld, out_min = out_anc_u[inv], out_sld_u[inv], out_min_u[inv]
        self.last_interval_min = out_min
        self.course_min.append(out_min)
        for j, s in enumerate(stops):  # likelihood and resampling: verbatim from ParticleBelief.advance
            for d, v in labs.items():
                if abs(d - s) < 1e-9 and v is not None:
                    self.logw += -0.5 * ((math.log(v) - np.log(np.maximum(out_anc[:, j], 1e-9))) / M.SIG_ANC) ** 2
            for d, v in scans.items():
                if abs(d - s) < 1e-9 and v is not None:
                    self.logw += -0.5 * ((math.log(v / sld0_obs) - np.log(np.maximum(out_sld[:, j], 1e-9)))
                                         / M.SIG_SCAN) ** 2
        e = self.ess()
        self.ess_log.append(e)
        if e < self.M / 2.0:
            pick = self.rng.choice(self.M, self.M, replace=True, p=self.weights())
            self.idx = self.idx[pick]
            self.S = self.S[pick].copy()
            self.course_min = [c[pick] for c in self.course_min]
            self.logw = np.zeros(self.M)
            self.n_resample += 1

    def distinct(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(prior rows, representative particle positions, normalised aggregated weights) of the distinct particles
        with non-zero weight (zero-weight particles contribute exactly nothing to any posterior mean)."""
        w = self.weights()
        uniq, first, inv = np.unique(self.idx, return_index=True, return_inverse=True)
        wu = np.bincount(inv, weights=w, minlength=len(uniq))
        keep = wu > 0
        return uniq[keep], first[keep], wu[keep] / wu[keep].sum()


def episode_seed(*parts) -> int:
    """Stateless filter seed from an episode identity (resampling draws are identical across arms for one key)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode())


class BeliefTracker:
    """Per-episode Bayesian belief driven by ``MeasuredView`` objects (one call per visit, in visit order)."""

    def __init__(self):
        self.belief: DedupBelief | None = None

    def reset(self, seed: int, exclude_patient_id: str | None = None) -> None:
        self.belief = DedupBelief(np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(91,))),
                                  exclude_patient_id)
        self.last_visit: float | None = None
        self.n_obs = 0
        self.last: np.ndarray | None = None
        self.records: list[dict] = []
        self.filter_s = 0.0

    # -------------------------------------------------------------------------------------------- assimilation
    def _assimilate(self, view) -> None:
        b = self.belief
        if any(lab.day > view.t + 1e-9 for lab in view.labs) or any(s.day > view.t + 1e-9 for s in view.scans):
            raise AssertionError("a measurement dated after the current visit reached the belief")
        if self.last_visit is None:
            if view.baseline_anc_measured is not None:
                b.assimilate_baseline(view.baseline_anc_measured)
            return
        prev, t = self.last_visit, view.t
        executed = 0.0
        for d, x in view.doses:
            if abs(d - prev) < 1e-9:
                executed = x
        labs = {lab.day: lab.value for lab in view.labs if prev < lab.day <= t + 1e-9}
        scans = {s.day: s.sld for s in view.scans if prev < s.day <= t + 1e-9}
        stops = sorted(set(labs) | set(scans) | {t})
        b.advance(executed, stops, set(scans), labs, scans, view.baseline_sld_observed)

    def observe(self, view) -> np.ndarray:
        """Assimilate the measurements since the last visit and return the feature vector at this visit."""
        import time

        if self.belief is None:
            raise RuntimeError("reset the tracker before the first visit")
        if self.last_visit is not None and view.t <= self.last_visit + 1e-9:
            raise AssertionError("visits must be observed once each, in time order")
        t0 = time.perf_counter()
        self._assimilate(view)
        self.last_visit = view.t
        f = self.features()
        self.filter_s += time.perf_counter() - t0
        self.n_obs += 1
        self.last = f
        return f

    # -------------------------------------------------------------------------------------------- features
    def _next_course(self, rows, reps, doses) -> tuple[np.ndarray, np.ndarray]:
        b = self.belief
        if not b.course_min:  # baseline visit: every particle is in its prior baseline state (cached exactly)
            tab = prior_tables()
            cols = [REF_DOSES.index(d) for d in doses]
            return tab["t0_min"][np.ix_(rows, cols)], tab["t0_sev"][np.ix_(rows, cols)]
        return _predict_rows(b.S, reps, rows, doses)

    def features(self) -> np.ndarray:
        b = self.belief
        rows, reps, w = b.distinct()
        mn, sv = self._next_course(rows, reps, REF_DOSES)
        ln = np.maximum(np.log(np.maximum(mn, 1e-300)), LN_FLOOR)
        m_ln = w @ ln
        m_sev = w @ sv
        sd_ln = math.sqrt(max(0.0, float(w @ (ln[:, -1] - m_ln[-1]) ** 2)))
        tab = prior_tables()
        sens = tab["sens"][rows]
        m_s = float(w @ sens)
        sd_s = math.sqrt(max(0.0, float(w @ (sens - m_s) ** 2)))
        past = b.S[reps, F.SEVERE] * 0.25
        f = np.concatenate([m_ln / 3.0, m_sev / 7.0, [
            sd_ln / 3.0, m_s / 3.0, sd_s / 3.0, float(w @ (tab["dsn100"][rows] <= BUDGET_DAYS)),
            float(w @ tab["tc100"][rows]), float(w @ past) / BUDGET_DAYS,
            float(w @ np.maximum(BUDGET_DAYS - past, 0.0)) / BUDGET_DAYS, (1.0 / float(np.sum(w ** 2))) / b.M]])
        if not np.all(np.isfinite(f)):
            raise FloatingPointError("non-finite belief feature")
        return f.astype(np.float32)

    def predict_dose(self, dose: float) -> tuple[float, float]:
        """Posterior predictive (mean ln nadir, mean severe days) of administering ``dose`` now, from the belief at
        the current visit (analysis only: used to score prediction error, never fed to a policy)."""
        rows, reps, w = self.belief.distinct()
        if not self.belief.course_min:
            PA = M.population(*M.PRIOR_RANGE)[0]
            S0 = np.stack([F.init_state(PA[r]) for r in rows])
            mn, sv = _predict_rows(S0, np.arange(len(rows)), rows, (float(dose),))
        else:
            mn, sv = _predict_rows(self.belief.S, reps, rows, (float(dose),))
        ln = np.maximum(np.log(np.maximum(mn[:, 0], 1e-300)), LN_FLOOR)
        return float(w @ ln), float(w @ sv[:, 0])

    def stats(self) -> dict:
        b = self.belief
        rows, _, w = b.distinct()
        return {"bel_filter_s": self.filter_s, "bel_n_resample": b.n_resample, "bel_distinct_final": len(rows),
                "bel_ess_frac_final": float(1.0 / np.sum(w ** 2) / b.M), "bel_excluded": b.excluded}
