"""Single-visit dose interventions on a learned policy (research only; simulated patients).

Extracted from ``scripts/v2rl_coordinated.py`` (``_Override``, ``_Recorder`` and ``_intervene_one``), which is
unchanged. An intervention replays the same episode (same patient, ANC model and observation noise; the environment
is reset from the same key) twice:

* **base:** the agent's own deterministic policy, recording the observation it acted on at each visit;
* **deviation:** the same policy, except that at ONE decision a fixed dose is requested instead. The policy then
  acts on whatever it observes afterwards.

Every visit before the intervention must be identical in the two episodes; this is checked, never assumed. The
mandatory hold applies to the requested dose exactly as in every other episode (the override only replaces the
request). Nothing here changes the policy, the environment or the simulator.

Recording uses the canonical :class:`oncorl.v2rl.evaluation.recorders.AgentRecorder`, which makes the same calls as
the historical ``_Recorder`` (it reads only ``env.observation``, the measured observation the agent sees anyway), so
the decisions are identical (tested).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from oncorl.v2rl.diagnostics.critic_probe import critic_values
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.recorders import AgentRecorder
from oncorl.v2rl.policies import AgentPolicy, Policy
from oncorl.v2rl.rollout import run_episode

#: The coordinated study's intervention: request 100 mg/m^2 at the k-th administered dose (k = 2 and 4).
INTERVENTION_DOSE = 100.0
INTERVENTION_TIMEPOINTS = (2, 4)
#: A dose at or above this is already ~100 mg/m^2: the intervention would not change it (ineligible).
ALREADY_AT_DOSE = 99.5
#: Pre-intervention doses must agree to this tolerance (as the script asserted).
PRE_INTERVENTION_TOL = 1e-12


class InterventionError(RuntimeError):
    """The deviation episode diverged before the intervention, or the override was not administered."""


class SingleVisitOverride(Policy):
    """``inner``'s policy, except at decision number ``visit`` (0-based count of decisions, holds included), where
    ``dose`` mg/m^2 is requested instead (``v2rl_coordinated._Override``). It never reads the environment itself."""

    def __init__(self, inner: Policy, visit: int, dose: float = INTERVENTION_DOSE):
        if isinstance(visit, bool) or not isinstance(visit, int) or visit < 0:
            raise ValueError(f"visit must be a non-negative int, got {visit!r}")
        self.inner, self.visit, self.dose, self.k = inner, visit, float(dose), 0
        self.name = inner.name

    def reset(self):
        self.k = 0
        self.inner.reset()

    def act(self, env):
        k, self.k = self.k, self.k + 1
        if k == self.visit:
            return self.dose, None, {}
        return self.inner.act(env)


def check_pre_intervention(base_visits: list[dict], dev_visits: list[dict], visit: int,
                           dose: float | None = None) -> None:
    """Raise unless every visit before ``visit`` administered the same dose in both episodes and, when ``dose`` is
    given, the deviation administered ``dose`` at ``visit``."""
    if len(dev_visits) <= visit or len(base_visits) <= visit:
        raise InterventionError(f"an episode ended before the intervention visit {visit}")
    if not all(abs(dev_visits[i]["dose"] - base_visits[i]["dose"]) < PRE_INTERVENTION_TOL for i in range(visit)):
        raise InterventionError("pre-intervention diverged")
    if dose is not None and not abs(dev_visits[visit]["dose"] - dose) < 1e-9:
        raise InterventionError(f"the override {dose} was not administered at visit {visit} "
                                f"(administered {dev_visits[visit]['dose']})")


@dataclass(frozen=True)
class PairedEpisodes:
    base: dict[str, Any]
    base_visits: list[dict[str, Any]]
    observations: list[np.ndarray]  # the base policy's observation at each visit
    deviation: dict[str, Any]
    deviation_visits: list[dict[str, Any]]
    visit: int
    dose: float

    @property
    def override_administered(self) -> float:
        """The dose administered at the intervention visit (0 if the mandatory hold applied to the override)."""
        return float(self.deviation_visits[self.visit]["dose"])


def paired_override(env: DosingEnv, learner, name: str, key, noise_master_seed: int, kappa_days: float | None,
                    visit: int, dose: float = INTERVENTION_DOSE) -> PairedEpisodes:
    """Base episode (recorded) and the single-visit deviation at ``visit``, with the pre-intervention check. The hold
    rule applies to the override as to any request (see :attr:`PairedEpisodes.override_administered`)."""
    rec = AgentRecorder(learner, name)
    base, visits = run_episode(env, rec, key, noise_master_seed, kappa_days)
    obs = list(rec.obs)
    dev, dvis = run_episode(env, SingleVisitOverride(AgentPolicy(learner, name), visit, dose), key,
                            noise_master_seed, kappa_days)
    check_pre_intervention(visits, dvis, visit)
    return PairedEpisodes(base, visits, obs, dev, dvis, visit, float(dose))


def _seed_of(run: str) -> int:
    return int(Path(run).name.split("_")[-1])


def intervention_rows(exp, key, learner, arm: str, run: str,
                      timepoints: tuple[int, ...] = INTERVENTION_TIMEPOINTS) -> list[dict[str, Any]]:
    """The coordinated study's intervention rows for one episode key (``v2rl_coordinated._intervene_one``): at the
    k-th administered dose of the base episode, 100 mg/m^2 is requested instead. Realised changes in tumour control,
    severe-neutropenia days, cumulative and later doses and holds, the critic's predicted change (Q1 and min-Q at
    100 versus the policy's own action) and what the policy could observe at that visit.

    ``run`` labels the rows; its directory name must end in ``_<seed>`` (as ``seed_3``)."""
    lr = learner
    lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
    env = DosingEnv(exp.env, exp.reward)
    rec = AgentRecorder(lr, arm)
    base, visits = run_episode(env, rec, key, exp.noise.master_seed, exp.reward.kappa_days)
    feats = lr.layout.features
    rows = []
    dose_visits = [v["visit"] for v in visits if v["dose"] > 0]
    for k in timepoints:
        row = {"arm": arm, "run": run, "seed": _seed_of(run), "patient_id": base["patient_id"],
               "anc_set": base["anc_set"], "timepoint": f"dose{k}", "lam_ckpt": lam,
               "base_tc": base["tumour_control"], "base_dsn": base["dsn_days"], "base_cum": base["cum_dose"]}
        if len(dose_visits) < k:
            rows.append({**row, "eligible": False, "reason": "fewer doses"})
            continue
        v = dose_visits[k - 1]
        d0 = visits[v]["dose"]
        if d0 >= ALREADY_AT_DOSE:
            rows.append({**row, "eligible": False, "reason": "already ~100", "visit": v, "orig_dose": d0})
            continue
        o = rec.obs[v]
        f = dict(zip(feats, o))
        dev, dvis = run_episode(env, SingleVisitOverride(AgentPolicy(lr, arm), v), key, exp.noise.master_seed,
                                exp.reward.kappa_days)
        check_pre_intervention(visits, dvis, v, INTERVENTION_DOSE)
        q1_pi, qmin_pi = critic_values(lr, o, None)
        q1_100, qmin_100 = critic_values(lr, o, INTERVENTION_DOSE)
        later_orig = sum(x["dose"] for x in visits[v + 1:])
        later_dev = sum(x["dose"] for x in dvis[v + 1:])
        rows.append({**row, "eligible": True, "visit": v, "visit_day": visits[v]["visit_day"], "orig_dose": d0,
                     "dev_tc": dev["tumour_control"], "dev_dsn": dev["dsn_days"], "dev_cum": dev["cum_dose"],
                     "d_tc": dev["tumour_control"] - base["tumour_control"],
                     "d_dsn": dev["dsn_days"] - base["dsn_days"],
                     "d_cum": dev["cum_dose"] - base["cum_dose"], "d_later_dose": later_dev - later_orig,
                     "d_requested_holds": dev["requested_holds"] - base["requested_holds"],
                     "d_forced_holds": dev["forced_holds"] - base["forced_holds"],
                     "dQ1": q1_100 - q1_pi, "dQmin": qmin_100 - qmin_pi,
                     # what the policy could see at the intervention visit (measured labs of the current course)
                     "obs_min_anc_course": 5.0 * f["tox_min_anc_course"],
                     "obs_n_below_1": round(3 * f["tox_n_below_1_course"]),
                     "obs_n_below_severe": round(3 * f["tox_n_below_severe_course"])})
    return rows
