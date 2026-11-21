"""Canonical episode and visit records, with the historical column schemas and units made explicit.

The scientific values come from ``oncorl.v2rl.rollout.run_episode`` and ``DosingEnv.outcome``, the same library code
every historical evaluator used. Neither is modified here. This module adds two things, exactly as
``scripts/v2rl_coordinated.py:_eval_one`` did: the annotation columns, and, for learned agents, the observation and
actor-composition records.

The schemas below are those of the coordinated evaluator's ``episodes.csv`` and ``visits.csv.gz``, which every study
from the coordinated study onward wrote. Column order follows the historical dict insertion order. For visits it
also depends on which record comes first, because pandas orders columns by first appearance, and the canonical
runner keeps that order.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from oncorl.v2rl.policies import AgentPolicy

#: DosingEnv.outcome keys (with kappa), then run_episode's additions, then the evaluator's annotation columns
OUTCOME_COLUMNS = ("patient_id", "anc_set", "noise", "log_ratio_d189", "pct_change_d189", "tumour_control",
                   "dsn_days", "anc_nadir", "longest_severe_run_days", "prolonged_severe", "cum_dose", "n_doses",
                   "forced_holds", "requested_holds", "progression_obs", "best_pct_true", "pr_true_any",
                   "dsn_exceeds_kappa")
ROLLOUT_COLUMNS = ("policy", "tumour_return", "cost_return", "lagrangian_return", "n_visits", "override_rate")
ANNOTATION_COLUMNS = ("group", "kind", "source", "seed", "ckpt")
EPISODE_COLUMNS = OUTCOME_COLUMNS + ROLLOUT_COLUMNS + ANNOTATION_COLUMNS
#: one row per (policy, source, noise, patient, ANC model); "policy" includes "@last" for last checkpoints
EPISODE_KEY = ("policy", "source", "noise", "patient_id", "anc_set")

VISIT_CORE_COLUMNS = ("visit", "visit_day", "dt_days", "oncology_proposal", "ceiling", "request", "dose", "held",
                      "hold_reason", "ceiling_binding", "anc_visit_measured", "anc_visit_true", "severe_days",
                      "tumour_r", "cost")
VISIT_ID_COLUMNS = ("policy", "patient_id", "anc_set", "noise")
VISIT_ANNOTATION_COLUMNS = ("group", "source", "ckpt")
#: present only for sequential (coordinated) learners: the actors' composition, analysis only
VISIT_OPTIONAL_PREFIX = "seq_"
VISIT_FEATURE_PREFIX = "obs_"

#: units and meaning of the scientific columns (unchanged from the simulator and environment)
UNITS: dict[str, str] = {
    "tumour_control": "-log(SLD_189 / SLD_0), true sum of lesion diameters; dimensionless",
    "log_ratio_d189": "log(SLD_189 / SLD_0); dimensionless", "pct_change_d189": "percent change in true SLD at day 189",
    "dsn_days": "days with true ANC < 0.5 x10^9/L between day 0 and 189 (6-hour resolution)",
    "anc_nadir": "x10^9/L (true ANC)", "longest_severe_run_days": "days", "prolonged_severe": "1 if longest run > 7 d",
    "cum_dose": "mg/m^2 administered", "n_doses": "count", "forced_holds": "count (measured ANC < 1.5 at a visit)",
    "requested_holds": "count (request < 5 mg/m^2)", "progression_obs": "1 if an observed scan met progression",
    "best_pct_true": "percent, best true SLD change", "pr_true_any": "1 if any true SLD <= 70% of baseline",
    "dsn_exceeds_kappa": "1 if dsn_days > kappa", "tumour_return": "sum of tumour reward terms",
    "cost_return": "sum of cost terms (severe-neutropenia weeks)", "lagrangian_return": "tumour - lambda * cost",
    "override_rate": "share of visits where the ceiling bound the oncology proposal (two-actor policies)",
    "visit_day": "day", "dt_days": "days to the next decision", "oncology_proposal": "mg/m^2",
    "ceiling": "mg/m^2 (two-actor policies)", "request": "mg/m^2 after composition", "dose": "mg/m^2 administered",
    "anc_visit_measured": "x10^9/L (noisy, observed)", "anc_visit_true": "x10^9/L (true; analysis only)",
    "severe_days": "days with true ANC < 0.5 in the interval", "tumour_r": "tumour reward term",
    "cost": "cost term",
}


def visit_feature_columns(record_features: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{VISIT_FEATURE_PREFIX}{f}" for f in record_features)


def visit_columns(record_features: tuple[str, ...]) -> tuple[str, ...]:
    """Required visit columns (sequential learners add ``seq_*`` columns)."""
    return VISIT_CORE_COLUMNS + visit_feature_columns(record_features) + VISIT_ID_COLUMNS + VISIT_ANNOTATION_COLUMNS


class AgentRecorder(AgentPolicy):
    """A learned agent's own deterministic policy that also records, per visit, the observation it acted on and (for
    sequential learners) both actors' composition. Same calls in the same order as the historical recorder, so the
    actions are identical. It reads only ``env.observation``, the measured observation the agent sees anyway."""

    def __init__(self, learner, name: str):
        super().__init__(learner, name)
        self.obs: list[np.ndarray] = []
        self.comp: list[dict] = []

    def reset(self):
        self.obs, self.comp = [], []

    def act(self, env):
        o = env.observation(self.learner.layout.name)
        self.obs.append(o)
        a = self.learner.act(o, explore=False)
        if hasattr(self.learner, "composition"):
            self.comp.append(self.learner.composition(a))
        doses = self.learner.to_dose(a)
        if len(doses) == 1:
            return float(doses[0]), None, {}
        return float(doses[0]), float(doses[1]), {}


def annotate(out: dict[str, Any], visits: list[dict[str, Any]], spec: dict[str, Any], source: str,
             composition: list[dict] | None = None) -> None:
    """Add the evaluator's columns in place, exactly as the historical ``_eval_one``."""
    agent = spec["kind"] == "agent"
    if agent and composition:
        for v, c in zip(visits, composition):
            v.update({f"seq_{k}": val for k, val in c.items()})
    out.update(policy=spec["name"], group=spec.get("group", spec["name"]), kind=spec["kind"], source=source,
               seed=spec.get("seed", -1), ckpt=spec.get("ckpt", "best") if agent else "")
    for v in visits:
        v.update(policy=out["policy"], group=out["group"], source=source, ckpt=out["ckpt"])
