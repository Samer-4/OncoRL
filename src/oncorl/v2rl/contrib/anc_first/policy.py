"""Evaluation policies for the ANC-first study (deterministic; measured information only).

* :class:`AncFirstPolicy`: a trained ANC-first learner. ``act(env)`` reads only ``env.observation("base")``; the shield
  ceiling and every auxiliary prediction are functions of that vector.
* :class:`RateLimitedPolicy` (arm D): a trained historical learner whose request is limited to the last administered
  dose + Δ_up. The last administered dose is read from the observation (``last_dose_frac``, with ``has_dosed``), so the
  wrapper uses no information the base policy does not already see. Downward changes are immediate and the
  environment still applies the mandatory holds.

Both keep the historical ``Policy`` interface (``act(env) -> (dose, ceiling_or_None, diagnostics)``) so that
``oncorl.v2rl.rollout.run_episode`` runs them unchanged. Per-visit analysis records are kept in ``self.records``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from oncorl.v2rl.policies import Policy

from .learner import AncFirstLearner


@dataclass(frozen=True)
class RateLimitConfig:
    """Arm D configuration: the wrapped historical runs and where the pre-registered Δ_up selection is recorded."""

    base_runs: str
    delta_up_from: str
    checkpoint: str = "best"

    def __post_init__(self) -> None:
        if not self.base_runs or not self.delta_up_from or self.checkpoint not in ("best", "last"):
            raise ValueError("RateLimitConfig needs base_runs, delta_up_from and checkpoint 'best' or 'last'")


class AncFirstPolicy(Policy):
    status = "learned (contrib anc_first)"

    def __init__(self, learner: AncFirstLearner, name: str, record: bool = True):
        self.learner, self.name, self.record = learner, name, record
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []

    def act(self, env):
        o = env.observation("base")
        u = self.learner.act(o, explore=False)
        ceil = self.learner.ceiling_mg(o)
        req = self.learner.request_mg(u, ceil)
        if self.record:
            self.records.append({"af_u": float(u[0]), "af_ceiling": ceil, "af_request": req,
                                 **self.learner.decision_diagnostics(o, req)})
        return req, None, {}


class RateLimitedPolicy(Policy):
    status = "post-hoc intervention (contrib anc_first)"

    def __init__(self, learner, name: str, delta_up: float, record: bool = True):
        if not (delta_up >= 0):
            raise ValueError("delta_up must be >= 0 (math.inf = unmodified)")
        self.learner, self.name, self.delta_up, self.record = learner, name, float(delta_up), record
        feats = learner.layout.features
        self.i_last, self.i_has = feats.index("last_dose_frac"), feats.index("has_dosed")
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []

    def act(self, env):
        o = env.observation(self.learner.layout.name)
        a = self.learner.act(o, explore=False)
        doses = np.asarray(self.learner.to_dose(a), np.float64).reshape(-1)
        base = float(doses[0]) if len(doses) == 1 else float(min(doses[0], doses[1]))  # hard-min composition
        req = base
        if o[self.i_has] > 0.5 and math.isfinite(self.delta_up):
            req = min(base, float(o[self.i_last]) * self.learner.max_dose + self.delta_up)
        req = float(np.clip(req, 0.0, self.learner.max_dose))
        if self.record:
            self.records.append({"af_base_request": base, "af_request": req, "af_limited": float(req < base - 1e-9)})
        return req, None, {}
