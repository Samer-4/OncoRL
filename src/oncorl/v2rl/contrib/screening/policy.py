"""Evaluation policy for the screening learners S1–S5 (deterministic mean actions; measured information only).

``act(env)`` reads only ``env.observation("base")``. For two-specialist learners the paired interventions of spec §9
are available: ``o_mode="ceiling"`` (fraction ≡ 1) and ``x_mode="fixed100"`` (ceiling 100). Evaluation never updates
weights, buffers, optimisers or the estimator; acting uses no random stream (deterministic) and therefore leaves the
learner's state fingerprint unchanged (tested).
"""

from __future__ import annotations

import numpy as np

from oncorl.v2rl.policies import Policy


class ScreeningPolicy(Policy):
    status = "learned (contrib screening)"

    def __init__(self, learner, name: str, record: bool = True, o_mode: str = "learned", x_mode: str = "learned"):
        if o_mode not in ("learned", "ceiling") or x_mode not in ("learned", "fixed100"):
            raise ValueError("o_mode in {learned, ceiling}, x_mode in {learned, fixed100}")
        if (o_mode != "learned" or x_mode != "learned") and not learner.multi:
            raise ValueError("specialist interventions need a two-specialist learner")
        self.learner, self.name, self.record, self.o_mode, self.x_mode = learner, name, record, o_mode, x_mode
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []

    def act(self, env):
        lr = self.learner
        o = env.observation("base")
        a = lr.act(o, explore=False, ceiling_override=lr.max_dose if self.x_mode == "fixed100" else None)
        if self.o_mode == "ceiling":
            a = np.array([a[0], 1.0], dtype=np.float32)
        req = lr.request_mg(a)
        if self.record:
            rec = {"sc_request": req, "sc_ceiling": lr.ceiling_mg(a), "sc_frac": lr.fraction(a)}
            rec.update(lr.decision_diagnostics(o, a))
            self.records.append(rec)
        return req, None, {}
