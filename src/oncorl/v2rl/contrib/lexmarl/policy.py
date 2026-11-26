"""Evaluation policies for the lexicographic multi-agent study (deterministic; measured information only).

:class:`LexMarlPolicy` runs a trained ``lmatd3`` or ``sdc`` learner. ``act(env)`` reads only
``env.observation("base")`` (and, for the rule-based toxicity replacement, the rule's own measured view). The
specialist replacements are analysis-only counterfactuals (spec §10):

* ``o_mode="ceiling"``: the oncology decision is replaced by f ≡ 1 (dose = ceiling);
* ``x_mode="fixed100"``: no toxicity specialist (ceiling 100 mg/m²);
* ``x_mode="rule"``: the ceiling is the tuned titration rule's dose for the same visit;
* ``x_mode="grid"``: the ceiling is X's own critic boundary (largest grid dose with all lower grid doses feasible)
  instead of X's actor; the critic uses the full observation, so this is a centralised diagnostic, not a policy that
  could run decentralised.

The historical ``Policy`` interface is kept (``act(env) -> (dose, None, diagnostics)``) so that
``oncorl.v2rl.rollout.run_episode`` runs it unchanged; per-visit analysis records are kept in ``self.records``.
"""

from __future__ import annotations

import numpy as np

from oncorl.v2rl.policies import Policy, make_policy

from .learner import LexMatd3Learner

O_MODES = ("learned", "ceiling")
X_MODES = ("learned", "fixed100", "rule", "grid")


class LexMarlPolicy(Policy):
    status = "learned (contrib lexmarl)"

    def __init__(self, learner: LexMatd3Learner, name: str, record: bool = True, o_mode: str = "learned",
                 x_mode: str = "learned", rule_params: dict | None = None):
        if o_mode not in O_MODES or x_mode not in X_MODES:
            raise ValueError(f"o_mode must be in {O_MODES} and x_mode in {X_MODES}")
        if x_mode == "rule" and not rule_params:
            raise ValueError("x_mode='rule' needs rule_params")
        self.learner, self.name, self.record = learner, name, record
        self.o_mode, self.x_mode = o_mode, x_mode
        self.rule = make_policy(rule_params) if x_mode == "rule" else None
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []
        if self.rule is not None:
            self.rule.reset()

    def act(self, env):
        o = env.observation("base")
        lr = self.learner
        override = None
        if self.x_mode == "fixed100":
            override = lr.max_dose
        elif self.x_mode == "rule":
            override = float(self.rule.act(env)[0])
        elif self.x_mode == "grid":
            override = lr.grid_ceiling_mg(o)
        a = lr.act(o, explore=False, ceiling_override=override)
        if self.o_mode == "ceiling":
            a = np.array([a[0], 1.0], dtype=np.float32)
        req = lr.request_mg(a)
        if self.record:
            self.records.append({"mx_ceiling": lr.ceiling_mg(a), "mx_frac": lr.fraction(a), "mx_request": req,
                                 **lr.decision_diagnostics(o, a)})
        return req, None, {}
