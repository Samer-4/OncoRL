"""Deterministic evaluation policies of the Bayesian-informed arms (measured information only).

:class:`BayesAgentPolicy` reads exactly two things at each visit: the base measured observation vector
(``env.observation("base")``, the champion's input) and a ``MeasuredView`` snapshot, which it passes to its
:class:`~.belief.BeliefTracker`. The executed request is the frozen learner's own mapping (lexicographic TD3: the
proposal times the ceiling, which is the maximum dose without a shield; standard TD3: the normalised action mapped to
mg/m2). The filter's resampling seed is a function of the measured baseline values only (:func:`view_seed`), so it is
identical for every arm on one episode key (common random numbers) and needs no episode identity.

:class:`ShadowBelief` wraps any policy and runs a tracker beside it without influencing it, to score the filter's
nadir predictions under that policy's doses (analysis only).
"""

from __future__ import annotations

import numpy as np

from oncorl.v2rl.observation import MeasuredView
from oncorl.v2rl.policies import Policy

from .belief import FEATURES as _FEATS
from .belief import BeliefTracker, episode_seed


def view_seed(view: MeasuredView) -> int:
    """Filter seed from the measured baseline record (observable; deterministic per episode key and noise)."""
    return episode_seed(f"{view.baseline_anc_measured!r}", f"{view.baseline_sld_observed!r}")


def augment(base_obs: np.ndarray, feats: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(base_obs, np.float32), np.asarray(feats, np.float32)])


class _Tracked(Policy):
    def __init__(self):
        self.tracker = BeliefTracker()
        self._fresh = True
        self.records: list[dict] = []

    def reset(self) -> None:
        self._fresh = True
        self.records = []

    def _observe(self, env) -> tuple[MeasuredView, np.ndarray]:
        view = MeasuredView.from_env(env)
        if self._fresh:
            self.tracker.reset(view_seed(view))
            self._fresh = False
        return view, self.tracker.observe(view)

    def predict_executed(self, dose: float) -> tuple[float, float]:
        """Posterior predictive of the dose just executed, from the belief at its decision (scoring only)."""
        return self.tracker.predict_dose(dose)

    def episode_stats(self) -> dict:
        return self.tracker.stats() if self.tracker.belief is not None else {}


class BayesAgentPolicy(_Tracked):
    status = "learned (contrib bayeslex)"

    def __init__(self, learner, name: str, kind: str, record: bool = True):
        super().__init__()
        if kind not in ("lex", "td3"):
            raise ValueError("kind must be 'lex' or 'td3'")
        self.learner, self.name, self.kind, self.record = learner, name, kind, record

    def act(self, env):
        view, f = self._observe(env)
        o = augment(env.observation("base"), f)
        if self.kind == "lex":
            u = self.learner.act(o, explore=False)
            req = self.learner.request_mg(u, self.learner.ceiling_mg(o))
        else:
            req = float(self.learner.to_dose(self.learner.act(o, explore=False))[0])
        if self.record:
            self.records.append({"request_policy": req, **{k: float(v) for k, v in zip(_FEATS, f)}})
        return req, None, {}


class ShadowBelief(_Tracked):
    """Runs a tracker beside ``policy`` (whose decisions are untouched)."""

    def __init__(self, policy: Policy):
        super().__init__()
        self.policy, self.name = policy, policy.name

    def reset(self) -> None:
        super().reset()
        self.policy.reset()

    def act(self, env):
        _, f = self._observe(env)
        out = self.policy.act(env)
        self.records.append({k: float(v) for k, v in zip(_FEATS, f)})
        return out

