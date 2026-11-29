"""Learners of the Bayesian-informed arms: the frozen learners with a wider observation, nothing else changed.

* :class:`BayesLexLearner`: ``anc_first.AncFirstLearner`` arm ``lex`` (the noise-aware lexicographic TD3 of the
  champion: toxicity critics, past-toxicity estimator P-hat, gated lexicographic actor step, historical
  hyper-parameters) built on the 27 base features followed by the belief features (:data:`.belief.FEATURES`).
* :class:`BayesTD3Learner`: ``oncorl.v2rl.learners.TD3Learner`` (standard TD3 with the population Lagrangian reward)
  on the same augmented vector.

The frozen classes read their observation layout through the module-level ``obs_layout`` function at construction.
:func:`augmented_layout` substitutes the augmented layout for exactly that call (inside the constructor only), so
every network, optimiser, RNG stream and update rule is the frozen code; only the input width differs. The base
features come first, so every index the frozen code reads (e.g. ``time_frac``) is unchanged (tested).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch

import oncorl.v2rl.contrib.anc_first.learner as _af
import oncorl.v2rl.learners as _hl
from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.contrib.anc_first.config import ArmConfig
from oncorl.v2rl.env import ObsLayout, obs_layout

from .belief import FEATURES

_BASE = obs_layout("base")
BAYES_LAYOUT = ObsLayout("bayes_v1", _BASE.features + FEATURES, _BASE.oncology_features + FEATURES,
                         _BASE.toxicity_features + FEATURES)


@contextmanager
def augmented_layout(module):
    original = module.obs_layout

    def patched(name: str):
        return BAYES_LAYOUT if name in ("base", "bayes_v1") else original(name)

    module.obs_layout = patched
    try:
        yield
    finally:
        module.obs_layout = original


class BayesLexLearner(_af.AncFirstLearner):
    """Noise-aware lexicographic TD3 on base + belief features."""

    def __init__(self, cfg: ArmConfig, seed: int, max_dose: float = 100.0, horizon_days: float = 168.0,
                 cycle_days: float = 21.0, device: str = "cpu"):
        with augmented_layout(_af):
            super().__init__(cfg, seed, max_dose, horizon_days, cycle_days, device)

    def state_dict(self):
        st = super().state_dict()
        st["observation_layout"] = BAYES_LAYOUT.name
        st["bayes_features"] = list(FEATURES)
        return st

    def load_state_dict(self, st):
        if st.get("bayes_features") != list(FEATURES):
            raise ValueError("checkpoint belief features differ from this code's FEATURES")
        super().load_state_dict(st)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> BayesLexLearner:
        st = torch.load(path, map_location=device, weights_only=True)
        lr = cls(ArmConfig.from_dict(st["arm_config"]), st["seed"], st["max_dose"], st["horizon_days"],
                 st["cycle_days"], device)
        lr.load_state_dict(st)
        lr.extra = st.get("extra", {})
        return lr


class BayesTD3Learner(_hl.TD3Learner):
    """Standard (Lagrangian) TD3 on base + belief features."""

    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        with augmented_layout(_hl):
            super().__init__(spec, seed, max_dose, device)

    def state_dict(self):
        st = super().state_dict()
        st["bayes_features"] = list(FEATURES)
        return st

    def load_state_dict(self, st):
        if st.get("bayes_features") != list(FEATURES):
            raise ValueError("checkpoint belief features differ from this code's FEATURES")
        super().load_state_dict(st)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> BayesTD3Learner:
        st = torch.load(path, map_location=device, weights_only=True)
        lr = cls(AgentSpec(**st["spec"]), st["seed"], st["max_dose"], device)
        lr.load_state_dict(st)
        lr.extra = st.get("extra", {})
        return lr


def load_td3(path: str | Path, device: str = "cpu"):
    """A standard TD3 checkpoint written by this study (base or Bayesian observation)."""
    st = torch.load(path, map_location=device, weights_only=True)
    if st.get("kind") == "BayesTD3Learner":
        return BayesTD3Learner.load(path, device)
    return _hl.load_learner(path, device)
