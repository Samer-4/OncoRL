"""Non-learning reference policies for the continuous AhnChemoEnv (action = dose rate in [0, 1]).

* ``ConstantDosePolicy(dose=0.0)`` is the no-treatment policy (0 is inside the action space).
* ``ConstantDosePolicy(dose=c)`` is a fixed continuous infusion at rate ``c``.
* ``RandomDosePolicy`` samples doses uniformly from the action space (DTR-Bench's "random" baseline).
* ``TumorFeedbackPolicy`` is a simple proportional controller on the *observed* tumour burden.

All of them use only the observation ``[T_obs, I_obs, B_obs]`` that the environment returns.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from oncorl.config import BaselineSpec
from oncorl.policies.base import Policy


def _bounds(action_space: spaces.Box) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(action_space, spaces.Box):
        raise TypeError("baseline policies require a continuous (Box) action space")
    return action_space.low.astype(np.float32), action_space.high.astype(np.float32)


class ConstantDosePolicy(Policy):
    """Always administer the same dose rate. ``dose=0`` is the no-treatment policy."""

    def __init__(self, action_space: spaces.Box, dose: float, name: str | None = None):
        low, high = _bounds(action_space)
        action = np.full(action_space.shape, dose, dtype=np.float32)
        if np.any(action < low) or np.any(action > high):
            raise ValueError(f"dose {dose} is outside the action space [{low}, {high}]")
        self._action = action
        self.dose = float(dose)
        self.name = name or f"constant_{dose:g}"

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._action.copy()


class RandomDosePolicy(Policy):
    """Uniformly random valid doses, reproducible per episode.

    The generator is re-derived at every ``reset(seed)`` from ``(base_seed, episode_seed)``, so a
    given patient always receives the same random schedule regardless of evaluation order. It never
    touches NumPy's global RNG (which the simulator owns).
    """

    def __init__(self, action_space: spaces.Box, seed: int = 0, name: str = "random_uniform"):
        self.low, self.high = _bounds(action_space)
        self.base_seed = int(seed)
        self.name = name
        self._rng = np.random.default_rng(self.base_seed)

    def reset(self, seed: int | None = None) -> None:
        entropy = [self.base_seed] if seed is None else [self.base_seed, int(seed)]
        self._rng = np.random.default_rng(entropy)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._rng.uniform(self.low, self.high).astype(np.float32)


class TumorFeedbackPolicy(Policy):
    """Proportional feedback on the observed tumour burden: ``a = clip(gain * T_obs / t_ref, low, high)``.

    ``t_ref = 0.2`` is the nominal initial tumour population in the upstream simulator
    (``AhnODE.activate``), so with ``gain = 1`` the policy starts near the maximum dose and tapers the
    dose as the observed tumour shrinks. Only ``obs[0]`` (observed T) is used. This is a hand-written
    heuristic for comparison, not a clinically derived rule.
    """

    def __init__(self, action_space: spaces.Box, t_ref: float = 0.2, gain: float = 1.0, name: str = "tumor_feedback"):
        if t_ref <= 0:
            raise ValueError("t_ref must be positive")
        self.low, self.high = _bounds(action_space)
        self.t_ref = float(t_ref)
        self.gain = float(gain)
        self.name = name

    def act(self, obs: np.ndarray) -> np.ndarray:
        tumour_obs = float(obs[0])
        dose = np.full(self.low.shape, self.gain * tumour_obs / self.t_ref, dtype=np.float32)
        return np.clip(dose, self.low, self.high).astype(np.float32)


def make_baseline(spec: BaselineSpec, action_space: spaces.Box) -> Policy:
    """Instantiate a baseline from its config spec."""
    if spec.type == "constant":
        if spec.dose is None:
            raise ValueError("constant baseline requires 'dose'")
        return ConstantDosePolicy(action_space, spec.dose, name=spec.name)
    if spec.type == "random":
        return RandomDosePolicy(action_space, seed=spec.seed, name=spec.name or "random_uniform")
    if spec.type == "tumor_feedback":
        return TumorFeedbackPolicy(action_space, t_ref=spec.t_ref, gain=spec.gain, name=spec.name or "tumor_feedback")
    raise ValueError(f"unknown baseline type {spec.type!r}")


DEFAULT_BASELINES: tuple[BaselineSpec, ...] = (
    BaselineSpec(type="constant", dose=0.0, name="no_treatment"),
    BaselineSpec(type="constant", dose=0.25, name="constant_0.25"),
    BaselineSpec(type="constant", dose=0.5, name="constant_0.5"),
    BaselineSpec(type="constant", dose=1.0, name="max_dose"),
    BaselineSpec(type="random", seed=0, name="random_uniform"),
    BaselineSpec(type="tumor_feedback", t_ref=0.2, gain=1.0, name="tumor_feedback"),
)
