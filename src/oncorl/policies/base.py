"""Common policy interface.

A policy maps the agent's *observation* to an environment action. By construction the interface
receives nothing else -- in particular not the ``info`` dictionary that carries the full simulator
state (including the hidden normal-cell count ``N``) -- so hidden biological variables cannot leak
into a policy through the rollout code.
"""

from __future__ import annotations

import abc

import numpy as np


class Policy(abc.ABC):
    """Observation -> action mapping used for rollouts and evaluation."""

    name: str = "policy"

    def reset(self, seed: int | None = None) -> None:  # noqa: B027  (optional hook, default no-op)
        """Called at the start of every episode with that episode's patient seed."""

    @abc.abstractmethod
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return an action in the environment's action space for observation ``obs``."""
