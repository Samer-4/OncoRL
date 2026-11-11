"""Affine map between the actor's normalised action space [-1, 1]^d and the environment's Box bounds."""

from __future__ import annotations

import numpy as np


class ActionScaler:
    """``a_env = low + (a_norm + 1) / 2 * (high - low)`` and its inverse, with clipping.

    For AhnChemoEnv the Box is [0, 1], so ``a_env = (a_norm + 1) / 2``. The result is clipped to
    ``[low, high]`` in float32, because the upstream ``step`` raises ``ValueError`` for any action
    outside the bounds (even by floating-point round-off).
    """

    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        if self.low.shape != self.high.shape:
            raise ValueError("low and high must have the same shape")
        if not (np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high))):
            raise ValueError("action bounds must be finite")
        if np.any(self.high <= self.low):
            raise ValueError("high must be > low in every dimension")

    @property
    def shape(self) -> tuple[int, ...]:
        return self.low.shape

    def to_env(self, a_norm: np.ndarray) -> np.ndarray:
        a_norm = np.clip(np.asarray(a_norm, dtype=np.float32), -1.0, 1.0)
        a_env = self.low + (a_norm + 1.0) * 0.5 * (self.high - self.low)
        return np.clip(a_env, self.low, self.high).astype(np.float32)

    def to_normalized(self, a_env: np.ndarray) -> np.ndarray:
        a_env = np.asarray(a_env, dtype=np.float32)
        a_norm = 2.0 * (a_env - self.low) / (self.high - self.low) - 1.0
        return np.clip(a_norm, -1.0, 1.0).astype(np.float32)
