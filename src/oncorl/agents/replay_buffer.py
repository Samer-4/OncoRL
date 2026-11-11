"""Uniform experience replay with a fixed-size circular buffer."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    obs: np.ndarray  # (B, obs_dim)
    actions: np.ndarray  # (B, act_dim), normalised to [-1, 1]
    rewards: np.ndarray  # (B, 1)
    next_obs: np.ndarray  # (B, obs_dim)
    terminals: np.ndarray  # (B, 1); 1.0 only for true terminations (patient death), 0.0 for time-limit truncation


class ReplayBuffer:
    """Stores transitions ``(o_t, a_t, r_t, o_{t+1}, terminal_{t+1})`` and samples them uniformly.

    ``terminal`` must be the gymnasium ``terminated`` flag, *not* ``terminated or truncated``: when an
    episode is cut by the time limit, the next state still has value and the TD target must bootstrap
    from it. Sampling uses a private ``np.random.Generator`` so that it is reproducible and does not
    interact with the simulator's use of NumPy's global RNG.
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.terminals = np.zeros((self.capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(self, obs, action, reward: float, next_obs, terminal: bool | float) -> None:
        i = self._ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminals[i] = float(terminal)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if self._size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = self._rng.integers(0, self._size, size=batch_size)
        return Batch(
            obs=self.obs[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_obs=self.next_obs[idx],
            terminals=self.terminals[idx],
        )
