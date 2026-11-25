"""Replay buffer for the ANC-first arms: proposed and executed actions stored separately, plus the toxicity signals.

One row per transition: o, u (proposed actor output), a_exec (executed request, normalised to [-1, 1]), the
administered dose (mg/m², 0 for a hold), tumour reward, cost (severe weeks in the interval), patient-level violation
increment (weeks), C_<t (true severe weeks before the transition; a training label only), discount, done, ANC
configuration and o'. The critics are trained on ``a_exec``; ``u`` is kept for diagnostics and consistency checks.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

FIELDS = ("obs", "u", "a_exec", "dose", "tumour", "cost", "viol", "past", "discount", "done", "config", "next_obs")
_SCALARS = ("dose", "tumour", "cost", "viol", "past", "discount", "done")


class Replay:
    def __init__(self, obs_dim: int, capacity: int, seed: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.u = np.zeros((capacity, 1), np.float32)
        self.a_exec = np.zeros((capacity, 1), np.float32)
        for k in _SCALARS:
            setattr(self, k, np.zeros((capacity, 1), np.float32))
        self.config = np.zeros(capacity, np.int64)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(13,)))

    def __len__(self) -> int:
        return self.size

    def add(self, obs, u: float, a_exec: float, dose: float, tumour: float, cost: float, viol: float, past: float,
            discount: float, done: bool, config: int, next_obs) -> None:
        scal = [u, a_exec, dose, tumour, cost, viol, past, discount]
        vals = np.concatenate([np.ravel(obs), scal, np.ravel(next_obs)])
        if not np.isfinite(vals).all():
            raise FloatingPointError("non-finite transition")
        if not (-1.0 - 1e-6 <= a_exec <= 1.0 + 1e-6 and -1.0 - 1e-6 <= u <= 1.0 + 1e-6):
            raise ValueError("actions must lie in [-1, 1]")
        if cost < 0 or viol < -1e-9 or viol > cost + 1e-6 or past < 0:
            raise ValueError("inconsistent toxicity signals (0 <= violation <= cost and past >= 0 are required)")
        i = self.ptr
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.u[i], self.a_exec[i], self.dose[i] = u, a_exec, dose
        self.tumour[i], self.cost[i], self.viol[i], self.past[i] = tumour, cost, viol, past
        self.discount[i], self.done[i] = discount, float(done)
        self.config[i] = config
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {k: getattr(self, k)[idx] for k in FIELDS}

    def view(self) -> dict[str, np.ndarray]:
        """Every stored transition (for fitting the shield and the past-toxicity estimator)."""
        return {k: getattr(self, k)[: self.size] for k in FIELDS}

    def save(self, path: str | Path) -> None:
        n = max(self.size, self.ptr)
        np.savez_compressed(path, ptr=self.ptr, size=self.size, rng=np.array([repr(self.rng.bit_generator.state)]),
                            **{k: getattr(self, k)[:n] for k in FIELDS})

    def load(self, path: str | Path) -> None:
        z = np.load(path, allow_pickle=False)
        m = len(z["obs"])
        for k in FIELDS:
            getattr(self, k)[:m] = z[k]
        self.ptr, self.size = int(z["ptr"]), int(z["size"])
        self.rng.bit_generator.state = ast.literal_eval(str(z["rng"][0]))
