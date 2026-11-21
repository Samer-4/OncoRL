"""Replay buffer storing reward *components*, so the Lagrangian reward is formed at sampling time.

Each row holds (o, a_raw, tumour, cost, discount, done, config, o'). Here a_raw contains the raw normalised
proposals: 1 column for TD3, or 2 columns (oncology, ceiling) for MATD3. ``discount`` is γ^{Δt/21 d}, a
per-transition factor that handles variable-length intervals. The scalar reward is r = tumour − λ[config]·cost,
computed by the learner with the *current* multiplier, so changing λ never leaves stale rewards in the buffer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_FIELDS = ("obs", "actions", "tumour", "cost", "discount", "done", "config", "next_obs")


class ComponentReplay:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int, seed: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros((capacity, act_dim), np.float32)
        self.tumour = np.zeros((capacity, 1), np.float32)
        self.cost = np.zeros((capacity, 1), np.float32)
        self.discount = np.zeros((capacity, 1), np.float32)
        self.done = np.zeros((capacity, 1), np.float32)
        self.config = np.zeros(capacity, np.int64)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(13,)))

    def __len__(self) -> int:
        return self.size

    def add(self, obs, actions, tumour: float, cost: float, discount: float, done: bool, config: int, next_obs):
        vals = np.concatenate([np.ravel(obs), np.ravel(actions), [tumour, cost, discount], np.ravel(next_obs)])
        if not np.isfinite(vals).all():
            raise FloatingPointError("non-finite transition")
        i = self.ptr
        self.obs[i], self.actions[i], self.next_obs[i] = obs, actions, next_obs
        self.tumour[i], self.cost[i], self.discount[i], self.done[i] = tumour, cost, discount, float(done)
        self.config[i] = config
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {k: getattr(self, k)[idx] for k in _FIELDS}

    def save(self, path: str | Path) -> None:
        n = self.size
        np.savez_compressed(path, ptr=self.ptr, size=n, rng=np.array([repr(self.rng.bit_generator.state)]),
                            **{k: getattr(self, k)[: max(n, self.ptr)] for k in _FIELDS})

    def load(self, path: str | Path) -> None:
        z = np.load(path, allow_pickle=False)
        n = int(z["size"])
        m = len(z["obs"])
        for k in _FIELDS:
            getattr(self, k)[:m] = z[k]
        self.ptr, self.size = int(z["ptr"]), n
        import ast

        self.rng.bit_generator.state = ast.literal_eval(str(z["rng"][0]))


class NStepReplay:
    """n-step transitions for the component replay (added 2026-11-15; ``agent.n_step``, default 1 = original).

    Consecutive 1-step transitions of one episode are combined before they enter the inner ``ComponentReplay``.
    For transition t with per-step components (T_k, C_k, d_k) = (tumour, cost, per-transition discount
    γ^{Δt_k/21 d}) and m = min(n, transitions left in the episode):

        T^(n)_t = Σ_{k<m} (Π_{j<k} d_{t+j}) T_{t+k},   C^(n)_t likewise,   D^(n)_t = Π_{j<m} d_{t+j},
        done^(n)_t = done_{t+m-1},   o'^(n)_t = o_{t+m}.

    The learner's unchanged target y = (T^(n) − λ C^(n)) + D^(n) (1 − done^(n)) min_i Q'_i(o'^(n), π'(o'^(n))) is then
    the n-step TD target. Forming the reward from the summed components at sampling time is exact: r = T − λ C is
    linear, and all transitions of an episode share one λ index (one ANC configuration per episode). Variable
    elapsed time enters only through the per-transition discounts. A terminal transition flushes the episode
    without bootstrapping; ``end_episode(truncated=True)`` would flush a non-terminal end WITH bootstrapping from the
    last observed state. The training loop never truncates: every episode runs to the evaluation day.

    Off-policy note: the intermediate actions are those of the behaviour policy at collection time; no correction is
    applied (as in standard uncorrected n-step TD3/DDPG variants), so the target mixes behaviour-policy rewards for
    n−1 steps with the current target policy afterwards.

    For diagnostics, the raw 1-step transitions are kept in a second buffer that is never sampled; row j of the
    n-step buffer starts at raw row j (both are chronological; neither wraps at the default capacity).
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, seed: int, n: int):
        if n < 2:
            raise ValueError("NStepReplay needs n >= 2; use ComponentReplay for n = 1")
        self.n = int(n)
        self.inner = ComponentReplay(obs_dim, act_dim, capacity, seed)
        self.raw = ComponentReplay(obs_dim, act_dim, capacity, seed)  # diagnostics only; never sampled
        self.pending: list[tuple] = []

    def __len__(self) -> int:
        return len(self.inner)

    @property
    def capacity(self) -> int:
        return self.inner.capacity

    def add(self, obs, actions, tumour: float, cost: float, discount: float, done: bool, config: int, next_obs):
        self.raw.add(obs, actions, tumour, cost, discount, done, config, next_obs)
        self.pending.append((np.array(obs, np.float32), np.array(actions, np.float32), float(tumour), float(cost),
                             float(discount), bool(done), int(config), np.array(next_obs, np.float32)))
        if done:
            self.end_episode(truncated=False)
        elif len(self.pending) == self.n:
            self._emit_oldest(terminal=False)

    def end_episode(self, truncated: bool) -> None:
        """Flush the remaining transitions of the episode (shorter windows)."""
        while self.pending:
            self._emit_oldest(terminal=not truncated)

    def _emit_oldest(self, terminal: bool) -> None:
        obs, actions, _, _, _, _, config, _ = self.pending[0]
        t_sum = c_sum = 0.0
        disc = 1.0
        for _, _, t_k, c_k, d_k, _, cfg_k, _ in self.pending:
            if cfg_k != config:
                raise ValueError("an n-step window spans two episodes")
            t_sum += disc * t_k
            c_sum += disc * c_k
            disc *= d_k
        last_done, last_next = self.pending[-1][5], self.pending[-1][7]
        done = last_done if not terminal else True
        if terminal and not last_done:
            raise ValueError("terminal flush requested but the last transition is not terminal")
        self.inner.add(obs, actions, t_sum, c_sum, disc, done, config, last_next)
        self.pending.pop(0)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        return self.inner.sample(batch_size)

    def save(self, path: str | Path) -> None:
        if self.pending:
            raise RuntimeError("cannot checkpoint an n-step replay in the middle of an episode")
        path = Path(path)
        self.inner.save(path)
        self.raw.save(path.with_name(path.stem + "_raw" + path.suffix))

    def load(self, path: str | Path) -> None:
        path = Path(path)
        self.inner.load(path)
        raw = path.with_name(path.stem + "_raw" + path.suffix)
        if raw.exists():
            self.raw.load(raw)
        self.pending = []


def make_replay(obs_dim: int, act_dim: int, capacity: int, seed: int, n_step: int = 1):
    """n_step = 1: the original ComponentReplay (unchanged code path); n_step > 1: NStepReplay."""
    if n_step == 1:
        return ComponentReplay(obs_dim, act_dim, capacity, seed)
    return NStepReplay(obs_dim, act_dim, capacity, seed, n_step)
