"""Patient-paired counterfactual dose comparisons for the structured dose-effect critic (research only).

The semantics are those validated offline in ``scripts/v2rl_offline_critic.py`` (``candidate_doses`` and
``continue_from``, copied here so that the training package does not import scripts; a test checks they agree):

* From an environment snapshot (``copy.deepcopy``: the simulator state and every random stream), one dose is
  requested at the current visit. Holds apply exactly as in training. The given policy then acts until the end
  of treatment.
* The exact training objective from that visit on, split into its parts:
  G_tumour = sum_t (prod_{k<t} d_k) tumour_t and G_cost = sum_t (prod_{k<t} d_k) cost_t, so that
  G = G_tumour - lambda * G_cost for any multiplier lambda (the current dual variable, at use time).

``CounterfactualStore`` is a FIFO of decision states. Each state holds its observation and up to ``max_doses``
candidate doses (ascending) with their G parts. Minibatches return the within-state pairs and the class-balanced
weights of the material pairs. Counterfactual outcomes are only critic training targets; they never enter any
observation.
"""

from __future__ import annotations

import ast

import numpy as np

DELTAS = (-20.0, -10.0, -5.0, 5.0, 10.0, 20.0, None)  # None = 100 mg/m2


def candidate_doses(d0: float, max_dose: float = 100.0, min_dose: float = 5.0) -> list[tuple[str, float]]:
    """(tag, dose): the policy's own dose first, then d0 +- 5, +- 10, +- 20 and the maximum, bounded, with
    duplicates within 0.5 mg/m2 removed."""
    out = [("own", float(d0))]
    for delta in DELTAS:
        dose = max_dose if delta is None else float(np.clip(d0 + delta, min_dose, max_dose))
        if all(abs(dose - x) >= 0.5 for _, x in out):
            out.append(("alt", dose))
    return out


def continue_from(env, policy, first_dose: float | None, max_steps: int = 200) -> dict:
    """Continue from ``env``'s current state: request ``first_dose`` now (None = the policy's own action), then
    ``policy`` acts to the end. Returns the discounted tumour and cost parts and the number of simulator steps."""
    disc, tum, cost, k, done, first = 1.0, 0.0, 0.0, 0, False, None
    while not done:
        if k == 0 and first_dose is not None:
            onc, cap = first_dose, None
        else:
            onc, cap, _ = policy.act(env)
        _, comps, done, info = env.step(onc, cap)
        tum += disc * comps["tumour"]
        cost += disc * comps["cost"]
        disc *= comps["discount"]
        first = info if k == 0 else first
        k += 1
        if k > max_steps:
            raise RuntimeError("episode did not terminate")
    return {"G_tumour": tum, "G_cost": cost, "n_steps": k, "first_dose": float(first["dose"]),
            "first_held": bool(first["held"])}


class CounterfactualStore:
    def __init__(self, capacity: int, obs_dim: int, max_doses: int = 8):
        self.capacity, self.obs_dim, self.max_doses = int(capacity), int(obs_dim), int(max_doses)
        self.obs = np.zeros((self.capacity, self.obs_dim), np.float32)
        self.doses = np.full((self.capacity, self.max_doses), np.nan, np.float32)
        self.g_tumour = np.zeros((self.capacity, self.max_doses), np.float32)
        self.g_cost = np.zeros((self.capacity, self.max_doses), np.float32)
        self.n = np.zeros(self.capacity, np.int64)
        self.config = np.zeros(self.capacity, np.int64)
        self.ptr = self.size = 0
        self.added = 0
        self.env_steps = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, doses, g_tumour, g_cost, config: int, env_steps: int) -> None:
        order = np.argsort(doses)
        k = min(len(order), self.max_doses)
        i = self.ptr
        self.obs[i] = obs
        self.doses[i] = np.nan
        self.doses[i, :k] = np.asarray(doses, np.float32)[order][:k]
        self.g_tumour[i, :k] = np.asarray(g_tumour, np.float32)[order][:k]
        self.g_cost[i, :k] = np.asarray(g_cost, np.float32)[order][:k]
        self.n[i], self.config[i] = k, int(config)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1
        self.env_steps += int(env_steps)

    def minibatch(self, rng: np.random.Generator, n_states: int, lam: np.ndarray, material: float) -> dict | None:
        """Rows (obs, normalised dose) of ``n_states`` sampled states, within-state pairs (i lower dose, j higher),
        their return differences at the current multiplier, and class-balanced weights over the material pairs."""
        if self.size < 2:
            return None
        idx = rng.integers(0, self.size, n_states)
        obs, a, ii, jj, dg = [], [], [], [], []
        row = 0
        for s in idx:
            k = int(self.n[s])
            g = self.g_tumour[s, :k] - float(lam[self.config[s]]) * self.g_cost[s, :k]
            obs.append(np.repeat(self.obs[s][None], k, 0))
            a.append(self.doses[s, :k] / 50.0 - 1.0)
            p, q = np.triu_indices(k, 1)
            ii.append(row + p)
            jj.append(row + q)
            dg.append(g[q] - g[p])
            row += k
        dg = np.concatenate(dg)
        mat = np.abs(dg) >= material
        up, dn = mat & (dg > 0), mat & (dg < 0)
        if not (up.any() or dn.any()):
            return None
        w = np.zeros_like(dg)
        w[up] = 0.5 / up.sum() if up.any() else 0.0
        w[dn] = 0.5 / dn.sum() if dn.any() else 0.0
        w /= w.sum()
        return {"obs": np.concatenate(obs), "a": np.concatenate(a)[:, None].astype(np.float32),
                "i": np.concatenate(ii), "j": np.concatenate(jj), "dg": dg.astype(np.float32),
                "w": w.astype(np.float32), "n_up": int(up.sum()), "n_down": int(dn.sum())}

    def pair_scale(self, lam: np.ndarray, material: float) -> float:
        """SD of the material within-state return differences over the whole store, at the current multiplier."""
        d = []
        for s in range(self.size):
            k = int(self.n[s])
            g = self.g_tumour[s, :k] - float(lam[self.config[s]]) * self.g_cost[s, :k]
            p, q = np.triu_indices(k, 1)
            d.append(g[q] - g[p])
        d = np.concatenate(d) if d else np.zeros(0)
        d = d[np.abs(d) >= material]
        return float(d.std()) if len(d) > 1 else 1.0

    ARRAYS = ("obs", "doses", "g_tumour", "g_cost", "n", "config")

    def state(self) -> dict:
        """Tensors and ints only (checkpoints are loaded with torch.load(weights_only=True))."""
        import torch

        return {**{k: torch.as_tensor(getattr(self, k)) for k in self.ARRAYS},
                **{k: int(getattr(self, k)) for k in ("ptr", "size", "added", "env_steps")}}

    def load(self, st: dict) -> None:
        for k in self.ARRAYS:
            v = st[k]
            getattr(self, k)[...] = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
        self.ptr, self.size, self.added, self.env_steps = (int(st[k]) for k in ("ptr", "size", "added", "env_steps"))


def rng_state(rng: np.random.Generator) -> str:
    return repr(rng.bit_generator.state)


def set_rng_state(rng: np.random.Generator, s: str) -> None:
    rng.bit_generator.state = ast.literal_eval(s)
