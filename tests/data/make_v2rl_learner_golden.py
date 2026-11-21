"""Generate tests/data/v2rl_learner_golden.npz with the ORIGINAL learner code (2026-11-15, before the sequential
MATD3 variant was added). It pins, for every pre-existing learner type, the initial weights, the weights after six
deterministic updates on a fixed replay sample, and the greedy actions on fixed observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from oncorl.v2rl.buffer import ComponentReplay
from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.env import JOINT_DIM
from oncorl.v2rl.learners import build_learner

SPECS = {
    "td3": dict(type="td3"),
    "matd3_hard_min_raw": dict(type="matd3", combiner="hard_min", critic_input="raw_and_min"),
    "matd3_hard_min_exec": dict(type="matd3", combiner="hard_min", critic_input="executed"),
    "matd3_hard_min_gap_exec": dict(type="matd3", combiner="hard_min_gap", critic_input="executed"),
    "matd3_softmin_st": dict(type="matd3", combiner="softmin_st"),
}


def flat(lr) -> np.ndarray:
    mods = (lr.actors, lr.critic1, lr.critic2, lr.actors_t, lr.critic1_t, lr.critic2_t)
    return torch.cat([p.detach().flatten() for m in mods for p in m.parameters()]).numpy().copy()


def golden() -> dict[str, np.ndarray]:
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    obs_eval = rng.normal(size=(16, JOINT_DIM)).astype(np.float32)
    out = {"obs_eval": obs_eval}
    for name, kw in SPECS.items():
        spec = AgentSpec(hidden_sizes=(16, 16), batch_size=32, buffer_size=400, policy_delay=2, **kw)
        lr = build_learner(spec, seed=7)
        out[f"{name}/init"] = flat(lr)
        buf = ComponentReplay(JOINT_DIM, lr.n_actions, 400, 3)
        r = np.random.default_rng(5)
        for _ in range(120):
            buf.add(r.normal(size=JOINT_DIM), r.uniform(-1, 1, lr.n_actions), r.normal(0, 0.1), r.uniform(0, 1),
                    r.uniform(0.5, 1), r.random() < 0.1, int(r.integers(4)), r.normal(size=JOINT_DIM))
        lam = np.array([0.2, 0.1, 0.3, 0.05])
        for _ in range(6):
            lr.update(buf.sample(32), lam)
        out[f"{name}/after_updates"] = flat(lr)
        out[f"{name}/actions"] = np.stack([lr.act(o, explore=False) for o in obs_eval])
        out[f"{name}/explore_actions"] = np.stack([lr.act(o, explore=True) for o in obs_eval])
    return out


if __name__ == "__main__":
    path = Path(__file__).with_name("v2rl_learner_golden.npz")
    np.savez_compressed(path, **golden())
    print("wrote", path)
