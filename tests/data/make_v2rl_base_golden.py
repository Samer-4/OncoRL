"""Generate the golden record of the ORIGINAL ("base") v2rl observation vectors.

Run once with the pre-history code (2026-11-15, before the history_v1 layout was added). The test
``test_v2rl_history.py::test_base_observation_is_unchanged`` replays the same episodes and requires byte-identical
observations, so the original TD3/MATD3 baselines stay valid. Training patients only.
"""
from pathlib import Path

import numpy as np

from oncorl.v2rl.config import Experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.env import JOINT_FEATURES, DosingEnv

EXP = Experiment(name="golden", output_dir="unused")


def dose_sequence(rng: np.random.Generator, n: int = 30) -> np.ndarray:
    # mixture: holds (0), sub-minimum requests (3 -> hold), low and high doses
    kind = rng.integers(0, 4, n)
    return np.where(kind == 0, 0.0, np.where(kind == 1, 3.0, rng.uniform(20, 100, n)))


def rollouts():
    env = DosingEnv(EXP.env, EXP.reward)
    rng = np.random.default_rng(20261115)
    obs, ep_index = [], []
    e = 0
    for level in ("clean", "medium", "high"):
        for k in train_keys(EXP, 0, 6, level):
            doses = dose_sequence(rng)
            o, _ = env.reset(k.draw, k.anc_set, k.noise(EXP.noise.master_seed))
            obs.append(o); ep_index.append(e)
            done, i = False, 0
            while not done:
                o, _, done, _ = env.step(float(doses[i])); i += 1
                obs.append(o); ep_index.append(e)
            e += 1
    return np.stack(obs), np.array(ep_index)


if __name__ == "__main__":
    obs, idx = rollouts()
    out = Path(__file__).with_name("v2rl_base_observations.npz")
    np.savez_compressed(out, obs=obs, episode=idx, features=np.array(JOINT_FEATURES))
    print(f"wrote {out}: {obs.shape}")
