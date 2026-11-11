"""Seed scheme and isolation of the simulator's global NumPy RNG."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.envs import make_env
from oncorl.seeding import preserved_global_numpy_rng, train_episode_seed, validation_seeds
from oncorl.seeding import test_seeds as make_test_seeds

from conftest import SETTING3, constant_action


def test_training_validation_and_test_patient_seeds_are_disjoint():
    train = {train_episode_seed(s, k) for s in range(10) for k in range(3000)}
    val, test = set(validation_seeds(1000)), set(make_test_seeds(1000))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)


def test_invalid_seed_arguments_raise():
    with pytest.raises(ValueError):
        train_episode_seed(-1, 0)
    with pytest.raises(ValueError):
        train_episode_seed(0, 1_000_000)
    with pytest.raises(ValueError):
        validation_seeds(10, base=999_995)


def test_preserved_global_numpy_rng_restores_state():
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    with preserved_global_numpy_rng():
        np.random.seed(123)
        np.random.rand(10)
    assert np.random.rand() == expected


def _train_episode(eval_mode: str) -> np.ndarray:
    """Run 60 steps of a noisy training episode, optionally interleaving an evaluation episode at step 30."""
    train_env, eval_env = make_env(SETTING3), make_env(SETTING3)
    obs, _ = train_env.reset(seed=1_000_000)
    traj = []
    for t in range(60):
        if t == 30 and eval_mode != "none":
            if eval_mode == "preserved":
                with preserved_global_numpy_rng():
                    eval_env.reset(seed=10_000)
                    for _ in range(20):
                        eval_env.step(constant_action(0.3))
            else:
                eval_env.reset(seed=10_000)
                for _ in range(20):
                    eval_env.step(constant_action(0.3))
        obs, r, *_ = train_env.step(constant_action(0.5))
        traj.append(np.append(obs, r))
    return np.array(traj)


def test_interleaved_evaluation_does_not_perturb_training_noise_stream():
    baseline = _train_episode("none")
    np.testing.assert_array_equal(_train_episode("preserved"), baseline)
    # Without the guard, the eval env's reset(seed) re-seeds the shared global RNG and changes training noise.
    assert not np.array_equal(_train_episode("unguarded"), baseline)
