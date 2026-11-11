"""Replay buffer storage, circular overwrite and reproducible sampling."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.agents.replay_buffer import ReplayBuffer


def _fill(buf, n, start=0):
    for i in range(start, start + n):
        buf.add(obs=[i, i, i], action=[i / 100], reward=float(i), next_obs=[i + 1] * 3, terminal=(i % 2 == 0))


def test_add_and_sample_shapes_and_dtypes():
    buf = ReplayBuffer(obs_dim=3, act_dim=1, capacity=100, seed=0)
    _fill(buf, 10)
    batch = buf.sample(32)
    assert len(buf) == 10
    assert batch.obs.shape == (32, 3) and batch.next_obs.shape == (32, 3)
    assert batch.actions.shape == (32, 1) and batch.rewards.shape == (32, 1) and batch.terminals.shape == (32, 1)
    assert all(x.dtype == np.float32 for x in batch)
    # transitions stay aligned: next_obs = obs + 1 and reward = obs, terminal = (obs even)
    np.testing.assert_array_equal(batch.next_obs, batch.obs + 1)
    np.testing.assert_array_equal(batch.rewards[:, 0], batch.obs[:, 0])
    np.testing.assert_array_equal(batch.terminals[:, 0], (batch.obs[:, 0] % 2 == 0).astype(np.float32))


def test_circular_overwrite_keeps_most_recent():
    buf = ReplayBuffer(3, 1, capacity=5, seed=0)
    _fill(buf, 7)
    assert len(buf) == 5
    assert sorted(buf.obs[:, 0].tolist()) == [2, 3, 4, 5, 6]


def test_sampling_is_reproducible_and_seed_dependent():
    a, b, c = (ReplayBuffer(3, 1, 50, seed=s) for s in (1, 1, 2))
    for buf in (a, b, c):
        _fill(buf, 50)
    np.testing.assert_array_equal(a.sample(64).obs, b.sample(64).obs)
    assert not np.array_equal(a.sample(64).obs, c.sample(64).obs)


def test_sampling_does_not_touch_global_numpy_rng():
    buf = ReplayBuffer(3, 1, 50, seed=0)
    _fill(buf, 50)
    before = np.random.get_state()[1].copy()
    buf.sample(128)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_empty_buffer_and_bad_capacity():
    with pytest.raises(ValueError):
        ReplayBuffer(3, 1, 10).sample(1)
    with pytest.raises(ValueError):
        ReplayBuffer(3, 1, 0)
