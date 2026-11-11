"""Baseline policies and the rollout code that records observations and full state separately."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from oncorl.config import BaselineSpec
from oncorl.evaluation.rollout import run_episode
from oncorl.policies import (
    DEFAULT_BASELINES,
    ConstantDosePolicy,
    Policy,
    RandomDosePolicy,
    TumorFeedbackPolicy,
    make_baseline,
)

BOX = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)


@pytest.mark.parametrize("spec", DEFAULT_BASELINES, ids=lambda s: s.name)
def test_baselines_return_valid_actions(spec):
    policy = make_baseline(spec, BOX)
    policy.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs = rng.uniform([0, 0, 0], [2, 2, 1]).astype(np.float32)
        a = policy.act(obs)
        assert a.shape == (1,) and a.dtype == np.float32 and BOX.contains(a)


def test_constant_policy_and_no_treatment():
    assert ConstantDosePolicy(BOX, 0.0).act(np.zeros(3, np.float32))[0] == 0.0
    assert ConstantDosePolicy(BOX, 0.25).act(np.ones(3, np.float32))[0] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ConstantDosePolicy(BOX, 1.2)


def test_random_policy_is_reproducible_per_episode_and_isolated_from_global_rng():
    p = RandomDosePolicy(BOX, seed=0)
    state_before = np.random.get_state()[1].copy()

    def schedule(ep_seed):
        p.reset(seed=ep_seed)
        return np.array([p.act(np.zeros(3, np.float32))[0] for _ in range(20)])

    a, b, c = schedule(5), schedule(5), schedule(6)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_array_equal(np.random.get_state()[1], state_before)  # global RNG untouched


def test_tumor_feedback_is_proportional_and_clipped():
    p = TumorFeedbackPolicy(BOX, t_ref=0.2, gain=1.0)
    assert p.act(np.array([0.1, 1.0, 0.3], np.float32))[0] == pytest.approx(0.5)
    assert p.act(np.array([0.4, 0.0, 0.0], np.float32))[0] == 1.0
    assert p.act(np.array([0.0, 2.0, 1.0], np.float32))[0] == 0.0


def test_make_baseline_rejects_unknown_type():
    with pytest.raises(ValueError):
        make_baseline(BaselineSpec(type="oracle"), BOX)


@pytest.mark.parametrize("spec", DEFAULT_BASELINES, ids=lambda s: s.name)
def test_baselines_complete_episodes_on_upstream_env(short_env3, spec):
    rec = run_episode(short_env3, make_baseline(spec, short_env3.action_space), episode_seed=20000)
    L = rec.length
    assert 1 <= L <= 40
    assert rec.observations.shape == (L + 1, 3)
    assert rec.states.shape == (L + 1, 4)
    assert rec.actions.shape == (L, 1)
    assert rec.rewards.shape == (L,)
    assert rec.terminated or rec.truncated


class _SpyPolicy(Policy):
    """Records exactly what the rollout passes to the policy."""

    name = "spy"

    def __init__(self):
        self.inputs = []

    def act(self, obs):
        self.inputs.append(np.array(obs, copy=True))
        obs[:] = 99.0  # mutating the argument must not corrupt the env or the recorded observations
        return np.array([0.5], np.float32)


def test_policy_receives_only_the_observation(short_env3):
    spy = _SpyPolicy()
    rec = run_episode(short_env3, spy, episode_seed=20001)
    inputs = np.stack(spy.inputs)
    assert inputs.shape == (rec.length, 3)  # [T, I, B] only -- the hidden N is never passed
    np.testing.assert_array_equal(inputs, rec.observations[:-1])
    assert not np.any(rec.observations == 99.0)
    # The recorded full state is different information (it contains N and is noise-free).
    assert rec.states.shape[1] == 4
