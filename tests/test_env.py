"""The upstream environment: provenance, reset/step API, spaces, seeding, reward and termination semantics."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.envs import CONTINUOUS_ENV_IDS, OBS_KEYS, STATE_KEYS, full_state_from_info, make_env, verify_upstream_source

from conftest import SETTING1, SETTING3, SETTING5, constant_action


def test_installed_upstream_source_matches_pinned_commit():
    check = verify_upstream_source()
    assert check["match"], check


@pytest.mark.parametrize("env_id", CONTINUOUS_ENV_IDS)
def test_reset_and_step_api(env_id):
    env = make_env(env_id)
    obs, info = env.reset(seed=3)
    assert obs.shape == (3,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert set(info["state"]) == {"Normal Cell Population", "Tumor Cell Population", "Immune Cell Population",
                                  "Drug Concentration"}
    for a in (0.0, 0.5, 1.0):
        obs, reward, terminated, truncated, info = env.step(constant_action(a))
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float) and np.isfinite(reward)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
    env.close()


def test_spaces_match_upstream_definition(env1):
    act, obs = env1.action_space, env1.observation_space
    assert act.shape == (1,) and act.dtype == np.float32
    np.testing.assert_array_equal(act.low, [0.0])
    np.testing.assert_array_equal(act.high, [1.0])
    assert obs.shape == (3,) and obs.dtype == np.float32
    np.testing.assert_array_equal(obs.low, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(obs.high, [2.0, 2.0, 1.0])
    assert OBS_KEYS == ("T", "I", "B") and STATE_KEYS == ("N", "T", "I", "B")


def test_observation_is_T_I_B_and_hides_normal_cells(env1):
    """Setting 1 has no observation noise, so the observation must equal the true [T, I, B] exactly."""
    obs, info = env1.reset(seed=0)
    for _ in range(20):
        state = full_state_from_info(info)
        np.testing.assert_allclose(obs, state[1:].astype(np.float32), rtol=0, atol=0)
        obs, _, _, _, info = env1.step(constant_action(0.7))


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_out_of_bounds_action_is_rejected_by_upstream(env1, bad):
    env1.reset(seed=0)
    with pytest.raises(ValueError):
        env1.step(constant_action(bad))


@pytest.mark.parametrize("env_id", [SETTING3, SETTING5, "AhnChemoEnv-continuous"])
def test_same_seed_gives_identical_trajectory(env_id):
    env = make_env(env_id)
    actions = np.linspace(0, 1, 60, dtype=np.float32)

    def rollout(seed):
        obs, info = env.reset(seed=seed)
        out = [obs.copy()]
        for a in actions:
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            out.append(np.concatenate([obs, [r], full_state_from_info(info)]))
            if term or trunc:
                break
        return np.concatenate(out)

    np.testing.assert_array_equal(rollout(11), rollout(11))
    assert not np.array_equal(rollout(11), rollout(12))
    env.close()


def test_constant_dose_episode_runs_to_time_limit(env1):
    obs, info = env1.reset(seed=0)
    steps, terminated, truncated = 0, False, False
    while not (terminated or truncated):
        obs, r, terminated, truncated, info = env1.step(constant_action(0.5))
        steps += 1
    assert steps == 600 and truncated and not terminated


def test_no_treatment_dies_in_setting1_with_death_penalty(env1):
    """Deterministic setting: with zero dose N falls below 0.7*N0 and upstream returns -100 on that step."""
    obs, info = env1.reset(seed=0)
    n0 = full_state_from_info(info)[0]
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        obs, r, terminated, truncated, info = env1.step(constant_action(0.0))
        steps += 1
    assert terminated and not truncated
    assert r == -100.0
    assert full_state_from_info(info)[0] < 0.7 * n0
    assert steps == 73  # regression value for the pinned upstream commit


def test_reward_is_computed_from_pre_transition_state(env1):
    """Upstream reward: r_t = N_t/N_0 - T_t/T_0 - a_t using the state *before* the step (non-terminal steps)."""
    obs, info = env1.reset(seed=0)
    s0 = full_state_from_info(info)
    prev = s0
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = float(rng.uniform(0.3, 1.0))
        obs, r, terminated, truncated, info = env1.step(constant_action(a))
        if terminated:
            break
        expected = np.float32(prev[0]) / np.float32(s0[0]) - np.float32(prev[1]) / np.float32(s0[1]) - np.float32(a)
        assert r == pytest.approx(float(expected), rel=1e-5, abs=1e-6)
        prev = full_state_from_info(info)


def test_max_t_override_controls_episode_length():
    env = make_env(SETTING1, max_t=10)
    env.reset(seed=0)
    steps = terminated = truncated = 0
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(constant_action(0.5))
        steps += 1
    assert truncated and not terminated and steps == 10


def test_env_kwargs_only_for_generic_id():
    with pytest.raises(ValueError):
        make_env(SETTING1, env_kwargs={"obs_noise": 0.1})
    env = make_env("AhnChemoEnv-continuous", env_kwargs={"obs_noise": 0.0, "state_noise": 0.0, "pkpd_noise": 0.0})
    assert env.unwrapped.obs_noise == 0.0
    with pytest.raises(ValueError):
        make_env("AhnChemoEnv-discrete")


def test_noisy_setting_observation_differs_from_true_state(env3):
    obs, info = env3.reset(seed=0)
    diffs = []
    for _ in range(30):
        obs, _, term, trunc, info = env3.step(constant_action(0.5))
        diffs.append(np.abs(obs - full_state_from_info(info)[1:]).max())
    assert max(diffs) > 0  # observation noise is applied in setting 3
