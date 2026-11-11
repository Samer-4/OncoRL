"""Shared fixtures. Environments are the real upstream DTRGym AhnChemoEnv (no mocks of the simulator)."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.config import TD3Config
from oncorl.envs import make_env

SETTING1 = "AhnChemoEnv-continuous-setting1"  # deterministic
SETTING3 = "AhnChemoEnv-continuous-setting3"  # PK/PD variation + state and observation noise
SETTING5 = "AhnChemoEnv-continuous-setting5"  # ... + missing observations


@pytest.fixture
def env1():
    env = make_env(SETTING1)
    yield env
    env.close()


@pytest.fixture
def env3():
    env = make_env(SETTING3)
    yield env
    env.close()


@pytest.fixture
def short_env3():
    """Setting 3 with a 40-step (10-day) horizon, for fast tests that need complete episodes."""
    env = make_env(SETTING3, max_t=40)
    yield env
    env.close()


@pytest.fixture
def small_td3_config() -> TD3Config:
    return TD3Config(hidden_sizes=(32, 32), batch_size=16, buffer_size=1000)


def constant_action(value: float) -> np.ndarray:
    return np.array([value], dtype=np.float32)
