"""Saving and reloading TD3 checkpoints."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from oncorl.agents import TD3Agent

from test_td3 import make_agent, random_batch


def test_roundtrip_reproduces_every_network_counter_and_config(tmp_path):
    agent = make_agent(seed=3)
    for i in range(5):
        agent.update(random_batch(seed=i))
    path = agent.save(tmp_path / "ckpt.pt", extra={"step": 123})
    loaded = TD3Agent.load(path)
    obs, act = torch.rand(10, 3), torch.rand(10, 1) * 2 - 1
    with torch.no_grad():
        for name in ("actor", "actor_target"):
            torch.testing.assert_close(getattr(loaded, name)(obs), getattr(agent, name)(obs), rtol=0, atol=0)
        for name in ("critic1", "critic2", "critic1_target", "critic2_target"):
            torch.testing.assert_close(getattr(loaded, name)(obs, act), getattr(agent, name)(obs, act), rtol=0, atol=0)
    assert (loaded.total_updates, loaded.actor_updates) == (agent.total_updates, agent.actor_updates) == (5, 2)
    assert loaded.config == agent.config
    assert loaded.checkpoint_extra == {"step": 123}
    np.testing.assert_array_equal(loaded.scaler.low, agent.scaler.low)
    np.testing.assert_array_equal(loaded.scaler.high, agent.scaler.high)


def test_training_continues_identically_after_reload(tmp_path):
    """Optimiser moments and both private RNG streams are restored, so the next update is bit-identical."""
    agent = make_agent(seed=4)
    for i in range(3):
        agent.update(random_batch(seed=i))
    loaded = TD3Agent.load(agent.save(tmp_path / "c.pt"))
    batch = random_batch(seed=99)
    agent.update(batch)  # update #4 -> critic step with smoothing noise + delayed actor/target step
    loaded.update(batch)
    for name in ("actor", "critic1", "critic2", "actor_target", "critic1_target", "critic2_target"):
        for p, q in zip(getattr(agent, name).parameters(), getattr(loaded, name).parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    o = np.array([0.1, 0.2, 0.3], np.float32)
    np.testing.assert_array_equal(agent.select_action(o, explore=True), loaded.select_action(o, explore=True))


def test_checkpoint_loads_with_safe_weights_only_unpickler(tmp_path):
    path = make_agent().save(tmp_path / "c.pt")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
        payload = torch.load(path, weights_only=True)
    assert payload["format_version"] == 1
    assert {"actor", "critic1", "critic2", "actor_opt", "np_rng_state"} <= set(payload)
    assert not (tmp_path / "c.pt.tmp").exists()  # atomic write cleaned up
