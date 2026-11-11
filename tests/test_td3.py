"""TD3 mechanics: action scaling, exploration, the clipped double-Q target with target policy smoothing,
delayed actor/target updates, Polyak averaging, and a functional learning check."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from oncorl.agents import ActionScaler, Batch, ReplayBuffer, TD3Agent, soft_update
from oncorl.config import TD3Config


def make_agent(cfg: TD3Config | None = None, seed: int = 0) -> TD3Agent:
    return TD3Agent(3, 1, [0.0], [1.0], cfg or TD3Config(hidden_sizes=(32, 32), batch_size=16), seed=seed)


def random_batch(n: int = 16, seed: int = 0, terminal: float = 0.0) -> Batch:
    rng = np.random.default_rng(seed)
    return Batch(
        obs=rng.uniform(0, 1, (n, 3)).astype(np.float32),
        actions=rng.uniform(-1, 1, (n, 1)).astype(np.float32),
        rewards=rng.normal(size=(n, 1)).astype(np.float32),
        next_obs=rng.uniform(0, 1, (n, 3)).astype(np.float32),
        terminals=np.full((n, 1), terminal, np.float32),
    )


def _t(x):
    return torch.as_tensor(x)


# ---- action scaling --------------------------------------------------------------------------
def test_action_scaler_maps_normalised_actions_to_env_bounds():
    s = ActionScaler([0.0], [1.0])
    np.testing.assert_allclose(s.to_env([-1.0]), [0.0])
    np.testing.assert_allclose(s.to_env([0.0]), [0.5])
    np.testing.assert_allclose(s.to_env([1.0]), [1.0])
    np.testing.assert_allclose(s.to_env([7.0]), [1.0])  # clipped
    np.testing.assert_allclose(s.to_env([-7.0]), [0.0])
    assert s.to_env([0.3]).dtype == np.float32
    grid = np.linspace(-1, 1, 21, dtype=np.float32)[:, None]
    np.testing.assert_allclose(s.to_normalized(s.to_env(grid)), grid, atol=1e-6)
    s2 = ActionScaler([-2.0, 0.0], [2.0, 10.0])
    np.testing.assert_allclose(s2.to_env([0.0, 0.0]), [0.0, 5.0])
    with pytest.raises(ValueError):
        ActionScaler([1.0], [1.0])


def test_scaled_actions_are_always_accepted_by_upstream_env(env1):
    agent = make_agent()
    env1.reset(seed=0)
    for a in (-1.0, -0.9999999, 0.0, 0.9999999, 1.0, 1.0000001, 3.0):
        env1.step(agent.to_env_action(np.array([a], np.float32)))  # must never raise ValueError


# ---- acting ----------------------------------------------------------------------------------
def test_select_action_is_deterministic_without_exploration_and_bounded_with_it():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), exploration_noise=0.5))
    obs = np.array([0.2, 0.005, 0.0], np.float32)
    det = np.array([agent.select_action(obs) for _ in range(5)])
    assert np.all(det == det[0])
    noisy = np.array([agent.select_action(obs, explore=True) for _ in range(300)])
    assert noisy.min() >= -1.0 and noisy.max() <= 1.0
    assert noisy.std() > 0.2
    rand = np.array([agent.random_action() for _ in range(300)])
    assert rand.min() >= -1.0 and rand.max() <= 1.0 and rand.std() > 0.4


# ---- TD target -------------------------------------------------------------------------------
def test_target_matches_manual_clipped_double_q_without_smoothing_noise():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_noise=0.0, gamma=0.9))
    b = random_batch()
    y = agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    with torch.no_grad():
        a2 = agent.actor_target(_t(b.next_obs))
        q = torch.min(agent.critic1_target(_t(b.next_obs), a2), agent.critic2_target(_t(b.next_obs), a2))
    torch.testing.assert_close(y, _t(b.rewards) + 0.9 * q)


def test_terminal_transitions_do_not_bootstrap():
    agent = make_agent()
    b = random_batch(terminal=1.0)
    y = agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    torch.testing.assert_close(y, _t(b.rewards))


class ConstQ(nn.Module):
    """Critic stub returning a constant and recording the actions it was queried with."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.seen_actions: list[torch.Tensor] = []

    def forward(self, obs, act):
        self.seen_actions.append(act.detach().clone())
        return torch.full((obs.shape[0], 1), self.value)


class ConstActor(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, obs):
        return torch.full((obs.shape[0], 1), self.value)


def test_target_uses_the_minimum_of_the_two_target_critics():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), gamma=0.5))
    b = random_batch()
    agent.critic1_target, agent.critic2_target = ConstQ(5.0), ConstQ(3.0)
    y = agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    torch.testing.assert_close(y, _t(b.rewards) + 0.5 * 3.0)
    agent.critic1_target, agent.critic2_target = ConstQ(-1.0), ConstQ(2.0)
    y = agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    torch.testing.assert_close(y, _t(b.rewards) - 0.5)


def test_target_policy_smoothing_noise_is_clipped():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_noise=10.0, noise_clip=0.3))
    agent.actor_target = ConstActor(0.0)
    spy = ConstQ(0.0)
    agent.critic1_target, agent.critic2_target = spy, ConstQ(0.0)
    b = random_batch(n=512)
    agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    acts = torch.cat(spy.seen_actions)
    assert acts.abs().max() <= 0.3 + 1e-6  # |noise| <= noise_clip
    assert acts.std() > 0.2  # noise is really applied


def test_smoothed_target_actions_stay_in_valid_range():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_noise=0.5, noise_clip=0.5))
    agent.actor_target = ConstActor(1.0)
    spy = ConstQ(0.0)
    agent.critic1_target, agent.critic2_target = spy, ConstQ(0.0)
    b = random_batch(n=512)
    agent.compute_target(_t(b.rewards), _t(b.next_obs), _t(b.terminals))
    acts = torch.cat(spy.seen_actions)
    assert acts.max() <= 1.0 and acts.min() >= 0.5


# ---- updates ---------------------------------------------------------------------------------
def _snapshot(module):
    return [p.detach().clone() for p in module.parameters()]


def _changed(before, module):
    return any(not torch.equal(b, p) for b, p in zip(before, module.parameters()))


def test_critics_update_every_step_actor_and_targets_only_every_policy_delay():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_delay=2, batch_size=16))
    snaps = {n: _snapshot(getattr(agent, n)) for n in
             ("actor", "critic1", "critic2", "actor_target", "critic1_target", "critic2_target")}

    info1 = agent.update(random_batch(seed=1))
    assert _changed(snaps["critic1"], agent.critic1) and _changed(snaps["critic2"], agent.critic2)
    for n in ("actor", "actor_target", "critic1_target", "critic2_target"):
        assert not _changed(snaps[n], getattr(agent, n)), f"{n} changed before the delayed update"
    assert "actor_loss" not in info1

    info2 = agent.update(random_batch(seed=2))
    for n in ("actor", "actor_target", "critic1_target", "critic2_target"):
        assert _changed(snaps[n], getattr(agent, n)), f"{n} did not change at the delayed update"
    assert "actor_loss" in info2
    assert agent.total_updates == 2 and agent.actor_updates == 1


def test_actor_step_leaves_critic_trainable_and_untouched():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_delay=1))
    agent.update(random_batch(seed=3))
    assert all(p.requires_grad for p in agent.critic1.parameters())
    assert all(not p.requires_grad for p in agent.critic1_target.parameters())


def test_soft_update_is_polyak_average():
    torch.manual_seed(0)
    src, tgt = nn.Linear(3, 2), nn.Linear(3, 2)
    expected = [0.1 * s.detach() + 0.9 * t.detach() for s, t in zip(src.parameters(), tgt.parameters())]
    soft_update(tgt, src, 0.1)
    for e, p in zip(expected, tgt.parameters()):
        torch.testing.assert_close(p.detach(), e)


def test_update_returns_finite_diagnostics():
    agent = make_agent(TD3Config(hidden_sizes=(32, 32), policy_delay=1))
    info = agent.update(random_batch())
    assert set(info) >= {"critic1_loss", "critic2_loss", "q1_mean", "q2_mean", "target_mean", "actor_loss"}
    assert all(np.isfinite(v) for v in info.values())


def test_td3_learns_a_one_step_continuous_bandit():
    """Functional check of all update rules together: r = -(a - 0.4)^2 and every transition is terminal,
    so Q*(o, a) = r and the optimal normalised action is 0.4 for every observation."""
    cfg = TD3Config(hidden_sizes=(64, 64), actor_lr=1e-3, critic_lr=1e-3, batch_size=128)
    agent = make_agent(cfg, seed=0)
    buf = ReplayBuffer(3, 1, 5000, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(5000):
        o = rng.uniform(0, 1, 3).astype(np.float32)
        a = rng.uniform(-1, 1, 1).astype(np.float32)
        buf.add(o, a, float(-(a[0] - 0.4) ** 2), o, terminal=True)
    for _ in range(1500):
        agent.update(buf.sample(cfg.batch_size))
    test_obs = rng.uniform(0, 1, (20, 3)).astype(np.float32)
    acts = np.array([agent.select_action(o)[0] for o in test_obs])
    assert np.all(np.abs(acts - 0.4) < 0.1), acts
