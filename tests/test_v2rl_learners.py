"""OncoRL v2 RL learners: combiners, gradients, replay buffer, target updates, bounds and checkpoints."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from oncorl.v2rl.buffer import ComponentReplay
from oncorl.v2rl.combiner import gap_penalty, hard_min, softmin_st, softmin_weights, temperature_normalised
from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.env import JOINT_DIM
from oncorl.v2rl.learners import MATD3Learner, TD3Learner, build_learner, load_learner


def small_spec(**kw) -> AgentSpec:
    base = dict(hidden_sizes=(32, 32), batch_size=32, buffer_size=500, policy_delay=2)
    base.update(kw)
    return AgentSpec(**base)


def filled_buffer(act_dim: int, n: int = 200, seed: int = 0) -> ComponentReplay:
    rng = np.random.default_rng(seed)
    buf = ComponentReplay(JOINT_DIM, act_dim, 500, seed)
    for _ in range(n):
        buf.add(rng.normal(size=JOINT_DIM), rng.uniform(-1, 1, act_dim), rng.normal(0, 0.1), rng.uniform(0, 1),
                rng.uniform(0.5, 1), rng.random() < 0.1, int(rng.integers(4)), rng.normal(size=JOINT_DIM))
    return buf


# ------------------------------------------------------------------------------------------- combiners
def test_softmin_forward_equals_hard_min_and_gradients_are_lse_weights():
    a_o = torch.tensor([[-0.5], [0.3], [0.0]], requires_grad=True)
    a_x = torch.tensor([[0.2], [-0.4], [0.05]], requires_grad=True)
    tau = 0.1
    m = softmin_st(a_o, a_x, tau)
    assert torch.equal(m, torch.minimum(a_o, a_x).detach())
    m.sum().backward()
    w_o, w_x = softmin_weights(a_o.detach(), a_x.detach(), tau)
    assert torch.allclose(a_o.grad, w_o, atol=1e-6) and torch.allclose(a_x.grad, w_x, atol=1e-6)
    assert torch.allclose(a_o.grad + a_x.grad, torch.ones_like(a_o.grad), atol=1e-6)
    assert (a_o.grad > 0).all() and (a_x.grad > 0).all()
    assert a_o.grad[0] > 0.99 and a_x.grad[1] > 0.99  # binding agent gets ~all of dQ/dm when the gap >> tau


def test_softmin_gradient_is_monotone_in_gap():
    gaps = torch.linspace(-1, 1, 41)
    a_o = gaps.clone().requires_grad_(True)
    a_x = torch.zeros_like(gaps)
    softmin_st(a_o, a_x, 0.1).sum().backward()
    g = a_o.grad.numpy()
    assert np.all(np.diff(g) <= 1e-7)  # larger proposal (less binding) -> weakly smaller share


def test_hard_min_gradient_only_to_binding_actor_and_nonnegative_doses():
    a_o = torch.tensor([[-1.0], [0.5]], requires_grad=True)
    a_x = torch.tensor([[0.0], [-0.2]], requires_grad=True)
    hard_min(a_o, a_x).sum().backward()
    assert a_o.grad.flatten().tolist() == [1.0, 0.0] and a_x.grad.flatten().tolist() == [0.0, 1.0]
    m = softmin_st(torch.tensor([-1.0]), torch.tensor([-1.0]), 0.5)
    assert float(m) == -1.0  # equals hard-min (dose 0) even at a tie: never a negative dose


def test_gap_penalty_and_temperature():
    a_o, a_x = torch.tensor([[1.0]], requires_grad=True), torch.tensor([[-1.0]])
    p = gap_penalty(a_o, a_x)
    assert float(p) == pytest.approx(1.0)
    p.backward()
    assert float(a_o.grad) == pytest.approx(1.0)
    assert temperature_normalised(5.0, 100.0) == pytest.approx(0.1)


# ------------------------------------------------------------------------------------------- buffer
def test_replay_buffer_shapes_and_roundtrip(tmp_path):
    buf = filled_buffer(2, 50)
    b = buf.sample(16)
    assert b["obs"].shape == (16, JOINT_DIM) and b["actions"].shape == (16, 2)
    for k in ("tumour", "cost", "discount", "done"):
        assert b[k].shape == (16, 1)
    assert b["config"].shape == (16,) and b["config"].dtype == np.int64
    buf.save(tmp_path / "b.npz")
    other = ComponentReplay(JOINT_DIM, 2, 500, 99)
    other.load(tmp_path / "b.npz")
    assert len(other) == 50 and np.array_equal(other.obs[:50], buf.obs[:50])
    assert np.array_equal(other.sample(8)["obs"], buf.sample(8)["obs"])  # sampler RNG restored too


def test_replay_buffer_rejects_nonfinite():
    buf = ComponentReplay(JOINT_DIM, 1, 10, 0)
    with pytest.raises(FloatingPointError):
        buf.add(np.zeros(JOINT_DIM), [0.0], float("nan"), 0.0, 1.0, False, 0, np.zeros(JOINT_DIM))


# ------------------------------------------------------------------------------------------- learners
@pytest.mark.parametrize("kind", ["td3", "matd3"])
def test_action_bounds(kind):
    lr = build_learner(small_spec(type=kind), seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = lr.act(rng.normal(0, 10, JOINT_DIM), explore=True)
        assert a.shape == (lr.n_actions,) and np.all(np.abs(a) <= 1.0)
        d = lr.to_dose(a)
        assert np.all((d >= 0) & (d <= 100))
    assert np.all(np.abs(lr.random_action()) <= 1.0)


def test_target_networks_update_only_on_delayed_steps_by_polyak():
    lr = TD3Learner(small_spec(tau=0.5), seed=0)
    buf = filled_buffer(1)
    p_t0 = [p.clone() for p in lr.critic1_t.parameters()]
    lr.update(buf.sample(32), np.zeros(4))  # update 1: critic only
    assert all(torch.equal(a, b) for a, b in zip(p_t0, lr.critic1_t.parameters()))
    lr.update(buf.sample(32), np.zeros(4))  # update 2: actor + Polyak
    for old, new, src in zip(p_t0, lr.critic1_t.parameters(), lr.critic1.parameters()):
        assert torch.allclose(new, 0.5 * old + 0.5 * src.detach(), atol=1e-6)


def test_reward_uses_current_lambda_per_config():
    lr = TD3Learner(small_spec(), seed=0)
    buf = filled_buffer(1)
    batch = buf.sample(64)
    r0 = lr.update(batch, np.zeros(4))["reward_mean"]
    lam = np.array([0.0, 1.0, 2.0, 3.0])
    r1 = lr.update(batch, lam)["reward_mean"]
    expected = float(np.mean(batch["tumour"][:, 0] - lam[batch["config"]] * batch["cost"][:, 0]))
    assert r1 == pytest.approx(expected, abs=1e-5) and r1 < r0


@pytest.mark.parametrize("combiner", ["hard_min", "hard_min_gap", "softmin_st", "softmin_st_gap"])
def test_matd3_gradient_flow_reaches_both_actors(combiner):
    lr = MATD3Learner(small_spec(type="matd3", combiner=combiner, policy_delay=1), seed=1)
    buf = filled_buffer(2)
    info = lr.update(buf.sample(32), np.zeros(4))
    for name in ("oncology", "toxicity"):
        assert np.isfinite(info[f"actor_grad_norm_{name}"])
        assert info[f"actor_grad_norm_{name}"] > 0  # some signal reaches every actor (raw inputs / soft share)
    assert lr.parameters_finite()


def test_softmin_gives_nonbinding_actor_a_share_of_dq_dm():
    """With the critic's raw-action inputs zeroed, the non-binding actor gets gradient only via m."""
    for combiner, expect_signal in (("hard_min", False), ("softmin_st", True)):
        lr = MATD3Learner(small_spec(type="matd3", combiner=combiner, softmin_temperature_mg=20.0), seed=2)
        with torch.no_grad():  # remove the critic's dependence on the raw proposals (columns JOINT_DIM, +1)
            lr.critic1.net[0].weight[:, JOINT_DIM:JOINT_DIM + 2] = 0.0
        obs = torch.randn(64, JOINT_DIM)
        a_o = torch.full((64, 1), 0.2, requires_grad=True)  # non-binding (larger) proposal
        a_x = torch.full((64, 1), 0.0, requires_grad=True)
        q = lr.critic1(lr.critic_input(obs, torch.cat([a_o, a_x], -1), combine=lr.actor_combine)).sum()
        g_o, g_x = torch.autograd.grad(q, [a_o, a_x])
        assert g_x.abs().sum() > 0
        assert (g_o.abs().sum() > 0) == expect_signal


@pytest.mark.parametrize("kind", ["td3", "matd3"])
def test_checkpoint_roundtrip_reproduces_actions_and_updates(tmp_path, kind):
    lr = build_learner(small_spec(type=kind), seed=3)
    buf = filled_buffer(lr.n_actions)
    for _ in range(4):
        lr.update(buf.sample(32), np.full(4, 0.3))
    lr.save(tmp_path / "c.pt")
    lr2 = load_learner(tmp_path / "c.pt")
    obs = np.random.default_rng(1).normal(size=JOINT_DIM)
    assert np.array_equal(lr.act(obs, False), lr2.act(obs, False))
    assert np.array_equal(lr.act(obs, True), lr2.act(obs, True))  # exploration RNG restored
    b = buf.sample(32)
    i1, i2 = lr.update(b, np.full(4, 0.3)), lr2.update(b, np.full(4, 0.3))
    assert i1["critic1_loss"] == i2["critic1_loss"]


def test_nonfinite_loss_raises():
    lr = TD3Learner(small_spec(), seed=0)
    buf = filled_buffer(1)
    b = buf.sample(32)
    b["tumour"][0, 0] = np.inf
    with pytest.raises(FloatingPointError):
        lr.update(b, np.zeros(4))


# ------------------------------------------------------------------------------------------- executed-dose critic
def _exec_learner(seed=5):
    return MATD3Learner(small_spec(type="matd3", combiner="hard_min", critic_input="executed"), seed=seed)


def test_executed_critic_sees_only_observation_and_min():
    lr = _exec_learner()
    assert lr.critic1.net[0].in_features == JOINT_DIM + 1
    obs = torch.randn(4, JOINT_DIM)
    a = torch.tensor([[0.2, -0.3], [-0.5, 0.1], [0.4, 0.4], [-1.0, 1.0]])
    x = lr.critic_input(obs, a)
    assert torch.equal(x[:, -1], torch.minimum(a[:, 0], a[:, 1]))
    # swapping which actor holds the binding value leaves Q unchanged (no dependence on raw proposals)
    assert torch.equal(lr.critic1(x), lr.critic1(lr.critic_input(obs, a.flip(1))))
    with pytest.raises(ValueError):
        AgentSpec(type="matd3", combiner="softmin_st", critic_input="executed")


@pytest.mark.parametrize("case", ["oncology_binds", "toxicity_binds", "tie"])
def test_executed_critic_gradients_analytic_and_numeric(case):
    lr = _exec_learner()
    critic = lr.critic1.double()
    obs = torch.randn(8, JOINT_DIM, dtype=torch.float64)
    base = torch.empty(8, 1, dtype=torch.float64).uniform_(-0.6, 0.6)
    a_o = base.clone() if case != "toxicity_binds" else base + 0.2
    a_x = base + 0.2 if case == "oncology_binds" else base.clone()
    a_o.requires_grad_(True)
    a_x.requires_grad_(True)
    q = critic(lr.critic_input(obs, torch.cat([a_o, a_x], -1))).sum()
    g_o, g_x = torch.autograd.grad(q, [a_o, a_x])
    # analytic: dQ/dm at m = min(a_O, a_X), times the hard-min Jacobian
    m = torch.minimum(a_o, a_x).detach().requires_grad_(True)
    q_m = torch.autograd.grad(critic(torch.cat([obs, m], -1)).sum(), m)[0]
    w_o = {"oncology_binds": 1.0, "toxicity_binds": 0.0, "tie": 0.5}[case]
    assert torch.allclose(g_o, w_o * q_m, atol=1e-10) and torch.allclose(g_x, (1 - w_o) * q_m, atol=1e-10)
    assert torch.allclose(g_o + g_x, q_m, atol=1e-10)  # the full dQ/dm is always assigned, never more
    # numeric: central finite differences through the exact hard-min
    eps = 1e-6

    def Q(ao, ax):
        return critic(lr.critic_input(obs, torch.cat([ao, ax], -1))).detach()

    fd_o = (Q(a_o.detach() + eps, a_x.detach()) - Q(a_o.detach() - eps, a_x.detach())) / (2 * eps)
    fd_x = (Q(a_o.detach(), a_x.detach() + eps) - Q(a_o.detach(), a_x.detach() - eps)) / (2 * eps)
    assert torch.allclose(fd_o, g_o, atol=1e-6) and torch.allclose(fd_x, g_x, atol=1e-6)
    if case == "tie":  # one-sided derivatives differ (non-differentiable point): right 0, left dQ/dm
        right = (Q(a_o.detach() + eps, a_x.detach()) - Q(a_o.detach(), a_x.detach())) / eps
        left = (Q(a_o.detach(), a_x.detach()) - Q(a_o.detach() - eps, a_x.detach())) / eps
        assert torch.allclose(right, torch.zeros_like(right), atol=1e-12)
        assert torch.allclose(left, q_m, atol=1e-5)


def test_executed_critic_nonbinding_actor_gets_exactly_zero_q_gradient():
    lr = _exec_learner()
    buf = filled_buffer(2)
    obs = torch.as_tensor(buf.sample(64)["obs"])
    acts = lr.actions(obs).detach().requires_grad_(True)
    q = lr.critic1(lr.critic_input(obs, acts)).sum()
    g = torch.autograd.grad(q, acts)[0]
    onc_binds = acts[:, 0] < acts[:, 1]
    assert torch.all(g[onc_binds, 1] == 0) and torch.all(g[~onc_binds & (acts[:, 0] > acts[:, 1]), 0] == 0)


@pytest.mark.parametrize("combiner", ["hard_min", "hard_min_gap"])
def test_executed_critic_training_step_and_checkpoint(tmp_path, combiner):
    lr = MATD3Learner(small_spec(type="matd3", combiner=combiner, critic_input="executed", policy_delay=1), seed=6)
    buf = filled_buffer(2)
    info = lr.update(buf.sample(32), np.full(4, 0.2))
    assert np.isfinite(info["actor_loss"]) and lr.parameters_finite()
    if combiner == "hard_min_gap":
        assert info["actor_extra_loss"] > 0
    lr.save(tmp_path / "e.pt")
    lr2 = load_learner(tmp_path / "e.pt")
    assert lr2.spec.critic_input == "executed"
    o = np.zeros(JOINT_DIM)
    assert np.array_equal(lr.act(o, False), lr2.act(o, False))
