"""Gradient-correctness audit of every learner's REAL update path (2026-11-15 engineering hardening).

For each learner type the gradient produced inside ``_actor_step`` (the code that trains the actors) is captured and
compared with (i) autograd of an independent re-derivation of the actor objective J = -mean Q1(o, a(o)) and (ii) a
central finite difference of J along random parameter directions, in float64. It also checks the isolation
properties the TD3 update relies on: critic losses never touch actor parameters, the actor step never touches the
critics, and target networks change only by the Polyak average."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from oncorl.v2rl.buffer import ComponentReplay
from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.env import JOINT_DIM
from oncorl.v2rl.learners import build_learner

SPECS = {
    "td3": dict(type="td3"),
    "matd3_hard_min_raw": dict(type="matd3", combiner="hard_min", critic_input="raw_and_min"),
    "matd3_hard_min_exec": dict(type="matd3", combiner="hard_min", critic_input="executed"),
    "matd3_softmin_st": dict(type="matd3", combiner="softmin_st"),
    "matd3_seq": dict(type="matd3_seq", combiner="sequential", critic_input="executed"),
}


SURROGATE = {"matd3_softmin_st"}  # learners whose actor gradient is, by design, a surrogate


def _learner(kind: str, seed: int = 0, dtype=torch.float64, **kw):
    args = {"hidden_sizes": (16, 16), "batch_size": 32, "policy_delay": 1, "grad_clip": 1e9, **SPECS[kind], **kw}
    lr = build_learner(AgentSpec(**args), seed=seed)
    for m in (lr.actors, lr.critic1, lr.critic2, lr.actors_t, lr.critic1_t, lr.critic2_t):
        m.to(dtype)
    return lr


def _objective(lr, obs):
    """Independent re-derivation of each learner's actor objective."""
    acts = lr.actions(obs)
    x = lr.critic_input(obs, acts, combine=lr.actor_combine) if hasattr(lr, "actor_combine") else \
        lr.critic_input(obs, acts)
    return -lr.critic1(x).mean() + lr.actor_extra_loss(acts)


def _captured_step_grads(lr, obs):
    """Run the real _actor_step with a zero learning rate and return the gradients it computed."""
    for g in lr.actor_opt.param_groups:
        g["lr"] = 0.0
    lr._actor_step(obs)
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in lr.actors.parameters()]


@pytest.mark.parametrize("kind", list(SPECS))
def test_real_actor_step_gradient_matches_autograd_and_finite_differences(kind):
    torch.manual_seed(0)
    lr = _learner(kind)
    obs = torch.randn(64, JOINT_DIM, dtype=torch.float64)
    real = _captured_step_grads(lr, obs)
    lr.actor_opt.zero_grad(set_to_none=True)
    params = list(lr.actors.parameters())
    ref = torch.autograd.grad(_objective(lr, obs), params, allow_unused=True)
    ref = [r if r is not None else torch.zeros_like(p) for r, p in zip(ref, params)]
    for g, r in zip(real, ref):
        assert torch.allclose(g, r, rtol=1e-9, atol=1e-12)
    rng = np.random.default_rng(1)
    for _ in range(3):  # finite differences along random directions
        d = [torch.as_tensor(rng.normal(size=p.shape), dtype=torch.float64) for p in params]
        eps = 1e-6
        with torch.no_grad():
            for p, v in zip(params, d):
                p.add_(eps * v)
            up = float(_objective(lr, obs))
            for p, v in zip(params, d):
                p.sub_(2 * eps * v)
            dn = float(_objective(lr, obs))
            for p, v in zip(params, d):
                p.add_(eps * v)
        fd = (up - dn) / (2 * eps)
        an = float(sum((r * v).sum() for r, v in zip(ref, d)))
        if kind in SURROGATE:
            # straight-through soft-min: the actor is trained on a declared surrogate gradient that is NOT the
            # derivative of the objective (forward = hard-min, backward = soft-min weights). Audit finding, by design.
            assert abs(fd - an) > 1e-6 * max(1.0, abs(fd)), (kind, fd, an)
        else:
            # hard-min / clamp kinks make FD inexact only exactly at a kink (probability ~0 for random states)
            assert fd == pytest.approx(an, rel=1e-4, abs=1e-8), (kind, fd, an)


def _batch(lr, n=64, seed=0):
    rng = np.random.default_rng(seed)
    buf = ComponentReplay(JOINT_DIM, lr.n_actions, 400, seed)
    for _ in range(200):
        buf.add(rng.normal(size=JOINT_DIM), rng.uniform(-1, 1, lr.n_actions), rng.normal(0, .1), rng.uniform(0, 1),
                1.0, rng.random() < 0.1, int(rng.integers(4)), rng.normal(size=JOINT_DIM))
    b = buf.sample(n)
    return {k: (v.astype(np.float64) if v.dtype == np.float32 else v) for k, v in b.items()}


@pytest.mark.parametrize("kind", list(SPECS))
def test_update_isolation_and_polyak_targets(kind):
    lr = _learner(kind, policy_delay=2)
    lam = np.full(4, 0.1)
    snap = lambda m: [p.detach().clone() for p in m.parameters()]  # noqa: E731
    # update 1: critics only (policy_delay = 2) -> actors and all targets unchanged
    a0, ta0, tc0 = snap(lr.actors), snap(lr.actors_t), snap(lr.critic1_t)
    c20 = snap(lr.critic2)
    lr.update(_batch(lr, seed=1), lam)
    assert all(torch.equal(x, y) for x, y in zip(a0, snap(lr.actors)))
    assert all(torch.equal(x, y) for x, y in zip(ta0, snap(lr.actors_t)))
    assert all(torch.equal(x, y) for x, y in zip(tc0, snap(lr.critic1_t)))
    assert not all(torch.equal(x, y) for x, y in zip(c20, snap(lr.critic2)))  # critic 2 did learn
    assert all(p.grad is None for p in lr.actors.parameters())  # critic losses never reach the actors
    # update 2: critic + actor step -> targets move by the Polyak average of the NEW online weights, exactly
    c1_before_actor = None
    ta_old, tc1_old = snap(lr.actors_t), snap(lr.critic1_t)
    orig_actor_step = lr._actor_step

    def spy(obs):
        nonlocal c1_before_actor
        c1_before_actor = snap(lr.critic1)
        out = orig_actor_step(obs)
        assert all(torch.equal(x, y) for x, y in zip(c1_before_actor, snap(lr.critic1)))  # actor step: critic fixed
        return out

    lr._actor_step = spy
    lr.update(_batch(lr, seed=2), lam)
    tau = lr.spec.tau
    for old, new_t, online in zip(ta_old, snap(lr.actors_t), snap(lr.actors)):
        assert torch.allclose(new_t, (1 - tau) * old + tau * online, rtol=0, atol=1e-12)
    for old, new_t, online in zip(tc1_old, snap(lr.critic1_t), snap(lr.critic1)):
        assert torch.allclose(new_t, (1 - tau) * old + tau * online, rtol=0, atol=1e-12)
    for m in (lr.actors_t, lr.critic1_t, lr.critic2_t):
        assert all(not p.requires_grad for p in m.parameters())


def test_float32_tanh_saturation_threshold_is_documented():
    """In float32, tanh(u) rounds to exactly +-1 for |u| >~ 9.01, so its autograd derivative 1 - tanh(u)^2 is exactly
    0 there. Any tanh-bounded actor therefore has a numerically exact zero-gradient region for large pre-activations
    (this is why saturation is monitored rather than assumed away)."""
    u = torch.tensor([8.0, 8.5, 9.0, 9.1, 10.0], dtype=torch.float32, requires_grad=True)
    torch.tanh(u).sum().backward()
    g = u.grad.numpy()
    assert g[0] > 0 and g[1] > 0
    assert g[3] == 0.0 and g[4] == 0.0


def test_target_computation_uses_only_target_networks():
    lr = _learner("matd3_seq")
    b = _batch(lr, seed=3)
    online = copy.deepcopy([lr.actors, lr.critic1, lr.critic2])
    with torch.no_grad():  # scramble the ONLINE actor: the target y must not change
        for p in lr.actors.parameters():
            p.add_(torch.randn_like(p))
    na1 = lr._smoothed_target_actions(torch.as_tensor(b["next_obs"]))
    lr.actors = online[0]
    lr.torch_gen.manual_seed(123)
    na2 = lr._smoothed_target_actions(torch.as_tensor(b["next_obs"]))
    lr.torch_gen.manual_seed(123)
    assert na1.shape == na2.shape
    with torch.no_grad():
        for p in lr.actors.parameters():
            p.add_(torch.randn_like(p))
    lr.torch_gen.manual_seed(123)
    na3 = lr._smoothed_target_actions(torch.as_tensor(b["next_obs"]))
    assert torch.equal(na2, na3)  # target actions depend only on the target actors (and the generator)
