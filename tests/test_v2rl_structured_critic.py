"""Correctness of the structured dose-effect critic (scripts/v2rl_structured_critic.py). Research only."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v2rl_offline_critic as oc  # noqa: E402
import v2rl_structured_critic as sc  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

# gitignored checkpoints and replay buffers these tests read (listed in ARTIFACTS.sha256)
C1_ARTIFACTS = (oc.POLICIES["C1"] + "/seed_0/best.pt", oc.POLICIES["C1"] + "/seed_0/last_buffer.npz")
A1_ARTIFACTS = (oc.POLICIES["A1"] + "/seed_0/best.pt", oc.POLICIES["A1"] + "/seed_0/last_buffer.npz")


def _critic(run=oc.POLICIES["C1"] + "/seed_0", seed=0):
    lr = load_learner(ROOT / run / "best.pt")
    z = np.load(ROOT / run / "last_buffer.npz")
    ob = z["obs"][:int(z["size"])]
    q1, q2 = sc.make_structured(lr, ob.mean(0), ob.std(0) + 1e-6)
    torch.manual_seed(seed)
    for q in (q1, q2):  # non-trivial head so every identity is tested away from the zero initialisation
        torch.nn.init.normal_(q.head.lin.weight, std=0.3)
        torch.nn.init.normal_(q.head.lin.bias, std=0.3)
    return lr, q1, q2, torch.as_tensor(ob[:64], dtype=torch.float32)


def test_reference_dose_is_observation_derived_and_feasible():
    obs = torch.zeros(3, 27)
    obs[0, sc.I_HAS], obs[0, sc.I_LAST] = 1.0, 0.6  # last administered dose 60 mg/m2
    obs[1, sc.I_HAS], obs[1, sc.I_LAST] = 1.0, 1.0  # 100 mg/m2
    ar = sc.ref_action(obs)[:, 0]
    assert torch.allclose(ar, torch.tensor([0.2, 1.0, 0.5]))  # row 2: never dosed -> 75 mg/m2
    assert bool(((ar >= -1) & (ar <= 1)).all())


@pytest.mark.requires_artifacts(*C1_ARTIFACTS)
def test_decomposition_value_at_reference_and_differences_from_head_only():
    lr, q1, _, o = _critic()
    ar = sc.ref_action(o)
    v = q1.base(torch.cat([o, ar], -1))
    assert torch.allclose(q1(torch.cat([o, ar], -1)), v, atol=1e-6)  # Q(s, a_ref) = V(s)
    a, b = torch.full_like(ar, -0.3), torch.full_like(ar, 0.7)
    dq = q1(torch.cat([o, b], -1)) - q1(torch.cat([o, a], -1))
    dg = q1.head(o, b) - q1.head(o, a)
    assert torch.allclose(dq, dg, atol=1e-6)  # V cancels exactly within a state
    # the head is zero-initialised: the fresh critic is flat in the dose and equals the original critic at a_ref
    z = np.load(ROOT / oc.POLICIES["C1"] / "seed_0/last_buffer.npz")
    q0, _ = sc.make_structured(lr, z["obs"].mean(0), z["obs"].std(0) + 1e-6)
    assert torch.allclose(q0(torch.cat([o, a], -1)), lr.critic1(torch.cat([o, ar], -1)), atol=1e-6)


@pytest.mark.requires_artifacts(*C1_ARTIFACTS)
def test_action_gradient_is_analytic_and_independent_of_the_value_network():
    _, q1, _, o = _critic()
    a = torch.linspace(-0.9, 0.9, len(o))[:, None].requires_grad_(True)
    (g,) = torch.autograd.grad(q1(torch.cat([o, a], -1)).sum(), a)
    u, v = q1.head.coef(o)
    assert torch.allclose(g, u + 2 * v * a.detach(), atol=1e-5)  # dQ/da = u(s) + 2 v(s) a
    h = 1e-3
    fd = (q1(torch.cat([o, a.detach() + h], -1)) - q1(torch.cat([o, a.detach() - h], -1))) / (2 * h)
    assert torch.allclose(g, fd, atol=1e-3)
    with torch.no_grad():  # perturbing the value network changes levels but never the action gradient
        for p in q1.base.parameters():
            p.add_(0.1 * torch.randn_like(p))
    (g2,) = torch.autograd.grad(q1(torch.cat([o, a], -1)).sum(), a)
    assert torch.allclose(g, g2, atol=1e-6)


@pytest.mark.requires_artifacts(*C1_ARTIFACTS)
def test_gradient_flow_to_both_parts_and_no_imposed_sign():
    _, q1, _, o = _critic()
    a = torch.full((len(o), 1), 0.4)
    q1.zero_grad()
    q1(torch.cat([o, a], -1)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in q1.parameters())
    assert float(q1.head.lin.weight.grad.abs().sum()) > 0 and any(float(p.grad.abs().sum()) > 0
                                                                   for p in q1.base.parameters())
    with torch.no_grad():  # the head can express both "more is better" and "less is better"
        q1.head.lin.weight.zero_()
        q1.head.lin.bias.copy_(torch.tensor([+0.2, 0.0]))
        up = q1(torch.cat([o, a + 0.1], -1)) - q1(torch.cat([o, a], -1))
        q1.head.lin.bias.copy_(torch.tensor([-0.2, 0.0]))
        dn = q1(torch.cat([o, a + 0.1], -1)) - q1(torch.cat([o, a], -1))
    assert bool((up > 0).all()) and bool((dn < 0).all())


@pytest.mark.requires_artifacts(*A1_ARTIFACTS)
def test_inputs_are_the_policy_observation_layout_only():
    lr, q1, _, _ = _critic(oc.POLICIES["A1"] + "/seed_0")
    assert lr.layout.features[sc.I_LAST] == "last_dose_frac" and lr.layout.features[sc.I_HAS] == "has_dosed"
    assert q1.head.mu.numel() == lr.obs_dim == len(lr.layout.features) == 27
    assert not any(f.startswith(("z_", "true_", "hidden")) for f in lr.layout.features)
