"""Headroom-scaled (clamp-free) composition for sequential MATD3 (agent.type = matd3_seq_bounded).

Covers: equality with the original composition away from the bounds; physical bounds by construction; strict
monotonicity (no zero-gradient plateau); analytic vs autograd vs finite-difference derivatives at interior and
near-boundary points; float32 behaviour at saturating pre-activations; recovery from a saturated maximum-dose state
(where the original composition is frozen); unchanged hold semantics; checkpoints and a training smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl.config import AgentSpec, experiment_from_dict, load_experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.env import JOINT_DIM, ONCOLOGY_INDEX, TOXICITY_INDEX, DosingEnv
from oncorl.v2rl.learners import SequentialBoundedMATD3Learner, SequentialMATD3Learner, build_learner, load_learner
from oncorl.v2rl.policies import AgentPolicy
from oncorl.v2rl.train import train

EXP = load_experiment(Path(__file__).resolve().parents[1] / "configs" / "v2rl" / "pilot.yaml")


def spec(kind="matd3_seq_bounded", **kw):
    comb = {"matd3_seq_bounded": "sequential_bounded", "matd3_seq": "sequential"}[kind]
    return AgentSpec(**{"type": kind, "combiner": comb, "critic_input": "executed", "hidden_sizes": (16, 16),
                        "batch_size": 32, "policy_delay": 1, **kw})


def bounded(seed=0, **kw) -> SequentialBoundedMATD3Learner:
    lr = build_learner(spec(**kw), seed=seed)
    assert isinstance(lr, SequentialBoundedMATD3Learner)
    return lr


def dose_of(lr, a_o, a_x):
    return float(50 * (lr.executed(torch.tensor([[a_o, a_x]], dtype=torch.float64)) + 1))


# --------------------------------------------------------------------------- composition
def test_identical_to_original_composition_away_from_bounds():
    new, old = bounded(), build_learner(spec("matd3_seq"), seed=0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        a_x = rng.uniform(-0.6, 0.6)  # D_tox in [20, 80] mg/m^2
        a_o = rng.uniform(-1, 1)
        acts = torch.tensor([[a_o, a_x]], dtype=torch.float64)
        assert torch.allclose(new.executed(acts), old.executed(acts), atol=1e-12)
        assert new.to_dose(np.array([a_o, a_x]))[0] == pytest.approx(old.to_dose(np.array([a_o, a_x]))[0], abs=1e-9)


def test_physical_bounds_hold_by_construction():
    lr = bounded()
    edge = [-1.0, -1 + 1e-7, -0.999, -0.6, -0.3, 0.0, 0.3, 0.6, 0.999, 1 - 1e-7, 1.0]
    grid = torch.tensor([[o, x] for o in edge for x in edge], dtype=torch.float64)
    m = lr.executed(grid)
    assert float(m.min()) >= -1.0 - 1e-15 and float(m.max()) <= 1.0 + 1e-15  # no clamp anywhere in executed()
    d = 50 * (m + 1)
    d_tox = 50 * (grid[:, 1:2] + 1)
    assert float((d - d_tox).abs().max()) <= 20.0 + 1e-9  # |adjustment| <= R
    rng = np.random.default_rng(1)
    a = rng.uniform(-1, 1, size=(10000, 2))
    m = lr.executed(torch.as_tensor(a))
    assert float(m.min()) >= -1 and float(m.max()) <= 1
    raw = lr.to_dose(a)  # the execution guard never has to act
    assert np.allclose(raw, 50 * (m.numpy()[:, 0] + 1), atol=1e-9)


def test_strictly_increasing_in_both_actors_no_plateau():
    new, old = bounded(), build_learner(spec("matd3_seq"), seed=0)
    pts = np.linspace(-0.999, 0.999, 41)
    acts = torch.tensor([[o, x] for o in pts for x in pts], dtype=torch.float64, requires_grad=True)
    new.executed(acts).sum().backward()
    g = acts.grad.clone()
    assert float(g[:, 0].min()) > 0 and float(g[:, 1].min()) > 0  # dm/da_O > 0 and dm/da_X > 0 everywhere
    acts.grad = None
    old.executed(acts).sum().backward()
    plateau = (acts.grad.abs().sum(1) == 0).double().mean()
    assert float(plateau) > 0.1  # the original composition has a zero-gradient plateau of positive measure


@pytest.mark.parametrize("d_tox,a_o", [(50.0, 0.5), (50.0, -0.5), (79.0, 0.7), (81.0, 0.7), (95.0, 0.5), (95.0, -0.5),
                                       (99.9, 0.3), (1.0, -0.3), (19.0, -0.8), (21.0, -0.8), (60.0, 1e-6),
                                       (60.0, -1e-6), (90.0, 0.999), (10.0, -0.999)])
def test_analytic_autograd_and_finite_difference_derivatives(d_tox, a_o):
    lr = bounded()
    k = 0.4
    a_x = d_tox / 50 - 1
    acts = torch.tensor([[a_o, a_x]], dtype=torch.float64, requires_grad=True)
    lr.executed(acts).sum().backward()
    g_o, g_x = (float(v) for v in acts.grad[0])
    # analytic
    r_up, r_down = min(k, 1 - a_x), min(k, 1 + a_x)
    exp_o = r_up if a_o >= 0 else r_down
    if a_o >= 0:
        exp_x = 1 - a_o if (1 - a_x) < k else 1.0
    else:
        exp_x = 1 + a_o if (1 + a_x) < k else 1.0
    assert g_o == pytest.approx(exp_o, abs=1e-12) and g_x == pytest.approx(exp_x, abs=1e-12)
    # finite differences (one-sided at the a_O = 0 kink, in the direction of the branch)
    h = 1e-7

    def m(o, x):
        return float(lr.executed(torch.tensor([[o, x]], dtype=torch.float64)))

    fd_o = (m(a_o + h, a_x) - m(a_o, a_x)) / h if a_o >= 0 else (m(a_o, a_x) - m(a_o - h, a_x)) / h
    fd_x = (m(a_o, a_x + h) - m(a_o, a_x - h)) / (2 * h)
    assert fd_o == pytest.approx(exp_o, rel=1e-5, abs=1e-7) and fd_x == pytest.approx(exp_x, rel=1e-5, abs=1e-7)
    assert g_o > 0 and g_x > 0


def test_kink_at_zero_adjustment_is_continuous():
    lr = bounded()
    for a_x in (-0.95, -0.7, 0.0, 0.7, 0.95):
        left, mid, right = dose_of(lr, -1e-9, a_x), dose_of(lr, 0.0, a_x), dose_of(lr, 1e-9, a_x)
        assert left == pytest.approx(mid, abs=1e-6) and right == pytest.approx(mid, abs=1e-6)


def test_float32_near_boundary_gradients_through_tanh():
    """Through a float32 tanh actor output, the request's derivative w.r.t. the toxicity pre-activation stays positive
    until tanh itself rounds to 1 (|u| > ~9): the composition adds no further zero-gradient region."""
    lr = build_learner(spec(), seed=0)
    for u in (0.0, 2.0, 4.0, 6.0, 8.0):
        ux = torch.tensor([[u]], dtype=torch.float32, requires_grad=True)
        a_x = torch.tanh(ux)
        a_o = torch.tensor([[0.5]], dtype=torch.float32)
        m = lr.executed(torch.cat([a_o, a_x], -1))
        (g,) = torch.autograd.grad(m.sum(), (ux,))
        assert float(g) > 0, u
    ux = torch.tensor([[9.5]], dtype=torch.float32, requires_grad=True)
    m = lr.executed(torch.cat([torch.tensor([[0.5]]), torch.tanh(ux)], -1))
    (g,) = torch.autograd.grad(m.sum(), (ux,))
    assert float(g) == 0.0  # float32 tanh saturation: documented residual risk, monitored in training


# --------------------------------------------------------------------------- recovery from a saturated state
class _PreferLowDose(torch.nn.Module):
    """Stand-in critic Q(o, m) = -m: always prefers a lower request."""

    def forward(self, x):
        return -x[:, -1:]


@pytest.mark.parametrize("kind", ["matd3_seq_bounded", "matd3_seq"])
def test_recovery_from_saturated_maximum_dose(kind):
    lr = build_learner(spec(kind, actor_lr=1e-3), seed=0)
    with torch.no_grad():  # push both actors to high outputs: D_tox ~ 95 mg/m^2, a_O ~ +0.9
        lr.actors[1].net[-1].bias.fill_(1.8)
        lr.actors[0].net[-1].bias.fill_(1.5)
    lr.critic1 = _PreferLowDose()
    obs = torch.randn(256, JOINT_DIM)
    start = float(50 * (lr.executed(lr.actions(obs)) + 1).mean())
    for _ in range(200):
        lr._actor_step(obs)
    end = float(50 * (lr.executed(lr.actions(obs)) + 1).mean())
    if kind == "matd3_seq_bounded":
        assert end < start - 10.0  # the dose comes down when the critic asks for it
    else:
        assert start == pytest.approx(100.0) and end == pytest.approx(100.0)  # clamp plateau: frozen at maximum


# --------------------------------------------------------------------------- holds and integration
def _env():
    k = train_keys(EXP, 0, 1, "clean")[0]
    env = DosingEnv(EXP.env, EXP.reward)
    env.reset(k.draw, k.anc_set, k.noise(EXP.noise.master_seed))
    return env


def test_hold_semantics_unchanged():
    lr = bounded(seed=3)
    env = _env()
    dose, cap, _ = AgentPolicy(lr, "b").act(env)
    assert cap is None and 0.0 <= dose <= 100.0
    env.course.draws[-1].value = 1.0  # measured visit ANC below 1.5: mandatory hold, whatever the request
    _, _, _, info = env.step(dose, cap)
    assert info["dose"] == 0.0 and info["hold_reason"] == "anc_below_threshold"
    env = _env()
    _, _, _, info = env.step(3.0, None)  # request below the minimum administered dose: voluntary hold (unchanged)
    assert info["dose"] == 0.0 and info["hold_reason"] == "below_min_dose"
    # the oncology adjustment can still turn a small positive toxicity proposal into a requested hold (reported)
    assert dose_of(lr, -0.9, 10 / 50 - 1) < 5.0


def test_identity_validation_and_checkpoint(tmp_path):
    lr = bounded(seed=5)
    onc, tox = lr.actors
    assert np.array_equal(onc.index.numpy(), ONCOLOGY_INDEX) and np.array_equal(tox.index.numpy(), TOXICITY_INDEX)
    assert onc.net[0].in_features == len(ONCOLOGY_INDEX) + 1 and lr.critic1.net[0].in_features == JOINT_DIM + 1
    assert lr.state_dict()["kind"] == "SequentialBoundedMATD3Learner"
    with pytest.raises(ValueError):
        AgentSpec(type="matd3_seq_bounded", combiner="sequential", critic_input="executed")
    lr.save(tmp_path / "b.pt")
    lr2 = load_learner(tmp_path / "b.pt")
    assert isinstance(lr2, SequentialBoundedMATD3Learner) and not isinstance(lr2, type(None))
    o = np.random.default_rng(0).normal(size=JOINT_DIM).astype(np.float32)
    assert np.array_equal(lr.act(o, explore=False), lr2.act(o, explore=False))
    assert type(build_learner(spec("matd3_seq"), seed=0)) is SequentialMATD3Learner  # original class untouched


@pytest.mark.slow
def test_bounded_training_smoke_and_resume(tmp_path):
    exp = experiment_from_dict({
        "name": "tiny", "output_dir": str(tmp_path), "env": {"anc_sets": ["hansson_2010", "ozawa_2007"]},
        "noise": {"level": "medium"}, "reward": {"dual_every_episodes": 2},
        "agent": {"type": "matd3_seq_bounded", "combiner": "sequential_bounded", "critic_input": "executed",
                  "hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500},
        "train": {"episodes": 6, "warmup_episodes": 2, "updates_per_step": 1, "eval_every_episodes": 3,
                  "checkpoint_every_episodes": 3, "selection_patients": 1}})
    train(exp, seed=1, run_dir=tmp_path / "full", log=lambda *_: None)
    train(exp, seed=1, run_dir=tmp_path / "split", log=lambda *_: None, stop_after_episodes=3)
    train(exp, seed=1, run_dir=tmp_path / "split", resume=True, log=lambda *_: None)
    a, b = load_learner(tmp_path / "full" / "last.pt"), load_learner(tmp_path / "split" / "last.pt")
    for pa, pb in zip(a.actors.parameters(), b.actors.parameters()):
        assert torch.equal(pa, pb)
    u = pd.read_csv(tmp_path / "full" / "updates.csv")
    for col in ("frac_request_ge99", "frac_zero_grad_toxicity", "preact_abs_max_toxicity", "q_policy_std",
                "frac_onc_induced_hold", "min_dm_dx"):
        assert col in u and np.isfinite(u[col]).all()
