"""Sequential (toxicity-led) coordinated MATD3: composition, gradient pathways, holds, exploration, checkpoints, and the
guarantee that the pre-existing learners are bit-for-bit unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from oncorl.v2rl.buffer import ComponentReplay
from oncorl.v2rl.config import AgentSpec, experiment_from_dict, load_experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.env import JOINT_DIM, ONCOLOGY_INDEX, TOXICITY_INDEX, DosingEnv
from oncorl.v2rl.learners import SequentialMATD3Learner, build_learner, load_learner
from oncorl.v2rl.policies import AgentPolicy

GOLDEN = Path(__file__).parent / "data" / "v2rl_learner_golden.npz"
EXP = load_experiment(Path(__file__).resolve().parents[1] / "configs" / "v2rl" / "pilot.yaml")


def seq_spec(**kw) -> AgentSpec:
    base = dict(type="matd3_seq", combiner="sequential", critic_input="executed", hidden_sizes=(16, 16),
                batch_size=32, buffer_size=400, policy_delay=1)
    base.update(kw)
    return AgentSpec(**base)


def lr_seq(seed: int = 0, **kw) -> SequentialMATD3Learner:
    lr = build_learner(seq_spec(**kw), seed=seed)
    assert isinstance(lr, SequentialMATD3Learner)
    return lr


# --------------------------------------------------------------------------- pre-existing learners unchanged
def test_preexisting_learners_are_bit_for_bit_unchanged():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gold", GOLDEN.with_name("make_v2rl_learner_golden.py"))
    gold = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gold)
    ref = np.load(GOLDEN)
    threads = torch.get_num_threads()
    try:
        now = gold.golden()
    finally:
        torch.set_num_threads(threads)
    for k in ref.files:
        assert np.array_equal(ref[k], now[k]), k


# --------------------------------------------------------------------------- configuration and identity
def test_config_identity_and_validation():
    lr = lr_seq()
    assert lr.state_dict()["kind"] == "SequentialMATD3Learner"
    assert lr.adjust_mg == 20.0 and lr.k == pytest.approx(0.4)
    with pytest.raises(ValueError):
        AgentSpec(type="matd3_seq", combiner="hard_min", critic_input="executed")
    with pytest.raises(ValueError):
        AgentSpec(type="matd3_seq", combiner="sequential", critic_input="raw_and_min")
    with pytest.raises(ValueError):
        AgentSpec(type="matd3", combiner="sequential", critic_input="executed")
    with pytest.raises(ValueError):
        AgentSpec(type="matd3_seq", combiner="sequential", critic_input="executed", seq_adjust_mg=0.0)


def test_observation_specialisation_and_conditioning_input():
    lr = lr_seq()
    onc, tox = lr.actors
    assert np.array_equal(onc.index.numpy(), ONCOLOGY_INDEX) and np.array_equal(tox.index.numpy(), TOXICITY_INDEX)
    assert onc.net[0].in_features == len(ONCOLOGY_INDEX) + 1  # + the toxicity actor's proposal
    assert tox.net[0].in_features == len(TOXICITY_INDEX)
    assert lr.critic1.net[0].in_features == JOINT_DIM + 1  # executed request only


# --------------------------------------------------------------------------- composition
@pytest.mark.parametrize("a_o,a_x,expected", [
    (0.0, 0.0, 50.0),        # D_tox 50, no adjustment
    (0.5, 0.0, 60.0),        # oncology raises by 10
    (-1.0, 0.2, 40.0),       # D_tox 60, oncology lowers by the full 20
    (1.0, 0.9, 100.0),       # 95 + 20 -> clipped at 100
    (-1.0, -0.9, 0.0),       # 5 - 20 -> clipped at 0
    (0.25, -1.0, 5.0),       # D_tox 0 + 5
])
def test_composition_values(a_o, a_x, expected):
    lr = lr_seq()
    a = np.array([a_o, a_x], np.float32)
    assert lr.to_dose(a)[0] == pytest.approx(expected, abs=1e-5)
    m = lr.executed(torch.tensor([[a_o, a_x]]))
    assert float(50 * (m + 1)) == pytest.approx(expected, abs=1e-4)
    c = lr.composition(a)
    assert c["d_req"] == pytest.approx(expected, abs=1e-5) and c["d_tox"] == pytest.approx(50 * (a_x + 1), abs=1e-5)
    assert c["d_adj"] == pytest.approx(20 * a_o, abs=1e-5)


def test_composition_gradients_interior_and_clipped():
    lr = lr_seq()
    acts = torch.tensor([[0.3, 0.1], [1.0, 0.9], [-1.0, -0.9]], requires_grad=True)
    lr.executed(acts).sum().backward()
    g = acts.grad.numpy()
    assert g[0] == pytest.approx([0.4, 1.0])           # interior: both actors move the request
    assert g[1] == pytest.approx([0.0, 0.0])           # clipped at 100 mg/m^2: no gradient (genuinely flat)
    assert g[2] == pytest.approx([0.0, 0.0])           # clipped at 0: no gradient


# --------------------------------------------------------------------------- gradient pathways
def _objective(lr, obs):
    return -lr.critic1(lr.critic_input(obs, lr.actions(obs))).mean()


def test_toxicity_actor_gets_direct_and_conditional_gradient():
    torch.manual_seed(0)
    lr = lr_seq(seed=1)
    obs = torch.randn(64, JOINT_DIM)
    # full gradient (conditioning input attached)
    lr.actor_opt.zero_grad(set_to_none=True)
    _objective(lr, obs).backward()
    g_full = torch.cat([p.grad.flatten() for p in lr.actors[1].parameters()])
    # the same objective with the conditioning input detached: direct path only
    lr.actor_opt.zero_grad(set_to_none=True)
    a_x = lr.actors[1](obs)
    a_o = lr.actors[0](obs, 0.5 * (a_x.detach() + 1.0))
    (-lr.critic1(lr.critic_input(obs, torch.cat([a_o, a_x], -1))).mean()).backward()
    g_direct = torch.cat([p.grad.flatten() for p in lr.actors[1].parameters()])
    assert not torch.allclose(g_full, g_direct)  # the conditional path contributes
    # finite-difference check of the full gradient along a random parameter direction of the toxicity actor
    params = list(lr.actors[1].parameters())
    d = [torch.randn_like(p) for p in params]
    eps = 1e-3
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
    chunks = torch.split(g_full, [p.numel() for p in params])
    an = float(sum((gp.reshape(p.shape) * v).sum() for p, gp, v in zip(params, chunks, d)))
    assert fd == pytest.approx(an, rel=2e-2, abs=1e-5)


def test_gradient_terms_match_autograd():
    lr = lr_seq(seed=2)
    obs = torch.randn(32, JOINT_DIM)
    t = lr.gradient_terms(obs)
    # autograd of Q(o, m(a_O(a_X), a_X)) w.r.t. a_X and a_O at the current actions
    a_x = lr.actors[1](obs).detach().requires_grad_(True)
    a_o = lr.actors[0](obs, 0.5 * (a_x + 1.0))
    q = lr.critic1(lr.critic_input(obs, torch.cat([a_o, a_x], -1)))
    (g_x,) = torch.autograd.grad(q.sum(), (a_x,), retain_graph=True)
    a_o2 = a_o.detach().requires_grad_(True)
    q2 = lr.critic1(lr.critic_input(obs, torch.cat([a_o2, a_x.detach()], -1)))
    (g_o,) = torch.autograd.grad(q2.sum(), (a_o2,))
    assert torch.allclose(t["g_x"], g_x[:, 0], atol=1e-5)
    assert torch.allclose(t["g_o"], g_o[:, 0], atol=1e-5)


def test_no_actor_gradient_when_every_request_is_clipped():
    lr = lr_seq(seed=3)
    with torch.no_grad():  # push the toxicity actor's output to its upper bound for every input
        lr.actors[1].net[-1].bias.fill_(50.0)
        lr.actors[0].net[-1].bias.fill_(50.0)  # and the oncology adjustment to +20
    obs = torch.randn(16, JOINT_DIM)
    lr.actor_opt.zero_grad(set_to_none=True)
    _objective(lr, obs).backward()
    g = torch.cat([p.grad.flatten() for a in lr.actors for p in a.parameters() if p.grad is not None])
    assert float(g.abs().max()) == 0.0


def test_actor_step_changes_both_actors_and_is_deterministic():
    def run():
        lr = lr_seq(seed=4)
        buf = ComponentReplay(JOINT_DIM, 2, 400, 1)
        r = np.random.default_rng(2)
        for _ in range(100):
            buf.add(r.normal(size=JOINT_DIM), r.uniform(-1, 1, 2), r.normal(0, 0.1), r.uniform(0, 1), 1.0,
                    r.random() < 0.1, int(r.integers(4)), r.normal(size=JOINT_DIM))
        before = [torch.cat([p.detach().flatten().clone() for p in a.parameters()]) for a in lr.actors]
        infos = [lr.update(buf.sample(32), np.full(4, 0.1)) for _ in range(4)]
        after = [torch.cat([p.detach().flatten() for p in a.parameters()]) for a in lr.actors]
        return before, after, infos

    b1, a1, i1 = run()
    b2, a2, i2 = run()
    assert all(not torch.equal(b, a) for b, a in zip(b1, a1))  # both actors were updated
    assert all(torch.equal(x, y) for x, y in zip(a1, a2))      # deterministic
    for k in ("dq_dm", "dq_da_oncology", "dq_da_toxicity", "onc_response_mg_per_mg", "frac_clip_high",
              "frac_onc_increase", "actor_grad_norm_oncology", "actor_grad_norm_toxicity"):
        assert k in i1[-1] and np.isfinite(i1[-1][k])


# --------------------------------------------------------------------------- acting, exploration, target smoothing
def test_oncology_actor_conditions_on_the_actual_noisy_proposal():
    lr = lr_seq(seed=5, exploration_noise=0.3)
    seen = []
    h = lr.actors[0].register_forward_hook(lambda m, inp, out: seen.append(inp[1].detach().clone()))
    o = np.random.default_rng(0).normal(size=JOINT_DIM).astype(np.float32)
    a = lr.act(o, explore=True)
    h.remove()
    assert len(seen) == 1 and float(seen[0]) == pytest.approx(0.5 * (float(a[1]) + 1.0), abs=1e-6)
    greedy = lr.act(o, explore=False)
    with torch.no_grad():
        ref = lr.actions(torch.as_tensor(o).reshape(1, -1)).numpy()[0]
    assert np.allclose(greedy, ref, atol=1e-6)


def test_target_smoothing_is_sequential_and_bounded():
    lr = lr_seq(seed=6, policy_noise=0.5, noise_clip=0.5)
    seen = []
    h = lr.actors_t[0].register_forward_hook(lambda m, inp, out: seen.append(inp[1].detach().clone()))
    with torch.no_grad():
        na = lr._smoothed_target_actions(torch.randn(50, JOINT_DIM))
    h.remove()
    assert na.shape == (50, 2) and float(na.abs().max()) <= 1.0
    assert torch.allclose(seen[0][:, 0], 0.5 * (na[:, 1] + 1.0))  # the target oncology actor saw the smoothed a_X'


# --------------------------------------------------------------------------- environment and mandatory holds
def _env_at_first_visit():
    k = train_keys(EXP, 0, 1, "clean")[0]
    env = DosingEnv(EXP.env, EXP.reward)
    env.reset(k.draw, k.anc_set, k.noise(EXP.noise.master_seed))
    return env


def test_policy_sends_the_composed_request_and_holds_apply_afterwards():
    lr = lr_seq(seed=7)
    env = _env_at_first_visit()
    dose, cap, _ = AgentPolicy(lr, "seq").act(env)
    a = lr.act(env.observation(), explore=False)
    assert cap is None and dose == pytest.approx(float(lr.to_dose(a)[0]))
    # mandatory ANC hold: measured visit ANC below 1.5 -> no dose whatever the request
    env.course.draws[-1].value = 1.0
    _, _, _, info = env.step(dose, cap)
    assert info["request"] == pytest.approx(dose) and info["dose"] == 0.0
    assert info["hold_reason"] == "anc_below_threshold"
    # request below the minimum administered dose -> hold
    env = _env_at_first_visit()
    _, _, _, info = env.step(3.0, None)
    assert info["dose"] == 0.0 and info["hold_reason"] == "below_min_dose"


def test_checkpoint_round_trip(tmp_path):
    lr = lr_seq(seed=8)
    lr.save(tmp_path / "s.pt")
    lr2 = load_learner(tmp_path / "s.pt")
    assert isinstance(lr2, SequentialMATD3Learner) and lr2.adjust_mg == 20.0
    o = np.random.default_rng(1).normal(size=JOINT_DIM).astype(np.float32)
    assert np.array_equal(lr.act(o, explore=False), lr2.act(o, explore=False))


@pytest.mark.slow
def test_sequential_training_smoke(tmp_path):
    from oncorl.v2rl.train import train

    exp = experiment_from_dict({
        "name": "tiny", "output_dir": str(tmp_path), "env": {"anc_sets": ["hansson_2010", "ozawa_2007"]},
        "reward": {"dual_every_episodes": 2},
        "agent": {"type": "matd3_seq", "combiner": "sequential", "critic_input": "executed",
                  "hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500},
        "train": {"episodes": 5, "warmup_episodes": 2, "updates_per_step": 1, "eval_every_episodes": 3,
                  "checkpoint_every_episodes": 3, "selection_patients": 1}})
    train(exp, seed=0, run_dir=tmp_path / "run", log=lambda *_: None)
    lr = load_learner(tmp_path / "run" / "best.pt")
    assert isinstance(lr, SequentialMATD3Learner)
    z = np.load(tmp_path / "run" / "last_buffer.npz")
    assert z["actions"].shape[1] == 2 and np.isfinite(z["obs"][: int(z["size"])]).all()
