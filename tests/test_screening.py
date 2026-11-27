"""Correctness, isolation and leakage gates of the architecture screening (docs/screening_specification.md §8).

Research only; simulated patients. Analytical unit tests (squashed-Gaussian density, soft targets, temperature, DDPG
targets, PPO likelihoods, GAE, clipping), gradient-flow and specialist-isolation tests, a controlled one-step problem
with a known lexicographic optimum that every learner must solve, checkpoint/resume, cross-sandbox contamination,
evaluation purity, concurrency, cohort isolation, the S0/S6 regression gates and the launcher.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import oncorl.v2rl.contrib.screening  # noqa: F401  (registers the agents)
from oncorl.v2rl.agents import describe_agent, list_agents
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.replay import Replay
from oncorl.v2rl.contrib.lexmarl.config import load_config as lexmarl_config
from oncorl.v2rl.contrib.lexmarl.train import train as lexmarl_train
from oncorl.v2rl.contrib.screening import coordination, learners
from oncorl.v2rl.contrib.screening.common import gae, squashed_log_prob, tanh_log_det
from oncorl.v2rl.contrib.screening.config import ScreenConfig, ScreenConfigError, load_config
from oncorl.v2rl.contrib.screening.evaluate import run_task
from oncorl.v2rl.contrib.screening.launcher import Job, Launcher
from oncorl.v2rl.contrib.screening.policy import ScreeningPolicy
from oncorl.v2rl.contrib.screening.ppo import rollout_tensors
from oncorl.v2rl.contrib.screening.train import train
from oncorl.v2rl.env import DosingEnv, obs_layout
from oncorl.v2rl.evaluation.plan import historical_patient_set

BASE = "configs/v2rl/pilot.yaml"
SMOKE = {"train.episodes": 12, "train.warmup_episodes": 4, "train.eval_every_episodes": 6,
         "train.checkpoint_every_episodes": 6, "train.selection_patients": 1}
NEW = ("s1", "s2", "s3", "s4", "s5")
LAYOUT = obs_layout("base")
B_W = 10.0 / 7.0
D_STAR = 100.0 * math.sqrt(B_W / 3.0)  # lexicographic optimum of the controlled problem


def cfg(s: str, stage: str = "stage1", **kw) -> ScreenConfig:
    return load_config(f"configs/screening/{stage}/{s}.yaml", kw)


def smoke(s: str, **kw) -> ScreenConfig:
    return cfg(s, base_overrides=SMOKE, batch_size=32, rollout_episodes=3, **kw)


def obs_batch(n=64, seed=0):
    r = np.random.default_rng(seed)
    o = r.normal(size=(n, 27)).astype(np.float32)
    o[:, 0] = r.uniform(0, 1, n)
    return o


def batch(n=64, seed=0, done=0.0):
    r = np.random.default_rng(seed)
    a = r.uniform(-1, 1, (n, 1)).astype(np.float32)
    cost = r.uniform(0, 0.5, (n, 1)).astype(np.float32)
    return {"obs": obs_batch(n, seed), "u": a, "a_exec": a.copy(), "dose": (50 * (a + 1)).astype(np.float32),
            "tumour": r.normal(0.02, 0.01, (n, 1)).astype(np.float32), "cost": cost, "viol": 0.5 * cost,
            "past": r.uniform(0, 1, (n, 1)).astype(np.float32), "discount": np.ones((n, 1), np.float32),
            "done": np.full((n, 1), done, np.float32), "config": np.zeros(n, np.int64),
            "next_obs": obs_batch(n, seed + 1)}


class StubEnv:
    def __init__(self, obs):
        self._obs = obs

    def observation(self, layout=None):
        assert layout in (None, "base")
        return self._obs.copy()


# ---------------------------------------------------------------------------------------------------- configuration
def test_configs_and_registry():
    for stage, n in (("stage1", 300), ("stage2", 1000), ("stage3", 3000)):
        for s in ("s0",) + NEW + ("s6",):
            c = cfg(s, stage)
            assert c.experiment().train.episodes == n and c.coordination == "ceiling_fraction"
    ids = {a.agent_id for a in list_agents()}
    assert {"lex_sac", "lex_ppo", "lex_masac", "lex_mappo", "lex_maddpg", "td3_lex", "lex_matd3"} <= ids
    assert describe_agent("lex_mappo").action_components == ("ceiling", "fraction")
    with pytest.raises(ScreenConfigError):
        cfg("s3", coordination="residual")
    with pytest.raises(ScreenConfigError):
        ScreenConfig.from_dict({"sandbox": "S9", "group": "g", "base_config": BASE})


def test_reference_sandboxes_are_the_lexmarl_noise_configs():
    for s, arm in (("s0", "lex_noise"), ("s6", "lmatd3_noise")):
        a = cfg(s).lexmarl_config().to_dict()
        b = lexmarl_config(f"configs/lexmarl/{arm}_k10.yaml").to_dict()
        for d in (a, b):
            d.pop("group"), d.pop("base_overrides")
        assert a == b


def test_coordination_interface():
    cf = coordination.make("ceiling_fraction")
    a_x, a_o = torch.tensor([[0.2]]), torch.tensor([[-0.4]])
    assert float(cf.compose(a_x, a_o)) == pytest.approx(2 * cf.request_mg(0.2, -0.4) / 100 - 1, abs=1e-6)
    assert cf.request_mg(0.2, -0.4) <= cf.ceiling_mg(0.2)
    assert cf.warmup_action(0.3).tolist() == pytest.approx([1.0, 0.3])
    with pytest.raises(ValueError):
        coordination.make("masking")


# ---------------------------------------------------------------------------------------------------- squashed Gaussian
def test_squashed_gaussian_density_is_the_change_of_variables_density():
    mu, ls = torch.tensor([[0.3]]), torch.tensor([[-0.2]])
    a = torch.linspace(-0.999, 0.999, 20001).view(-1, 1)
    u = torch.atanh(a)
    lp = squashed_log_prob(u, mu.expand_as(u), ls.expand_as(u))
    direct = torch.distributions.Normal(mu, ls.exp()).log_prob(u) - torch.log1p(-a.pow(2))
    assert torch.allclose(lp, direct, atol=1e-4)
    mass = torch.trapz(lp.exp().squeeze(), a.squeeze())
    assert float(mass) == pytest.approx(1.0, abs=2e-3)  # integrates to one over (−1, 1)
    big = torch.tensor([[-40.0], [0.0], [40.0]])
    assert torch.isfinite(tanh_log_det(big)).all()
    with pytest.raises(ValueError):
        squashed_log_prob(torch.zeros(4), torch.zeros(4, 1), torch.zeros(4, 1))


# ---------------------------------------------------------------------------------------------------- SAC
@pytest.mark.parametrize("s", ("s1", "s3"))
def test_sac_soft_target_uses_the_right_entropy_and_no_bootstrap_after_done(s):
    lr = learners.build(cfg(s), 0)
    for done in (0.0, 1.0):
        T = {k: torch.as_tensor(v) for k, v in batch(32, 1, done).items()}
        g_state = lr.torch_gen.get_state()
        y_t, y_c = lr.soft_targets(T)
        lr.torch_gen.set_state(g_state)
        with torch.no_grad():
            p = lr.policy_sample(T["next_obs"], lr.torch_gen)
            xn = torch.cat([T["next_obs"], p["a_exec"]], -1)
            al = lr.alphas()
            ent = al["o"] * p["logp_o"] if lr.multi else al["a"] * p["logp"]
            cont = T["discount"] * (1 - T["done"])
            exp_t = T["tumour"] + cont * (torch.min(lr.qt1_t(xn), lr.qt2_t(xn)) - ent)
            exp_c = T["cost"] + cont * torch.max(lr.qc1_t(xn), lr.qc2_t(xn))
        assert torch.allclose(y_t, exp_t, atol=1e-6) and torch.allclose(y_c, exp_c, atol=1e-6)
        if done:
            assert torch.allclose(y_t, T["tumour"]) and torch.allclose(y_c, T["cost"])


def test_masac_tumour_target_excludes_the_toxicity_specialists_entropy():
    lr = learners.build(cfg("s3"), 0)
    T = {k: torch.as_tensor(v) for k, v in batch(32, 2).items()}
    st = lr.torch_gen.get_state()
    y0, _ = lr.soft_targets(T)
    with torch.no_grad():
        lr.log_alpha_x.fill_(math.log(50.0))  # a huge toxicity temperature must not change the tumour target
    lr.torch_gen.set_state(st)
    y1, _ = lr.soft_targets(T)
    assert torch.equal(y0, y1)
    with torch.no_grad():
        lr.log_alpha_o.fill_(math.log(50.0))
    lr.torch_gen.set_state(st)
    y2, _ = lr.soft_targets(T)
    assert not torch.equal(y0, y2)


def test_sac_temperature_moves_towards_the_target_entropy():
    lr = learners.build(cfg("s1"), 0)
    a0 = float(lr.log_alpha.exp())
    lr._alpha_step(lr.log_alpha, lr.alpha_opt, torch.full((16, 1), 3.0))  # low entropy (log pi high) -> raise alpha
    assert float(lr.log_alpha.exp()) > a0
    a1 = float(lr.log_alpha.exp())
    lr._alpha_step(lr.log_alpha, lr.alpha_opt, torch.full((16, 1), -5.0))  # high entropy -> lower alpha
    assert float(lr.log_alpha.exp()) < a1


# ---------------------------------------------------------------------------------------------------- MADDPG
def test_maddpg_single_critics_deterministic_targets_and_undelayed_actors():
    lr = learners.build(cfg("s5"), 0)
    assert lr.qt2 is None and lr.qc2 is None and not lr.twin
    T = {k: torch.as_tensor(v) for k, v in batch(32, 3).items()}
    with torch.no_grad():
        o2 = T["next_obs"]
        a_c2 = torch.tanh(lr.pre_c(o2, target=True))
        a_f2 = torch.tanh(lr.pre_f(o2, lr.coord.condition(a_c2), target=True))
        xn = torch.cat([o2, lr.coord.compose(a_c2, a_f2)], -1)
        y_t = T["tumour"] + lr.qt1_t(xn)
    q_before = copy.deepcopy(lr.qt1)
    st = lr.torch_gen.get_state()
    info = lr.update(batch(32, 3))
    assert lr.torch_gen.get_state().equal(st)  # no target smoothing noise is drawn
    assert lr.updates == lr.actor_updates == 1 and "x_grad_norm" in info  # actors updated at every critic update
    x = torch.cat([T["obs"], T["a_exec"]], -1)
    loss_manual = torch.nn.functional.mse_loss(q_before(x), y_t)
    assert info["qt1_loss"] == pytest.approx(float(loss_manual), rel=1e-5)
    o = torch.as_tensor(obs_batch(8, 4))
    a = torch.zeros(8, 1)
    assert torch.allclose(lr.d_hat(o, a), lr.phat_weeks(o) + lr.qc1(torch.cat([o, a], -1)).squeeze(-1))


# ---------------------------------------------------------------------------------------------------- PPO / MAPPO
def _collect(lr, n=40, seed=5):
    rows = []
    for i, o in enumerate(obs_batch(n, seed)):
        s = lr.sample(o)
        rows.append({**{k: v for k, v in s.items() if k != "a"}, "obs": o, "next_obs": obs_batch(1, seed + i)[0],
                     "tumour": 0.01 * i, "cost": 0.1, "discount": 1.0, "done": float(i % 8 == 7), "past": 0.0})
    return rows


@pytest.mark.parametrize("s", ("s2", "s4"))
def test_ppo_stored_likelihoods_match_the_policy_and_the_first_ratio_is_one(s):
    lr = learners.build(cfg(s), 0)
    rows = _collect(lr)
    R = rollout_tensors(rows)
    lp = lr.log_probs(R["obs"], R)
    keys = ("logp",) if not lr.multi else ("logp_x", "logp_o")
    for k in keys:
        assert lp[k].shape == R[k].shape
        assert torch.allclose(lp[k], R[k], atol=1e-5)  # ratio exp(new - old) == 1 before any update
    if lr.multi:  # joint likelihood = sum of the specialist terms, O conditioned on the sampled ceiling
        o = R["obs"][:1]
        mu_x, ls_x = lr.pi_x(o)
        mu_o, ls_o = lr.pi_o(o, lr.coord.condition(R["a_c"][:1]))
        joint = squashed_log_prob(R["u_x"][:1], mu_x, ls_x) + squashed_log_prob(R["u_o"][:1], mu_o, ls_o)
        assert float(joint) == pytest.approx(float(R["logp_x"][0] + R["logp_o"][0]), abs=1e-5)
        assert float(torch.tanh(R["u_x"][0, 0])) == pytest.approx(float(R["a_c"][0, 0]), abs=1e-6)


def test_gae_matches_a_hand_computation_with_discounts_and_terminations():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    v = torch.tensor([0.5, 0.4, 0.3, 0.2])
    vn = torch.tensor([0.4, 0.3, 9.0, 0.7])
    disc = torch.tensor([0.9, 1.0, 0.8, 0.5])
    done = torch.tensor([0.0, 0.0, 1.0, 0.0])
    lam = 0.7
    adv, ret = gae(x, v, vn, disc, done, lam)
    d3 = 4.0 + 0.5 * 0.7 - 0.2
    a3 = d3
    d2 = 3.0 - 0.3  # terminal: no bootstrap, no carry
    a2 = d2
    d1 = 2.0 + 1.0 * 0.3 - 0.4
    a1 = d1 + 1.0 * lam * a2
    d0 = 1.0 + 0.9 * 0.4 - 0.5
    a0 = d0 + 0.9 * lam * a1
    assert torch.allclose(adv, torch.tensor([a0, a1, a2, a3]), atol=1e-6)
    assert torch.allclose(ret, adv + v)


def test_ppo_clipping_zeroes_the_gradient_outside_the_trust_region():
    lr = learners.build(cfg("s2"), 0)
    old = torch.zeros(4)
    for new_val, adv, zero in ((0.5, 1.0, True), (-0.5, -1.0, True), (0.05, 1.0, False), (-0.5, 1.0, False)):
        new = torch.full((4,), new_val, requires_grad=True)
        loss, _, _ = lr._surrogate(new, old, torch.full((4,), adv))
        loss.backward()
        assert (float(new.grad.abs().sum()) == 0.0) == zero


def test_ppo_gate_is_state_level_and_advantages_are_composed_as_specified():
    for s in ("s2", "s4"):
        lr = learners.build(cfg(s), 0)
        R = rollout_tensors(_collect(lr, 48, 7))
        A = lr.advantages(R)
        with torch.no_grad():
            g = (lr.phat_weeks(R["obs"]) + lr.v_c(R["obs"]).squeeze(-1) > lr.budget_w).float()
        assert torch.equal(A["gate"], g)
        assert A["adv_t"].shape == (48,) and A["ret_c"].shape == (48,)
        if lr.multi:
            assert torch.allclose(A["adv_o"].std(), torch.tensor(1.0), atol=1e-4)
            assert A["adv_x"].shape == (48,)


# ---------------------------------------------------------------------------------------------------- multi-agent
@pytest.mark.parametrize("s", ("s3", "s4", "s5"))
def test_specialist_observation_isolation_and_executed_action_critics(s):
    lr = learners.build(cfg(s), 0)
    o = torch.as_tensor(obs_batch(16, 8))
    tox, onc = set(LAYOUT.toxicity_index.tolist()), set(LAYOUT.oncology_index.tolist())
    head_x = lr.pi_x if hasattr(lr, "pi_x") and lr.pi_x is not None else lr.actor_x
    head_o = lr.pi_o if hasattr(lr, "pi_o") and lr.pi_o is not None else lr.actor_o
    cond = torch.full((16, 1), 0.6)

    def fx(ob):
        return head_x.net(ob.index_select(-1, head_x.index)).detach()

    def fo(ob, c):
        return head_o.net(torch.cat([ob.index_select(-1, head_o.index), c], -1)).detach()

    base_x, base_o = fx(o), fo(o, cond)
    for j in range(27):
        o2 = o.clone()
        o2[:, j] += 1.3
        assert torch.equal(fx(o2), base_x) == (j not in tox), j
        assert torch.equal(fo(o2, cond), base_o) == (j not in onc), j
    assert not torch.equal(fo(o, torch.full((16, 1), 0.1)), base_o)
    if hasattr(lr, "qt1"):
        assert lr.qt1.net[0].in_features == 28 and lr.qc1.net[0].in_features == 28  # (o, a_exec) only
    else:
        assert lr.v_t[0].in_features == 27 and lr.v_c[0].in_features == 27  # centralised V(o)


@pytest.mark.parametrize("s", ("s3", "s5"))
def test_offpolicy_specialist_gradients_are_isolated(s):
    lr = learners.build(cfg(s), 0)
    o = torch.as_tensor(obs_batch(32, 9))
    px = lr.pi_x if lr.sandbox == "S3" else lr.actor_x
    po = lr.pi_o if lr.sandbox == "S3" else lr.actor_o
    for loss_key, other in (("l_x", po), ("l_o", px)):
        L = lr.actor_losses(o)
        px.zero_grad(), po.zero_grad()
        L[loss_key].backward()
        assert all(p.grad is None or float(p.grad.abs().max()) == 0 for p in other.parameters()), loss_key
        mine = px if other is po else po
        assert sum(float(p.grad.abs().sum()) for p in mine.parameters() if p.grad is not None) > 0


def test_maddpg_oncology_gradient_matches_finite_differences():
    lr = learners.build(cfg("s5"), 0)
    o = torch.as_tensor(obs_batch(64, 10))
    lr.actor_o.zero_grad()
    lr.actor_losses(o)["l_o"].backward()
    bias = lr.actor_o.net[-1].bias
    g = float(bias.grad[0])
    h = 1e-2
    with torch.no_grad():
        bias += h
        up = float(lr.actor_losses(o)["l_o"])
        bias -= 2 * h
        dn = float(lr.actor_losses(o)["l_o"])
        bias += h
    assert g == pytest.approx((up - dn) / (2 * h), rel=2e-2, abs=1e-6)


# ------------------------------------------------------------------------------------------- controlled problem
@pytest.mark.parametrize("which", ("S0", "S1", "S2", "S3", "S4", "S5", "S6"))
def test_learners_solve_the_controlled_lexicographic_problem(which):
    from oncorl.v2rl.contrib.screening.gates import D_STAR as dstar
    from oncorl.v2rl.contrib.screening.gates import controlled_problem

    res = controlled_problem(which, 1 if which in ("S2", "S4") else 0)
    assert dstar == pytest.approx(D_STAR)
    assert res["passed"], res


# ---------------------------------------------------------------------------------------------------- smoke and resume
@pytest.mark.parametrize("s", NEW)
def test_smoke_training_and_deterministic_protocol_compliant_evaluation(s, tmp_path):
    c = smoke(s)
    res = train(c, 0, tmp_path / s, log=lambda m: None)
    run = tmp_path / s
    for f in ("best.pt", "last.pt", "last_buffer.npz", "episodes.csv", "updates.csv", "selection.csv",
              "trainer_state.json", "screen_config.yaml", "snapshots/ep_0005.pt", "snapshots/ep_0011.pt"):
        assert (run / f).exists(), f
    ep = pd.read_csv(run / "episodes.csv")
    assert len(ep) == 12 and np.isfinite(ep.select_dtypes("number").values).all() and res["episode"] == 12
    assert ep.transitions_total.iloc[-1] == ep.env_steps.sum()
    upd = pd.read_csv(run / "updates.csv")
    if c.multi_agent:
        assert (upd.x_grad_norm.dropna() > 0).all() and (upd.o_grad_norm.dropna() > 0).all()
        assert (ep.mean_request <= ep.mean_ceiling + 1e-6).all()
    spec = {"kind": "screening", "run": str(run), "ckpt": "ep_0011", "name": s, "group": s, "seed": 0}
    for noise in ("clean", "medium"):
        out, visits = run_task((BASE, spec, "selection", noise, 0))
        again, visits2 = run_task((BASE, spec, "selection", noise, 0))
        assert pd.Series(out).equals(pd.Series(again)) and pd.DataFrame(visits).equals(pd.DataFrame(visits2))
        for v in visits:
            if v["anc_visit_measured"] < 1.5:
                assert v["held"] and v["dose"] == 0.0
            assert v["request"] == pytest.approx(v["sc_request"], abs=1e-9) and v["request"] <= v["sc_ceiling"] + 1e-9


@pytest.mark.parametrize("s", ("s3", "s4", "s5"))
def test_resume_is_bit_identical(s, tmp_path):
    c = smoke(s)
    train(c, 1, tmp_path / "full", log=lambda m: None)
    train(c, 1, tmp_path / "part", log=lambda m: None, stop_after_episodes=6)
    train(c, 1, tmp_path / "part", resume=True, log=lambda m: None)
    a = pd.read_csv(tmp_path / "full" / "episodes.csv").drop(columns=["elapsed_s"])
    b = pd.read_csv(tmp_path / "part" / "episodes.csv").drop(columns=["elapsed_s"])
    pd.testing.assert_frame_equal(a, b)
    la, lb = learners.load(tmp_path / "full" / "last.pt"), learners.load(tmp_path / "part" / "last.pt")
    assert learners.state_fingerprint(la) == learners.state_fingerprint(lb)


def test_checkpoint_round_trip_preserves_policy_and_random_streams(tmp_path):
    for s in NEW:
        lr = learners.build(cfg(s), 2)
        if not lr.on_policy:
            lr.update(batch(64, 11)), lr.update(batch(64, 12))
        lr.save(tmp_path / f"{s}.pt")
        lr2 = learners.load(tmp_path / f"{s}.pt")
        o = obs_batch(1, 13)[0]
        assert np.array_equal(lr.act(o, explore=False), lr2.act(o, explore=False))
        assert np.array_equal(lr.act(o, explore=True), lr2.act(o, explore=True))
        assert learners.state_fingerprint(lr) == learners.state_fingerprint(lr2)


# ---------------------------------------------------------------------------------------- isolation and leakage
@pytest.mark.parametrize("s", NEW)
def test_policies_read_only_the_measured_observation_and_evaluation_is_pure(s):
    lr = learners.build(cfg(s), 0)
    before = learners.state_fingerprint(lr)
    pol = ScreeningPolicy(lr, "p")
    for i in range(5):
        d, cap, _ = pol.act(StubEnv(obs_batch(1, 20 + i)[0]))
        assert cap is None and 0.0 <= d <= pol.records[-1]["sc_ceiling"] + 1e-9
    assert learners.state_fingerprint(lr) == before  # no weight, optimiser, estimator or RNG change


def _env_state_hash(env) -> str:
    import hashlib
    import pickle

    return hashlib.sha256(pickle.dumps((env.anc_true_series, env.doses, env.t))).hexdigest()


def test_cross_sandbox_contamination():
    exp = load_experiment(BASE)
    keys = historical_patient_set("selection", exp).keys(exp, "clean")
    A, B = learners.build(cfg("s1"), 0), learners.build(cfg("s3"), 0)
    envA, envB = DosingEnv(exp.env, exp.reward), DosingEnv(exp.env, exp.reward)
    bufA, bufB = Replay(27, 1000, 0), Replay(27, 1000, 0)
    for env in (envA, envB):
        env.reset(keys[0].draw, keys[0].anc_set, keys[0].noise(exp.noise.master_seed))
    obs = envB.observation("base")
    bufB.add(obs, 0.0, 0.0, 0.0, 0.01, 0.1, 0.0, 0.0, 1.0, False, 0, obs)
    snap = (learners.state_fingerprint(B), _env_state_hash(envB), bufB.obs.copy(), np.random.get_state()[1].copy(),
            torch.random.get_rng_state().clone())
    ptrs_b = {p.data_ptr() for m in B.modules().values() for p in m.parameters()}
    assert not ptrs_b & {p.data_ptr() for m in A.modules().values() for p in m.parameters()}  # no shared storage
    for _ in range(3):  # mutate A: updates, parameters, environment, buffer, random streams
        A.update(batch(32, 30))
        A.act(obs, explore=True)
        envA.step(80.0)
        bufA.add(obs, 0.5, 0.5, 75.0, 0.02, 0.2, 0.0, 0.0, 1.0, False, 0, obs)
    with torch.no_grad():
        for p in A.pi.parameters():
            p.add_(1.0)
    after = (learners.state_fingerprint(B), _env_state_hash(envB), bufB.obs.copy(), np.random.get_state()[1].copy(),
             torch.random.get_rng_state().clone())
    assert snap[0] == after[0] and snap[1] == after[1] and np.array_equal(snap[2], after[2])
    assert np.array_equal(snap[3], after[3]) and torch.equal(snap[4], after[4])  # global RNGs untouched too


def _train_in_process(args):
    s, seed, out = args
    train(smoke(s), seed, out, log=lambda m: None)
    return pd.read_csv(Path(out) / "episodes.csv").drop(columns=["elapsed_s"]).to_json()


def test_concurrent_processes_equal_sequential_runs(tmp_path):
    """Two sandboxes trained at the same time in separate OS processes (the CLI the launcher uses) equal the same runs
    trained sequentially in this process."""
    import subprocess

    import yaml

    procs, specs = [], []
    for s in ("s1", "s4"):
        d = smoke(s).to_dict()
        path = tmp_path / f"{s}.yaml"
        path.write_text(yaml.safe_dump(d))
        out = tmp_path / f"conc_{s}"
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        procs.append(subprocess.Popen([sys.executable, "-m", "oncorl.v2rl.contrib.screening", "train", "--config",
                                       str(path), "--seed", "0", "--out", str(out)], env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        specs.append((s, out))
    assert all(p.wait(timeout=600) == 0 for p in procs)
    for s, out in specs:
        conc = pd.read_csv(out / "seed_0" / "episodes.csv").drop(columns=["elapsed_s"])
        seq = _train_in_process((s, 0, str(tmp_path / f"seq_{s}")))
        assert conc.to_json() == seq


def test_cohort_partitions_are_disjoint_and_sealed_cohorts_refused():
    exp = load_experiment(BASE)
    sel = {k.draw.patient_id for k in historical_patient_set("selection", exp).keys(exp, "clean")}
    scr = {k.draw.patient_id for k in historical_patient_set("confirm", exp).keys(exp, "clean")}
    rep = {k.draw.patient_id for k in historical_patient_set("report", exp).keys(exp, "clean")}
    assert not sel & scr and not scr & rep and not sel & rep
    spec = {"kind": "rule", "params": {"kind": "fixed", "dose": 50.0}, "name": "f", "group": "f"}
    for src in ("test", "audit"):
        with pytest.raises(ValueError):
            run_task((BASE, spec, src, "clean", 0))


def test_training_is_seed_reproducible_and_seed_specific(tmp_path):
    a = _train_in_process(("s2", 3, str(tmp_path / "a")))
    b = _train_in_process(("s2", 3, str(tmp_path / "b")))
    c = _train_in_process(("s2", 4, str(tmp_path / "c")))
    assert a == b and a != c


# ---------------------------------------------------------------------------------------------------- regression
@pytest.mark.parametrize("s,arm", (("s0", "lex_noise"), ("s6", "lmatd3_noise")))
def test_reference_sandboxes_equal_the_lexmarl_trainer(s, arm, tmp_path):
    train(cfg(s, base_overrides=SMOKE), 2, tmp_path / "sandbox", log=lambda m: None)
    lexmarl_train(lexmarl_config(f"configs/lexmarl/{arm}_k10.yaml", {"base_overrides": SMOKE}), 2,
                  tmp_path / "lexmarl", log=lambda m: None)
    a = pd.read_csv(tmp_path / "sandbox" / "episodes.csv").drop(columns=["elapsed_s"])
    b = pd.read_csv(tmp_path / "lexmarl" / "episodes.csv").drop(columns=["elapsed_s"])
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "sandbox" / "selection.csv"),
                                  pd.read_csv(tmp_path / "lexmarl" / "selection.csv"))


LXN_RUN = "results/studies/lexmarl_k10/runs/lex_noise_k10/seed_0"
LXN_EVAL = "results/studies/lexmarl_k10/eval_parts/lex_noise/episodes.csv"
LEXMARL_MANIFEST = "results/studies/lexmarl_k10/ARTIFACTS.sha256"


def _study_artifacts_or_skip(paths):
    """The ``requires_artifacts`` discipline for study manifests: absent -> skip; present -> must match its hash."""
    import hashlib

    listed = dict(reversed(line.split("  ", 1)) for line in Path(LEXMARL_MANIFEST).read_text().splitlines() if line)
    for p in paths:
        assert p in listed, f"{p} is not listed in {LEXMARL_MANIFEST}"
        if not Path(p).is_file():
            pytest.skip(f"needs gitignored study artifact {p}")
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == listed[p], f"{p} does not match its SHA-256"


def test_adapter_reproduces_stored_lexmarl_evaluation_rows_exactly():
    ck = f"ep_{json.loads(Path(f'{LXN_RUN}/selection_choice.json').read_text())['pls_episode']:04d}"
    _study_artifacts_or_skip([LXN_EVAL, f"{LXN_RUN}/snapshots/{ck}.pt"])
    stored = pd.read_csv(LXN_EVAL)
    stored = stored[(stored.group == "lex_noise_k10") & (stored.seed == 0) & (stored.source == "confirm")]
    spec = {"kind": "anc_first", "run": LXN_RUN, "ckpt": ck, "name": "x", "group": "x", "seed": 0}
    for noise in ("clean", "medium"):
        for idx in (0, 17, 123):
            out, _ = run_task((BASE, spec, "confirm", noise, idx))
            row = stored[(stored.noise == noise) & (stored.patient_id == out["patient_id"]) &
                         (stored.anc_set == out["anc_set"])]
            assert len(row) == 1
            for col in ("tumour_control", "dsn_days", "cum_dose", "anc_nadir", "n_doses"):
                assert float(row[col].iloc[0]) == float(f"{out[col]:.6g}")


# ---------------------------------------------------------------------------------------------------- launcher
def _job(tmp_path, name, code="pass", done=True):
    marker = tmp_path / f"{name}.done"
    py = f"import pathlib,time;{code};" + (f"pathlib.Path(r'{marker}').write_text('x')" if done else "")
    return Job(name, [sys.executable, "-c", py], marker, tmp_path / f"{name}.lock", tmp_path / f"{name}.log")


def test_launcher_runs_skips_duplicates_and_detects_failures(tmp_path):
    ok, bad, nomark = _job(tmp_path, "ok"), _job(tmp_path, "bad", "raise SystemExit(3)"), _job(tmp_path, "nm",
                                                                                                   done=False)
    dup = _job(tmp_path, "dup")
    dup.lock.write_text(str(os.getpid()))  # a live lock: this process
    stale = _job(tmp_path, "stale")
    stale.lock.write_text("999999")  # a dead PID
    res = Launcher([ok, bad, nomark, dup, stale], max_workers=2, poll_s=0.1, caffeinate=False,
                   log=lambda m: None).run()
    st = {j["name"]: j["status"] for j in res["jobs"]}
    assert st == {"ok": "done", "bad": "failed", "nm": "failed", "dup": "skipped-duplicate", "stale": "done"}
    again = Launcher([_job(tmp_path, "ok")], poll_s=0.1, caffeinate=False, log=lambda m: None).run()
    assert again["jobs"][0]["status"] == "done-before"  # finished jobs are not rerun


def test_launcher_pauses_under_memory_pressure_and_resumes(tmp_path, monkeypatch):
    import oncorl.v2rl.contrib.screening.launcher as L

    levels = iter([50, 50, 5, 5, 5, 50, 50] + [50] * 200)
    monkeypatch.setattr(L, "_sysctl", lambda name: next(levels) if name == "kern.memorystatus_level" else 1)
    job = _job(tmp_path, "slow", "time.sleep(2.0)")
    res = Launcher([job], max_workers=1, poll_s=0.15, caffeinate=False, log=lambda m: None).run()
    events = [i["event"] for i in res["incidents"]]
    assert "pause" in events and "resume" in events and res["jobs"][0]["status"] == "done"
    assert res["jobs"][0]["paused_s"] > 0
