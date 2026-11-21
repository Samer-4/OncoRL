"""Online structured dose-effect critic learners (td3_struct, matd3_seq_struct). Research only."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.counterfactual import CounterfactualStore, candidate_doses, continue_from
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from test_v2rl_train import tiny  # noqa: E402

SPECS = {"td3_struct": dict(type="td3_struct"), "matd3_seq_struct": dict(type="matd3_seq_struct", combiner="sequential",
                                                                          critic_input="executed")}
ORIG = {"td3_struct": dict(type="td3"), "matd3_seq_struct": dict(type="matd3_seq", combiner="sequential",
                                                                  critic_input="executed")}


@pytest.mark.parametrize("kind", list(SPECS))
def test_construction_keeps_actor_and_base_initialisation_and_starts_flat(kind):
    s, o = build_learner(AgentSpec(**SPECS[kind]), 3), build_learner(AgentSpec(**ORIG[kind]), 3)
    for a, b in zip(s.actors.parameters(), o.actors.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(s.critic1.base.parameters(), o.critic1.parameters()):
        assert torch.equal(a, b)
    obs = torch.rand(16, s.obs_dim)
    x1, x2 = torch.cat([obs, torch.full((16, 1), -0.5)], -1), torch.cat([obs, torch.full((16, 1), 0.9)], -1)
    assert torch.allclose(s.critic1(x1), s.critic1(x2))  # zero head: flat in the dose at initialisation
    assert torch.allclose(s.critic1(x1), o.critic1(torch.cat([obs, s.critic1.ref_action(obs)], -1)))


@pytest.mark.parametrize("kind", list(SPECS))
def test_td_target_is_the_original_n1_target_and_cf_loss_never_touches_the_value_network(kind):
    lr = build_learner(AgentSpec(**SPECS[kind], batch_size=32), 0)
    lr.on_learning_start(type("B", (), {"obs": np.random.default_rng(0).random((64, lr.obs_dim)), "__len__": lambda s: 64})())
    rng = np.random.default_rng(1)
    n = 32
    batch = {"obs": rng.random((n, lr.obs_dim), dtype=np.float32), "actions": rng.uniform(-1, 1, (n, lr.n_actions)).astype(np.float32),
             "tumour": rng.normal(0, .05, (n, 1)).astype(np.float32), "cost": rng.random((n, 1), dtype=np.float32),
             "discount": np.ones((n, 1), np.float32), "done": (rng.random((n, 1)) < .1).astype(np.float32),
             "config": rng.integers(0, 4, n), "next_obs": rng.random((n, lr.obs_dim), dtype=np.float32)}
    lam = np.full(4, 0.1)
    ref = copy.deepcopy(lr.critic1_t), copy.deepcopy(lr.critic2_t), copy.deepcopy(lr.actors_t)
    g = torch.Generator().manual_seed(5)
    lr.torch_gen.manual_seed(5)
    with torch.no_grad():
        T = {k: torch.as_tensor(v) for k, v in batch.items()}
        na = lr._smoothed_target_actions(T["next_obs"])
        lr.torch_gen.manual_seed(5)
        xn = lr.critic_input(T["next_obs"], na)
        y = (T["tumour"] - 0.1 * T["cost"]) + T["discount"] * (1 - T["done"]) * torch.min(ref[0](xn), ref[1](xn))
    info = lr.update(batch, lam)
    assert abs(info["target_mean"] - float(y.mean())) < 1e-6
    core = ["critic1_loss", "critic2_loss", "q1_mean", "q2_mean", "target_mean", "head_abs_u", "head_abs_v"]
    assert np.isfinite([info[k] for k in core]).all()  # cf_n_down is NaN by design when no counterfactual batch
    # the counterfactual loss: base networks cancel within a state -> exactly zero gradient on them
    st = CounterfactualStore(10, lr.obs_dim)
    for k in range(4):
        st.add(rng.random(lr.obs_dim), [40.0, 60.0, 80.0], [0.1, 0.2 + 0.05 * k, 0.15], [0.0, 0.1, 0.4], 0, 30)
    cf = st.minibatch(np.random.default_rng(0), 4, lam, 0.005)
    cx = torch.cat([torch.as_tensor(cf["obs"]), torch.as_tensor(cf["a"])], -1)
    q = lr.critic1(cx)[:, 0]
    loss = (torch.as_tensor(cf["w"]) * (q[cf["j"]] - q[cf["i"]] - torch.as_tensor(cf["dg"])) ** 2).sum()
    lr.critic1.zero_grad()
    loss.backward()
    # exact in arithmetic; in float32 the per-row sums leave ~1e-8 (float64: ~1e-17), i.e. < 1e-6 of the head's
    gb = max(float(p.grad.abs().max()) for p in lr.critic1.base.parameters() if p.grad is not None)
    gh = max(float(p.grad.abs().max()) for p in lr.critic1.head.parameters())
    assert gh > 0 and gb <= 1e-6 * gh


def test_store_class_balance_pairs_and_multiplier():
    st = CounterfactualStore(5, 3)
    st.add(np.zeros(3), [60.0, 40.0, 80.0], [0.20, 0.10, 0.40], [0.0, 0.0, 2.0], 0, 12)  # unsorted input on purpose
    st.add(np.ones(3), [50.0, 55.0], [0.30, 0.20], [0.0, 0.0], 1, 7)
    assert list(st.doses[0, :3]) == [40.0, 60.0, 80.0] and st.env_steps == 19
    mb = st.minibatch(np.random.default_rng(0), 6, np.array([0.1, 0.1, 0.1, 0.1]), 0.005)
    up, dn = mb["dg"] > 0.005, mb["dg"] < -0.005
    assert abs(mb["w"][up].sum() - 0.5) < 1e-6 and abs(mb["w"][dn].sum() - 0.5) < 1e-6
    assert (mb["a"][mb["j"]] > mb["a"][mb["i"]]).all()  # j is always the higher dose of the pair
    lo = st.minibatch(np.random.default_rng(0), 6, np.array([0.0] * 4), 0.005)
    hi = st.minibatch(np.random.default_rng(0), 6, np.array([1.0] * 4), 0.005)
    assert not np.allclose(lo["dg"], hi["dg"])  # differences use the CURRENT multiplier


@pytest.mark.requires_artifacts("results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/best.pt")
def test_counterfactual_helpers_equal_the_validated_offline_versions():
    import v2rl_offline_critic as oc
    from oncorl.v2rl.data import EpisodeKey
    from oncorl.v2rl.env import DosingEnv
    from oncorl.v2rl.policies import AgentPolicy

    for d0 in (7.0, 63.4, 97.0):
        assert [x for _, x in candidate_doses(d0)] == [x for _, x in oc.candidate_doses(d0)]
    oc._init(1e12, 4)
    exp, d = oc._W["exp"], oc._W["draws"][2]
    lr = oc._learner(oc.POLICIES["C1"] + "/seed_0")
    lam = float(lr.checkpoint_extra["lam_mean"])
    env = DosingEnv(exp.env, exp.reward)
    env.reset(d, "kloft_2006", EpisodeKey(d, "kloft_2006", "clean", 0).noise(exp.noise.master_seed))
    pol = AgentPolicy(lr, "C1")
    env.step(*pol.act(env)[:2])
    for dose in (35.0, 100.0):
        a = continue_from(copy.deepcopy(env), pol, dose)
        b = oc.continue_from(copy.deepcopy(env), pol, lam, dose)
        assert abs((a["G_tumour"] - lam * a["G_cost"]) - b["G"]) < 1e-12 and a["n_steps"] == b["n_steps"]


@pytest.mark.slow
@pytest.mark.parametrize("kind", list(SPECS))
def test_tiny_structured_training_is_finite_collects_counterfactuals_and_resumes_bit_identically(tmp_path, kind):
    agent = {**SPECS[kind], "cf_every_episodes": 1, "cf_min_states": 1, "cf_batch_states": 4}
    exp = tiny(agent, str(tmp_path), episodes=8, warmup_episodes=2)
    train(exp, 0, tmp_path / "full", log=lambda *_: None)
    # stop on a selection-evaluation boundary (every 3 episodes), as tests/test_v2rl_train.py does: stopping
    # elsewhere adds a selection row at the stop point by design of the training loop
    train(exp, 0, tmp_path / "res", log=lambda *_: None, stop_after_episodes=6)
    train(exp, 0, tmp_path / "res", resume=True, log=lambda *_: None)
    for f in ("episodes.csv", "updates.csv", "selection.csv"):
        a = pd.read_csv(tmp_path / "full" / f).drop(columns="elapsed_s", errors="ignore")
        b = pd.read_csv(tmp_path / "res" / f).drop(columns="elapsed_s", errors="ignore")
        if f == "updates.csv":  # resume re-reads and rewrites the log with pandas' default (non round-trip) float
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)  # parser: last-bit changes only
        else:
            assert a.equals(b), f
    ep = pd.read_csv(tmp_path / "full" / "episodes.csv")
    assert ep.cf_added.iloc[-1] > 0 and ep.cf_env_steps.iloc[-1] > 0
    upd = pd.read_csv(tmp_path / "full" / "updates.csv")
    assert upd.cf_active.max() == 1.0 and np.isfinite(upd[["critic1_loss", "head_abs_u"]].to_numpy()).all()
    la, lb = load_learner(tmp_path / "full" / "last.pt"), load_learner(tmp_path / "res" / "last.pt")
    for a, b in zip(la.critic1.parameters(), lb.critic1.parameters()):
        assert torch.equal(a, b)
    assert la.cf_store.added == lb.cf_store.added and la.stats_set
