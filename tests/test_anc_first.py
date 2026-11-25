"""Correctness gates of the ANC-first study (docs/anc_first_k10_specification.md, section 7).

Research only; simulated patients. Covers configuration, registration, deterministic construction, action semantics,
the shield, the violation signal, replay integrity, gradients, checkpoints and resume, leakage, the rate limiter,
deterministic evaluation (including exact reproduction of stored original-TD3 rows) and end-to-end smoke training.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

import oncorl.v2rl.contrib.anc_first  # noqa: F401  (registers the agents)
from oncorl.v2rl.agents import build_registered_agent, describe_agent, list_agents
from oncorl.v2rl.config import AgentSpec, load_experiment
from oncorl.v2rl.contrib.anc_first.config import ArmConfig, ArmConfigError, load_arm_config
from oncorl.v2rl.contrib.anc_first.evaluate import build_policy, run_task
from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner, read_header
from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy, RateLimitedPolicy
from oncorl.v2rl.contrib.anc_first.replay import Replay
from oncorl.v2rl.contrib.anc_first.shield import ShieldEnsemble
from oncorl.v2rl.contrib.anc_first.train import train, violation_increment
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.policies import AgentPolicy

ARMS = ("lex", "pcc", "sep", "shield")
BASE = "configs/v2rl/pilot.yaml"
SMOKE = {"train.episodes": 12, "train.warmup_episodes": 4, "train.eval_every_episodes": 6,
         "train.checkpoint_every_episodes": 6, "train.selection_patients": 1}
TD3_RUN = "results/v2rl/pilot/td3_clean_k10/seed_0"
STORED_EVAL = "results/v2rl/structured_critic/online/eval/episodes.csv"


def cfg(arm: str, **kw) -> ArmConfig:
    return load_arm_config(f"configs/anc_first/{arm}_k10.yaml", kw)


def smoke_cfg(arm: str) -> ArmConfig:
    return cfg(arm, base_overrides=SMOKE, batch_size=32, shield_steps=40)


def random_batch(n=64, seed=0, arm="lex"):
    r = np.random.default_rng(seed)
    o = r.normal(size=(n, 27)).astype(np.float32)
    o[:, 0] = r.uniform(0, 1, n)  # time_frac
    u = r.uniform(-1, 1, (n, 1)).astype(np.float32)
    cost = r.uniform(0, 0.5, (n, 1)).astype(np.float32)
    return {"obs": o, "u": u, "a_exec": u.copy(), "dose": (50 * (u + 1)).astype(np.float32),
            "tumour": r.normal(0.02, 0.01, (n, 1)).astype(np.float32), "cost": cost, "viol": 0.5 * cost,
            "past": r.uniform(0, 1, (n, 1)).astype(np.float32), "discount": np.ones((n, 1), np.float32),
            "done": np.zeros((n, 1), np.float32), "config": np.zeros(n, np.int64),
            "next_obs": r.normal(size=(n, 27)).astype(np.float32)}


class StubEnv:
    """Exposes only the measured observation: any other attribute access fails (leakage guard)."""

    def __init__(self, obs):
        self._obs = obs

    def observation(self, layout=None):
        assert layout in (None, "base")
        return self._obs.copy()


# ---------------------------------------------------------------------------------------------------- config
def test_configs_load_and_validate():
    for arm in ARMS:
        c = cfg(arm)
        assert c.arm == arm and c.budget_days == 10.0 and c.base_config == BASE
        assert ArmConfig.from_dict(c.to_dict()) == c
        assert c.experiment().agent.observation == "base"
    with pytest.raises(ArmConfigError):
        ArmConfig(arm="nope", group="g", base_config=BASE)
    with pytest.raises(ArmConfigError):
        ArmConfig(arm="lex", group="g", base_config=BASE, budget_days=0)
    with pytest.raises(ArmConfigError):
        ArmConfig.from_dict({"arm": "lex", "group": "g", "base_config": BASE, "bogus": 1})


def test_base_config_matches_original_td3_settings():
    """The arms share the original TD3 runs' environment, reward components, noise, schedule and evaluation sets."""
    a, b = load_experiment(BASE).to_dict(), load_experiment(f"{TD3_RUN}/config.yaml").to_dict()
    for k in ("env", "reward", "noise", "train", "eval", "cohort_master_seed"):
        assert a[k] == b[k]


# ---------------------------------------------------------------------------------------------------- registry
def test_agents_registered_with_metadata():
    ids = {a.agent_id for a in list_agents()}
    for agent_id in ("td3_lex", "td3_patient_constrained", "td3_sepcrit", "td3_shield", "td3_rate_limited"):
        assert agent_id in ids
        d = describe_agent(agent_id)
        assert not d.historical and "research only" in " ".join(d.limitations)
        assert d.checkpoint_format != "oncorl.v2rl-learner/1" or agent_id == "td3_rate_limited"
    lr = build_registered_agent("td3_lex", cfg("lex"), seed=3)
    assert isinstance(lr, AncFirstLearner) and lr.arm == "lex"
    with pytest.raises(ValueError):  # AgentConfigError
        build_registered_agent("td3_lex", cfg("pcc"), seed=3)


# ---------------------------------------------------------------------------------------------------- construction
@pytest.mark.parametrize("arm", ARMS)
def test_deterministic_construction_and_shared_td3_initialisation(arm):
    a, b = AncFirstLearner(cfg(arm), 7), AncFirstLearner(cfg(arm), 7)
    for n in ("actor", "qt1", "qt2", "phat"):
        for p, q in zip(getattr(a, n).parameters(), getattr(b, n).parameters()):
            assert torch.equal(p, q)
    td3 = build_learner(AgentSpec(type="td3"), 7)
    for p, q in zip(a.actor.parameters(), td3.actors[0].parameters()):
        assert torch.equal(p, q)  # same initial actor as the original TD3 learner for this seed
    for p, q in zip(a.qt1.parameters(), td3.critic1.parameters()):
        assert torch.equal(p, q)


def test_action_semantics():
    lr = AncFirstLearner(cfg("lex"), 0)
    assert lr.request_mg(np.array([-1.0]), 100.0) == 0.0
    assert lr.request_mg(np.array([1.0]), 100.0) == 100.0
    assert lr.request_mg(np.array([0.0]), 60.0) == 30.0
    u = torch.tensor([[0.0], [1.0], [-1.0]])
    a = lr.a_exec(u, torch.tensor([100.0, 40.0, 80.0]))
    assert torch.allclose(a, torch.tensor([[0.0], [-0.2], [-1.0]]))


# ---------------------------------------------------------------------------------------------------- toxicity signals
def test_violation_increments_sum_to_episode_excess():
    r = np.random.default_rng(1)
    bw = 10 / 7
    for _ in range(200):
        costs = r.uniform(0, 0.8, r.integers(1, 12))
        past, tot = 0.0, 0.0
        for c in costs:
            v = violation_increment(past, c, bw)
            assert -1e-12 <= v <= c + 1e-12
            tot += v
            past += c
        assert math.isclose(tot, max(0.0, 7 * costs.sum() - 10.0) / 7, abs_tol=1e-9)


def test_replay_integrity_and_round_trip(tmp_path):
    b = Replay(27, 50, 0)
    o = np.zeros(27, np.float32)
    b.add(o, 0.5, -0.2, 40.0, 0.01, 0.3, 0.1, 0.2, 1.0, False, 2, o)
    assert b.u[0, 0] == 0.5 and b.a_exec[0, 0] == pytest.approx(-0.2)  # proposed and executed kept apart
    with pytest.raises(ValueError):
        b.add(o, 0.5, -0.2, 40.0, 0.01, 0.3, 0.4, 0.2, 1.0, False, 2, o)  # violation > cost
    with pytest.raises(ValueError):
        b.add(o, 1.5, -0.2, 40.0, 0.01, 0.3, 0.1, 0.2, 1.0, False, 2, o)  # action outside [-1, 1]
    with pytest.raises(FloatingPointError):
        b.add(o, 0.5, -0.2, float("nan"), 0.01, 0.3, 0.1, 0.2, 1.0, False, 2, o)
    b.save(tmp_path / "b.npz")
    c = Replay(27, 50, 0)
    c.load(tmp_path / "b.npz")
    assert len(c) == 1 and c.viol[0, 0] == pytest.approx(0.1) and c.config[0] == 2


# ---------------------------------------------------------------------------------------------------- shield
def _fitted_shield(seed=0):
    r = np.random.default_rng(seed)
    n = 3000
    obs = r.normal(size=(n, 27)).astype(np.float32)
    dose = r.uniform(0, 100, n).astype(np.float32)
    lam = np.exp(-1.0 + 1.5 * obs[:, 5] + 2.0 * dose / 100)  # sensitivity carried by one measured feature
    y = r.poisson(lam).astype(np.float32)
    sh = ShieldEnsemble(27, 3, (32, 32), seed)
    sh.fit(obs, dose, y, steps=300, batch=256, lr=3e-3, gen=torch.Generator().manual_seed(seed))
    return sh, obs


def test_shield_monotone_and_ceiling_feasible():
    sh, obs = _fitted_shield()
    grid = torch.arange(5.0, 100.0 + 1e-9, 2.5)
    o = torch.as_tensor(obs[:200])
    mu = sh.mu_grid(o, grid)
    assert (mu[..., 1:] >= mu[..., :-1] - 1e-6).all()  # non-decreasing in dose for every member
    allow = torch.full((200,), 2.0)
    ceil = sh.ceiling(o, allow, grid, 1.0)
    risk = sh.upper(mu, 1.0)
    for i in range(200):
        c = float(ceil[i])
        assert c == 0.0 or c in grid.tolist()
        if c > 0:
            assert (risk[i, grid <= c + 1e-9] <= 2.0 + 1e-6).all()  # every dose up to the ceiling is feasible
        if c < 100.0:
            nxt = grid[grid > c + 1e-9][0]
            assert float(risk[i, grid == nxt][0]) > 2.0  # the next grid dose is not
    # the ceiling responds to the measured sensitivity feature
    hi, lo = o.clone(), o.clone()
    hi[:, 5], lo[:, 5] = 2.0, -2.0
    assert float(sh.ceiling(hi, allow, grid, 1.0).mean()) < float(sh.ceiling(lo, allow, grid, 1.0).mean())


def test_shield_learner_handles_no_feasible_dose():
    lr = AncFirstLearner(cfg("shield", shield_members=2), 0)
    lr.shield.fitted.fill_(1.0)
    with torch.no_grad():
        for net in lr.shield.nets:
            net[-1].bias.copy_(torch.tensor([3.5, 0.0]))  # ~33 predicted severe days at any dose
    o = np.zeros(27, np.float32)
    assert lr.ceiling_mg(o) == 0.0
    assert lr.request_mg(np.array([1.0]), lr.ceiling_mg(o)) == 0.0  # a hold


# ---------------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("arm", ARMS)
def test_actor_receives_nonzero_gradients(arm):
    lr = AncFirstLearner(cfg(arm, policy_delay=1), 0)
    if arm == "shield":
        lr.shield.fitted.fill_(1.0)  # untrained but active: ceilings are positive for these inputs
    info = lr.update(random_batch(arm=arm))
    assert info["actor_grad_norm"] > 1e-8
    assert np.isfinite(list(info.values())).all()
    if arm == "lex":
        assert 0.0 <= info["feasible_frac"] <= 1.0


def test_lexicographic_gate_switches_objective():
    lr = AncFirstLearner(cfg("lex", policy_delay=1), 0)
    b = random_batch()
    with torch.no_grad():  # force every state infeasible: huge predicted past toxicity
        lr.phat[-1].bias.fill_(50.0)
    assert lr.update(b)["feasible_frac"] == 0.0
    lr2 = AncFirstLearner(cfg("lex", policy_delay=1), 0)
    with torch.no_grad():
        lr2.phat[-1].bias.fill_(-50.0)
        for q in (lr2.qx1, lr2.qx2):
            q.net[-1].bias.fill_(-50.0)
    assert lr2.update(b)["feasible_frac"] == 1.0


# ---------------------------------------------------------------------------------------------------- checkpoints
@pytest.mark.parametrize("arm", ARMS)
def test_checkpoint_round_trip(arm, tmp_path):
    lr = AncFirstLearner(cfg(arm), 5)
    for _ in range(3):
        lr.update(random_batch(seed=_))
    if arm == "shield":
        lr.shield.fitted.fill_(1.0)
    lr.save(tmp_path / "x.pt", extra={"episode": 9})
    lr2 = AncFirstLearner.load(tmp_path / "x.pt")
    assert lr2.extra["episode"] == 9 and lr2.updates == lr.updates and lr2.dual == lr.dual
    o = np.random.default_rng(0).normal(size=27).astype(np.float32)
    assert np.array_equal(lr.act(o, False), lr2.act(o, False))
    assert lr.ceiling_mg(o) == lr2.ceiling_mg(o)
    assert np.array_equal(lr.act(o, True), lr2.act(o, True))  # exploration RNG restored too
    assert read_header(tmp_path / "x.pt")["agent_id"] == cfg(arm).agent_id


# ---------------------------------------------------------------------------------------------------- leakage
@pytest.mark.parametrize("arm", ARMS)
def test_policy_reads_only_the_measured_observation(arm):
    lr = AncFirstLearner(cfg(arm), 0)
    if arm == "shield":
        lr.shield.fitted.fill_(1.0)
    pol = AncFirstPolicy(lr, "p")
    o = np.random.default_rng(2).normal(size=27).astype(np.float32)
    d, cap, _ = pol.act(StubEnv(o))
    assert cap is None and 0.0 <= d <= 100.0
    assert pol.records[0]["af_request"] == d


# ---------------------------------------------------------------------------------------------------- rate limiter
@pytest.mark.requires_artifacts(f"{TD3_RUN}/best.pt")
def test_rate_limiter_semantics():
    lr = load_learner(f"{TD3_RUN}/best.pt")
    feats = lr.layout.features
    i_last, i_has = feats.index("last_dose_frac"), feats.index("has_dosed")
    r = np.random.default_rng(0)
    for _ in range(50):
        o = r.normal(size=27).astype(np.float32)
        o[i_has], o[i_last] = 1.0, r.uniform(0.05, 1.0)
        base = float(lr.to_dose(lr.act(o, False))[0])
        d0 = RateLimitedPolicy(lr, "x", 0.0).act(StubEnv(o))[0]
        dinf = RateLimitedPolicy(lr, "x", math.inf).act(StubEnv(o))[0]
        assert dinf == base
        assert d0 == pytest.approx(min(base, o[i_last] * 100.0))  # never above the last dose; downward immediate
        o[i_has] = 0.0
        base0 = float(lr.to_dose(lr.act(o, False))[0])
        assert RateLimitedPolicy(lr, "x", 0.0).act(StubEnv(o))[0] == base0  # no limit before the first dose


# ---------------------------------------------------------------------------------------------------- evaluation
def test_evaluation_refuses_test_and_audit_cohorts():
    spec = {"kind": "rule", "params": {"kind": "fixed", "dose": 50.0}, "name": "fixed_50", "group": "fixed_50"}
    for src in ("test", "audit"):
        with pytest.raises(ValueError):  # PlanError
            run_task((BASE, spec, src, "clean", 0))


@pytest.mark.requires_artifacts(f"{TD3_RUN}/best.pt", STORED_EVAL)
def test_evaluator_reproduces_stored_original_td3_rows_exactly():
    stored = pd.read_csv(STORED_EVAL)
    stored = stored[(stored.policy == "td3_clean_k10/seed_0") & (stored.source == "report")]
    spec = {"kind": "rate_limited", "run": TD3_RUN, "ckpt": "best", "delta_up": math.inf,
            "name": "td3_clean_k10/seed_0", "group": "td3_clean_k10", "seed": 0}
    for noise in ("clean", "medium"):
        for idx in (0, 5, 37):
            out, visits = run_task((BASE, spec, "report", noise, idx))
            row = stored[(stored.noise == noise) & (stored.patient_id == out["patient_id"]) &
                         (stored.anc_set == out["anc_set"])]
            assert len(row) == 1
            for col in ("tumour_control", "dsn_days", "cum_dose", "anc_nadir", "n_doses", "forced_holds"):
                assert float(row[col].iloc[0]) == float(f"{out[col]:.6g}")  # the stored tables use %.6g
            assert sum(v["tumour_r"] for v in visits) == pytest.approx(out["tumour_control"], abs=1e-9)
            assert 7 * sum(v["cost"] for v in visits) == pytest.approx(out["dsn_days"], abs=1e-9)
            again, _ = run_task((BASE, spec, "report", noise, idx))
            assert pd.Series(again).equals(pd.Series(out))  # deterministic (NaN-aware)


# ---------------------------------------------------------------------------------------------------- smoke training
@pytest.mark.parametrize("arm", ARMS)
def test_smoke_training_end_to_end(arm, tmp_path):
    c = smoke_cfg(arm)
    res = train(c, 0, tmp_path / arm, log=lambda m: None)
    run = tmp_path / arm
    for f in ("best.pt", "last.pt", "last_buffer.npz", "episodes.csv", "updates.csv", "selection.csv",
              "trainer_state.json", "arm_config.yaml"):
        assert (run / f).exists(), f
    ep = pd.read_csv(run / "episodes.csv")
    assert len(ep) == 12 and np.isfinite(ep.select_dtypes("number").values).all()
    assert np.allclose(ep.viol_days, (ep.dsn_days - 10.0).clip(lower=0))
    assert (ep.mean_request <= 100.0).all() and (ep.mean_dose_given >= 0).all()
    if arm == "shield":
        assert (run / "shield_fits.csv").exists()
        assert (ep[~ep.warmup].mean_ceiling <= 100.0).all()
    # evaluation of the trained checkpoint: deterministic, consistent and protocol-compliant
    spec = {"kind": "anc_first", "run": str(run), "ckpt": "best", "name": f"{arm}/seed_0", "group": arm, "seed": 0}
    out, visits = run_task((BASE, spec, "selection", "clean", 0))
    again, visits2 = run_task((BASE, spec, "selection", "clean", 0))
    assert pd.Series(out).equals(pd.Series(again)) and pd.DataFrame(visits).equals(pd.DataFrame(visits2))
    assert sum(v["tumour_r"] for v in visits) == pytest.approx(out["tumour_control"], abs=1e-9)
    assert 7 * sum(v["cost"] for v in visits) == pytest.approx(out["dsn_days"], abs=1e-9)
    for v in visits:
        assert 0.0 <= v["dose"] <= 100.0
        if v["anc_visit_measured"] < 1.5:
            assert v["held"] and v["dose"] == 0.0  # mandatory hold applied
        assert v["request"] == pytest.approx(v["af_request"], abs=1e-9)  # proposed/executed consistent
        if arm == "shield":
            assert v["request"] <= v["af_ceiling"] + 1e-9
    assert res["episode"] == 12


def test_resume_is_bit_identical(tmp_path):
    c = smoke_cfg("shield")
    train(c, 1, tmp_path / "full", log=lambda m: None)
    train(c, 1, tmp_path / "part", log=lambda m: None, stop_after_episodes=6)
    train(c, 1, tmp_path / "part", resume=True, log=lambda m: None)
    a = pd.read_csv(tmp_path / "full" / "episodes.csv").drop(columns=["elapsed_s"])
    b = pd.read_csv(tmp_path / "part" / "episodes.csv").drop(columns=["elapsed_s"])
    pd.testing.assert_frame_equal(a, b)
    la, lb = AncFirstLearner.load(tmp_path / "full" / "last.pt"), AncFirstLearner.load(tmp_path / "part" / "last.pt")
    for p, q in zip(la.actor.parameters(), lb.actor.parameters()):
        assert torch.equal(p, q)


def test_agent_policy_and_rate_limiter_agree_when_unlimited():
    """Δ = ∞ is the unmodified policy (used as the reproduction gate above)."""
    lr = build_learner(AgentSpec(type="td3"), 0)
    o = np.random.default_rng(3).normal(size=27).astype(np.float32)
    assert RateLimitedPolicy(lr, "x", math.inf).act(StubEnv(o))[0] == AgentPolicy(lr, "y").act(StubEnv(o))[0]
    assert build_policy({"kind": "rule", "params": {"kind": "fixed", "dose": 55.0}, "name": "f",
                         "group": "f"}).name == "fixed_55"


def test_preactivation_bound_prevents_exact_zero_actor_gradient():
    """Pre-launch defect: at a boundary optimum float32 tanh saturates to exactly 1 and the actor gradient is exactly 0
    (audit F13). With the bound (shield arm), a saturated actor still receives a gradient that pulls it back."""
    grads = {}
    for bound in (0.0, 3.0):
        lr = AncFirstLearner(cfg("shield", policy_delay=1, preact_bound=bound), 0)
        lr.shield.fitted.fill_(1.0)
        with torch.no_grad():
            lr.actor.net[-1].bias.fill_(30.0)  # pre-activation ~30: u == 1.0 exactly in float32
        grads[bound] = lr.update(random_batch())["actor_grad_norm"]
    assert grads[0.0] == 0.0 and grads[3.0] > 0.0
    assert cfg("shield").preact_bound == 3.0 and cfg("lex").preact_bound == 0.0


# ---------------------------------------------------------------------------------------------------- analysis helpers
def test_intermediate_kappa_rules_reproduce_the_historical_tuned_rules():
    """The post-hoc frontier picks rules from the saved tuning table with the historical procedure; at kappa 5, 10, 15
    and 20 it must return exactly the historically tuned titration rules."""
    import json
    from pathlib import Path

    from oncorl.v2rl.contrib.anc_first.report import intermediate_kappa_rules

    tuned = json.loads(Path("results/v2rl/study_k10/tuned_baselines.json").read_text())
    picks = intermediate_kappa_rules()
    for k in (5, 10, 15, 20):
        assert picks[float(k)] == tuned[f"tuned_titrate_k{k}"]["name"]


def test_upper_hull_is_the_concave_pareto_envelope():
    from oncorl.v2rl.contrib.anc_first.report import upper_hull

    pts = [("a", 0, 0), ("b", 1, 0.9), ("c", 2, 1.0), ("d", 1.5, 0.5), ("e", 3, 1.05), ("f", 2.5, 0.99)]
    assert upper_hull(pts) == ["a", "b", "c", "e"]


def test_probe_accuracy_is_balanced_and_material():
    from oncorl.v2rl.contrib.anc_first.probe import accuracy

    dg = pd.Series([1.0, 1.0, 1.0, -1.0, 0.0001])
    dq = pd.Series([1.0, 1.0, 1.0, 1.0, -1.0])  # always says "higher"; the last pair is immaterial
    r = accuracy(dq, dg, 0.005)
    assert r["n"] == 4 and r["acc"] == 0.75 and r["balanced"] == 0.5  # lean, not discrimination
