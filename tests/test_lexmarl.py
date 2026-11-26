"""Correctness gates of the lexicographic multi-agent study (docs/lexmarl_specification.md, section 12).

Research only; simulated patients. Covers configuration and registration, specialist observation isolation, leakage,
composition and action semantics, gradients (finite differences, isolation, gate behaviour), checkpoints and resume,
noise reproducibility, the selection rules, the counterfactual policies, deterministic evaluation, smoke training,
and the regression gates: LX through the new trainer equals the ANC-first trainer, the frozen trainer in chunks equals
an uninterrupted run, and the adapter reproduces stored original-TD3 evaluation rows exactly.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch

import oncorl.v2rl.contrib.lexmarl  # noqa: F401  (registers the agents)
from oncorl.v2rl.agents import describe_agent, list_agents
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.config import load_arm_config
from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner
from oncorl.v2rl.contrib.anc_first.train import train as af_train
from oncorl.v2rl.contrib.lexmarl.config import LexMarlConfig, LexMarlConfigError, load_config
from oncorl.v2rl.contrib.lexmarl.evaluate import ckpt_path, rule_params, run_task
from oncorl.v2rl.contrib.lexmarl.frozen import train_chunked
from oncorl.v2rl.contrib.lexmarl.learner import LexMatd3Learner, read_header
from oncorl.v2rl.contrib.lexmarl.plan import arm_specs, counterfactual_specs
from oncorl.v2rl.contrib.lexmarl.policy import LexMarlPolicy
from oncorl.v2rl.contrib.lexmarl.selection import historical_choice, pls_choice, selection_keys_for, training_level
from oncorl.v2rl.contrib.lexmarl.train import train
from oncorl.v2rl.env import obs_layout
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import make_policy

BASE = "configs/v2rl/pilot.yaml"
SMOKE = {"train.episodes": 12, "train.warmup_episodes": 4, "train.eval_every_episodes": 6,
         "train.checkpoint_every_episodes": 6, "train.selection_patients": 1}
TD3_RUN = "results/v2rl/pilot/td3_clean_k10/seed_0"
STORED_EVAL = "results/v2rl/structured_critic/online/eval/episodes.csv"
MA_ARMS = ("lmatd3", "sdc")
LAYOUT = obs_layout("base")


def cfg(name: str, **kw) -> LexMarlConfig:
    return load_config(f"configs/lexmarl/{name}_k10.yaml", kw)


def smoke(name: str, **kw) -> LexMarlConfig:
    return cfg(name, base_overrides=SMOKE, batch_size=32, **kw)


def ma(arm: str, seed: int = 0) -> LexMatd3Learner:
    return LexMatd3Learner(cfg(f"{arm}_clean"), seed)


def obs_batch(n=64, seed=0):
    r = np.random.default_rng(seed)
    o = r.normal(size=(n, 27)).astype(np.float32)
    o[:, 0] = r.uniform(0, 1, n)
    return o


def random_batch(n=64, seed=0):
    r = np.random.default_rng(seed)
    a = r.uniform(-1, 1, (n, 1)).astype(np.float32)
    cost = r.uniform(0, 0.5, (n, 1)).astype(np.float32)
    return {"obs": obs_batch(n, seed), "u": a, "a_exec": a.copy(), "dose": (50 * (a + 1)).astype(np.float32),
            "tumour": r.normal(0.02, 0.01, (n, 1)).astype(np.float32), "cost": cost, "viol": 0.5 * cost,
            "past": r.uniform(0, 1, (n, 1)).astype(np.float32), "discount": np.ones((n, 1), np.float32),
            "done": np.zeros((n, 1), np.float32), "config": np.zeros(n, np.int64),
            "next_obs": obs_batch(n, seed + 1)}


class StubEnv:
    """Exposes only the measured observation: any other attribute access fails (leakage guard)."""

    def __init__(self, obs):
        self._obs = obs

    def observation(self, layout=None):
        assert layout in (None, "base")
        return self._obs.copy()


# ---------------------------------------------------------------------------------------------------- config
def test_configs_load_and_validate():
    for name in ("lex_clean", "lex_noise", "lmatd3_clean", "lmatd3_noise", "sdc_clean"):
        c = cfg(name)
        assert c.experiment().agent.observation == "base" and c.experiment().noise.level == "clean"
        assert c.train_noise == ("mixture" if name.endswith("noise") else "clean")
        assert c.preact_bound == (0.0 if name.startswith("lex") else 3.0)
    with pytest.raises(LexMarlConfigError):
        cfg("lex_clean", preact_bound=3.0)  # the LX learner must stay the unchanged ANC-first one
    with pytest.raises(LexMarlConfigError):
        cfg("lmatd3_clean", noise_levels=["clean", "loud"])
    with pytest.raises(LexMarlConfigError):
        LexMarlConfig.from_dict({"arm": "lmatd3", "group": "g", "base_config": BASE, "bogus": 1})
    k4 = load_experiment("configs/lexmarl/td3_k4.yaml")
    pilot = load_experiment(BASE)
    assert k4.reward.kappa_days == 4.0 and pilot.reward.kappa_days == 10.0
    d4, dp = k4.to_dict(), pilot.to_dict()
    for d in (d4, dp):
        d.pop("name"), d.pop("output_dir"), d["reward"].pop("kappa_days")
    assert d4 == dp  # K4 differs from the original TD3 configuration only in kappa (and naming)


def test_lex_arm_config_is_the_historical_anc_first_config():
    a = cfg("lex_clean").arm_config().to_dict()
    b = load_arm_config("configs/anc_first/lex_k10.yaml").to_dict()
    a.pop("group"), b.pop("group")
    assert a == b


def test_agents_registered_with_metadata():
    ids = {a.agent_id for a in list_agents()}
    assert {"lex_matd3", "lex_sdc", "td3_lex"} <= ids
    info = describe_agent("lex_matd3")
    assert info.action_components == ("ceiling", "fraction") and info.observation_layouts == ("base",)


def test_parameter_counts_match_the_specification():
    assert ma("lmatd3").actor_parameter_counts() == {"actor_x": 71169, "actor_o": 70401, "actor": 0}
    assert ma("sdc").actor_parameter_counts()["actor"] == 142268


# ---------------------------------------------------------------------------------------------------- isolation
def test_specialist_observation_isolation():
    lr = ma("lmatd3")
    o = torch.as_tensor(obs_batch(32, 3))
    tox, onc = set(LAYOUT.toxicity_index.tolist()), set(LAYOUT.oncology_index.tolist())
    zc0 = lr.pre_c(o).detach()
    cf = torch.full((32, 1), 0.6)
    zf0 = lr.pre_f(o, cf).detach()
    for j in range(27):
        o2 = o.clone()
        o2[:, j] += 1.7
        same_c = torch.equal(lr.pre_c(o2).detach(), zc0)
        same_f = torch.equal(lr.pre_f(o2, cf).detach(), zf0)
        assert same_c == (j not in tox), j  # X sees exactly shared + toxicity features
        assert same_f == (j not in onc), j  # O sees exactly shared + oncology features (plus the ceiling)
    assert not torch.equal(lr.pre_f(o, torch.full((32, 1), 0.2)).detach(), zf0)  # O conditions on c
    assert len(tox) == 19 and len(onc) == 15


@pytest.mark.parametrize("arm", MA_ARMS)
def test_policy_reads_only_the_measured_observation(arm):
    pol = LexMarlPolicy(ma(arm), "p")
    o = obs_batch(1, 4)[0]
    d, cap, _ = pol.act(StubEnv(o))
    r = pol.records[0]
    assert cap is None and 0.0 <= d <= r["mx_ceiling"] + 1e-9 <= 100.0 + 1e-9
    assert r["mx_request"] == pytest.approx(r["mx_frac"] * r["mx_ceiling"], abs=1e-9) and r["mx_request"] == d


# ---------------------------------------------------------------------------------------------------- composition
@pytest.mark.parametrize("arm", MA_ARMS)
def test_composition_and_action_semantics(arm):
    lr = ma(arm)
    r = np.random.default_rng(5)
    for _ in range(200):
        a = r.uniform(-1, 1, 2).astype(np.float32)
        c, f, d = lr.ceiling_mg(a), lr.fraction(a), lr.request_mg(a)
        assert 0 <= c <= 100 and 0 <= f <= 1 and d == pytest.approx(f * c) and d <= c + 1e-9
        ae = lr.a_exec_of(torch.tensor([[a[0]]]), torch.tensor([[a[1]]]))
        assert float(ae) == pytest.approx(2 * d / 100 - 1, abs=1e-6)
    o = obs_batch(1, 6)[0]
    for _ in range(20):  # exploration keeps both components inside [-1, 1]
        a = lr.act(o, explore=True)
        assert np.all(np.abs(a) <= 1.0)
    assert np.array_equal(lr.act(o, False), lr.act(o, False))


def test_warmup_matches_td3_and_lx_distribution():
    for seed in (0, 3):
        m, x = ma("lmatd3", seed), AncFirstLearner(cfg("lex_clean").arm_config(), seed)
        for _ in range(10):
            a, u = m.random_action(), x.random_action()
            assert a[0] == 1.0 and m.ceiling_mg(a) == 100.0
            assert m.request_mg(a) == pytest.approx(x.request_mg(u, 100.0), abs=1e-5)  # same RNG call, same dose


# ---------------------------------------------------------------------------------------------------- gradients
def test_oncology_gradient_matches_finite_differences_and_is_isolated():
    lr = ma("lmatd3")
    o = torch.as_tensor(obs_batch(64, 7))
    L = lr.actor_losses(o)
    lr.actor_o.zero_grad(), lr.actor_x.zero_grad()
    L["l_o"].backward()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in lr.actor_x.parameters())  # no leak to X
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
    assert abs(g) > 0


def test_toxicity_gradient_is_the_signed_unit_step_and_is_isolated():
    lr = ma("lmatd3")
    o = torch.as_tensor(obs_batch(64, 8))
    L = lr.actor_losses(o)
    lr.actor_o.zero_grad(), lr.actor_x.zero_grad()
    L["l_x"].backward()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in lr.actor_o.parameters())  # no leak to O
    z = L["z_c"].detach()
    expected = float(((2 * L["gate"] - 1) * (1 - torch.tanh(z) ** 2)).mean())  # d L_X / d (last-layer bias)
    assert float(lr.actor_x.net[-1].bias.grad[0]) == pytest.approx(expected, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("arm", MA_ARMS)
def test_gate_raises_feasible_and_lowers_infeasible_ceilings(arm):
    o = torch.as_tensor(obs_batch(128, 9))
    for spent, direction in ((50.0, -1), (0.0, +1)):
        lr = ma(arm)
        with torch.no_grad():  # P̂ large = budget spent (nothing feasible); zero toxicity critics = all feasible
            lr.phat[-1].weight.zero_(), lr.phat[-1].bias.fill_(spent)
            for q in (lr.qc1, lr.qc2):
                q.net[-1].weight.zero_(), q.net[-1].bias.fill_(-50.0 if spent == 0.0 else 0.0)
        c0 = float(torch.tanh(lr.pre_c(o)).mean())
        for _ in range(30):
            lr._actor_step(o)
        c1 = float(torch.tanh(lr.pre_c(o)).mean())
        assert np.sign(c1 - c0) == direction


@pytest.mark.parametrize("arm", MA_ARMS)
def test_critic_updates_leave_actors_and_both_specialists_get_gradients(arm):
    lr = ma(arm)
    actors = [m for m in (lr.actor_x, lr.actor_o, lr.actor) if m is not None]
    before = [p.detach().clone() for m in actors for p in m.parameters()]
    info = lr.update(random_batch(64, 10))  # updates = 1, policy delay 2: critics only
    assert "x_grad_norm" not in info
    assert all(torch.equal(a, p) for a, p in zip(before, [p for m in actors for p in m.parameters()]))
    info = lr.update(random_batch(64, 11))
    assert info["x_grad_norm"] > 0 and info["o_grad_norm"] > 0 and np.isfinite(list(info.values())).all()


def test_preactivation_bound_keeps_gradients_alive_at_the_bounds():
    lr = ma("lmatd3")
    o = torch.as_tensor(obs_batch(64, 12))
    with torch.no_grad():
        lr.actor_x.net[-1].bias.fill_(12.0), lr.actor_o.net[-1].bias.fill_(12.0)  # deep saturation
    L = lr.actor_losses(o)
    (L["l_x"] + L["pen_x"]).backward()
    assert float(lr.actor_x.net[-1].bias.grad.abs().max()) > 1e-3  # the bound penalty pulls it back


# ---------------------------------------------------------------------------------------------------- checkpoints
@pytest.mark.parametrize("arm", MA_ARMS)
def test_checkpoint_round_trip(arm, tmp_path):
    lr = ma(arm, 2)
    lr.update(random_batch(64, 13)), lr.update(random_batch(64, 14))
    lr.save(tmp_path / "x.pt")
    lr2 = LexMatd3Learner.load(tmp_path / "x.pt")
    o = obs_batch(1, 15)[0]
    assert np.array_equal(lr.act(o, False), lr2.act(o, False))
    assert np.array_equal(lr.act(o, True), lr2.act(o, True))
    assert read_header(tmp_path / "x.pt")["agent_id"] == lr.cfg.agent_id
    assert lr2.updates == 2 and lr2.scale_o == lr.scale_o


# ---------------------------------------------------------------------------------------------------- noise
def test_training_noise_draw_is_deterministic_and_uniform():
    levels = ("clean", "low", "medium", "high")
    a = [training_level(3, e, levels) for e in range(4000)]
    assert a == [training_level(3, e, levels) for e in range(4000)]
    assert a != [training_level(4, e, levels) for e in range(4000)]
    counts = Counter(a)
    assert set(counts) == set(levels) and all(900 < v < 1100 for v in counts.values())


def test_selection_mixture_is_balanced_and_clean_is_historical():
    exp = load_experiment(BASE)
    levels = ("clean", "low", "medium", "high")
    mix = selection_keys_for(exp, "mixture", levels)
    clean = selection_keys_for(exp, "clean", levels)
    assert len(mix) == len(clean) == 100
    assert Counter(k.noise_level for k in mix) == {lv: 25 for lv in levels}
    for lv in levels:  # every level covers every ANC model, 6 or 7 patients each
        per_set = Counter(k.anc_set for k in mix if k.noise_level == lv)
        assert len(per_set) == 4 and set(per_set.values()) <= {6, 7}
    assert all(k.noise_level == "clean" for k in clean)
    assert [(k.draw.patient_id, k.anc_set, k.replicate) for k in mix] == \
        [(k.draw.patient_id, k.anc_set, k.replicate) for k in clean]  # same patients and noise streams
    r1, r2 = mix[2].noise(exp.noise.master_seed), mix[2].noise(exp.noise.master_seed)
    assert r1.anc(2.0, 7.0, True) == r2.anc(2.0, 7.0, True)  # reproducible realisation


# ---------------------------------------------------------------------------------------------------- selection
def _tab(rows):
    cols = ["episode", "sel_tumour_control", "sel_dsn", "sel_viol_share", "sel_viol_mean_days", "sel_req_hold_share",
            "sel_cum_dose"]
    return pd.DataFrame(rows, columns=cols)


def test_patient_level_selection_rule():
    t = _tab([[249, -0.50, 4.8, 0.14, 0.4, 0.01, 490],   # best TC but violates the chance constraint
              [499, -0.55, 3.9, 0.08, 0.2, 0.01, 480],
              [749, -0.55, 3.5, 0.06, 0.1, 0.01, 470],   # TC tie with 499 -> later checkpoint
              [999, -0.40, 1.0, 0.00, 0.0, 0.40, 200]])  # trivially safe (holds) -> excluded
    ep, ann, reason = pls_choice(t, rule_cum_dose=500.0)
    assert ep == 749 and reason.startswith("feasible")
    assert bool(ann.set_index("episode").loc[999, "pls_trivial"]) and not ann.set_index("episode").loc[249,
                                                                                                    "pls_feasible"]
    t2 = _tab([[249, -0.5, 6, 0.30, 1.0, 0.0, 480], [499, -0.6, 5, 0.20, 0.9, 0.0, 480],
               [749, -0.4, 5, 0.20, 0.8, 0.0, 480]])
    assert pls_choice(t2, 500.0)[0] == 749  # fallback: smallest share, then smaller excess
    assert historical_choice(t, 10.0) == 999 and historical_choice(t, 4.0) == 999
    t3 = _tab([[249, -0.5, 4.5, 0, 0, 0, 400], [499, -0.4, 3.9, 0, 0, 0, 400]])
    assert historical_choice(t3, 4.0) == 499


def test_evaluation_plan_and_counterfactual_specs(tmp_path):
    for s, (p, h) in enumerate(((749, 2749), (999, 999))):
        d = tmp_path / f"seed_{s}"
        d.mkdir()
        (d / "selection_choice.json").write_text(json.dumps({"pls_episode": p, "historical_episode": h}))
    main, last, hist = arm_specs(tmp_path, "g", "lexmarl")
    assert [m["ckpt"] for m in main] == ["ep_0749", "ep_0999"] and len(hist) == 1 and hist[0]["group"] == "g@hist"
    assert len(arm_specs(tmp_path, "g", "historical", primary="historical")[2]) == 2
    cf = counterfactual_specs(tmp_path, "g", "lmatd3")
    assert set(cf) == {"o_ceiling", "x_100", "x_rule", "x_grid"} and cf["x_grid"][1] == ["clean"]
    assert ckpt_path("r", "ep_0749").as_posix() == "r/snapshots/ep_0749.pt"


# ---------------------------------------------------------------------------------------------------- counterfactuals
def test_specialist_replacements():
    lr = ma("lmatd3")
    o = obs_batch(1, 16)[0]
    p = LexMarlPolicy(lr, "o", o_mode="ceiling")
    d = p.act(StubEnv(o))[0]
    assert d == pytest.approx(p.records[0]["mx_ceiling"]) and p.records[0]["mx_frac"] == 1.0
    p = LexMarlPolicy(lr, "x", x_mode="fixed100")
    p.act(StubEnv(o))
    assert p.records[0]["mx_ceiling"] == pytest.approx(100.0)
    with pytest.raises(ValueError):
        LexMarlPolicy(lr, "x", x_mode="rule")


def test_rule_ceiling_follows_the_tuned_rule():
    spec = {"kind": "lexmarl", "run": None, "ckpt": "best", "name": "x", "group": "x", "x_mode": "rule"}
    from oncorl.v2rl.contrib.lexmarl import evaluate as ev

    lr = ma("lmatd3")
    ev._CACHE[("lexmarl", None, "best")] = lr
    out, visits = run_task((BASE, spec, "selection", "clean", 0))
    rule_out, rule_visits = run_task((BASE, {"kind": "rule", "params": rule_params(), "name": "r", "group": "r"},
                                      "selection", "clean", 0))
    assert visits[0]["mx_ceiling"] == pytest.approx(rule_visits[0]["request"])  # first visit: same state
    assert all(v["request"] <= v["mx_ceiling"] + 1e-9 for v in visits)
    ev._CACHE.clear()


# ---------------------------------------------------------------------------------------------------- evaluation
def test_evaluation_refuses_test_and_audit_cohorts():
    spec = {"kind": "rule", "params": {"kind": "fixed", "dose": 50.0}, "name": "fixed_50", "group": "fixed_50"}
    for src in ("test", "audit"):
        with pytest.raises(ValueError):
            run_task((BASE, spec, src, "clean", 0))


@pytest.mark.requires_artifacts(f"{TD3_RUN}/best.pt", STORED_EVAL)
def test_adapter_reproduces_stored_original_td3_rows_exactly():
    stored = pd.read_csv(STORED_EVAL)
    stored = stored[(stored.policy == "td3_clean_k10/seed_0") & (stored.source == "report")]
    spec = {"kind": "historical", "run": TD3_RUN, "ckpt": "best", "name": "td3_clean_k10/seed_0",
            "group": "td3_clean_k10", "seed": 0}
    for noise in ("clean", "medium"):
        for idx in (0, 11, 52):
            out, visits = run_task((BASE, spec, "report", noise, idx))
            row = stored[(stored.noise == noise) & (stored.patient_id == out["patient_id"]) &
                         (stored.anc_set == out["anc_set"])]
            assert len(row) == 1
            for col in ("tumour_control", "dsn_days", "cum_dose", "anc_nadir", "n_doses", "forced_holds"):
                assert float(row[col].iloc[0]) == float(f"{out[col]:.6g}")
            again, _ = run_task((BASE, spec, "report", noise, idx))
            assert pd.Series(again).equals(pd.Series(out))


# ---------------------------------------------------------------------------------------------------- training
@pytest.mark.parametrize("name", ("lmatd3_clean", "lmatd3_noise", "sdc_clean", "lex_noise"))
def test_smoke_training_end_to_end(name, tmp_path):
    c = smoke(name)
    res = train(c, 0, tmp_path / name, log=lambda m: None)
    run = tmp_path / name
    for f in ("best.pt", "last.pt", "last_buffer.npz", "episodes.csv", "updates.csv", "selection.csv",
              "trainer_state.json", "lexmarl_config.yaml", "snapshots/ep_0005.pt", "snapshots/ep_0011.pt"):
        assert (run / f).exists(), f
    ep = pd.read_csv(run / "episodes.csv")
    assert len(ep) == 12 and res["episode"] == 12
    num = ep.select_dtypes("number")
    assert np.isfinite(num.values).all()
    if c.train_noise == "clean":
        assert set(ep.noise_level) == {"clean"}
    else:
        assert list(ep.noise_level) == [training_level(0, e, c.noise_levels) for e in range(12)]
    sel = pd.read_csv(run / "selection.csv")
    assert {"sel_viol_share", "sel_req_hold_share", "sel_cum_dose"} <= set(sel.columns)
    if c.arm != "lex":
        assert (ep.mean_request <= ep.mean_ceiling + 1e-6).all()
        assert (ep[ep.warmup].mean_ceiling == 100.0).all()
        upd = pd.read_csv(run / "updates.csv")
        assert (upd.x_grad_norm.dropna() > 0).all() and (upd.o_grad_norm.dropna() > 0).all()
        kind = "lexmarl"
    else:
        kind = "anc_first"
    spec = {"kind": kind, "run": str(run), "ckpt": "ep_0011", "name": f"{name}/seed_0", "group": name, "seed": 0}
    for noise in ("clean", "medium"):
        out, visits = run_task((BASE, spec, "selection", noise, 0))
        again, visits2 = run_task((BASE, spec, "selection", noise, 0))
        assert pd.Series(out).equals(pd.Series(again)) and pd.DataFrame(visits).equals(pd.DataFrame(visits2))
        assert 7 * sum(v["cost"] for v in visits) == pytest.approx(out["dsn_days"], abs=1e-9)
        for v in visits:
            assert 0.0 <= v["dose"] <= 100.0
            if v["anc_visit_measured"] < 1.5:
                assert v["held"] and v["dose"] == 0.0  # mandatory hold applied
            if kind == "lexmarl":
                assert v["request"] == pytest.approx(v["mx_request"], abs=1e-9)
                assert v["request"] <= v["mx_ceiling"] + 1e-9


def test_resume_is_bit_identical(tmp_path):
    c = smoke("lmatd3_noise")
    train(c, 1, tmp_path / "full", log=lambda m: None)
    train(c, 1, tmp_path / "part", log=lambda m: None, stop_after_episodes=6)
    train(c, 1, tmp_path / "part", resume=True, log=lambda m: None)
    a = pd.read_csv(tmp_path / "full" / "episodes.csv").drop(columns=["elapsed_s"])
    b = pd.read_csv(tmp_path / "part" / "episodes.csv").drop(columns=["elapsed_s"])
    pd.testing.assert_frame_equal(a, b)
    la, lb = LexMatd3Learner.load(tmp_path / "full" / "last.pt"), LexMatd3Learner.load(tmp_path / "part" / "last.pt")
    for m in ("actor_x", "actor_o", "qt1", "qc1", "phat"):
        for p, q in zip(getattr(la, m).parameters(), getattr(lb, m).parameters()):
            assert torch.equal(p, q)


def test_lx_through_the_new_trainer_equals_the_anc_first_trainer(tmp_path):
    new = smoke("lex_clean")
    old = load_arm_config("configs/anc_first/lex_k10.yaml", {"base_overrides": SMOKE, "batch_size": 32})
    train(new, 2, tmp_path / "new", log=lambda m: None)
    af_train(old, 2, tmp_path / "old", log=lambda m: None)
    a = pd.read_csv(tmp_path / "new" / "episodes.csv")
    b = pd.read_csv(tmp_path / "old" / "episodes.csv")
    common = [c for c in b.columns if c in a.columns and c != "elapsed_s"]
    pd.testing.assert_frame_equal(a[common], b[common])
    sa, sb = pd.read_csv(tmp_path / "new" / "selection.csv"), pd.read_csv(tmp_path / "old" / "selection.csv")
    for col in ("sel_tumour_control", "sel_dsn", "sel_viol_share", "sel_score", "episode"):
        assert np.array_equal(sa[col].to_numpy(), sb[col].to_numpy()), col
    la, lb = AncFirstLearner.load(tmp_path / "new" / "last.pt"), AncFirstLearner.load(tmp_path / "old" / "last.pt")
    for m in ("actor", "qt1", "qx1", "phat"):
        for p, q in zip(getattr(la, m).parameters(), getattr(lb, m).parameters()):
            assert torch.equal(p, q)
    snap = AncFirstLearner.load(tmp_path / "new" / "snapshots" / "ep_0011.pt")
    for p, q in zip(snap.actor.parameters(), la.actor.parameters()):
        assert torch.equal(p, q)


def test_frozen_trainer_in_chunks_equals_an_uninterrupted_run(tmp_path):
    from oncorl.v2rl.train import train as frozen_train

    over = {**SMOKE, "agent.batch_size": 32}
    frozen_train(load_experiment("configs/lexmarl/td3_k4.yaml", over), 0, tmp_path / "full", log=lambda m: None)
    train_chunked("configs/lexmarl/td3_k4.yaml", 0, tmp_path / "chunk", log=lambda m: None, overrides=over)
    a = pd.read_csv(tmp_path / "full" / "episodes.csv").drop(columns=["elapsed_s"])
    b = pd.read_csv(tmp_path / "chunk" / "episodes.csv").drop(columns=["elapsed_s"])
    pd.testing.assert_frame_equal(a, b)
    la, lb = load_learner(tmp_path / "full" / "last.pt"), load_learner(tmp_path / "chunk" / "last.pt")
    for p, q in zip(la.actors.parameters(), lb.actors.parameters()):
        assert torch.equal(p, q)
    assert (tmp_path / "chunk" / "snapshots" / "ep_0005.pt").exists()
    assert (tmp_path / "chunk" / "snapshots" / "ep_0011.pt").exists()
    sa, sb = pd.read_csv(tmp_path / "full" / "selection.csv"), pd.read_csv(tmp_path / "chunk" / "selection.csv")
    pd.testing.assert_frame_equal(sa, sb)


def test_titration_rule_policy_is_resettable_for_the_rule_ceiling():
    p = make_policy(rule_params())
    p.dose = 10.0
    p.reset()
    assert p.dose == rule_params()["start"]
