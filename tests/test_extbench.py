"""Gates of the external literature benchmark (docs/research/external_benchmark_specification.md).

Research only; simulated patients. Passing these tests establishes software correctness of the benchmark tooling
(patient sets, information parity, rule equivalence, statistics, recurrent sequence handling, Bayesian updates, tree
search, optimal control), never clinical validity.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl import cohorts as C
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.extbench import evaluate as E
from oncorl.v2rl.contrib.extbench import mcts as M
from oncorl.v2rl.contrib.extbench import optctrl as O
from oncorl.v2rl.contrib.extbench import patients as P
from oncorl.v2rl.contrib.extbench import rtd3 as R
from oncorl.v2rl.contrib.extbench import rules as RU
from oncorl.v2rl.contrib.extbench import stats as ST
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set
from oncorl.v2rl.policies import ANCTitrate, ObservedPolicy
from oncorl.v2rl.rollout import run_episode

BASE = "configs/v2rl/pilot.yaml"


def _exp():
    return load_experiment(BASE)


# ------------------------------------------------------------------------------------------------ patient sets
def test_patient_sets_equal_the_historical_sets_and_heldout_is_guarded(tmp_path):
    exp = _exp()
    for s, h in P.HISTORICAL_SOURCE.items():
        a = P.keys(exp, s, "medium")
        b = historical_patient_set(h, exp).keys(exp, "medium")
        assert [(k.draw.patient_id, k.anc_set, k.replicate) for k in a] == \
               [(k.draw.patient_id, k.anc_set, k.replicate) for k in b]
    assert C.LEDGER[P.HELDOUT_INDEX].name == P.HELDOUT_NAME and C.LEDGER[P.HELDOUT_INDEX].drawn == P.HELDOUT_N
    with pytest.raises(P.FreezeError):
        P.heldout_keys(exp, "medium", freeze_file=tmp_path / "missing.json")
    with pytest.raises(C.CohortError):
        C.draw_validated(2, "test", 1)  # the ledger's test cohort stays unbuildable
    sets = {s: {k.draw.patient_id for k in P.keys(exp, s, "clean")} for s in ("tune", "selection", "dev",
                                                                            "validation")}
    assert not sets["selection"] & sets["dev"] and not sets["dev"] & sets["validation"]
    assert not sets["selection"] & sets["validation"] and all(p.startswith("train") for p in sets["tune"])


def test_construction_ranges_are_disjoint_training_patients():
    ranges = [(0, 100), (200, 450), M.PRIOR_RANGE, M.OFFLINE_RANGE]
    for i, a in enumerate(ranges):
        for b in ranges[i + 1:]:
            assert max(a[0], b[0]) >= min(a[1], b[1])


# ------------------------------------------------------------------------------------------------ rule
def test_titrate_theta_equals_ancti_trate_and_the_replica():
    exp = _exp()
    keys = historical_patient_set("confirm", exp).keys(exp, "medium")[:8]
    env = DosingEnv(exp.env, exp.reward)
    for k in keys:
        a, _ = run_episode(env, RU.TitrateTheta(90, 30, 20, 1.0), k, exp.noise.master_seed)
        b, _ = run_episode(env, ANCTitrate(90, 30, 20), k, exp.noise.master_seed)
        assert a["tumour_control"] == b["tumour_control"] and a["dsn_days"] == b["dsn_days"]
        c, _ = run_episode(env, RU.TitrateTheta(90, 30, 20, 1.5), k, exp.noise.master_seed)
        fp = F.fast_patient(k.draw, k.anc_set, exp.env.ozawa_circ0)
        r = F.simulate_rule(fp, F.RULE_TITRATE, (90.0, 30.0, 20.0, 25.0, 1.5), k.noise(exp.noise.master_seed))
        assert abs(c["tumour_control"] - r["tumour_control"]) < 1e-12 and c["dsn_days"] == r["dsn_days"]
    assert RU.parse_group("T_s90_d30_u20_th1.5") == {"start": 90.0, "down": 30.0, "up": 20.0, "theta": 1.5,
                                                      "floor": 25.0}


# ------------------------------------------------------------------------------------------------ statistics
def _toy_episodes(seed=0):
    rng = np.random.default_rng(seed)
    pats = [f"p{i:03d}" for i in range(30)]
    rows = []
    for g, (tc0, ds0) in {"F1": (0.1, 4), "F2": (0.3, 9), "F3": (0.45, 15)}.items():
        for p in pats:
            for a in ("A", "B"):
                rows.append({"group": g, "seed": -1, "patient_id": p, "anc_set": a,
                             "tumour_control": tc0 + rng.normal(0, .05), "dsn_days": max(0, ds0 + rng.normal(0, 2))})
    for s in range(5):
        for p in pats:
            for a in ("A", "B"):
                rows.append({"group": "X", "seed": s, "patient_id": p, "anc_set": a,
                             "tumour_control": 0.35 + 0.02 * s + rng.normal(0, .05),
                             "dsn_days": max(0, 8 + rng.normal(0, 2))})
    return pd.DataFrame(rows)


def test_benchmark_statistics_equal_the_canonical_method():
    from oncorl.v2rl.stats import Panel, bootstrap, seed_t

    ep = _toy_episodes()
    d = ST.design({"X": "X"}, {"X": "x"}, [("X", "D")], ["F1", "F2", "F3"], "F2")
    p = Panel(ep, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        canon = bootstrap(p, 200).set_index("metric")
        point, R_ = ST.boot_replicates(p, 200)
        for m in ("X:adj", "X:tc", "X-D:adj"):
            assert np.isclose(np.nanpercentile(R_[m], 2.5), canon.loc[m, "boot_lo"])
            assert np.isclose(np.nanpercentile(R_[m], 97.5), canon.loc[m, "boot_hi"])
        t_rule = seed_t(p, "X", "D", "adj")
        # deterministic comparator replicated over the five seed labels in its own family == one-sample t vs rule
        det = ST.replicate_deterministic(ep[ep.group == "F2"].assign(group="DET"), range(5))
        d2 = ST.design({"X": "X", "DET": "DET"}, {"X": "x", "DET": "det"}, [("X", "DET")], ["F1", "F2", "F3"], "F2")
        p2 = Panel(pd.concat([ep, det]), d2)
        t_det = ST.seed_interval(p2, "X", "DET", "adj", 0.95)
    assert np.isclose(t_det["t_lo"], t_rule["t_lo"]) and np.isclose(t_det["t_hi"], t_rule["t_hi"])
    assert ST.call(0.01, 0.1, 0.02, 0.2, (0, 0), (0, 0)).label == "superior"
    assert ST.call(-0.1, -0.01, -0.2, -0.02, (0, 0), (0, 0)).label == "inferior"
    assert ST.call(-0.03, 0.03, -0.02, 0.02, (-0.02, 0.02), (-0.01, 0.01)).label == "equivalent"
    assert ST.call(-0.03, 0.08, -0.02, 0.02, (-0.02, 0.07), (-0.01, 0.01)).label == "inconclusive"


def test_comparator_rule_has_zero_adj_on_its_own_frontier():
    from oncorl.v2rl.stats import Panel

    ep = _toy_episodes(1)
    det = ST.replicate_deterministic(ep[ep.group == "F2"].assign(group="DET"), range(5))
    p = Panel(pd.concat([ep, det]), ST.design({"DET": "DET"}, {"DET": "det"}, [("DET", "D")], ["F1", "F2", "F3"],
                                              "F2"))
    assert abs(p.metrics()["DET:adj"]) < 1e-12


# ------------------------------------------------------------------------------------------------ recurrent TD3
def test_recurrent_policy_is_causal_and_resets():
    torch.manual_seed(0)
    L = R.RTD3Learner(R.RTD3Config(), 0, 27)
    obs = torch.randn(1, 6, 27)
    prev = torch.rand(1, 6, 1) * 2 - 1
    a1, _ = L.actor(obs, prev)
    obs2, prev2 = obs.clone(), prev.clone()
    obs2[:, 4:] += 5.0
    prev2[:, 4:] -= 1.0
    a2, _ = L.actor(obs2, prev2)
    assert torch.allclose(a1[:, :4], a2[:, :4]) and not torch.allclose(a1[:, 4:], a2[:, 4:])
    # step-wise acting equals the sequence forward pass (same hidden-state handling)
    st, prev_a, outs = None, 0.0, []
    seq_prev = torch.zeros(1, 6, 1)
    for t in range(6):
        a, st = L.step(obs[0, t].numpy(), prev_a, st, explore=False)
        outs.append(a)
        if t + 1 < 6:
            seq_prev[0, t + 1, 0] = a
        prev_a = a
    a_seq, _ = L.actor(obs, seq_prev)
    assert np.allclose(outs, a_seq[0, :, 0].detach().numpy(), atol=1e-6)
    pol = R.RecurrentPolicy(L, "r")
    pol.state, pol.prev = "junk", 0.7
    pol.reset()
    assert pol.state is None and pol.prev == 0.0


def test_episode_replay_pads_masks_and_shifts_actions():
    rep = R.EpisodeReplay(3, 10, 0)
    for n in (2, 4):
        rep.add({"obs": np.arange((n + 1) * 3, dtype=np.float32).reshape(n + 1, 3), "act": np.linspace(-1, 1, n),
                 "tumour": np.ones(n), "cost": np.zeros(n), "discount": np.ones(n), "done": np.r_[np.zeros(n - 1), 1],
                 "config": np.int64(1)})
    b = rep.sample(16)
    for i in range(16):
        n = int(b["mask"][i].sum())
        assert n in (2, 4)
        assert np.all(b["mask"][i, n:] == 0) and b["done"][i, n - 1, 0] == 1
        assert b["prev"][i, 0, 0] == 0 and np.allclose(b["prev"][i, 1:n + 1, 0], b["act"][i, :n, 0])
        assert np.all(b["obs"][i, n + 1:] == 0)


def test_recurrent_update_ignores_padded_steps():
    torch.manual_seed(0)
    L = R.RTD3Learner(R.RTD3Config(batch_episodes=2), 0, 3)
    rep = R.EpisodeReplay(3, 10, 0)
    rep.add({"obs": np.ones((3, 3), np.float32), "act": np.zeros(2, np.float32), "tumour": np.ones(2),
             "cost": np.zeros(2), "discount": np.ones(2), "done": np.array([0., 1.]), "config": np.int64(0)})
    rep.add({"obs": np.ones((5, 3), np.float32), "act": np.zeros(4, np.float32), "tumour": np.ones(4),
             "cost": np.zeros(4), "discount": np.ones(4), "done": np.array([0., 0., 0., 1.]), "config": np.int64(0)})
    b = rep.sample(2)
    b2 = {k: v.copy() for k, v in b.items()}
    pad = b2["mask"] == 0
    b2["tumour"][pad] = 1e6  # garbage in padded positions must not change the loss
    L2 = R.RTD3Learner(R.RTD3Config(batch_episodes=2), 0, 3)
    o1 = L.update(b, np.zeros(4))
    o2 = L2.update(b2, np.zeros(4))
    assert np.isclose(o1["critic_loss"], o2["critic_loss"])


def test_recurrent_checkpoint_roundtrip(tmp_path):
    L = R.RTD3Learner(R.RTD3Config(rnn="gru"), 3, 27)
    L.save(tmp_path / "x.pt", extra={"episode": 5})
    L2 = R.RTD3Learner.load(tmp_path / "x.pt")
    o = np.random.default_rng(0).normal(size=27)
    assert L.step(o, 0.1, None, False)[0] == L2.step(o, 0.1, None, False)[0] and L2.extra["episode"] == 5


# ------------------------------------------------------------------------------------------------ Bayesian DA + MCTS
def test_grade_thresholds_and_rewards():
    assert [M.grade(x) for x in (2.5, 2.0, 1.7, 1.2, 0.7, 0.3)] == [0, 0, 1, 2, 3, 4]
    assert list(M.GRADE_REWARD) == [-1, 1, 1, 1, -2]
    o = M.Objective("grade")
    assert np.allclose(o.returns([4, 1], None, None), [-2 + 0.5 * 1, 1])


def test_particle_filter_concentrates_on_the_generating_particle():
    rng = np.random.default_rng(0)
    b = M.ParticleBelief(rng)
    true = 37
    PA, PHI, GAM, OK, OS = M.population(*M.PRIOR_RANGE)
    S = F.init_state(PA[true])
    F.administer(S, PA[true], 80.0)
    labs = {}
    for d in (7.0, 14.0, 21.0):
        F.advance_days(S, PA[true], PHI[true], GAM[true], OK[true], OS[true], d)
        labs[d] = float(S[F.ANC0 + 4])
    ess0 = b.ess()
    b.advance(80.0, [7.0, 14.0, 21.0], set(), labs, {}, 1.0)
    w = b.weights()
    assert b.ess_log[-1] < ess0
    held = b.idx == true
    assert held.any() and w[held].sum() >= np.quantile(w, 0.99)  # the true particle is among the most likely
    assert np.isclose(w.sum(), 1.0) and b.M == 1000


def test_mcts_policy_uses_measured_information_only_and_plans_validly(tmp_path, monkeypatch):
    assert issubclass(M.MaierMCTSPolicy, ObservedPolicy)
    src = inspect.getsource(M.MaierMCTSPolicy)
    for forbidden in ("env.sim", "key.draw", "anc_visit_true", ".draw.", "noise("):
        assert forbidden not in src
    monkeypatch.setattr(M, "TABLES", tmp_path)
    t = M.OfflineTable(M.Objective("tc", 0.1))
    t.train(300, seed=1)
    assert () in t.Q and np.all(np.isfinite(t.Q[()])) and t.N[()].sum() > 0
    t.save(M.table_path("tc", 0.1, 300))
    M._TABLES.clear()
    pol = M.MaierMCTSPolicy({"objective": "tc", "mu": 0.1, "n_sim": 20, "offline_episodes": 300}, seed=0)
    exp = _exp()
    key = historical_patient_set("confirm", exp).keys(exp, "medium")[0]
    env = DosingEnv(exp.env, exp.reward)
    out, vis = run_episode(env, pol, key, exp.noise.master_seed)
    assert np.isfinite(out["tumour_control"]) and all(v["request"] in M.DOSES for v in vis)
    assert len(pol.records) == len(vis)


# ------------------------------------------------------------------------------------------------ optimal control
def test_nominal_plan_is_feasible_for_every_nominal_model():
    exp = _exp()
    plan = O.nominal_plan(10.0)
    for a in exp.env.anc_sets:
        fp = F.fast_patient(O.nominal_draw(), a, exp.env.ozawa_circ0)
        assert F.simulate_plan(fp, plan).dsn <= 10.0 + 1e-9
    assert plan.max() <= 100 and plan.min() >= 0


def test_ntnoc_returns_the_library_action_at_a_library_state():
    lib = pd.DataFrame({"o0": [0.0, 1.0, 2.0], "o1": [0.0, 0.0, 1.0], "request": [10.0, 50.0, 90.0]})
    pol = O.NTNOCPolicy(lib)

    class _Env:
        def __init__(self, o):
            self.o = o

        def observation(self, layout):
            return np.array(self.o)

    assert pol.act(_Env([1.0, 0.0]))[0] == 50.0 and pol.act(_Env([2.1, 0.9]))[0] == 90.0


# ------------------------------------------------------------------------------------------------ harness
_STORED = ("results/studies/lexmarl_k10/eval_parts/lex_noise/episodes.csv",
           "results/studies/lexmarl_k10/runs/lex_noise_k10/seed_3/snapshots/ep_1499.pt")


@pytest.mark.skipif(not all(__import__("pathlib").Path(p).is_file() for p in _STORED),
                    reason="gitignored champion checkpoints / stored evaluations not present (study manifest: "
                           "results/studies/lexmarl_k10/ARTIFACTS.sha256)")
def test_harness_reproduces_the_stored_champion_evaluation():
    stored = pd.read_csv("results/studies/lexmarl_k10/eval_parts/lex_noise/episodes.csv")
    spec = {"arm": "LXn", "kind": "anc_first", "run": "results/studies/lexmarl_k10/runs/lex_noise_k10/seed_3",
            "ckpt": "ep_1499", "seed": 3, "group": "lex_noise_k10"}
    new = pd.DataFrame([E.run_task((spec, "validation", "medium", i, None))[0] for i in range(6)])
    s = stored[(stored.group == "lex_noise_k10") & (stored.seed == 3) & (stored.source == "report") &
               (stored.noise == "medium")]
    m = new.merge(s, on=["patient_id", "anc_set"], suffixes=("", "_s"))
    assert len(m) == 6 and (m.tumour_control - m.tumour_control_s).abs().max() < 1e-5
    assert (m.dsn_days - m.dsn_days_s).abs().max() == 0


def test_oracle_reference_respects_its_budget_on_clean_episodes():
    spec = {"arm": "ORACLE", "kind": "oracle", "seed": -1}
    row, _ = E.run_task((spec, "dev", "clean", 0, None))
    assert row["dsn_days"] <= 10.0 + 1e-9


def test_observation_noise_is_coupled_across_policies_with_different_schedules():
    """Common random numbers: on a calendar day measured under both schedules, the multiplicative noise factor
    (measured / true ANC) is identical, whatever the doses."""
    exp = _exp()
    key = historical_patient_set("confirm", exp).keys(exp, "high")[3]
    env = DosingEnv(exp.env, exp.reward)
    _, va = run_episode(env, RU.TitrateTheta(100, 10, 0, 1.0), key, exp.noise.master_seed)
    _, vb = run_episode(env, RU.TitrateTheta(50, 20, 20, 2.0), key, exp.noise.master_seed)
    fa = {v["visit_day"]: v["anc_visit_measured"] / v["anc_visit_true"] for v in va}
    fb = {v["visit_day"]: v["anc_visit_measured"] / v["anc_visit_true"] for v in vb}
    common = sorted(set(fa) & set(fb))
    assert len(common) >= 2 and all(abs(fa[d] - fb[d]) < 1e-12 for d in common)
    assert any(abs(fa[d] - 1.0) > 1e-3 for d in common)  # noise is actually present at the 'high' level
