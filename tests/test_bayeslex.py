"""Gates of the Bayesian-informed lexicographic TD3 study (docs/research/bayes_lex_specification.md).

Research only; simulated patients. Passing these tests establishes software correctness of the study tooling:
patient sets and the test-cohort guard, the exactness of the de-duplicated filter, the leave-one-out prior, the
causality and measured-only provenance of the belief features, the learners' unchanged architecture, the bit-for-bit
reproduction of the historical base-arm runs, resumability, the frontier grid and the replica-rule equivalence. They
never establish clinical validity.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl import cohorts as C
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner
from oncorl.v2rl.contrib.bayeslex import belief as B
from oncorl.v2rl.contrib.bayeslex import frontier as FR
from oncorl.v2rl.contrib.bayeslex import learners as L
from oncorl.v2rl.contrib.bayeslex import patients as P
from oncorl.v2rl.contrib.bayeslex import policy as PO
from oncorl.v2rl.contrib.bayeslex import train as T
from oncorl.v2rl.contrib.extbench import diagnostics as XD
from oncorl.v2rl.contrib.extbench import mcts as M
from oncorl.v2rl.contrib.extbench import rules as XR
from oncorl.v2rl.contrib.lexmarl.config import load_config
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.env import DosingEnv, obs_layout
from oncorl.v2rl.observation import MeasuredView
from oncorl.v2rl.rollout import run_episode

BASE = "configs/v2rl/pilot.yaml"
LXN_RUN = Path("results/studies/lexmarl_k10/runs/lex_noise_k10/seed_0/episodes.csv")
TD3_RUN = Path("results/v2rl/pilot/td3_clean_k10/seed_0/episodes.csv")


def _exp():
    return load_experiment(BASE)


def _views(set_name="dev", idx=0, noise="medium", dose_fn=None):
    """Measured views of one episode played by the S21 comparator rule (or ``dose_fn(view)``)."""
    exp = _exp()
    key = P.keys(exp, set_name, noise)[idx]
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    rule = XR.TitrateTheta(**XR.parse_group(XR.comparator_group()))
    rule.reset()
    views, done = [], False
    while not done:
        v = MeasuredView.from_env(env)
        views.append(v)
        d = dose_fn(v) if dose_fn else rule.act_observed(v)[0]
        _, _, done, _ = env.step(d)
    return views, key


# ------------------------------------------------------------------------------------------------ patient sets
def test_patient_sets_and_test_cohort_guard(tmp_path):
    exp = _exp()
    assert (C.LEDGER[P.TEST_INDEX].name, C.LEDGER[P.TEST_INDEX].drawn) == (P.TEST_NAME, P.TEST_N)
    assert P.TEST_INDEX not in (2, 11)
    with pytest.raises(P.FreezeError):
        P.test_keys(exp, "medium", freeze_file=tmp_path / "missing.json")
    with pytest.raises(C.CohortError):
        C.draw_validated(2, "test", 1)
    sets = {s: {k.draw.patient_id for k in P.keys(exp, s, "clean")} for s in ("tune", "selection", "dev",
                                                                            "validation")}
    assert len(P.keys(exp, "tune", "clean")) == 800 and all(p.startswith("train") for p in sets["tune"])
    assert not sets["selection"] & sets["dev"] and not sets["dev"] & sets["validation"]


def test_prior_is_training_patients_disjoint_from_evaluation_and_tuning():
    ids = B.prior_patient_ids()
    assert len(ids) == 1000 and all(i.startswith("train-") for i in ids)
    nums = {int(i.split("-")[1]) for i in ids}
    assert nums == set(range(*M.PRIOR_RANGE))
    assert not nums & set(range(*P.TUNE_PATIENTS))  # rule tuning uses other training patients


# ------------------------------------------------------------------------------------------------ the filter
def test_dedup_belief_is_bit_identical_to_the_verified_filter():
    views, _ = _views(idx=3)
    ref = M.ParticleBelief(np.random.default_rng(np.random.SeedSequence(5, spawn_key=(91,))))
    pol = M.MaierMCTSPolicy.__new__(M.MaierMCTSPolicy)
    pol.p, pol.belief, pol.last_visit, pol.last_dose = {"mode": "darl"}, ref, None, 0.0
    tr = B.BeliefTracker()
    tr.reset(5)
    for v in views:
        pol._assimilate(v)
        pol.last_visit = v.t
        tr.observe(v)
        b = tr.belief
        assert np.array_equal(b.S, ref.S) and np.array_equal(b.logw, ref.logw) and np.array_equal(b.idx, ref.idx)
    assert b.ess_log == ref.ess_log and b.n_resample == ref.n_resample >= 1


def test_leave_one_out_prior_excludes_exactly_the_training_patient():
    ids = B.prior_patient_ids()
    pid = ids[123]
    b = B.DedupBelief(np.random.default_rng(0), exclude_patient_id=pid)
    w = b.weights()
    assert b.excluded == 4 and np.all(w[ids == pid] == 0.0) and np.isclose(w[ids != pid].sum(), 1.0)
    assert B.DedupBelief(np.random.default_rng(0), exclude_patient_id="train-00001").excluded == 0
    b.assimilate_baseline(3.0)
    b.advance(75.0, [7.0, 14.0, 21.0], set(), {7.0: 1.0, 14.0: 2.0, 21.0: 3.0}, {}, 1.0)
    rows, _, _ = b.distinct()
    assert not set(ids[rows]) & {pid}  # never resampled back


def test_prediction_kernel_equals_the_reference_forced_step():
    PA, PHI, GAM, OK, OS = M.population(*M.PRIOR_RANGE)
    consts = M.env_consts()
    rows = np.array([0, 17, 401, 999])
    S = np.stack([F.init_state(PA[r]) for r in rows])
    for i, r in enumerate(rows):  # advance two of them through a first course so states differ from baseline
        if i % 2:
            XD._forced_step(S[i], PA[r], PHI[r], GAM[r], OK[r], OS[r], 80.0, consts)
    mn, sv = B._predict_rows(S, np.arange(4), rows, (50.0, 100.0))
    for i, r in enumerate(rows):
        for k, d in enumerate((50.0, 100.0)):
            s = S[i].copy()
            sev0 = s[F.SEVERE]
            m = XD._forced_step(s, PA[r], PHI[r], GAM[r], OK[r], OS[r], d, consts)
            assert mn[i, k] == m and sv[i, k] == (s[F.SEVERE] - sev0) * 0.25


def test_baseline_cache_equals_the_kernel():
    PA = M.population(*M.PRIOR_RANGE)[0]
    tab = B.prior_tables()
    rows = np.array([3, 250, 777])
    S0 = np.stack([F.init_state(PA[r]) for r in rows])
    mn, sv = B._predict_rows(S0, np.arange(3), rows, B.REF_DOSES)
    assert np.array_equal(mn, tab["t0_min"][rows]) and np.array_equal(sv, tab["t0_sev"][rows])


# ------------------------------------------------------------------------------------------------ causality / leakage
def test_features_are_causal_and_reproducible_from_the_measured_record():
    views, _ = _views(idx=7)
    tr = B.BeliefTracker()
    tr.reset(11)
    inc = [tr.observe(v) for v in views]
    assert all(f.shape == (B.N_FEATURES,) and np.all(np.isfinite(f)) for f in inc)
    for k in (0, 2, len(views) - 1):  # a fresh tracker fed only views 0..k gives the same features at k
        t2 = B.BeliefTracker()
        t2.reset(11)
        for v in views[: k + 1]:
            f = t2.observe(v)
        assert np.array_equal(f, inc[k])
    assert inc[0][B.FEATURES.index("bel_dsn_past_frac")] == 0.0


def test_tracker_refuses_future_measurements_and_out_of_order_visits():
    views, _ = _views(idx=1)
    tr = B.BeliefTracker()
    tr.reset(0)
    tr.observe(views[0])
    with pytest.raises(AssertionError):
        tr.observe(views[0])
    v = views[1]
    bad = dataclasses.replace(v, labs=v.labs + (dataclasses.replace(v.labs[-1], day=v.t + 7.0),))
    t2 = B.BeliefTracker()
    t2.reset(0)
    t2.observe(views[0])
    with pytest.raises(AssertionError):
        t2.observe(bad)


def test_tracker_never_individualises_a_patient(monkeypatch):
    """After the population prior is built, observing an episode calls no patient-specific simulator constructor:
    the belief cannot read the true patient's parameters."""
    views, _ = _views(idx=5)
    B.prior_tables()
    from oncorl.pmx import population as pop
    from oncorl.v2rl.contrib.rootcause import fastsim

    def boom(*a, **k):
        raise AssertionError("patient-specific simulator access from the belief")

    monkeypatch.setattr(pop, "individualize", boom)
    monkeypatch.setattr(pop, "draw_patient", boom)
    monkeypatch.setattr(fastsim, "fast_patient", boom)
    tr = B.BeliefTracker()
    tr.reset(3)
    for v in views:
        tr.observe(v)
    tr.predict_dose(60.0)


def test_policy_seed_and_actions_depend_on_measured_information_only():
    exp = _exp()
    key = P.keys(exp, "dev", "medium")[2]
    lr = L.BayesLexLearner(load_config("configs/lexmarl/lex_noise_k10.yaml").arm_config(), 0)
    pol = PO.BayesAgentPolicy(lr, "BLX", "lex")
    env = DosingEnv(exp.env, exp.reward)
    out1, _ = run_episode(env, pol, key, exp.noise.master_seed, 10.0)
    f1 = [r for r in pol.records]
    out2, _ = run_episode(env, pol, key, exp.noise.master_seed, 10.0)
    assert out1["tumour_control"] == out2["tumour_control"] and f1 == pol.records  # deterministic per key
    assert set(f1[0]) == {"request_policy", *B.FEATURES}


# ------------------------------------------------------------------------------------------------ learners
def test_augmented_learners_keep_the_frozen_architecture():
    cfg = load_config("configs/lexmarl/lex_noise_k10.yaml").arm_config()
    base, bay = AncFirstLearner(cfg, 3), L.BayesLexLearner(cfg, 3)
    assert base.obs_dim == 27 and bay.obs_dim == 27 + B.N_FEATURES
    assert L.BAYES_LAYOUT.features[:27] == obs_layout("base").features and bay.i_time == base.i_time
    for n in ("actor", "qt1", "qx1", "phat"):
        sb = [p.shape for p in getattr(base, n).parameters()]
        sa = [p.shape for p in getattr(bay, n).parameters()]
        assert sb[1:] == sa[1:] and sa[0][1] == sb[0][1] + B.N_FEATURES  # only the input layer is wider
    assert obs_layout("base").dim == 27  # the frozen layout itself is unchanged after construction
    exp = _exp()
    t = L.BayesTD3Learner(exp.agent, 3)
    assert t.obs_dim == 43 and t.critic_in_dim == 44


def test_checkpoints_roundtrip(tmp_path):
    cfg = load_config("configs/lexmarl/lex_noise_k10.yaml").arm_config()
    lr = L.BayesLexLearner(cfg, 1)
    lr.save(tmp_path / "a.pt")
    lr2 = L.BayesLexLearner.load(tmp_path / "a.pt")
    o = np.random.default_rng(0).normal(size=(5, 43)).astype(np.float32)
    assert torch.equal(lr.actor(torch.as_tensor(o)), lr2.actor(torch.as_tensor(o)))
    t = L.BayesTD3Learner(_exp().agent, 1)
    t.save(tmp_path / "b.pt")
    t2 = L.load_td3(tmp_path / "b.pt")
    assert type(t2) is L.BayesTD3Learner and torch.equal(t.actions(torch.as_tensor(o)), t2.actions(torch.as_tensor(o)))


# ------------------------------------------------------------------------------------------------ training loops
def _compare(a: pd.DataFrame, b: pd.DataFrame, n: int):
    for c in ("patient_id", "anc_set", "tumour_control", "dsn_days", "cum_dose", "mean_request"):
        assert a[c].iloc[:n].tolist() == b[c].iloc[:n].tolist(), c


@pytest.mark.skipif(not LXN_RUN.exists() or not TD3_RUN.exists(), reason="historical run artifacts not present")
@pytest.mark.parametrize("arm,noise,ref", [("lex", "mixture", LXN_RUN), ("td3", "clean", TD3_RUN)])
def test_base_arms_reproduce_the_historical_runs_bit_for_bit(tmp_path, arm, noise, ref):
    n = 104  # 100 warm-up episodes + 4 learning episodes
    T.train(T.RunConfig(arm=arm, group="repro", bayes=False, train_noise=noise), 0, tmp_path, log=lambda *a: None,
            stop_after_episodes=n)
    _compare(pd.read_csv(tmp_path / "episodes.csv"), pd.read_csv(ref), n)


SMALL = {"train.warmup_episodes": 2, "train.eval_every_episodes": 3, "train.checkpoint_every_episodes": 3,
         "train.selection_patients": 1, "train.episodes": 6, "agent.batch_size": 16}


@pytest.mark.parametrize("arm", ["td3", "lex"])
def test_bayesian_runs_resume_bit_for_bit(tmp_path, arm):
    rc = T.RunConfig(arm=arm, group="resume", bayes=True, base_overrides=SMALL)
    T.train(rc, 2, tmp_path / "a", log=lambda *a: None)
    T.train(rc, 2, tmp_path / "b", log=lambda *a: None, stop_after_episodes=3)
    T.train(rc, 2, tmp_path / "b", resume=True, log=lambda *a: None)
    ea, eb = (pd.read_csv(tmp_path / x / "episodes.csv") for x in "ab")
    keep = [c for c in ea.columns if c not in ("elapsed_s", "bel_filter_s")]
    pd.testing.assert_frame_equal(ea[keep], eb[keep])
    sa = pd.read_csv(tmp_path / "a" / "selection.csv")
    sb = pd.read_csv(tmp_path / "b" / "selection.csv")
    pd.testing.assert_frame_equal(sa, sb)
    assert (ea.bel_excluded >= 0).all() and (ea.bel_filter_s > 0).all()


# ------------------------------------------------------------------------------------------------ frontier
def test_frontier_grid_names_and_replica_equivalence():
    g = FR.grid()
    assert len(g) == 675 and len(set(g)) == 675 and set(XR.frontier_groups()) <= set(g)
    assert FR.rule_params("T_s40_d20_u10_th1.5_f10") == {"start": 40.0, "down": 20.0, "up": 10.0, "theta": 1.5,
                                                          "floor": 10.0}
    exp = _exp()
    keys = P.keys(exp, "dev", "medium")[:6]
    for name in ("T_s30_d10_u10_th1.5_f10", "T_s90_d30_u20_th1.5"):
        rep = FR.simulate(name, keys, exp)
        env = DosingEnv(exp.env, exp.reward)
        for k, r in zip(keys, rep):
            out, _ = run_episode(env, XR.TitrateTheta(**FR.rule_params(name)), k, exp.noise.master_seed, 10.0)
            assert math.isclose(out["tumour_control"], r["tumour_control"], rel_tol=0, abs_tol=1e-9)
            assert out["dsn_days"] == r["dsn_days"]


def test_frontier_selection_and_coverage_rules():
    tuned = pd.DataFrame({"group": ["a", "b", "c", "d"], "tc": [0.1, 0.3, 0.2, 0.5], "dsn": [0.4, 2.0, 1.0, 9.0],
                          "viol": [0.0, 0.05, 0.02, 0.3]})
    sk, sa = FR.select(tuned, kappas=(0.5, 1.0, 2.0, 10.0), alphas=(0.02, 0.1, 0.5))
    assert sk.group.tolist() == ["a", "c", "b", "d"] and sa.group.tolist() == ["c", "b", "d"]
    cov = FR.coverage(pd.DataFrame({"group": list("abcd"), "dsn": [0.8, 1.5, 4.0, 15.5]}))
    assert cov["span_ok"] and not cov["gaps_ok"] and cov["bad_gaps"] == [(1.5, 4.0), (4.0, 15.5)]


def test_pareto_boundary_and_shadow_belief_leave_decisions_untouched():
    from oncorl.v2rl.contrib.bayeslex import analysis as A

    pts = pd.DataFrame({"viol": [0.0, 0.1, 0.05, 0.3, 0.2], "tumour_control": [0.0, 0.2, 0.25, 0.4, 0.1]},
                       index=list("abcde"))
    assert A.pareto(pts, "viol", "tumour_control") == ["a", "c", "d"]
    exp = _exp()
    key = P.keys(exp, "dev", "medium")[4]
    env = DosingEnv(exp.env, exp.reward)
    rule = XR.TitrateTheta(**XR.parse_group(XR.comparator_group()))
    plain, _ = run_episode(env, rule, key, exp.noise.master_seed, 10.0)
    shadow = PO.ShadowBelief(XR.TitrateTheta(**XR.parse_group(XR.comparator_group())))
    out, _ = run_episode(env, shadow, key, exp.noise.master_seed, 10.0)
    assert out["tumour_control"] == plain["tumour_control"] and out["dsn_days"] == plain["dsn_days"]
    assert len(shadow.records) == out["n_visits"]
