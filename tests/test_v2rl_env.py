"""OncoRL v2 RL environment: reward accounting, holds, hard-min execution, observations and noise."""

from __future__ import annotations

import math

import numpy as np
import pytest

from oncorl.v2rl.config import EnvSpec, Experiment, RewardSpec
from oncorl.v2rl.data import EpisodeKey, cohort, report_keys
from oncorl.v2rl.env import (
    JOINT_FEATURES,
    ONCOLOGY_FEATURES,
    ONCOLOGY_INDEX,
    SHARED_FEATURES,
    TOXICITY_FEATURES,
    TOXICITY_INDEX,
    DosingEnv,
)
from oncorl.v2rl.noise import NOISE_TABLE, NoiseRealization
from oncorl.v2rl.policies import FixedDose, baseline_policies
from oncorl.v2rl.rollout import run_episode

EXP = Experiment(name="t", output_dir="unused")
NOISE_SEED = EXP.noise.master_seed


SETS = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]


def key(i=0, anc_set="kloft_2006", level="clean", rep=0):
    if rep == 0:
        return report_keys(EXP, level)[4 * i + SETS.index(anc_set)]
    return EpisodeKey(cohort("validation", EXP.cohort_master_seed)[100 + i], anc_set, level, rep)


def make_env():
    return DosingEnv(EXP.env, EXP.reward)


def test_test_cohort_is_never_built():
    with pytest.raises(ValueError):
        cohort("test", EXP.cohort_master_seed)


@pytest.mark.parametrize("dose", [0.0, 55.0, 100.0])
def test_tumour_reward_telescopes_and_cost_matches_dsn(dose):
    env = make_env()
    out, visits = run_episode(env, FixedDose(dose), key(1), NOISE_SEED, 10.0)
    assert sum(v["tumour_r"] for v in visits) == pytest.approx(-out["log_ratio_d189"], abs=1e-12)
    assert sum(v["cost"] for v in visits) * EXP.reward.cost_unit_days == pytest.approx(out["dsn_days"], abs=1e-9)
    assert env.sim.time_days == pytest.approx(EXP.env.evaluation_day)  # fixed-day outcome, no early termination
    assert sum(v["dt_days"] for v in visits) == pytest.approx(189.0)


def test_discount_uses_interval_length():
    exp_r = RewardSpec(gamma_per_cycle=0.9)
    env = DosingEnv(EXP.env, exp_r)
    k = key(0)
    env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
    _, c, _, info = env.step(0.0)  # hold -> 7 days
    assert info["dt_days"] == 7.0 and c["discount"] == pytest.approx(0.9 ** (7 / 21))
    _, c, _, info = env.step(100.0)  # dose -> 21 days
    assert info["dt_days"] == 21.0 and c["discount"] == pytest.approx(0.9)


def test_hard_min_execution_matches_simulator_dose():
    env = make_env()
    k = key(2)
    env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
    rng = np.random.default_rng(0)
    done = False
    while not done:
        prop, cap = rng.uniform(0, 100, 2)
        n_before = len(env.sim.doses)
        _, _, done, info = env.step(prop, cap)
        assert info["request"] == pytest.approx(min(prop, cap))
        assert info["ceiling_binding"] == (cap < prop)
        if info["held"]:
            assert len(env.sim.doses) == n_before and info["dose"] == 0.0
        else:
            assert env.sim.doses[-1].dose_mg_m2 == pytest.approx(min(prop, cap))
            assert info["dose"] >= EXP.env.min_administered_dose


def test_out_of_range_or_nonfinite_actions_rejected():
    env = make_env()
    k = key(0)
    env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
    for bad in (-1.0, 100.5, float("nan")):
        with pytest.raises(ValueError):
            env.step(bad)


def test_mandatory_anc_hold_uses_measured_visit_count():
    env = make_env()
    k = key(0)
    env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
    env.course.draws[-1].value = 1.2  # measured pre-dose count below 1.5
    _, _, _, info = env.step(100.0, 100.0)
    assert info["held"] and info["hold_reason"] == "anc_below_threshold" and info["dt_days"] == 7.0
    assert len(env.sim.doses) == 0 and env.forced_holds == 1


def test_zero_dose_and_sub_minimum_dose_are_the_same_hold():
    a, b = make_env(), make_env()
    k = key(3)
    for env, d in ((a, 0.0), (b, EXP.env.min_administered_dose * 0.5)):
        env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
        _, comps, _, info = env.step(d)
        assert info["held"] and info["hold_reason"] == "below_min_dose" and info["dt_days"] == 7.0
    assert np.array_equal(a.observation(), b.observation())
    assert a.sim.sld_true == b.sim.sld_true and a.sim.anc == b.sim.anc


def test_actor_observation_partition():
    onc = {JOINT_FEATURES[i] for i in ONCOLOGY_INDEX}
    tox = {JOINT_FEATURES[i] for i in TOXICITY_INDEX}
    assert onc == set(SHARED_FEATURES) | set(ONCOLOGY_FEATURES)
    assert tox == set(SHARED_FEATURES) | set(TOXICITY_FEATURES)
    assert not (onc & set(TOXICITY_FEATURES)) and not (tox & set(ONCOLOGY_FEATURES))
    assert set(JOINT_FEATURES) == onc | tox  # TD3 receives the union
    forbidden = ("resist", "lambda", "kgrow", "kdrug", "slope", "mtt", "true", "nadir_future", "R_")
    assert not [f for f in JOINT_FEATURES if any(x in f.lower() for x in forbidden)]


def test_observations_do_not_depend_on_future_actions():
    k = key(4, "hansson_2010", "medium")
    seqs = ([100, 100, 100, 0, 0, 0, 0], [100, 100, 100, 55, 75, 100, 100])
    obs_hist = []
    for seq in seqs:
        env = make_env()
        o, _ = env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
        hist = [o]
        for d in seq:
            o, _, done, _ = env.step(float(d))
            hist.append(o)
            if done:
                break
        obs_hist.append(hist)
    for i in range(4):  # identical prefix of actions -> identical observations
        assert np.array_equal(obs_hist[0][i], obs_hist[1][i])


def test_clean_observations_equal_true_values():
    env = make_env()
    k = key(5)
    env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
    assert env.anc0_obs == env.anc0_true and env.t0_obs == pytest.approx(env.sld0_true)
    env.step(100.0)
    assert env.course.draws[-1].value == env.sim.anc


def test_noise_never_changes_hidden_dynamics():
    outs = []
    for level in NOISE_TABLE:
        env = make_env()
        out, _ = run_episode(env, FixedDose(0.0), key(6, level=level), NOISE_SEED)
        outs.append((out["log_ratio_d189"], out["anc_nadir"], out["dsn_days"]))
    assert all(o == outs[0] for o in outs)


def test_noise_is_reproducible_and_common_across_policies():
    a = NoiseRealization("medium", np.random.SeedSequence(5))
    b = NoiseRealization("medium", np.random.SeedSequence(5))
    c = NoiseRealization("high", np.random.SeedSequence(5))
    assert a.anc(2.0, 7, interim=False) == b.anc(2.0, 7, interim=False)
    # the same underlying deviate is used at every level (only its scale changes)
    ea = math.log(a.anc(2.0, 7, False) / 2.0) / NOISE_TABLE["medium"].anc_log_sd
    ec = math.log(c.anc(2.0, 7, False) / 2.0) / NOISE_TABLE["high"].anc_log_sd
    assert ea == pytest.approx(ec)
    assert a.anc(1.0, 0, interim=False) is not None  # visit draws are never missing
    with pytest.raises(ValueError):
        a.anc(1.0, 7.5, interim=True)  # draws only on whole days


def test_scan_noise_is_per_lesion_and_derived_features_follow():
    real = NoiseRealization("high", np.random.SeedSequence(3))
    lesions = np.array([20.0, 30.0, 10.0])
    obs = real.scan(lesions, 0)
    eps = real._scan_eps[0, :3]
    assert obs == pytest.approx(float(np.sum(lesions * np.exp(0.41 * eps))))


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_observations_finite_under_noise_and_missingness(level):
    env = make_env()
    for i in range(3):
        for pol in baseline_policies():
            k = key(i, "ozawa_2007", level)
            env.reset(k.draw, k.anc_set, k.noise(NOISE_SEED))
            pol.reset()
            done = False
            while not done:
                onc, cap, _ = pol.act(env)
                o, comps, done, _ = env.step(onc, cap)
                assert np.isfinite(o).all() and np.isfinite(list(comps.values())).all()


def test_env_does_not_touch_global_numpy_rng():
    np.random.seed(123)
    before = np.random.get_state()
    run_episode(make_env(), FixedDose(100.0), key(0, level="high"), NOISE_SEED)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_env_spec_validation():
    with pytest.raises(ValueError):
        EnvSpec(anc_sets=("unknown",))
    with pytest.raises(ValueError):
        EnvSpec(min_administered_dose=150.0)
