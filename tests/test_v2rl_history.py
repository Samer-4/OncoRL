"""history_v1 observation layout: base observation unchanged, measured-only history, availability, no future leak.

All episodes here use TRAINING patients (the validation reporting patients and the test cohort are not touched).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from oncorl.v2rl import noise as noise_mod
from oncorl.v2rl.config import AgentSpec, Experiment
from oncorl.v2rl.data import EpisodeKey, cohort, train_keys
from oncorl.v2rl.env import (
    HISTORY_FEATURES,
    HISTORY_ONCOLOGY_FEATURES,
    HISTORY_SHARED_FEATURES,
    HISTORY_TOXICITY_FEATURES,
    JOINT_FEATURES,
    ONCOLOGY_FEATURES,
    ONCOLOGY_INDEX,
    OBS_LAYOUTS,
    SHARED_FEATURES,
    TOXICITY_FEATURES,
    TOXICITY_INDEX,
    DosingEnv,
)
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.noise import NoiseLevel, NoiseRealization
from oncorl.v2rl.policies import AgentPolicy

EXP = Experiment(name="t", output_dir="unused")
SEED = EXP.noise.master_seed
HIST = OBS_LAYOUTS["history_v1"]
GOLDEN = Path(__file__).parent / "data" / "v2rl_base_observations.npz"


def _golden_module():
    spec = importlib.util.spec_from_file_location("make_golden", Path(__file__).parent / "data" /
                                                  "make_v2rl_base_golden.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_doses(rng, n=30):
    kind = rng.integers(0, 4, n)
    return np.where(kind == 0, 0.0, np.where(kind == 1, 3.0, rng.uniform(20, 100, n)))


def episodes(levels=("clean", "medium", "high"), n_patients=4, seed=1):
    """Yield (env, decision index) at every decision state of random-dose episodes (history layout)."""
    rng = np.random.default_rng(seed)
    for level in levels:
        for k in train_keys(EXP, 0, n_patients, level):
            env = DosingEnv(EXP.env, EXP.reward, layout="history_v1")
            env.reset(k.draw, k.anc_set, k.noise(SEED))
            doses, i, done = random_doses(rng), 0, False
            while not done:
                yield env, i
                _, _, done, _ = env.step(float(doses[i]))
                i += 1
            yield env, -1  # terminal state


# ----------------------------------------------------------------------------------------- base is unchanged
def test_base_observation_is_unchanged():
    """Byte-identical to the vectors recorded with the pre-history code (keeps the original baselines valid)."""
    z = np.load(GOLDEN)
    assert tuple(z["features"]) == JOINT_FEATURES
    obs, idx = _golden_module().rollouts()
    assert np.array_equal(idx, z["episode"])
    assert obs.dtype == z["obs"].dtype and np.array_equal(obs, z["obs"])


def test_history_vector_is_base_plus_appended_features():
    for env, _ in episodes(levels=("medium",), n_patients=2):
        b, h = env.observation("base"), env.observation("history_v1")
        assert np.array_equal(h[: len(JOINT_FEATURES)], b)
        hf = env.history_features()
        assert np.array_equal(h[len(JOINT_FEATURES):], np.array([hf[f] for f in HISTORY_FEATURES], np.float32))


def test_layout_partition_and_union():
    base = OBS_LAYOUTS["base"]
    assert np.array_equal(base.oncology_index, ONCOLOGY_INDEX) and np.array_equal(base.toxicity_index, TOXICITY_INDEX)
    onc, tox = set(HIST.oncology_features), set(HIST.toxicity_features)
    assert onc == set(SHARED_FEATURES + ONCOLOGY_FEATURES + HISTORY_SHARED_FEATURES + HISTORY_ONCOLOGY_FEATURES)
    assert tox == set(SHARED_FEATURES + TOXICITY_FEATURES + HISTORY_SHARED_FEATURES + HISTORY_TOXICITY_FEATURES)
    assert not onc & set(TOXICITY_FEATURES + HISTORY_TOXICITY_FEATURES)  # actors stay specialised
    assert not tox & set(ONCOLOGY_FEATURES + HISTORY_ONCOLOGY_FEATURES)
    assert set(HIST.features) == onc | tox  # TD3 receives the union
    assert HIST.features[: len(JOINT_FEATURES)] == JOINT_FEATURES and HIST.dim == 34
    forbidden = ("resist", "lambda", "kgrow", "kdrug", "slope", "mtt", "true", "nadir_future", "R_")  # as test_v2rl_env
    assert not [f for f in HISTORY_FEATURES if any(x in f.lower() for x in forbidden)]
    assert not [f for f in HISTORY_FEATURES if "R_" in f]  # simulator compartment names (R_..., case-sensitive)


# ----------------------------------------------------------------------------------------- measured-only history
def _recompute(env) -> dict[str, float]:
    """Independent re-implementation from the clinic's records only: dated measured labs, observed scans, doses."""
    t, doses = env.t, env.doses
    labs = [(d.day, d.value, d.interim) for d in env.labs if d.day <= t + 1e-9]
    n = len(doses)
    out = dict.fromkeys(HISTORY_FEATURES, 0.0)
    if n >= 2:
        out["hist_prev_dose_frac"] = doses[-2][1] / 100.0
        out["hist_last_delay_frac"] = (doses[-1][0] - doses[-2][0] - 21.0) / 21.0

    def summary(start, end):
        pre = [v for d, v, interim in labs if d == start and not interim]
        m = [(d, v) for d, v, _ in labs if start < d <= end and v is not None]
        if not m:
            return None
        lo_d, lo_v = min(m, key=lambda x: x[1])
        la_d, la_v = m[-1]
        rec = math.log(la_v / lo_v) / ((la_d - lo_d) / 7.0) if la_d > lo_d else 0.0
        return math.log(lo_v / pre[0]), (lo_d - start) / 21.0, rec

    if n >= 1 and (s := summary(doses[-1][0], t)):
        out["toxh_depth_last"], out["toxh_nadir_day_last"], out["toxh_recovery_per_week"] = s
    if n >= 2 and (s := summary(doses[-2][0], doses[-1][0])):
        out["toxh_depth_prev"] = s[0]
    sc = [(d, o) for d, _, o in env.scans if d <= t + 1e-9 and o is not None]
    if len(sc) >= 2:
        out["onch_dose_between_scans"] = sum(x for d, x in doses if sc[-2][0] <= d < sc[-1][0]) / 300.0
    return out


def test_history_matches_independent_recomputation_from_records():
    n = 0
    for env, _ in episodes():
        got, ref = env.history_features(), _recompute(env)
        for f in HISTORY_FEATURES:
            assert got[f] == pytest.approx(ref[f], abs=1e-12), (f, env.t)
        n += 1
    assert n > 300


def test_history_does_not_read_hidden_state():
    """With the simulator removed and every true quantity corrupted, the observation is unchanged."""
    for env, i in episodes(levels=("medium",), n_patients=2):
        if i < 0:
            continue
        before = env.observation("history_v1")
        sim, scans, series = env.sim, env.scans, env.anc_true_series
        env.sim, env.anc_true_series = None, [float("nan")]
        env.scans = [(d, float("nan"), o) for d, _, o in scans]
        try:
            after = env.observation("history_v1")
        finally:
            env.sim, env.scans, env.anc_true_series = sim, scans, series
        assert np.array_equal(before, after)


def test_history_does_not_depend_on_future_actions():
    k = train_keys(EXP, 3, 1, "medium")[1]
    seqs = ([80, 80, 80, 0, 0, 0, 0, 0], [80, 80, 80, 100, 30, 100, 60, 90])
    hist = []
    for seq in seqs:
        env = DosingEnv(EXP.env, EXP.reward, layout="history_v1")
        o, _ = env.reset(k.draw, k.anc_set, k.noise(SEED))
        h = [o]
        for d in seq:
            o, _, done, _ = env.step(float(d))
            h.append(o)
            if done:
                break
        hist.append(h)
    for i in range(4):  # identical first 3 actions -> identical observations at decisions 0..3
        assert np.array_equal(hist[0][i], hist[1][i])
    assert not np.array_equal(hist[0][5], hist[1][5])


# ----------------------------------------------------------------------------------------- availability and missingness
def test_unavailable_history_is_zero_and_flagged_by_existing_features():
    idx = {f: i for i, f in enumerate(HIST.features)}
    seen = {"prev_dose": [False, False], "prev_course": [False, False], "scan": [False, False]}
    for env, i in episodes():
        o = env.observation("history_v1")
        assert np.isfinite(o).all()
        n = len(env.doses)
        assert math.isclose(o[idx["n_doses_frac"]], n / 8.0, rel_tol=1e-6)
        if n < 2:
            assert o[idx["hist_prev_dose_frac"]] == 0.0 and o[idx["hist_last_delay_frac"]] == 0.0
        else:
            assert o[idx["hist_prev_dose_frac"]] >= 0.05 - 1e-7  # an administered dose is >= 5 mg/m2
            assert o[idx["hist_last_delay_frac"]] >= -1e-7
        seen["prev_dose"][n >= 2] = True
        if o[idx["tox_has_prev_course"]] == 0.0:
            assert o[idx["toxh_depth_prev"]] == 0.0
        if i >= 0:  # decision states: the prev-course history exists exactly when the existing flag says so
            assert (o[idx["tox_has_prev_course"]] == 1.0) == (n >= 2)
        seen["prev_course"][n >= 2] = True
        if o[idx["onc_has_trend"]] == 0.0:
            assert o[idx["onch_dose_between_scans"]] == 0.0
        seen["scan"][bool(o[idx["onc_has_trend"]])] = True
        if n == 0:
            assert all(o[idx[f]] == 0.0 for f in HISTORY_FEATURES)
        elif i >= 0:  # a decision after a dose always has the measured pre-dose visit count of today
            assert o[idx["toxh_nadir_day_last"]] > 0.0
    assert all(all(v) for v in seen.values())  # both branches of every availability rule were exercised


def test_all_interim_draws_missing_is_handled(monkeypatch):
    """Worst case: every interim lab missing. History uses the measured visit counts; terminal state stays finite."""
    lvl = NoiseLevel("allmissing", 0.0, 0.0, 1.0, 0.0, "test only")
    monkeypatch.setitem(noise_mod.NOISE_TABLE, "allmissing", lvl)
    d = cohort("train", EXP.cohort_master_seed)[7]
    env = DosingEnv(EXP.env, EXP.reward, layout="history_v1")
    env.reset(d, "hansson_2010", NoiseRealization("allmissing", np.random.SeedSequence(1)))
    done, steps = False, 0
    while not done:
        if len(env.doses) >= 1:
            m = env.course.measured_draws()
            assert all(not x.interim for x in m)  # only visit counts were measured
            f = env.history_features()
            low = min(x.value for x in m)
            assert f["toxh_depth_last"] == pytest.approx(math.log(low / env.course.predose_anc))
        _, _, done, _ = env.step(60.0)
        steps += 1
    o = env.observation()
    assert np.isfinite(o).all()
    assert env.course.measured() == []  # final course: interim draws missing, no further visit
    assert env.history_features()["toxh_depth_last"] == 0.0


def test_predose_count_is_the_measured_visit_value():
    k = train_keys(EXP, 5, 1, "medium")[2]
    env = DosingEnv(EXP.env, EXP.reward, layout="history_v1")
    env.reset(k.draw, k.anc_set, k.noise(SEED))
    for _ in range(4):
        visit = env.course.draws[-1]
        _, _, done, info = env.step(70.0)
        if info["dose"] > 0:
            assert env.course.predose_anc == visit.value == info["anc_visit_measured"]
            assert env.course.predose_anc != info["anc_visit_true"]  # noisy: the measured, not the true, value
        if done:
            break


# ----------------------------------------------------------------------------------------- learners
@pytest.mark.parametrize("agent", [{"type": "td3"}, {"type": "matd3", "combiner": "hard_min"}])
def test_history_learner_dimensions_and_checkpoint(tmp_path, agent):
    spec = AgentSpec(observation="history_v1", hidden_sizes=(8, 8), **agent)
    lr = build_learner(spec, seed=0)
    assert lr.obs_dim == 34
    if agent["type"] == "td3":
        assert np.array_equal(lr.actors[0].index.numpy(), np.arange(34))
        assert lr.critic1.net[0].in_features == 35
    else:
        assert [HIST.features[i] for i in lr.actors[0].index.numpy()] == list(HIST.oncology_features)
        assert [HIST.features[i] for i in lr.actors[1].index.numpy()] == list(HIST.toxicity_features)
        assert lr.critic1.net[0].in_features == 34 + 3
    lr.save(tmp_path / "x.pt")
    lr2 = load_learner(tmp_path / "x.pt")
    assert lr2.layout.name == "history_v1"
    o = np.random.default_rng(0).normal(size=34).astype(np.float32)
    assert np.array_equal(lr.act(o, explore=False), lr2.act(o, explore=False))


def test_old_checkpoint_without_layout_loads_as_base(tmp_path):
    lr = build_learner(AgentSpec(type="matd3", hidden_sizes=(8, 8)), seed=3)
    st = lr.state_dict()
    del st["spec"]["observation"]  # checkpoints written before 2026-11-15 have no layout key
    st["extra"] = {}
    torch.save(st, tmp_path / "old.pt")
    lr2 = load_learner(tmp_path / "old.pt")
    assert lr2.layout.name == "base" and lr2.obs_dim == len(JOINT_FEATURES)


def test_base_learner_initialisation_is_unchanged():
    """Same seed -> same initial weights as the original constructor (index sets and widths unchanged)."""
    lr = build_learner(AgentSpec(type="matd3", hidden_sizes=(8, 8)), seed=5)
    assert np.array_equal(lr.actors[0].index.numpy(), ONCOLOGY_INDEX)
    assert np.array_equal(lr.actors[1].index.numpy(), TOXICITY_INDEX)
    assert lr.critic1.net[0].in_features == len(JOINT_FEATURES) + 3


def test_agent_policy_requests_its_own_layout_from_a_base_env():
    lr = build_learner(AgentSpec(type="td3", observation="history_v1", hidden_sizes=(8, 8)), seed=0)
    k = train_keys(EXP, 0, 1, "clean")[0]
    env = DosingEnv(EXP.env, EXP.reward)  # evaluation envs are built with the default (base) layout
    env.reset(k.draw, k.anc_set, k.noise(SEED))
    env.step(80.0)
    dose, cap, _ = AgentPolicy(lr, "a").act(env)
    a = lr.act(env.observation("history_v1"), explore=False)
    assert cap is None and dose == pytest.approx(float(lr.to_dose(a)[0]))


@pytest.mark.slow
@pytest.mark.parametrize("agent", [{"type": "td3"}, {"type": "matd3", "combiner": "hard_min"}])
def test_history_training_smoke(tmp_path, agent):
    from oncorl.v2rl.config import experiment_from_dict
    from oncorl.v2rl.train import train

    exp = experiment_from_dict({
        "name": "tiny", "output_dir": str(tmp_path), "env": {"anc_sets": ["hansson_2010", "ozawa_2007"]},
        "noise": {"level": "medium"}, "reward": {"dual_every_episodes": 2},
        "agent": {"hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500, "observation": "history_v1",
                  **agent},
        "train": {"episodes": 5, "warmup_episodes": 2, "updates_per_step": 1, "eval_every_episodes": 3,
                  "checkpoint_every_episodes": 3, "selection_patients": 1}})
    train(exp, seed=0, run_dir=tmp_path / "run", log=lambda *_: None)
    z = np.load(tmp_path / "run" / "last_buffer.npz")
    assert z["obs"].shape[1] == 34 and np.isfinite(z["obs"][: int(z["size"])]).all()
    assert load_learner(tmp_path / "run" / "best.pt").layout.name == "history_v1"


def test_episode_key_helper_is_training_only():
    assert all(isinstance(k, EpisodeKey) and k.draw.patient_id.startswith("train") for k in train_keys(EXP, 0, 2, "clean"))
