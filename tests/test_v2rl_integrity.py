"""Biological, observation and cohort integrity (2026-11-15 engineering hardening).

* The simulator biology seen through the RL environment matches a golden record written before the hardening
  changes (true ANC series, true SLD at scans, outcomes; 3 patients x 4 ANC models x 3 schedules).
* Measured-observation timing: interim labs 7 and 14 days after each dose, a visit lab at every decision, scans on
  days 0, 63, 126 and 189.
* The RL pipeline cannot build the held-out test cohort, and no learner/environment/policy/training source refers to
  analysis-only labels (susceptibility thirds, fixed-100 tolerance, test cohort)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import cohort, train_keys
from oncorl.v2rl.env import DosingEnv

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "v2rl_sim_golden.npz"


def test_simulator_matches_pre_hardening_golden_record():
    spec = importlib.util.spec_from_file_location("g", ROOT / "tests" / "data" / "make_v2rl_sim_golden.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    ref, now = np.load(GOLDEN), g.golden()
    assert set(ref.files) == set(now)
    for k in ref.files:
        assert np.array_equal(ref[k], now[k]), k


def test_measured_observation_timing():
    exp = load_experiment(ROOT / "configs" / "v2rl" / "pilot.yaml")
    k = train_keys(exp, 0, 1, "clean")[0]
    env = DosingEnv(exp.env, exp.reward)
    env.reset(k.draw, k.anc_set, k.noise(exp.noise.master_seed))
    done, doses = False, []
    while not done:
        t = env.t
        _, _, done, info = env.step(60.0)
        if info["dose"] > 0:
            doses.append(t)
    lab_days = sorted({round(d.day, 6) for d in env.labs})
    for d in doses:  # interim labs 7 and 14 days after every dose that has a following visit
        if d + 21 <= exp.env.horizon_days:
            assert d + 7 in lab_days and d + 14 in lab_days
    interim = [d.day for d in env.labs if d.interim]
    assert all(any(abs(x - (d + o)) < 1e-9 for d in doses for o in (7.0, 14.0)) for x in interim)
    assert [round(d) for d, _, _ in env.scans] == [0, 63, 126, 189]


def test_rl_pipeline_cannot_build_the_test_cohort():
    with pytest.raises(ValueError):
        cohort("test", 20261112)


def test_no_analysis_only_labels_in_agent_sources():
    srcs = ["learners.py", "env.py", "policies.py", "train.py", "buffer.py", "combiner.py", "noise.py"]
    pat = re.compile(r"fixed_100|susceptib|tert\b|zero-tox|cohort\(\s*['\"]test", re.I)
    for name in srcs:
        text = (ROOT / "src" / "oncorl" / "v2rl" / name).read_text()
        assert not pat.search(text), name
