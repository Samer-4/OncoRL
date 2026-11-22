"""The measured-only information boundary (src/oncorl/v2rl/observation.py).

A MeasuredView must hold only what the simulated clinic knows at a visit. It must keep no path to the environment,
the simulator, the patient draw or the noise realization; the test walks the object graph, not just attribute names.
It must be read-only, must be unaffected by later environment steps, and must hold nothing dated after the visit.
"""

from __future__ import annotations

import dataclasses
import gc
import types
from pathlib import Path

import numpy as np
import pytest

from oncorl.pmx import PharmacometricSimulator
from oncorl.pmx import population as pop
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import validation_keys
from oncorl.v2rl.env import DosingEnv, LabDraw, _Course
from oncorl.v2rl.noise import NoiseRealization
from oncorl.v2rl.observation import MeasuredView, ViewError
from oncorl.v2rl.policies import make_policy

ROOT = Path(__file__).resolve().parents[1]
EXP = load_experiment(ROOT / "configs" / "v2rl" / "pilot.yaml")
KEYS = validation_keys(EXP, 30, 2, "medium", 0)  # 2 patients x 4 ANC models, noisy, with missing draws
FIELDS = {"t", "protocol", "doses", "n_forced_holds", "n_requested_holds", "last_was_hold", "labs", "course",
          "previous_course", "scans", "baseline_sld_observed", "baseline_anc_measured", "_features", "_history",
          "_feature_error", "_history_error"}
FORBIDDEN = ("env", "_env", "sim", "simulator", "noise", "patient", "patient_id", "anc_set", "draw", "spec",
             "reward_spec", "anc_true_series", "anc0_true", "sld0_true", "sld_true", "anc_true", "outcome", "done",
             "step", "reset", "advance", "administer", "__dict__")
HIDDEN_TYPES = (DosingEnv, PharmacometricSimulator, NoiseRealization, pop.PatientDraw, LabDraw, _Course,
                types.FrameType, types.TracebackType)


def _episodes(policy_spec=None, keys=KEYS):
    """Yield (env, view, info) at every decision; the policy is a tuned-like titration rule."""
    spec = policy_spec or {"kind": "titrate", "start": 85.0, "down": 15.0, "up": 10.0}
    for key in keys:
        env = DosingEnv(EXP.env, EXP.reward)
        env.reset(key.draw, key.anc_set, key.noise(EXP.noise.master_seed))
        pol = make_policy(spec)
        pol.reset()
        done = False
        while not done:
            view = MeasuredView.from_env(env)
            dose, cap, _ = pol.act(env)
            _, _, done, info = env.step(dose, cap)
            yield env, view, info


def _reachable(root):
    seen, stack, out = set(), [root], []
    while stack:
        o = stack.pop()
        if id(o) in seen or isinstance(o, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)):
            continue
        seen.add(id(o))
        out.append(o)
        stack.extend(gc.get_referents(o))
    return out


def test_view_holds_only_the_documented_fields():
    env, view, _ = next(_episodes())
    assert {f.name for f in dataclasses.fields(view)} == FIELDS
    for name in FORBIDDEN:
        assert not hasattr(view, name), name
    assert not hasattr(view.protocol, "resistance_scale") and not hasattr(view.protocol, "anc_sets")


def test_no_path_from_a_view_to_hidden_state():
    for env, view, _ in _episodes():
        objs = _reachable(view)
        bad = [type(o).__name__ for o in objs if isinstance(o, HIDDEN_TYPES)]
        assert not bad, bad
        shared = {id(env.labs), id(env.doses), id(env.scans), id(env.course.draws), id(env.anc_true_series)}
        assert not shared & {id(o) for o in objs}
        noise_arrays = {id(a) for a in vars(env.noise).values() if isinstance(a, np.ndarray)}
        assert not noise_arrays & {id(o) for o in objs}  # pre-drawn future measurement noise is unreachable
        floats = {round(o, 12) for o in objs if isinstance(o, float)}
        assert not {round(v, 12) for v in env.anc_true_series} & floats  # no true ANC value (noisy observations)


def test_view_is_read_only():
    _, view, _ = next(_episodes())
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.t = 99.0
    with pytest.raises((AttributeError, TypeError)):
        view.new_attribute = 1
    with pytest.raises(TypeError):
        view.features["tox_anc_visit"] = 0.0
    with pytest.raises(TypeError):
        view.history_features["toxh_depth_last"] = 0.0
    obs = view.observation()
    with pytest.raises(ValueError):
        obs[0] = 1.0
    assert view.observation() is not obs  # a fresh array every call
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.course.start_day = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.labs[0].value = 1.0
    assert isinstance(view.doses, tuple) and isinstance(view.labs, tuple) and isinstance(view.scans, tuple)


def test_a_view_is_a_snapshot():
    gen = _episodes(keys=KEYS[:1])
    env, view, _ = next(gen)
    frozen = (view.t, view.doses, view.labs, view.scans, dict(view.features), view.observation().tobytes())
    next(gen)  # the environment advances to the next visit
    assert (view.t, view.doses, view.labs, view.scans, dict(view.features), view.observation().tobytes()) == frozen
    assert MeasuredView.from_env(env).t > view.t


def test_no_lab_or_scan_dated_after_the_visit():
    by_episode = {}
    for env, view, info in _episodes():
        by_episode.setdefault(id(env), (env, []))[1].append(view)
        assert all(d.day <= view.t for d in view.labs) and all(s.day <= view.t for s in view.scans)
        assert view.visit_anc == info["anc_visit_measured"]  # the pre-dose count drawn at this visit
    for env, views in by_episode.values():
        final_labs = [(d.day, d.value, d.interim) for d in env.labs]
        final_scans = [(d, o) for d, _, o in env.scans]
        for v in views:  # exactly the records dated on or before the visit, nothing later
            assert [(d.day, d.value, d.interim) for d in v.labs] == [x for x in final_labs if x[0] <= v.t]
            assert [(s.day, s.sld) for s in v.scans] == [x for x in final_scans if x[0] <= v.t]
        later = [x for x in final_labs if x[0] > views[-1].t]
        assert later and not any(x in [(d.day, d.value, d.interim) for d in views[-1].labs] for x in later)


@pytest.mark.parametrize("layout", ["base", "history_v1"])
def test_observation_and_features_equal_the_environment(layout):
    for key in KEYS[:4]:
        env = DosingEnv(EXP.env, EXP.reward)
        env.reset(key.draw, key.anc_set, key.noise(EXP.noise.master_seed))
        done = False
        while not done:
            view = MeasuredView.from_env(env)
            assert view.observation(layout).tobytes() == env.observation(layout).tobytes()
            assert dict(view.features) == env.features() and dict(view.history_features) == env.history_features()
            assert list(view.course_measured) == env.course.measured()
            assert view.doses == tuple(env.doses) and view.t == env.t
            _, _, done, _ = env.step(70.0)


def test_view_needs_an_active_episode():
    with pytest.raises(ViewError, match="no active episode"):
        MeasuredView.from_env(DosingEnv(EXP.env, EXP.reward))
