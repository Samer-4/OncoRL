"""Rule policies on the measured-only interface give exactly the decisions of the historical env-based rules.

``tests/data/legacy_v2rl_policies.py`` is a verbatim copy of ``src/oncorl/v2rl/policies.py`` as it was before the
migration (Phase 2 Batch 4), pinned by its SHA-256. Every rule kind is run through both, on the same patients and
noise: through ``run_episode`` (the historical ``act(env)`` entry point, now a compatibility adapter), and decision
by decision through ``act(env)`` and ``act_observed(MeasuredView)``. Decisions, mandatory holds, termination and
outcomes must be identical.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import inspect
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from oncorl.v2rl import policies as P
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import train_keys, validation_keys
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.observation import MeasuredView
from oncorl.v2rl.rollout import run_episode

ROOT = Path(__file__).resolve().parents[1]
LEGACY_PATH = ROOT / "tests" / "data" / "legacy_v2rl_policies.py"
#: SHA-256 of src/oncorl/v2rl/policies.py at cb3b045 (before the migration); git blob 739d550454b3
LEGACY_SHA256 = "0725a2b1641a24d494f1f18b6fc4f45f7eacbf8a9cd1fd9f49d4830d850f8689"
EXP = load_experiment(ROOT / "configs" / "v2rl" / "pilot.yaml")
TUNED = json.loads((ROOT / "results" / "v2rl" / "study_k10" / "tuned_baselines.json").read_text())
SPECS = {**{name: params for name, params in TUNED.items()},
         "no_treatment": {"kind": "fixed", "dose": 0.0}, "fixed_55": {"kind": "fixed", "dose": 55.0},
         "fixed_100": {"kind": "fixed", "dose": 100.0}, "two_draw_reduction": {"kind": "two_draw_reduction"},
         "nadir_guided": {"kind": "nadir_guided"},
         "taper_custom": {"kind": "taper", "start": 100.0, "ratio": 0.8},
         "titrate_floor": {"kind": "titrate", "start": 60.0, "down": 30.0, "up": 5.0, "floor": 40.0},
         "schedule_custom": {"kind": "schedule", "name": "schedule_custom",
                             "days": [0, 21, 42, 63, 84, 105, 126, 147], "doses": [100, 95, 80, 75, 70, 60, 55, 50]}}
KEYS = (train_keys(EXP, 3, 1, "medium") + validation_keys(EXP, 40, 1, "clean", 0)
        + validation_keys(EXP, 41, 1, "medium", 0))[::3]  # 4 keys: both noise levels, three ANC models


def _legacy():
    assert hashlib.sha256(LEGACY_PATH.read_bytes()).hexdigest() == LEGACY_SHA256, "legacy copy drifted"
    spec = importlib.util.spec_from_file_location("_legacy_v2rl_policies", LEGACY_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # lets inspect find the source; the name is private to this test
    spec.loader.exec_module(module)
    return module


L = _legacy()


def _strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "policy"}


def _same(a, b) -> bool:
    """Exact equality of records: same keys in the same order, same values and types (NaN equals NaN)."""
    def eq(x, y):
        if isinstance(x, float) and math.isnan(x):
            return isinstance(y, float) and math.isnan(y)
        return x == y and type(x) is type(y)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return list(a) == list(b) and all(eq(a[k], b[k]) for k in a)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SPECS))
def test_episodes_are_identical_to_the_historical_rules(name):
    spec = {**SPECS[name], "name": name}
    for key in KEYS:
        a = run_episode(DosingEnv(EXP.env, EXP.reward), L.make_policy(spec), key, EXP.noise.master_seed, 10.0,
                        record_features=("tox_min_anc_course", "onc_log_T_rel"))
        b = run_episode(DosingEnv(EXP.env, EXP.reward), P.make_policy(spec), key, EXP.noise.master_seed, 10.0,
                        record_features=("tox_min_anc_course", "onc_log_T_rel"))
        assert _same(a[0], b[0]), key
        assert _same(a[1], b[1]), key


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_decision_is_identical_through_both_interfaces(name):
    spec = {**SPECS[name], "name": name}
    key = KEYS[0]
    env = DosingEnv(EXP.env, EXP.reward)
    env.reset(key.draw, key.anc_set, key.noise(EXP.noise.master_seed))
    old, via_env, via_view = L.make_policy(spec), P.make_policy(spec), P.make_policy(spec)
    for p in (old, via_env, via_view):
        p.reset()
    done, n = False, 0
    while not done:
        d_old = old.act(env)
        assert via_env.act(env) == d_old  # historical entry point (compatibility adapter)
        assert via_view.act_observed(MeasuredView.from_env(env)) == d_old  # measured-only entry point
        _, _, done, info = env.step(d_old[0], d_old[1])
        n += 1
    assert n == len(env.doses) + env.forced_holds + env.requested_holds


def test_rules_are_observed_policies_and_agents_are_unchanged():
    rules = [P.FixedDose(55.0), P.LabelReductionObserved(), P.NadirGuidedObserved(), P.TimeTaper(90.0, 0.9),
             P.ANCTitrate(80.0, 10.0, 5.0), P.ScheduleByDay("s", [0, 21], [100, 80])]
    assert all(isinstance(r, P.ObservedPolicy) for r in rules)
    assert all(type(r).act is P.ObservedPolicy.act for r in rules)  # no rule reads the environment itself
    assert not issubclass(P.AgentPolicy, P.ObservedPolicy) and not issubclass(P.AblatedAgentPolicy, P.ObservedPolicy)
    for cls in ("AgentPolicy", "AblatedAgentPolicy"):  # left exactly as they were
        assert inspect.getsource(getattr(P, cls)) == inspect.getsource(getattr(L, cls))
    assert [p.name for p in P.baseline_policies()] == [p.name for p in L.baseline_policies()]
    assert P.LEVELS == L.LEVELS


def test_rule_sources_read_no_environment_attribute():
    """Static check: no migrated rule's decision code mentions the environment."""
    for cls in (P.FixedDose, P._CourseRule, P.ANCTitrate, P.TimeTaper, P.ScheduleByDay):
        src = inspect.getsource(cls)
        assert "env." not in src and "def act(" not in src, cls.__name__


def test_the_adapter_passes_only_a_measured_view():
    seen = []

    class Spy(P.ObservedPolicy):
        name = "spy"

        def act_observed(self, view):
            seen.append(type(view))
            with pytest.raises(AttributeError):
                view.sim  # noqa: B018
            return 100.0, None, {}

    key = KEYS[1]
    out, visits = run_episode(DosingEnv(EXP.env, EXP.reward), Spy(), key, EXP.noise.master_seed, 10.0)
    assert seen and set(seen) == {MeasuredView} and len(seen) == out["n_visits"]
    ref = run_episode(DosingEnv(EXP.env, EXP.reward), P.FixedDose(100.0), key, EXP.noise.master_seed, 10.0)
    assert _same(_strip(out), _strip(ref[0]))


def test_a_policy_cannot_reach_hidden_state_through_the_view():
    class Snoop(P.ObservedPolicy):
        name = "snoop"

        def act_observed(self, view):
            return float(view.sim.anc), None, {}  # hidden true ANC: must fail

    key = KEYS[0]
    with pytest.raises(AttributeError):
        run_episode(DosingEnv(EXP.env, EXP.reward), Snoop(), key, EXP.noise.master_seed, 10.0)


def test_base_policy_interface_is_unchanged_for_existing_subclasses():
    """Scripts subclass Policy and AgentPolicy directly (v2rl_coordinated._Override, _Recorder); act(env) stays."""
    assert inspect.signature(P.Policy.act) == inspect.signature(L.Policy.act)
    with pytest.raises(NotImplementedError):
        P.Policy().act(None)
    with pytest.raises(NotImplementedError):
        P.ObservedPolicy().act_observed(None)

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


def test_mutating_a_view_cannot_change_the_environment():
    """A hostile policy vandalises every view it gets, including private copies reached through the object graph;
    the episode is identical to an untouched run."""
    class Vandal(P.ObservedPolicy):
        name = "vandal"

        def __init__(self):
            self.inner = P.make_policy({"kind": "nadir_guided"})

        def reset(self):
            self.inner.reset()

        def act_observed(self, view):
            decision = self.inner.act_observed(view)
            for o in _reachable(view):
                if isinstance(o, dict):
                    for k in list(o):
                        o[k] = -1.0
                if isinstance(o, np.ndarray) and o.flags.writeable:
                    o[...] = -1.0
            for f in ("t", "doses", "labs", "course"):
                object.__setattr__(view, f, None)
            return decision

    key = KEYS[1]
    clean = run_episode(DosingEnv(EXP.env, EXP.reward), P.make_policy({"kind": "nadir_guided"}), key,
                        EXP.noise.master_seed, 10.0)
    hostile = run_episode(DosingEnv(EXP.env, EXP.reward), Vandal(), key, EXP.noise.master_seed, 10.0)
    assert _same(_strip(clean[0]), _strip(hostile[0]))
    assert _same([_strip(x) for x in clean[1]], [_strip(x) for x in hostile[1]])
