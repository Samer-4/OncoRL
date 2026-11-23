"""Single-visit interventions (src/oncorl/v2rl/diagnostics/intervention.py) against scripts/v2rl_coordinated.py.

Smoke-trained learners (tests/data/diagnostics_smoke.py, temporary directories) and rule policies are run through
the canonical and the historical override and recorder on the same keys: episode records, visit records,
observations and intervention rows must be identical.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import re
import sys
from pathlib import Path

import pytest

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import report_keys, validation_keys
from oncorl.v2rl.diagnostics import intervention as IV
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.recorders import AgentRecorder
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import AgentPolicy, make_policy
from oncorl.v2rl.rollout import run_episode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_coordinated as CO  # noqa: E402

_spec = importlib.util.spec_from_file_location("diagnostics_smoke", ROOT / "tests" / "data" / "diagnostics_smoke.py")
SMOKE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SMOKE)

EXP = load_experiment(ROOT / "configs" / "v2rl" / "pilot.yaml")
KEYS = report_keys(EXP, "clean")[:6] + validation_keys(EXP, 40, 2, "medium", 0)


def _same(a, b) -> bool:
    """Exact equality of records: same keys in the same order, same values and types (NaN equals NaN)."""
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b and type(a) is type(b)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke_iv")
    return {k: SMOKE.smoke_run(out, k) for k in ("td3", "matd3_seq")}


def _episode(policy, key):
    return run_episode(DosingEnv(EXP.env, EXP.reward), policy, key, EXP.noise.master_seed, EXP.reward.kappa_days)


# ------------------------------------------------------------------------------------------------ episode/visit parity
@pytest.mark.parametrize("kind", ["td3", "matd3_seq"])
def test_override_episodes_equal_the_script_at_every_visit(runs, kind):
    lr = load_learner(runs[kind] / "best.pt")
    for key in (KEYS[0], KEYS[-1]):  # clean and noisy
        n = len(_episode(AgentPolicy(lr, kind), key)[1])
        for visit in range(n):
            for dose in ((100.0, 0.0) if visit % 2 else (37.5,)):
                new = _episode(IV.SingleVisitOverride(AgentPolicy(lr, kind), visit, dose), key)
                old = _episode(CO._Override(AgentPolicy(lr, kind), visit, dose), key)
                assert _same(new, old), (kind, key.draw.patient_id, visit, dose)


@pytest.mark.parametrize("spec", [{"kind": "titrate", "start": 85.0, "down": 15.0, "up": 10.0},
                                  {"kind": "nadir_guided"}, {"kind": "fixed", "dose": 55.0}])
def test_override_of_rule_policies_equals_the_script(spec):
    for key in (KEYS[1], KEYS[-2]):
        for visit in (0, 3):
            new = _episode(IV.SingleVisitOverride(make_policy(spec), visit), key)
            old = _episode(CO._Override(make_policy(spec), visit), key)
            assert _same(new, old)


@pytest.mark.parametrize("kind", ["td3", "matd3_seq"])
def test_canonical_recorder_equals_the_historical_recorder(runs, kind):
    lr = load_learner(runs[kind] / "best.pt")
    for key in KEYS[::2]:
        a, b = AgentRecorder(lr, kind), CO._Recorder(lr, kind)
        ea, eb = _episode(a, key), _episode(b, key)
        assert _same(ea, eb)
        assert len(a.obs) == len(b.obs) == len(ea[1])
        assert all(x.tobytes() == y.tobytes() and x.dtype == y.dtype for x, y in zip(a.obs, b.obs))
        assert _same(ea, _episode(AgentPolicy(lr, kind), key))  # recording changes no decision


@pytest.mark.parametrize("kind", ["td3", "matd3_seq"])
def test_intervention_rows_equal_the_script(runs, kind, monkeypatch):
    monkeypatch.chdir(ROOT)  # the script loads its config by a relative path
    lr = load_learner(runs[kind] / "best.pt")
    run = str(runs[kind])
    n_eligible = 0
    for idx in range(6):
        new = IV.intervention_rows(EXP, report_keys(EXP, "clean")[idx], lr, kind, run)
        old = CO._intervene_one((kind, run, idx, (2, 4)))
        assert _same(new, old), (kind, idx)
        n_eligible += sum(r["eligible"] for r in new)
    assert n_eligible > 0  # the comparison covers the full row, not only ineligible ones


def test_intervention_rows_are_reproducible(runs):
    lr = load_learner(runs["td3"] / "best.pt")
    key = report_keys(EXP, "clean")[1]
    a = IV.intervention_rows(EXP, key, lr, "td3", str(runs["td3"]))
    b = IV.intervention_rows(EXP, key, load_learner(runs["td3"] / "best.pt"), "td3", str(runs["td3"]))
    assert _same(a, b)


# ------------------------------------------------------------------------------------------------ paired episodes
def test_paired_override_checks_the_pre_intervention_visits(runs):
    lr = load_learner(runs["td3"] / "best.pt")
    key = KEYS[0]
    p = IV.paired_override(DosingEnv(EXP.env, EXP.reward), lr, "td3", key, EXP.noise.master_seed,
                           EXP.reward.kappa_days, visit=2)
    assert _same((p.base, p.base_visits), _episode(AgentPolicy(lr, "td3"), key))
    assert _same((p.deviation, p.deviation_visits), _episode(CO._Override(AgentPolicy(lr, "td3"), 2), key))
    assert len(p.observations) == len(p.base_visits)
    assert p.override_administered in (0.0, 100.0)
    v = [dict(x) for x in p.base_visits]
    with pytest.raises(IV.InterventionError, match="diverged"):
        IV.check_pre_intervention(v, [{**v[0], "dose": v[0]["dose"] + 1.0}, *v[1:]], 2)
    with pytest.raises(IV.InterventionError, match="not administered"):
        IV.check_pre_intervention(v, [*v[:2], {**v[2], "dose": 0.0}, *v[3:]], 2, 100.0)
    with pytest.raises(IV.InterventionError, match="ended before"):
        IV.check_pre_intervention(v[:2], v[:2], 2)


@pytest.mark.parametrize("visit", [-1, 1.0, True, "2"])
def test_malformed_visits_are_refused(visit):
    with pytest.raises(ValueError):
        IV.SingleVisitOverride(make_policy({"kind": "fixed", "dose": 55.0}), visit)


def test_the_override_never_reads_the_environment():
    """No hidden state is newly exposed: the override only forwards the environment to the wrapped policy."""
    src = inspect.getsource(IV.SingleVisitOverride)
    uses = re.findall(r"[\w.]*\(?\benv\b[\w.]*", src)
    assert set(uses) == {"env", "self.inner.act(env"}, uses  # the act(self, env) parameter and the forwarding call
