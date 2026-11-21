"""Evaluation plans (src/oncorl/v2rl/evaluation/plan.py) versus the historical evaluators' cohort and task logic.

Patient sets must give the same episode keys and noise seeds (common random numbers) as the historical ``_keys``
functions. The task list must be exactly what ``scripts/v2rl_coordinated.py evaluate`` would have run. That list is
captured by intercepting its process pool, so no episode is run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.evaluation import (
    EvaluationPlan,
    PatientSet,
    PlanError,
    PolicySpec,
    check_checkpoints,
    historical_patient_set,
    reference_rules,
    tuned_rules,
)

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_cases_plan", ROOT / "tests" / "data" /
                                               "evaluation_cases.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
EXP = load_experiment(E.CONFIG)


def _key_tuple(k, master):
    """Patient, ANC model, noise level, replicate, and the first pre-drawn ANC noise variates of the episode."""
    nz = k.noise(master)
    return (k.draw.patient_id, tuple(k.draw.spawn_key), k.anc_set, k.noise_level, k.replicate,
            tuple(nz._anc_eps[:3]), tuple(nz._scan_u[:2]))


@pytest.mark.parametrize("source", ["report", "confirm"])
@pytest.mark.parametrize("noise", ["clean", "medium"])
def test_patient_sets_equal_the_coordinated_evaluator(source, noise):
    co = E.load_script("v2rl_coordinated")
    hist = co._keys(EXP, source, noise)
    can = historical_patient_set(source, EXP).keys(EXP, noise)
    m = EXP.noise.master_seed
    assert [_key_tuple(k, m) for k in can] == [_key_tuple(k, m) for k in hist]
    assert len(can) == {"report": 400, "confirm": 300}[source]


@pytest.mark.parametrize("source", ["report", "confirm", "selection", "tune", "project"])
def test_patient_sets_equal_the_k10_study_evaluator(source):
    st = E.load_script("v2rl_study")
    hist = st._keys(EXP, source, "medium")
    can = historical_patient_set(source, EXP).keys(EXP, "medium")
    m = EXP.noise.master_seed
    assert [_key_tuple(k, m) for k in can] == [_key_tuple(k, m) for k in hist]


def test_noise_realisations_are_common_random_numbers():
    a = historical_patient_set("report", EXP).keys(EXP, "medium")
    b = historical_patient_set("report", EXP).keys(EXP, "medium")
    m = EXP.noise.master_seed
    assert [_key_tuple(k, m) for k in a] == [_key_tuple(k, m) for k in b]  # same key -> same noise, every time
    assert len({_key_tuple(k, m)[-2] for k in a}) == len(a)  # distinct keys -> distinct noise streams


class _Captured(Exception):
    pass


def _historical_tasks(monkeypatch, runs, part, limit, tmp_path):
    co = E.load_script("v2rl_coordinated")
    box = {}

    class Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, tasks, chunksize=None):
            box["tasks"] = tasks
            raise _Captured

    class Ctx:
        def Pool(self, *a, **k):
            return Pool()

    monkeypatch.setattr(co.mp, "get_context", lambda kind: Ctx())
    args = argparse.Namespace(runs=runs, out=str(tmp_path / "hist"), tuned=str(E.TUNED), workers=1, limit=limit,
                              part=part)
    with pytest.raises(_Captured):
        co.cmd_evaluate(args)
    return box["tasks"]


@pytest.mark.parametrize("part", ["all", "rules", "agents"])
def test_task_list_equals_the_coordinated_evaluator(monkeypatch, tmp_path, part):
    runs = ["somewhere/td3_clean_k10/seed_0", "somewhere/td3_clean_k10/seed_3",
            "elsewhere/matd3_seq-adj20_clean_k10/seed_1"]
    hist = _historical_tasks(monkeypatch, runs if part != "rules" else ["placeholder/seed_0"], part, 3, tmp_path)
    agents = [PolicySpec.agent(r) for r in runs] if part != "rules" else []
    rules = tuned_rules(E.TUNED) + reference_rules() if part != "agents" else []
    plan = EvaluationPlan(str(E.CONFIG), tuple(agents + rules), limit=3)
    can = [(p.task_spec(), src, noise, i, keep) for p, src, noise, i, keep in plan.tasks(EXP)]
    assert can == hist
    assert len(can) == {"all": 2 * 2 * (3 + 16) * 3 + 2 * 3 * 3, "rules": 2 * 2 * 16 * 3,
                        "agents": 2 * 2 * 3 * 3 + 2 * 3 * 3}[part]


def test_full_size_task_count_matches_the_historical_evaluation():
    """The coordinated study's evaluation: 15 agents, 16 rules, report 400 + confirm 300 keys, two noise levels."""
    runs = [f"r/{g}/seed_{s}" for g in ("td3_clean_k10", "matd3-hard_min-exec_clean_k10",
                                         "matd3_seq-adj20_clean_k10") for s in range(5)]
    plan = EvaluationPlan(str(E.CONFIG), tuple([PolicySpec.agent(r) for r in runs] + tuned_rules(E.TUNED) +
                                               reference_rules()))
    assert len(plan.tasks(EXP)) == 55400  # = rows of results/v2rl/coordinated_k10/eval/episodes.csv


# ------------------------------------------------------------------------------------------------ specs
def test_policy_spec_naming_and_task_specs():
    a = PolicySpec.agent("x/td3_clean_k10/seed_4")
    assert (a.name, a.group, a.seed, a.checkpoint) == ("td3_clean_k10/seed_4", "td3_clean_k10", 4, "best")
    last = a.with_checkpoint("last")
    assert (last.name, last.group) == ("td3_clean_k10/seed_4@last", "td3_clean_k10@last")
    assert last.task_spec() == {"kind": "agent", "run": "x/td3_clean_k10/seed_4", "name": last.name,
                                "group": last.group, "seed": 4, "ckpt": "last"}
    assert last.with_checkpoint("best") == a
    r = PolicySpec.rule("tuned_titrate_k10", json.loads(E.TUNED.read_text())["tuned_titrate_k10"])
    assert r.task_spec() == {**json.loads(E.TUNED.read_text())["tuned_titrate_k10"], "name": "tuned_titrate_k10"}
    legacy = PolicySpec.rule("label_reduction", {"kind": "label_reduction"})
    assert legacy.kind == "two_draw_reduction" and legacy.task_spec()["kind"] == "two_draw_reduction"


def test_plan_serialisation_round_trip(tmp_path):
    plan = EvaluationPlan(str(E.CONFIG), tuple([PolicySpec.agent("r/td3_clean_k10/seed_0")] + reference_rules()),
                          sources=("report", PatientSet("custom", "validation", 30, 5, replicate=2)),
                          noise_levels=("clean",), last_checkpoint_sources=(), keep_observation_sources=(), limit=2)
    assert EvaluationPlan.from_dict(plan.to_dict()) == plan
    (tmp_path / "p.json").write_text(json.dumps(plan.to_dict()))
    (tmp_path / "p.yaml").write_text(__import__("yaml").safe_dump(plan.to_dict()))
    assert EvaluationPlan.from_file(tmp_path / "p.json") == EvaluationPlan.from_file(tmp_path / "p.yaml") == plan
    short = EvaluationPlan.from_dict({"config": str(E.CONFIG), "tuned_rules": str(E.TUNED), "reference_rules": True,
                                      "agents": ["r/td3_clean_k10/seed_0"]})
    assert len(short.policies) == 1 + 16 and short.policies[0].kind == "agent"
    custom = plan.patient_sets(EXP)["custom"].keys(EXP, "clean")
    assert len(custom) == 20 and {k.replicate for k in custom} == {2}


@pytest.mark.parametrize("make, match", [
    (lambda: EvaluationPlan(str(E.CONFIG), ()), "at least one policy"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), sources=("test",)), "never built"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), sources=("audit",)), "exactly once"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), sources=("training",)), "unknown source"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), noise_levels=("loud",)), "noise levels"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), noise_levels=("clean", "clean")), "duplicate"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), limit=-1), "limit"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules() * 2)), "duplicate policy name"),
    (lambda: EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), sources=("report",),
                            keep_observation_sources=("confirm",)), "not among the plan's sources"),
    (lambda: PolicySpec.rule("x", {"kind": "magic"}), "unknown kind"),
    (lambda: PolicySpec.rule("x", {"kind": "titrate", "start": 75, "down": 15}), "invalid parameters"),
    (lambda: PolicySpec.rule("x", {"dose": 5}), "need a 'kind'"),
    (lambda: PolicySpec.agent("runs/td3_clean_k10/final"), "seed_<k>"),
    (lambda: PolicySpec("agent", "a", "g", run="r", checkpoint="middle"), "checkpoint"),
    (lambda: PatientSet("held_out", "test", 0, 10), "never 'test'"),
    (lambda: PatientSet("p", "validation", 0, 0), "n >= 1"),
    (lambda: EvaluationPlan.from_dict({"policies": []}), "explicit 'config'"),
    (lambda: EvaluationPlan.from_dict({"config": "c", "colour": 1}), "unknown plan fields"),
])
def test_invalid_plans_are_rejected(make, match):
    with pytest.raises(PlanError, match=match):
        make()


def test_unreadable_plan_and_tuned_files(tmp_path):
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(PlanError, match="cannot read plan file"):
        EvaluationPlan.from_file(tmp_path / "bad.json")
    with pytest.raises(PlanError, match="cannot read tuned rules"):
        tuned_rules(tmp_path / "missing.json")


def test_missing_and_corrupted_checkpoints_fail_before_any_episode(tmp_path):
    run = tmp_path / "g" / "seed_0"
    run.mkdir(parents=True)
    plan = EvaluationPlan(str(E.CONFIG), (PolicySpec.agent(run),))
    with pytest.raises(PlanError, match="best.pt does not exist"):
        check_checkpoints(plan)
    (run / "best.pt").write_bytes(b"not a checkpoint")
    (run / "last.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(PlanError, match="cannot be loaded"):
        check_checkpoints(plan)
