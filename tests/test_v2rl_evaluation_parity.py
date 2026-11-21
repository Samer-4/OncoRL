"""Canonical evaluation runner versus the historical evaluators, episode by episode (exact).

* ``scripts/v2rl_coordinated.py:_eval_one``, for every coordinated rule and for smoke-trained agents of all four
  learner families (TD3, hard-min MATD3, coordinated MATD3, bounded coordinated MATD3), best and last checkpoints.
  It compares episode rows, visit rows (key order included) and kept observations.
* ``scripts/v2rl_evaluate.py:_work`` (pilot evaluator), on the columns the two evaluators share.
* the statistical input tables (``episodes`` as the statistics package reads them).

Checkpoints are trained in a temporary directory; no research checkpoint is used.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import stats as S
from oncorl.v2rl.evaluation import EvaluationPlan, PolicySpec, reference_rules, tuned_rules
from oncorl.v2rl.evaluation.runner import TaskContext, build_tasks, collect, run_plan, run_task

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_cases_parity", ROOT / "tests" / "data" /
                                               "evaluation_cases.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
pytestmark = pytest.mark.slow
RUNS = {"td3_0": ("td3", 0), "td3_1": ("td3", 1), "matd3": ("matd3", 0), "seq": ("matd3_seq", 0),
        "bounded": ("matd3_seq_bounded", 0)}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return E.train_smoke_runs(tmp_path_factory.mktemp("smoke_runs"), RUNS)


@pytest.fixture(scope="module")
def co():
    return E.load_script("v2rl_coordinated")


def _ctx(record=None):
    plan = EvaluationPlan(str(E.CONFIG), tuple(reference_rules()), sources=("report", "confirm"))
    exp = plan.load_experiment()
    return TaskContext(plan.config, tuple(plan.patient_sets(exp).values()),
                       plan.record_features if record is None else record)


def _check(co, task):
    hist = co._eval_one(task[1:])
    can = run_task(task)
    assert E.same_record(hist[0], can[0]), task[1]["name"]
    assert E.same_records(hist[1], can[1]), task[1]["name"]
    assert (hist[2] is None and can[2] is None) or (np.array_equal(hist[2], can[2]) and hist[2].dtype == can[2].dtype)
    return can


def test_every_rule_matches_the_coordinated_evaluator(co):
    ctx = _ctx()
    rules = tuned_rules(E.TUNED) + reference_rules()
    for r in rules:
        _check(co, (ctx, r.task_spec(), "report", "clean", 0, False))
    for r in [rules[2], rules[5], rules[-2], rules[-1]]:  # titrate k5, titrate k10, two-draw, nadir-guided
        _check(co, (ctx, r.task_spec(), "confirm", "medium", 5, False))
        _check(co, (ctx, r.task_spec(), "report", "medium", 3, False))


@pytest.mark.parametrize("label", sorted(RUNS))
def test_every_learner_family_matches_the_coordinated_evaluator(co, runs, label):
    ctx = _ctx()
    best = PolicySpec.agent(runs[label])
    for spec, src, noise, i, keep in ((best, "report", "clean", 0, True), (best, "confirm", "medium", 2, False),
                                      (best.with_checkpoint("last"), "report", "medium", 1, False)):
        can = _check(co, (ctx, spec.task_spec(), src, noise, i, keep))
        if keep:
            assert can[2].shape == (can[0]["n_visits"], 27) and can[2].dtype == np.float32
    seq = [k for k in can[1][0] if k.startswith("seq_")]
    assert bool(seq) == (RUNS[label][0] in ("matd3_seq", "matd3_seq_bounded"))
    assert (can[1][0]["ceiling"] is None) == (RUNS[label][0] != "matd3")  # only hard-min MATD3 has a ceiling


def test_results_do_not_depend_on_task_order_or_process(runs):
    plan = EvaluationPlan(str(E.CONFIG), (PolicySpec.agent(runs["seq"]), *reference_rules()[:2]),
                          sources=("report",), noise_levels=("medium",), limit=2)
    ctx, tasks = build_tasks(plan)
    forward = [run_task(t) for t in tasks]
    backward = [run_task(t) for t in reversed(tasks)][::-1]
    for a, b in zip(forward, backward):
        assert E.same_record(a[0], b[0]) and E.same_records(a[1], b[1])
    pooled = run_plan(plan, workers=2)
    pd.testing.assert_frame_equal(pooled.episodes, collect(tasks, forward).episodes, check_exact=True)


def test_common_random_numbers_across_policies():
    """On one key every policy sees the same patient and the same noise: the first visit, before any dose, is
    identical across policies, and the same policy twice gives identical episodes."""
    ctx = _ctx()
    firsts = []
    for r in tuned_rules(E.TUNED)[:6] + reference_rules():
        out, visits, _ = run_task((ctx, r.task_spec(), "report", "medium", 7, False))
        firsts.append((visits[0]["visit_day"], visits[0]["anc_visit_measured"], visits[0]["anc_visit_true"]))
    assert len(set(firsts)) == 1
    t = (ctx, reference_rules()[1].task_spec(), "report", "medium", 7, False)
    assert E.same_record(run_task(t)[0], run_task(t)[0])


@pytest.mark.parametrize("name", ["no_treatment", "fixed_55", "fixed_75", "fixed_100", "two_draw_reduction",
                                  "nadir_guided"])
def test_rule_baselines_match_the_pilot_evaluator_on_shared_columns(name):
    ev = E.load_script("v2rl_evaluate")
    ctx = _ctx(record=())  # the pilot evaluator recorded no per-visit features
    params = {"no_treatment": {"kind": "fixed", "dose": 0.0}, "fixed_55": {"kind": "fixed", "dose": 55.0},
              "fixed_75": {"kind": "fixed", "dose": 75.0}, "fixed_100": {"kind": "fixed", "dose": 100.0},
              "two_draw_reduction": {"kind": "two_draw_reduction"}, "nadir_guided": {"kind": "nadir_guided"}}[name]
    spec = PolicySpec.rule(name, params)
    for noise, idx in (("clean", 0), ("medium", 6)):
        h_out, h_vis = ev._work((str(E.CONFIG), ("baseline", name), noise, idx))
        c_out, c_vis, _ = run_task((ctx, spec.task_spec(), "report", noise, idx, False))
        # Labelling conventions differ between the historical evaluators (not scientific values): the pilot wrote
        # policy_group and kind="baseline"; the coordinated evaluator writes group and the rule's own kind.
        shared = [k for k in h_out if k in c_out and k != "kind"]
        assert set(h_out) - set(shared) == {"policy_group", "kind"} and "group" in c_out
        assert E.same_record({k: h_out[k] for k in shared}, {k: c_out[k] for k in shared})
        assert h_out["policy_group"] == c_out["group"] == name
        assert h_out["kind"] == "baseline" and c_out["kind"] == params["kind"]
        assert E.same_records(h_vis, [{k: v[k] for k in h_vis[0]} for v in c_vis])


def test_agent_matches_the_pilot_evaluator_on_shared_columns(runs):
    ev = E.load_script("v2rl_evaluate")
    ctx = _ctx(record=())
    spec = PolicySpec.agent(runs["matd3"])
    h_out, h_vis = ev._work((str(E.CONFIG), ("agent", str(runs["matd3"]), spec.name, "best"), "medium", 4))
    c_out, c_vis, _ = run_task((ctx, spec.task_spec(), "report", "medium", 4, False))
    shared = [k for k in h_out if k in c_out]
    assert E.same_record({k: h_out[k] for k in shared}, {k: c_out[k] for k in shared})
    assert E.same_records(h_vis, [{k: v[k] for k in h_vis[0]} for v in c_vis])


def test_statistical_input_tables_are_identical(co, runs):
    """The episodes table the statistics package reads is identical, and so is every contrast computed from it."""
    tuned = json.loads(E.TUNED.read_text())
    rules = [PolicySpec.rule(r, tuned[r]) for r in S.TITRATE_RULES]
    agents = [PolicySpec.agent(runs[k]) for k in ("td3_0", "td3_1")]
    plan = EvaluationPlan(str(E.CONFIG), tuple(agents + rules), sources=("report",), noise_levels=("clean",),
                          last_checkpoint_sources=(), keep_observation_sources=(), limit=4)
    ctx, tasks = build_tasks(plan)
    can = run_plan(plan).episodes
    hist = pd.DataFrame([co._eval_one(t[1:])[0] for t in tasks])
    pd.testing.assert_frame_equal(can, hist, check_exact=True)
    design = S.StudyDesign(name="smoke", arms={"T": "smoke_td3"}, families={"T": "t"}, contrasts=(("T", "D"),))
    a = S.contrast_table(S.Panel(can, design), 200)
    b = S.contrast_table(S.Panel(hist, design), 200)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert can.to_csv(index=False, float_format="%.6g") == hist.to_csv(index=False, float_format="%.6g")
