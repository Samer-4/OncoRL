"""The canonical evaluator reproduces saved research evaluation rows (needs the gitignored artifacts).

The checkpoints and saved tables are read only, and nothing under results/ is written. The sampled episodes cover
every coordinated rule and every learner family behind a published result: TD3, hard-min MATD3 with the executed
critic, coordinated MATD3, bounded coordinated MATD3, TD3 with the structured critic, and coordinated MATD3 with the
structured critic. They include best and last checkpoints. Values are compared exactly at the saved files' CSV
precision (``%.6g``), episode rows and visit rows alike.
"""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import pandas as pd
import pytest

from oncorl.v2rl.evaluation import EvaluationPlan, PolicySpec, reference_rules, tuned_rules, verify_against
from oncorl.v2rl.evaluation.runner import build_tasks, collect, run_task

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_cases_saved", ROOT / "tests" / "data" /
                                               "evaluation_cases.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
pytestmark = pytest.mark.slow

COORD = "results/v2rl/coordinated_k10/eval"
BOUNDED = "results/v2rl/bounded_k10/eval"
STRUCT = "results/v2rl/structured_critic/online/eval"
A1 = "results/v2rl/pilot/td3_clean_k10/seed_0"
B = "results/v2rl/pilot/matd3-hard_min-exec_clean_k10/seed_0"
C1 = "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0"
B1 = "results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10/seed_0"
A2 = "results/v2rl/structured_critic/online/td3s_clean_k10/seed_0"
C2 = "results/v2rl/structured_critic/online/matd3_seqs-adj20_clean_k10/seed_0"
VISIT_KEY = ["policy", "source", "noise", "patient_id", "anc_set", "visit"]


def _artifacts(evals, runs):
    files = [f"{e}/{f}" for e in evals for f in ("episodes.csv", "visits.csv.gz")]
    return files + [f"{r}/{c}.pt" for r in runs for c in ("best", "last")]


def _reproduce(policies, want, saved_dir):
    plan = EvaluationPlan(str(E.CONFIG), tuple(policies))
    _, tasks = build_tasks(plan)
    sel = [t for t in tasks if (t[1]["name"], t[2], t[3], t[4]) in want]
    assert len(sel) == len(want)
    new = collect(sel, [run_task(t) for t in sel])
    saved = pd.read_csv(ROOT / saved_dir / "episodes.csv", low_memory=False)
    rep = verify_against(new.episodes, saved)
    assert rep["matched_rows"] == len(sel) and rep["recomputed_rows_not_in_saved"] == 0, rep
    assert rep["all_exact_at_csv_precision"], {g: v for g, v in rep["groups"].items()
                                               if not v["exact_at_csv_precision"]}
    # visits: through the same CSV writer as the saved file, then value by value
    nv = pd.read_csv(io.StringIO(new.visits.to_csv(index=False, float_format="%.6g")), low_memory=False)
    sv = pd.read_csv(ROOT / saved_dir / "visits.csv.gz", low_memory=False)
    m = nv.merge(sv, on=VISIT_KEY, suffixes=("", "_saved"))
    assert len(m) == len(nv) > 0
    for c in [c for c in nv.columns if c not in VISIT_KEY]:
        a, b = m[c], m[f"{c}_saved"]
        same = (a == b) | (a.isna() & b.isna())
        assert same.all(), (c, int((~same).sum()))
    return len(sel), len(nv)


@pytest.mark.requires_artifacts(*_artifacts([COORD], [A1, B, C1]))
def test_coordinated_study_rows_are_reproduced():
    rules = tuned_rules(E.TUNED) + reference_rules()
    agents = [PolicySpec.agent(ROOT / r) for r in (A1, B, C1)]
    want = {(r.name, "report", "clean", 0) for r in rules} | {(r.name, "confirm", "clean", 0) for r in rules}
    for a in agents:
        want |= {(a.name, "report", "clean", 0), (a.name, "report", "medium", 37), (a.name, "confirm", "clean", 5),
                 (a.name + "@last", "report", "clean", 0)}
    n_ep, n_vis = _reproduce(agents + rules, want, COORD)
    assert n_ep == 2 * 16 + 4 * 3


@pytest.mark.requires_artifacts(*_artifacts([BOUNDED], [B1]))
def test_bounded_study_rows_are_reproduced():
    a = PolicySpec.agent(ROOT / B1)
    _reproduce([a], {(a.name, "report", "clean", 0), (a.name, "report", "medium", 11),
                     (a.name + "@last", "report", "clean", 2)}, BOUNDED)


@pytest.mark.requires_artifacts(*_artifacts([STRUCT], [A2, C2]))
def test_structured_study_rows_are_reproduced():
    agents = [PolicySpec.agent(ROOT / r) for r in (A2, C2)]
    want = {(a.name, "report", "clean", 0) for a in agents} | {(a.name, "confirm", "clean", 3) for a in agents}
    _reproduce(agents, want, STRUCT)
