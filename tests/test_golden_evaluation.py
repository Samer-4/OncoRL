"""Golden regression: evaluation rows of the historical canonical evaluator (Phase 2 Batch 0).

``scripts/v2rl_coordinated._eval_one`` produced the rows behind every report from the coordinated study onward. Pins
its episode outcomes, per-visit records, recorded features, the sequential actors' composition and the played
observations. Covers three rules and deterministically initialised (untrained) agents of four learner types, on
confirmation patient 25 (validation cohort), clean and medium noise. The schema check protects the columns that the
statistics module reads. Exact on the recorded platform; numerical tolerances elsewhere.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

EXACT = G.is_exact_platform()
REF = json.loads((GOLDEN / "evaluation.json").read_text())["rows"]
#: columns read by scripts/v2rl_bounded_stats.py and the report scripts
STATS_SCHEMA = {"group", "seed", "kind", "patient_id", "anc_set", "noise", "source", "tumour_control", "dsn_days",
                "policy", "ckpt", "prolonged_severe", "cum_dose", "n_doses"}


@pytest.fixture(scope="module")
def now() -> list[dict]:
    return json.loads(json.dumps(G.compute_evaluation()))["rows"]


def test_same_tasks(now):
    assert [r["task"] for r in now] == [r["task"] for r in REF]


@pytest.mark.parametrize("i", range(len(REF)), ids=["/".join(map(str, r["task"])) for r in REF])
def test_evaluation_row_matches_golden(now, i):
    diffs = G.compare(REF[i], now[i], exact=EXACT, rtol=1e-5, atol=1e-6)
    assert not diffs, "\n".join(diffs[:20])


def test_evaluation_schema(now):
    for r in now:
        assert STATS_SCHEMA <= set(r["episode"]), STATS_SCHEMA - set(r["episode"])
        if r["episode"]["kind"] == "agent" and r["task"][2] == "clean":
            assert r["obs"] is not None and len(r["obs"]) == len(r["visits"])
        if r["task"][0].startswith("matd3_seq"):  # sequential learners record both actors' composition per visit
            assert all("seq_d_tox" in v and "seq_d_req" in v for v in r["visits"])
