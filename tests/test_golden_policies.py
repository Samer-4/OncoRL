"""Golden regression: rule-policy decisions and the outcomes they produce (Phase 2 Batch 0).

Every reference and tuned rule (no treatment, fixed 55 and 100 mg/m², two-draw reduction, nadir-guided, tuned
taper and the tuned titration rules for kappa 10 and 15) on training patients 0 (clean) and 1 (medium noise) under
all four ANC models. Pins rule logic, the mandatory hold rules, measurement noise and the simulator outcomes.
Exact on the recorded platform; numerical tolerances (discrete decisions still exact) elsewhere.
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
REF = json.loads((GOLDEN / "policies.json").read_text())


@pytest.fixture(scope="module")
def now() -> dict:
    return json.loads(json.dumps(G.compute_policies()))


def test_same_rules(now):
    assert set(now) == set(REF) == set(G.rule_specs())


@pytest.mark.parametrize("rule", sorted(REF))
def test_rule_matches_golden(now, rule):
    diffs = G.compare(REF[rule], now[rule], exact=EXACT, rtol=1e-7, atol=1e-9)
    assert not diffs, "\n".join(diffs[:20])


def test_rule_behavioural_invariants(now):
    """Platform-independent: hold rules, dose bounds and fixed-dose semantics."""
    for rule, episodes in now.items():
        for ep in episodes:
            for v in ep["visits"]:
                assert 0.0 <= v["dose"] <= 100.0
                if v["anc_visit_measured"] < 1.5:  # mandatory label hold on the MEASURED pre-dose count
                    assert v["held"] and v["dose"] == 0.0 and v["hold_reason"] == "anc_below_threshold"
                if v["held"]:
                    assert v["dose"] == 0.0
                else:
                    assert v["dose"] >= 5.0 and v["hold_reason"] is None
            if rule == "fixed_100":
                assert {v["dose"] for v in ep["visits"]} <= {0.0, 100.0}
            if rule == "no_treatment":
                assert ep["n_doses"] == 0 and ep["cum_dose"] == 0.0
