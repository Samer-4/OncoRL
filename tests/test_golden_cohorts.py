"""Golden regression: synthetic-cohort definitions (Phase 2 Batch 0).

Training and validation cohorts as the RL pipeline builds them, the pre-registered audit cohort (also checked against
its registered hash), the first patients of cohorts 4-10 (docs/research/cohort_ledger.md), and one patient's
individual parameters under each ANC model. Hashes are compared on the recorded platform; the deviates themselves
are compared within tolerance everywhere.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

EXACT = G.is_exact_platform()
REF = json.loads((GOLDEN / "cohorts.json").read_text())


@pytest.fixture(scope="module")
def now() -> dict:
    return json.loads(json.dumps(G.compute_cohorts()))


def _without_hashes(x):
    if isinstance(x, dict):
        return {k: _without_hashes(v) for k, v in x.items() if k != "sha256"}
    if isinstance(x, list):
        return [_without_hashes(v) for v in x]
    return x


def test_cohort_sizes(now):
    assert now["train"]["n"] == 1000 and now["validation"]["n"] == 200
    assert now["audit"]["n"] == 200 and now["audit"]["excluded"] == 0
    assert [now[f"cohort_{i}"]["name"] for i in range(4, 11)] == list(G.LEDGER.values())


@pytest.mark.parametrize("part", sorted(REF))
def test_cohort_matches_golden(now, part):
    ref, cur = (REF[part], now[part]) if EXACT else (_without_hashes(REF[part]), _without_hashes(now[part]))
    diffs = G.compare(ref, cur, exact=EXACT, rtol=1e-12, atol=1e-12)
    assert not diffs, "\n".join(diffs[:20])


def test_audit_cohort_matches_its_preregistration(now):
    registered = json.loads((ROOT / "results/v2rl/bounded_k10/audit_cohort/preregistration.json").read_text())
    if not EXACT:
        pytest.skip("the exact cohort hash is compared on the recorded platform only (deviates are checked above)")
    assert now["audit"]["sha256"] == registered["cohort"]["sha256_patient_deviates"]
