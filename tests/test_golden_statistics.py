"""Golden regression: outputs of the hash-frozen statistics module and the preserved analysis helpers (Batch 0).

On deterministic synthetic data:

* ``scripts/v2rl_bounded_stats.py`` in its registered configuration (A1, C1, B1 vs the titration rule) and in the
  structured-critic configuration (applied exactly as ``scripts/v2rl_structured_report.configure_stats`` does);
* ``src/oncorl/v2rl/analysis.py`` (``cluster_boot``, ``paired_comparisons``), which is preserved and will be
  superseded by a canonical statistics module.

Includes the both-intervals calling rule. These outputs are what a future canonical statistics module must reproduce
exactly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

EXACT = G.is_exact_platform()
REF = json.loads((GOLDEN / "statistics.json").read_text())


@pytest.fixture(scope="module")
def now() -> dict:
    return json.loads(json.dumps(G.compute_statistics()))


@pytest.mark.parametrize("part", sorted(REF))
def test_statistics_match_golden(now, part):
    diffs = G.compare(REF[part], now[part], exact=EXACT, rtol=1e-9, atol=1e-12)
    assert not diffs, "\n".join(diffs[:20])


def test_both_intervals_calling_rule(now):
    for config in ("bounded", "structured"):
        rows = now[config]["contrasts"]
        assert rows
        for r in rows:
            called = r["called"] != "no detectable difference"
            assert called == (r["boot_excludes_0"] and r["t_excludes_0"]), r
            if called:
                assert r["called"] == ("higher" if r["point"] > 0 else "lower")


def test_frozen_stats_module_configuration_is_restored(now):
    """The structured configuration mutates module globals; the golden computation must restore them."""
    import v2rl_bounded_stats as S

    assert "scripts" in sys.modules["v2rl_bounded_stats"].__file__
    assert S.CONTRASTS == (("B1", "C1"), ("B1", "A1"), ("B1", "D"), ("C1", "A1"), ("C1", "D"), ("A1", "D"))
    assert S.FAMILY == {"A1": "A", "C1": "C", "B1": "C"}
    assert set(S.NAMES) == {"A1", "C1", "B1", "D"}
