"""The both-intervals calling rule (src/oncorl/v2rl/stats/calling.py), checked against the frozen reference.

The reference implements the rule inline in ``contrast_table``. Every case here is also fed through the reference
code path, by giving an isolated reference instance a stubbed bootstrap and seed-level interval, so the canonical
rule is shown to be the historical one. That includes its known property: a contrast whose two intervals exclude
zero on opposite sides is still called, in the direction of the bootstrap point estimate.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

from oncorl.v2rl import stats as C

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases_calling", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
NAN = math.nan

#: (point, boot_lo, boot_hi, t_lo, t_hi, expected call, intervals agree?)
CASES = {
    "both exclude zero, above": (0.05, 0.01, 0.09, 0.02, 0.08, "higher", True),
    "both exclude zero, below": (-0.05, -0.09, -0.01, -0.08, -0.02, "lower", True),
    "only bootstrap excludes zero": (0.05, 0.01, 0.09, -0.01, 0.11, "no detectable difference", None),
    "only t excludes zero": (-0.05, -0.12, 0.02, -0.08, -0.02, "no detectable difference", None),
    "neither excludes zero": (0.01, -0.03, 0.05, -0.04, 0.06, "no detectable difference", None),
    "disagree in direction, positive point": (0.02, 0.01, 0.04, -0.05, -0.01, "higher", False),
    "disagree in direction, negative point": (-0.02, 0.01, 0.04, -0.05, -0.01, "lower", False),
    "bound exactly zero does not exclude": (0.05, 0.0, 0.09, 0.02, 0.08, "no detectable difference", None),
    "NaN t interval": (0.05, 0.01, 0.09, NAN, NAN, "no detectable difference", None),
    "zero point with both excluding": (0.0, 0.01, 0.09, 0.02, 0.08, "lower", True),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_call(case):
    point, blo, bhi, tlo, thi, expected, agree = CASES[case]
    assert C.call(point, blo, bhi, tlo, thi) == expected
    assert C.intervals_agree(blo, bhi, tlo, thi) == agree


@pytest.mark.parametrize("case", sorted(CASES))
def test_call_equals_the_reference_contrast_table_rule(case):
    point, blo, bhi, tlo, thi, expected, _ = CASES[case]
    S = H.load_reference()
    S.CONTRASTS = (("A1", "D"),)
    S.bootstrap = lambda p, n: pd.DataFrame([{"metric": f"A1-D:{m}", "point": point, "boot_lo": blo,
                                              "boot_hi": bhi} for m in S.METRICS])
    S.seed_t = lambda p, x, y, m: {"t_point": point, "t_lo": tlo, "t_hi": thi, "t_df": 4.0, "t_kind": "stub"}
    ref = S.contrast_table(None, 1)
    assert (ref.called == expected).all()
    assert (ref.boot_excludes_0 == C.excludes_zero(blo, bhi)).all()
    assert (ref.t_excludes_0 == C.excludes_zero(tlo, thi)).all()


def test_contrast_table_calls_follow_the_rule_on_data():
    ep = H.synthetic_episodes({"td3_clean_k10": (0.05, 13.0), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
                               "matd3_seqb-adj20_clean_k10": (0.21, 9.0)}, n_patients=30)
    ct = C.contrast_table(C.Panel(ep, C.BOUNDED_K10), 300)
    assert set(ct.called) >= {"no detectable difference"} and (ct.called != "no detectable difference").any()
    for r in ct.itertuples():
        assert r.called == C.call(r.point, r.boot_lo, r.boot_hi, r.t_lo, r.t_hi)
        assert r.boot_excludes_0 == C.excludes_zero(r.boot_lo, r.boot_hi)
        assert r.t_excludes_0 == C.excludes_zero(r.t_lo, r.t_hi)
