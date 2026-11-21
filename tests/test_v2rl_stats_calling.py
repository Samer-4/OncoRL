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

import numpy as np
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


# ------------------------------------------------------------------------------------------------ calling modes
#: (point, boot_lo, boot_hi, t_lo, t_hi, historical call, direction-consistent call)
MODES = {
    "agree above": (0.05, 0.01, 0.09, 0.02, 0.08, "higher", "higher"),
    "agree below": (-0.05, -0.09, -0.01, -0.08, -0.02, "lower", "lower"),
    "disagree, bootstrap above, t below": (0.02, 0.01, 0.04, -0.05, -0.01, "higher", C.INCONCLUSIVE),
    "disagree, bootstrap below, t above": (-0.02, -0.04, -0.01, 0.01, 0.05, "lower", C.INCONCLUSIVE),
    "bootstrap crosses zero": (0.05, -0.01, 0.09, 0.02, 0.08, "no detectable difference",
                               "no detectable difference"),
    "t crosses zero": (-0.05, -0.09, -0.01, -0.08, 0.02, "no detectable difference", "no detectable difference"),
    "both cross zero": (0.0, -0.1, 0.1, -0.2, 0.2, "no detectable difference", "no detectable difference"),
    "lower bound exactly zero": (0.05, 0.0, 0.09, 0.02, 0.08, "no detectable difference",
                                 "no detectable difference"),
    "upper bound exactly zero": (-0.05, -0.09, -0.01, -0.08, 0.0, "no detectable difference",
                                 "no detectable difference"),
    "smallest positive bounds": (1e-300, 5e-324, 1e-300, 5e-324, 1e-300, "higher", "higher"),
    "NaN bootstrap bound": (0.05, NAN, 0.09, 0.02, 0.08, "no detectable difference", "no detectable difference"),
    "point exactly zero, intervals above": (0.0, 0.01, 0.09, 0.02, 0.08, "lower", C.INCONCLUSIVE),
    "point contradicts both intervals": (-0.01, 0.01, 0.09, 0.02, 0.08, "lower", C.INCONCLUSIVE),
}


@pytest.mark.parametrize("case", sorted(MODES))
def test_named_calling_rules(case):
    point, blo, bhi, tlo, thi, hist, dirc = MODES[case]
    assert C.historical_both_intervals(point, blo, bhi, tlo, thi) == hist
    assert C.direction_consistent(point, blo, bhi, tlo, thi) == dirc
    assert C.call(point, blo, bhi, tlo, thi) == hist  # the default stays historical
    assert C.call(point, blo, bhi, tlo, thi, rule="historical_both_intervals") == hist
    assert C.call(point, blo, bhi, tlo, thi, rule="direction_consistent") == dirc


def test_rule_registry_and_default():
    assert C.DEFAULT_CALLING_RULE == "historical_both_intervals"
    assert set(C.CALLING_RULES) == {"historical_both_intervals", "direction_consistent"}
    assert C.get_calling_rule("direction_consistent") is C.direction_consistent
    with pytest.raises(ValueError, match="unknown calling rule"):
        C.call(0.1, 0.01, 0.2, 0.01, 0.2, rule="majority_vote")
    with pytest.raises(TypeError):
        C.CALLING_RULES["x"] = C.call


def test_contrast_table_applies_the_selected_rule(monkeypatch):
    from oncorl.v2rl.stats import tables

    ep = H.synthetic_episodes({"td3_clean_k10": (0.05, 13.0), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
                               "matd3_seqb-adj20_clean_k10": (0.21, 9.0)}, n_patients=30)
    p = C.Panel(ep, C.BOUNDED_K10)
    boot = C.bootstrap(p, 200)
    default = C.contrast_table(p, 200, boot=boot)
    hist = C.contrast_table(p, 200, boot=boot, calling_rule="historical_both_intervals")
    dirc = C.contrast_table(p, 200, boot=boot, calling_rule="direction_consistent")
    pd.testing.assert_frame_equal(default, hist)
    assert (dirc.drop(columns="called") == hist.drop(columns="called")).all().all()
    agree = hist.apply(lambda r: C.intervals_agree(r.boot_lo, r.boot_hi, r.t_lo, r.t_hi) is not False, axis=1)
    assert agree.all() and (dirc.called == hist.called).all()  # no disagreement here, so identical calls
    real_seed_t = tables.seed_t

    def opposing(panel, x, y, m):  # force every seed-level interval to the opposite side of the bootstrap point
        t = real_seed_t(panel, x, y, m)
        pt = boot.set_index("metric").loc[f"{x}-{y}:{m}", "point"]
        lo, hi = (-0.2, -0.1) if pt > 0 else (0.1, 0.2)
        return {**t, "t_lo": lo, "t_hi": hi}

    monkeypatch.setattr(tables, "seed_t", opposing)
    h2 = C.contrast_table(p, 200, boot=boot)
    d2 = C.contrast_table(p, 200, boot=boot, calling_rule="direction_consistent")
    both = h2.boot_excludes_0 & h2.t_excludes_0
    assert both.any()
    assert (h2.called[both] == np.where(h2.point[both] > 0, "higher", "lower")).all()  # historical: point sign
    assert (d2.called[both] == C.INCONCLUSIVE).all() and (d2.called[~both] == "no detectable difference").all()


STUDY_CONTRASTS = ["results/v2rl/bounded_k10/audit_cohort/contrasts.csv",
                   *[f"results/v2rl/{s}/contrasts_{v}.csv" for s in ("bounded_k10/report",
                                                                     "structured_critic/online/report")
                     for v in ("report_clean_best", "report_medium_best", "report_clean_last",
                               "confirm_clean_best")]]


def test_historical_study_calls_are_retained_under_both_rules():
    """Every stored contrast call is the historical rule's call. The direction-consistent rule gives the same calls
    on every stored row, because no stored contrast has intervals that disagree in direction."""
    n = 0
    for f in STUDY_CONTRASTS:
        df = pd.read_csv(ROOT / f)
        for r in df.itertuples():
            assert C.call(r.point, r.boot_lo, r.boot_hi, r.t_lo, r.t_hi) == r.called, (f, r.contrast, r.metric)
            assert C.direction_consistent(r.point, r.boot_lo, r.boot_hi, r.t_lo, r.t_hi) == r.called
            n += 1
    assert n == 18 * 2 + 18 * 4 + 24 * 4
