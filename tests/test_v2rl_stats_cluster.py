"""Cluster bootstrap and paired comparisons (src/oncorl/v2rl/stats/cluster.py) versus src/oncorl/v2rl/analysis.py.

``analysis.py`` is preserved unchanged. The canonical port must reproduce it exactly, apart from the approved policy
alias ``label_reduction`` -> ``two_draw_reduction`` (errata N1).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import analysis
from oncorl.v2rl import stats as C

ROOT = Path(__file__).resolve().parents[1]
ANC = ("hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007")


def episodes(groups: dict[str, str], seed: int = 11, n_patients: int = 12, seeds: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g, kind in groups.items():
        for s in range(seeds if kind == "agent" else 1):
            for i in range(n_patients):
                for a in ANC:
                    for n in ("clean", "medium"):
                        rows.append({"policy_group": g, "kind": kind, "policy": f"{g}/seed_{s}", "patient_id": i,
                                     "anc_set": a, "noise": n, "tumour_control": rng.normal(0.2, 0.2),
                                     "dsn_days": abs(rng.normal(9, 4)), "cum_dose": rng.uniform(300, 800)})
    return pd.DataFrame(rows)


PILOT_STYLE = {"agent_b": "agent", "agent_a": "agent", "fixed_100": "baseline", "fixed_55": "baseline",
               "fixed_75": "baseline", "label_reduction": "baseline", "nadir_guided": "baseline",
               "no_treatment": "baseline"}
CURRENT_STYLE = {**{k: v for k, v in PILOT_STYLE.items() if k != "label_reduction"}, "two_draw_reduction": "baseline"}


def test_cluster_boot_is_identical():
    ep = episodes(PILOT_STYLE)
    for col in ("tumour_control", "dsn_days"):
        for n, seed in ((1, 0), (500, 0), (500, 3)):
            d = ep[ep.policy_group == "agent_a"]
            assert C.cluster_boot(d, col, n, seed) == analysis.cluster_boot(d, col, n, seed)


def test_historical_names_give_identical_rows_with_the_canonical_label():
    ep = episodes(PILOT_STYLE)
    ref = analysis.paired_comparisons(ep, 300)
    can = C.paired_comparisons(ep, 300)
    assert "label_reduction" in set(ref.B) and "label_reduction" not in set(can.B)
    expected = ref.assign(B=ref.B.replace({"label_reduction": "two_draw_reduction"}))
    pd.testing.assert_frame_equal(can, expected, check_exact=True)


def test_current_names_keep_the_baseline_the_historical_code_drops():
    ep = episodes(CURRENT_STYLE)
    ref = analysis.paired_comparisons(ep, 300)
    can = C.paired_comparisons(ep, 300)
    assert "two_draw_reduction" not in set(ref.B)  # errata N1: silently dropped by analysis.py
    assert (can.B == "two_draw_reduction").sum() == 2 * 2  # two agents x two noise levels
    rest = can[can.B != "two_draw_reduction"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rest, ref, check_exact=True)  # every other row unchanged, same order


def test_alias_normalisation_does_not_modify_the_input():
    ep = episodes(PILOT_STYLE)
    before = ep.copy()
    out = C.normalize_policy_names(ep)
    pd.testing.assert_frame_equal(ep, before)
    assert "label_reduction" in set(ep.policy_group) and "two_draw_reduction" in set(out.policy_group)
    assert C.canonical_policy_name("label_reduction") == "two_draw_reduction"
    assert C.canonical_policy_name("nadir_guided") == "nadir_guided"
    assert dict(C.POLICY_ALIASES) == {"label_reduction": "two_draw_reduction"}
    with pytest.raises(TypeError):
        C.POLICY_ALIASES["x"] = "y"


def test_table_with_both_names_is_rejected():
    ep = episodes({**PILOT_STYLE, "two_draw_reduction": "baseline"})
    with pytest.raises(C.AliasConflictError, match="label_reduction"):
        C.paired_comparisons(ep, 50)


def test_incomplete_pairs_are_dropped_like_the_reference():
    ep = episodes(CURRENT_STYLE)
    ep = ep.drop(ep[(ep.policy_group == "fixed_100") & (ep.patient_id == 0)].index)
    can = C.paired_comparisons(ep, 100)
    ref = analysis.paired_comparisons(ep, 100)
    pd.testing.assert_frame_equal(can[can.B != "two_draw_reduction"].reset_index(drop=True), ref, check_exact=True)
    assert set(can[can.B == "fixed_100"].n) == {(12 - 1) * 4}
    assert set(can[can.B == "fixed_75"].n) == {12 * 4}


#: SHA-256 of src/oncorl/v2rl/analysis.py as preserved since tag v2rl-snapshot-2026-11-20 (Phase 2 keeps it unchanged)
ANALYSIS_SHA256 = "d7b4e47f70585e33dbcd07009bfda4f7d96f0d8dae8625dc23b8fba49380e753"


def test_historical_analysis_code_is_unchanged():
    """The alias lives in the canonical module only. analysis.py keeps its historical name (errata N1)."""
    path = ROOT / "src" / "oncorl" / "v2rl" / "analysis.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ANALYSIS_SHA256
    assert '"label_reduction"' in path.read_text()
    assert 'name, status, stop_below_floor = "two_draw_reduction"' in (ROOT / "src" / "oncorl" / "v2rl" /
                                                                      "policies.py").read_text()
