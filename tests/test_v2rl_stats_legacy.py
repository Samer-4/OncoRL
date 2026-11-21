"""LEGACY κ10–κ15 straight-line frontier (src/oncorl/v2rl/stats/legacy.py) versus the historical report scripts.

The history (S5), coordinated (S7) and n-step (S8) reports each implemented the line inline. The legacy module must
reproduce all three exactly, including the slope-sensitivity factor and the history report's extrapolation flag. It
must always identify itself as legacy, and must coincide with the current polyline inside the κ10–κ15 DSN range.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from oncorl.v2rl import stats as C
from oncorl.v2rl.stats import legacy as L

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases_legacy", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def _script(name):
    spec = importlib.util.spec_from_file_location(f"_legacy_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))  # v2rl_nstep_report imports v2rl_coordinated_report by name
    try:
        return {n: _script(n) for n in ("v2rl_coordinated_report", "v2rl_history_report", "v2rl_nstep_report")}
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", L.LegacyMethodWarning)
        return fn(*a, **k)


def test_every_legacy_function_warns_and_is_not_exported_by_the_package():
    k10, k15 = (0.15, 8.0), (0.28, 12.0)
    for call in (lambda: L.linear_frontier(9.0, k10, k15), lambda: L.legacy_adj(0.2, 9.0, k10, k15),
                 lambda: L.legacy_extrapolated(9.0, k10, k15)):
        with pytest.warns(L.LegacyMethodWarning, match="LEGACY"):
            call()
    assert not hasattr(C, "linear_frontier") and "legacy" not in " ".join(C.__all__)
    assert L.LEGACY_FRONTIER_RULES == ("tuned_titrate_k10", "tuned_titrate_k15")


def test_linear_frontier_equals_the_coordinated_and_history_formulas(reports):
    co, hi = reports["v2rl_coordinated_report"], reports["v2rl_history_report"]
    rng = np.random.default_rng(5)
    for _ in range(300):
        k10 = (float(rng.normal(0.15, 0.05)), float(rng.uniform(5, 9)))
        k15 = (float(rng.normal(0.28, 0.05)), float(rng.uniform(9.5, 13)))
        tc, d = float(rng.normal(0.2, 0.1)), float(rng.uniform(0, 25))
        rr = {"tuned_titrate_k10": k10, "tuned_titrate_k15": k15}
        assert _quiet(L.linear_frontier, d, k10, k15) == co._line(rr, "tuned_titrate_k10", "tuned_titrate_k15", d)
        assert _quiet(L.legacy_adj, tc, d, k10, k15) == hi._adj(tc, d, rr)
        assert _quiet(L.legacy_extrapolated, d, k10, k15) == (not (k10[1] <= d <= k15[1]))


@pytest.mark.parametrize("slope_scale", [1.0, 0.5, 1.5])
def test_slope_sensitivity_equals_the_coordinated_and_nstep_reports(reports, slope_scale):
    co, ns = reports["v2rl_coordinated_report"], reports["v2rl_nstep_report"]
    ep = H.synthetic_episodes({"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.22, 13.5)},
                              n_patients=10)
    rules = ["tuned_titrate_k10", "tuned_titrate_k15"]
    groups = {"A": "td3_clean_k10", "C": "matd3_seq-adj20_clean_k10"}
    panel = co.Panel(ep, groups, rules)
    rows = np.arange(len(panel.index))
    out_co = co._metrics(panel, rows, None, slope_scale)
    ns_panel = co.Panel(ep, {"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10"}, rules)
    out_ns = ns._metrics(ns_panel, rows, None, slope_scale)
    k10, k15 = ((panel.rules[r]["tumour_control"].mean(), panel.rules[r]["dsn_days"].mean()) for r in rules)
    for letter, ns_label in (("A", "A1"), ("C", "C1")):
        tc, ds = out_co[f"{letter}:tc"], out_co[f"{letter}:dsn"]
        expected = _quiet(L.legacy_adj, tc, ds, k10, k15, slope_scale)
        assert out_co[f"{letter}:adj"] == expected
        assert out_ns[f"{ns_label}:adj"] == expected


def test_history_report_extrapolation_flag(reports):
    hi = reports["v2rl_history_report"]
    ep = H.synthetic_episodes({"td3_clean_k10": (0.20, 9.4), "td3-hist_clean_k10": (0.24, 14.0)}, n_patients=8)
    panel = hi.Panel(ep, {"A": "td3_clean_k10", "B": "td3-hist_clean_k10"}, ["tuned_titrate_k10", "tuned_titrate_k15"])
    res = hi.boot_panel(panel, 20, np.random.default_rng(0)).set_index("metric")
    k10, k15 = ((panel.rules[r]["tumour_control"].mean(), panel.rules[r]["dsn_days"].mean())
                for r in ("tuned_titrate_k10", "tuned_titrate_k15"))
    for letter in ("A", "B"):
        d = res.loc[f"{letter}:dsn", "point"]
        assert bool(res.loc[f"{letter}:adj", "extrapolated"]) == _quiet(L.legacy_extrapolated, d, k10, k15)
        assert res.loc[f"{letter}:adj", "point"] == _quiet(L.legacy_adj, res.loc[f"{letter}:tc", "point"], d, k10, k15)


def test_compare_frontiers_documents_the_difference():
    ep = H.synthetic_episodes({"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.30, 15.0),
                               "matd3_seqb-adj20_clean_k10": (0.05, 5.0)}, n_patients=12)
    p = C.Panel(ep, C.BOUNDED_K10)
    with pytest.warns(L.LegacyMethodWarning):
        cmp = L.compare_frontiers(p).set_index("arm")
    m = p.metrics()
    pts = dict(zip(p.rules, p.frontier_points()))
    d10, d15 = pts["tuned_titrate_k10"][1], pts["tuned_titrate_k15"][1]
    for arm, r in cmp.iterrows():
        assert r.adj_polyline == m[f"{arm}:adj"] and r.supported_polyline == (arm == "D" or bool(m[f"{arm}:supported"]))
        inside = d10 <= r.dsn <= d15
        assert r.extrapolated_legacy == (not inside)
        if inside:
            assert r.difference == 0.0  # the same segment, the same arithmetic
    assert cmp.loc["C1", "extrapolated_legacy"] and cmp.loc["C1", "difference"] != 0.0  # beyond κ15: E1 territory
    assert cmp.loc["D", "difference"] == 0.0


def test_compare_frontiers_needs_k10_and_k15():
    design = C.StudyDesign(**{**C.BOUNDED_K10.to_dict(), "name": "no_k15",
                              "frontier_rules": ["tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k20"]})
    with pytest.warns(C.MissingArmWarning):
        p = C.Panel(H.synthetic_episodes({"td3_clean_k10": (0.2, 9.4)}, n_patients=6), design)
    with pytest.raises(ValueError, match="tuned_titrate_k15"):
        _quiet(L.compare_frontiers, p)
