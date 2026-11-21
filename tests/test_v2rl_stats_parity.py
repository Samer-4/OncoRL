"""Canonical statistics (src/oncorl/v2rl/stats) versus the hash-frozen reference scripts/v2rl_bounded_stats.py.

Both run in this process on identical synthetic panels, so equality is EXACT on every platform: same arithmetic,
same order, same random numbers. Each case uses a fresh, isolated instance of the reference module, configured
through its globals as the historical scripts did. The structured case uses the historical
``v2rl_structured_report.configure_stats`` itself. The Batch 0 golden fixtures are also reproduced.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import stats as C
from oncorl.v2rl.stats import BOUNDED_K10, STRUCTURED_K10, StudyDesign

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
_gspec = importlib.util.spec_from_file_location("batch0_cases_stats", ROOT / "tests" / "data" / "golden" /
                                                "batch0_cases.py")
G = importlib.util.module_from_spec(_gspec)
_gspec.loader.exec_module(G)

ARM_BASE = {"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
            "matd3_seqb-adj20_clean_k10": (0.21, 9.6), "td3s_clean_k10": (0.28, 10.0),
            "matd3_seqs-adj20_clean_k10": (0.25, 9.7)}
INDEPENDENT = StudyDesign(name="independent_test", arms={"X1": "x1", "X2": "x2", "X3": "x3"},
                          families={"X1": "a", "X2": "b", "X3": "c"},
                          contrasts=(("X2", "X1"), ("X3", "X1"), ("X3", "X2"), ("X1", "D"), ("X3", "D")),
                          names={"X1": "x one", "X2": "x two", "X3": "x three", "D": "rule"})
THREE_RULE = StudyDesign(**{**BOUNDED_K10.to_dict(), "name": "three_rule_test",
                            "frontier_rules": ["tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15"]})


def _arms(design, extra=None):
    base = {**ARM_BASE, "x1": (0.18, 9.0), "x2": (0.24, 10.5), "x3": (0.30, 13.0), **(extra or {})}
    return {g: base[g.split("@")[0]] for g in design.arms.values()}


def _case(name):
    """(design, episodes) for each parity case."""
    if name == "bounded":
        return BOUNDED_K10, H.synthetic_episodes(_arms(BOUNDED_K10))
    if name == "structured":
        return STRUCTURED_K10, H.synthetic_episodes(_arms(STRUCTURED_K10), n_patients=16)
    if name == "independent":
        return INDEPENDENT, H.synthetic_episodes(_arms(INDEPENDENT), seeds={"x1": [0, 1, 2, 3, 4], "x2": [0, 1, 2],
                                                                            "x3": [5, 6, 7, 8]})
    if name == "bounded_missing_b1":
        ep = H.synthetic_episodes(_arms(BOUNDED_K10))
        return BOUNDED_K10, ep[ep.group != BOUNDED_K10.arms["B1"]]
    if name == "bounded_unequal_family_seeds":
        return BOUNDED_K10, H.synthetic_episodes(_arms(BOUNDED_K10),
                                                 seeds={BOUNDED_K10.arms["B1"]: [0, 1, 2, 3]})
    if name == "bounded_last_checkpoint":
        d = BOUNDED_K10.with_group_suffix("@last")
        return d, H.synthetic_episodes(_arms(d), string_ids=True)
    if name == "out_of_frontier":
        return BOUNDED_K10, H.synthetic_episodes(_arms(BOUNDED_K10, {"matd3_seqb-adj20_clean_k10": (0.40, 21.0),
                                                                     "td3_clean_k10": (-0.1, 1.0)}))
    if name == "three_rule_frontier":
        return THREE_RULE, H.synthetic_episodes(_arms(THREE_RULE))
    if name == "two_seeds":
        two = {g: [0, 1] for g in BOUNDED_K10.arms.values()}
        return BOUNDED_K10, H.synthetic_episodes(_arms(BOUNDED_K10), seeds=two)
    raise KeyError(name)


CASES = ["bounded", "structured", "independent", "bounded_missing_b1", "bounded_unequal_family_seeds",
         "bounded_last_checkpoint", "out_of_frontier", "three_rule_frontier", "two_seeds"]


def _pair(name):
    design, ep = _case(name)
    S = H.load_reference()
    arms = H.configure_reference(S, design)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S, S.Panel(ep, arms=arms), C.Panel(ep, design)


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@pytest.fixture(scope="module", params=CASES)
def pair(request):
    return (request.param, *_pair(request.param))


def _same(a, b):
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b and type(a) is type(b)


# ------------------------------------------------------------------------------------------------ frontier
def test_polyline_is_identical_including_extrapolation_and_ties():
    S = H.load_reference()
    rng = np.random.default_rng(3)
    point_sets = [[(0.0, 4.0), (0.15, 8.0), (0.28, 12.0), (0.35, 16.0)],
                  [(0.35, 16.0), (0.0, 4.0), (0.28, 12.0), (0.15, 8.0)],          # unsorted input
                  [(0.1, 5.0), (0.2, 5.0), (0.3, 9.0)],                           # zero-length segment
                  [(0.1, 5.0), (0.3, 9.0)]]
    def outcome(fn, d, pts):
        try:
            return fn(d, pts)
        except ZeroDivisionError as exc:  # extrapolating a zero-length end segment fails in both, identically
            return type(exc)

    for pts in point_sets:
        for d in [*np.linspace(0, 20, 81), 5.0, 9.0, *rng.uniform(-5, 30, 50)]:
            assert outcome(C.polyline, float(d), pts) == outcome(S.polyline, float(d), pts)
    assert outcome(C.polyline, 4.0, point_sets[2]) is ZeroDivisionError
    with pytest.raises(ValueError, match="NaN"):
        C.polyline(float("nan"), point_sets[0])
    with pytest.raises(ValueError, match="two points"):
        C.polyline(5.0, [(0.1, 5.0)])


# ------------------------------------------------------------------------------------------------ panel
def test_panel_internals_are_identical(pair):
    _, _, ref, can = pair
    assert ref.index.equals(can.index)
    assert list(ref.rules) == list(can.rules)
    for r in ref.rules:
        for a, b in zip(ref.rules[r], can.rules[r]):
            assert np.array_equal(a, b)
    assert list(ref.arms) == list(can.arms) and ref.seeds == can.seeds
    for L in ref.arms:
        for a, b in zip(ref.arms[L], can.arms[L]):
            assert np.array_equal(a, b) and a.dtype == b.dtype
    assert len(ref.groups) == len(can.groups) and all(np.array_equal(a, b) for a, b in zip(ref.groups, can.groups))


def test_point_metrics_are_identical(pair):
    _, _, ref, can = pair
    a, b = ref.metrics(), can.metrics()
    assert list(a) == list(b)
    assert all(_same(a[k], b[k]) for k in a)


def test_per_seed_metrics_are_identical(pair):
    _, _, ref, can = pair
    a, b = ref.per_seed(), can.per_seed()
    assert list(a) == list(b)
    for L in a:
        pd.testing.assert_frame_equal(a[L], b[L], check_exact=True)


@pytest.mark.parametrize("n, seed", [(1, 20261115), (150, 20261115), (150, 7)])
def test_bootstrap_is_identical(pair, n, seed):
    _, S, ref, can = pair
    pd.testing.assert_frame_equal(_quiet(S.bootstrap, ref, n, seed), _quiet(C.bootstrap, can, n, seed),
                                  check_exact=True)


def test_seed_t_is_identical_for_every_contrast_and_metric(pair):
    _, S, ref, can = pair
    checked = 0
    for x, y in can.design.contrasts:
        if x not in can.arms or (y != "D" and y not in can.arms):
            continue
        for m in C.METRICS:
            a, b = _quiet(S.seed_t, ref, x, y, m), _quiet(C.seed_t, can, x, y, m)
            assert list(a) == list(b) and all(_same(a[k], b[k]) for k in a), (x, y, m, a, b)
            checked += 1
    assert checked > 0


def test_contrast_and_arm_tables_are_identical(pair):
    _, S, ref, can = pair
    pd.testing.assert_frame_equal(_quiet(S.contrast_table, ref, 200), _quiet(C.contrast_table, can, 200),
                                  check_exact=True)
    pd.testing.assert_frame_equal(_quiet(S.arm_table, ref, 200), _quiet(C.arm_table, can, 200), check_exact=True)


def test_precomputed_bootstrap_gives_identical_tables(pair):
    _, _, _, can = pair
    boot = _quiet(C.bootstrap, can, 120)
    pd.testing.assert_frame_equal(_quiet(C.contrast_table, can, 120), _quiet(C.contrast_table, can, 120, boot=boot),
                                  check_exact=True)
    pd.testing.assert_frame_equal(_quiet(C.arm_table, can, 120), _quiet(C.arm_table, can, 120, boot=boot),
                                  check_exact=True)


# ------------------------------------------------------------------------------------------------ random numbers
class _Recorder:
    """Wraps a real Generator and records every call (name, arguments) and its output."""

    def __init__(self, gen, log):
        self._gen, self._log = gen, log

    def integers(self, *args, **kwargs):
        out = self._gen.integers(*args, **kwargs)
        self._log.append(("integers", args, tuple(sorted(kwargs.items())), np.asarray(out).tolist()))
        return out

    def __getattr__(self, name):  # any other method would be a change in consumption
        self._log.append((name, "UNEXPECTED"))
        return getattr(self._gen, name)


def _recorded(fn, monkeypatch, *args):
    log, gens = [], []
    real = np.random.default_rng

    def fake(seed=None):
        g = real(seed)
        gens.append(g)
        log.append(("default_rng", seed))
        return _Recorder(g, log)

    monkeypatch.setattr(np.random, "default_rng", fake)
    try:
        result = _quiet(fn, *args)
    finally:
        monkeypatch.setattr(np.random, "default_rng", real)
    return result, log, [g.bit_generator.state for g in gens]


@pytest.mark.parametrize("case", ["bounded", "structured", "independent", "bounded_unequal_family_seeds",
                                  "bounded_missing_b1"])
def test_bootstrap_random_number_consumption_is_identical(case, monkeypatch):
    S, ref, can = _pair(case)
    r_ref, log_ref, st_ref = _recorded(S.bootstrap, monkeypatch, ref, 40, 20261115)
    r_can, log_can, st_can = _recorded(C.bootstrap, monkeypatch, can, 40, 20261115)
    assert log_ref == log_can and st_ref == st_can
    assert not any(e[1] == "UNEXPECTED" for e in log_can)
    per_rep = 1 + len({can.design.families[L] for L in can.arms})
    if case == "bounded_unequal_family_seeds":
        per_rep += 1  # B1's 4 seeds cannot reuse C1's 5-seed family draw: one extra independent draw
    assert len(log_can) == 1 + 40 * per_rep
    pd.testing.assert_frame_equal(r_ref, r_can, check_exact=True)


# ---------------------------------------------------------------------------------------- historical configuration
def test_structured_design_equals_the_historical_configure_stats(monkeypatch):
    """STRUCTURED_K10 is exactly what v2rl_structured_report.configure_stats writes into the module globals."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("_structured_report_for_stats", ROOT / "scripts" /
                                                  "v2rl_structured_report.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    S = H.load_reference()
    monkeypatch.setattr(R, "S", S)  # configure the isolated instance, never the shared module
    R.configure_stats(dict(R.ARMS))
    assert dict(R.ARMS) == dict(STRUCTURED_K10.arms) and list(R.ARMS) == list(STRUCTURED_K10.arms)
    assert S.FAMILY == dict(STRUCTURED_K10.families) and S.CONTRASTS == STRUCTURED_K10.contrasts
    assert all(S.NAMES[k] == v for k, v in STRUCTURED_K10.names.items())
    ep = H.synthetic_episodes(_arms(STRUCTURED_K10), n_patients=12)
    ref = _quiet(S.contrast_table, S.Panel(ep, arms=dict(R.ARMS)), 100)
    pd.testing.assert_frame_equal(ref, _quiet(C.contrast_table, C.Panel(ep, STRUCTURED_K10), 100), check_exact=True)
    assert "v2rl_bounded_stats" not in sys.modules or sys.modules["v2rl_bounded_stats"].CONTRASTS[0] == ("B1", "C1")


def test_bounded_design_equals_the_registered_module_defaults():
    S = H.load_reference()
    assert dict(BOUNDED_K10.arms) == S.ARMS and list(BOUNDED_K10.arms) == list(S.ARMS)
    assert dict(BOUNDED_K10.families) == S.FAMILY and BOUNDED_K10.contrasts == S.CONTRASTS
    assert dict(BOUNDED_K10.names) == S.NAMES and BOUNDED_K10.rule == S.RULE
    assert BOUNDED_K10.frontier_rules == S.TITRATE and C.METRICS == S.METRICS and C.KEY == S.KEY
    assert C.DESIGNS["audit_cohort_k10"] is BOUNDED_K10


# ---------------------------------------------------------------------------------------- Batch 0 golden fixtures
GOLDEN = json.loads((ROOT / "tests" / "data" / "golden" / "statistics.json").read_text())
EXACT = G.is_exact_platform()


def _records(df):
    return json.loads(json.dumps(G.to_py(df.to_dict(orient="records"))))


def test_canonical_reproduces_the_batch0_golden_statistics():
    pts = [(0.0, 4.0), (0.15, 8.0), (0.28, 12.0), (0.35, 16.0)]
    now = {"polyline": [G.to_py(C.polyline(d, pts)) for d in (2.0, 4.0, 6.5, 8.0, 11.0, 15.9, 18.0)]}
    p = C.Panel(G.synthetic_episodes(list(BOUNDED_K10.arms.values())), BOUNDED_K10)
    now["bounded"] = {"contrasts": _records(C.contrast_table(p, 300)), "arms": _records(C.arm_table(p, 300)),
                      "per_seed": {k: _records(v) for k, v in p.per_seed().items()}}
    p2 = C.Panel(G.synthetic_episodes(list(STRUCTURED_K10.arms.values())), STRUCTURED_K10)
    now["structured"] = {"contrasts": _records(C.contrast_table(p2, 300)), "arms": _records(C.arm_table(p2, 300))}
    ref = {**GOLDEN, "structured": {k: v for k, v in GOLDEN["structured"].items() if k != "interaction"}}
    for part in ("polyline", "bounded", "structured"):
        diffs = G.compare(json.loads(json.dumps(ref[part])), json.loads(json.dumps(now[part])), exact=EXACT,
                          rtol=1e-9, atol=1e-12)
        assert not diffs, (part, diffs[:10])
