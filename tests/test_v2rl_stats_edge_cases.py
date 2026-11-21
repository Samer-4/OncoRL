"""Edge cases and error handling of the canonical statistics (src/oncorl/v2rl/stats).

Each case states what the frozen reference (scripts/v2rl_bounded_stats.py) does with the same input. Where the
reference produced numbers, the canonical numbers are identical and only a warning is added. Where it failed or
produced undefined results, the canonical code raises a clear ``PanelError`` or ``DesignError``.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import stats as C
from oncorl.v2rl.stats import BOUNDED_K10, DesignError, PanelError, StudyDesign

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases_edge", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
ARMS = {"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
        "matd3_seqb-adj20_clean_k10": (0.21, 9.6)}
A1, C1, B1 = (BOUNDED_K10.arms[k] for k in ("A1", "C1", "B1"))


def episodes(**kw):
    return H.synthetic_episodes(ARMS, n_patients=kw.pop("n_patients", 10), **kw)


def ref_panel(ep):
    S = H.load_reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S, S.Panel(ep)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ------------------------------------------------------------------------------------------------ missing arms
def test_missing_arm_is_skipped_with_a_warning_and_matches_the_reference():
    ep = episodes()
    ep = ep[ep.group != B1]
    with pytest.warns(C.MissingArmWarning, match="B1"):
        p = C.Panel(ep, BOUNDED_K10)
    assert p.missing_arms == ["B1"] and list(p.arms) == ["A1", "C1"]
    ct = C.contrast_table(p, 100)
    assert set(ct.contrast) == {"C1-A1", "C1-D", "A1-D"}  # every B1 contrast is skipped
    S, r = ref_panel(ep)
    pd.testing.assert_frame_equal(quiet(S.contrast_table, r, 100), ct, check_exact=True)


def test_all_arms_missing_leaves_only_the_rule():
    ep = episodes()
    ep = ep[~ep.group.isin([A1, C1, B1])]
    with pytest.warns(C.MissingArmWarning):
        p = C.Panel(ep, BOUNDED_K10)
    assert C.contrast_table(p, 20).empty and list(C.arm_table(p, 20).arm) == ["D"]


def test_missing_comparator_rule_is_an_error():
    ep = episodes()
    with pytest.raises(PanelError, match="comparator rule 'tuned_titrate_k10' has no rows"):
        C.Panel(ep[ep.group != "tuned_titrate_k10"], BOUNDED_K10)


def test_missing_frontier_rule_is_an_error():
    ep = episodes()
    with pytest.raises(PanelError, match="rule tuned_titrate_k20 does not cover every patient"):
        C.Panel(ep[ep.group != "tuned_titrate_k20"], BOUNDED_K10)


# ------------------------------------------------------------------------------------------------ duplicate keys
def test_duplicate_arm_episode_keys_are_rejected_like_the_reference():
    ep = episodes()
    dup = pd.concat([ep, ep[(ep.group == C1) & (ep.seed == 2)].head(1)])
    with pytest.raises(PanelError, match="arm C1 has duplicate patient x ANC model x seed rows"):
        C.Panel(dup, BOUNDED_K10)
    with pytest.raises(ValueError, match="duplicate"):
        ref_panel(dup)


@pytest.mark.parametrize("rule", ["tuned_titrate_k10", "tuned_titrate_k15"])
def test_duplicate_rule_episode_keys_are_rejected(rule):
    ep = episodes()
    dup = pd.concat([ep, ep[ep.group == rule].head(1)])
    with pytest.raises(PanelError, match=f"rule {rule} has duplicate"):
        C.Panel(dup, BOUNDED_K10)
    with pytest.raises(ValueError):  # the reference fails inside pandas (reindex on duplicate labels)
        ref_panel(dup)


# ------------------------------------------------------------------------------------------------ incomplete pairs
def test_missing_patient_seed_cell_is_rejected():
    ep = episodes()
    hole = ep.drop(ep[(ep.group == B1) & (ep.seed == 3)].index[:1])
    with pytest.raises(PanelError, match="arm B1 does not cover every patient x seed"):
        C.Panel(hole, BOUNDED_K10)
    with pytest.raises(ValueError, match="does not cover"):
        ref_panel(hole)


def test_unequal_family_seeds_warn_and_keep_the_reference_numbers():
    ep = episodes(seeds={B1: [0, 1, 2, 3]})
    with pytest.warns(C.SeedPairingWarning, match="family C"):
        p = C.Panel(ep, BOUNDED_K10)
    S, r = ref_panel(ep)
    pd.testing.assert_frame_equal(quiet(S.contrast_table, r, 80), quiet(C.contrast_table, p, 80), check_exact=True)
    t = quiet(C.seed_t, p, "B1", "C1", "adj")
    assert t["t_df"] == 3.0 and t["t_kind"] == "paired t (seeds)"  # paired on B1's four seeds


def test_unmatched_seed_labels_give_an_undefined_paired_interval():
    ep = episodes(seeds={B1: [0, 1, 2, 3, 9]})  # same count as C1, but seed 9 has no C1 partner
    with pytest.warns(C.SeedPairingWarning):
        p = C.Panel(ep, BOUNDED_K10)
    with pytest.warns(C.SeedSampleWarning, match="undefined"):
        t = C.seed_t(p, "B1", "C1", "tc")
    assert np.isnan(t["t_lo"]) and np.isnan(t["t_hi"])
    S, r = ref_panel(ep)
    ref = quiet(S.seed_t, r, "B1", "C1", "tc")
    assert np.isnan(ref["t_lo"]) and np.isnan(ref["t_hi"])
    row = quiet(C.contrast_table, p, 50).set_index(["contrast", "metric"]).loc[("B1-C1", "tc")]
    assert row.called == "no detectable difference" and not row.t_excludes_0


# ------------------------------------------------------------------------------------------------ cohort assignment
def test_arm_rows_outside_the_patient_set_are_rejected():
    ep = episodes()
    stray = ep[(ep.group == A1) & (ep.patient_id == 100)].assign(patient_id=999)
    with pytest.raises(PanelError, match="arm A1 has 20 row\\(s\\) outside the comparator rule's patient set"):
        C.Panel(pd.concat([ep, stray]), BOUNDED_K10)
    S, r = ref_panel(pd.concat([ep, stray]))  # the reference silently drops them
    assert 999 not in r.index.get_level_values(0)


def test_frontier_rule_rows_outside_the_patient_set_are_rejected():
    ep = episodes()
    stray = ep[(ep.group == "tuned_titrate_k5") & (ep.patient_id == 100)].assign(patient_id=999)
    with pytest.raises(PanelError, match="rule tuned_titrate_k5 has 4 patient x ANC model row\\(s\\) outside"):
        C.Panel(pd.concat([ep, stray]), BOUNDED_K10)


@pytest.mark.parametrize("col, other", [("source", "confirm"), ("noise", "medium")])
def test_mixed_sources_or_noise_levels_are_rejected(col, other):
    a = episodes()
    b = episodes(seed=5, **{col: other}).assign(patient_id=lambda d: d.patient_id + 1000)
    with pytest.raises(PanelError, match=f"mix {col} values"):
        C.Panel(pd.concat([a, b]), BOUNDED_K10)
    S, r = ref_panel(pd.concat([a, b]))  # disjoint patient keys: the reference silently pools both cohorts
    assert len(r.groups) == 20


def test_rows_of_other_groups_are_ignored():
    ep = episodes()
    other = ep[ep.group == A1].assign(group="fixed_100", source="elsewhere", dsn_days=np.nan)
    p = C.Panel(pd.concat([ep, other]), BOUNDED_K10)
    pd.testing.assert_frame_equal(C.contrast_table(p, 30), C.contrast_table(C.Panel(ep, BOUNDED_K10), 30))


# ------------------------------------------------------------------------------------------------ seed samples
def test_single_seed_gives_undefined_t_intervals_and_no_calls():
    ep = episodes(seeds={g: [0] for g in ARMS})
    p = C.Panel(ep, BOUNDED_K10)
    with pytest.warns(C.SeedSampleWarning):
        ct = C.contrast_table(p, 60)
    assert ct.t_lo.isna().all() and ct.t_hi.isna().all() and (ct.called == "no detectable difference").all()
    S, r = ref_panel(ep)
    pd.testing.assert_frame_equal(quiet(S.contrast_table, r, 60), ct, check_exact=True)
    assert C.arm_table(p, 60).seed_sd_adj.iloc[:3].isna().all()


def test_zero_seed_variation_gives_zero_width_intervals_like_the_reference():
    ep = episodes()
    base = ep[(ep.group == C1) & (ep.seed == 0)]
    ep = pd.concat([ep[ep.group != C1], *[base.assign(seed=s) for s in range(5)]])  # five identical seeds
    p = C.Panel(ep, BOUNDED_K10)
    with pytest.warns(C.SeedSampleWarning, match="no seed-to-seed variation"):
        t = C.seed_t(p, "C1", "D", "dsn")
    assert t["t_hi"] - t["t_lo"] < 1e-12 * max(1.0, abs(t["t_point"]))  # zero or rounding-level width
    S, r = ref_panel(ep)
    assert quiet(S.seed_t, r, "C1", "D", "dsn") == t


def test_welch_with_no_variation_in_either_arm():
    d = StudyDesign(name="welch_test", arms={"A1": A1, "C1": C1}, families={"A1": "A", "C1": "C"},
                    contrasts=(("C1", "A1"),))
    ep = episodes()
    a0, c0 = ep[(ep.group == A1) & (ep.seed == 0)], ep[(ep.group == C1) & (ep.seed == 0)]
    ep = pd.concat([ep[~ep.group.isin([A1, C1])], *[a0.assign(seed=s) for s in range(3)],
                    *[c0.assign(seed=s) for s in range(3)]])
    p = C.Panel(ep, d)
    with pytest.warns(C.SeedSampleWarning, match="no seed-to-seed variation"):
        t = C.seed_t(p, "C1", "A1", "tc")
    assert t["t_kind"] == "Welch t (seeds)" and t["t_hi"] - t["t_lo"] < 1e-12
    S = H.load_reference()
    H.configure_reference(S, d)
    r = quiet(S.Panel, ep, arms=dict(d.arms))
    ref = quiet(S.seed_t, r, "C1", "A1", "tc")
    assert ref.keys() == t.keys() and all(ref[k] == t[k] or (ref[k] != ref[k] and t[k] != t[k]) for k in t)


def test_invalid_bootstrap_replicate_counts():
    p = C.Panel(episodes(), BOUNDED_K10)
    for n in (0, -5, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            C.bootstrap(p, n)
    assert len(C.bootstrap(p, np.int64(3))) > 0


# ------------------------------------------------------------------------------------------------ toxicity values
@pytest.mark.parametrize("group", ["matd3_seq-adj20_clean_k10", "tuned_titrate_k15"])
@pytest.mark.parametrize("bad, match", [(np.nan, "missing or non-finite 'dsn_days'"),
                                        (np.inf, "missing or non-finite 'dsn_days'"),
                                        (-1.0, "negative 'dsn_days'")])
def test_missing_or_malformed_dsn_values_are_rejected(group, bad, match):
    ep = episodes()
    ep.loc[ep[ep.group == group].index[0], "dsn_days"] = bad
    with pytest.raises(PanelError, match=match):
        C.Panel(ep, BOUNDED_K10)


def test_non_numeric_toxicity_column_is_rejected():
    ep = episodes()
    ep["dsn_days"] = ep["dsn_days"].astype(str)
    with pytest.raises(PanelError, match="'dsn_days' must be numeric"):
        C.Panel(ep, BOUNDED_K10)


def test_missing_tumour_control_and_missing_columns_are_rejected():
    ep = episodes()
    ep.loc[ep[ep.group == A1].index[3], "tumour_control"] = np.nan
    with pytest.raises(PanelError, match="'tumour_control'"):
        C.Panel(ep, BOUNDED_K10)
    with pytest.raises(PanelError, match=r"lacks required column\(s\) \['dsn_days'\]"):
        C.Panel(episodes().drop(columns="dsn_days"), BOUNDED_K10)


def test_arm_rows_without_a_seed_are_rejected():
    ep = episodes()
    ep.loc[ep[ep.group == B1].index[0], "seed"] = np.nan
    with pytest.raises(PanelError, match="arm B1 has rows without a seed"):
        C.Panel(ep, BOUNDED_K10)


def test_nan_dsn_made_the_reference_fail_obscurely():
    """Documented difference: the reference only checked tumour control for missing values."""
    ep = episodes()
    ep.loc[ep[ep.group == B1].index[0], "dsn_days"] = np.nan
    S, r = ref_panel(ep)  # accepted by the reference ...
    with pytest.raises(RuntimeError, match="unreachable"):
        quiet(r.metrics)  # ... which then fails when evaluating the frontier at a NaN DSN


# ------------------------------------------------------------------------------------------------ out of frontier
def test_out_of_frontier_arms_are_flagged_and_extrapolated_like_the_reference():
    ep = H.synthetic_episodes({A1: (-0.1, 0.5), C1: (0.22, 8.9), B1: (0.45, 24.0)}, n_patients=10)
    p = C.Panel(ep, BOUNDED_K10)
    at = C.arm_table(p, 100).set_index("arm")
    assert not at.loc["B1", "supported"] and not at.loc["A1", "supported"] and at.loc["C1", "supported"]
    assert at.loc["D", "supported"]
    pts = p.frontier_points()
    assert not C.is_supported(at.loc["B1", "dsn"], pts) and C.is_supported(at.loc["C1", "dsn"], pts)
    ps = p.per_seed()
    assert not ps["B1"].supported.any()
    S, r = ref_panel(ep)
    pd.testing.assert_frame_equal(quiet(S.arm_table, r, 100), C.arm_table(p, 100), check_exact=True)
    pd.testing.assert_frame_equal(quiet(S.contrast_table, r, 100), C.contrast_table(p, 100), check_exact=True)


# ------------------------------------------------------------------------------------------------ design validation
GOOD = BOUNDED_K10.to_dict()


@pytest.mark.parametrize("change, match", [
    ({"arms": {}}, "no arms"),
    ({"contrasts": [["B1", "Z9"]]}, "unknown arm 'Z9'"),
    ({"contrasts": [["D", "A1"]]}, "can only be the second element"),
    ({"contrasts": [["A1", "A1"]]}, "itself"),
    ({"contrasts": [["A1", "D"], ["A1", "D"]]}, "duplicate contrasts"),
    ({"contrasts": []}, "no contrasts"),
    ({"families": {"A1": "A", "C1": "C"}}, "families must name exactly"),
    ({"rule": "tuned_titrate_k12"}, "must be a frontier rule"),
    ({"frontier_rules": ["tuned_titrate_k10"]}, "at least two"),
    ({"frontier_rules": ["tuned_titrate_k10", "tuned_titrate_k10"]}, "at least two distinct"),
    ({"arms": {"A1": "td3", "C1": "td3", "B1": "x"}}, "distinct"),
    ({"arms": {"A-1": "a", "C1": "c", "B1": "b"}, "families": {"A-1": "A", "C1": "C", "B1": "C"}}, "must match"),
    ({"arms": {"D": "a", "C1": "c", "B1": "b"}, "families": {"D": "A", "C1": "C", "B1": "C"}}, "reserved"),
    ({"arms": {"A1": "tuned_titrate_k5", "C1": "c", "B1": "b"}}, "both an arm and a frontier rule"),
    ({"kappa": 0}, "kappa"),
])
def test_invalid_designs_are_rejected(change, match):
    with pytest.raises(DesignError, match=match):
        StudyDesign.from_dict({**GOOD, **change})


def test_design_round_trip_immutability_and_files(tmp_path):
    d = StudyDesign.from_dict(GOOD)
    assert d.to_dict() == GOOD and d == BOUNDED_K10
    with pytest.raises(TypeError):
        d.arms["A1"] = "other"  # read-only mapping
    with pytest.raises(AttributeError):
        d.kappa = 15.0
    (tmp_path / "d.json").write_text(__import__("json").dumps(GOOD))
    (tmp_path / "d.yaml").write_text(__import__("yaml").safe_dump(GOOD))
    assert StudyDesign.from_file(tmp_path / "d.json") == StudyDesign.from_file(tmp_path / "d.yaml") == BOUNDED_K10
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(DesignError, match="cannot read design file"):
        StudyDesign.from_file(tmp_path / "bad.json")
    with pytest.raises(DesignError, match="unknown design fields"):
        StudyDesign.from_dict({**GOOD, "colour": "blue"})
    with pytest.raises(DesignError, match="missing required fields"):
        StudyDesign.from_dict({"name": "x"})
    with pytest.raises(DesignError, match="unknown design"):
        C.get_design("nope")


def test_last_checkpoint_design_and_seed_interval_kinds():
    last = BOUNDED_K10.with_group_suffix("@last")
    assert last.arms["A1"] == "td3_clean_k10@last" and last.contrasts == BOUNDED_K10.contrasts
    assert BOUNDED_K10.seed_interval_kind("B1", "C1") == "paired t (seeds)"
    assert BOUNDED_K10.seed_interval_kind("B1", "A1") == "Welch t (seeds)"
    assert BOUNDED_K10.seed_interval_kind("A1", "D") == "one-sample t vs rule"


def test_panel_requires_an_explicit_design():
    with pytest.raises(TypeError, match="explicit StudyDesign"):
        C.Panel(episodes(), {"A1": A1})


def test_degenerate_frontier_gives_the_reference_non_finite_values():
    """All frontier rules at the same mean DSN (e.g. a zero-toxicity subgroup): extrapolation divides by zero.

    The canonical code keeps the reference's non-finite result rather than inventing a value. The historical
    supplement labelled such rows "undefined (degenerate frontier)".
    """
    rules = {r: (tc, 0.0) for r, (tc, _) in H.FRONTIER_BASE.items()}
    ep = H.synthetic_episodes(ARMS, rules=rules, n_patients=6)
    ep.loc[ep.group.isin(list(rules)), "dsn_days"] = 0.0
    p = C.Panel(ep, BOUNDED_K10)
    can = quiet(p.metrics)
    S, r = ref_panel(ep)
    ref = quiet(r.metrics)
    assert list(can) == list(ref)
    assert all((a == b) or (np.isnan(a) and np.isnan(b)) for a, b in zip(can.values(), ref.values()))
    assert not np.isfinite(can["A1:adj"])
