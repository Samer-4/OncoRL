"""Integrity of the cached demo data against the OncoRL v2 environment's own definitions (no simulator needed)."""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data" / "demo_data.json.gz"
REPO = HERE.parents[1]  # the OncoRL repository when run from a checkout (research files may be absent in the Space)
POLICIES = ("rule", "td3s", "matd3")
DT = 0.25


@pytest.fixture(scope="module")
def d() -> dict:
    assert DATA.exists(), "run showcase/export_demo_data.py first"
    with gzip.open(DATA) as fh:
        return json.loads(fh.read())


def _episodes(d):
    for k, e in d["episodes"].items():
        p, anc, noise, pol, seed = k.split("|")
        yield (p, anc, noise, pol, seed), e


def test_schema_and_complete_grid(d):
    assert d["schema_version"] == 1
    assert d["units"]["grid_days"] == DT and d["units"]["anc"] == "1e9 cells/L"
    pats = [p["id"] for p in d["patients"]]
    assert 6 <= len(pats) <= 12 and len(set(pats)) == len(pats)
    keys = set(d["episodes"])
    for p in pats:
        for anc in d["anc_models"]:
            for noise in ("clean", "medium"):
                assert f"{p}|{anc}|{noise}|rule|-" in keys
                for pol in ("td3s", "matd3"):
                    for s in d["seeds"]:
                        assert f"{p}|{anc}|{noise}|{pol}|{s}" in keys
    assert len(keys) == len(pats) * 4 * 2 * (1 + 2 * len(d["seeds"]))


def test_no_test_cohort_and_fresh_demo_index(d):
    pv = d["provenance"]["patients"]
    assert pv["cohort"] == "showcase_demo" and pv["cohort_index"] >= 10  # research uses 0-9; 2 = test
    assert all(p["patient_id"].startswith("showcase_demo-") for p in d["patients"])
    assert "test" not in json.dumps([p["patient_id"] for p in d["patients"]])
    assert "never built or accessed" in pv["test_cohort"]


def test_provenance_identifies_policies(d):
    pv = d["provenance"]
    assert pv["policies"]["rule"]["key"] == "tuned_titrate_k10"
    assert pv["policies"]["rule"]["spec"] == {**pv["policies"]["rule"]["spec"], "kind": "titrate", "start": 80.0,
                                              "down": 20.0, "up": 0.0}
    assert pv["policies"]["td3s"]["run"].endswith("structured_critic/online/td3s_clean_k10")
    assert pv["policies"]["matd3"]["run"].endswith("coordinated_k10/matd3_seq-adj20_clean_k10")  # n=1, not n=3/bounded
    for pid in ("td3s", "matd3"):
        assert set(pv["policies"][pid]["seeds"]) == {"0", "1", "2", "3", "4"}
        assert all(len(v["sha256"]) == 64 for v in pv["policies"][pid]["seeds"].values())
    assert pv["verification"]["mismatches"] == 0 and pv["verification"]["episodes_reproduced"] > 0
    assert pv["simulator"]["severe_anc"] == 0.5 and pv["simulator"]["mandatory_hold_anc"] == 1.5
    assert pv["simulator"]["evaluation_day"] == 189.0


def test_same_patient_baseline_for_every_strategy(d):
    base = {}
    for (p, anc, noise, pol, seed), e in _episodes(d):
        sig = (e["anc_true"][0], e["sld_true"][0], json.dumps(e["labs"][0]), json.dumps(e["scans"][0]),
               json.dumps(e["baseline"], sort_keys=True))
        base.setdefault((p, anc, noise), set()).add(sig)
    assert all(len(v) == 1 for v in base.values())


def test_series_grid_and_dsn_definition(d):
    for (_, _, noise, _, _), e in _episodes(d):
        assert len(e["anc_true"]) == len(e["sld_true"]) == int(189 / DT) + 1
        o = e["outcome"]
        iv = e["severe_intervals"]
        assert math.isclose(sum(b - a for a, b in iv), o["dsn_days"], abs_tol=1e-9)
        longest = max((b - a for a, b in iv), default=0.0)
        assert math.isclose(longest, o["longest_severe_run_days"], abs_tol=1e-9)
        assert (longest > 7.0) == (o["prolonged_severe"] > 0.5)
        # flags agree with the (4-significant-digit) cached ANC except within rounding of the 0.5 threshold
        flag = [False] * (len(e["anc_true"]) - 1)
        for a, b in iv:
            for k in range(round(a / DT), round(b / DT)):
                flag[k] = True
        for k, x in enumerate(e["anc_true"][1:]):
            if abs(x - 0.5) > 5e-4:
                assert flag[k] == (x < 0.5)
        assert math.isclose(min(e["anc_true"][1:]), o["anc_nadir"], rel_tol=1e-3)


def test_tumour_control_definition(d):
    for _, e in _episodes(d):
        s0, s1, o = e["sld_true"][0], e["sld_true"][-1], e["outcome"]
        # both ends are stored to 3 decimals (mm): tolerance = the two half-units; full precision was checked at export
        assert math.isclose(s0 * math.exp(-o["tumour_control"]), s1, abs_tol=1.1e-3, rel_tol=1e-6)
        assert math.isclose(100 * math.expm1(-o["tumour_control"]), o["pct_change_d189"], abs_tol=1e-9)


def test_doses_holds_and_visit_rules(d):
    for (_, _, _, pol, _), e in _episodes(d):
        v, o = e["visits"], e["outcome"]
        assert math.isclose(sum(x["dose"] for x in v), o["cum_dose"], abs_tol=0.01)
        assert sum(x["status"] == "given" for x in v) == o["n_doses"]
        assert sum(x["status"] == "mandatory_hold" for x in v) == o["forced_holds"]
        assert sum(x["status"] == "requested_hold" for x in v) == o["requested_holds"]
        assert len(v) == o["n_visits"]
        for i, x in enumerate(v):
            if x["status"] == "given":
                assert x["dose"] == x["request"] >= 5.0 and x["anc_measured"] >= 1.5
            elif x["status"] == "mandatory_hold":
                assert x["dose"] == 0.0 and x["anc_measured"] < 1.5
            else:
                assert x["status"] == "requested_hold"
                assert x["dose"] == 0.0 and x["request"] < 5.0 and x["anc_measured"] >= 1.5
            if i + 1 < len(v):
                gap = 21.0 if x["status"] == "given" else 7.0
                assert math.isclose(v[i + 1]["day"], x["day"] + gap)
            assert x["day"] < 168.0
            if pol == "matd3":
                assert math.isclose(x["request"], min(100.0, max(0.0, x["d_tox"] + x["d_adj"])), abs_tol=2e-3)
            else:
                assert "d_tox" not in x
        assert v[0]["day"] == 0.0 and math.isclose(sum(x["severe_days_next"] for x in v), o["dsn_days"], abs_tol=1e-9)


def test_labs_and_scans(d):
    for (_, _, noise, _, _), e in _episodes(d):
        visit_days = {x["day"] for x in e["visits"]}
        for day, val, interim in e["labs"]:
            assert float(day).is_integer()
            if not interim:
                assert val is not None  # the mandatory pre-dose count always exists
            if noise == "clean":
                assert val == e["anc_true"][round(day / DT)]
        assert visit_days <= {lab[0] for lab in e["labs"] if not lab[2]}
        for day, true, obs in e["scans"]:
            assert math.isclose(true, e["sld_true"][round(day / DT)], abs_tol=1e-3)
            if noise == "clean":
                assert obs == true
        assert [s[0] for s in e["scans"]][-1] == 189.0


def test_research_labels_are_not_policy_inputs(d):
    assert d["label_meta"]["policy_input"] is False
    for p in d["patients"]:
        for lab in p["labels"].values():
            assert lab["tumour_sensitivity"] in ("low", "intermediate", "high")
            assert lab["toxicity_susceptibility"] in ("low", "intermediate", "high")
    strata = {v["tumour_sensitivity"] for v in d["label_meta"]["patient_stratum"].values()}
    assert strata == {"low", "intermediate", "high"}  # response profiles covered by design


def test_findings_match_saved_research_tables(d):
    f = d["research_findings"]
    src = REPO / f["source"]["contrasts"]["path"]
    if not src.exists():
        pytest.skip("research tables not present (deployed Space)")
    rows = {(r["contrast"], r["metric"]): r for r in csv.DictReader(src.open())}
    for c, v in f["contrasts"].items():
        r = rows[(c, "adj")]
        assert math.isclose(float(r["point"]), v["point"], rel_tol=1e-9) and r["called"] == v["called"]
    assert f["contrasts"]["A2-A1"]["called"] == "higher"
    assert f["contrasts"]["C2-C1"]["called"] == "no detectable difference"
    assert f["contrasts"]["A2-D"]["called"] == "no detectable difference"
    assert f["prolonged_severe_pct"]["A2"] > f["prolonged_severe_pct"]["A1"]
