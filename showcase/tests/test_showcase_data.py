"""Integrity tests of the showcase data and the deployable build (research simulation only; synthetic patients).

    python3 -m pytest -q showcase/tests            # standard library + pytest; no simulator needed

They re-read the exported shards, the manifest, the population file and (when present) the frozen research tables,
checkpoints and the v1 cache, and check every claim the page relies on. Tests that need research artifacts which are
not in git (checkpoints) skip when those files are absent.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "showcase" / "data"
OUT = ROOT / "showcase" / "static_space"
GRID, N, END = 0.25, 757, 189.0
ANC = ("hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007")
NOISE = ("clean", "medium")
SEEDS = ("0", "1", "2", "3", "4")
FINAL = ("blx", "lxn", "rule_opt", "btd3", "td3n", "td3c")
S22_ARM = {"blx": "BLX", "lxn": "LXn", "btd3": "BTD3", "td3n": "TD3n", "td3c": "TD3c"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads((DATA / "manifest.json").read_text())


@lru_cache(maxsize=None)
def shard(pid: str, anc: str, noise: str) -> dict:
    return json.loads(gzip.decompress((DATA / manifest()["policies"][pid]["shards"][f"{anc}|{noise}"]["file"]).read_bytes()))


def all_shards():
    for pid, pol in manifest()["policies"].items():
        for k in pol["shards"]:
            anc, nz = k.split("|")
            yield pid, anc, nz, shard(pid, anc, nz)


def all_episodes():
    for pid, anc, nz, sh in all_shards():
        for key, ep in sh["episodes"].items():
            yield pid, anc, nz, key, ep


# ------------------------------------------------------------------------------------------ manifest and identity
def test_manifest_schema_and_cohort():
    m = manifest()
    assert m["schema_version"] == 2
    assert m["cohort"]["name"] == "showcase_demo" and m["cohort"]["index"] == 10 and m["cohort"]["master_seed"] == 20261112
    assert m["units"]["grid_days"] == GRID
    ids = [p["id"] for p in m["patients"]]
    assert ids == [f"P{i:02d}" for i in range(1, 13)]
    assert len({p["patient_id"] for p in m["patients"]}) == 12
    for p in m["patients"]:
        assert p["patient_id"].startswith("showcase_demo-")
        assert p["spawn_key"][0] == 10, "showcase draws must come from ledger cohort index 10"


def test_patients_are_the_v1_selection():
    """The 12 patients equal the v1 policy-independent stratified selection (4 per tumour-sensitivity tertile)."""
    m = manifest()
    v1 = json.loads(gzip.decompress((ROOT / "showcase/huggingface_space/data/demo_data.json.gz").read_bytes()))
    assert [(p["id"], p["patient_id"], p["index"]) for p in v1["patients"]] == \
        [(p["id"], p["patient_id"], p["index"]) for p in m["patients"]]
    strata = [p["tumour_response"] for p in m["patients"]]
    assert {s: strata.count(s) for s in set(strata)} == {"low": 4, "intermediate": 4, "high": 4}


def test_no_research_test_patient_is_a_showcase_patient():
    ids = {p["patient_id"] for p in manifest()["patients"]}
    found = 0
    for f in list((ROOT / "results/studies/bayes_lex/eval").glob("*/test_medium/seed_*/episodes.csv")) + \
            list((ROOT / "results/studies/external_benchmark/eval").glob("*/heldout_medium/seed_*/episodes.csv")):
        with open(f, newline="") as fh:
            test_ids = {r["patient_id"] for r in csv.DictReader(fh)}
        assert not ids & test_ids
        found += 1
    if not found:
        pytest.skip("research evaluation tables not present")


def test_default_patient_rule_is_policy_independent():
    m = manifest()
    first = next(p["id"] for p in m["patients"] if p["scenarios"]["hansson_2010|medium"]["toxicity"] == "sensitive")
    assert m["default_patient"]["id"] == first
    assert "no strategy outcome" in m["default_patient"]["rule"]


def test_toxicity_labels_follow_the_s22_definition():
    for p in manifest()["patients"]:
        assert set(p["scenarios"]) == {f"{a}|{n}" for a in ANC for n in NOISE}
        for sc in p["scenarios"].values():
            assert sc["toxicity"] == ("sensitive" if sc["ref_dsn_days"] > 10.0 else "tolerant")
        # the v1 tertile labels are kept separately and are never used as the S22 label
        assert set(p["labels"]) == set(ANC)


def test_policy_identities_are_distinct():
    pols = manifest()["policies"]
    assert len({p["label"] for p in pols.values()}) == len(pols)
    assert "rule_opt" in pols and "rule_anc" in pols and pols["rule_opt"]["label"] != pols["rule_anc"]["label"]
    assert pols["rule_opt"]["arm"] == "RULE" and pols["rule_anc"]["arm"] == "tuned_titrate_k10"
    for pid in FINAL:
        assert pid in pols, f"final policy {pid} missing"


def test_every_expected_setting_is_complete():
    m = manifest()
    pats = {p["id"] for p in m["patients"]}
    for pid, pol in m["policies"].items():
        assert set(pol["shards"]) == {f"{a}|{n}" for a in ANC for n in NOISE}, pid
        for k, s in pol["shards"].items():
            assert s["seeds"] == (list(SEEDS) if pol["seeded"] else ["-"]), (pid, k)
            assert set(s["patients"]) == pats
            assert s["episodes"] == 12 * len(s["seeds"])


def test_shard_checksums_and_headers():
    m = manifest()
    for pid, anc, nz, sh in all_shards():
        meta = m["policies"][pid]["shards"][f"{anc}|{nz}"]
        assert sha(DATA / meta["file"]) == meta["sha256"]
        assert (sh["policy"], sh["anc_model"], sh["noise"]) == (pid, anc, nz)
        assert sh["patients_sha256"] == m["patients_sha256"]
        assert sh["cohort"]["index"] == 10 and sh["grid_days"] == GRID and sh["n_grid"] == N
        assert [(p["id"], p["patient_id"], p["index"]) for p in sh["patients"]] == \
            [(p["id"], p["patient_id"], p["index"]) for p in m["patients"]]
        for key, ep in sh["episodes"].items():
            pat, a, n, p, seed = key.split("|")
            assert (a, n, p) == (anc, nz, pid)
            assert ep["meta"]["patient_id"] == next(q["patient_id"] for q in m["patients"] if q["id"] == pat)
            assert ep["meta"]["seed"] == seed


def test_final_checkpoints_match_the_preregistration():
    reg_p = ROOT / "results/studies/bayes_lex/test/preregistration.json"
    reg = json.loads(reg_p.read_text())
    pols = manifest()["policies"]
    for pid, arm in S22_ARM.items():
        for s in SEEDS:
            sp = reg["arms"][f"{arm}/seed_{s}"]
            ck = pols[pid]["checkpoints"][s]
            assert ck["sha256"] == sp["checkpoint_sha256"], (pid, s)
            p = ROOT / ck["checkpoint"]
            if p.exists():
                assert sha(p) == sp["checkpoint_sha256"]
    blx = {s: Path(pols["blx"]["checkpoints"][s]["checkpoint"]).name for s in SEEDS}
    assert blx == {"0": "ep_1249.pt", "1": "ep_0999.pt", "2": "ep_2999.pt", "3": "ep_1499.pt", "4": "ep_2499.pt"}
    lxn = {s: Path(pols["lxn"]["checkpoints"][s]["checkpoint"]).name for s in SEEDS}
    assert lxn == {"0": "ep_2999.pt", "1": "ep_2499.pt", "2": "ep_2749.pt", "3": "ep_1499.pt", "4": "ep_1999.pt"}
    assert pols["rule_opt"]["checkpoints"]["-"]["rule"] == "T_s90_d30_u20_th1.5"


def test_reproduction_checks_were_recorded():
    for pid, pol in manifest()["policies"].items():
        v = pol["verification"]
        if pid.startswith("mcts"):
            assert v["episodes"] >= 1 and "loader reproduction check only" in v["note"]
        elif pol["tier"] in ("final", "external"):
            assert v["episodes"] >= 12 and v["outcome_values"] > 0, pid
        else:
            assert v["v1"]["episodes_identical"] > 0


# ------------------------------------------------------------------------------------------ episode content
def test_every_episode_is_consistent_with_its_outcome_record():
    for pid, anc, nz, key, ep in all_episodes():
        o = ep["outcome"]
        assert len(ep["anc_true"]) == N and len(ep["sld_true"]) == N, key
        assert all(math.isfinite(x) for x in ep["anc_true"] + ep["sld_true"]), key
        # severe days: the canonical intervals, (k, k+1] counted at the interval end, sum exactly to the outcome
        si = ep["severe_intervals"]
        assert sum(b - a for a, b in si) == o["dsn_days"], key
        assert max([b - a for a, b in si], default=0.0) == o["longest_severe_run_days"], key
        assert all(si[i][1] < si[i + 1][0] for i in range(len(si) - 1)), key
        assert o["prolonged_severe"] == float(o["longest_severe_run_days"] > 7.0)
        # tumour: TC = -ln(SLD189 / SLD0); pct change is its exact transform; cached SLD agrees to rounding
        assert math.isclose(o["pct_change_d189"], 100 * (math.exp(-o["tumour_control"]) - 1), rel_tol=1e-9, abs_tol=1e-9)
        ratio = math.exp(-o["tumour_control"])  # SLDs are cached to 3 decimals (half-unit error 5e-4 mm each)
        assert abs(ep["sld_true"][-1] - ep["sld_true"][0] * ratio) <= 5e-4 * (1 + ratio) + 1e-9, key
        vis = ep["visits"]
        assert vis[0]["day"] == 0.0
        given = [v for v in vis if v["status"] == "given"]
        assert o["n_doses"] == len(given)
        assert o["forced_holds"] == sum(v["status"] == "mandatory_hold" for v in vis)
        assert o["requested_holds"] == sum(v["status"] == "requested_hold" for v in vis)
        assert abs(sum(v["dose"] for v in given) - o["cum_dose"]) < 0.01, key
        assert o["n_visits"] == len(vis)
        assert math.isclose(sum(v["severe_days_next"] for v in vis), o["dsn_days"], abs_tol=1e-9)
        for i, v in enumerate(vis):
            assert v["status"] in ("given", "mandatory_hold", "requested_hold")
            if v["status"] == "given":
                assert 5.0 - 1e-3 <= v["dose"] <= 100.0 and v["anc_measured"] >= 1.5 - 1e-3
            else:
                assert v["dose"] == 0.0
            if v["status"] == "mandatory_hold":
                assert v["anc_measured"] < 1.5
            if v["status"] == "requested_hold":
                assert v["request"] < 5.0 and v["anc_measured"] >= 1.5 - 1e-3
            gap = 21.0 if v["status"] == "given" else 7.0
            if i + 1 < len(vis):
                assert vis[i + 1]["day"] == v["day"] + gap, key
            else:
                assert v["day"] + gap >= 168.0 - 1e-9
        for day, val, interim in ep["labs"]:
            assert day == round(day) and day <= END
            if nz == "clean":
                assert val is not None


def test_meter_at_day_189_equals_the_outcome():
    """Python twin of explorer.js `metrics`: the cumulative severe-day meter at day 189 equals dsn_days."""
    for pid, anc, nz, key, ep in all_episodes():
        t = END
        sev = sum(min(b, t) - a for a, b in ep["severe_intervals"] if a < t)
        assert sev == ep["outcome"]["dsn_days"], key


def test_same_baseline_for_every_strategy():
    base = {}
    for pid, anc, nz, key, ep in all_episodes():
        pat = key.split("|")[0]
        sig = (ep["anc_true"][0], ep["sld_true"][0], json.dumps(ep["labs"][0]), json.dumps(ep["scans"][0]),
               ep["baseline"]["anc_lab"], ep["baseline"]["sld_scan"])
        base.setdefault((pat, anc, nz), set()).add(sig)
    assert base and all(len(v) == 1 for v in base.values())
    m = manifest()
    for p in m["patients"]:
        for a in ANC:
            for n in NOISE:
                ref = m["baselines"][f"{p['index']}|{a}|{n}"]
                (sig,) = base[(p["id"], a, n)]
                assert math.isclose(sig[0], ref[0], rel_tol=1e-3) and math.isclose(sig[1], ref[1], rel_tol=1e-5)


def test_bayesian_episodes_carry_causal_belief_records():
    for pid, anc, nz, key, ep in all_episodes():
        bayes = manifest()["policies"][pid]["bayes"]
        for i, v in enumerate(ep["visits"]):
            if not bayes:
                assert "belief" not in v and "pred_exec" not in v
                continue
            b = v["belief"]
            assert len(b["raw"]) == 16 and b["ref_doses"] == [25.0, 50.0, 75.0, 100.0]
            for j in range(4):
                assert math.isclose(b["nadir_ref"][j], math.exp(3 * b["raw"][j]), rel_tol=2e-3)
                assert math.isclose(b["severe_ref"][j], 7 * b["raw"][4 + j], abs_tol=2e-3)
            if i == 0:  # nothing has been observed after a dose yet: no accrued toxicity in the belief
                assert b["dsn_past"] == 0.0 and b["budget_left"] == 10.0
            assert ("pred_exec" in v) == (v["status"] == "given")


def test_earlier_policies_equal_the_v1_cache():
    v1 = json.loads(gzip.decompress((ROOT / "showcase/huggingface_space/data/demo_data.json.gz").read_bytes()))
    old_id = {"rule_anc": "rule", "td3s": "td3s", "matd3": "matd3"}
    n = 0
    for pid in old_id:
        if pid not in manifest()["policies"]:
            pytest.skip("earlier tier not exported")
    for pid, anc, nz, key, ep in all_episodes():
        if pid not in old_id:
            continue
        pat, a, z, _, s = key.split("|")
        old = v1["episodes"][f"{pat}|{a}|{z}|{old_id[pid]}|{s}"]
        new = {k: v for k, v in ep.items() if k != "meta"}
        assert json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True), key
        n += 1
    assert n == len(v1["episodes"])


# ------------------------------------------------------------------------------------------ population data
@lru_cache(maxsize=1)
def pop() -> dict:
    return json.loads((DATA / "population.json").read_text())


def _csv(path):
    with open(ROOT / path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_population_sources_unchanged():
    for k, s in pop()["sources"].items():
        assert sha(ROOT / s["path"]) == s["sha256"], k


def test_s22_arms_equal_the_frozen_csv():
    rows = {r["arm"]: r for r in _csv("results/studies/bayes_lex/report/arms_test_medium.csv")}
    arms = pop()["s22"]["arms"]
    assert [a["id"] for a in arms] == ["BLX", "LXn", "BTD3", "TD3n", "TD3c", "RULE"]
    for a in arms:
        for k in ("tc", "tc_lo", "tc_hi", "dsn", "dsn_lo", "dsn_hi", "viol_share", "viol_share_lo", "viol_share_hi", "adj"):
            assert a[k] == float(rows[a["id"]][k]), (a["id"], k)
    a = {x["id"]: x for x in arms}
    assert a["BLX"]["tc"] == 0.25062130199675003 and a["BLX"]["dsn"] == 3.9485 and a["BLX"]["viol_share"] == 0.0755
    assert a["RULE"]["viol_share"] == 0.3025 and a["LXn"]["viol_share"] == 0.08575


def test_s22_frontier_contrasts_subgroups_prediction():
    s = pop()["s22"]
    fr = _csv("results/studies/bayes_lex/report/frontier_points_test_medium.csv")
    assert len(s["frontier"]) == len(fr) == 23
    assert sorted((float(r["dsn"]), float(r["tc"])) for r in fr) == [(p["dsn"], p["tc"]) for p in s["frontier"]]
    conf = {c["contrast"]: c for c in s["contrasts"] if c["metric"] == "adj" and c["family"] == "confirmatory"}
    assert set(conf) == {"BLX-LXn", "BLX-BTD3", "BTD3-TD3n", "BLX-RULE"}
    assert all(c["decision"] == "inconclusive" for c in conf.values())
    assert conf["BLX-LXn"]["point"] == 0.014007580321554775
    sec = {c["contrast"]: c["decision"] for c in s["contrasts"] if c["metric"] == "adj" and c["family"] == "secondary"}
    assert sec["BLX-TD3n"] == "superior" and sec["LXn-TD3n"] == "superior" and sec["LXn-RULE"] == "equivalent"
    assert s["subgroup_sizes"] == {"sensitive": 425, "tolerant": 375}
    assert len(s["subgroups"]) == len(_csv("results/studies/bayes_lex/report/subgroups_test_medium.csv"))
    tn = s["toxicity_by_noise"]
    assert [k for k, v in tn.items() if v["comparable_toxicity"]] == ["medium", "high"]
    courses = sorted({int(r["subset"].split()[1]) for r in s["prediction_error"] if r["subset"].startswith("course")})
    assert courses == [1, 2, 3, 4, 6, 8]
    d = s["derived"]
    assert math.isclose(d["dsn_reduction_blx_vs_rule"], 1 - 3.9485 / 8.34625)
    assert d["viol_sensitive_blx"] == 0.14211764705882354 and d["viol_sensitive_rule"] == 0.5694117647058824


def test_s21_is_separate_and_uses_the_right_views():
    s21, s22 = pop()["s21"], pop()["s22"]
    assert s21["cohort"]["ledger_index"] == 11 and s22["cohort"]["ledger_index"] == 12
    assert "frontier" not in s21
    r200 = {r["arm"]: r for r in _csv("results/studies/external_benchmark/report/arms_heldout_medium.csv")}
    r100 = {r["arm"]: r for r in _csv("results/studies/external_benchmark/report/arms_heldout100_medium.csv")}
    for a in s21["arms"]:
        src = r100 if a["id"].startswith("MCTS") else r200
        assert a["patients"] == (100 if a["id"].startswith("MCTS") else 200)
        for k in ("tc", "tc_lo", "tc_hi", "dsn", "dsn_lo", "dsn_hi", "viol_share"):
            assert a[k] == float(src[a["id"]][k]), (a["id"], k)
    mg = next(a for a in s21["arms"] if a["id"] == "MCTS_G")
    assert mg["tc"] < 0 and mg["tc_lo"] < 0  # negative tumour control is kept, never clamped
    m = {x["comparator"]: x for x in s21["matched_toxicity"]}
    assert {k: v["decision"] for k, v in m.items() if k != "MCTS_G"} == {
        "RTD3": "superior", "TD3": "superior", "OC_N": "superior", "OC_NN": "superior", "MCTS_T": "inconclusive",
        "RULE": "inconclusive"}
    assert m["MCTS_G"]["claim"].startswith("withheld")
    assert round(m["RTD3"]["point"], 3) == 0.158 and round(m["OC_NN"]["point"], 3) == 0.065


# ------------------------------------------------------------------------------------------ the build
def test_build_matches_its_sources():
    bm_p = OUT / "build_manifest.json"
    if not bm_p.exists():
        pytest.skip("static_space not built")
    bm = json.loads(bm_p.read_text())
    for rel, f in bm["files"].items():
        assert sha(OUT / rel) == f["sha256"], rel
        src = (DATA / rel[len("data/"):]) if rel.startswith("data/") else (ROOT / "showcase/static_src" / rel)
        assert src.exists() and sha(src) == f["sha256"], f"{rel} is stale: rebuild"
    names = set(bm["files"])
    assert not any(n.endswith((".pt", ".npz", ".pkl", ".py", ".pyc")) for n in names)
    assert {"index.html", "README.md", "LICENSE", "data/manifest.json", "data/population.json"} <= names
    readme = (OUT / "README.md").read_text()
    assert "sdk: static" in readme and "app_file: index.html" in readme and "license: mit" in readme


def test_no_em_dashes_in_user_facing_text():
    for p in list((ROOT / "showcase/static_src").glob("*.html")) + list((ROOT / "showcase/static_src/js").glob("*.js")):
        assert "—" not in p.read_text(), p
