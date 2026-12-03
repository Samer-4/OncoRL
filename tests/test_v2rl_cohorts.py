"""The machine-readable cohort ledger (src/oncorl/v2rl/cohorts.py) against the historical ledger, scripts and records.

Every registered research cohort is drawn with the canonical function and compared with the draws of the script that
defined it (scripts unchanged). Collision, extent and malformed-input refusals never draw a patient.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from oncorl.pmx import population as pop
from oncorl.v2rl import cohorts as C
from oncorl.v2rl.config import ANC_SETS, load_experiment
from oncorl.v2rl.data import cohort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_audit_cohort as A  # noqa: E402
import v2rl_critic_fix as cf  # noqa: E402
import v2rl_offline_critic as oc  # noqa: E402
import v2rl_offline_critic_diff as dx  # noqa: E402
import v2rl_structured_critic as sc  # noqa: E402
import v2rl_structured_posttrain as pt  # noqa: E402

GOLDEN = ROOT / "tests" / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases_cohorts", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
EXACT = G.is_exact_platform()


def _showcase():
    path = ROOT / "showcase" / "export_demo_data.py"
    spec = importlib.util.spec_from_file_location("_showcase_export_demo_data", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # constants and class definitions only; main() is not run
    return m


@pytest.fixture
def no_drawing(monkeypatch):
    """Any patient draw or individualisation fails the test (refusals must happen before drawing)."""
    def boom(*a, **k):
        raise AssertionError("a patient was drawn")
    monkeypatch.setattr(pop, "draw_patient", boom)
    monkeypatch.setattr(pop, "individualize", boom)


# ------------------------------------------------------------------------------------------------ the ledger
def test_next_free_index_is_13_and_the_ledger_matches_its_document():
    assert C.next_free_index() == 13
    assert sorted(C.LEDGER) == list(range(13))
    assert C.ledger_document_differences((ROOT / C.LEDGER_DOCUMENT).read_text()) == []
    assert C.LEDGER_MASTER_SEED == pop.DEFAULT_MASTER_SEED == load_experiment(
        ROOT / "configs/v2rl/pilot.yaml").cohort_master_seed
    assert C.NOISE_MASTER_SEED == load_experiment(ROOT / "configs/v2rl/pilot.yaml").noise.master_seed
    for name, idx in pop.COHORT_INDEX.items():  # the population module's fixed indices
        assert C.LEDGER[idx].name == name
    assert [i for i, e in C.LEDGER.items() if not e.rl_buildable] == [2]


def test_document_drift_is_detected():
    text = (ROOT / C.LEDGER_DOCUMENT).read_text()
    assert C.ledger_document_differences(text.replace("`structured_dev`", "`structured_devx`"))
    assert C.ledger_document_differences(text.replace("Next free cohort index: 13", "Next free cohort index: 14"))
    assert C.ledger_document_differences(text.replace("| 9 | `structured_posttrain`", "| 99 | `structured_posttrain`"))
    extra = {**C.LEDGER, 13: dataclasses.replace(C.LEDGER[10], index=13, name="new_cohort")}
    assert any("13" in d for d in C.ledger_document_differences(text, extra))
    assert C.next_free_index(extra) == 14 and C.next_free_index({}) == 0


def test_ledger_is_read_only():
    with pytest.raises(TypeError):
        C.LEDGER[13] = C.LEDGER[10]  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        C.LEDGER[3].name = "x"  # type: ignore[misc]


def test_ledger_agrees_with_the_defining_scripts():
    """Index, name and drawn extent of every research cohort, as the scripts and their records define them."""
    from oncorl.v2rl.contrib.bayeslex import patients as bl
    from oncorl.v2rl.contrib.extbench import patients as xb

    plan4 = json.loads((ROOT / "results/v2rl/offline_critic/plan.json").read_text())["cohort"]
    sh = _showcase()
    defined = {3: (A.COHORT_INDEX, A.COHORT_NAME, A.N_PATIENTS),
               4: (oc.COHORT_INDEX, oc.COHORT_NAME, plan4["patients_drawn"]),
               5: (dx.COHORT_INDEX, dx.COHORT_NAME, dx.N_PATIENTS),
               6: (cf.COHORT_INDEX, cf.COHORT_NAME, cf.N_CONFIRM),
               7: sc.DEV, 8: sc.CONF, 9: pt.COHORT,
               10: (sh.DEMO_INDEX, sh.DEMO_COHORT, sh.POOL),
               11: (xb.HELDOUT_INDEX, xb.HELDOUT_NAME, xb.HELDOUT_N),
               12: (bl.TEST_INDEX, bl.TEST_NAME, bl.TEST_N)}
    for idx, (i, name, n) in defined.items():
        e = C.LEDGER[idx]
        assert (e.index, e.name, e.drawn) == (i, name, n), idx
    assert (plan4["cohort_index"], plan4["cohort_name"], plan4["master_seed"]) == (4, "offline_critic",
                                                                                  C.LEDGER_MASTER_SEED)
    assert sh.USED_INDICES == set(range(10)) and set(C.LEDGER) - sh.USED_INDICES == {10, 11, 12}


# ------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("index,name,error", [
    (3, "offline_critic", C.CohortCollisionError),  # registered index, different name
    (13, "audit", C.CohortCollisionError),  # registered name, different index
    (4, "audit", C.CohortCollisionError),
    (11, "new_cohort", C.CohortCollisionError),  # index 11 is the external benchmark's held-out cohort
    (12, "new_cohort", C.CohortCollisionError),  # index 12 is the Bayesian lexicographic study's test cohort
    (13, "new_cohort", C.UnregisteredCohortError),  # never registered: register before drawing
    (14, "new_cohort", C.UnregisteredCohortError),
])
def test_collisions_and_unregistered_cohorts_are_refused_before_drawing(no_drawing, index, name, error):
    with pytest.raises(error):
        C.draw_validated(index, name, 1)
    with pytest.raises(error):
        C.check_registration(index, name)


def test_test_cohort_and_extents_are_refused_before_drawing(no_drawing):
    with pytest.raises(C.CohortError, match="held-out test cohort"):
        C.draw_validated(2, "test", 1)
    with pytest.raises(C.CohortExtentError):
        C.draw_validated(3, "audit", 201)
    with pytest.raises(C.CohortExtentError):
        C.draw_validated(9, "structured_posttrain", 1, start=24)
    with pytest.raises(C.CohortExtentError):
        C.draw_validated(0, "train", 2, start=999)


@pytest.mark.parametrize("args", [(-1, "audit", 1), (3.0, "audit", 1), (True, "audit", 1), ("3", "audit", 1),
                                  (3, "", 1), (3, None, 1), (3, "audit", -1), (3, "audit", 1.5), (3, "audit", True),
                                  (3, "audit", 1, -2), (3, "audit", 1, "0")])
def test_malformed_requests_are_refused(no_drawing, args):
    with pytest.raises(C.CohortError):
        C.draw_validated(*args)


def test_a_new_index_is_drawable_only_once_registered():
    """Registration is a ledger entry. The stub ledger is local to the test and uses index 10000, far from the next
    free research index (13), so no research cohort index is ever drawn by a test."""
    stub = {**C.LEDGER, 10_000: C.CohortEntry(10_000, "unit_test_stub", 2, "2", "tests", "unit test", "test only")}
    with pytest.raises(C.UnregisteredCohortError):
        C.draw_validated(10_000, "unit_test_stub", 2)
    with pytest.raises(C.CohortCollisionError):
        C.draw_validated(10_000, "audit", 2, ledger=stub)
    c = C.draw_validated(10_000, "unit_test_stub", 2, ledger=stub)
    assert [d.spawn_key for d in c.patients] == [(10_000, 0), (10_000, 1)]
    assert C.next_free_index() == 13  # the real ledger is unchanged


def test_importing_the_module_draws_nothing():
    code = ("from oncorl.pmx import population as p\n"
            "def boom(*a, **k): raise SystemExit('drew on import')\n"
            "p.draw_patient = p.individualize = p.build_cohort = boom\n"
            "import oncorl.v2rl.cohorts\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------------------------------------ parity
def _same_draws(a, b) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def test_training_and_validation_cohorts_equal_the_rl_pipeline():
    assert _same_draws(C.draw_validated(0, "train", 1000).patients, cohort("train", C.LEDGER_MASTER_SEED))
    assert _same_draws(C.draw_validated(1, "validation", 200).patients, cohort("validation", C.LEDGER_MASTER_SEED))


def test_research_cohorts_equal_the_defining_scripts():
    audit, excl = A.audit_draws()
    c3 = C.draw_validated(3, "audit", 200)
    assert _same_draws(c3.patients, audit) and excl == [] and c3.excluded == ()
    o4, ex4 = oc.cohort_draws(120)
    assert _same_draws(C.draw_validated(4, "offline_critic", 120).aligned(), o4) and ex4 == []
    for script, idx, name, n in ((dx.draws5, 5, "offline_critic2", 120), (cf.draws6, 6, "critic_fix_confirm", 60)):
        ref, ex = script(range(n))
        assert C.draw_validated(idx, name, n).by_index == ref and ex == []
    spec, ex = sc.cohort_spec([(sc.DEV, 0), (sc.CONF, 100)])  # (simulation id, index, name, patient) of valid draws
    canon = [(off + i, idx, name, i) for (idx, name, n), off in ((sc.DEV, 0), (sc.CONF, 100))
             for i, _ in C.draw_validated(idx, name, n).draws]
    assert canon == spec and ex == [] and len(spec) == 92
    spec9, ex9 = sc.cohort_spec([(pt.COHORT, 0)])  # the post-training script draws through cohort_spec
    assert [(i, 9, "structured_posttrain", i) for i, _ in C.draw_validated(9, "structured_posttrain", 24).draws] == \
        spec9 and ex9 == [] and len(spec9) == 24


def test_showcase_pool_equals_the_first_60_valid_draws():
    """export_demo_data pools the first 60 draws valid under every ANC model (ozawa circ0 5.0): none was excluded,
    so the pool is patients 0-59, and the exported demo patients are among them."""
    v1 = json.loads((ROOT / "showcase/huggingface_space/data/provenance.json").read_text())["provenance"]["patients"]
    sh = json.loads((ROOT / "showcase/data/patients.json").read_text())  # the 2026-12-03 export's patient record
    v2 = {"excluded_draws": sh["label_meta"]["pool"]["excluded_draws"], "cohort": sh["cohort"]["name"],
          "cohort_index": sh["cohort"]["index"], "master_seed": sh["cohort"]["master_seed"],
          "indices": [p["index"] for p in sh["patients"]]}
    c = C.draw_validated(10, "showcase_demo", 60)
    for prov in (v1, v2):
        assert c.excluded == () and len(c.patients) == 60 and prov["excluded_draws"] == []
        assert (prov["cohort"], prov["cohort_index"], prov["master_seed"]) == ("showcase_demo", 10, C.LEDGER_MASTER_SEED)
        assert set(prov["indices"]) <= {i for i, _ in c.draws}
    assert v1["indices"] == v2["indices"]
    assert ANC_SETS == tuple(pop.ANC_PARAMETER_SETS)
    assert load_experiment(ROOT / "configs/v2rl/pilot.yaml").env.ozawa_circ0 == C.VALIDATION_CIRC0


def test_exclusions_match_the_scripts(monkeypatch):
    """With some draws made invalid, the canonical exclusions equal each script's (none occurred in practice)."""
    real = pop.individualize

    def individualize(d, key, *a, **k):
        if d.spawn_key[1] in (1, 4) and key == "kloft_2006":
            raise pop.InvalidDrawError(f"forced for {d.patient_id}")
        return real(d, key, *a, **k)
    monkeypatch.setattr(pop, "individualize", individualize)
    c4 = C.draw_validated(4, "offline_critic", 6)
    o4, ex4 = oc.cohort_draws(6)
    assert c4.aligned() == o4 and [dict(e) for e in c4.excluded] == ex4
    assert [e["patient_index"] for e in c4.excluded] == [1, 4] and c4.aligned()[1] is None
    ref5, ex5 = dx.draws5(range(6))
    assert C.draw_validated(5, "offline_critic2", 6).by_index == ref5
    assert [dict(e) for e in C.draw_validated(5, "offline_critic2", 6).excluded] == ex5
    monkeypatch.setattr(A, "N_PATIENTS", 6)
    a3, ex3 = A.audit_draws()
    c3 = C.draw_validated(3, "audit", 6)
    assert c3.patients == a3 and [{k: e[k] for k in ("patient_id", "reason")} for e in c3.excluded] == ex3


# ------------------------------------------------------------------------------------------------ hashes
def test_registered_audit_hash_is_reproduced():
    (h,) = C.verify_registered_hashes(ROOT)
    assert (h.index, h.name, h.patients_included, h.excluded) == (3, "audit", 200, 0)
    if not EXACT:
        pytest.skip("the exact cohort hash is compared on the recorded platform only (deviates are checked above)")
    assert h.ok and h.computed == h.registered


def test_cohort_hash_equals_the_script_and_the_batch0_goldens():
    ref = json.loads((GOLDEN / "cohorts.json").read_text())
    for idx in range(4, 11):
        draws = C.draw_validated(idx, C.LEDGER[idx].name, 4).patients
        assert C.cohort_hash(draws) == A.cohort_hash(draws)
        gold = ref[f"cohort_{idx}"]
        assert gold["name"] == C.LEDGER[idx].name
        assert [d.patient_id for d in draws] == [r["patient_id"] for r in gold["first"]]
        for d, r in zip(draws, gold["first"]):
            assert [k for k, _ in sorted(d.z.items())] == [x[0] for x in r["z"]]
            assert [v for _, v in sorted(d.z.items())] == pytest.approx([x[1] for x in r["z"]], rel=1e-12, abs=1e-12)
            assert list(d.z_lesion) == pytest.approx(r["z_lesion"], rel=1e-12, abs=1e-12)
        if EXACT:
            assert C.cohort_hash(draws) == gold["sha256"]
    if EXACT:
        assert C.cohort_hash(C.draw_validated(0, "train", 1000).patients) == ref["train"]["sha256"]
        assert C.cohort_hash(C.draw_validated(1, "validation", 200).patients) == ref["validation"]["sha256"]


def test_a_tampered_registration_is_detected(tmp_path):
    reg = json.loads((ROOT / C.AUDIT_REGISTRATION).read_text())
    reg["cohort"]["sha256_patient_deviates"] = "0" * 64
    p = tmp_path / C.AUDIT_REGISTRATION
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(reg))
    (h,) = C.verify_registered_hashes(tmp_path)
    assert not h.ok
    reg["cohort"]["master_seed"] = 1
    p.write_text(json.dumps(reg))
    with pytest.raises(C.CohortError, match="master seed"):
        C.verify_registered_hashes(tmp_path)
    reg["cohort"].update(master_seed=C.LEDGER_MASTER_SEED, cohort_name="audit2")
    p.write_text(json.dumps(reg))
    with pytest.raises(C.CohortCollisionError):
        C.verify_registered_hashes(tmp_path)
