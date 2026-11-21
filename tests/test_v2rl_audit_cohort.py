"""Pre-registered audit cohort: deterministic, disjoint from the training/validation/test streams, single use."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from oncorl.pmx import population as pop
from oncorl.v2rl.data import cohort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_audit_cohort as A  # noqa: E402


def test_cohort_is_deterministic_and_uses_an_unused_stream():
    d1, _ = A.audit_draws()
    d2, _ = A.audit_draws()
    assert A.cohort_hash(d1) == A.cohort_hash(d2)
    assert A.COHORT_INDEX not in pop.COHORT_INDEX.values()
    assert {d.spawn_key[0] for d in d1} == {A.COHORT_INDEX}
    for name in ("train", "validation"):
        other = cohort(name, A.MASTER_SEED)
        assert not ({d.spawn_key for d in d1} & {d.spawn_key for d in other})
        assert not ({d.patient_id for d in d1} & {d.patient_id for d in other})
    with pytest.raises(ValueError):
        cohort("test", A.MASTER_SEED)


def test_registered_cohort_matches_and_evaluation_is_single_use(tmp_path, monkeypatch):
    reg = json.loads((ROOT / "results/v2rl/bounded_k10/audit_cohort/preregistration.json").read_text())
    assert A.cohort_hash(A.audit_draws()[0]) == reg["cohort"]["sha256_patient_deviates"]
    assert reg["bounded_models_existed_at_registration"] is False
    out = tmp_path / "ac"
    out.mkdir()
    (out / A.REG).write_text(json.dumps(reg))
    (out / "episodes.csv").write_text("x\n")
    monkeypatch.setattr(A, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="exactly once"):
        A.cmd_evaluate(SimpleNamespace(out="ac", workers=1))
