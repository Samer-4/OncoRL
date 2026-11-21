"""Provenance records (src/oncorl/provenance.py): completeness, strictness, privacy, no random-state side effects."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from oncorl import provenance as P

ROOT = Path(__file__).resolve().parents[1]


def test_record_contains_every_required_part():
    rec = P.collect([ROOT / "pyproject.toml"], {"b": 1, "a": [1, 2]}, root=ROOT)
    assert rec["schema"] == "oncorl.provenance/1"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", rec["created_utc"])
    g = rec["git"]
    assert re.fullmatch(r"[0-9a-f]{40}", g["commit"]) and g["branch"] and g["describe"]
    assert isinstance(g["dirty"], bool) and g["changed_tracked_count"] >= len(g["changed_tracked_paths"])
    assert rec["python"]["version"] and rec["platform"]["system"] and rec["platform"]["machine"]
    assert rec["packages"]["numpy"] == np.__version__ and rec["packages"]["torch"] == torch.__version__.split("+")[0]
    digest = hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest()
    assert rec["files"] == {"pyproject.toml": {"sha256": digest, "bytes": (ROOT / "pyproject.toml").stat().st_size}}
    assert rec["config"]["sha256"] == P.config_sha256({"a": [1, 2], "b": 1})  # key order does not matter
    assert rec["torch_runtime"] is not None  # torch is imported by this test module


def test_config_hash_is_canonical_and_sensitive():
    assert P.config_sha256({"x": 1.0, "y": {"b": 2, "a": 1}}) == P.config_sha256({"y": {"a": 1, "b": 2}, "x": 1.0})
    assert P.config_sha256({"x": 1.0}) != P.config_sha256({"x": 1.0000001})


def test_collect_does_not_touch_random_state():
    np_state, py_state, torch_state = np.random.get_state(), random.getstate(), torch.random.get_rng_state().clone()
    P.collect([ROOT / "pyproject.toml"], {"k": 1}, root=ROOT)
    after = np.random.get_state()
    assert np_state[0] == after[0] and np.array_equal(np_state[1], after[1]) and np_state[2:] == after[2:]
    assert random.getstate() == py_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_strict_mode_raises_for_missing_file():
    with pytest.raises(P.ProvenanceError, match="not an existing regular file"):
        P.collect([ROOT / "does-not-exist.txt"], root=ROOT)


def test_non_strict_mode_records_errors_explicitly():
    rec = P.collect([ROOT / "does-not-exist.txt"], root=ROOT, strict=False)
    assert rec["files"] is None and any("does-not-exist.txt" in e for e in rec["errors"])


def test_outside_a_git_checkout_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(P.ProvenanceError, match="git"):
        P.collect(root=tmp_path)
    rec = P.collect(root=tmp_path, strict=False)
    assert rec["git"] is None and rec["errors"]


def test_no_absolute_or_home_paths_are_recorded(tmp_path):
    outside = tmp_path / "config.yaml"
    outside.write_text("a: 1\n")
    rec = P.collect([outside], root=ROOT, extra={"command": f"train --set output_dir={Path.home()}/runs"})
    assert list(rec["files"]) == ["<outside repository>/config.yaml"]
    text = json.dumps(rec)
    assert str(Path.home()) not in text and str(tmp_path) not in text
    assert rec["extra"]["command"] == "train --set output_dir=~/runs"


def test_write_json_is_atomic_and_round_trips(tmp_path):
    rec = P.collect(root=ROOT)
    out = P.write_json(rec, tmp_path / "sub" / "meta.json")
    assert json.loads(out.read_text()) == json.loads(json.dumps(rec))
    assert [p.name for p in out.parent.iterdir()] == ["meta.json"]  # no temporary file left behind


def test_command_line(tmp_path, capsys):
    assert P.main(["--file", str(ROOT / "pyproject.toml")]) == 0
    assert json.loads(capsys.readouterr().out)["files"]["pyproject.toml"]["bytes"] > 0
    assert P.main(["--file", str(ROOT / "missing.file")]) == 2
    assert "incomplete provenance" in capsys.readouterr().err
    out = tmp_path / "p.json"
    assert P.main(["--config", str(ROOT / "configs/v2rl/smoke.yaml"), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert "configs/v2rl/smoke.yaml" in rec["files"] and len(rec["config"]["sha256"]) == 64
