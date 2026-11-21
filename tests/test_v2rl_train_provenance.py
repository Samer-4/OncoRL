"""scripts/v2rl_train.py provenance: run_metadata.json is additive and changes no scientific output.

Runs the real command line twice on a tiny smoke configuration, with and without provenance, and compares every
output of the training run. Also checks that a provenance failure starts no training.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.provenance import config_sha256, sha256_file
from oncorl.v2rl.config import load_experiment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v2rl" / "smoke.yaml"
TINY = {"train.episodes": 6, "train.warmup_episodes": 2, "train.eval_every_episodes": 3,
        "train.checkpoint_every_episodes": 3, "train.selection_patients": 1}
BYTE_IDENTICAL = ("config.yaml", "selection.csv", "updates.csv", "trainer_state.json", "best.pt", "last.pt")
pytestmark = pytest.mark.slow


def run_cli(out: Path, run_name: str, *extra: str, env: dict | None = None) -> subprocess.CompletedProcess:
    sets = [x for k, v in {**TINY, "output_dir": str(out)}.items() for x in ("--set", f"{k}={v}")]
    cmd = [sys.executable, str(ROOT / "scripts" / "v2rl_train.py"), "--config", str(CONFIG), "--seed", "0",
           "--run-name", run_name, *sets, *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("prov")
    with_p, without_p = run_cli(out, "with"), run_cli(out, "without", "--no-provenance")
    assert with_p.returncode == 0, with_p.stderr[-2000:]
    assert without_p.returncode == 0, without_p.stderr[-2000:]
    return out / "with" / "seed_0", out / "without" / "seed_0", out


def test_scientific_outputs_are_identical_with_and_without_provenance(runs):
    a, b, _ = runs
    for name in BYTE_IDENTICAL:
        assert (a / name).read_bytes() == (b / name).read_bytes(), f"{name} differs"
    ea = pd.read_csv(a / "episodes.csv").drop(columns="elapsed_s")
    eb = pd.read_csv(b / "episodes.csv").drop(columns="elapsed_s")
    pd.testing.assert_frame_equal(ea, eb, check_exact=True)
    za, zb = np.load(a / "last_buffer.npz"), np.load(b / "last_buffer.npz")  # zip entries carry write timestamps
    assert za.files == zb.files and all(np.array_equal(za[k], zb[k]) for k in za.files)
    sa, sb = json.loads((a / "train_summary.json").read_text()), json.loads((b / "train_summary.json").read_text())
    for k in ("wall_s", "run_dir"):
        sa.pop(k)
        sb.pop(k)
    assert sa == sb


def test_run_metadata_is_written_only_with_provenance(runs):
    a, b, _ = runs
    assert not (b / "run_metadata.json").exists()
    files_a = {p.name for p in a.iterdir()} - {"run_metadata.json"}
    assert files_a == {p.name for p in b.iterdir()}  # nothing else is added


def test_run_metadata_content(runs):
    a, _, out = runs
    doc = json.loads((a / "run_metadata.json").read_text())
    assert doc["schema"] == "oncorl.run-metadata/1" and len(doc["sessions"]) == 1
    s = doc["sessions"][0]
    assert s["seed"] == 0 and s["resume"] is False and s["started_utc"] <= s["finished_utc"]
    p = s["provenance"]
    assert p["schema"] == "oncorl.provenance/1" and len(p["git"]["commit"]) == 40
    assert "configs/v2rl/smoke.yaml" in p["files"] and "scripts/v2rl_train.py" in p["files"]
    assert "src/oncorl/v2rl/learners.py" in p["files"] and "src/oncorl/pmx/simulator.py" in p["files"]
    exp = load_experiment(CONFIG, {**TINY, "output_dir": str(out)})
    assert p["config"]["sha256"] == config_sha256(exp.to_dict())
    for name, rec in s["outputs"].items():  # output hashes describe the files as left on disk
        assert sha256_file(a / name) == (rec["sha256"], rec["bytes"])
    assert {"best.pt", "last.pt", "episodes.csv", "config.yaml", "train_summary.json"} <= set(s["outputs"])
    assert str(Path.home()) not in json.dumps(doc)


def test_provenance_failure_starts_no_training(tmp_path):
    env = {**os.environ, "GIT_DIR": str(tmp_path / "not-a-repository")}
    res = run_cli(tmp_path, "blocked", env=env)
    assert res.returncode != 0
    assert "No training was started" in res.stderr and "incomplete provenance" in res.stderr
    assert not (tmp_path / "blocked").exists()
