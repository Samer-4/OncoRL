"""Command line: python -m oncorl.v2rl.evaluation (run, plan, validate, merge, verify).

The end-to-end test runs the historical ``scripts/v2rl_coordinated.py evaluate`` as a subprocess, with
smoke-trained agents and every coordinated rule. It then compares every output file with the canonical CLI's.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from oncorl.v2rl.evaluation import EvaluationPlan, read_evaluation
from oncorl.v2rl.evaluation.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_cases_cli", ROOT / "tests" / "data" /
                                               "evaluation_cases.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
pytestmark = pytest.mark.slow
CFG, TUNED = str(E.CONFIG), str(E.TUNED)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return E.train_smoke_runs(tmp_path_factory.mktemp("cli_runs"), {"td3": ("td3", 0), "seq": ("matd3_seq", 1)})


def run(*args):
    return main([str(a) for a in args])


def test_end_to_end_equals_the_historical_evaluator(runs, tmp_path):
    hist, canon = tmp_path / "hist", tmp_path / "canon"
    agents = [str(runs["td3"]), str(runs["seq"])]
    res = subprocess.run([sys.executable, "scripts/v2rl_coordinated.py", "evaluate", "--runs", *agents, "--out",
                          str(hist), "--limit", "1", "--workers", "2"], cwd=ROOT, capture_output=True, text=True,
                         timeout=900)
    assert res.returncode == 0, res.stderr[-2000:]
    assert run("run", "--config", CFG, "--agents", *agents, "--tuned-rules", TUNED, "--reference-rules", "--limit",
               1, "--workers", 2, "--out", canon, "--no-provenance") == 0
    assert (canon / "episodes.csv").read_bytes() == (hist / "episodes.csv").read_bytes()
    for f in ("visits.csv.gz", "obs_index.csv.gz"):
        assert gzip.decompress((canon / f).read_bytes()) == gzip.decompress((hist / f).read_bytes()), f
    stores = sorted(p.name for p in hist.glob("obs_*.npz"))
    assert stores == sorted(p.name for p in canon.glob("obs_*.npz")) == ["obs_smoke_matd3_seq.npz",
                                                                          "obs_smoke_td3.npz"]
    for s in stores:
        with np.load(hist / s) as a, np.load(canon / s) as b:
            assert np.array_equal(a["obs"], b["obs"]) and a["obs"].dtype == b["obs"].dtype
    meta = json.loads((canon / "evaluation_metadata.json").read_text())
    assert meta["schema"] == "oncorl.v2rl.evaluation-run/1" and meta["summary"]["tasks"] == 2 * 2 * 18 + 2 * 2
    assert len(meta["checkpoints"]) == 4 and all(k.endswith((f"seed_{s}/best.pt", f"seed_{s}/last.pt"))
                                                   for k in meta["checkpoints"] for s in ("0", "1") if f"seed_{s}" in k)
    assert str(Path.home()) not in (canon / "evaluation_metadata.json").read_text()
    assert meta["config"]["file"] == "configs/v2rl/pilot.yaml" and meta["provenance"] is None
    read_evaluation(canon)  # the written output validates


def test_rule_only_evaluation_needs_no_placeholder_runs(tmp_path):
    out = tmp_path / "rules"
    assert run("run", "--config", CFG, "--reference-rules", "--rule", 'fixed_75={"kind": "fixed", "dose": 75}',
               "--sources", "report", "--noise", "clean", "--limit", 2, "--out", out, "--no-provenance") == 0
    t = read_evaluation(out)
    assert sorted(t.episodes.policy.unique()) == ["fixed_100", "fixed_75", "nadir_guided", "no_treatment",
                                                  "two_draw_reduction"]
    assert len(t.episodes) == 5 * 2 and not (out / "obs_index.csv.gz").exists()
    meta = json.loads((out / "evaluation_metadata.json").read_text())
    assert meta["checkpoints"] == {} and meta["plan"]["last_checkpoint_sources"] == ["report"]


def test_plan_file_round_trip_gives_identical_output(tmp_path, capsys):
    plan_file = tmp_path / "plan.json"
    common = ["--config", CFG, "--tuned-rules", TUNED, "--sources", "confirm", "--noise", "medium", "--limit", 1]
    assert run("plan", *common, "--write", plan_file) == 0
    assert json.loads(capsys.readouterr().out.split("plan written")[0])["tasks"] == 12
    assert run("plan", *common, "--write", plan_file) == 1  # never overwrites
    assert EvaluationPlan.from_file(plan_file).config == CFG
    assert run("run", "--plan", plan_file, "--out", tmp_path / "a", "--no-provenance") == 0
    assert run("run", *common, "--out", tmp_path / "b", "--no-provenance") == 0
    assert (tmp_path / "a" / "episodes.csv").read_bytes() == (tmp_path / "b" / "episodes.csv").read_bytes()
    assert run("run", "--plan", plan_file, "--agents", "x/g/seed_0", "--out", tmp_path / "c") == 2


def test_refusals_and_invalid_inputs(runs, tmp_path, capsys):
    base = ["run", "--config", CFG, "--reference-rules", "--sources", "report", "--noise", "clean", "--limit", 1,
            "--no-provenance"]
    assert run(*base, "--out", ROOT / "results" / "v2rl" / "never_written_eval") == 1
    assert not (ROOT / "results" / "v2rl" / "never_written_eval").exists()
    assert run(*base, "--out", tmp_path / "ok") == 0
    before = (tmp_path / "ok" / "episodes.csv").read_bytes()
    assert run(*base, "--out", tmp_path / "ok") == 1
    assert (tmp_path / "ok" / "episodes.csv").read_bytes() == before
    missing = tmp_path / "grp" / "seed_0"
    missing.mkdir(parents=True)
    capsys.readouterr()
    assert run(*base, "--agents", missing, "--out", tmp_path / "m") == 2
    assert "best.pt does not exist" in capsys.readouterr().err and not (tmp_path / "m").exists()
    (missing / "best.pt").write_bytes(b"garbage")
    (missing / "last.pt").write_bytes(b"garbage")
    assert run(*base, "--agents", missing, "--out", tmp_path / "m2") == 2
    assert "cannot be loaded" in capsys.readouterr().err
    assert run("run", "--reference-rules", "--out", tmp_path / "nocfg") == 2  # --config is required
    assert run(*base, "--rule", "broken", "--out", tmp_path / "r") == 2
    assert run(*base, "--rule", 'x={"kind": "magic"}', "--out", tmp_path / "r2") == 2
    assert run("run", "--config", CFG, "--out", tmp_path / "none", "--no-provenance") == 2  # no policies
    with pytest.raises(SystemExit):
        run(*base, "--sources", "test", "--out", tmp_path / "t")


def test_validate_merge_and_verify_commands(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    common = ["--config", CFG, "--sources", "report", "--noise", "clean", "--limit", 1, "--no-provenance"]
    assert run("run", *common, "--rule", 'fixed_75={"kind": "fixed", "dose": 75}', "--out", a) == 0
    assert run("run", *common, "--rule", 'fixed_55={"kind": "fixed", "dose": 55}', "--out", b) == 0
    assert run("validate", "--eval", a) == 0
    assert run("merge", "--parts", a, b, "--out", tmp_path / "m") == 0
    assert run("merge", "--parts", a, a, "--out", tmp_path / "dup") == 2
    assert run("verify", "--eval", tmp_path / "m", "--saved", a, "--report", tmp_path / "rep.json") == 0
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["matched_rows"] == 1 and rep["recomputed_rows_not_in_saved"] == 1
    (a / "episodes.csv").write_text("garbage\n")
    assert run("validate", "--eval", a) == 2


def test_module_entry_point_records_provenance(tmp_path):
    out = tmp_path / "prov"
    res = subprocess.run([sys.executable, "-m", "oncorl.v2rl.evaluation", "run", "--config", CFG,
                          "--reference-rules", "--sources", "report", "--noise", "clean", "--limit", "1", "--out",
                          str(out)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr
    prov = json.loads((out / "evaluation_metadata.json").read_text())["provenance"]
    assert prov["schema"] == "oncorl.provenance/1" and "configs/v2rl/pilot.yaml" in prov["files"]
    assert str(Path.home()) not in (out / "evaluation_metadata.json").read_text()
