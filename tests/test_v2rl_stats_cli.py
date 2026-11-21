"""Command line of the canonical statistics: python -m oncorl.v2rl.stats (designs, contrasts, paired)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

from oncorl.v2rl import stats as C
from oncorl.v2rl.stats.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases_cli", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
ARMS = {"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
        "matd3_seqb-adj20_clean_k10": (0.21, 9.6)}


@pytest.fixture
def table(tmp_path):
    clean = H.synthetic_episodes(ARMS, n_patients=10)
    medium = H.synthetic_episodes(ARMS, n_patients=10, seed=9, noise="medium")
    last = H.synthetic_episodes({f"{g}@last": v for g, v in ARMS.items()}, n_patients=10, seed=4)
    last = last[last.group.str.endswith("@last")]
    path = tmp_path / "episodes.csv"
    pd.concat([clean, medium, last]).to_csv(path, index=False)
    return path


def run(*args):
    return main([str(a) for a in args])


def test_designs_listing_and_json(capsys):
    assert run("designs") == 0
    out = capsys.readouterr().out
    assert "bounded_k10" in out and "structured_k10" in out and "audit_cohort_k10 (same as bounded_k10)" in out
    assert run("designs", "structured_k10") == 0
    assert C.StudyDesign.from_dict(json.loads(capsys.readouterr().out)) == C.STRUCTURED_K10
    assert run("designs", "nope") == 2


def test_contrasts_writes_the_library_tables(table, tmp_path, capsys):
    out = tmp_path / "out"
    assert run("contrasts", "--episodes", table, "--design", "bounded_k10", "--noise", "clean", "--out", out,
               "--n-boot", 150, "--no-provenance") == 0
    assert sorted(p.name for p in out.iterdir()) == ["arms.csv", "contrasts.csv", "per_seed.csv",
                                                     "stats_metadata.json"]
    ep = pd.read_csv(table, low_memory=False)
    p = C.Panel(ep[ep.noise == "clean"], C.BOUNDED_K10)
    ct, at = C.contrast_table(p, 150), C.arm_table(p, 150)
    assert (out / "contrasts.csv").read_text() == ct.to_csv(index=False)
    assert (out / "arms.csv").read_text() == at.to_csv(index=False)
    assert (out / "per_seed.csv").read_text() == C.per_seed_table(p).to_csv(index=False)
    assert list(pd.read_csv(out / "contrasts.csv").columns) == [
        "contrast", "metric", "point", "boot_lo", "boot_hi", "t_point", "t_lo", "t_hi", "t_df", "t_kind",
        "boot_excludes_0", "t_excludes_0", "called"]
    meta = json.loads((out / "stats_metadata.json").read_text())
    assert meta["schema"] == "oncorl.v2rl.stats-run/1" and meta["design"] == C.BOUNDED_K10.to_dict()
    assert meta["n_boot"] == 150 and meta["seed"] == C.DEFAULT_SEED and meta["provenance"] is None
    assert meta["filters"] == {"source": None, "noise": "clean", "checkpoint": "best"}
    assert meta["input"]["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert meta["input"]["file"] == "<outside repository>/episodes.csv"
    for name, rec in meta["outputs"].items():
        assert rec["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()
    assert meta["panel"]["missing_arms"] == [] and meta["panel"]["patients"] == 10
    assert "CURRENT" in meta["method"]


def test_contrasts_last_checkpoint_seed_and_float_format(table, tmp_path):
    out = tmp_path / "last"
    assert run("contrasts", "--episodes", table, "--design", "bounded_k10", "--noise", "clean", "--checkpoint",
               "last", "--seed", 7, "--float-format", "%.5g", "--out", out, "--n-boot", 50, "--no-provenance") == 0
    ep = pd.read_csv(table, low_memory=False)
    p = C.Panel(ep[ep.noise == "clean"], C.BOUNDED_K10.with_group_suffix("@last"))
    assert (out / "contrasts.csv").read_text() == C.contrast_table(p, 50, 7).to_csv(index=False, float_format="%.5g")


def test_design_file_json_and_yaml(table, tmp_path):
    d = {**C.BOUNDED_K10.to_dict(), "name": "custom",
         "arms": {"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10"},
         "families": {"A1": "A", "C1": "C"}, "contrasts": [["C1", "A1"], ["C1", "D"]]}
    (tmp_path / "d.json").write_text(json.dumps(d))
    (tmp_path / "d.yaml").write_text(__import__("yaml").safe_dump(d))
    for f in ("d.json", "d.yaml"):
        out = tmp_path / f"out_{f}"
        assert run("contrasts", "--episodes", table, "--design-file", tmp_path / f, "--noise", "clean", "--out",
                   out, "--n-boot", 30, "--no-provenance") == 0
        assert set(pd.read_csv(out / "contrasts.csv").contrast) == {"C1-A1", "C1-D"}
    (tmp_path / "bad.json").write_text(json.dumps({**d, "contrasts": [["D", "A1"]]}))
    assert run("contrasts", "--episodes", table, "--design-file", tmp_path / "bad.json", "--noise", "clean",
               "--out", tmp_path / "bad", "--no-provenance") == 2


def test_refusals_and_input_errors(table, tmp_path, capsys):
    base = ["contrasts", "--episodes", table, "--design", "bounded_k10", "--n-boot", 20, "--no-provenance"]
    out = tmp_path / "o"
    assert run(*base, "--noise", "clean", "--out", out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert run(*base, "--noise", "clean", "--out", out) == 1  # never overwrites
    assert "refusing to overwrite" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert run(*base, "--noise", "clean", "--out", ROOT / "results" / "v2rl" / "never_written") == 1
    assert not (ROOT / "results" / "v2rl" / "never_written").exists()
    assert run(*base, "--out", tmp_path / "mixed") == 2  # two noise levels in one panel
    assert "mix noise values" in capsys.readouterr().err
    assert run(*base, "--noise", "loud", "--out", tmp_path / "x") == 2
    assert run(*base, "--source", "report", "--noise", "clean", "--out", tmp_path / "y") == 0
    assert run("contrasts", "--episodes", tmp_path / "missing.csv", "--design", "bounded_k10", "--out",
               tmp_path / "z", "--no-provenance") == 2
    assert not (tmp_path / "x").exists() and not (tmp_path / "z").exists()


def test_missing_arms_fail_unless_allowed(table, tmp_path, capsys):
    ep = pd.read_csv(table, low_memory=False)
    path = tmp_path / "no_b1.csv"
    ep[ep.group != C.BOUNDED_K10.arms["B1"]].to_csv(path, index=False)
    base = ["contrasts", "--episodes", path, "--design", "bounded_k10", "--noise", "clean", "--n-boot", 20,
            "--no-provenance"]
    assert run(*base, "--out", tmp_path / "a") == 2
    assert "--allow-missing-arms" in capsys.readouterr().err
    assert run(*base, "--out", tmp_path / "b", "--allow-missing-arms") == 0
    assert "MissingArmWarning" in capsys.readouterr().err
    meta = json.loads((tmp_path / "b" / "stats_metadata.json").read_text())
    assert meta["panel"]["missing_arms"] == ["B1"] and any("B1" in w for w in meta["warnings"])


def test_unsupported_arms_are_reported(tmp_path, capsys):
    path = tmp_path / "far.csv"
    H.synthetic_episodes({**ARMS, "matd3_seqb-adj20_clean_k10": (0.4, 24.0)}, n_patients=8).to_csv(path, index=False)
    assert run("contrasts", "--episodes", path, "--design", "bounded_k10", "--out", tmp_path / "o", "--n-boot", 20,
               "--no-provenance") == 0
    assert "outside the frontier's DSN range" in capsys.readouterr().err
    assert json.loads((tmp_path / "o" / "stats_metadata.json").read_text())["panel"]["unsupported_arms"] == ["B1"]


def test_paired_command_normalises_aliases(tmp_path):
    rows = []
    import numpy as np

    rng = np.random.default_rng(2)
    for g, kind in {"agent_a": "agent", "fixed_100": "baseline", "label_reduction": "baseline"}.items():
        for i in range(8):
            for a in H.ANC_SETS:
                rows.append({"policy_group": g, "kind": kind, "patient_id": i, "anc_set": a, "noise": "clean",
                             "tumour_control": rng.normal(0.2, 0.1), "dsn_days": abs(rng.normal(8, 3)),
                             "cum_dose": rng.uniform(300, 800)})
    path = tmp_path / "pilot.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    assert run("paired", "--episodes", path, "--out", tmp_path / "p", "--n-boot", 100, "--no-provenance") == 0
    pc = pd.read_csv(tmp_path / "p" / "paired_comparisons.csv")
    assert list(pc.B) == ["fixed_100", "two_draw_reduction"]
    meta = json.loads((tmp_path / "p" / "stats_metadata.json").read_text())
    assert meta["policy_aliases_applied"] == {"label_reduction": "two_draw_reduction"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = C.paired_comparisons(pd.read_csv(path), 100)
    assert (tmp_path / "p" / "paired_comparisons.csv").read_text() == expected.to_csv(index=False)
    pd.read_csv(path).drop(columns="cum_dose").to_csv(tmp_path / "bad.csv", index=False)
    assert run("paired", "--episodes", tmp_path / "bad.csv", "--out", tmp_path / "q", "--no-provenance") == 2


@pytest.mark.slow
def test_module_entry_point_with_provenance(table, tmp_path):
    out = tmp_path / "prov"
    res = subprocess.run([sys.executable, "-m", "oncorl.v2rl.stats", "contrasts", "--episodes", str(table),
                          "--design", "bounded_k10", "--noise", "clean", "--out", str(out), "--n-boot", "20"],
                         cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    meta = json.loads((out / "stats_metadata.json").read_text())
    prov = meta["provenance"]
    assert prov["schema"] == "oncorl.provenance/1" and len(prov["git"]["commit"]) == 40
    assert prov["config"]["sha256"] == __import__("oncorl.provenance", fromlist=["x"]).config_sha256(
        C.BOUNDED_K10.to_dict())
    assert str(Path.home()) not in (out / "stats_metadata.json").read_text()


def test_calling_rule_is_selected_and_recorded(table, tmp_path):
    base = ["contrasts", "--episodes", table, "--design", "bounded_k10", "--noise", "clean", "--n-boot", 60,
            "--no-provenance"]
    assert run(*base, "--out", tmp_path / "default") == 0
    assert run(*base, "--out", tmp_path / "dc", "--calling-rule", "direction_consistent") == 0
    m0 = json.loads((tmp_path / "default" / "stats_metadata.json").read_text())
    m1 = json.loads((tmp_path / "dc" / "stats_metadata.json").read_text())
    assert m0["calling_rule"] == "historical_both_intervals" and "historical" in m0["calling_rule_definition"]
    assert m1["calling_rule"] == "direction_consistent" and "inconclusive" in m1["calling_rule_definition"]
    ep = pd.read_csv(table, low_memory=False)
    p = C.Panel(ep[ep.noise == "clean"], C.BOUNDED_K10)
    expected = C.contrast_table(p, 60, calling_rule="direction_consistent")
    assert (tmp_path / "dc" / "contrasts.csv").read_text() == expected.to_csv(index=False)
    with pytest.raises(SystemExit):
        run(*base, "--out", tmp_path / "bad", "--calling-rule", "vote")  # argparse rejects unknown rules
