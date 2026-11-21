"""Evaluation outputs (src/oncorl/v2rl/evaluation/io.py): writing, validation, merging and verification.

Written tables must equal the historical evaluator's files, and the merge must equal the historical ``merge`` on
valid parts. Malformed, corrupted, duplicated or incomplete outputs must be reported, never silently repaired.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import shutil
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl.evaluation import (
    EvaluationIOError,
    EvaluationPlan,
    PolicySpec,
    merge_evaluations,
    read_evaluation,
    reference_rules,
    run_plan,
    verify_against,
    write_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_cases_io", ROOT / "tests" / "data" / "evaluation_cases.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """Two evaluation parts written by the canonical writer: agents (with observations and seq_ columns), rules."""
    root = tmp_path_factory.mktemp("io")
    runs = E.train_smoke_runs(root / "runs", {"seq": ("matd3_seq", 0)})
    common = dict(sources=("report", "confirm"), noise_levels=("clean",), limit=2)
    agents = run_plan(EvaluationPlan(str(E.CONFIG), (PolicySpec.agent(runs["seq"]),), **common))
    rules = run_plan(EvaluationPlan(str(E.CONFIG), tuple(reference_rules()[:2]), **common))
    write_evaluation(agents, root / "agents")
    write_evaluation(rules, root / "rules")
    return root, agents, rules


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


# ------------------------------------------------------------------------------------------------ writing
def test_written_files_match_the_historical_format(parts):
    root, agents, _ = parts
    d = root / "agents"
    assert sorted(p.name for p in d.iterdir()) == ["episodes.csv", "obs_index.csv.gz", "obs_smoke_matd3_seq.npz",
                                                   "visits.csv.gz"]
    assert (d / "episodes.csv").read_text() == agents.episodes.to_csv(index=False, float_format="%.6g")
    assert gzip.decompress((d / "visits.csv.gz").read_bytes()).decode() == agents.visits.to_csv(
        index=False, float_format="%.6g")
    assert (d / "visits.csv.gz").read_bytes()[4:8] == b"\x00\x00\x00\x00"  # gzip header without a timestamp
    with np.load(d / "obs_smoke_matd3_seq.npz") as z:
        assert np.array_equal(z["obs"], agents.observations["smoke_matd3_seq"])
    mode = stat.S_IMODE((d / "episodes.csv").stat().st_mode)
    assert mode & 0o044  # normal permissions (not mkstemp's 0600)
    t = read_evaluation(d)
    assert len(t.episodes) == len(agents.episodes) and len(t.visits) == len(agents.visits)


def test_never_overwrites_and_never_writes_into_results(parts, tmp_path):
    root, agents, _ = parts
    before = (root / "agents" / "episodes.csv").read_bytes()
    with pytest.raises(EvaluationIOError, match="refusing to overwrite"):
        write_evaluation(agents, root / "agents")
    assert (root / "agents" / "episodes.csv").read_bytes() == before
    with pytest.raises(EvaluationIOError, match="results/ tree"):
        write_evaluation(agents, ROOT / "results" / "v2rl" / "never_written_eval")
    assert not (ROOT / "results" / "v2rl" / "never_written_eval").exists()


# ------------------------------------------------------------------------------------------------ validation
def _rewrite_episodes(d: Path, fn) -> None:
    ep = pd.read_csv(d / "episodes.csv", low_memory=False)
    (d / "episodes.csv").write_text(fn(ep).to_csv(index=False))


def _rewrite_visits(d: Path, fn) -> None:
    v = pd.read_csv(d / "visits.csv.gz", low_memory=False)
    (d / "visits.csv.gz").write_bytes(gzip.compress(fn(v).to_csv(index=False).encode()))


@pytest.mark.parametrize("damage, match", [
    (lambda d: _rewrite_episodes(d, lambda e: pd.concat([e, e.head(1)])), "share an episode key"),
    (lambda d: _rewrite_episodes(d, lambda e: e.drop(columns="dsn_days")), "missing columns \\['dsn_days'\\]"),
    (lambda d: _rewrite_episodes(d, lambda e: e.assign(tumour_control=e.tumour_control.where(e.index != 0))),
     "'tumour_control' has 1 missing"),
    (lambda d: _rewrite_episodes(d, lambda e: e.assign(cum_dose="lots")), "'cum_dose' is not numeric"),
    (lambda d: _rewrite_visits(d, lambda v: v[v.visit != 3]), "do not have n_visits visit rows"),
    (lambda d: _rewrite_visits(d, lambda v: pd.concat([v, v.head(1).assign(patient_id="ghost")])),
     "belong to no episode"),
    (lambda d: _rewrite_visits(d, lambda v: v.assign(visit=v.visit[::-1].to_numpy())), "out of order"),
    (lambda d: _rewrite_visits(d, lambda v: v.drop(columns="dose")), "visits: incompatible schema"),
    (lambda d: (d / "visits.csv.gz").unlink(), "visits.csv.gz is missing"),
    (lambda d: (d / "episodes.csv").unlink(), "episodes.csv is missing"),
    (lambda d: (d / "visits.csv.gz").write_bytes((d / "visits.csv.gz").read_bytes()[:200]), "corrupted"),
    (lambda d: (d / "visits.csv.gz").write_bytes(b"\x00\xffnot gzip at all"), "corrupted"),
    (lambda d: (d / "episodes.csv").write_text(""), "corrupted or unreadable"),
    (lambda d: (d / "obs_smoke_matd3_seq.npz").unlink(), "listed in obs_index.csv.gz is missing"),
    (lambda d: (d / "obs_smoke_matd3_seq.npz").write_bytes(b"PK\x03\x04broken"), "corrupted"),
    (lambda d: np.savez_compressed(d / "obs_smoke_matd3_seq.npz", obs=np.zeros((3, 27), np.float32)),
     "do not match"),
])
def test_damaged_outputs_are_reported(parts, tmp_path, damage, match):
    d = _copy(parts[0] / "agents", tmp_path / "damaged")
    damage(d)
    with pytest.raises(EvaluationIOError, match=match):
        read_evaluation(d)


def test_validation_lists_every_problem_and_changes_nothing(parts, tmp_path):
    d = _copy(parts[0] / "agents", tmp_path / "multi")
    _rewrite_episodes(d, lambda e: pd.concat([e, e.head(1)]).assign(cum_dose="x"))
    before = (d / "episodes.csv").read_bytes()
    with pytest.raises(EvaluationIOError) as exc:
        read_evaluation(d)
    assert "share an episode key" in str(exc.value) and "not numeric" in str(exc.value)
    assert (d / "episodes.csv").read_bytes() == before


# ------------------------------------------------------------------------------------------------ merge
def test_merge_equals_the_historical_merge_on_valid_parts(parts, tmp_path):
    root = parts[0]
    co = E.load_script("v2rl_coordinated")
    co.cmd_merge(argparse.Namespace(parts=[str(root / "agents"), str(root / "rules")], out=str(tmp_path / "hist")))
    res = merge_evaluations([root / "agents", root / "rules"], tmp_path / "canon")
    h, c = tmp_path / "hist", tmp_path / "canon"
    assert (c / "episodes.csv").read_bytes() == (h / "episodes.csv").read_bytes()
    for f in ("visits.csv.gz", "obs_index.csv.gz"):
        assert gzip.decompress((c / f).read_bytes()) == gzip.decompress((h / f).read_bytes())
    with np.load(c / "obs_smoke_matd3_seq.npz") as a, np.load(h / "obs_smoke_matd3_seq.npz") as b:
        assert np.array_equal(a["obs"], b["obs"])
    assert res["episodes"] == len(parts[1].episodes) + len(parts[2].episodes)
    merged = read_evaluation(c)
    assert merged.visits.filter(like="seq_").notna().any().all()  # rules' rows have NaN seq_ values (union)


def test_merge_rejects_duplicates_schema_mismatches_and_store_collisions(parts, tmp_path):
    root = parts[0]
    with pytest.raises(EvaluationIOError, match="appear in more than one part"):
        merge_evaluations([root / "rules", root / "rules"], tmp_path / "dup")
    odd = _copy(root / "rules", tmp_path / "odd")
    _rewrite_episodes(odd, lambda e: e.assign(extra_metric=1.0))
    with pytest.raises(EvaluationIOError, match="incompatible episode schemas"):
        merge_evaluations([root / "agents", odd], tmp_path / "schema")
    twin = _copy(root / "agents", tmp_path / "twin")
    _rewrite_episodes(twin, lambda e: e.assign(source="renamed"))
    _rewrite_visits(twin, lambda v: v.assign(source="renamed"))
    with pytest.raises(EvaluationIOError, match="observation group 'smoke_matd3_seq' appears in"):
        merge_evaluations([root / "agents", twin], tmp_path / "stores")
    with pytest.raises(EvaluationIOError, match="at least two"):
        merge_evaluations([root / "agents"], tmp_path / "one")
    assert not any((tmp_path / n).exists() for n in ("dup", "schema", "stores", "one"))


# ------------------------------------------------------------------------------------------------ verify
def test_verify_reports_matches_differences_and_missing_rows(parts):
    ep = read_evaluation(parts[0] / "rules").episodes
    rep = verify_against(ep, ep)
    assert rep["all_exact_at_csv_precision"] and rep["matched_rows"] == len(ep)
    assert rep["saved_rows_not_recomputed"] == rep["recomputed_rows_not_in_saved"] == 0
    changed = ep.copy()
    changed.loc[0, "dsn_days"] += 0.5
    rep2 = verify_against(changed, ep)
    assert not rep2["all_within_tolerance"] and rep2["groups"][ep.loc[0, "policy"]]["max_abs_diff"]["dsn_days"] == 0.5
    rep3 = verify_against(ep.iloc[2:], ep)
    assert rep3["saved_rows_not_recomputed"] == 2 and rep3["matched_rows"] == len(ep) - 2
    with pytest.raises(EvaluationIOError, match="duplicate keys"):
        verify_against(ep, pd.concat([ep, ep.head(1)]))
