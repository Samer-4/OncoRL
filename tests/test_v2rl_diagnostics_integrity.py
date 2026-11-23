"""Integrity utilities (src/oncorl/v2rl/diagnostics/integrity.py) against scripts/v2rl_preflight.py and v2rl_canary.py.

The preflight's corruption tests (tests/test_v2rl_preflight.py, kept unchanged) are repeated against the module: a
tiny bounded run is clean, each one-way corruption of its replay buffer is reported, and every result equals the
script's exactly. The manifest check equals Gate 1 on the real frozen manifest and on tampered copies.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl import artifacts
from oncorl.v2rl.config import experiment_from_dict, load_experiment, save_experiment
from oncorl.v2rl.diagnostics import integrity as IN
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_canary as CA  # noqa: E402
import v2rl_preflight as PF  # noqa: E402


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """The preflight test's tiny bounded run (8 episodes), in a temporary directory."""
    d = load_experiment(ROOT / "configs" / "v2rl" / "bounded_k10.yaml").to_dict()
    d["train"].update(episodes=8, warmup_episodes=3, eval_every_episodes=8, checkpoint_every_episodes=8,
                      selection_patients=1)
    d["agent"].update(batch_size=16, hidden_sizes=[16, 16])
    out = tmp_path_factory.mktemp("integrity") / "run"
    train(experiment_from_dict({**d, "output_dir": str(out)}), 0, out, log=lambda *_: None)
    return out


def _corrupt(run_dir: Path, tmp_path: Path, fn) -> Path:
    dst = tmp_path / "corrupt"
    shutil.copytree(run_dir, dst)
    z = dict(np.load(dst / "last_buffer.npz"))
    fn(z)
    np.savez_compressed(dst / "last_buffer.npz", **z)
    return dst


def _first_dosed_row(z):
    from oncorl.v2rl.env import JOINT_FEATURES

    held = z["next_obs"][: int(z["size"]), JOINT_FEATURES.index("last_was_hold")] > 0.5
    return int(np.flatnonzero(~held)[2])


CORRUPTIONS = [
    ("action", lambda z: z["actions"].__setitem__(_first_dosed_row(z), z["actions"][_first_dosed_row(z)] * 0.5),
     "administered dose != request reproduced from the stored action"),
    ("reward", lambda z: z["tumour"].__setitem__((5, 0), z["tumour"][5, 0] + 0.01),
     "sum of tumour rewards != logged tumour control"),
    ("cost", lambda z: z["cost"].__setitem__((4, 0), z["cost"][4, 0] + 0.5), "sum of costs x cost unit != logged DSN"),
    ("discount", lambda z: z["discount"].__setitem__((3, 0), 0.9), "discount != gamma^(dt/21)"),
    ("terminal", lambda z: z["done"].__setitem__((2, 0), 1.0), "terminal flag does not match the visit schedule"),
    ("chain", lambda z: z["next_obs"].__setitem__((1, 9), z["next_obs"][1, 9] + 0.1),
     "next_obs[i] != obs[i+1] within an episode"),
    ("anc_model", lambda z: z["config"].__setitem__(3, (z["config"][3] + 1) % 4),
     "ANC model changes within an episode"),
    ("out_of_box", lambda z: z["actions"].__setitem__((6, 0), 1.5), "non-finite or out-of-box actions"),
]


# ------------------------------------------------------------------------------------------------ replay buffers
def test_clean_run_passes_and_equals_the_script(run_dir):
    r = IN.replay_integrity(run_dir)
    assert r["applicable"] and r["problems"] == {} and r["episodes"] == 8
    assert r == PF.replay_integrity(run_dir)


@pytest.mark.parametrize("name,fn,expect", CORRUPTIONS, ids=[c[0] for c in CORRUPTIONS])
def test_corruption_is_detected_exactly_as_by_the_script(run_dir, tmp_path, name, fn, expect):
    bad = _corrupt(run_dir, tmp_path, fn)
    r = IN.replay_integrity(bad)
    assert expect in r["problems"], (name, r["problems"])
    assert r == PF.replay_integrity(bad)


def test_episode_log_tampering_is_detected(run_dir, tmp_path):
    dst = tmp_path / "log"
    shutil.copytree(run_dir, dst)
    ep = pd.read_csv(dst / "episodes.csv")
    ep.loc[2, "forced_holds"] += 1
    ep.loc[4, "anc_set"] = "not_a_model"
    ep.to_csv(dst / "episodes.csv", index=False)
    r = IN.replay_integrity(dst)
    assert {"forced-hold count != logged", "ANC model != logged"} <= set(r["problems"])
    assert r == PF.replay_integrity(dst)
    ep.iloc[:-1].to_csv(dst / "episodes.csv", index=False)
    assert "episode count differs from episodes.csv" in IN.replay_integrity(dst)["problems"]


def test_n_step_runs_are_not_applicable_and_missing_files_fail(run_dir, tmp_path):
    dst = tmp_path / "nstep"
    shutil.copytree(run_dir, dst)
    d = load_experiment(dst / "config.yaml").to_dict()
    d["agent"]["n_step"] = 3
    save_experiment(experiment_from_dict(d), dst / "config.yaml")
    assert IN.replay_integrity(dst) == PF.replay_integrity(dst) == {"applicable": False,
                                                                    "reason": "n-step or wrapped buffer"}
    (run_missing := tmp_path / "missing").mkdir()
    shutil.copy(run_dir / "config.yaml", run_missing / "config.yaml")
    with pytest.raises(FileNotFoundError):
        IN.replay_integrity(run_missing)


# ------------------------------------------------------------------------------------------------ selection logs
def test_feasible_flags_equal_the_script_on_every_saved_selection_log():
    logs = sorted((ROOT / "results").rglob("selection.csv"))
    assert len(logs) > 10
    n = 0
    for p in logs:
        col = pd.read_csv(p).get("sel_feasible")
        if col is None:
            continue
        assert IN.feasible_flags(col).equals(CA.feasible_flags(col)), p
        n += 1
    assert n > 10
    sel = pd.read_csv(ROOT / "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/selection.csv")
    assert IN.feasible_flags(sel.sel_feasible).tolist() == (sel.sel_dsn <= 10.0).tolist()


@pytest.mark.parametrize("bad", ["yes", 2.0, None, "", "0.5", float("nan")])
def test_feasible_flags_refuse_unparseable_values(bad):
    for fn in (IN.feasible_flags, CA.feasible_flags):
        with pytest.raises(ValueError):
            fn(pd.Series([1.0, bad]))
    assert IN.feasible_flags(pd.Series([1.0, 0.0, True, "False", " TRUE ", "1", "0.0"])).tolist() == [
        True, False, True, False, True, True, False]


# ------------------------------------------------------------------------------------------------ manifests
def _gate1(monkeypatch, root: Path, manifest: str) -> dict:
    monkeypatch.setattr(PF, "ROOT", root)
    monkeypatch.setattr(PF, "MANIFEST", manifest)
    monkeypatch.setattr(PF, "RESULTS", [])
    ok = PF.g1_manifest()
    details = dict(PF.RESULTS[-1]["details"])
    assert ok == PF.RESULTS[-1]["passed"]
    return details | {"_passed": ok}


def test_real_baseline_manifest_equals_gate_1(monkeypatch):
    r = IN.verify_manifest(ROOT)
    g = _gate1(monkeypatch, ROOT, PF.MANIFEST)
    assert r.files_checked == g["files_checked"] == 779
    assert (r.ok, r.changed[:20], r.missing[:20], r.created) == (g["_passed"], g["changed"], g["missing"],
                                                                 g["manifest_created"])
    assert r.changed == []
    listed = artifacts.parse_manifest(ROOT / "ARTIFACTS.sha256")
    assert set(r.missing) <= set(listed)  # only gitignored artifacts can be absent (a fresh clone)
    assert r.ok == (not r.missing)


def _tree(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "tree"
    files = {"a/x.csv": b"1,2\n", "a/b/y.json": b"{}", "z.txt": b"hello"}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    man = {"created": "test", "files": {rel: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)}
                                        for rel, d in files.items()}}
    (root / "m.json").write_text(json.dumps(man))
    return root, "m.json"


def test_tampered_and_missing_files_are_detected_as_by_gate_1(tmp_path, monkeypatch):
    root, man = _tree(tmp_path)
    assert IN.verify_manifest(root, man).ok
    (root / "a/x.csv").write_bytes(b"1,3\n")
    (root / "z.txt").unlink()
    r = IN.verify_manifest(root, man)
    g = _gate1(monkeypatch, root, man)
    assert (r.ok, r.changed, r.missing, r.files_checked) == (False, ["a/x.csv"], ["z.txt"], 3)
    assert (g["_passed"], g["changed"], g["missing"], g["files_checked"]) == (False, ["a/x.csv"], ["z.txt"], 3)


@pytest.mark.parametrize("files", [{"../outside": {"sha256": "0" * 64}}, {"/abs/path": {"sha256": "0" * 64}},
                                   {"a/./b": {"sha256": "0" * 64}}, {"ok.txt": {"sha256": "short"}},
                                   {"ok.txt": {}}, {"ok.txt": "not a dict"}])
def test_malformed_manifests_are_refused(tmp_path, files):
    (tmp_path / "m.json").write_text(json.dumps({"files": files}))
    with pytest.raises(artifacts.ManifestError):
        IN.verify_manifest(tmp_path, "m.json")


def test_unreadable_manifests_are_refused(tmp_path):
    (tmp_path / "m.json").write_text("{not json")
    for name in ("m.json", "absent.json"):
        with pytest.raises(artifacts.ManifestError):
            IN.verify_manifest(tmp_path, name)
    (tmp_path / "n.json").write_text(json.dumps({"no_files": {}}))
    with pytest.raises(artifacts.ManifestError):
        IN.verify_manifest(tmp_path, "n.json")


def test_artifact_verification_is_the_canonical_status():
    st = IN.verify_artifacts(ROOT)
    ref = artifacts.status(ROOT)
    assert (st.matching, st.missing, st.corrupted, st.unsafe) == (ref.matching, ref.missing, ref.corrupted,
                                                                  ref.unsafe)
    assert st.total == 937 and not st.corrupted and not st.unsafe
