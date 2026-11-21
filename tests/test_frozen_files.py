"""Registered and pinned research files still match their recorded SHA-256 values (Phase 2 safety net).

Expected hashes are read from the registration records themselves (results/v2rl/**), never copied into this test.
The only hard-coded hashes are the two documented post-registration mismatches (docs/research/errata.md, P1), which
must stay exactly as documented: neither silently "fixed" nor changed further.

Gitignored artifacts (checkpoints, per-episode tables) are verified when present. Tests that need them skip only
for absent files, and fail for present files whose bytes differ.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_REG = "results/v2rl/bounded_k10/audit_cohort/preregistration.json"
STRUCT_CANARY_REG = "results/v2rl/structured_critic/online/canary_preregistration.json"
BOUNDED_CANARY_REG = "results/v2rl/bounded_k10/canary/canary_preregistration.json"
STRUCT_PLAN = "results/v2rl/structured_critic/structured_plan.json"
DIFF_PLAN = "results/v2rl/offline_critic_diff/plan.json"
MANIFEST = "results/v2rl/bounded_k10/verification/baseline_manifest.json"
CACHED_DATASETS = ("results/v2rl/offline_critic/dataset_rows.csv.gz",
                   "results/v2rl/offline_critic_diff/dataset_rows.csv.gz",
                   "results/v2rl/critic_fix/offline/confirmation_rows.csv.gz")

#: Documented post-registration edits (errata P1): script -> (current SHA-256, plan, key, registered SHA-256).
KNOWN_MISMATCHES = {
    "scripts/v2rl_offline_critic.py": (
        "413bade682cc589c1a8349db8828524a271abaf578b4a0211c75f50749a9108d",
        "results/v2rl/offline_critic/plan.json", "script_sha256",
        "324652975e34fae762eb6781ef431eb049ea296238c84f497b06588aee9fe9f2"),
    "scripts/v2rl_critic_fix.py": (
        "986ce0a9a71357bb97d6ce900762d77c00e5162f6248fd569d75a48206c9fdb6",
        "results/v2rl/critic_fix/offline/offline_plan.json", "script_sha256",
        "9bf831482803a2aaf737d40ef37deae791c8a9cc49f5057085403643b40c6c8e"),
}


def sha256(rel: str) -> str:
    h = hashlib.sha256()
    with open(ROOT / rel, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def listed_artifacts() -> dict[str, str]:
    out = {}
    for line in (ROOT / "ARTIFACTS.sha256").read_text().splitlines():
        if line.strip():
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def registered_tracked_files() -> list[tuple[str, str, str]]:
    """(path, registered SHA-256, registration) for every hash-frozen file that is tracked in git."""
    a = load(AUDIT_REG)
    rows = [("scripts/v2rl_bounded_stats.py", a["analysis"]["stats_module_sha256"], AUDIT_REG),
            ("scripts/v2rl_audit_cohort.py", a["analysis"]["this_script_sha256"], AUDIT_REG),
            ("configs/v2rl/pilot.yaml", a["episodes"]["environment_config_sha256"], AUDIT_REG),
            ("results/v2rl/study_k10/tuned_baselines.json", a["policies"]["rule_parameters_sha256"], AUDIT_REG)]
    rows += [(p, h, STRUCT_CANARY_REG) for p, h in load(STRUCT_CANARY_REG)["sha256"].items()]
    c = load(BOUNDED_CANARY_REG)
    rows.append((c["config"], c["config_sha256"], BOUNDED_CANARY_REG))
    rows += [("scripts/v2rl_structured_critic.py", load(STRUCT_PLAN)["script_sha256"], STRUCT_PLAN),
             ("scripts/v2rl_offline_critic_diff.py", load(DIFF_PLAN)["script_sha256"], DIFF_PLAN),
             ("scripts/v2rl_offline_critic.py", load(DIFF_PLAN)["base_script_sha256"], DIFF_PLAN + " (base script)")]
    return rows


REGISTERED = registered_tracked_files()
PINNED_CHECKPOINTS = sorted(load(STRUCT_PLAN)["checkpoint_sha256"].items())


def test_registration_coverage_is_complete():
    """13 runtime-registered files + 3 plan-pinned scripts; 10 pinned checkpoints; 3 cached datasets."""
    assert len(REGISTERED) == 16 and len({p for p, _, _ in REGISTERED}) == 16
    assert len(PINNED_CHECKPOINTS) == 10


@pytest.mark.parametrize("path,expected,registration", REGISTERED, ids=[f"{p} <- {r}" for p, _, r in REGISTERED])
def test_registered_file_matches_its_registration(path, expected, registration):
    assert (ROOT / path).is_file(), f"{path} (registered in {registration}) is missing"
    assert sha256(path) == expected, f"{path} no longer matches its SHA-256 in {registration}"


def test_cached_critic_datasets_match_the_structured_plan():
    pinned = set(load(STRUCT_PLAN)["cached_sha256"].values())
    assert len(pinned) == 3
    assert {sha256(p) for p in CACHED_DATASETS} == pinned


@pytest.mark.requires_artifacts(*(p for p, _ in PINNED_CHECKPOINTS))
def test_pinned_checkpoints_match_the_structured_plan():
    for path, expected in PINNED_CHECKPOINTS:
        assert sha256(path) == expected, path


@pytest.mark.parametrize("script", sorted(KNOWN_MISMATCHES))
def test_known_mismatch_is_documented_not_fixed(script):
    current, plan, key, registered = KNOWN_MISMATCHES[script]
    assert load(plan)[key] == registered, f"the registration {plan} itself changed"
    assert current != registered
    assert sha256(script) == current, (f"{script} changed again since its documented post-registration state; "
                                       "see docs/research/errata.md (P1)")


def _manifest_split() -> tuple[dict[str, str], dict[str, str]]:
    files = {p: m["sha256"] for p, m in load(MANIFEST)["files"].items()}
    artifacts = listed_artifacts()
    tracked = {p: h for p, h in files.items() if p not in artifacts}
    ignored = {p: h for p, h in files.items() if p in artifacts}
    return tracked, ignored


def test_baseline_manifest_tracked_files_unchanged():
    tracked, ignored = _manifest_split()
    assert len(tracked) + len(ignored) == 779
    changed = [p for p, h in tracked.items() if not (ROOT / p).is_file() or sha256(p) != h]
    assert not changed, f"{len(changed)} tracked manifest files changed, e.g. {changed[:5]}"


@pytest.mark.requires_artifacts  # checks availability itself: verifies every present file, skips for absent ones
def test_baseline_manifest_artifact_files_unchanged():
    _, ignored = _manifest_split()
    present = [p for p in ignored if (ROOT / p).is_file()]
    changed = [p for p in present if sha256(p) != ignored[p]]
    assert not changed, f"{len(changed)} present manifest artifacts changed, e.g. {changed[:5]}"
    if len(present) < len(ignored):
        pytest.skip(f"{len(ignored) - len(present)} of {len(ignored)} gitignored manifest files are absent "
                    f"({len(present)} present files verified)")


@pytest.mark.slow
@pytest.mark.requires_artifacts  # checks availability itself
def test_listed_artifacts_match_their_hashes():
    listed = listed_artifacts()
    present = [p for p in listed if (ROOT / p).is_file()]
    changed = [p for p in present if sha256(p) != listed[p]]
    assert not changed, f"{len(changed)} present artifacts differ from ARTIFACTS.sha256, e.g. {changed[:5]}"
    if len(present) < len(listed):
        pytest.skip(f"{len(listed) - len(present)} of {len(listed)} listed artifacts are absent "
                    f"({len(present)} present files verified)")


def test_artifact_list_contains_no_tracked_file():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    tracked = set(out.splitlines())
    overlap = sorted(set(listed_artifacts()) & tracked)
    assert not overlap, f"ARTIFACTS.sha256 lists tracked files: {overlap[:5]}"


def test_integrity_record_lists_every_frozen_file():
    """docs/research/integrity.md (section 4) names every hash-frozen file covered here, by path or file name."""
    text = (ROOT / "docs" / "research" / "integrity.md").read_text()
    paths = [p for p, _, _ in REGISTERED] + list(CACHED_DATASETS)
    unlisted = [p for p in paths if p not in text and Path(p).name not in text]
    assert not unlisted, f"hash-frozen files missing from docs/research/integrity.md: {unlisted}"
