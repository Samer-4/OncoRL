"""Shared fixtures. Environments are the real upstream DTRGym AhnChemoEnv (no mocks of the simulator).

Also implements the ``requires_artifacts`` marker. Some tests need gitignored research artifacts (trained checkpoints,
replay buffers) that are listed with their SHA-256 in ``ARTIFACTS.sha256`` but are not in git, so a fresh clone does
not have them. For a test marked ``@pytest.mark.requires_artifacts("path", ...)``:

* every declared file that is present must match its SHA-256 in ``ARTIFACTS.sha256``; otherwise the test **fails**
  (a corrupted or modified artifact is never silently skipped);
* the test is **skipped** only if a declared file is absent.

A marker without paths documents that the test checks artifact availability itself (it verifies every present file
and skips only for absent ones).
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import pytest

from oncorl.config import TD3Config
from oncorl.envs import make_env

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_LIST = ROOT / "ARTIFACTS.sha256"


@functools.lru_cache(maxsize=1)
def listed_artifacts() -> dict[str, str]:
    """Relative path -> SHA-256 for every gitignored research artifact listed in ARTIFACTS.sha256."""
    out = {}
    for line in ARTIFACT_LIST.read_text().splitlines():
        if line.strip():
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


@functools.cache
def file_sha256(rel_path: str) -> str:
    h = hashlib.sha256()
    with open(ROOT / rel_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pytest_runtest_setup(item):
    marker = item.get_closest_marker("requires_artifacts")
    if marker is None or not marker.args:
        return
    listed = listed_artifacts()
    for path in marker.args:
        if path not in listed:
            pytest.fail(f"{path} is declared as a research artifact but is not listed in ARTIFACTS.sha256",
                        pytrace=False)
    present = [p for p in marker.args if (ROOT / p).is_file()]
    for path in present:
        if file_sha256(path) != listed[path]:
            pytest.fail(f"research artifact {path} is present but does not match its SHA-256 in ARTIFACTS.sha256 "
                        "(corrupted or modified)", pytrace=False)
    missing = [p for p in marker.args if p not in present]
    if missing:
        pytest.skip("needs gitignored research artifacts that are absent from this checkout: " + ", ".join(missing)
                    + " (listed in ARTIFACTS.sha256; see docs/guides/reproducibility.md)")

SETTING1 = "AhnChemoEnv-continuous-setting1"  # deterministic
SETTING3 = "AhnChemoEnv-continuous-setting3"  # PK/PD variation + state and observation noise
SETTING5 = "AhnChemoEnv-continuous-setting5"  # ... + missing observations


@pytest.fixture
def env1():
    env = make_env(SETTING1)
    yield env
    env.close()


@pytest.fixture
def env3():
    env = make_env(SETTING3)
    yield env
    env.close()


@pytest.fixture
def short_env3():
    """Setting 3 with a 40-step (10-day) horizon, for fast tests that need complete episodes."""
    env = make_env(SETTING3, max_t=40)
    yield env
    env.close()


@pytest.fixture
def small_td3_config() -> TD3Config:
    return TD3Config(hidden_sizes=(32, 32), batch_size=16, buffer_size=1000)


def constant_action(value: float) -> np.ndarray:
    return np.array([value], dtype=np.float32)
