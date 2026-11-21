"""Golden regression: end-to-end training traces of the frozen training loop (Phase 2 Batch 0).

Six tiny training episodes per agent type (TD3, hard-min MATD3, sequential and bounded MATD3, both structured-critic
learners, TD3 with 3-step targets, TD3 with the history layout). Pins the interaction of environment, measurement
noise, replay, learners, dual updates, counterfactual collection and checkpoint selection. Exact (hashes of every
log and of the final weights) on the platform recorded in tests/data/golden/metadata.json. Elsewhere, where
training is chaotic under floating-point differences, behavioural checks only.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parent / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

EXACT = G.is_exact_platform()
REF = json.loads((GOLDEN / "traces.json").read_text())
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def now() -> dict:
    return json.loads(json.dumps(G.compute_traces()))  # same JSON normalisation as the stored fixture


def test_same_agents(now):
    assert set(now) == set(REF) == set(G.TRACE_AGENTS)


@pytest.mark.parametrize("name", sorted(REF))
def test_trace_behaviour(now, name):
    """Platform-independent checks."""
    ref, cur = REF[name], now[name]
    assert cur["n_episodes"] == ref["n_episodes"] == 6
    assert cur["episode_columns"] == ref["episode_columns"]
    assert cur["n_selection_rows"] == ref["n_selection_rows"]
    assert cur["n_update_rows"] == ref["n_update_rows"]
    assert all(np.isfinite(v) for vals in cur["episodes"].values() for v in vals)
    assert all(0.0 <= lam <= 5.0 for lam in cur["lam_final"])
    assert all(0.0 <= d <= 100.0 for d in cur["episodes"]["mean_dose_given"])
    assert 0 <= cur["best_episode"] < 6


@pytest.mark.parametrize("name", sorted(REF))
def test_trace_matches_golden_exactly(now, name):
    if not EXACT:
        pytest.skip("exact training traces are compared on the recorded platform only (see metadata.json)")
    diffs = G.compare(REF[name], now[name], exact=True, rtol=0.0, atol=0.0)
    assert not diffs, "\n".join(diffs[:20])
