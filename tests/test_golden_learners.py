"""Golden regression: learner initialisation, updates, actions and action-to-dose semantics (Phase 2 Batch 0).

Covers the learner types added after the original golden record (tests/data/v2rl_learner_golden.npz):
sequential and bounded coordinated MATD3, both structured-critic learners, and TD3 with the history layout.
Exact on the platform recorded in tests/data/golden/metadata.json; numerical tolerances elsewhere.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parent / "data" / "golden"
_spec = importlib.util.spec_from_file_location("batch0_cases", GOLDEN / "batch0_cases.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

EXACT = G.is_exact_platform()
REF = np.load(GOLDEN / "learners.npz")
#: portable tolerances (rtol, atol) by array kind; pure arithmetic is held tighter than trained weights
PORTABLE_TOL = {"to_dose": (0.0, 1e-9), "executed": (0.0, 1e-9), "init": (0.0, 1e-6)}
DEFAULT_TOL = (1e-4, 1e-5)


@pytest.fixture(scope="module")
def now() -> dict[str, np.ndarray]:
    return G.compute_learners()


def test_same_cases(now):
    assert set(now) == set(REF.files)
    assert {k.split("/")[0] for k in REF.files} == set(G.LEARNER_SPECS)


@pytest.mark.parametrize("key", sorted(REF.files))
def test_learner_matches_golden(now, key):
    ref, cur = REF[key], now[key]
    assert ref.shape == cur.shape and ref.dtype == cur.dtype, key
    if EXACT:
        assert np.array_equal(ref, cur, equal_nan=True), f"{key} differs from the golden record"
    else:
        rtol, atol = PORTABLE_TOL.get(key.rsplit("/", 1)[1], DEFAULT_TOL)
        assert np.allclose(cur, ref, rtol=rtol, atol=atol, equal_nan=True), key


@pytest.mark.parametrize("name", sorted(G.LEARNER_SPECS))
def test_learner_behavioural_invariants(now, name):
    """Platform-independent: bounded actions, doses in [0, 100], finite weights, monotone dose maps."""
    for k in ("actions", "explore_actions"):
        a = now[f"{name}/{k}"]
        assert np.isfinite(a).all() and (np.abs(a) <= 1.0).all()
    assert np.isfinite(now[f"{name}/after_updates"]).all()
    dose = now[f"{name}/to_dose"]
    assert (dose >= 0.0).all() and (dose <= 100.0).all()
    if dose.shape[1] == 1 and not name.startswith("matd3"):  # single-actor: dose increases with the action
        assert (np.diff(dose[:, 0]) >= 0).all()
    if f"{name}/executed" in now:  # normalised executed request stays in [-1, 1]
        ex = now[f"{name}/executed"]
        assert (ex >= -1.0 - 1e-6).all() and (ex <= 1.0 + 1e-6).all()
