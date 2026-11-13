"""OncoRL v2: sensitivity across published ANC parameter sets, provenance, and isolation from the Ahn benchmark."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from oncorl.envs import make_env, verify_upstream_source
from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    KRISHNAN_2021,
    OZAWA_2007_PK,
    SIGNAL_SPEC,
    PharmacometricSimulator,
    SimulatorConfig,
    Status,
    reference_solution,
)
from oncorl.pmx.provenance import Param

from conftest import SETTING3, constant_action

# Independent cross-check values. They come from a separate script written during the research phase,
# which integrated the same published equations with SciPy Radau and no OncoRL code: typical patient,
# 100 mg/m2 x 1.64 m2, 1-h infusion, Ozawa PK, nadir on a 1-hour grid, Ozawa Circ0 = 5.0.
INDEPENDENT_NADIR = {"ozawa_2007": 0.545, "friberg_2002": 0.929, "hansson_2010": 0.236, "kloft_2006": 0.231}


@pytest.fixture(scope="module")
def dense_refs():
    out = {}
    for key in ANC_PARAMETER_SETS:
        cfg = SimulatorConfig(anc_set=key, circ0=5.0 if key == "ozawa_2007" else None)
        out[key] = reference_solution(cfg, [(0.0, 100.0)], 21 * 24.0, grid_h=1.0)
    return out


@pytest.mark.parametrize("key", sorted(ANC_PARAMETER_SETS))
def test_reference_reproduces_independent_research_script(key, dense_refs):
    assert dense_refs[key]["anc"].min() == pytest.approx(INDEPENDENT_NADIR[key], abs=1.5e-3)


def test_parameter_set_sensitivity_is_large_and_reported(dense_refs):
    nadirs = {k: r["anc"].min() for k, r in dense_refs.items()}
    days = {k: r["time_h"][np.argmin(r["anc"])] / 24 for k, r in dense_refs.items()}
    # Documents (does not validate) the spread between published sets on the same PK.
    assert max(nadirs.values()) / min(nadirs.values()) > 3.0
    assert all(5.0 <= d <= 12.0 for d in days.values())
    assert all(r["anc"][-1] > 1.5 for r in dense_refs.values())


def _all_params(obj) -> list[Param]:
    out = []
    for v in vars(obj).values():
        if isinstance(v, Param):
            out.append(v)
        elif isinstance(v, tuple):
            out.extend(p for p in v if isinstance(p, Param))
    return out


def test_every_parameter_has_provenance():
    objs = [OZAWA_2007_PK, *ANC_PARAMETER_SETS.values(), KRISHNAN_2021, *KRISHNAN_2021.organs.values()]
    params = [p for o in objs for p in _all_params(o)]
    assert len(params) > 50
    assert all(isinstance(p.status, Status) and p.source for p in params)


def test_known_inferences_and_pairings_are_flagged():
    sets = ANC_PARAMETER_SETS
    assert sets["ozawa_2007"].slope.status is Status.INFERRED
    assert sets["hansson_2010"].gamma.status is Status.INFERRED
    assert sets["ozawa_2007"].pk_pairing.status is Status.PUBLISHED
    for k in ("hansson_2010", "friberg_2002", "kloft_2006"):
        assert sets[k].pk_pairing.status is Status.PROPOSED
    # Friberg 2002 Slope 8.58 /uM equals Puisset's 10.6 mL/ug once converted with MW 807.9
    assert sets["friberg_2002"].slope_per_mg_per_l() == pytest.approx(10.62, abs=0.01)


def test_signal_spec_flags_unavailable_and_substitute_signals():
    status = {s.key: s.status for s in SIGNAL_SPEC}
    assert len(status) == 11
    assert status["I"] == status["N"] == "unavailable"
    assert status["B"] == "substitute"


# ------------------------------------------------------------------------------- benchmark isolation
def test_upstream_ahn_source_still_matches_pinned_commit():
    assert verify_upstream_source()["match"]


def test_pmx_does_not_import_upstream_or_benchmark_modules():
    code = "import sys, oncorl.pmx; print(any(m.startswith(('DTRGym','oncorl.envs')) for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_pmx_does_not_touch_global_numpy_rng():
    np.random.seed(123)
    state = np.random.get_state()
    sim = PharmacometricSimulator(SimulatorConfig(scan_noise=True, seed=1))
    sim.administer(100.0)
    for _ in range(300):
        sim.advance()
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]


def test_ahn_rollout_identical_with_interleaved_pmx_simulation():
    def rollout(interleave: bool):
        env = make_env(SETTING3, max_t=40)
        obs, info = env.reset(seed=7)
        sim = PharmacometricSimulator(SimulatorConfig(scan_noise=True, seed=3)) if interleave else None
        traj = [obs]
        for k in range(40):
            if interleave:
                if k == 0:
                    sim.administer(100.0)
                sim.advance()
            obs, r, term, trunc, info = env.step(constant_action(0.5))
            traj.append(np.append(obs, r))
            if term or trunc:
                break
        env.close()
        return traj

    a, b = rollout(False), rollout(True)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
