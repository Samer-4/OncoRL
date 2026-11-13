"""OncoRL v2: Friberg-type ANC model -- baseline equilibrium and numerical convergence (incl. nadir)."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.pmx import ANC_PARAMETER_SETS, FribergANC, PharmacometricSimulator, SimulatorConfig, reference_solution

SETS = sorted(ANC_PARAMETER_SETS)
OZAWA_TEST_CIRC0 = 5.0  # test assumption: Ozawa 2007 publishes no typical baseline (patient-specific)


def _cfg(key: str, **kw) -> SimulatorConfig:
    return SimulatorConfig(anc_set=key, circ0=OZAWA_TEST_CIRC0 if key == "ozawa_2007" else None, **kw)


@pytest.mark.parametrize("key", SETS)
def test_zero_dose_baseline_equilibrium(key):
    sim = PharmacometricSimulator(_cfg(key))
    z0 = sim.internal_state()["anc_compartments"].copy()
    for _ in range(240):  # 60 days
        sim.advance()
    np.testing.assert_allclose(sim.internal_state()["anc_compartments"], z0, rtol=1e-12, atol=1e-14)
    assert sim.anc == pytest.approx(sim.anc_model.circ0, rel=1e-12)


def test_hansson_steady_state_respects_fixed_circulating_half_life():
    m = FribergANC(ANC_PARAMETER_SETS["hansson_2010"])
    z = m.steady_state()
    assert m.kcirc == pytest.approx(np.log(2) / 7.0)
    assert z[0] == pytest.approx(m.circ0 * m.kcirc / m.ktr)
    np.testing.assert_allclose(m.rhs(z, 0.0), 0.0, atol=1e-14)


def test_ozawa_requires_explicit_baseline():
    with pytest.raises(ValueError, match="no published typical baseline"):
        FribergANC(ANC_PARAMETER_SETS["ozawa_2007"])


def _sim_anc(cfg: SimulatorConfig, n_cycles: int = 1, days: int = 21) -> np.ndarray:
    sim = PharmacometricSimulator(cfg)
    out = [sim.anc]
    per = days * 4
    for k in range(n_cycles * per):
        if k % per == 0:
            sim.administer(100.0)
        out.append(sim.advance().anc)
    return np.array(out)


@pytest.fixture(scope="module")
def references():
    return {
        key: reference_solution(_cfg(key), [(0.0, 100.0)], 21 * 24.0)["anc"]
        for key in SETS
    }


@pytest.mark.parametrize("key", SETS)
def test_anc_converges_with_substep_and_meets_tolerance_at_default(key, references):
    ref = references[key]
    errs = []
    for h in (6.0, 3.0, 1.0, 0.5, 0.25):
        anc = _sim_anc(_cfg(key, anc_substep_hours=h))
        errs.append(np.max(np.abs(anc - ref) / ref))
    # The substep h is refined by post_dose_refinement (4x) for 48 h after each dose, the drug-exposure
    # phase where most error is generated, and both scale together. With this refinement the error must
    # decrease strictly at every halving, and in the asymptotic regime (h <= 1 h) it must converge at the
    # scheme's theoretical second order (trapezoidal feedback average in the integrating factor). The 1.8
    # threshold leaves margin for floating-point and pre-asymptotic effects (observed 1.89-1.99).
    # (Before refinement was added, 3 h beat 1 h for Hansson/Kloft through error cancellation.)
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:])), errs
    orders = [np.log2(errs[2] / errs[3]), np.log2(errs[3] / errs[4])]
    assert min(orders) >= 1.8, (errs, orders)
    assert errs[4] < 1e-5
    default = _sim_anc(_cfg(key))  # default substep 1 h
    assert np.max(np.abs(default - ref) / ref) <= 1e-3


@pytest.mark.parametrize("key", SETS)
def test_nadir_magnitude_and_timing_match_reference(key, references):
    ref = references[key]
    anc = _sim_anc(_cfg(key))
    assert np.argmin(anc) == np.argmin(ref)  # same 6-hour interval
    assert anc.min() == pytest.approx(ref.min(), rel=1e-3)
