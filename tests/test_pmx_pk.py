"""OncoRL v2: Ozawa 2007 three-compartment PK -- zero dose, mass balance, AUC consistency, exactness."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from oncorl.pmx import PharmacometricSimulator, SimulatorConfig, ThreeCompartmentPK
from oncorl.pmx.pk import IDX_AUC, IDX_ELIM

AMOUNT = 100.0 * 1.64  # mg (100 mg/m2 x 1.64 m2)


def _single_dose_states(pk: ThreeCompartmentPK, hours: float, step: float = 6.0):
    x = pk.initial_state()
    xs = [x]
    x = pk.propagate(x, 1.0, AMOUNT / 1.0)  # 1-h infusion
    xs.append(x)
    x = pk.propagate(x, step - 1.0, 0.0)
    xs.append(x)
    for _ in range(int((hours - step) / step)):
        x = pk.propagate(x, step, 0.0)
        xs.append(x)
    return np.array(xs)


def test_zero_dose_keeps_pk_at_zero():
    sim = PharmacometricSimulator(SimulatorConfig())
    for _ in range(200):
        rec = sim.advance()
    assert rec.conc_mg_l == 0.0 and rec.cumulative_auc == 0.0
    assert np.all(sim.internal_state()["pk"] == 0.0)


def test_mass_balance_and_elimination_equals_cl_times_auc():
    pk = ThreeCompartmentPK()
    xs = _single_dose_states(pk, hours=60 * 24)
    body_plus_elim = xs[1:, 0] + xs[1:, 1] + xs[1:, 2] + xs[1:, IDX_ELIM]
    np.testing.assert_allclose(body_plus_elim, AMOUNT, rtol=1e-10)
    # d(ELIM)/dt = k10*A1 = CL*C  =>  ELIM(t) = CL*AUC(t) exactly
    np.testing.assert_allclose(xs[1:, IDX_ELIM], pk.cl * xs[1:, IDX_AUC], rtol=1e-10)


def test_auc_infinity_equals_dose_over_clearance():
    pk = ThreeCompartmentPK()
    xs = _single_dose_states(pk, hours=200 * 24)
    assert xs[-1, IDX_AUC] == pytest.approx(AMOUNT / pk.cl, rel=1e-9)


def test_ozawa_terminal_half_life_documented_discrepancy_with_label():
    # KNOWN LIMITATION, not a validation: Ozawa 2007 sampled to 24 h after infusion. Its parameters imply a
    # terminal half-life of ~16.9 h, while the FDA label (01/2023) reports a mean of 116 h (range of means
    # 92-135 h) with 8-22 days of sampling. AUC to infinity (= dose/CL) is unaffected; late low-level
    # concentrations are underestimated. This test keeps the documented number in sync with the code.
    pk = ThreeCompartmentPK()
    eig = np.linalg.eigvals(pk.matrix[:3, :3])
    t_half = np.log(2) / np.min(np.abs(eig))
    assert t_half == pytest.approx(16.9, abs=0.1)
    assert t_half < 92.0


def test_exact_propagation_matches_tight_radau():
    pk = ThreeCompartmentPK()
    x0 = pk.initial_state()

    def f(t, x, r):
        return pk.rhs(x, r)

    x_inf = solve_ivp(f, (0, 1.0), x0, method="Radau", rtol=1e-12, atol=1e-14, args=(AMOUNT,)).y[:, -1]
    x_ref = solve_ivp(f, (1.0, 48.0), x_inf, method="Radau", rtol=1e-12, atol=1e-14, args=(0.0,)).y[:, -1]
    x_exact = pk.propagate(pk.propagate(x0, 1.0, AMOUNT), 47.0, 0.0)
    np.testing.assert_allclose(x_exact, x_ref, rtol=1e-8, atol=1e-12)


def test_linearity_and_step_invariance():
    pk = ThreeCompartmentPK()
    x0 = pk.initial_state()
    one = pk.propagate(pk.propagate(x0, 1.0, AMOUNT), 5.0, 0.0)
    many = pk.propagate(x0, 1.0, AMOUNT)
    for _ in range(20):
        many = pk.propagate(many, 0.25, 0.0)
    np.testing.assert_allclose(one, many, rtol=1e-11, atol=1e-14)
    double = pk.propagate(pk.propagate(x0, 1.0, 2 * AMOUNT), 5.0, 0.0)
    np.testing.assert_allclose(double, 2 * one, rtol=1e-12)


def test_simulator_auc_and_mass_balance_over_cycles():
    sim = PharmacometricSimulator(SimulatorConfig())
    for k in range(4 * 84 + 400):
        if k % 84 == 0 and k < 4 * 84:
            sim.administer(100.0)
        sim.advance()
    st = sim.internal_state()
    pk = sim.pk
    total = st["cumulative_amount_mg"]
    assert total == pytest.approx(4 * AMOUNT)
    assert pk.amount_in_body(st["pk"]) + st["pk"][IDX_ELIM] == pytest.approx(total, rel=1e-10)
    assert sim.signals()["cumulative_auc"] == pytest.approx(st["pk"][IDX_ELIM] / pk.cl, rel=1e-10)
    assert sim.signals()["cumulative_auc"] == pytest.approx(total / pk.cl, rel=1e-6)
