"""OncoRL v2: Krishnan 2021 lesion TGI with K-PD exposure -- zero dose, exactness, numerical convergence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from oncorl.pmx import KRISHNAN_2021, KrishnanTGI, PharmacometricSimulator, SimulatorConfig, reference_solution
from oncorl.pmx.parameters import per_hour

ORGANS = ("liver", "lymph_node", "lung")
AMOUNT = 164.0


def test_zero_dose_lesions_grow_exponentially_at_kgrow():
    sim = PharmacometricSimulator(SimulatorConfig(lesions=ORGANS))
    for _ in range(120):  # 30 days
        sim.advance()
    ld = sim.internal_state()["lesion_diameters_mm"]
    t = sim.time_h
    expected = np.array([KRISHNAN_2021.organs[o].ld0.value * math.exp(per_hour(KRISHNAN_2021.organs[o].kgrow) * t)
                         for o in ORGANS])
    np.testing.assert_allclose(ld, expected, rtol=1e-12)
    assert sim.internal_state()["kpd_amount_mg"] == 0.0


def test_kpd_amount_halves_in_ln2_over_kkpd():
    tgi = KrishnanTGI(ORGANS)
    t_half = math.log(2) / tgi.kkpd
    kpd, _ = tgi.step_exact(AMOUNT, tgi.initial_lesions(), t_half, tau0=0.0)
    assert kpd == pytest.approx(AMOUNT / 2, rel=1e-12)


def _rk4_run(tgi: KrishnanTGI, h: float, hours: float) -> np.ndarray:
    kpd, ld, t = AMOUNT, tgi.initial_lesions(), 0.0
    for _ in range(round(hours / h)):
        kpd, ld = tgi.step_rk4(kpd, ld, h, t)
        t += h
    return ld


def test_rk4_converges_to_exact_solution_at_fourth_order():
    tgi = KrishnanTGI(ORGANS)
    hours = 84 * 24.0
    _, exact = tgi.step_exact(AMOUNT, tgi.initial_lesions(), hours, tau0=0.0)
    errs = [np.max(np.abs(_rk4_run(tgi, h, hours) - exact) / exact) for h in (48.0, 24.0, 12.0, 6.0)]
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:]))
    orders = [math.log2(e1 / e2) for e1, e2 in zip(errs, errs[1:])]
    assert min(orders) > 3.5, orders
    assert errs[-1] < 1e-9


def test_exact_solution_matches_reference_over_multiple_cycles():
    cfg = SimulatorConfig(lesions=ORGANS)
    sim = PharmacometricSimulator(cfg)
    sld = [sim.sld_true]
    for k in range(4 * 84):
        if k % 84 == 0:
            sim.administer(100.0)
        sld.append(sim.advance().sld_true_mm)
    ref = reference_solution(cfg, [(c * 504.0, 100.0) for c in range(4)], 4 * 504.0)
    np.testing.assert_allclose(sld, ref["sld"], rtol=1e-8)


def test_dosing_shrinks_lesions_relative_to_no_treatment_and_resistance_decays():
    treated = PharmacometricSimulator(SimulatorConfig(lesions=ORGANS))
    untreated = PharmacometricSimulator(SimulatorConfig(lesions=ORGANS))
    treated.administer(100.0)
    for _ in range(84):
        treated.advance()
        untreated.advance()
    assert treated.sld_true < treated.tgi.ld0.sum() < untreated.sld_true
    r = treated.signals()["R"]
    assert r == pytest.approx(math.exp(-0.126 / 168.0 * 21 * 24), rel=1e-12)


def test_organ_parameter_mapping_follows_published_code():
    o = KRISHNAN_2021.organs
    assert o["breast"].kgrow.value == o["liver"].kgrow.value  # TKG5 = TKG2
    assert o["mediastinum"].kgrow.value == o["other"].kgrow.value == o["lymph_node"].kgrow.value  # TKG6/7 = TKG3
    assert o["soft_tissue"].kdrug.value == o["breast"].kdrug.value == o["liver"].kdrug.value  # TDR4/5 = TDR2
    assert o["mediastinum"].kdrug.value == o["other"].kdrug.value == o["lung"].kdrug.value  # TDR6/7 = TDR1


def test_unknown_organ_rejected():
    with pytest.raises(ValueError):
        KrishnanTGI(("kidney",))
