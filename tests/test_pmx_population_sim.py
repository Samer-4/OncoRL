"""OncoRL v2 variability: numerical stability and treatment-cycle behaviour across sampled patients."""

from __future__ import annotations

import numpy as np
import pytest

from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    CycleConfig,
    PharmacometricSimulator,
    SimulatorConfig,
    TreatmentCycleInterface,
    encode_observation,
    reference_solution,
)
from oncorl.pmx import population as pop

SETS = sorted(ANC_PARAMETER_SETS)
RTOL, ATOL = 1e-3, 1e-4  # mixed ANC tolerance for sampled patients (1e9/L)


@pytest.fixture(scope="module")
def test_cohort():
    return pop.build_cohort("test", 200, master_seed=pop.DEFAULT_MASTER_SEED)


def _patient(draw, key):
    return pop.individualize(draw, key, circ0_scenario=5.0)


@pytest.mark.parametrize("key", SETS)
def test_sampled_patients_numerically_stable_over_eight_cycles(key, test_cohort):
    for d in test_cohort.draws[:25]:
        it = TreatmentCycleInterface(
            SimulatorConfig(anc_set=key, scan_noise=True), CycleConfig(), patient=_patient(d, key)
        )
        sig, _ = it.reset()
        done = False
        while not done:
            sig, info, done = it.step(0)
            for r in info["trajectory"]:
                assert np.isfinite([r["anc"], r["conc_mg_l"], r["sld_true_mm"], r["cumulative_auc"]]).all()
                assert r["anc"] > 0 and r["sld_true_mm"] > 0 and r["conc_mg_l"] >= 0
            assert np.isfinite(encode_observation(sig)).all()
        st = it.sim.internal_state()
        assert np.isfinite(st["anc_compartments"]).all() and (st["anc_compartments"][:5] > 0).all()


@pytest.mark.parametrize("key", SETS)
def test_extreme_sampled_patients_match_reference(key, test_cohort):
    def severity(d):
        return max(abs(d.z["anc_slope"]), abs(d.z["pk_v1"]), abs(d.z["pk_cl"]), abs(d.z["anc_mtt"]),
                   abs(d.z["anc_ip0"]), abs(d.z["anc_circ0"]))

    picks = sorted(test_cohort.draws, key=severity, reverse=True)[:4] + test_cohort.draws[:2]
    for d in picks:
        p = _patient(d, key)
        cfg = SimulatorConfig(anc_set=key)
        sim = PharmacometricSimulator(cfg, patient=p)
        anc = [sim.anc]
        for k in range(2 * 84):
            if k % 84 == 0:
                sim.administer(100.0)
            anc.append(sim.advance().anc)
        ref = reference_solution(cfg, [(0.0, 100.0), (504.0, 100.0)], 2 * 504.0, patient=p)
        assert np.all(np.abs(np.array(anc) - ref["anc"]) <= RTOL * ref["anc"] + ATOL), d.patient_id


def test_heterogeneous_patients_differ_in_holds_and_rule_is_respected(test_cohort):
    # At the label q21d schedule the label hold rule almost never binds in these models (ANC has recovered,
    # usually above baseline, by day 21; see the population report). A dose-dense 14-day cycle (configurable)
    # is used here to exercise the rule across heterogeneous patients.
    key = "kloft_2006"
    n_holds = []
    for d in test_cohort.draws[:60]:
        it = TreatmentCycleInterface(SimulatorConfig(anc_set=key), CycleConfig(cycle_days=14.0, horizon_days=126.0),
                                     patient=_patient(d, key))
        it.reset()
        holds, doses, done = 0, 0, False
        while not done:
            day = it.sim.time_days
            _, info, done = it.step(0)
            assert info["held"] == (info["anc_at_visit"] < 1.5)
            if info["held"]:
                holds += 1
                assert info["hold_reason"] == "anc_below_threshold"
            else:
                doses += 1
            expected = day + (7.0 if info["held"] else 14.0)
            assert it.sim.time_days == pytest.approx(min(expected, 126.0))
        assert it.sim.signals()["cumulative_dose"] == pytest.approx(100.0 * doses)
        n_holds.append(holds)
    assert min(n_holds) == 0 and max(n_holds) > 0  # heterogeneity produces both behaviours


def test_hansson_parameters_switch_only_at_doses_and_are_otherwise_fixed(test_cohort):
    p = _patient(test_cohort.draws[0], "hansson_2010")
    sim = PharmacometricSimulator(SimulatorConfig(anc_set="hansson_2010"), patient=p)
    assert sim.anc_model.mtt == p.occasion_mtt[0]
    for course in range(3):
        sim.administer(100.0)
        assert sim.anc_model.mtt == pytest.approx(p.occasion_mtt[course])
        assert sim.anc_model.slope == pytest.approx(p.occasion_slope[course])
        for _ in range(84):
            sim.advance()
            assert sim.anc_model.mtt == pytest.approx(p.occasion_mtt[course])  # fixed within the course
    assert sim.pk.cl == p.pk_cl and np.array_equal(sim.tgi.kgrow, np.array(p.tgi_kgrow))
    # reset restores occasion 0
    sim.reset()
    assert sim.anc_model.mtt == pytest.approx(p.occasion_mtt[0])


def test_non_iov_configurations_keep_parameters_constant_across_cycles(test_cohort):
    p = _patient(test_cohort.draws[1], "kloft_2006")
    sim = PharmacometricSimulator(SimulatorConfig(anc_set="kloft_2006"), patient=p)
    seen = set()
    for _ in range(3):
        sim.administer(100.0)
        seen.add((sim.anc_model.mtt, sim.anc_model.slope))
        for _ in range(84):
            sim.advance()
    assert len(seen) == 1


def test_patient_episode_is_reproducible_including_scan_noise(test_cohort):
    p = _patient(test_cohort.draws[3], "hansson_2010")

    def run():
        it = TreatmentCycleInterface(SimulatorConfig(anc_set="hansson_2010", scan_noise=True),
                                     CycleConfig(horizon_days=168.0), patient=p)
        it.reset()
        out, done = [], False
        while not done:
            sig, info, done = it.step(0)
            out.append((info["anc_at_visit"], sig["T"], sig["cumulative_auc"]))
        return out

    assert run() == run()


def test_patient_config_mismatch_is_rejected(test_cohort):
    p = _patient(test_cohort.draws[0], "kloft_2006")
    with pytest.raises(ValueError):
        PharmacometricSimulator(SimulatorConfig(anc_set="hansson_2010"), patient=p)
    with pytest.raises(ValueError):
        PharmacometricSimulator(SimulatorConfig(anc_set="kloft_2006", circ0=5.0), patient=p)
    with pytest.raises(ValueError):
        PharmacometricSimulator(SimulatorConfig(anc_set="kloft_2006", lesions=("liver",)), patient=p)


def test_population_simulation_does_not_touch_global_numpy_rng(test_cohort):
    np.random.seed(9)
    before = np.random.get_state()
    for key in SETS:
        p = _patient(test_cohort.draws[0], key)
        it = TreatmentCycleInterface(SimulatorConfig(anc_set=key, scan_noise=True), CycleConfig(horizon_days=63.0),
                                     patient=p)
        it.reset()
        done = False
        while not done:
            _, _, done = it.step(0)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
