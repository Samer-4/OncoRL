"""OncoRL v2: 21-day cycle interface -- multiple cycles, dose/recovery behaviour, ANC-based holds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    UNAVAILABLE_SIGNALS,
    CycleConfig,
    SimulatorConfig,
    TreatmentCycleInterface,
    signal_vector,
)


def _iface(key="hansson_2010", **cyc) -> TreatmentCycleInterface:
    sim_cfg = SimulatorConfig(anc_set=key, circ0=5.0 if key == "ozawa_2007" else None)
    return TreatmentCycleInterface(sim_cfg, CycleConfig(**cyc))


@pytest.mark.parametrize("key", sorted(ANC_PARAMETER_SETS))
def test_four_cycles_at_100_mg_m2_dose_and_recover(key):
    it = _iface(key, horizon_days=84.0)
    sig, _ = it.reset()
    visits, nadirs = [], []
    done = False
    while not done:
        sig, info, done = it.step(0)  # 100 mg/m2
        visits.append(info)
        nadirs.append(min(r["anc"] for r in info["trajectory"]))
    assert [v["visit_day"] for v in visits] == [0.0, 21.0, 42.0, 63.0]
    assert all(not v["held"] for v in visits)
    assert all(v["anc_at_visit"] >= 1.5 for v in visits)  # recovered above the label threshold
    assert all(n < 0.5 * it.sim.anc_model.circ0 for n in nadirs)  # each cycle produces a nadir
    assert sig["cumulative_dose"] == pytest.approx(400.0)
    assert sig["days_since_dose"] == pytest.approx(21.0)
    assert it.sim.time_days == pytest.approx(84.0)


def test_anc_hold_rule_forces_hold_then_resumes():
    # A 7-day cycle puts the next visit near the nadir, so the label rule (ANC < 1.5e9/L) must hold the dose.
    it = _iface(cycle_days=7.0, hold_days=7.0, horizon_days=42.0)
    it.reset()
    _, info0, _ = it.step(0)
    assert info0["dose_given_mg_m2"] == 100.0
    _, info1, _ = it.step(0)
    assert info1["anc_at_visit"] < 1.5
    assert info1["held"] and info1["hold_reason"] == "anc_below_threshold"
    assert info1["dose_given_mg_m2"] == 0.0
    infos = [info0, info1]
    done = False
    while not done:
        _, info, done = it.step(0)
        infos.append(info)
    resumed = [i for i in infos[2:] if not i["held"]]
    assert resumed, "dosing should resume once ANC recovers"
    assert all(i["anc_at_visit"] >= 1.5 for i in resumed)
    assert it.sim.signals()["cumulative_dose"] == pytest.approx(100.0 * (1 + len(resumed)))


def test_threshold_none_disables_forced_holds():
    it = _iface(cycle_days=7.0, anc_hold_threshold=None, horizon_days=14.0)
    it.reset()
    it.step(0)
    _, info, _ = it.step(0)
    assert info["anc_at_visit"] < 1.5 and not info["held"]


def test_requested_hold_and_dose_levels():
    it = _iface(dose_levels_mg_m2=(100.0, 75.0, 55.0), horizon_days=42.0)
    it.reset()
    _, info, _ = it.step(it.hold_action)
    assert info["held"] and info["hold_reason"] == "requested"
    assert it.sim.time_days == pytest.approx(7.0)
    _, info, _ = it.step(2)
    assert info["dose_given_mg_m2"] == 55.0
    with pytest.raises(ValueError):
        it.step(it.n_actions)


def test_horizon_and_reward_absent():
    it = _iface(horizon_days=21.0)
    it.reset()
    _, info, done = it.step(0)
    assert done and info["reward"] is None
    with pytest.raises(RuntimeError):
        it.step(0)


def test_signals_spec_and_unavailable_signals_are_masked():
    it = _iface(horizon_days=63.0)
    sig, _ = it.reset()
    assert len(sig) == 11
    assert math.isnan(sig["R"]) and math.isnan(sig["days_since_dose"]) and math.isnan(sig["dT_dt"])
    while True:
        sig, _, done = it.step(0)
        if done:
            break
    values, mask = signal_vector(sig)
    for k in UNAVAILABLE_SIGNALS:
        assert math.isnan(sig[k])
    assert set(UNAVAILABLE_SIGNALS) == {"I", "N"}
    assert mask.sum() == 9 and np.isfinite(values[mask]).all()
    assert sig["days_since_scan"] == pytest.approx(0.0)  # first AVADO scan at week 9 = day 63


def test_ozawa_dex_input_added_each_dose_only_if_configured():
    for each, expected_doses_with_dex in ((True, 2), (False, 1)):
        cfg = SimulatorConfig(anc_set="ozawa_2007", circ0=5.0, dex_input_each_dose=each)
        it = TreatmentCycleInterface(cfg, CycleConfig(horizon_days=42.0))
        it.reset()
        bumps = 0
        for _ in range(2):
            before = it.sim.internal_state()["anc_compartments"][5]
            it.sim.administer(100.0)
            after = it.sim.internal_state()["anc_compartments"][5]
            bumps += after > before
            for _ in range(84):
                it.sim.advance()
        assert bumps == expected_doses_with_dex
