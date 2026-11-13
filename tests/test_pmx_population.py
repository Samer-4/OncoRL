"""OncoRL v2 variability: reproducible sampling, cohort separation, validity, published distributions."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import stats

from oncorl.pmx import ANC_PARAMETER_SETS, KRISHNAN_2021, OZAWA_2007_PK, InvalidDrawError
from oncorl.pmx import population as pop
from oncorl.pmx.parameters import DEFAULT_LESIONS, per_hour

SETS = sorted(ANC_PARAMETER_SETS)
N_DIST = 4000


@pytest.fixture(scope="module")
def big_cohort():
    return pop.build_cohort("train", N_DIST, master_seed=7)


@pytest.fixture(scope="module")
def individuals(big_cohort):
    return {k: [pop.individualize(d, k, circ0_scenario=5.0) for d in big_cohort.draws] for k in SETS}


# ------------------------------------------------------------------------------------------ reproducibility
def test_draws_are_reproducible_and_seed_dependent():
    a = pop.draw_patient(11, "test", 2, 5)
    b = pop.draw_patient(11, "test", 2, 5)
    assert a == b
    assert pop.individualize(a, "hansson_2010") == pop.individualize(b, "hansson_2010")
    assert pop.draw_patient(12, "test", 2, 5).z != a.z
    c1 = pop.build_cohorts(3, {"train": 20, "validation": 10, "test": 10})
    c2 = pop.build_cohorts(3, {"train": 20, "validation": 10, "test": 10})
    for name in c1:
        assert c1[name].draws == c2[name].draws


def test_cohorts_do_not_depend_on_other_cohort_sizes():
    small = pop.build_cohorts(3, {"train": 5, "validation": 5, "test": 5})
    large = pop.build_cohorts(3, {"train": 200, "validation": 50, "test": 50})
    assert small["validation"].draws == large["validation"].draws[:5]
    assert small["test"].draws == large["test"].draws[:5]
    assert small["train"].draws == large["train"].draws[:5]


# ------------------------------------------------------------------------------------------ separation
def test_cohort_ids_unique_and_disjoint_with_distinct_streams():
    cohorts = pop.build_cohorts(2026, {"train": 300, "validation": 100, "test": 100})
    ids = [pid for c in cohorts.values() for pid in c.patient_ids]
    assert len(ids) == len(set(ids)) == 500
    for a in cohorts:
        for b in cohorts:
            if a < b:
                assert not set(cohorts[a].patient_ids) & set(cohorts[b].patient_ids)
    keys = [d.spawn_key for c in cohorts.values() for d in c.draws]
    assert len(set(keys)) == len(keys)
    zs = {tuple(d.z.values()) + d.z_lesion for c in cohorts.values() for d in c.draws}
    assert len(zs) == 500  # no patient's deviates are shared with any other patient
    assert all(d.patient_id.startswith(f"{d.cohort}-") for c in cohorts.values() for d in c.draws)


def test_unknown_cohort_rejected():
    with pytest.raises(ValueError):
        pop.build_cohort("holdout", 3)


# ------------------------------------------------------------------------------------------ validity
def test_all_individual_parameters_finite_and_positive(individuals):
    for key, plist in individuals.items():
        for p in plist:
            scalars = [p.pk_cl, p.pk_v1, p.circ0, p.mtt, p.slope_per_mg_l, p.tgi_lam, p.tgi_kkpd]
            seqs = [*p.occasion_mtt, *p.occasion_slope, *p.tgi_kgrow, *p.tgi_kdrug, *p.tgi_ld0]
            vals = np.array(scalars + seqs + ([p.ip0] if p.ip0 is not None else []))
            assert np.isfinite(vals).all() and (vals > 0).all(), (key, p.patient_id)


def test_invalid_draw_raises_and_is_excluded_explicitly(monkeypatch):
    d = pop.draw_patient(1, "test", 2, 0)
    bad = dataclasses.replace(d, z={**d.z, "tgi_kgrow": 1e6})  # exp overflow -> inf
    with pytest.raises(InvalidDrawError, match="kGROW"):
        pop.individualize(bad, "kloft_2006")

    real = pop.draw_patient

    def patched(master_seed, cohort, cohort_index, patient_index):
        dd = real(master_seed, cohort, cohort_index, patient_index)
        return dataclasses.replace(dd, z={**dd.z, "pk_v1": 1e6}) if patient_index == 2 else dd

    monkeypatch.setattr(pop, "draw_patient", patched)
    cohort = pop.build_cohort("test", 5, 1)
    assert [e["patient_id"] for e in cohort.excluded] == ["test-00002"]
    assert "invalid" in cohort.excluded[0]["reason"]
    assert len(cohort.draws) == 4 and "test-00002" not in cohort.patient_ids  # not resampled, not clipped


def test_extreme_draws_are_flagged_not_clipped(big_cohort):
    extreme = [d for d in big_cohort.draws if abs(d.z["anc_slope"]) > pop.EXTREME_Z]
    assert extreme, "expected some |z| > 3 among 4000 draws"
    d = extreme[0]
    p = pop.individualize(d, "kloft_2006")
    omega = pop.anc_random_effects("kloft_2006")["slope"].omega
    typ = ANC_PARAMETER_SETS["kloft_2006"].slope_per_mg_per_l()
    assert p.slope_per_mg_l == pytest.approx(typ * math.exp(omega * d.z["anc_slope"]), rel=1e-12)
    assert "anc_slope" in p.extreme_slots
    strict = pop.build_cohort("train", 300, master_seed=7, exclude_extreme=True)
    flagged = [d for d in big_cohort.draws[:300] if d.extreme_slots()]
    assert len(strict.excluded) == len(flagged)
    assert all(e["reason"].startswith("extreme") for e in strict.excluded)
    assert strict.draws == [d for d in big_cohort.draws[:300] if not d.extreme_slots()]


# ------------------------------------------------------------------------------------------ distributions
def _check_lognormal(log_ratio: np.ndarray, omega: float):
    n = len(log_ratio)
    assert abs(log_ratio.mean()) < 4 * omega / math.sqrt(n)
    assert log_ratio.std(ddof=1) == pytest.approx(omega, rel=0.05)
    assert stats.kstest(log_ratio / omega, "norm").pvalue > 1e-3


@pytest.mark.parametrize("key", SETS)
def test_anc_and_pk_distributions_match_published_variability(key, individuals):
    plist = individuals[key]
    pset = ANC_PARAMETER_SETS[key]
    re = pop.anc_random_effects(key)
    mtt0 = np.log([p.mtt / pset.mtt.value for p in plist])
    slope0 = np.log([p.slope_per_mg_l / pset.slope_per_mg_per_l() for p in plist])
    if key == "hansson_2010":
        iov = pop.anc_iov_effects(key)
        # occasion 0 = eta + kappa_0  ->  variance omega^2 + pi^2
        _check_lognormal(mtt0, math.hypot(re["mtt"].omega, iov["mtt"].omega))
        _check_lognormal(slope0, math.hypot(re["slope"].omega, iov["slope"].omega))
    else:
        _check_lognormal(mtt0, re["mtt"].omega)
        _check_lognormal(slope0, re["slope"].omega)
    if "circ0" in re:
        _check_lognormal(np.log([p.circ0 / pset.circ0.value for p in plist]), re["circ0"].omega)
    else:
        assert all(p.circ0 == 5.0 for p in plist)  # Ozawa: scenario value, no published variability
    if "ip0" in re:
        _check_lognormal(np.log([p.ip0 / pset.dex_ip0.value for p in plist]), re["ip0"].omega)
    pk_on = pop.PK_IIV_APPLIES[key][0]
    cl = np.log([p.pk_cl / OZAWA_2007_PK.cl.value for p in plist])
    if pk_on:
        _check_lognormal(cl, pop.pk_random_effects()["cl"].omega)
        _check_lognormal(np.log([p.pk_v1 / OZAWA_2007_PK.v1.value for p in plist]), pop.pk_random_effects()["v1"].omega)
    else:
        assert np.all(cl == 0.0)  # Hansson: typical PK, as in the published analysis


def test_hansson_between_cycle_variability(individuals):
    plist = individuals["hansson_2010"]
    iov = pop.anc_iov_effects("hansson_2010")
    # within-patient spread across occasions estimates pi (pooled over patients)
    lm = np.log(np.array([p.occasion_mtt for p in plist]))
    ls = np.log(np.array([p.occasion_slope for p in plist]))
    assert np.sqrt(lm.var(axis=1, ddof=1).mean()) == pytest.approx(iov["mtt"].omega, rel=0.03)
    assert np.sqrt(ls.var(axis=1, ddof=1).mean()) == pytest.approx(iov["slope"].omega, rel=0.03)
    for key in ("friberg_2002", "kloft_2006", "ozawa_2007"):
        assert all(len(set(p.occasion_mtt)) == 1 and len(set(p.occasion_slope)) == 1 for p in individuals[key])


def test_tumor_distributions_and_published_dependencies(individuals):
    plist = individuals["kloft_2006"]  # TGI sampling does not depend on the ANC configuration
    re = pop.tgi_random_effects()
    o = KRISHNAN_2021.organs
    kg = np.array([p.tgi_kgrow for p in plist])
    kd = np.array([p.tgi_kdrug for p in plist])
    _check_lognormal(np.log(kg[:, 0] / per_hour(o[DEFAULT_LESIONS[0]].kgrow)), re["kgrow"].omega)
    _check_lognormal(np.log(kd[:, 0] / (o[DEFAULT_LESIONS[0]].kdrug.value / 168)), re["kdrug"].omega)
    _check_lognormal(np.log([p.tgi_lam / per_hour(KRISHNAN_2021.lam) for p in plist]), re["lam"].omega)
    _check_lognormal(np.log([p.tgi_kkpd / per_hour(KRISHNAN_2021.kkpd) for p in plist]), re["kkpd"].omega)
    # shared patient eta across organs (Krishnan code: one ETA per parameter for all organs)
    np.testing.assert_allclose(kg / kg[:, :1], np.broadcast_to(kg[0] / kg[0, 0], kg.shape), rtol=1e-12)
    np.testing.assert_allclose(kd / kd[:, :1], np.broadcast_to(kd[0] / kd[0, 0], kd.shape), rtol=1e-12)
    # LD0 = theta * exp(eta_patient + kappa_lesion): total variance and between-lesion correlation
    ld = np.log(np.array([p.tgi_ld0 for p in plist]) / np.array([o[org].ld0.value for org in DEFAULT_LESIONS]))
    w_pat, w_les = re["ld0"].omega, re["ld0_lesion"].omega
    _check_lognormal(ld[:, 0], math.hypot(w_pat, w_les))
    r = np.corrcoef(ld[:, 0], ld[:, 1])[0, 1]
    assert r == pytest.approx(w_pat**2 / (w_pat**2 + w_les**2), abs=0.05)


def test_no_invented_correlations_between_independent_effects(big_cohort):
    z = np.array([[d.z[k] for k in pop.PATIENT_Z_SLOTS] for d in big_cohort.draws])
    c = np.corrcoef(z, rowvar=False)
    off = c[~np.eye(len(pop.PATIENT_Z_SLOTS), dtype=bool)]
    assert np.max(np.abs(off)) < 4 / math.sqrt(len(z))


def test_unsupported_parameters_stay_at_typical_values(individuals):
    from oncorl.pmx.simulator import SimulatorConfig, build_models

    for key in SETS:
        p = individuals[key][0]
        pk, anc, _ = build_models(SimulatorConfig(anc_set=key), p)
        pset = ANC_PARAMETER_SETS[key]
        assert anc.gamma == pset.gamma.value
        if pset.circ_half_life is not None:
            assert anc.kcirc == pytest.approx(math.log(2) / pset.circ_half_life.value)
        m = pk.matrix
        assert m[1, 1] == pytest.approx(-OZAWA_2007_PK.q2.value / OZAWA_2007_PK.v2.value)
        assert m[2, 2] == pytest.approx(-OZAWA_2007_PK.q3.value / OZAWA_2007_PK.v3.value)


def test_exact_lognormal_convention_reproduces_published_cv():
    cohort = pop.build_cohort("validation", 3000, master_seed=99, validate_for=())
    ps = [pop.individualize(d, "friberg_2002", convention="exact_lognormal") for d in cohort.draws]
    x = np.array([p.circ0 for p in ps]) / ANC_PARAMETER_SETS["friberg_2002"].circ0.value
    sample_cv = x.std(ddof=1) / x.mean()
    assert sample_cv == pytest.approx(0.42, rel=0.08)
    assert pop.omega_from_cv(42, "exact_lognormal") < pop.omega_from_cv(42, "nonmem")


def test_sampling_does_not_touch_global_numpy_rng():
    np.random.seed(5)
    before = np.random.get_state()
    pop.build_cohorts(1, {"train": 30, "validation": 10, "test": 10})
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_extreme_flags_only_cover_slots_a_configuration_uses():
    d = pop.draw_patient(1, "test", 2, 0)
    forced = dataclasses.replace(
        d, z={**d.z, "pk_cl": 5.0, "anc_ip0": 5.0, "anc_circ0": 5.0},
        z_lesion=(0.0,) * 9 + (6.0,), z_iov=((0.0, 0.0),) * 10 + ((6.0, 6.0),) + ((0.0, 0.0),) * 53,
    )
    hansson = pop.individualize(forced, "hansson_2010").extreme_slots
    kloft = pop.individualize(forced, "kloft_2006").extreme_slots
    ozawa = pop.individualize(forced, "ozawa_2007", circ0_scenario=5.0).extreme_slots
    assert "pk_cl" not in hansson and "pk_cl" in kloft  # Hansson: typical PK
    assert "anc_ip0" in ozawa and "anc_ip0" not in kloft  # IP0 exists only in Ozawa
    assert "anc_circ0" in kloft and "anc_circ0" not in ozawa  # Ozawa baseline is a fixed scenario value
    assert not any(s.startswith(("lesion", "iov")) for s in hansson + kloft + ozawa)  # unused slots ignored
