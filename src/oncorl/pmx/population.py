"""Simulated patient variability and reproducible evaluation cohorts (OncoRL v2, research only).

**What is sampled.** Only random effects whose magnitudes are published and already recorded in
``oncorl.pmx.parameters``. They are applied in the published exponential (log-normal) form
``P_i = P_typ * exp(eta_i)`` with ``eta_i ~ N(0, omega^2)``:

* PK (Ozawa 2007): CL, V1. Q2, V2, Q3 and V3 have no reported variability and stay typical.
* ANC (per configuration): baseline, MTT, Slope; Ozawa IP0. gamma stays typical everywhere (no IIV
  reported, or set to 0 in the reprint).
* Hansson 2010 between-cycle variability (IOV): an occasion is one treatment course (Hansson Methods), with
  ``P_ik = P_typ * exp(eta_i + kappa_ik)``, ``kappa ~ N(0, pi^2)``, for MTT and Slope.
* TGI (Krishnan 2021 supplement code): one patient eta each for kGROW, kDRUG and lambda, *shared across organs*,
  and an eta for kKPD. Baseline diameter uses a patient eta shared by all lesions plus a lesion-level eta:
  ``LD0_ij = theta_org * exp(eta_i + kappa_ij)``.

**What is not sampled (kept at typical or scenario values).** gamma, circulating half-life, Q2/V2/Q3/V3,
BSA, the lesion configuration, the Ozawa baseline ANC (no distribution published), all covariates, and
parameter *uncertainty* (RSE). No correlations are introduced: every eta is independent. That matches the
diagonal $OMEGA in the Krishnan and Ozawa code. For the other sources no covariance was reported (INFERRED
independence).

**Dependency rule (published basis).** Hansson 2010 fitted docetaxel with *typical* population PK ("no
individual PK data were available"). Its Slope variability therefore already contains PK variability, so PK
IIV is **not** applied under the Hansson configuration. Friberg 2002 (thesis: "All predictions in the PD
modelling were based on individual concentration-time profiles"), Kloft 2006 (Netterberg 2017: individual
predicted concentrations) and Ozawa 2007 (individual PK from a sequential fit, INFERRED) receive PK IIV.

**Patient variability vs model-configuration uncertainty.** A patient is a set of standard-normal deviates
``z``, drawn once and independently of the ANC configuration. Under a configuration, ``eta = omega_config * z``.
The same patient can therefore be evaluated under all four ANC configurations (common random numbers):
differences between configurations reflect model uncertainty, not new patients. This pairing is a PROPOSED
evaluation design and creates no correlation within any configuration.

**CV-to-omega convention (INFERRED).** Except for Krishnan, whose omega^2 values are printed in the code,
sources report CV%. The default ``"nonmem"`` convention uses omega = CV/100, the usual NONMEM reporting of
sqrt(omega^2). Krishnan's printed CVs equal sqrt(omega^2) exactly, which supports this reading. The
alternative ``"exact_lognormal"`` (omega = sqrt(ln(1 + CV^2))) is available as a sensitivity option.

**Invalid and extreme draws.** A draw that makes any individual parameter non-finite or non-positive raises
``InvalidDrawError``. Cohort building records such patients as excluded; nothing is clipped. Draws with
|z| > ``EXTREME_Z`` are kept and flagged (reporting threshold, PROPOSED). Optionally they can be excluded
explicitly; that is recorded and is never done by silent resampling.

Randomness uses only ``numpy.random.SeedSequence`` / ``Generator``, never the global RNG.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from oncorl.pmx.parameters import (
    ANC_PARAMETER_SETS,
    DEFAULT_LESIONS,
    KRISHNAN_2021,
    OZAWA_2007_PK,
    Param,
    Status,
    per_hour,
)

CVConvention = Literal["nonmem", "exact_lognormal"]
MAX_LESION_SLOTS = 10  # Krishnan: up to 10 target lesions per patient (RECIST 1.0)
MAX_OCCASIONS = 64  # pre-drawn treatment courses per patient for IOV
EXTREME_Z = 3.0  # PROPOSED reporting threshold for flagging extreme draws
FLAG_OCCASIONS = 8  # PROPOSED: occasion-level deviates are flagged for the first 8 courses (168-day horizon)

#: z-slot names, drawn for every patient regardless of configuration.
PATIENT_Z_SLOTS: tuple[str, ...] = (
    "pk_cl", "pk_v1",
    "anc_circ0", "anc_mtt", "anc_slope", "anc_ip0",
    "tgi_kgrow", "tgi_kdrug", "tgi_lam", "tgi_kkpd", "tgi_ld0",
)
IOV_SLOTS: tuple[str, ...] = ("iov_mtt", "iov_slope")


def omega_from_cv(cv_percent: float, convention: CVConvention = "nonmem") -> float:
    cv = float(cv_percent) / 100.0
    if convention == "nonmem":
        return cv
    if convention == "exact_lognormal":
        return math.sqrt(math.log1p(cv * cv))
    raise ValueError(f"unknown CV convention {convention!r}")


@dataclass(frozen=True)
class RandomEffect:
    """One published random effect: P_i = P_typ * exp(omega * z)."""

    slot: str  # z-slot it consumes
    target: str
    level: str  # "patient" | "lesion" | "occasion"
    omega: float  # SD of eta on the log scale
    reported: str  # what the source printed (e.g. "CV 42%" or "omega^2 1.84")
    basis: Param  # provenance of the magnitude
    convention_status: Status  # PUBLISHED (omega^2 printed) or INFERRED (CV -> omega)


def _cv_effect(slot, target, level, p: Param, convention: CVConvention) -> RandomEffect:
    omega = omega_from_cv(p.value, convention)
    return RandomEffect(slot, target, level, omega, f"CV {p.value:g}%", p, Status.INFERRED)


def _iiv(pset_key: str, note_prefix: str) -> Param:
    for p in ANC_PARAMETER_SETS[pset_key].iiv:
        if p.note.startswith(note_prefix):
            return p
    raise KeyError(f"{pset_key}: no IIV entry starting with {note_prefix!r}")


def pk_random_effects(convention: CVConvention = "nonmem") -> dict[str, RandomEffect]:
    return {
        "cl": _cv_effect("pk_cl", "CL", "patient", OZAWA_2007_PK.iiv_cl, convention),
        "v1": _cv_effect("pk_v1", "V1", "patient", OZAWA_2007_PK.iiv_v1, convention),
    }


#: Which ANC configurations receive PK IIV, with the published basis for each decision.
PK_IIV_APPLIES: dict[str, tuple[bool, str]] = {
    "hansson_2010": (False, "Hansson 2010 manuscript: 'no individual PK data were available and typical population "
                            "PK parameters were used'; Slope IIV/IOV already absorb PK variability"),
    "friberg_2002": (True, "Friberg 2003 thesis: PD predictions 'based on individual concentration-time profiles'"),
    "kloft_2006": (True, "Netterberg 2017: 'Individual predicted docetaxel concentration time-profiles were "
                         "available'"),
    "ozawa_2007": (True, "Ozawa 2007 PD code reads individual CL..V3 per patient (sequential fit, INFERRED)"),
}

_ANC_IIV_NOTES = {
    "hansson_2010": {"circ0": "IIV ANC0", "mtt": "IIV MTT", "slope": "IIV Slope"},
    "friberg_2002": {"circ0": "IIV Circ0", "mtt": "IIV MTT", "slope": "IIV Slope"},
    "kloft_2006": {"circ0": "IIV ANC0", "mtt": "IIV MTT", "slope": "IIV Slope"},
    "ozawa_2007": {"mtt": "IIV MTT", "slope": "IIV Slope", "ip0": "IIV IP0"},
}


def anc_random_effects(key: str, convention: CVConvention = "nonmem") -> dict[str, RandomEffect]:
    """Patient-level ANC effects for one configuration (unsupported parameters are absent, i.e. fixed)."""
    out = {}
    for target, note in _ANC_IIV_NOTES[key].items():
        out[target] = _cv_effect(f"anc_{target}", target, "patient", _iiv(key, note), convention)
    return out


def anc_iov_effects(key: str, convention: CVConvention = "nonmem") -> dict[str, RandomEffect]:
    """Between-cycle (occasion) effects. Only Hansson 2010 reports docetaxel IOV (MTT 16%, Slope 19%)."""
    if key != "hansson_2010":
        return {}
    return {
        "mtt": _cv_effect("iov_mtt", "MTT", "occasion", _iiv(key, "IOV MTT"), convention),
        "slope": _cv_effect("iov_slope", "Slope", "occasion", _iiv(key, "IOV Slope"), convention),
    }


def _omega2_effect(slot, target, level, p: Param) -> RandomEffect:
    return RandomEffect(slot, target, level, math.sqrt(p.value), f"omega^2 {p.value:g}", p, Status.PUBLISHED)


def tgi_random_effects() -> dict[str, RandomEffect]:
    iiv = {p.note.split(" ")[0] + ("_other" if "'other'" in p.note else ""): p for p in KRISHNAN_2021.iiv}
    return {
        "kgrow": _omega2_effect("tgi_kgrow", "kGROW (all organs, shared eta)", "patient", iiv["kGROW"]),
        "lam": _omega2_effect("tgi_lam", "lambda", "patient", iiv["lambda"]),
        "kdrug": _omega2_effect("tgi_kdrug", "kDRUG (all organs, shared eta)", "patient", iiv["kDRUG"]),
        "ld0": _omega2_effect("tgi_ld0", "LD0 patient component (all lesions)", "patient", iiv["LD0"]),
        "kkpd": _omega2_effect("tgi_kkpd", "kKPD", "patient", iiv["kKPD"]),
        "ld0_lesion": _omega2_effect("lesion", "LD0 lesion component", "lesion", iiv["inter-lesion"]),
        "ld0_lesion_other": _omega2_effect("lesion", "LD0 lesion component ('other')", "lesion",
                                           iiv["inter-lesion_other"]),
    }


# ----------------------------------------------------------------------------------------------- draws
@dataclass(frozen=True)
class PatientDraw:
    """Configuration-independent random deviates for one synthetic patient."""

    patient_id: str
    cohort: str
    master_seed: int
    spawn_key: tuple[int, int]
    z: dict[str, float]
    z_lesion: tuple[float, ...]
    z_iov: tuple[tuple[float, float], ...]  # (iov_mtt, iov_slope) per occasion

    def scan_seed_sequence(self) -> np.random.SeedSequence:
        """Independent stream for scan measurement noise (child 4 of the patient root)."""
        return _patient_root(self.master_seed, self.spawn_key).spawn(5)[4]

    def extreme_slots(
        self,
        threshold: float = EXTREME_Z,
        *,
        slots: tuple[str, ...] = PATIENT_Z_SLOTS,
        n_lesions: int = len(DEFAULT_LESIONS),
        n_occasions: int = 0,
    ) -> tuple[str, ...]:
        """Deviates with |z| > threshold among the slots that are actually used. Pre-drawn but unused lesion and
        occasion slots are ignored. The default covers patient-level slots and the default lesions only."""
        names = [k for k in slots if abs(self.z[k]) > threshold]
        names += [f"lesion{j}" for j, v in enumerate(self.z_lesion[:n_lesions]) if abs(v) > threshold]
        names += [f"iov{k}_{s}" for k, pair in enumerate(self.z_iov[:n_occasions]) for s, v in zip(IOV_SLOTS, pair)
                  if abs(v) > threshold]
        return tuple(names)


def _patient_root(master_seed: int, spawn_key: tuple[int, int]) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=int(master_seed), spawn_key=tuple(int(k) for k in spawn_key))


def draw_patient(master_seed: int, cohort: str, cohort_index: int, patient_index: int) -> PatientDraw:
    """Independent Generators per model block (PK, ANC, TGI, IOV, scan), derived from (seed, cohort, patient)."""
    key = (int(cohort_index), int(patient_index))
    pk_ss, anc_ss, tgi_ss, iov_ss, _scan_ss = _patient_root(master_seed, key).spawn(5)
    pk = np.random.default_rng(pk_ss).standard_normal(2)
    anc = np.random.default_rng(anc_ss).standard_normal(4)
    tgi_rng = np.random.default_rng(tgi_ss)
    tgi = tgi_rng.standard_normal(5)
    lesion = tgi_rng.standard_normal(MAX_LESION_SLOTS)
    iov = np.random.default_rng(iov_ss).standard_normal((MAX_OCCASIONS, 2))
    z = dict(zip(PATIENT_Z_SLOTS, [*pk, *anc, *tgi]))
    return PatientDraw(
        patient_id=f"{cohort}-{patient_index:05d}",
        cohort=cohort,
        master_seed=int(master_seed),
        spawn_key=key,
        z={k: float(v) for k, v in z.items()},
        z_lesion=tuple(float(v) for v in lesion),
        z_iov=tuple((float(a), float(b)) for a, b in iov),
    )


# ----------------------------------------------------------------------------------------------- individualise
class InvalidDrawError(ValueError):
    """A draw produced a non-finite or non-positive individual parameter. Never clipped."""


@dataclass(frozen=True)
class IndividualParameters:
    patient_id: str
    anc_set: str
    lesions: tuple[str, ...]
    convention: str
    pk_iiv_applied: bool
    pk_cl: float  # L/h
    pk_v1: float  # L
    circ0: float  # 1e9/L
    mtt: float  # h, occasion 0 (first course)
    slope_per_mg_l: float  # occasion 0
    ip0: float | None
    occasion_mtt: tuple[float, ...]  # per treatment course (== mtt for all courses without IOV)
    occasion_slope: tuple[float, ...]
    tgi_kgrow: tuple[float, ...]  # 1/h, per lesion
    tgi_kdrug: tuple[float, ...]  # 1/(mg*h), per lesion
    tgi_ld0: tuple[float, ...]  # mm, per lesion
    tgi_lam: float  # 1/h
    tgi_kkpd: float  # 1/h
    has_iov: bool
    extreme_slots: tuple[str, ...]
    draw: PatientDraw = field(repr=False, compare=False)

    def as_row(self) -> dict:
        row = {k: getattr(self, k) for k in (
            "patient_id", "anc_set", "pk_iiv_applied", "pk_cl", "pk_v1", "circ0", "mtt", "slope_per_mg_l", "ip0",
            "tgi_lam", "tgi_kkpd", "has_iov")}
        for j, organ in enumerate(self.lesions):
            row[f"ld0_{organ}"] = self.tgi_ld0[j]
            row[f"kgrow_{organ}"] = self.tgi_kgrow[j]
            row[f"kdrug_{organ}"] = self.tgi_kdrug[j]
        row["sld0"] = float(sum(self.tgi_ld0))
        row["n_extreme_slots"] = len(self.extreme_slots)
        row["extreme_slots"] = ";".join(self.extreme_slots)
        return row


def _exp(x: float) -> float:
    """exp() that returns +inf on overflow, so the validity check reports the draw instead of crashing."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _check(name: str, value: float, patient_id: str) -> float:
    if not (math.isfinite(value) and value > 0):
        raise InvalidDrawError(f"{patient_id}: individual {name} = {value!r} is not finite and positive")
    return float(value)


def individualize(
    draw: PatientDraw,
    anc_set: str,
    lesions: tuple[str, ...] = DEFAULT_LESIONS,
    convention: CVConvention = "nonmem",
    circ0_scenario: float | None = None,
) -> IndividualParameters:
    """Map configuration-independent deviates to individual parameters for one ANC configuration.

    ``circ0_scenario`` is required for ``ozawa_2007`` (no published baseline or baseline distribution); it is
    applied to every patient without variability.
    """
    if anc_set not in ANC_PARAMETER_SETS:
        raise ValueError(f"unknown ANC configuration {anc_set!r}")
    if len(lesions) > MAX_LESION_SLOTS:
        raise ValueError(f"at most {MAX_LESION_SLOTS} lesions")
    pid = draw.patient_id
    pset = ANC_PARAMETER_SETS[anc_set]
    z = draw.z

    # PK
    pk_applies = PK_IIV_APPLIES[anc_set][0]
    pk_re = pk_random_effects(convention)
    cl = float(OZAWA_2007_PK.cl.value)
    v1 = float(OZAWA_2007_PK.v1.value)
    if pk_applies:
        cl *= _exp(pk_re["cl"].omega * z["pk_cl"])
        v1 *= _exp(pk_re["v1"].omega * z["pk_v1"])

    # ANC (patient level)
    re = anc_random_effects(anc_set, convention)
    if pset.circ0 is None:
        if circ0_scenario is None:
            raise ValueError(f"{anc_set} has no published baseline; pass circ0_scenario")
        circ0 = float(circ0_scenario)
    else:
        circ0 = float(pset.circ0.value)
    if "circ0" in re:
        circ0 *= _exp(re["circ0"].omega * z["anc_circ0"])
    eta_mtt = re["mtt"].omega * z["anc_mtt"]
    eta_slope = re["slope"].omega * z["anc_slope"]
    mtt_typ = float(pset.mtt.value)
    slope_typ = pset.slope_per_mg_per_l()
    ip0 = None
    if pset.dex_ip0 is not None:
        ip0 = float(pset.dex_ip0.value)
        if "ip0" in re:
            ip0 *= _exp(re["ip0"].omega * z["anc_ip0"])

    # ANC (occasion level, Hansson only)
    iov = anc_iov_effects(anc_set, convention)
    if iov:
        occ_mtt = tuple(mtt_typ * _exp(eta_mtt + iov["mtt"].omega * a) for a, _ in draw.z_iov)
        occ_slope = tuple(slope_typ * _exp(eta_slope + iov["slope"].omega * b) for _, b in draw.z_iov)
    else:
        occ_mtt = (mtt_typ * _exp(eta_mtt),) * MAX_OCCASIONS
        occ_slope = (slope_typ * _exp(eta_slope),) * MAX_OCCASIONS

    # TGI (Krishnan code structure)
    t = tgi_random_effects()
    f_kgrow = _exp(t["kgrow"].omega * z["tgi_kgrow"])
    f_kdrug = _exp(t["kdrug"].omega * z["tgi_kdrug"])
    kgrow = tuple(per_hour(KRISHNAN_2021.organs[o].kgrow) * f_kgrow for o in lesions)
    kdrug = tuple(KRISHNAN_2021.organs[o].kdrug.value / 168.0 * f_kdrug for o in lesions)
    eta_ld0 = t["ld0"].omega * z["tgi_ld0"]
    ld0 = []
    for j, organ in enumerate(lesions):
        w = t["ld0_lesion_other"].omega if organ == "other" else t["ld0_lesion"].omega
        ld0.append(KRISHNAN_2021.organs[organ].ld0.value * _exp(eta_ld0 + w * draw.z_lesion[j]))
    lam = per_hour(KRISHNAN_2021.lam) * _exp(t["lam"].omega * z["tgi_lam"])
    kkpd = per_hour(KRISHNAN_2021.kkpd) * _exp(t["kkpd"].omega * z["tgi_kkpd"])

    # explicit validity checks (no clipping)
    for name, v in (("CL", cl), ("V1", v1), ("Circ0", circ0), ("lambda", lam), ("kKPD", kkpd)):
        _check(name, v, pid)
    for name, seq in (("MTT", occ_mtt), ("Slope", occ_slope), ("kGROW", kgrow), ("kDRUG", kdrug), ("LD0", ld0)):
        for v in seq:
            _check(name, v, pid)
    if ip0 is not None:
        _check("IP0", ip0, pid)

    return IndividualParameters(
        patient_id=pid, anc_set=anc_set, lesions=tuple(lesions), convention=convention, pk_iiv_applied=pk_applies,
        pk_cl=cl, pk_v1=v1, circ0=circ0, mtt=occ_mtt[0], slope_per_mg_l=occ_slope[0], ip0=ip0,
        occasion_mtt=occ_mtt, occasion_slope=occ_slope,
        tgi_kgrow=kgrow, tgi_kdrug=kdrug, tgi_ld0=tuple(ld0), tgi_lam=lam, tgi_kkpd=kkpd,
        has_iov=bool(iov), extreme_slots=draw.extreme_slots(
            slots=tuple(
                [*(("pk_cl", "pk_v1") if pk_applies else ()), *(f"anc_{t}" for t in re),
                 "tgi_kgrow", "tgi_kdrug", "tgi_lam", "tgi_kkpd", "tgi_ld0"]
            ),
            n_lesions=len(lesions),
            n_occasions=FLAG_OCCASIONS if iov else 0,
        ), draw=draw,
    )


# ----------------------------------------------------------------------------------------------- cohorts
#: PROPOSED default cohort sizes (scenario choice).
DEFAULT_COHORT_SIZES: dict[str, int] = {"train": 1000, "validation": 200, "test": 200}
#: Fixed cohort indices: they enter the SeedSequence spawn key, so cohorts can never share a stream.
COHORT_INDEX: dict[str, int] = {"train": 0, "validation": 1, "test": 2}
DEFAULT_MASTER_SEED = 20261112


@dataclass
class Cohort:
    name: str
    master_seed: int
    draws: list[PatientDraw]
    excluded: list[dict] = field(default_factory=list)

    @property
    def patient_ids(self) -> list[str]:
        return [d.patient_id for d in self.draws]


def build_cohort(
    name: str,
    size: int,
    master_seed: int = DEFAULT_MASTER_SEED,
    *,
    exclude_extreme: bool = False,
    validate_for: tuple[str, ...] = tuple(ANC_PARAMETER_SETS),
    lesions: tuple[str, ...] = DEFAULT_LESIONS,
    convention: CVConvention = "nonmem",
    circ0_scenario: float = 5.0,
) -> Cohort:
    """Build one cohort. Patients ``0..size-1`` are drawn; invalid (and, optionally, extreme) draws are excluded
    *explicitly* and recorded in ``Cohort.excluded``. They are never resampled or clipped."""
    if name not in COHORT_INDEX:
        raise ValueError(f"cohort must be one of {tuple(COHORT_INDEX)}")
    if size < 0:
        raise ValueError("size must be non-negative")
    cohort = Cohort(name, int(master_seed), [])
    for i in range(size):
        d = draw_patient(master_seed, name, COHORT_INDEX[name], i)
        reason = None
        try:
            for key in validate_for:
                individualize(d, key, lesions, convention, circ0_scenario=circ0_scenario)
        except InvalidDrawError as exc:
            reason = f"invalid: {exc}"
        flagged = d.extreme_slots(n_lesions=len(lesions))
        if reason is None and exclude_extreme and flagged:
            reason = "extreme: |z| > {:g} in {}".format(EXTREME_Z, ",".join(flagged))
        if reason is None:
            cohort.draws.append(d)
        else:
            cohort.excluded.append({"patient_id": d.patient_id, "reason": reason})
    return cohort


def build_cohorts(
    master_seed: int = DEFAULT_MASTER_SEED,
    sizes: dict[str, int] | None = None,
    **kwargs,
) -> dict[str, Cohort]:
    sizes = dict(DEFAULT_COHORT_SIZES if sizes is None else sizes)
    return {name: build_cohort(name, n, master_seed, **kwargs) for name, n in sizes.items()}
