"""OncoRL v2 pharmacometric simulator core (research only; not clinically validated).

Architecture A ("pharmacometric core"). One docetaxel dose record drives two published exposure models:

    dose (mg/m2) x BSA ─┬─► Ozawa 2007 three-compartment plasma PK ─► C(t), AUC ─► Friberg-type ANC model
                        └─► Krishnan 2021 K-PD amount (bolus) ─► lesion TGI with exp(-lambda t) resistance

Using one dose record for both branches is a PROPOSED integration assumption. The two exposure models
come from different publications and have never been validated jointly.

Time advances in fixed 6-hour intervals. Inside each interval:

* plasma PK is solved exactly (matrix exponential), with a breakpoint at the end of the infusion;
* the ANC model takes substeps of at most ``anc_substep_hours`` (integrating factor for Prol plus RK4);
* the tumour model uses its exact closed-form solution.

This module uses its own ``numpy.random.Generator`` (only for optional scan noise). It never touches
NumPy's global RNG, which the upstream AhnChemoEnv relies on.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from oncorl.pmx.anc import IDX_CIRC, IDX_PROL, FribergANC
from oncorl.pmx.parameters import (
    ANC_PARAMETER_SETS,
    DEFAULT_BSA_M2,
    DEFAULT_LESIONS,
    INFUSION_HOURS,
    KRISHNAN_2021,
    OZAWA_2007_PK,
)
from oncorl.pmx.pk import IDX_AUC, ThreeCompartmentPK
from oncorl.pmx.signals import SIGNAL_KEYS
from oncorl.pmx.tumor import KrishnanTGI

HOURS_PER_DAY = 24.0
_TOL = 1e-9


def avado_scan_times_hours(horizon_h: float) -> list[float]:
    """Scan times after baseline: every 9 weeks to week 36, then every 12 weeks (Krishnan 2021 Table 1)."""
    weeks = [9.0, 18.0, 27.0, 36.0]
    while weeks[-1] * 168.0 < horizon_h:
        weeks.append(weeks[-1] + 12.0)
    return [w * 168.0 for w in weeks]


@dataclass
class SimulatorConfig:
    """Scenario configuration. Defaults are documented integration choices, not published values."""

    anc_set: str = "hansson_2010"
    circ0: float | None = None  # overrides the set's baseline; required for "ozawa_2007"
    bsa_m2: float = float(DEFAULT_BSA_M2.value)
    lesions: tuple[str, ...] = DEFAULT_LESIONS
    infusion_hours: float = float(INFUSION_HOURS.value)
    interval_hours: float = 6.0
    anc_substep_hours: float = 1.0
    dex_input_each_dose: bool = True  # only affects Ozawa 2007 (PROPOSED multi-cycle extension)
    scan_noise: bool = False  # Krishnan log-scale residual error on scanned lesion diameters
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.anc_set not in ANC_PARAMETER_SETS:
            raise ValueError(f"anc_set must be one of {sorted(ANC_PARAMETER_SETS)}")
        if self.bsa_m2 <= 0:
            raise ValueError("bsa_m2 must be positive")
        if not 0 < self.infusion_hours <= self.interval_hours:
            raise ValueError("infusion_hours must be in (0, interval_hours]")
        if self.interval_hours <= 0 or self.anc_substep_hours <= 0:
            raise ValueError("interval_hours and anc_substep_hours must be positive")
        self.lesions = tuple(self.lesions)


@dataclass(frozen=True)
class DoseEvent:
    time_h: float
    dose_mg_m2: float
    amount_mg: float
    infusion_hours: float


@dataclass(frozen=True)
class ScanRecord:
    time_h: float
    sld_true_mm: float
    sld_observed_mm: float
    lesions_observed_mm: tuple[float, ...]


@dataclass(frozen=True)
class IntervalRecord:
    """Model state at the END of one 6-hour interval (plus within-interval summaries)."""

    time_h: float
    anc: float
    conc_mg_l: float
    conc_max_sampled_mg_l: float  # maximum over ANC-substep nodes; the true Cmax may fall between nodes
    cumulative_auc: float
    cumulative_dose_mg_m2: float
    sld_true_mm: float
    kpd_amount_mg: float
    prol_diagnostic: float  # marrow progenitors; diagnostic only, not an observation signal
    dose_started_mg_m2: float
    scan_taken: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _State:
    t: float = 0.0
    pk: np.ndarray = field(default_factory=lambda: np.zeros(5))
    anc: np.ndarray = field(default_factory=lambda: np.zeros(6))
    kpd: float = 0.0
    ld: np.ndarray = field(default_factory=lambda: np.zeros(1))
    infusion_rate: float = 0.0
    infusion_end: float | None = None
    first_dose_h: float | None = None
    last_dose_h: float | None = None
    cumulative_dose_mg_m2: float = 0.0
    cumulative_amount_mg: float = 0.0


class PharmacometricSimulator:
    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()
        self.pk = ThreeCompartmentPK(OZAWA_2007_PK)
        self.anc_model = FribergANC(ANC_PARAMETER_SETS[self.config.anc_set], circ0=self.config.circ0)
        self.tgi = KrishnanTGI(self.config.lesions, KRISHNAN_2021)
        self.reset(seed=self.config.seed)

    # ------------------------------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None) -> dict[str, float]:
        self._rng = np.random.default_rng(seed)
        s = _State()
        s.pk = self.pk.initial_state()
        s.anc = self.anc_model.steady_state()
        s.ld = self.tgi.initial_lesions()
        self._s = s
        self.doses: list[DoseEvent] = []
        self.scans: list[ScanRecord] = []
        self._scan_times = avado_scan_times_hours(10 * 365 * 24.0)
        self._next_scan = 0
        self._take_scan()
        return self.signals()

    # ------------------------------------------------------------------------------------------ props
    @property
    def time_h(self) -> float:
        return self._s.t

    @property
    def time_days(self) -> float:
        return self._s.t / HOURS_PER_DAY

    @property
    def anc(self) -> float:
        return float(self._s.anc[IDX_CIRC])

    @property
    def concentration(self) -> float:
        return self.pk.concentration(self._s.pk)

    @property
    def sld_true(self) -> float:
        return float(np.sum(self._s.ld))

    @property
    def infusion_active(self) -> bool:
        return self._s.infusion_end is not None and self._s.infusion_end > self._s.t + _TOL

    def internal_state(self) -> dict[str, Any]:
        """Full model state for diagnostics/analysis only (never a policy input)."""
        s = self._s
        return {
            "time_h": s.t,
            "pk": s.pk.copy(),
            "anc_compartments": s.anc.copy(),
            "kpd_amount_mg": s.kpd,
            "lesion_diameters_mm": s.ld.copy(),
            "first_dose_h": s.first_dose_h,
            "last_dose_h": s.last_dose_h,
            "cumulative_amount_mg": s.cumulative_amount_mg,
        }

    # ------------------------------------------------------------------------------------------ dosing
    def administer(self, dose_mg_m2: float) -> DoseEvent:
        """Start a docetaxel dose at the current time: a zero-order infusion into the plasma PK, and a bolus
        of the same amount into the Krishnan K-PD compartment. Both come from the same dose record."""
        if not np.isfinite(dose_mg_m2) or dose_mg_m2 <= 0:
            raise ValueError("dose_mg_m2 must be a positive finite number")
        if self.infusion_active:
            raise RuntimeError("an infusion is already running")
        s = self._s
        amount = float(dose_mg_m2) * self.config.bsa_m2
        ev = DoseEvent(s.t, float(dose_mg_m2), amount, self.config.infusion_hours)
        s.infusion_rate = amount / self.config.infusion_hours
        s.infusion_end = s.t + self.config.infusion_hours
        s.kpd += amount
        if self.anc_model.has_dex and (self.config.dex_input_each_dose or s.first_dose_h is None):
            s.anc = self.anc_model.add_dex_input(s.anc)
        if s.first_dose_h is None:
            s.first_dose_h = s.t
        s.last_dose_h = s.t
        s.cumulative_dose_mg_m2 += float(dose_mg_m2)
        s.cumulative_amount_mg += amount
        self.doses.append(ev)
        return ev

    # ------------------------------------------------------------------------------------------ dynamics
    def advance(self) -> IntervalRecord:
        """Advance one interval (default 6 h)."""
        s = self._s
        t0 = s.t
        t1 = t0 + self.config.interval_hours
        dose_started = sum(d.dose_mg_m2 for d in self.doses if abs(d.time_h - t0) < _TOL)
        edges = [t0]
        if s.infusion_end is not None and t0 + _TOL < s.infusion_end < t1 - _TOL:
            edges.append(s.infusion_end)
        edges.append(t1)
        c_max = self.pk.concentration(s.pk)
        for a, b in zip(edges[:-1], edges[1:]):
            rate = s.infusion_rate if (s.infusion_end is not None and a < s.infusion_end - _TOL) else 0.0
            n_sub = max(1, math.ceil((b - a) / self.config.anc_substep_hours - _TOL))
            h = (b - a) / n_sub
            for _ in range(n_sub):
                x_half = self.pk.propagate(s.pk, 0.5 * h, rate)
                x_full = self.pk.propagate(s.pk, h, rate)
                s.anc = self.anc_model.step(s.anc, h, x_half[IDX_AUC] - s.pk[IDX_AUC], x_full[IDX_AUC] - s.pk[IDX_AUC])
                s.pk = x_full
                c_max = max(c_max, self.pk.concentration(s.pk))
            tau0 = None if s.first_dose_h is None else a - s.first_dose_h
            s.kpd, s.ld = self.tgi.step_exact(s.kpd, s.ld, b - a, tau0)
        s.t = t1
        if s.infusion_end is not None and s.infusion_end <= s.t + _TOL:
            s.infusion_rate, s.infusion_end = 0.0, None
        scan_taken = False
        while self._next_scan < len(self._scan_times) and self._scan_times[self._next_scan] <= s.t + _TOL:
            self._take_scan()
            self._next_scan += 1
            scan_taken = True
        return IntervalRecord(
            time_h=s.t,
            anc=self.anc,
            conc_mg_l=self.concentration,
            conc_max_sampled_mg_l=c_max,
            cumulative_auc=float(s.pk[IDX_AUC]),
            cumulative_dose_mg_m2=s.cumulative_dose_mg_m2,
            sld_true_mm=self.sld_true,
            kpd_amount_mg=s.kpd,
            prol_diagnostic=float(s.anc[IDX_PROL]),
            dose_started_mg_m2=dose_started,
            scan_taken=scan_taken,
        )

    def _take_scan(self) -> None:
        ld = self._s.ld
        if self.config.scan_noise:
            sd = float(KRISHNAN_2021.residual_log_sd.value)
            obs = ld * np.exp(self._rng.normal(0.0, sd, size=ld.shape))
        else:
            obs = ld.copy()
        self.scans.append(ScanRecord(self._s.t, float(np.sum(ld)), float(np.sum(obs)), tuple(float(v) for v in obs)))

    # ------------------------------------------------------------------------------------------ signals
    def signals(self) -> dict[str, float]:
        """The 11 candidate signals (see ``oncorl.pmx.signals.SIGNAL_SPEC``). Unavailable signals are NaN."""
        s = self._s
        nan = float("nan")
        last = self.scans[-1]
        if len(self.scans) >= 2:
            prev = self.scans[-2]
            dtdt = (last.sld_observed_mm - prev.sld_observed_mm) / ((last.time_h - prev.time_h) / HOURS_PER_DAY)
        else:
            dtdt = nan
        out = {
            "T": last.sld_observed_mm,
            "dT_dt": dtdt,
            "I": nan,
            "R": nan if s.first_dose_h is None else math.exp(-self.tgi.lam * (s.t - s.first_dose_h)),
            "days_since_scan": (s.t - last.time_h) / HOURS_PER_DAY,
            "ANC": self.anc,
            "N": nan,
            "B": self.concentration,
            "cumulative_dose": s.cumulative_dose_mg_m2,
            "cumulative_auc": float(s.pk[IDX_AUC]),
            "days_since_dose": nan if s.last_dose_h is None else (s.t - s.last_dose_h) / HOURS_PER_DAY,
        }
        assert tuple(out) == SIGNAL_KEYS
        return out
