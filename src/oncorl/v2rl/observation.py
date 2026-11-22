"""Measured-only view of an episode at a dosing decision (research only; simulated patients).

A :class:`MeasuredView` is an immutable snapshot of what the simulated clinic knows at a visit:

* measured ANC values with their draw days (a missing interim draw is recorded as missing);
* observed tumour measurements (sum of lesion diameters, possibly noisy or missing) with their scan days;
* the clinic's own dosing record: administered doses with their days, and hold counts;
* the visit day and the treatment protocol's constants (cycle length, hold interval, dose range, ANC hold threshold,
  interim lab days, severe-neutropenia threshold);
* the measured-only features and observation vectors that the environment derives from these records.

It is built by :meth:`MeasuredView.from_env` at the moment of a decision. That method is the single trusted place
that reads the environment, and only the records listed above. The view keeps no reference to the environment, the
simulator, the patient draw or the noise realization; the tests check this by walking the object graph.

**Never exposed:** the simulator and its pharmacokinetic and pharmacodynamic states, true ANC and true tumour size,
latent tumour states, patient parameters, the patient identifier, the ANC model identity, the observation-noise
realization (it holds future measurement noise), reward components, outcomes, and anything dated after the visit.

Everything in a view is read-only: frozen dataclasses with slots, tuples, read-only mappings over private copies,
and arrays copied and flagged non-writeable. Nothing done to a view can change the environment, and nothing the
environment does later changes an existing view.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from oncorl.v2rl.env import obs_layout


class ViewError(RuntimeError):
    """A requested measured quantity is not available in this view."""


@dataclass(frozen=True, slots=True)
class MeasuredLab:
    """One laboratory draw: ``value`` is the MEASURED ANC (x10^9/L), or None if the interim draw is missing."""

    day: float
    value: float | None
    interim: bool


@dataclass(frozen=True, slots=True)
class ObservedScan:
    """One scheduled scan: ``sld`` is the OBSERVED sum of lesion diameters (mm), or None if the scan is missing."""

    day: float
    sld: float | None


@dataclass(frozen=True, slots=True)
class CourseRecord:
    """The draws since a dose (``start_day``), with the measured pre-dose count of that dosing day."""

    start_day: float | None
    predose_anc: float | None
    draws: tuple[MeasuredLab, ...]

    @property
    def measured(self) -> tuple[float, ...]:
        """Measured values of the course's non-missing draws, in draw order."""
        return tuple(d.value for d in self.draws if d.value is not None)

    @property
    def measured_draws(self) -> tuple[MeasuredLab, ...]:
        return tuple(d for d in self.draws if d.value is not None)


@dataclass(frozen=True, slots=True)
class Protocol:
    """Treatment-protocol constants known to the clinic (no model parameters)."""

    cycle_days: float
    hold_days: float
    horizon_days: float
    evaluation_day: float
    max_dose: float
    min_administered_dose: float
    anc_hold_threshold: float
    lab_days_after_visit: tuple[float, ...]
    severe_anc: float


def _readonly_mapping(d: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType({str(k): float(v) for k, v in d.items()})


def _course(c) -> CourseRecord | None:
    if c is None:
        return None
    return CourseRecord(None if c.start_day is None else float(c.start_day),
                        None if c.predose_anc is None else float(c.predose_anc),
                        tuple(MeasuredLab(float(d.day), None if d.value is None else float(d.value), bool(d.interim))
                              for d in c.draws))


@dataclass(frozen=True, slots=True)
class MeasuredView:
    """What the clinic knows at the current visit. Build with :meth:`from_env`; never holds the environment."""

    t: float
    protocol: Protocol
    doses: tuple[tuple[float, float], ...]
    n_forced_holds: int
    n_requested_holds: int
    last_was_hold: bool
    labs: tuple[MeasuredLab, ...]
    course: CourseRecord
    previous_course: CourseRecord | None
    scans: tuple[ObservedScan, ...]
    baseline_sld_observed: float
    baseline_anc_measured: float
    _features: Mapping[str, float] | None
    _history: Mapping[str, float] | None
    _feature_error: str | None
    _history_error: str | None

    # ------------------------------------------------------------------------------------------------ build
    @classmethod
    def from_env(cls, env) -> MeasuredView:
        """Snapshot the measured records of ``env`` at its current visit (the only place that reads the env)."""
        if getattr(env, "sim", None) is None:
            raise ViewError("the environment has no active episode")
        s, r = env.spec, env.reward_spec
        t = float(env.t)
        features = history = None
        f_err = h_err = None
        try:  # measured-only features, computed by the environment itself; errors keep no frame (no env reference)
            features = _readonly_mapping(env.features())
        except Exception as exc:  # pragma: no cover - not reachable with positive measured values
            f_err = f"{type(exc).__name__}: {exc}"
        try:
            history = _readonly_mapping(env.history_features())
        except Exception as exc:  # pragma: no cover
            h_err = f"{type(exc).__name__}: {exc}"
        return cls(
            t=t,
            protocol=Protocol(float(s.cycle_days), float(s.hold_days), float(s.horizon_days), float(s.evaluation_day),
                              float(s.max_dose), float(s.min_administered_dose), float(s.anc_hold_threshold),
                              tuple(float(x) for x in s.lab_days_after_visit), float(r.severe_anc)),
            doses=tuple((float(d), float(x)) for d, x in env.doses),
            n_forced_holds=int(env.forced_holds), n_requested_holds=int(env.requested_holds),
            last_was_hold=bool(env.last_was_hold),
            labs=tuple(MeasuredLab(float(d.day), None if d.value is None else float(d.value), bool(d.interim))
                       for d in env.labs if d.day <= t + 1e-9),
            course=_course(env.course), previous_course=_course(env.prev_course),
            scans=tuple(ObservedScan(float(d), None if o is None else float(o))
                        for d, _true, o in env.scans if d <= t + 1e-9),
            baseline_sld_observed=float(env.t0_obs), baseline_anc_measured=float(env.anc0_obs),
            _features=features, _history=history, _feature_error=f_err, _history_error=h_err)

    # ------------------------------------------------------------------------------------------------ records
    @property
    def n_doses(self) -> int:
        return len(self.doses)

    @property
    def course_measured(self) -> tuple[float, ...]:
        """Measured ANC values of the current course (since the last dose), in draw order."""
        return self.course.measured

    @property
    def visit_anc(self) -> float | None:
        """The measured pre-dose ANC drawn at this visit (None if the current lab is not on the visit day)."""
        last = self.course.draws[-1] if self.course.draws else None
        return last.value if last is not None and last.day == self.t and not last.interim else None

    @property
    def observed_scans(self) -> tuple[ObservedScan, ...]:
        """Scans with an observed value (missing scans left out)."""
        return tuple(s for s in self.scans if s.sld is not None)

    # ------------------------------------------------------------------------------------------------ features
    @property
    def features(self) -> Mapping[str, float]:
        """The environment's measured-only base features at this visit (read-only)."""
        if self._features is None:
            raise ViewError(f"base features unavailable: {self._feature_error}")
        return self._features

    @property
    def history_features(self) -> Mapping[str, float]:
        """The history_v1 features at this visit (read-only)."""
        if self._history is None:
            raise ViewError(f"history features unavailable: {self._history_error}")
        return self._history

    def observation(self, layout: str = "base") -> np.ndarray:
        """The observation vector of ``layout`` (a fresh, read-only float32 array, identical to
        ``DosingEnv.observation(layout)`` at this visit)."""
        lay = obs_layout(layout)
        f = dict(self.features)
        if lay.name != "base":
            f.update(self.history_features)
        obs = np.array([f[k] for k in lay.features], dtype=np.float32)
        if not np.isfinite(obs).all():
            bad = [k for k in lay.features if not np.isfinite(f[k])]
            raise FloatingPointError(f"non-finite observation features: {bad}")
        obs.setflags(write=False)
        return obs
