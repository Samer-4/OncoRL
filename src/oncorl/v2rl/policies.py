"""Policies for the v2 dosing environment: learned agents and reference baselines.

Every policy sees only what a deployed actor would see: the measured labs and scans and its own dosing history.
No policy reads hidden patient parameters, true ANC or true SLD.

``act(env)`` returns ``(oncology_dose, ceiling_or_None, diagnostics)`` in mg/m². A single-dose policy returns
``ceiling=None``.

**Measured-only interface (Phase 2 Batch 4).** Rule policies derive from :class:`ObservedPolicy` and decide in
``act_observed(view)`` from an immutable :class:`~oncorl.v2rl.observation.MeasuredView`. That view holds only
measured and observed records dated on or before the visit, and no reference to the environment, so the boundary
is enforced, not just a naming convention. The historical entry point ``act(env)`` is kept as a compatibility
adapter: it builds the view at the decision and calls ``act_observed``, so every caller and every decision is
unchanged. :class:`AgentPolicy` and :class:`AblatedAgentPolicy` are deliberately unchanged. They lie on the
historical training and evaluation path, and they read only ``env.observation()``.
"""

from __future__ import annotations

import numpy as np

from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.observation import MeasuredView

LEVELS = (100.0, 75.0, 55.0)


class Policy:
    name = "policy"
    status = ""

    def reset(self) -> None:  # per-episode state
        pass

    def act(self, env: DosingEnv) -> tuple[float, float | None, dict]:
        raise NotImplementedError


class ObservedPolicy(Policy):
    """A policy that decides from a :class:`MeasuredView` only. Subclasses implement :meth:`act_observed`.

    ``act(env)`` is the compatibility adapter for every existing caller (``run_episode``, the evaluators, the study
    scripts). It snapshots the measured records at the decision and never passes the environment on.
    """

    def act(self, env: DosingEnv) -> tuple[float, float | None, dict]:
        return self.act_observed(MeasuredView.from_env(env))

    def act_observed(self, view: MeasuredView) -> tuple[float, float | None, dict]:
        raise NotImplementedError


class FixedDose(ObservedPolicy):
    status = "reference"

    def __init__(self, dose: float):
        self.dose = float(dose)
        self.name = "no_treatment" if dose == 0 else f"fixed_{dose:g}"

    def act_observed(self, view):
        return self.dose, None, {}


class _CourseRule(ObservedPolicy):
    """Dose-level rules evaluated once per completed course, from measured ANC draws since the last dose."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.level, self.stopped, self.evaluated_for = 0, False, 0

    def _trigger(self, measured: list[float]) -> int:  # -1 down, +1 up, 0 stay
        raise NotImplementedError

    def act_observed(self, view):
        n = view.n_doses
        if n > 0 and self.evaluated_for < n:
            change = self._trigger(list(view.course_measured))
            self.evaluated_for = n
            if change < 0:
                if self.level == len(LEVELS) - 1 and self.stop_below_floor:
                    self.stopped = True
                self.level = min(self.level + 1, len(LEVELS) - 1)
            elif change > 0:
                self.level = max(self.level - 1, 0)
        return (0.0 if self.stopped else LEVELS[self.level]), None, {}

    stop_below_floor = False


class LabelReductionObserved(_CourseRule):
    """PROPOSED two-draw rule, *inspired by* the label §2.7 neutrophil trigger ("neutrophils <500 cells/mm3 for more
    than 1 week" → 100 → 75 → 55 or discontinue). It is NOT the label's exact rule. The label's duration criterion
    cannot be observed with weekly counts, so ≥ 2 measured draws < 0.5 in a course are used as a proxy. Febrile
    neutropenia and the skin triggers are not modelled."""

    name, status, stop_below_floor = "two_draw_reduction", "proposed (label-inspired)", True

    def _trigger(self, measured):
        return -1 if sum(v < 0.5 for v in measured) >= 2 else 0


class NadirGuidedObserved(_CourseRule):
    """PROPOSED: any measured draw < 0.5 in a course → reduce one level (floor 55, no re-escalation)."""

    name, status = "nadir_guided", "proposed"

    def _trigger(self, measured):
        return -1 if any(v < 0.5 for v in measured) else 0


class AgentPolicy(Policy):
    """Deterministic (noise-free) learned policy."""

    status = "learned"

    def __init__(self, learner, name: str):
        self.learner, self.name = learner, name

    def act(self, env):
        a = self.learner.act(env.observation(self.learner.layout.name), explore=False)
        doses = self.learner.to_dose(a)
        if len(doses) == 1:
            return float(doses[0]), None, {"a_norm": a.tolist()}
        return float(doses[0]), float(doses[1]), {"a_norm": a.tolist()}


def baseline_policies() -> list[Policy]:
    return [FixedDose(0.0), FixedDose(55.0), FixedDose(75.0), FixedDose(100.0), LabelReductionObserved(),
            NadirGuidedObserved()]


# ------------------------------------------------------------------------------------------- tuned families
class TimeTaper(ObservedPolicy):
    """Time-only (open-loop) schedule: dose(t) = start · ratio^(t / 21 d), clipped to [0, 100]. It uses no patient
    measurement. Mandatory holds still apply, because the environment enforces them."""

    status = "reference (tuned)"

    def __init__(self, start: float, ratio: float):
        self.start, self.ratio = float(start), float(ratio)
        self.name = f"taper_{start:g}_{ratio:g}"

    def act_observed(self, view):
        return float(min(100.0, max(0.0, self.start * self.ratio ** (view.t / view.protocol.cycle_days)))), None, {}


class ANCTitrate(ObservedPolicy):
    """ANC-guided titration (PROPOSED family): start at ``start``. After each course: any measured draw < 0.5 → down
    by ``down``; all measured draws ≥ 1.0 → up by ``up``; the dose stays in [floor, 100]."""

    status = "reference (tuned)"

    def __init__(self, start: float, down: float, up: float, floor: float = 25.0):
        self.start, self.down, self.up, self.floor = float(start), float(down), float(up), float(floor)
        self.name = f"titrate_{start:g}_d{down:g}_u{up:g}"
        self.reset()

    def reset(self):
        self.dose, self.evaluated_for = self.start, 0

    def act_observed(self, view):
        n = view.n_doses
        if n > 0 and self.evaluated_for < n:
            meas = list(view.course_measured)
            if any(v < 0.5 for v in meas):
                self.dose = max(self.floor, self.dose - self.down)
            elif meas and all(v >= 1.0 for v in meas):
                self.dose = min(100.0, self.dose + self.up)
            self.evaluated_for = n
        return self.dose, None, {}


class ScheduleByDay(ObservedPolicy):
    """Open-loop projection of a policy: the dose requested on a visit day is the mean dose that the source policy
    requested on that visit day (before mandatory holds, which the environment re-applies), over a reference set of
    training patients (nearest recorded day if unseen)."""

    status = "diagnostic"

    def __init__(self, name: str, days, doses):
        self.name = name
        self.days = np.asarray(days, float)
        self.doses = np.asarray(doses, float)

    def act_observed(self, view):
        return float(self.doses[int(np.argmin(np.abs(self.days - view.t)))]), None, {}


class AblatedAgentPolicy(AgentPolicy):
    """Evaluation-time patient-history ablation: selected observation features are replaced by fixed values (their
    mean over the run's own training replay data) before the actor sees them. Time and own-dose-history features are
    kept, so the policy can still front-load in time, but it cannot react to this patient's measurements."""

    status = "diagnostic"

    def __init__(self, learner, name: str, replace: dict[int, float]):
        super().__init__(learner, name)
        self.idx = np.array(sorted(replace), dtype=int)
        self.vals = np.array([replace[i] for i in self.idx], dtype=np.float32)

    def act(self, env):
        o = env.observation(self.learner.layout.name)
        o[self.idx] = self.vals
        a = self.learner.act(o, explore=False)
        doses = self.learner.to_dose(a)
        if len(doses) == 1:
            return float(doses[0]), None, {}
        return float(doses[0]), float(doses[1]), {}


def make_policy(spec: dict) -> Policy:
    """Build a policy from a plain (picklable) spec dict, as used by the study scripts."""
    k = spec["kind"]
    if k == "fixed":
        return FixedDose(spec["dose"])
    if k == "taper":
        return TimeTaper(spec["start"], spec["ratio"])
    if k == "titrate":
        return ANCTitrate(spec["start"], spec["down"], spec["up"], spec.get("floor", 25.0))
    if k == "two_draw_reduction":
        return LabelReductionObserved()
    if k == "nadir_guided":
        return NadirGuidedObserved()
    if k == "schedule":
        return ScheduleByDay(spec["name"], spec["days"], spec["doses"])
    raise ValueError(f"unknown policy kind {k!r}")
