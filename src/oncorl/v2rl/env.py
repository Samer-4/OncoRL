"""Visit-based continuous-dose environment wrapping the OncoRL v2 pharmacometric simulator.

The simulator (``oncorl.pmx.PharmacometricSimulator``) is used through its public API only. No pharmacometric
equation is re-implemented or modified here.

Decision process (see ``docs/v2_rl_architecture.md``):

* **Visits and holds.** One decision per clinic visit. A dose starts a 21-day course, so the next visit is 21 days
  later. A hold re-checks after 7 days.
* **Action.** A requested dose in [0, max_dose] mg/m². For MATD3 the request is min(oncology proposal, toxicity
  ceiling), computed here so that the executed dose provably equals the hard-min.
* **Mandatory ANC hold.** If the *measured* pre-dose ANC is below 1.5 ×10⁹/L, the dose is replaced by a hold
  (label). A request below ``min_administered_dose`` is also a hold. Zero dose and skipped treatment are therefore
  the same event, with the same 7-day revisit.
* **Fixed-day outcome.** The last decision happens strictly before ``horizon_days``. The transition that crosses it
  continues without treatment to ``evaluation_day`` (189 d), so every episode is scored on the same day and
  nothing can end early. Progression is recorded as an outcome, never as a termination.
* **Reward components** per transition, from TRUE simulator quantities (privileged; never observed by actors):
  * tumour = −(log SLD(t_{k+1}) − log SLD(t_k)), which telescopes to −log(SLD(189)/SLD(0));
  * cost = days with ANC < 0.5 in (t_k, t_{k+1}], at 6-hour resolution, divided by ``cost_unit_days``.

  The scalar reward tumour − λ·cost is formed by the learner, so λ can change without stale replay data.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from oncorl.pmx import PharmacometricSimulator, SimulatorConfig
from oncorl.pmx import population as pop
from oncorl.v2rl.config import ANC_SETS, EnvSpec, RewardSpec
from oncorl.v2rl.noise import NoiseRealization

DT_DAYS = 0.25  # simulator interval (6 h)
CONFIG_INDEX = {k: i for i, k in enumerate(ANC_SETS)}

# ------------------------------------------------------------------------------------------- features
SHARED_FEATURES = ("time_frac", "n_doses_frac", "cum_dose_frac", "last_dose_frac", "days_since_dose_frac",
                   "has_dosed", "last_was_hold")
ONCOLOGY_FEATURES = ("onc_log_T_rel", "onc_log_T_trend", "onc_has_trend", "onc_log_T_nadir_rel",
                     "onc_days_since_scan_frac", "onc_n_scans_frac", "onc_last_scan_missing", "onc_log_T0")
TOXICITY_FEATURES = ("tox_anc_visit", "tox_log_anc_rel", "tox_below_hold", "tox_min_anc_course",
                     "tox_n_below_severe_course", "tox_n_below_1_course", "tox_missing_frac_course",
                     "tox_prev_course_min", "tox_has_prev_course", "tox_anc_trend", "tox_n_courses_severe",
                     "tox_log_anc0")
JOINT_FEATURES = SHARED_FEATURES + ONCOLOGY_FEATURES + TOXICITY_FEATURES
ONCOLOGY_INDEX = np.array([JOINT_FEATURES.index(f) for f in SHARED_FEATURES + ONCOLOGY_FEATURES])
TOXICITY_INDEX = np.array([JOINT_FEATURES.index(f) for f in SHARED_FEATURES + TOXICITY_FEATURES])
JOINT_DIM = len(JOINT_FEATURES)

# ------------------------------------------------------------------------------- history_v1 (appended features)
# Treatment-response history built ONLY from measured labs, observed scans and the clinic's own dosing record, all
# dated on or before the current visit (see docs/v2_rl_history_study_report.md). An unavailable value is 0.0. Each
# feature's availability is already encoded by an existing base feature, so no new mask input is added:
#   hist_prev_dose_frac, hist_last_delay_frac   available iff n_doses >= 2   (n_doses_frac >= 2/8)
#   toxh_*_last                                 available iff has_dosed (and the course has a measured draw)
#   toxh_depth_prev                             available iff tox_has_prev_course
#   onch_dose_between_scans                     available iff onc_has_trend (>= 2 observed scans)
HISTORY_SHARED_FEATURES = ("hist_prev_dose_frac", "hist_last_delay_frac")
HISTORY_TOXICITY_FEATURES = ("toxh_depth_last", "toxh_depth_prev", "toxh_nadir_day_last", "toxh_recovery_per_week")
HISTORY_ONCOLOGY_FEATURES = ("onch_dose_between_scans",)
HISTORY_FEATURES = HISTORY_SHARED_FEATURES + HISTORY_TOXICITY_FEATURES + HISTORY_ONCOLOGY_FEATURES


@dataclass(frozen=True)
class ObsLayout:
    """Which features make up the joint vector (TD3 actor, all critics) and which each MATD3 actor sees."""

    name: str
    features: tuple[str, ...]
    oncology_features: tuple[str, ...]
    toxicity_features: tuple[str, ...]

    @property
    def dim(self) -> int:
        return len(self.features)

    @property
    def oncology_index(self) -> np.ndarray:
        return np.array([self.features.index(f) for f in self.oncology_features])

    @property
    def toxicity_index(self) -> np.ndarray:
        return np.array([self.features.index(f) for f in self.toxicity_features])


OBS_LAYOUTS: dict[str, ObsLayout] = {
    "base": ObsLayout("base", JOINT_FEATURES, SHARED_FEATURES + ONCOLOGY_FEATURES, SHARED_FEATURES + TOXICITY_FEATURES),
    "history_v1": ObsLayout(
        "history_v1", JOINT_FEATURES + HISTORY_FEATURES,
        SHARED_FEATURES + ONCOLOGY_FEATURES + HISTORY_SHARED_FEATURES + HISTORY_ONCOLOGY_FEATURES,
        SHARED_FEATURES + TOXICITY_FEATURES + HISTORY_SHARED_FEATURES + HISTORY_TOXICITY_FEATURES),
}


def obs_layout(name: str) -> ObsLayout:
    if name not in OBS_LAYOUTS:
        raise ValueError(f"unknown observation layout {name!r}; choose from {sorted(OBS_LAYOUTS)}")
    return OBS_LAYOUTS[name]


@dataclass
class LabDraw:
    day: float
    value: float | None  # None = missing
    interim: bool


@dataclass
class _Course:
    start_day: float | None = None
    draws: list[LabDraw] = field(default_factory=list)
    predose_anc: float | None = None  # measured pre-dose count on the dosing day that started this course

    def measured(self) -> list[float]:
        return [d.value for d in self.draws if d.value is not None]

    def measured_draws(self) -> list[LabDraw]:
        return [d for d in self.draws if d.value is not None]


class DosingEnv:
    """One synthetic patient × one ANC configuration per episode."""

    def __init__(self, spec: EnvSpec | None = None, reward: RewardSpec | None = None, layout: str = "base"):
        self.spec = spec or EnvSpec()
        self.reward_spec = reward or RewardSpec()
        self.layout = obs_layout(layout)  # layout of the vectors returned by reset/step/observation()
        self.sim: PharmacometricSimulator | None = None
        self.done = True

    # --------------------------------------------------------------------------------------- episode
    def reset(self, draw: pop.PatientDraw, anc_set: str, noise: NoiseRealization) -> tuple[np.ndarray, dict]:
        if anc_set not in self.spec.anc_sets:
            raise ValueError(f"anc_set {anc_set!r} not enabled in EnvSpec.anc_sets")
        p = pop.individualize(draw, anc_set, circ0_scenario=self.spec.ozawa_circ0)
        if self.spec.resistance_scale != 1.0:  # sensitivity analysis only; published default is 1.0
            p = dataclasses.replace(p, tgi_lam=p.tgi_lam * self.spec.resistance_scale)
        self.sim = PharmacometricSimulator(SimulatorConfig(anc_set=anc_set, scan_noise=False), patient=p)
        self.patient_id, self.anc_set, self.noise = draw.patient_id, anc_set, noise
        self.done = False
        self.t = 0.0
        self.sld0_true = self.sim.sld_true
        self.anc0_true = self.sim.anc
        self.anc_true_series: list[float] = []  # 6-hourly ANC after t=0 (outcomes only)
        self.doses: list[tuple[float, float]] = []
        self.forced_holds = 0
        self.requested_holds = 0
        self.last_was_hold = False
        # scans: (day, true SLD, observed SLD or None)
        self.scans: list[tuple[float, float, float | None]] = []
        self._register_new_scans()
        if self.scans[0][2] is None:
            raise RuntimeError("baseline scan must be observed")
        self.t0_obs = float(self.scans[0][2])
        self.labs: list[LabDraw] = []
        self.course = _Course()
        self.prev_course: _Course | None = None
        self.courses_with_severe = 0
        visit = self._lab(interim=False)
        self.anc0_obs = float(visit.value)
        return self.observation(), {"patient_id": draw.patient_id, "anc_set": anc_set}

    def _register_new_scans(self) -> None:
        for k in range(len(self.scans), len(self.sim.scans)):
            rec = self.sim.scans[k]
            obs = self.noise.scan(np.array(rec.lesions_observed_mm), k)  # scan_noise=False -> lesions are true
            self.scans.append((rec.time_h / 24.0, rec.sld_true_mm, obs))

    def _lab(self, interim: bool) -> LabDraw:
        v = self.noise.anc(self.sim.anc, self.t, interim=interim)
        d = LabDraw(self.t, v, interim)
        self.labs.append(d)
        self.course.draws.append(d)
        return d

    def _advance_to(self, day: float, lab_days: tuple[float, ...]) -> tuple[float, float]:
        """Advance continuously to ``day``. Returns (log SLD change, days with ANC < severe)."""
        y0 = math.log(self.sim.sld_true / self.sld0_true)
        severe = 0
        lab_set = {round(d * 4) for d in lab_days}
        while self.sim.time_days < day - 1e-9:
            r = self.sim.advance()
            self.t = self.sim.time_days
            self.anc_true_series.append(r.anc)
            severe += r.anc < self.reward_spec.severe_anc
            if round(self.t * 4) in lab_set:
                self._lab(interim=True)
            if r.scan_taken:
                self._register_new_scans()
        y1 = math.log(self.sim.sld_true / self.sld0_true)
        return y1 - y0, severe * DT_DAYS

    def step(self, oncology_dose: float, ceiling: float | None = None) -> tuple[np.ndarray, dict, bool, dict]:
        """Execute one visit. Returns (next joint observation, reward components, done, info)."""
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        s = self.spec
        for name, v in (("oncology_dose", oncology_dose), ("ceiling", ceiling)):
            if v is not None and not (np.isfinite(v) and -1e-6 <= v <= s.max_dose + 1e-6):
                raise ValueError(f"{name}={v} outside [0, {s.max_dose}]")
        proposal = float(np.clip(oncology_dose, 0.0, s.max_dose))
        cap = None if ceiling is None else float(np.clip(ceiling, 0.0, s.max_dose))
        request = proposal if cap is None else min(proposal, cap)  # hard-min combiner (execution)
        visit_lab = self.course.draws[-1]
        assert visit_lab.day == self.t and not visit_lab.interim and visit_lab.value is not None
        anc_measured = visit_lab.value
        anc_true_visit = self.sim.anc
        if anc_measured < s.anc_hold_threshold:
            dose, reason = 0.0, "anc_below_threshold"
        elif request < s.min_administered_dose:
            dose, reason = 0.0, "below_min_dose"
        else:
            dose, reason = request, None
        visit_day = self.t
        if dose > 0:
            self.sim.administer(dose)
            self.doses.append((visit_day, dose))
            if self.course.start_day is not None:
                self._close_course()
            self.course = _Course(start_day=visit_day, predose_anc=anc_measured)
            wait = s.cycle_days
            interim = tuple(visit_day + d for d in s.lab_days_after_visit if d < wait)
        else:
            if reason == "anc_below_threshold":
                self.forced_holds += 1
            else:
                self.requested_holds += 1
            wait = s.hold_days
            interim = ()
        self.last_was_hold = dose == 0.0
        final = visit_day + wait >= s.horizon_days - 1e-9
        end = s.evaluation_day if final else visit_day + wait
        dy, severe_days = self._advance_to(end, interim)
        if not final:
            self._lab(interim=False)  # mandatory pre-dose count at the next visit
        self.done = final
        dt = end - visit_day
        comps = {
            "tumour": -dy * self.reward_spec.tumour_scale,
            "cost": severe_days / self.reward_spec.cost_unit_days,
            "discount": self.reward_spec.gamma_per_cycle ** (dt / s.cycle_days),
        }
        info = {
            "visit_day": visit_day, "dt_days": dt, "oncology_proposal": proposal, "ceiling": cap,
            "request": request, "dose": dose, "held": dose == 0.0, "hold_reason": reason,
            "ceiling_binding": cap is not None and cap < proposal, "anc_visit_measured": anc_measured,
            "anc_visit_true": anc_true_visit, "severe_days": severe_days,
        }
        return self.observation(), comps, final, info

    def _close_course(self) -> None:
        if any(v < self.reward_spec.severe_anc for v in self.course.measured()):
            self.courses_with_severe += 1
        self.prev_course = self.course

    # --------------------------------------------------------------------------------------- observation
    def features(self) -> dict[str, float]:
        s = self.spec
        f: dict[str, float] = {}
        n = len(self.doses)
        f["time_frac"] = self.t / s.horizon_days
        f["n_doses_frac"] = n / 8.0
        f["cum_dose_frac"] = sum(d for _, d in self.doses) / (8.0 * s.max_dose)
        f["last_dose_frac"] = self.doses[-1][1] / s.max_dose if n else 0.0
        f["days_since_dose_frac"] = (self.t - self.doses[-1][0]) / s.cycle_days if n else 0.0
        f["has_dosed"] = float(n > 0)
        f["last_was_hold"] = float(self.last_was_hold)
        # oncology: observed (possibly noisy, possibly missing) scans only, up to the current time
        seen = [(d, o) for d, _, o in self.scans if d <= self.t + 1e-9]
        obs = [(d, o) for d, o in seen if o is not None]
        last_d, last_o = obs[-1]
        f["onc_log_T_rel"] = math.log(last_o / self.t0_obs)
        if len(obs) >= 2:
            f["onc_log_T_trend"], f["onc_has_trend"] = math.log(last_o / obs[-2][1]), 1.0
        else:
            f["onc_log_T_trend"], f["onc_has_trend"] = 0.0, 0.0
        f["onc_log_T_nadir_rel"] = math.log(min(o for _, o in obs) / self.t0_obs)
        f["onc_days_since_scan_frac"] = (self.t - last_d) / 63.0
        f["onc_n_scans_frac"] = (len(obs) - 1) / 2.0
        f["onc_last_scan_missing"] = float(seen[-1][1] is None)
        f["onc_log_T0"] = math.log(self.t0_obs / 60.0)
        # toxicity: measured lab values only
        visit = self.course.draws[-1].value if self.course.draws and self.course.draws[-1].day == self.t else None
        if visit is None:  # only possible at episode end (no visit lab after the final transition)
            visit = next(d.value for d in reversed(self.labs) if d.value is not None)
        f["tox_anc_visit"] = visit / 5.0
        f["tox_log_anc_rel"] = math.log(visit / self.anc0_obs)
        f["tox_below_hold"] = float(visit < s.anc_hold_threshold)
        meas = self.course.measured()
        f["tox_min_anc_course"] = min(meas) / 5.0 if meas else visit / 5.0
        f["tox_n_below_severe_course"] = sum(v < self.reward_spec.severe_anc for v in meas) / 3.0
        f["tox_n_below_1_course"] = sum(v < 1.0 for v in meas) / 3.0
        interim = [d for d in self.course.draws if d.interim]
        f["tox_missing_frac_course"] = (sum(d.value is None for d in interim) / len(interim)) if interim else 0.0
        if self.prev_course is not None and self.prev_course.measured():
            f["tox_prev_course_min"], f["tox_has_prev_course"] = min(self.prev_course.measured()) / 5.0, 1.0
        else:
            f["tox_prev_course_min"], f["tox_has_prev_course"] = 0.0, 0.0
        earlier = [d.value for d in self.labs[:-1] if d.value is not None]
        f["tox_anc_trend"] = math.log(visit / earlier[-1]) if earlier else 0.0
        f["tox_n_courses_severe"] = self.courses_with_severe / 8.0
        f["tox_log_anc0"] = math.log(self.anc0_obs / 5.0)
        return f

    def _course_summary(self, course: _Course | None) -> tuple[float, float, float] | None:
        """(log depth, nadir day / cycle, recovery per week) of one course from its MEASURED draws, or None.

        depth = log(lowest measured draw since the dose / measured pre-dose count on the dosing day). The nadir day is
        the date of that lowest measured draw relative to the dose (not the true, unobserved nadir). Recovery is the
        log rise from the lowest measured draw to the most recent measured draw, per week, using actual draw dates;
        0 if the lowest draw is the most recent one.
        """
        if course is None or course.start_day is None or course.predose_anc is None:
            return None
        m = course.measured_draws()
        if not m:  # possible only for the terminal observation (all interim draws missing, no further visit)
            return None
        low = min(m, key=lambda d: d.value)  # earliest draw wins a tie
        last = m[-1]
        depth = math.log(low.value / course.predose_anc)
        nadir_day = (low.day - course.start_day) / self.spec.cycle_days
        recovery = math.log(last.value / low.value) / ((last.day - low.day) / 7.0) if last.day > low.day else 0.0
        return depth, nadir_day, recovery

    def history_features(self) -> dict[str, float]:
        """history_v1 features (appended to the base vector). Unavailable -> 0.0 (see HISTORY_FEATURES)."""
        s = self.spec
        f: dict[str, float] = {}
        n = len(self.doses)
        if n >= 2:
            f["hist_prev_dose_frac"] = self.doses[-2][1] / s.max_dose
            f["hist_last_delay_frac"] = (self.doses[-1][0] - self.doses[-2][0] - s.cycle_days) / s.cycle_days
        else:
            f["hist_prev_dose_frac"] = f["hist_last_delay_frac"] = 0.0
        last = self._course_summary(self.course) if n >= 1 else None
        f["toxh_depth_last"], f["toxh_nadir_day_last"], f["toxh_recovery_per_week"] = last or (0.0, 0.0, 0.0)
        prev = self._course_summary(self.prev_course) if n >= 2 else None
        f["toxh_depth_prev"] = prev[0] if prev else 0.0
        obs_scans = [(d, o) for d, _, o in self.scans if d <= self.t + 1e-9 and o is not None]
        if len(obs_scans) >= 2:
            a, b = obs_scans[-2][0], obs_scans[-1][0]
            # doses given on or after the earlier scan and strictly before the later one (a dose on a scan day is
            # given after that day's scan)
            f["onch_dose_between_scans"] = sum(x for d, x in self.doses if a - 1e-9 <= d < b - 1e-9) / (3 * s.max_dose)
        else:
            f["onch_dose_between_scans"] = 0.0
        return f

    def observation(self, layout: str | None = None) -> np.ndarray:
        lay = self.layout if layout is None else obs_layout(layout)
        f = self.features()
        if lay.name != "base":
            f.update(self.history_features())
        obs = np.array([f[k] for k in lay.features], dtype=np.float32)
        if not np.isfinite(obs).all():
            bad = [k for k in lay.features if not np.isfinite(f[k])]
            raise FloatingPointError(f"non-finite observation features: {bad}")
        return obs

    # --------------------------------------------------------------------------------------- outcomes
    def outcome(self, kappa_days: float | None = None) -> dict[str, Any]:
        """Episode outcome at the evaluation day (true quantities unless named *_obs)."""
        if not self.done:
            raise RuntimeError("outcome is defined only at the end of the episode")
        anc = np.array(self.anc_true_series)
        sev = anc < self.reward_spec.severe_anc
        run = best = 0
        for x in sev:
            run = run + 1 if x else 0
            best = max(best, run)
        y = math.log(self.sim.sld_true / self.sld0_true)
        obs_scans = [o for _, _, o in self.scans if o is not None]
        pd_scan = -1
        for k in range(1, len(obs_scans)):
            ref = min(obs_scans[:k])
            if obs_scans[k] >= 1.2 * ref and obs_scans[k] - ref >= 5.0:
                pd_scan = k
                break
        true_scans = [tr for _, tr, _ in self.scans]
        dsn = float(sev.sum() * DT_DAYS)
        out = {
            "patient_id": self.patient_id, "anc_set": self.anc_set, "noise": self.noise.level.name,
            "log_ratio_d189": y, "pct_change_d189": 100.0 * math.expm1(y), "tumour_control": -y,
            "dsn_days": dsn, "anc_nadir": float(anc.min()), "longest_severe_run_days": best * DT_DAYS,
            "prolonged_severe": float(best * DT_DAYS > 7.0), "cum_dose": float(sum(d for _, d in self.doses)),
            "n_doses": len(self.doses), "forced_holds": self.forced_holds, "requested_holds": self.requested_holds,
            "progression_obs": float(pd_scan > 0),
            "best_pct_true": 100.0 * (min(true_scans[1:]) / true_scans[0] - 1.0) if len(true_scans) > 1 else 0.0,
            "pr_true_any": float(len(true_scans) > 1 and min(true_scans[1:]) <= 0.7 * true_scans[0]),
        }
        if kappa_days is not None:
            out["dsn_exceeds_kappa"] = float(dsn > kappa_days)
        return out
