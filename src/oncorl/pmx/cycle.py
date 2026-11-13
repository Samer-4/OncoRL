"""21-day treatment-cycle interface for the OncoRL v2 simulator.

There is one decision per clinic visit. At a visit the caller chooses a dose level or a hold:

* **dose:** the infusion starts at the visit, and the next visit is ``cycle_days`` later (default 21 d,
  per the label);
* **hold:** no dose, and the next visit is ``hold_days`` later (default 7 d; PROPOSED).

If ``anc_hold_threshold`` is set (default 1.5e9/L, the label's "do not administer if neutrophils
<1500 cells/mm3"), a requested dose at a visit where ANC is below the threshold is replaced by a hold, and
the info dict records it.

There is deliberately **no reward**. No RL objective has been specified yet, so ``step`` returns
``(signals, info, done)`` and not a Gymnasium 5-tuple.

The returned ``signals`` dict is the *raw* specification and contains NaN for unavailable signals
(always ``I`` and ``N``; ``R``, ``dT_dt`` and ``days_since_dose`` until they are defined). Any learning
agent must consume ``oncorl.pmx.signals.encode_observation(signals)`` (or ``encoded_observation()``),
which is always finite and carries explicit availability flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from oncorl.pmx.parameters import CYCLE_DAYS, DEFAULT_HOLD_DAYS, LABEL_ANC_HOLD_THRESHOLD, LABEL_DOSE_LEVELS_MG_M2
from oncorl.pmx.signals import encode_observation
from oncorl.pmx.simulator import HOURS_PER_DAY, PharmacometricSimulator, SimulatorConfig

_TOL = 1e-9


@dataclass
class CycleConfig:
    dose_levels_mg_m2: tuple[float, ...] = field(
        default_factory=lambda: tuple(p.value for p in LABEL_DOSE_LEVELS_MG_M2)
    )
    cycle_days: float = float(CYCLE_DAYS.value)
    hold_days: float = float(DEFAULT_HOLD_DAYS.value)
    anc_hold_threshold: float | None = float(LABEL_ANC_HOLD_THRESHOLD.value)
    horizon_days: float = 168.0  # 8 cycles; scenario choice (PROPOSED)

    def __post_init__(self) -> None:
        self.dose_levels_mg_m2 = tuple(float(d) for d in self.dose_levels_mg_m2)
        if not self.dose_levels_mg_m2 or any(d <= 0 for d in self.dose_levels_mg_m2):
            raise ValueError("dose_levels_mg_m2 must be non-empty and positive")
        if self.cycle_days <= 0 or self.hold_days <= 0 or self.horizon_days <= 0:
            raise ValueError("cycle_days, hold_days and horizon_days must be positive")


class TreatmentCycleInterface:
    """Visit-based interface. Actions are integers: ``0..n_levels-1`` select a dose level, ``n_levels`` = hold."""

    def __init__(
        self,
        sim_config: SimulatorConfig | None = None,
        cycle_config: CycleConfig | None = None,
        patient=None,
    ) -> None:
        self.sim = PharmacometricSimulator(sim_config, patient=patient)
        self.cfg = cycle_config or CycleConfig()
        interval = self.sim.config.interval_hours
        for name in ("cycle_days", "hold_days", "horizon_days"):
            n = getattr(self.cfg, name) * HOURS_PER_DAY / interval
            if abs(n - round(n)) > 1e-9:
                raise ValueError(f"{name} must be a whole number of {interval}-hour intervals")
        self.done = False

    @property
    def n_actions(self) -> int:
        return len(self.cfg.dose_levels_mg_m2) + 1

    @property
    def hold_action(self) -> int:
        return len(self.cfg.dose_levels_mg_m2)

    def encoded_observation(self, fill_value: float = 0.0) -> np.ndarray:
        """Agent-safe, always-finite observation (values with NaN filled, then availability flags)."""
        return encode_observation(self.sim.signals(), fill_value=fill_value)

    def reset(self, seed: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        self.done = False
        signals = self.sim.reset(seed=seed)
        return signals, {"visit_day": 0.0, "reward": None}

    def step(self, action: int) -> tuple[dict[str, float], dict[str, Any], bool]:
        if self.done:
            raise RuntimeError("horizon reached; call reset()")
        if not 0 <= int(action) < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions - 1}]")
        action = int(action)
        anc_visit = self.sim.anc
        visit_day = self.sim.time_days
        forced_hold = (
            action != self.hold_action
            and self.cfg.anc_hold_threshold is not None
            and anc_visit < self.cfg.anc_hold_threshold
        )
        if action == self.hold_action or forced_hold:
            dose = 0.0
            wait_days = self.cfg.hold_days
            hold_reason = "anc_below_threshold" if forced_hold else "requested"
        else:
            dose = self.cfg.dose_levels_mg_m2[action]
            self.sim.administer(dose)
            wait_days = self.cfg.cycle_days
            hold_reason = None
        horizon_h = self.cfg.horizon_days * HOURS_PER_DAY
        n_intervals = round(wait_days * HOURS_PER_DAY / self.sim.config.interval_hours)
        trajectory = []
        for _ in range(n_intervals):
            if self.sim.time_h >= horizon_h - _TOL:
                break
            trajectory.append(self.sim.advance().as_dict())
        self.done = self.sim.time_h >= horizon_h - _TOL
        info = {
            "visit_day": visit_day,
            "requested_action": action,
            "dose_given_mg_m2": dose,
            "held": dose == 0.0,
            "hold_reason": hold_reason,
            "anc_at_visit": anc_visit,
            "trajectory": trajectory,
            "reward": None,
        }
        return self.sim.signals(), info, self.done
