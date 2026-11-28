"""The strongest optimised adaptive rule and the matched-toxicity frontier (research only; simulated patients).

The root-cause investigation (``docs/root_cause_report.md`` §4) tuned a generalised ANC titration family on training
patients 0-99 (clean) for E[DSN] <= kappa and showed that it dominates the published titration frontier. Its
selections (``results/studies/root_cause/rules/selected_rules.csv``, family ``TN``) are reused unchanged:

* the comparator rule is the kappa = 10 selection;
* the frontier F is the piecewise-linear curve through every ``TN`` selection (kappa 4-20).

:class:`TitrateTheta` is the measured-only ``DosingEnv`` implementation of the rule; it equals
``oncorl.v2rl.policies.ANCTitrate`` when ``theta = 1`` and the replica's ``RULE_TITRATE`` for any theta (tested).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from oncorl.v2rl.policies import ObservedPolicy

SELECTED = Path("results/studies/root_cause/rules/selected_rules.csv")
FAMILY = "TN"
KAPPA = 10.0


class TitrateTheta(ObservedPolicy):
    """Generalised ANC titration: start at ``start``; after each course, any measured draw < 0.5 -> down by
    ``down``; else all measured draws >= ``theta`` -> up by ``up``; the dose stays in [floor, 100]."""

    status = "reference (tuned)"

    def __init__(self, start: float, down: float, up: float, theta: float = 1.0, floor: float = 25.0,
                 name: str | None = None):
        self.start, self.down, self.up = float(start), float(down), float(up)
        self.theta, self.floor = float(theta), float(floor)
        self.name = name or f"T_s{start:g}_d{down:g}_u{up:g}_th{theta:g}"
        self.reset()

    def reset(self):
        self.dose, self.evaluated_for = self.start, 0

    def act_observed(self, view):
        n = view.n_doses
        if n > 0 and self.evaluated_for < n:
            meas = list(view.course_measured)
            if any(v < 0.5 for v in meas):
                self.dose = max(self.floor, self.dose - self.down)
            elif meas and all(v >= self.theta for v in meas):
                self.dose = min(100.0, self.dose + self.up)
            self.evaluated_for = n
        return self.dose, None, {}


def parse_group(group: str) -> dict:
    """``T_s90_d30_u20_th1.5`` -> rule parameters (T family only)."""
    parts = group.split("_")
    if parts[0] != "T":
        raise ValueError(f"only the T family is implemented as a DosingEnv policy, got {group!r}")
    v = {p[0] if p[0] != "t" else "th": p for p in parts[1:]}
    return {"start": float(v["s"][1:]), "down": float(v["d"][1:]), "up": float(v["u"][1:]),
            "theta": float(v["th"][2:]), "floor": 25.0}


def selected(family: str = FAMILY) -> pd.DataFrame:
    s = pd.read_csv(SELECTED)
    return s[s.family == family].reset_index(drop=True)


def comparator_group(family: str = FAMILY, kappa: float = KAPPA) -> str:
    s = selected(family)
    return str(s[s.kappa == kappa].group.iloc[0])


def frontier_groups(family: str = FAMILY) -> list[str]:
    return list(dict.fromkeys(selected(family).group))
