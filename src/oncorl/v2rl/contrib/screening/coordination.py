"""Coordination mechanisms for two-specialist sandboxes (spec §4).

A mechanism maps the toxicity specialist's normalised action a_x and the oncology specialist's a_o (each in [−1, 1])
to one executed request. The learners only call this interface, so a later coordination study can add residual
adjustment, feasible-action masking, hierarchical or budget-allocation mechanisms without changing them.

Stage 1 uses only :class:`CeilingFraction` (the ``lexmarl`` reference): ceiling c = 50(a_x + 1), fraction
f = ½(a_o + 1), executed request d = f·c, a_exec = ½(a_o + 1)(a_x + 1) − 1. The oncology specialist is conditioned on
c/100.
"""

from __future__ import annotations

import numpy as np
import torch


class CeilingFraction:
    name = "ceiling_fraction"

    def __init__(self, max_dose: float = 100.0):
        self.max_dose = float(max_dose)

    def compose(self, a_x: torch.Tensor, a_o: torch.Tensor) -> torch.Tensor:
        """Normalised executed request (differentiable in both arguments)."""
        return 0.5 * (a_o + 1.0) * (a_x + 1.0) - 1.0

    def condition(self, a_x: torch.Tensor) -> torch.Tensor:
        """What the oncology specialist observes of the toxicity decision: c/100."""
        return 0.5 * (a_x + 1.0)

    def ceiling_mg(self, a_x: float) -> float:
        return 0.5 * self.max_dose * (float(a_x) + 1.0)

    def fraction(self, a_o: float) -> float:
        return 0.5 * (float(a_o) + 1.0)

    def request_mg(self, a_x: float, a_o: float) -> float:
        return float(np.clip(self.fraction(a_o) * self.ceiling_mg(a_x), 0.0, self.max_dose))

    def ceiling_to_action(self, ceiling_mg: float) -> float:
        return float(np.clip(2.0 * ceiling_mg / self.max_dose - 1.0, -1.0, 1.0))

    def warmup_action(self, u: float) -> np.ndarray:
        """Warm-up: no learned toxicity decision (ceiling 100) and the TD3/LX uniform draw as the fraction, so the
        executed request 50(u + 1) has the single-agent warm-up distribution."""
        return np.array([1.0, float(u)], dtype=np.float32)


MECHANISMS = {"ceiling_fraction": CeilingFraction}


def make(name: str, max_dose: float = 100.0):
    if name not in MECHANISMS:
        raise ValueError(f"unknown coordination mechanism {name!r}; available: {sorted(MECHANISMS)}")
    return MECHANISMS[name](max_dose)
