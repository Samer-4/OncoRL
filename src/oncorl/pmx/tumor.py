"""Krishnan 2021 lesion tumour-growth-inhibition model with a K-PD docetaxel exposure.

Per lesion j in organ a (time in hours, rates converted from per-week by /168):

    dA/dt   = -kKPD * A                       A += DOSE[mg/m2] * BSA[m2] at each dose (bolus, as in the
                                              published NONMEM code: F1 = DOSE*BSA, AMT = 1)
    dLD_j/dt = kGROW_a * LD_j - kDRUG_a * A(t) * exp(-lambda * tau) * LD_j

Here tau is the time since the first docetaxel dose. In the published code it is NONMEM TIME, with the
first dose at TIME 0.

Between doses A(t) = A0 * exp(-kKPD * s), so the solution is exact:

    LD(s) = LD0 * exp(kGROW * s - kDRUG * A0 * exp(-lambda * tau0) * (1 - exp(-(kKPD + lambda) s)) / (kKPD + lambda))

``step_exact`` is the production integrator. ``step_rk4`` exists only to demonstrate numerical
convergence to the exact solution.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from oncorl.pmx.parameters import KRISHNAN_2021, ORGANS, TGIParameters, per_hour


class KrishnanTGI:
    def __init__(
        self,
        organs: Sequence[str],
        params: TGIParameters = KRISHNAN_2021,
        *,
        kgrow: Sequence[float] | None = None,
        kdrug: Sequence[float] | None = None,
        ld0: Sequence[float] | None = None,
        lam: float | None = None,
        kkpd: float | None = None,
    ) -> None:
        """Optional individual overrides, all per HOUR: kgrow (1/h) and kdrug (1/(mg*h)) per lesion, ld0 (mm) per
        lesion, lam and kkpd (1/h). Without overrides the published typical values are used."""
        if len(organs) == 0:
            raise ValueError("at least one lesion is required")
        unknown = [o for o in organs if o not in ORGANS]
        if unknown:
            raise ValueError(f"unknown organ(s) {unknown}; expected one of {ORGANS}")
        self.params = params
        self.organs = tuple(organs)
        self.kgrow = np.array([per_hour(params.organs[o].kgrow) for o in organs])
        # kDRUG published per (mg*week); per (mg*h) after /168
        self.kdrug = np.array([params.organs[o].kdrug.value / 168.0 for o in organs])
        self.ld0 = np.array([float(params.organs[o].ld0.value) for o in organs])
        self.lam = per_hour(params.lam)
        self.kkpd = per_hour(params.kkpd)
        n = len(self.organs)
        for name, val in (("kgrow", kgrow), ("kdrug", kdrug), ("ld0", ld0)):
            if val is not None:
                arr = np.asarray(val, dtype=float)
                if arr.shape != (n,):
                    raise ValueError(f"{name} must have one value per lesion ({n})")
                setattr(self, name, arr.copy())
        if lam is not None:
            self.lam = float(lam)
        if kkpd is not None:
            self.kkpd = float(kkpd)
        values = np.concatenate([self.kgrow, self.kdrug, self.ld0, [self.lam, self.kkpd]])
        if not (np.isfinite(values).all() and (values > 0).all()):
            raise ValueError("tumour-model parameters must be finite and positive")

    def initial_lesions(self) -> np.ndarray:
        return self.ld0.copy()

    def step_exact(self, kpd: float, ld: np.ndarray, h: float, tau0: float | None) -> tuple[float, np.ndarray]:
        """Exact solution over ``h`` hours. ``tau0`` = time since first dose at the start (None before any dose)."""
        if kpd > 0.0:
            if tau0 is None:
                raise ValueError("K-PD amount is positive but no first-dose time was given")
            rate_sum = self.kkpd + self.lam
            kill = self.kdrug * kpd * np.exp(-self.lam * tau0) * (-np.expm1(-rate_sum * h)) / rate_sum
        else:
            kill = 0.0
        ld_new = np.asarray(ld, dtype=float) * np.exp(self.kgrow * h - kill)
        return kpd * float(np.exp(-self.kkpd * h)), ld_new

    def rhs(self, kpd: float, ld: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
        return -self.kkpd * kpd, (self.kgrow - self.kdrug * kpd * np.exp(-self.lam * tau)) * ld

    def step_rk4(self, kpd: float, ld: np.ndarray, h: float, tau0: float) -> tuple[float, np.ndarray]:
        def f(t, y):
            dk, dl = self.rhs(y[0], y[1:], t)
            return np.concatenate([[dk], dl])

        y = np.concatenate([[kpd], ld])
        k1 = f(tau0, y)
        k2 = f(tau0 + h / 2, y + h / 2 * k1)
        k3 = f(tau0 + h / 2, y + h / 2 * k2)
        k4 = f(tau0 + h, y + h * k3)
        y1 = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return float(y1[0]), y1[1:]
