"""Linear three-compartment docetaxel pharmacokinetics (Ozawa 2007), solved exactly.

State ``x = [A1, A2, A3, AUC, ELIM]``:

* ``A1, A2, A3`` -- drug amounts (mg) in the central and two peripheral compartments;
* ``AUC`` -- running integral of the central concentration ``C = A1 / V1`` (mg*h/L);
* ``ELIM`` -- cumulative amount eliminated (mg), ``d ELIM/dt = k10 * A1``.

The system is linear with a piecewise-constant zero-order infusion rate, so each interval is propagated
with the matrix exponential of the augmented system (exact up to floating point). This avoids the
stability limit of explicit integrators: the central compartment's exit rate (k10 + k12 + k13) is about
7.7 1/h, which makes fixed-step RK4 diverge at 1-6 h steps.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from oncorl.pmx.parameters import OZAWA_2007_PK, PKParameters

N_PK_STATES = 5
IDX_A1, IDX_A2, IDX_A3, IDX_AUC, IDX_ELIM = range(N_PK_STATES)


class ThreeCompartmentPK:
    def __init__(
        self, params: PKParameters = OZAWA_2007_PK, *, cl: float | None = None, v1: float | None = None
    ) -> None:
        """``cl``/``v1`` override the typical values (individual parameters); the rest stay at typical values."""
        self.params = params
        cl_t, v1_t, q2, v2, q3, v3 = (float(getattr(params, k).value) for k in ("cl", "v1", "q2", "v2", "q3", "v3"))
        cl = cl_t if cl is None else float(cl)
        v1 = v1_t if v1 is None else float(v1)
        if not (np.isfinite(cl) and np.isfinite(v1) and cl > 0 and v1 > 0):
            raise ValueError("cl and v1 must be finite and positive")
        self.cl, self.v1 = cl, v1
        k10, k12, k21, k13, k31 = cl / v1, q2 / v1, q2 / v2, q3 / v1, q3 / v3
        a = np.zeros((N_PK_STATES, N_PK_STATES))
        a[IDX_A1, IDX_A1] = -(k10 + k12 + k13)
        a[IDX_A1, IDX_A2] = k21
        a[IDX_A1, IDX_A3] = k31
        a[IDX_A2, IDX_A1] = k12
        a[IDX_A2, IDX_A2] = -k21
        a[IDX_A3, IDX_A1] = k13
        a[IDX_A3, IDX_A3] = -k31
        a[IDX_AUC, IDX_A1] = 1.0 / v1
        a[IDX_ELIM, IDX_A1] = k10
        self.matrix = a
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def initial_state() -> np.ndarray:
        return np.zeros(N_PK_STATES)

    def _transition(self, h: float) -> tuple[np.ndarray, np.ndarray]:
        key = round(float(h), 12)
        if key not in self._cache:
            m = np.zeros((N_PK_STATES + 1, N_PK_STATES + 1))
            m[:N_PK_STATES, :N_PK_STATES] = self.matrix * key
            m[IDX_A1, N_PK_STATES] = key  # unit input into the central compartment
            e = expm(m)
            self._cache[key] = (e[:N_PK_STATES, :N_PK_STATES], e[:N_PK_STATES, N_PK_STATES])
        return self._cache[key]

    def propagate(self, x: np.ndarray, h: float, rate_mg_per_h: float) -> np.ndarray:
        """Exact state after ``h`` hours with a constant infusion rate into the central compartment."""
        if h < 0:
            raise ValueError("h must be non-negative")
        if h == 0:
            return np.array(x, dtype=float)
        phi, gamma = self._transition(h)
        return phi @ np.asarray(x, dtype=float) + gamma * float(rate_mg_per_h)

    def concentration(self, x: np.ndarray) -> float:
        """Central (plasma) concentration in mg/L."""
        return float(x[IDX_A1]) / self.v1

    def rhs(self, x: np.ndarray, rate_mg_per_h: float) -> np.ndarray:
        """Right-hand side (used only by the reference solver and tests)."""
        dx = self.matrix @ np.asarray(x, dtype=float)
        dx[IDX_A1] += rate_mg_per_h
        return dx

    def amount_in_body(self, x: np.ndarray) -> float:
        return float(x[IDX_A1] + x[IDX_A2] + x[IDX_A3])
