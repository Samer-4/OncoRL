"""Friberg-type semi-mechanistic neutrophil (ANC) model.

State ``z = [Prol, Tr1, Tr2, Tr3, Circ, Dex]`` (cells in 1e9/L):

    dProl/dt = ktr * Prol * (1 - E(t)) * (Circ0 / Circ)^gamma - ktr * Prol,     E(t) = Slope * C(t)
    dTr1/dt  = ktr * (Prol - Tr1);   dTr2/dt = ktr * (Tr1 - Tr2);   dTr3/dt = ktr * (Tr2 - Tr3)
    dCirc/dt = ktr * Tr3 - kcirc * Circ + kin * Dex
    dDex/dt  = -kin * Dex             (Ozawa 2007 dexamethasone-related input; zero for other sets)

with ktr = 4 / MTT. ``kcirc = ktr`` unless the parameter set fixes a circulating half-life (Hansson 2010).

Integration (one substep of length h, plasma PK known exactly):

* **Prol** is integrated with an integrating factor. With the feedback F = (Circ0/Circ)^gamma held at a
  value F*, the Prol equation is linear in Prol and its drug term integrates exactly, because
  int E dt = Slope * dAUC and the PK module gives dAUC exactly. This removes the stiffness caused by large
  E at peak concentration (E is about 57 at Cmax for 100 mg/m2 with the Ozawa slope).
* F* is first taken at the start of the substep (predictor). It is then replaced by the average of its
  start and end values (corrector), using Circ from the predictor pass.
* **Tr1-3, Circ, Dex** use classical RK4, evaluating Prol exactly at the RK4 stage times.
"""

from __future__ import annotations

import math

import numpy as np

from oncorl.pmx.parameters import ANCParameterSet, ln2_over

N_ANC_STATES = 6
IDX_PROL, IDX_TR1, IDX_TR2, IDX_TR3, IDX_CIRC, IDX_DEX = range(N_ANC_STATES)
_EPS = 1e-12


class FribergANC:
    def __init__(
        self,
        pset: ANCParameterSet,
        circ0: float | None = None,
        *,
        mtt: float | None = None,
        slope_per_mg_l: float | None = None,
        ip0: float | None = None,
    ) -> None:
        """``mtt`` (h), ``slope_per_mg_l`` and ``ip0`` override typical values (individual parameters)."""
        if circ0 is None:
            if pset.circ0 is None:
                raise ValueError(
                    f"ANC set {pset.key!r} has no published typical baseline; pass circ0 explicitly "
                    "(Ozawa 2007 fixed Circ(0) to each patient's observed value)."
                )
            circ0 = float(pset.circ0.value)
        if circ0 <= 0:
            raise ValueError("circ0 must be positive")
        self.pset = pset
        self.circ0 = float(circ0)
        self.mtt = float(pset.mtt.value) if mtt is None else float(mtt)
        self.ktr = 4.0 / self.mtt
        # kcirc is fixed by the parameter set (Hansson: 7-h half-life) or tied to ktr (Friberg structure)
        self._kcirc_fixed = pset.circ_half_life is not None
        self.kcirc = ln2_over(float(pset.circ_half_life.value)) if self._kcirc_fixed else self.ktr
        self.gamma = float(pset.gamma.value)
        self.slope = pset.slope_per_mg_per_l() if slope_per_mg_l is None else float(slope_per_mg_l)  # per mg/L
        self.has_dex = pset.dex_ip0 is not None
        if ip0 is not None and not self.has_dex:
            raise ValueError(f"ANC set {pset.key!r} has no dexamethasone input; ip0 is not applicable")
        self.ip0 = (float(pset.dex_ip0.value) if ip0 is None else float(ip0)) if self.has_dex else 0.0
        for name, v in (("mtt", self.mtt), ("slope", self.slope), ("circ0", self.circ0)):
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be finite and positive, got {v!r}")
        self.kin = 1.0 / float(pset.dex_mit.value) if self.has_dex else 0.0

    def set_occasion(self, mtt: float, slope_per_mg_l: float) -> None:
        """Switch MTT and Slope at an occasion boundary (between-cycle variability, Hansson 2010).

        The state is continuous across the switch, as in NONMEM occasion handling. With kcirc tied to ktr,
        kcirc follows the new MTT."""
        if not (math.isfinite(mtt) and mtt > 0 and math.isfinite(slope_per_mg_l) and slope_per_mg_l > 0):
            raise ValueError("occasion mtt and slope must be finite and positive")
        self.mtt = float(mtt)
        self.ktr = 4.0 / self.mtt
        if not self._kcirc_fixed:
            self.kcirc = self.ktr
        self.slope = float(slope_per_mg_l)

    # ---------------------------------------------------------------------------------------------
    def steady_state(self) -> np.ndarray:
        p0 = self.circ0 * self.kcirc / self.ktr
        z = np.full(N_ANC_STATES, p0)
        z[IDX_CIRC] = self.circ0
        z[IDX_DEX] = 0.0
        return z

    def feedback(self, circ: float) -> float:
        return (self.circ0 / max(float(circ), _EPS)) ** self.gamma

    def add_dex_input(self, z: np.ndarray) -> np.ndarray:
        z = np.array(z, dtype=float)
        z[IDX_DEX] += self.ip0
        return z

    def rhs(self, z: np.ndarray, conc_mg_per_l: float) -> np.ndarray:
        """Exact right-hand side (reference solver and tests)."""
        prol, tr1, tr2, tr3, circ, dex = z
        e = self.slope * conc_mg_per_l
        return np.array([
            self.ktr * prol * (1.0 - e) * self.feedback(circ) - self.ktr * prol,
            self.ktr * (prol - tr1),
            self.ktr * (tr1 - tr2),
            self.ktr * (tr2 - tr3),
            self.ktr * tr3 - self.kcirc * circ + self.kin * dex,
            -self.kin * dex,
        ])

    # ---------------------------------------------------------------------------------------------
    def _chain(self, w: np.ndarray, prol: float) -> np.ndarray:
        tr1, tr2, tr3, circ, dex = w
        return np.array([
            self.ktr * (prol - tr1),
            self.ktr * (tr1 - tr2),
            self.ktr * (tr2 - tr3),
            self.ktr * tr3 - self.kcirc * circ + self.kin * dex,
            -self.kin * dex,
        ])

    def _prol(self, p0: float, dt: float, dauc: float, f: float) -> float:
        return p0 * math.exp(self.ktr * (f - 1.0) * dt - self.ktr * f * self.slope * dauc)

    def _pass(self, z: np.ndarray, h: float, dauc_half: float, dauc_full: float, f: float):
        p0 = float(z[IDX_PROL])
        pm = self._prol(p0, 0.5 * h, dauc_half, f)
        p1 = self._prol(p0, h, dauc_full, f)
        w0 = np.asarray(z[IDX_TR1:], dtype=float)
        k1 = self._chain(w0, p0)
        k2 = self._chain(w0 + 0.5 * h * k1, pm)
        k3 = self._chain(w0 + 0.5 * h * k2, pm)
        k4 = self._chain(w0 + h * k3, p1)
        w1 = w0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return p1, w1

    def step(self, z: np.ndarray, h: float, dauc_half: float, dauc_full: float) -> np.ndarray:
        """Advance ``h`` hours given the exact AUC increments (mg*h/L) over [0, h/2] and [0, h]."""
        f0 = self.feedback(z[IDX_CIRC])
        _, w1 = self._pass(z, h, dauc_half, dauc_full, f0)  # predictor
        f_bar = 0.5 * (f0 + self.feedback(w1[IDX_CIRC - 1]))
        p1, w1 = self._pass(z, h, dauc_half, dauc_full, f_bar)  # corrector
        out = np.empty(N_ANC_STATES)
        out[IDX_PROL] = p1
        out[IDX_TR1:] = w1
        return out
