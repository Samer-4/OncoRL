"""High-accuracy reference solution used for verification only.

It integrates the full coupled system as one ODE with SciPy's implicit Radau method at tight tolerances:
plasma PK (with the infusion as an explicit rate), the ANC model, the K-PD amount and the lesion
diameters. Dose events are applied as jumps at breakpoints. It shares the *model equations* with the
production simulator (``FribergANC.rhs``, ``ThreeCompartmentPK.rhs``, ``KrishnanTGI.rhs``), but none of its
integration code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.integrate import solve_ivp

from oncorl.pmx.anc import IDX_CIRC, FribergANC
from oncorl.pmx.parameters import ANC_PARAMETER_SETS, KRISHNAN_2021, OZAWA_2007_PK
from oncorl.pmx.pk import IDX_AUC, N_PK_STATES, ThreeCompartmentPK
from oncorl.pmx.simulator import SimulatorConfig
from oncorl.pmx.tumor import KrishnanTGI


def reference_solution(
    config: SimulatorConfig,
    dose_schedule: Sequence[tuple[float, float]],
    horizon_h: float,
    grid_h: float | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> dict[str, np.ndarray]:
    """Solve on ``[0, horizon_h]`` and return values on a regular grid (default: ``config.interval_hours``).

    ``dose_schedule`` holds ``(time_h, dose_mg_m2)`` pairs. Each dose time must lie on the grid.
    """
    pk = ThreeCompartmentPK(OZAWA_2007_PK)
    anc = FribergANC(ANC_PARAMETER_SETS[config.anc_set], circ0=config.circ0)
    tgi = KrishnanTGI(config.lesions, KRISHNAN_2021)
    grid_h = grid_h or config.interval_hours
    n_les = len(config.lesions)
    i_anc = N_PK_STATES
    i_kpd = i_anc + 6
    i_ld = i_kpd + 1
    y = np.concatenate([pk.initial_state(), anc.steady_state(), [0.0], tgi.initial_lesions()])
    doses = sorted((float(t), float(d)) for t, d in dose_schedule)
    first_dose = doses[0][0] if doses else None
    infusions = [(t, t + config.infusion_hours, d * config.bsa_m2 / config.infusion_hours) for t, d in doses]

    def rate_on(a: float) -> float:
        return sum(r for (s, e, r) in infusions if s - 1e-9 <= a < e - 1e-9)

    def rhs(t, yy, rate):
        out = np.empty_like(yy)
        out[:N_PK_STATES] = pk.rhs(yy[:N_PK_STATES], rate)
        c = yy[0] / pk.v1
        out[i_anc:i_kpd] = anc.rhs(yy[i_anc:i_kpd], c)
        tau = 0.0 if first_dose is None else t - first_dose
        dk, dld = tgi.rhs(yy[i_kpd], yy[i_ld:i_ld + n_les], tau)
        out[i_kpd] = dk
        out[i_ld:] = dld
        return out

    grid = np.arange(0.0, horizon_h + 1e-9, grid_h)
    breaks = set(grid.tolist()) | {s for s, _, _ in infusions} | {e for _, e, _ in infusions if e <= horizon_h}
    breaks = sorted(b for b in breaks if b <= horizon_h + 1e-9)
    dose_at = {}
    for t, d in doses:
        dose_at.setdefault(round(t, 9), 0.0)
        dose_at[round(t, 9)] += d
    records = {round(float(grid[0]), 9): y.copy()}
    first_applied = False
    for a, b in zip(breaks[:-1], breaks[1:]):
        key = round(a, 9)
        if key in dose_at:
            amount = dose_at[key] * config.bsa_m2
            y[i_kpd] += amount
            if anc.has_dex and (config.dex_input_each_dose or not first_applied):
                y[i_anc:i_kpd] = anc.add_dex_input(y[i_anc:i_kpd])
            first_applied = True
        # records hold the state just BEFORE any dose at a grid time, matching the simulator's record
        sol = solve_ivp(rhs, (a, b), y, method="Radau", rtol=rtol, atol=atol, args=(rate_on(a),))
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1].copy()
        records[round(b, 9)] = y.copy()
    ys = np.array([records[round(float(t), 9)] for t in grid])
    return {
        "time_h": grid,
        "anc": ys[:, i_anc + IDX_CIRC],
        "conc_mg_l": ys[:, 0] / pk.v1,
        "auc": ys[:, IDX_AUC],
        "pk": ys[:, :N_PK_STATES],
        "anc_states": ys[:, i_anc:i_kpd],
        "kpd": ys[:, i_kpd],
        "lesions": ys[:, i_ld:],
        "sld": ys[:, i_ld:].sum(axis=1),
    }
