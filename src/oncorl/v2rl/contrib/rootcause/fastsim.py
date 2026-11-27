"""Diagnostic replica of the visit environment for optimisation (research only; simulated patients).

The pharmacometric simulator (``oncorl.pmx``) and ``DosingEnv`` are the reference and are never modified. This module
re-expresses the SAME integration scheme in Numba so that optimisers (full-information oracle, measured-information
planner, counterfactual generation) can evaluate thousands of schedules per patient:

* 6-hour intervals split at the end of the 1-hour infusion; ANC substeps of 1 h, refined to 0.25 h within 48 h of
  the last dose start (``SimulatorConfig`` defaults);
* plasma PK propagated with the simulator's own matrix exponentials (read from ``ThreeCompartmentPK``);
* Prol by the integrating factor with the predictor-corrector feedback, Tr1-3/Circ/Dex by RK4 (``FribergANC.step``);
* the closed-form Krishnan lesion solution (``KrishnanTGI.step_exact``) with the resistance clock from the first dose;
* Hansson between-course variability switched at each dose; Ozawa dexamethasone input at each dose;
* the ``DosingEnv`` visit logic: mandatory hold on the measured pre-dose ANC, minimum administered dose, 21-day course
  or 7-day recheck, interim labs on days 7 and 14 of a course, final transition to day 189, severe days counted at
  6-hour resolution, labs perturbed with the episode's pre-drawn noise (``NoiseRealization``).

All parameters are read from a real ``PharmacometricSimulator`` built for the patient, and ``validate`` compares the
replica with ``DosingEnv`` on random schedules. Anything reported is re-run through ``DosingEnv``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from oncorl.pmx import PharmacometricSimulator, SimulatorConfig
from oncorl.pmx import population as pop
from oncorl.pmx.anc import IDX_CIRC
from oncorl.pmx.simulator import avado_scan_times_hours

H_VALUES = np.array([0.125, 0.25, 0.5, 1.0])
MAX_VISITS = 24
N_LES = 3
# state layout
T, PK0, ANC0, KPD, LD0 = 0, 1, 6, 12, 13
FIRST, LAST, INF_END, RATE, NDOSE, SEVERE, MINANC, RUN, BESTRUN = 16, 17, 18, 19, 20, 21, 22, 23, 24
STATE_DIM = 25
# patient vector layout
P_KTR0, P_KCIRC_FIXED, P_KCIRC, P_GAMMA, P_SLOPE0, P_CIRC0, P_HASDEX, P_IP0, P_KIN, P_HASIOV = range(10)
P_KGROW, P_KDRUG, P_LD0 = 10, 13, 16
P_LAM, P_KKPD, P_BSA, P_INF = 19, 20, 21, 22
P_DIM = 23


@dataclass
class FastPatient:
    p: np.ndarray            # scalar parameters (P_*)
    phi: np.ndarray          # (4, 5, 5) PK transition matrices for H_VALUES
    gam: np.ndarray          # (4, 5) PK input vectors
    occ_ktr: np.ndarray      # per-course ktr (Hansson IOV), length >= 24
    occ_slope: np.ndarray    # per-course slope
    patient_id: str
    anc_set: str


def fast_patient(draw: pop.PatientDraw, anc_set: str, circ0_scenario: float = 5.0) -> FastPatient:
    ind = pop.individualize(draw, anc_set, circ0_scenario=circ0_scenario)
    sim = PharmacometricSimulator(SimulatorConfig(anc_set=anc_set, scan_noise=False), patient=ind)
    a, g, cfg = sim.anc_model, sim.tgi, sim.config
    if not (cfg.interval_hours == 6.0 and cfg.anc_substep_hours == 1.0 and cfg.post_dose_refinement == 4
            and cfg.post_dose_window_hours == 48.0 and cfg.infusion_hours == 1.0 and cfg.dex_input_each_dose):
        raise ValueError("replica assumes the SimulatorConfig integration defaults")
    p = np.zeros(P_DIM)
    p[P_KTR0], p[P_KCIRC_FIXED], p[P_KCIRC], p[P_GAMMA] = a.ktr, float(a._kcirc_fixed), a.kcirc, a.gamma
    p[P_SLOPE0], p[P_CIRC0], p[P_HASDEX], p[P_IP0], p[P_KIN] = a.slope, a.circ0, float(a.has_dex), a.ip0, a.kin
    p[P_HASIOV] = float(ind.has_iov)
    p[P_KGROW:P_KGROW + 3], p[P_KDRUG:P_KDRUG + 3], p[P_LD0:P_LD0 + 3] = g.kgrow, g.kdrug, g.ld0
    p[P_LAM], p[P_KKPD], p[P_BSA], p[P_INF] = g.lam, g.kkpd, cfg.bsa_m2, cfg.infusion_hours
    phi = np.zeros((4, 5, 5))
    gam = np.zeros((4, 5))
    for i, h in enumerate(H_VALUES):
        phi[i], gam[i] = sim.pk._transition(float(h))
    n = max(MAX_VISITS + 1, len(ind.occasion_mtt))
    occ_ktr = np.array([4.0 / m for m in ind.occasion_mtt][:n])
    occ_slope = np.array(list(ind.occasion_slope)[:n])
    return FastPatient(p, phi, gam, occ_ktr, occ_slope, draw.patient_id, anc_set)


# ------------------------------------------------------------------------------------------------ kernels
@nb.njit(cache=True)
def _hidx(h):
    if abs(h - 0.125) < 1e-12:
        return 0
    if abs(h - 0.25) < 1e-12:
        return 1
    if abs(h - 0.5) < 1e-12:
        return 2
    if abs(h - 1.0) < 1e-12:
        return 3
    return -1


@nb.njit(cache=True)
def _propagate(phi, gam, pk, h, rate, out):
    i = _hidx(h)
    for r in range(5):
        acc = gam[i, r] * rate
        for c in range(5):
            acc += phi[i, r, c] * pk[c]
        out[r] = acc


@nb.njit(cache=True)
def _feedback(circ0, gamma, circ):
    return (circ0 / max(circ, 1e-12)) ** gamma


@nb.njit(cache=True)
def _chain(w, prol, ktr, kcirc, kin, out):
    out[0] = ktr * (prol - w[0])
    out[1] = ktr * (w[0] - w[1])
    out[2] = ktr * (w[1] - w[2])
    out[3] = ktr * w[2] - kcirc * w[3] + kin * w[4]
    out[4] = -kin * w[4]


@nb.njit(cache=True)
def _anc_pass(z, h, dh, df, f, ktr, kcirc, kin, slope, w1):
    p0 = z[0]
    pm = p0 * math.exp(ktr * (f - 1.0) * 0.5 * h - ktr * f * slope * dh)
    p1 = p0 * math.exp(ktr * (f - 1.0) * h - ktr * f * slope * df)
    w0 = z[1:6].copy()
    k1 = np.empty(5)
    k2 = np.empty(5)
    k3 = np.empty(5)
    k4 = np.empty(5)
    _chain(w0, p0, ktr, kcirc, kin, k1)
    _chain(w0 + 0.5 * h * k1, pm, ktr, kcirc, kin, k2)
    _chain(w0 + 0.5 * h * k2, pm, ktr, kcirc, kin, k3)
    _chain(w0 + h * k3, p1, ktr, kcirc, kin, k4)
    for i in range(5):
        w1[i] = w0[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
    return p1


@nb.njit(cache=True)
def _anc_step(z, h, dh, df, ktr, kcirc, kin, slope, circ0, gamma):
    w1 = np.empty(5)
    f0 = _feedback(circ0, gamma, z[4])
    _anc_pass(z, h, dh, df, f0, ktr, kcirc, kin, slope, w1)
    fbar = 0.5 * (f0 + _feedback(circ0, gamma, w1[3]))
    p1 = _anc_pass(z, h, dh, df, fbar, ktr, kcirc, kin, slope, w1)
    z[0] = p1
    for i in range(5):
        z[1 + i] = w1[i]


@nb.njit(cache=True)
def _advance_interval(S, P, phi, gam, kin_ktr):
    """One 6-hour interval. kin_ktr = (ktr, kcirc, slope) of the current course."""
    ktr, kcirc, slope = kin_ktr[0], kin_ktr[1], kin_ktr[2]
    tol = 1e-9
    t0 = S[T]
    t1 = t0 + 6.0
    inf_end = S[INF_END]
    has_inf = inf_end >= 0.0
    na = 2
    edges = np.empty(3)
    edges[0] = t0
    if has_inf and (t0 + tol < inf_end) and (inf_end < t1 - tol):
        edges[1] = inf_end
        edges[2] = t1
        na = 3
    else:
        edges[1] = t1
    sub = 1.0
    if S[LAST] >= 0.0 and t0 - S[LAST] < 48.0 - tol:
        sub = 0.25
    pk = S[PK0:PK0 + 5].copy()
    z = S[ANC0:ANC0 + 6].copy()
    xh = np.empty(5)
    xf = np.empty(5)
    kpd = S[KPD]
    ld = S[LD0:LD0 + N_LES].copy()
    lam, kkpd = P[P_LAM], P[P_KKPD]
    for e in range(na - 1):
        a = edges[e]
        b = edges[e + 1]
        rate = S[RATE] if (has_inf and a < inf_end - tol) else 0.0
        nsub = max(1, int(math.ceil((b - a) / sub - tol)))
        h = (b - a) / nsub
        for _ in range(nsub):
            _propagate(phi, gam, pk, 0.5 * h, rate, xh)
            _propagate(phi, gam, pk, h, rate, xf)
            _anc_step(z, h, xh[3] - pk[3], xf[3] - pk[3], ktr, kcirc, P[P_KIN], slope, P[P_CIRC0], P[P_GAMMA])
            for i in range(5):
                pk[i] = xf[i]
        # tumour (exact)
        dt = b - a
        if kpd > 0.0:
            tau0 = a - S[FIRST]
            rs = kkpd + lam
            fac = kpd * math.exp(-lam * tau0) * (-math.expm1(-rs * dt)) / rs
            for j in range(N_LES):
                ld[j] = ld[j] * math.exp(P[P_KGROW + j] * dt - P[P_KDRUG + j] * fac)
        else:
            for j in range(N_LES):
                ld[j] = ld[j] * math.exp(P[P_KGROW + j] * dt)
        kpd = kpd * math.exp(-kkpd * dt)
    S[T] = t1
    if has_inf and inf_end <= t1 + tol:
        S[RATE] = 0.0
        S[INF_END] = -1.0
    S[PK0:PK0 + 5] = pk
    S[ANC0:ANC0 + 6] = z
    S[KPD] = kpd
    S[LD0:LD0 + N_LES] = ld
    circ = z[4]
    if circ < 0.5:
        S[SEVERE] += 1.0
        S[RUN] += 1.0
        if S[RUN] > S[BESTRUN]:
            S[BESTRUN] = S[RUN]
    else:
        S[RUN] = 0.0
    if circ < S[MINANC]:
        S[MINANC] = circ
    return circ


@nb.njit(cache=True)
def init_state(P):
    S = np.zeros(STATE_DIM)
    ktr, kcirc = P[P_KTR0], P[P_KCIRC]
    p0 = P[P_CIRC0] * kcirc / ktr
    for i in range(5):
        S[ANC0 + i] = p0
    S[ANC0 + 4] = P[P_CIRC0]
    S[ANC0 + 5] = 0.0
    for j in range(N_LES):
        S[LD0 + j] = P[P_LD0 + j]
    S[FIRST] = -1.0
    S[LAST] = -1.0
    S[INF_END] = -1.0
    S[MINANC] = 1e9
    return S


@nb.njit(cache=True)
def course_params(P, occ_ktr, occ_slope, n_doses_given):
    """(ktr, kcirc, slope) for the course after ``n_doses_given`` doses (occasion switch at each dose)."""
    out = np.empty(3)
    if P[P_HASIOV] > 0.5 and n_doses_given > 0:
        k = n_doses_given - 1  # occasion index of the most recent dose
        out[0] = occ_ktr[k]
        out[2] = occ_slope[k]
    else:
        out[0] = P[P_KTR0]
        out[2] = P[P_SLOPE0]
    out[1] = P[P_KCIRC] if P[P_KCIRC_FIXED] > 0.5 else out[0]
    return out


@nb.njit(cache=True)
def administer(S, P, dose):
    S[NDOSE] += 1.0
    amount = dose * P[P_BSA]
    S[RATE] = amount / P[P_INF]
    S[INF_END] = S[T] + P[P_INF]
    S[KPD] += amount
    if P[P_HASDEX] > 0.5:
        S[ANC0 + 5] += P[P_IP0]
    if S[FIRST] < 0.0:
        S[FIRST] = S[T]
    S[LAST] = S[T]


@nb.njit(cache=True)
def advance_days(S, P, phi, gam, occ_ktr, occ_slope, end_day):
    """Advance to ``end_day``; returns nothing (severe days, nadir, runs accumulate in S)."""
    cp = course_params(P, occ_ktr, occ_slope, int(S[NDOSE]))
    while S[T] / 24.0 < end_day - 1e-9:
        _advance_interval(S, P, phi, gam, cp)


@nb.njit(cache=True)
def run_plan(P, phi, gam, occ_ktr, occ_slope, requests, n_req, anc_eps, sigma_anc, horizon, eval_day, cycle,
             hold, max_dose, min_dose, hold_thr, out_doses, out_days):
    """Open-loop plan: request k is used at visit k (a forced hold consumes the visit). Requests beyond n_req are
    holds. Returns (TC, DSN days, n_doses, forced holds, requested holds, nadir, longest severe run days)."""
    S = init_state(P)
    visit_meas = P[P_CIRC0] * math.exp(sigma_anc * anc_eps[0])
    k = 0
    forced = 0
    reqh = 0
    nd = 0
    while True:
        req = requests[k] if k < n_req else 0.0
        req = min(max(req, 0.0), max_dose)
        vd = S[T] / 24.0
        if visit_meas < hold_thr:
            dose = 0.0
            forced += 1
        elif req < min_dose:
            dose = 0.0
            reqh += 1
        else:
            dose = req
        if dose > 0.0:
            administer(S, P, dose)
            out_doses[nd] = dose
            out_days[nd] = vd
            nd += 1
            wait = cycle
        else:
            wait = hold
        final = vd + wait >= horizon - 1e-9
        end = eval_day if final else vd + wait
        advance_days(S, P, phi, gam, occ_ktr, occ_slope, end)
        k += 1
        if final:
            break
        d = int(round(S[T] / 24.0))
        visit_meas = S[ANC0 + 4] * math.exp(sigma_anc * anc_eps[d])
    sld0 = 0.0
    sld = 0.0
    for j in range(N_LES):
        sld0 += P[P_LD0 + j]
        sld += S[LD0 + j]
    return (-math.log(sld / sld0), S[SEVERE] * 0.25, nd, forced, reqh, S[MINANC], S[BESTRUN] * 0.25)


# ------------------------------------------------------------------------------------------------ python API
@dataclass
class PlanResult:
    tc: float
    dsn: float
    n_doses: int
    forced: int
    requested: int
    nadir: float
    longest_run: float
    doses: np.ndarray
    days: np.ndarray


ENV_DEFAULTS = {"horizon": 168.0, "eval_day": 189.0, "cycle": 21.0, "hold": 7.0, "max_dose": 100.0,
                "min_dose": 5.0, "hold_thr": 1.5}


def simulate_plan(fp: FastPatient, requests, anc_eps: np.ndarray | None = None, sigma_anc: float = 0.0,
                  env: dict | None = None) -> PlanResult:
    e = {**ENV_DEFAULTS, **(env or {})}
    req = np.asarray(requests, dtype=np.float64)
    eps = np.zeros(400) if anc_eps is None else np.asarray(anc_eps, dtype=np.float64)
    od, ody = np.zeros(MAX_VISITS), np.zeros(MAX_VISITS)
    r = run_plan(fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, req, len(req), eps, float(sigma_anc),
                 e["horizon"], e["eval_day"], e["cycle"], e["hold"], e["max_dose"], e["min_dose"], e["hold_thr"],
                 od, ody)
    return PlanResult(r[0], r[1], int(r[2]), int(r[3]), int(r[4]), r[5], r[6], od[:int(r[2])], ody[:int(r[2])])


def scan_days() -> list[float]:
    return [h / 24.0 for h in avado_scan_times_hours(200 * 24.0) if h / 24.0 <= 189.0 + 1e-9]


def validate(keys, exp, n_plans: int = 6, seed: int = 0) -> dict:
    """Replica vs ``DosingEnv`` on random open-loop schedules (with holds), clean and noisy measurements."""
    from oncorl.v2rl.env import DosingEnv

    rng = np.random.default_rng(seed)
    env = DosingEnv(exp.env, exp.reward)
    rows = []
    for key in keys:
        fp = fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
        noise = key.noise(exp.noise.master_seed)
        sig = noise.level.anc_log_sd
        for _ in range(n_plans):
            req = np.where(rng.random(MAX_VISITS) < 0.15, 0.0, rng.uniform(5, 100, MAX_VISITS))
            fr = simulate_plan(fp, req, noise._anc_eps, sig)
            env.reset(key.draw, key.anc_set, noise)
            done, k = False, 0
            while not done:
                _, _, done, info = env.step(float(req[k]) if k < len(req) else 0.0)
                k += 1
            out = env.outcome()
            rows.append({"patient_id": key.draw.patient_id, "anc_set": key.anc_set, "noise": noise.level.name,
                         "d_tc": abs(fr.tc - out["tumour_control"]), "d_dsn": abs(fr.dsn - out["dsn_days"]),
                         "d_nadir": abs(fr.nadir - out["anc_nadir"]), "same_doses": fr.n_doses == out["n_doses"],
                         "same_forced": fr.forced == out["forced_holds"],
                         "d_cum": abs(fr.doses.sum() - out["cum_dose"])})
    return rows


def env_anc(env) -> float:
    return float(env.sim._s.anc[IDX_CIRC])


# ------------------------------------------------------------------------------------------------ closed-loop rules
RULE_TITRATE, RULE_NADIR = 0, 1


@nb.njit(cache=True)
def run_rule(P, phi, gam, occ_ktr, occ_slope, rule, prm, anc_eps, lab_u, sigma_anc, p_miss, horizon, eval_day,
             cycle, hold, max_dose, min_dose, hold_thr):
    """Closed-loop rule on measured labs (visit draw never missing; interim draws on days 7 and 14 of a course may be
    missing). The course record holds the measured draws since the last dose, as ``MeasuredView.course_measured``.

    rule 0 (titrate): prm = (start, down, up, floor, theta): after each course, any draw < 0.5 -> down; else all
      draws >= theta -> up (theta = 1.0 reproduces ``ANCTitrate``).
    rule 1 (nadir-proportional): prm = (start, target, beta, floor, unused): next = dose * (target / min draw)^beta.
    Returns (TC, DSN, n_doses, forced, requested holds, cum dose, nadir, longest run days)."""
    S = init_state(P)
    course = np.zeros(64)
    nc = 0
    v0 = P[P_CIRC0] * math.exp(sigma_anc * anc_eps[0])
    course[nc] = v0
    nc += 1
    visit_meas = v0
    dose_level = prm[0]
    evaluated = 0
    forced = 0
    reqh = 0
    cum = 0.0
    while True:
        n = int(S[NDOSE])
        if n > 0 and evaluated < n:
            if rule == 0:
                anylow = False
                allhigh = nc > 0
                for i in range(nc):
                    if course[i] < 0.5:
                        anylow = True
                    if course[i] < prm[4]:
                        allhigh = False
                if anylow:
                    dose_level = max(prm[3], dose_level - prm[1])
                elif allhigh:
                    dose_level = min(max_dose, dose_level + prm[2])
            else:
                if nc > 0:
                    m = 1e9
                    for i in range(nc):
                        m = min(m, course[i])
                    dose_level = min(max_dose, max(prm[3], dose_level * (prm[1] / max(m, 1e-3)) ** prm[2]))
            evaluated = n
        req = dose_level
        vd = S[T] / 24.0
        if visit_meas < hold_thr:
            dose = 0.0
            forced += 1
        elif req < min_dose:
            dose = 0.0
            reqh += 1
        else:
            dose = req
        if dose > 0.0:
            administer(S, P, dose)
            cum += dose
            nc = 0
            wait = cycle
        else:
            wait = hold
        final = vd + wait >= horizon - 1e-9
        end = eval_day if final else vd + wait
        cp = course_params(P, occ_ktr, occ_slope, int(S[NDOSE]))
        while S[T] / 24.0 < end - 1e-9:
            _advance_interval(S, P, phi, gam, cp)
            if dose > 0.0:
                td = S[T] / 24.0
                for ld in (7.0, 14.0):
                    if abs(td - (vd + ld)) < 1e-9 and ld < wait:
                        di = int(round(td))
                        if lab_u[di] >= p_miss:
                            course[nc] = S[ANC0 + 4] * math.exp(sigma_anc * anc_eps[di])
                            nc += 1
        if final:
            break
        d = int(round(S[T] / 24.0))
        visit_meas = S[ANC0 + 4] * math.exp(sigma_anc * anc_eps[d])
        course[nc] = visit_meas
        nc += 1
    sld0 = 0.0
    sld = 0.0
    for j in range(N_LES):
        sld0 += P[P_LD0 + j]
        sld += S[LD0 + j]
    return (-math.log(sld / sld0), S[SEVERE] * 0.25, int(S[NDOSE]), forced, reqh, cum, S[MINANC], S[BESTRUN] * 0.25)


def simulate_rule(fp: FastPatient, rule: int, prm, noise=None, env: dict | None = None) -> dict:
    e = {**ENV_DEFAULTS, **(env or {})}
    if noise is None:
        eps, u, sig, pm = np.zeros(400), np.ones(400), 0.0, 0.0
    else:
        eps, u, sig, pm = noise._anc_eps, noise._lab_u, noise.level.anc_log_sd, noise.level.p_lab_missing
    r = run_rule(fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, int(rule), np.asarray(prm, float), eps, u, float(sig),
                 float(pm), e["horizon"], e["eval_day"], e["cycle"], e["hold"], e["max_dose"], e["min_dose"],
                 e["hold_thr"])
    return {"tumour_control": r[0], "dsn_days": r[1], "n_doses": r[2], "forced_holds": r[3],
            "requested_holds": r[4], "cum_dose": r[5], "anc_nadir": r[6], "longest_severe_run_days": r[7],
            "prolonged_severe": float(r[7] > 7.0)}


# ------------------------------------------------------------------------------------------------ planning helpers
@nb.njit(cache=True)
def run_from_state(S0, P, phi, gam, occ_ktr, occ_slope, requests, n_req, horizon, eval_day, cycle, hold, max_dose,
                   min_dose, hold_thr):
    """Open-loop continuation from a visit at S0[T] (forced holds use the state's true ANC; no measurement noise).
    Returns (TC relative to the patient's baseline lesions, total DSN including S0's past severe days)."""
    S = S0.copy()
    k = 0
    while True:
        req = requests[k] if k < n_req else 0.0
        vd = S[T] / 24.0
        if S[ANC0 + 4] < hold_thr:
            dose = 0.0
        elif req < min_dose:
            dose = 0.0
        else:
            dose = min(req, max_dose)
        if dose > 0.0:
            administer(S, P, dose)
            wait = cycle
        else:
            wait = hold
        final = vd + wait >= horizon - 1e-9
        end = eval_day if final else vd + wait
        advance_days(S, P, phi, gam, occ_ktr, occ_slope, end)
        k += 1
        if final:
            break
    sld0 = 0.0
    sld = 0.0
    for j in range(N_LES):
        sld0 += P[P_LD0 + j]
        sld += S[LD0 + j]
    return -math.log(sld / sld0), S[SEVERE] * 0.25


def anc_now(S) -> float:
    return float(S[ANC0 + 4])


def sld_rel(S, fp) -> float:
    return float(S[LD0:LD0 + N_LES].sum() / fp.p[P_LD0:P_LD0 + N_LES].sum())
