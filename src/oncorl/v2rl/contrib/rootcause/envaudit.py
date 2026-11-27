"""Phase 1.1: environment, reward, replay and adapter audit (research only; simulated patients).

Checks (each returns a table; ``run`` writes them to ``results/studies/root_cause/environment``):

* ``integration_accuracy``: production simulator vs the implicit Radau reference (rtol 1e-11) on individual patients
  with realistic 8-dose schedules: maximum ANC error and whether any 6-hour severe-neutropenia indicator flips.
* ``pk_mass_balance``: after a long washout, eliminated amount = administered amount and AUC = amount / CL.
* ``steady_state``: without dosing the ANC and lesion dynamics stay at their initial values (ANC) / grow at kgrow.
* ``tumour_closed_form``: the end-of-course lesion sizes equal the analytic expression in which each dose's log-kill
  is linear in dose: log LD_j(T) = log LD0_j + kgrow_j T - kdrug_j BSA sum_i d_i W(tau_i), with
  W(tau_i) = exp(-lam (tau_i - tau_1)) (1 - exp(-(kKPD + lam)(T - tau_i))) / (kKPD + lam).
* ``reward_identities``: on stored evaluation visits of every arm, the per-transition tumour increments telescope
  to -log(SLD189/SLD0) and the severe days sum to the episode DSN.
* ``cross_arm_replay``: executed requests recorded by every architecture's evaluation (rule, LXn, SAC, MASAC, MAn,
  A1, C1) are replayed through a bare ``DosingEnv`` (and the replica): the same requests give the same outcomes, so no
  adapter alters the environment.
* ``replay_integrity``: training buffers of every new arm: per-episode sums equal the logged training outcomes,
  exactly one terminal per episode, discount 1, executed-action encoding, next_obs continuity, holds consistent.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.evaluation.plan import historical_patient_set

from . import fastsim as F

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/environment")


def _exp():
    return load_experiment(BASE)


def _key_index(exp, source: str, noise: str) -> dict:
    return {(k.draw.patient_id, k.anc_set): k for k in historical_patient_set(source, exp).keys(exp, noise)}


# ------------------------------------------------------------------------------------------------ numerics
def integration_accuracy(n_patients: int = 10, source: str = "confirm") -> pd.DataFrame:
    from oncorl.pmx import PharmacometricSimulator, SimulatorConfig
    from oncorl.pmx import population as pop
    from oncorl.pmx.reference import reference_solution

    exp = _exp()
    keys = historical_patient_set(source, exp).keys(exp, "clean")[: 4 * n_patients]
    rng = np.random.default_rng(1)
    rows = []
    for key in keys:
        ind = pop.individualize(key.draw, key.anc_set, circ0_scenario=exp.env.ozawa_circ0)
        cfg = SimulatorConfig(anc_set=key.anc_set, scan_noise=False)
        doses = [(21.0 * 24 * i, float(rng.uniform(40, 100))) for i in range(8)]
        sim = PharmacometricSimulator(cfg, patient=ind)
        anc_p, k = [], 0
        while sim.time_h < 189 * 24 - 1e-9:
            if k < len(doses) and abs(sim.time_h - doses[k][0]) < 1e-9:
                sim.administer(doses[k][1])
                k += 1
            anc_p.append(sim.advance().anc)
        ref = reference_solution(cfg, doses, 189 * 24.0, patient=ind)
        anc_r = np.asarray(ref["anc"])[1:]
        anc_p = np.asarray(anc_p)
        rows.append({"patient_id": key.draw.patient_id, "anc_set": key.anc_set,
                     "max_abs_err": float(np.max(np.abs(anc_p - anc_r))),
                     "max_rel_err": float(np.max(np.abs(anc_p - anc_r) / anc_r)),
                     "severe_flips": int(np.sum((anc_p < 0.5) != (anc_r < 0.5))),
                     "dsn_prod": float((anc_p < 0.5).sum() * 0.25), "dsn_ref": float((anc_r < 0.5).sum() * 0.25),
                     "min_anc": float(anc_r.min())})
    return pd.DataFrame(rows)


def pk_mass_balance() -> pd.DataFrame:
    from oncorl.pmx.parameters import OZAWA_2007_PK
    from oncorl.pmx.pk import IDX_AUC, IDX_ELIM, ThreeCompartmentPK

    rows = []
    for cl, v1 in ((float(OZAWA_2007_PK.cl.value), float(OZAWA_2007_PK.v1.value)), (20.0, 4.0), (60.0, 12.0)):
        pk = ThreeCompartmentPK(cl=cl, v1=v1)
        amount = 164.0
        x = pk.propagate(pk.initial_state(), 1.0, amount)  # 1-h infusion
        for _ in range(2000):  # 2000 h washout
            x = pk.propagate(x, 1.0, 0.0)
        rows.append({"cl": cl, "v1": v1, "eliminated_over_amount": float(x[IDX_ELIM] / amount),
                     "auc_times_cl_over_amount": float(x[IDX_AUC] * cl / amount),
                     "residual_in_body": float(pk.amount_in_body(x))})
    return pd.DataFrame(rows)


def steady_state(n: int = 8) -> pd.DataFrame:
    exp = _exp()
    rows = []
    for key in historical_patient_set("confirm", exp).keys(exp, "clean")[:n]:
        fp = F.fast_patient(key.draw, key.anc_set)
        r = F.simulate_plan(fp, np.zeros(F.MAX_VISITS))
        p = fp.p
        expected_tc = -math.log(sum(p[F.P_LD0 + j] * math.exp(p[F.P_KGROW + j] * 189 * 24) for j in range(3)) /
                                sum(p[F.P_LD0 + j] for j in range(3)))
        rows.append({"patient_id": key.draw.patient_id, "anc_set": key.anc_set, "dsn": r.dsn,
                     "nadir_over_circ0": r.nadir / p[F.P_CIRC0], "tc": r.tc, "tc_expected_growth": expected_tc})
    return pd.DataFrame(rows)


def closed_form_tc(fp: F.FastPatient, doses, days, horizon_day: float = 189.0) -> float:
    """Analytic tumour control for doses (mg/m2) given at ``days``: log-kill linear in each dose."""
    p = fp.p
    lam, kk, bsa = p[F.P_LAM], p[F.P_KKPD], p[F.P_BSA]
    T = horizon_day * 24.0
    sld0 = sum(p[F.P_LD0 + j] for j in range(3))
    sld = 0.0
    tau1 = days[0] * 24.0 if len(days) else 0.0
    for j in range(3):
        kill = 0.0
        for d, dy in zip(doses, days):
            ti = dy * 24.0
            kill += d * bsa * math.exp(-lam * (ti - tau1)) * (-math.expm1(-(kk + lam) * (T - ti))) / (kk + lam)
        sld += p[F.P_LD0 + j] * math.exp(p[F.P_KGROW + j] * T - p[F.P_KDRUG + j] * kill)
    return -math.log(sld / sld0)


def tumour_closed_form(n: int = 24, plans: int = 5) -> pd.DataFrame:
    exp = _exp()
    rng = np.random.default_rng(2)
    rows = []
    for key in historical_patient_set("confirm", exp).keys(exp, "clean")[:n]:
        fp = F.fast_patient(key.draw, key.anc_set)
        for _ in range(plans):
            req = np.where(rng.random(F.MAX_VISITS) < 0.2, 0.0, rng.uniform(5, 100, F.MAX_VISITS))
            r = F.simulate_plan(fp, req)
            rows.append({"patient_id": key.draw.patient_id, "anc_set": key.anc_set, "tc_sim": r.tc,
                         "tc_closed_form": closed_form_tc(fp, r.doses, r.days), "n_doses": r.n_doses})
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df.tc_sim - df.tc_closed_form).abs()
    return df


# ------------------------------------------------------------------------------------------------ rewards
EVAL_PARTS = {
    "rule_and_A1_C1": Path("results/v2rl/structured_critic/online/eval"),
    "LXn": Path("results/studies/lexmarl_k10/eval_parts/lex_noise"),
    "MAn": Path("results/studies/lexmarl_k10/eval_parts/lmatd3_noise"),
}


def _study_parts() -> dict:
    out = dict(EVAL_PARTS)
    for g in ("s1_lex_sac_stage3", "s3_lex_masac_stage3"):
        out[g] = Path(f"results/studies/sac_full_scale/eval/{g}/seed_0")
    return out


def _load(part: Path, groups=None):
    ep = pd.read_csv(part / "episodes.csv")
    vis = pd.read_csv(part / "visits.csv.gz", low_memory=False,
                      usecols=lambda c: c in {"policy", "group", "source", "noise", "patient_id", "anc_set", "visit",
                                              "request", "dose", "held", "hold_reason", "tumour_r", "cost",
                                              "severe_days"})
    if groups is not None:
        ep, vis = ep[ep.group.isin(groups)], vis[vis.group.isin(groups)]
    return ep, vis


def reward_identities() -> pd.DataFrame:
    rows = []
    for name, part in _study_parts().items():
        groups = ["tuned_titrate_k10", "td3_clean_k10", "matd3_seq-adj20_clean_k10"] if name == "rule_and_A1_C1" \
            else None
        ep, vis = _load(part, groups)
        key = ["policy", "source", "noise", "patient_id", "anc_set"]
        s = vis.groupby(key).agg(tum=("tumour_r", "sum"), sev=("severe_days", "sum"),
                                 cost=("cost", "sum")).reset_index()
        m = ep.merge(s, on=key)
        rows.append({"part": name, "episodes": len(m),
                     "max_abs_tumour_telescoping_error": float((m.tum - m.tumour_control).abs().max()),
                     "max_abs_dsn_error": float((m.sev - m.dsn_days).abs().max()),
                     "max_abs_cost_unit_error": float((m.cost * 7.0 - m.dsn_days).abs().max())})
    return pd.DataFrame(rows)


def cross_arm_replay(per_arm: int = 30) -> pd.DataFrame:
    """Replay recorded requests of each architecture through a bare DosingEnv and through the replica."""
    from oncorl.v2rl.env import DosingEnv

    exp = _exp()
    env = DosingEnv(exp.env, exp.reward)
    rows = []
    rng = np.random.default_rng(3)
    for name, part in _study_parts().items():
        ep, vis = _load(part, ["tuned_titrate_k10", "td3_clean_k10", "matd3_seq-adj20_clean_k10"]
                        if name == "rule_and_A1_C1" else None)
        ep = ep[ep.source.isin(["report", "confirm"])]
        idx = {}
        pick = ep.iloc[rng.choice(len(ep), min(per_arm * 3 if name == "rule_and_A1_C1" else per_arm, len(ep)),
                                  replace=False)]
        for _, e in pick.iterrows():
            ck = (e["source"], e["noise"])
            if ck not in idx:
                idx[ck] = _key_index(exp, *ck)
            key = idx[ck][(e["patient_id"], e["anc_set"])]
            v = vis[(vis.policy == e["policy"]) & (vis.source == e["source"]) & (vis.noise == e["noise"]) &
                    (vis.patient_id == e["patient_id"]) & (vis.anc_set == e["anc_set"])].sort_values("visit")
            req = v.request.to_numpy(float)
            noise = key.noise(exp.noise.master_seed)
            env.reset(key.draw, key.anc_set, noise)
            done, k = False, 0
            while not done:
                _, _, done, _ = env.step(float(req[k]))
                k += 1
            out = env.outcome()
            fr = F.simulate_plan(F.fast_patient(key.draw, key.anc_set), req, noise._anc_eps, noise.level.anc_log_sd)
            rows.append({"part": name, "group": e["group"], "noise": e["noise"], "visits": len(v), "replayed_visits": k,
                         "d_tc_env": abs(out["tumour_control"] - e["tumour_control"]),
                         "d_dsn_env": abs(out["dsn_days"] - e["dsn_days"]),
                         "d_tc_replica": abs(fr.tc - e["tumour_control"]), "d_dsn_replica": abs(fr.dsn - e["dsn_days"]),
                         "same_forced": int(out["forced_holds"]) == int(e["forced_holds"])})
    return pd.DataFrame(rows)


def replay_integrity() -> pd.DataFrame:
    runs = {"SAC": Path("results/studies/sac_full_scale/runs/s1_lex_sac_stage3"),
            "MASAC": Path("results/studies/sac_full_scale/runs/s3_lex_masac_stage3"),
            "LXn": Path("results/studies/lexmarl_k10/runs/lex_noise_k10"),
            "MAn": Path("results/studies/lexmarl_k10/runs/lmatd3_noise_k10")}
    rows = []
    for lab, d in runs.items():
        for s in range(5):
            f = d / f"seed_{s}" / "last_buffer.npz"
            if not f.exists():
                continue
            b = np.load(f)
            n = int(b["size"])
            done = b["done"][:n, 0] > 0.5
            ends = np.flatnonzero(done)
            starts = np.r_[0, ends[:-1] + 1]
            tum = np.add.reduceat(b["tumour"][:n, 0].astype(float), starts)
            cost = np.add.reduceat(b["cost"][:n, 0].astype(float), starts)
            e = pd.read_csv(d / f"seed_{s}" / "episodes.csv")
            m = min(len(ends), len(e))
            cont = np.ones(n, bool)
            cont[ends] = False
            nxt_ok = np.allclose(b["next_obs"][:n - 1][cont[:n - 1]], b["obs"][1:n][cont[:n - 1]])
            a_exec = b["a_exec"][:n, 0].astype(float)
            dose = b["dose"][:n, 0].astype(float)
            req = 50.0 * (a_exec + 1.0)
            given = dose > 0
            rows.append({"arm": lab, "seed": s, "transitions": n, "episodes_in_buffer": len(ends),
                         "episodes_logged": len(e),
                         "max_tumour_sum_err": float(np.max(np.abs(tum[:m] - e.tumour_control.to_numpy()[:m]))),
                         "max_dsn_sum_err": float(np.max(np.abs(7.0 * cost[:m] - e.dsn_days.to_numpy()[:m]))),
                         "discount_all_one": bool(np.all(np.abs(b["discount"][:n] - 1.0) < 1e-6)),
                         "next_obs_continuity": bool(nxt_ok),
                         "dose_equals_request_when_given": float(np.max(np.abs(dose[given] - req[given])))
                         if given.any() else 0.0,
                         "share_request_ge5_but_held": float(np.mean((req >= 5.0) & ~given)),
                         "share_request_lt5": float(np.mean(req < 5.0))})
    return pd.DataFrame(rows)


def run(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, fn in (("pk_mass_balance", pk_mass_balance), ("steady_state", steady_state),
                     ("tumour_closed_form", tumour_closed_form), ("reward_identities", reward_identities),
                     ("replay_integrity", replay_integrity), ("cross_arm_replay", cross_arm_replay),
                     ("integration_accuracy", integration_accuracy)):
        df = fn()
        df.to_csv(out / f"{name}.csv", index=False)
        res[name] = df
        print(name, len(df), flush=True)
    exp = _exp()
    keys = historical_patient_set("confirm", exp).keys(exp, "clean")[:40] + \
        historical_patient_set("confirm", exp).keys(exp, "medium")[40:80]
    v = pd.DataFrame(F.validate(keys, exp, n_plans=3))
    v.to_csv(out / "replica_validation.csv", index=False)
    res["replica_validation"] = v
    return res
