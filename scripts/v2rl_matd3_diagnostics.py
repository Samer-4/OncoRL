#!/usr/bin/env python
"""MATD3-vs-TD3 failure diagnostics on EXISTING checkpoints (research only; no training, no model changes).

    python scripts/v2rl_matd3_diagnostics.py replay  --out results/v2rl/history_k10/diagnostics --workers 7
    python scripts/v2rl_matd3_diagnostics.py analyze --out results/v2rl/history_k10/diagnostics

``replay`` deterministically re-runs the ALREADY-EVALUATED validation episodes (patients 100-199 x 4 ANC models, clean
and medium, best.pt of arms A-D, seeds 0-4) with the same keys, noise seeds and policies as
``v2rl_study.py history-evaluate``. It records what the saved visit table did not keep:

* the full observation vector each policy saw;
* for medium-noise visits, two "shadow" observations of the SAME state:
  * ``den``: every measured value replaced by its true value, with missing values left missing;
  * ``full``: every value true and nothing missing, i.e. what a clean observer would have seen at that state.
  These feed only the analysis (network forward passes). The policy always acts on its real observation;
* true and measured ANC minima since the last dose, which separate hidden from observed severe courses.

The replay is checked visit-by-visit against the saved ``eval/visits.csv.gz`` (request, dose, severe days). It never
touches the test cohort, the simulator equations or any network weight.

``extras`` adds saved-data tables (coordination, actions, high-risk subgroup, replay coverage) and critic probes.
``analyze`` runs forward and backward passes of the saved actors and critics on those states (and on each run's own
``last_buffer.npz`` replay states) and writes CSV tables to ``<out>/``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import report_keys
from oncorl.v2rl.env import DT_DAYS, DosingEnv
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import AgentPolicy
from oncorl.v2rl.rollout import run_episode

CFG = "configs/v2rl/pilot.yaml"
RUNS = {
    "A TD3": "results/v2rl/pilot/td3_clean_k10",
    "B TD3-history": "results/v2rl/history_k10/td3-hist_clean_k10",
    "C MATD3": "results/v2rl/pilot/matd3-hard_min_clean_k10",
    "D MATD3-history": "results/v2rl/history_k10/matd3-hard_min-hist_clean_k10",
}
GROUP = {"A TD3": "td3_clean_k10", "B TD3-history": "td3-hist_clean_k10", "C MATD3": "matd3-hard_min_clean_k10",
         "D MATD3-history": "matd3-hard_min-hist_clean_k10"}
SEEDS = (0, 1, 2, 3, 4)


# ------------------------------------------------------------------------------------------------ replay helpers
def true_anc(env: DosingEnv, day: float) -> float:
    """True ANC at a lab day. The simulator series holds 6-hourly values after t = 0 (element k is at (k+1)·DT)."""
    k = int(round(day / DT_DAYS)) - 1
    return float(env.anc0_true if k < 0 else env.anc_true_series[k])


def _courses_with_severe_true(env: DosingEnv, labs_value) -> int:
    """Recount closed courses with any (shadow) measured draw < severe. A course started on dose day d_k holds the
    draws dated in (d_k, d_{k+1}]."""
    days = [d for d, _ in env.doses]
    n = 0
    for a, b in zip(days[:-1], days[1:]):
        vals = [labs_value[i] for i, lab in enumerate(env.labs) if a + 1e-9 < lab.day <= b + 1e-9]
        n += any(v is not None and v < env.reward_spec.severe_anc for v in vals)
    return n


def shadow_observation(env: DosingEnv, layout: str, fill_missing: bool) -> np.ndarray:
    """Observation of the current state with true labs and scans (missing kept missing unless ``fill_missing``).
    The environment is restored exactly afterwards."""
    labs_saved = [lab.value for lab in env.labs]
    saved = (env.scans, env.t0_obs, env.anc0_obs, env.courses_with_severe,
             env.course.predose_anc, None if env.prev_course is None else env.prev_course.predose_anc)
    try:
        for lab in env.labs:
            if lab.value is not None or fill_missing:
                lab.value = true_anc(env, lab.day)
        env.scans = [(d, tr, tr if (o is not None or fill_missing) else None) for d, tr, o in env.scans]
        env.t0_obs = float(env.scans[0][2])
        env.anc0_obs = true_anc(env, 0.0)
        if env.course.start_day is not None:
            env.course.predose_anc = true_anc(env, env.course.start_day)
        if env.prev_course is not None and env.prev_course.start_day is not None:
            env.prev_course.predose_anc = true_anc(env, env.prev_course.start_day)
        env.courses_with_severe = _courses_with_severe_true(env, [lab.value for lab in env.labs])
        return env.observation(layout)
    finally:
        for lab, v in zip(env.labs, labs_saved):
            lab.value = v
        (env.scans, env.t0_obs, env.anc0_obs, env.courses_with_severe, env.course.predose_anc, prev) = saved
        if env.prev_course is not None:
            env.prev_course.predose_anc = prev


class RecordingPolicy(AgentPolicy):
    def __init__(self, learner, name: str):
        super().__init__(learner, name)
        self.rows: list[dict] = []

    def reset(self) -> None:
        self.rows = []

    def act(self, env):
        lay = self.learner.layout.name
        rec = {"obs": env.observation(lay)}
        if env.noise.level.name != "clean":
            rec["den"] = shadow_observation(env, lay, fill_missing=False)
            rec["full"] = shadow_observation(env, lay, fill_missing=True)
        # since the last dose (the current course): true and measured ANC minima, true severe days
        if env.doses:
            d0 = env.doses[-1][0]
            k0 = int(round(d0 / DT_DAYS))
            ser = np.asarray(env.anc_true_series[k0:], float)
            rec["true_min_course"] = float(ser.min()) if ser.size else float("nan")
            rec["true_nadir_day_course"] = float((np.argmin(ser) + 1) * DT_DAYS) if ser.size else float("nan")
            rec["true_severe_days_course"] = float((ser < env.reward_spec.severe_anc).sum() * DT_DAYS)
            m = env.course.measured()
            rec["meas_min_course"] = float(min(m)) if m else float("nan")
            rec["n_interim_missing"] = sum(d.value is None for d in env.course.draws if d.interim)
        self.rows.append(rec)
        return super().act(env)


_LEARNERS: dict = {}


def _work(task):
    arm, seed, noise, idx = task
    exp = load_experiment(CFG)
    key = report_keys(exp, noise)[idx]
    path = Path(RUNS[arm]) / f"seed_{seed}" / "best.pt"
    if path not in _LEARNERS:
        _LEARNERS[path] = load_learner(path)
    pol = RecordingPolicy(_LEARNERS[path], f"{arm}/seed_{seed}")
    env = DosingEnv(exp.env, exp.reward)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    meta = []
    for v, r in zip(visits, pol.rows):
        meta.append({"arm": arm, "seed": seed, "noise": noise, "patient_id": out["patient_id"],
                     "anc_set": out["anc_set"], **{k: v[k] for k in ("visit", "visit_day", "oncology_proposal",
                                                                      "ceiling", "request", "dose", "held",
                                                                      "hold_reason", "severe_days", "tumour_r",
                                                                      "cost", "anc_visit_measured")},
                     **{k: r.get(k, np.nan) for k in ("true_min_course", "true_nadir_day_course",
                                                      "true_severe_days_course", "meas_min_course",
                                                      "n_interim_missing")}})
    obs = np.stack([r["obs"] for r in pol.rows])
    den = np.stack([r["den"] for r in pol.rows]) if noise != "clean" else None
    full = np.stack([r["full"] for r in pol.rows]) if noise != "clean" else None
    return meta, obs, den, full


def cmd_replay(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(CFG)
    n = len(report_keys(exp, "clean"))
    tasks = [(arm, s, nz, i) for arm in RUNS for s in SEEDS for nz in ("clean", "medium") for i in range(n)]
    if a.limit:
        tasks = [t for t in tasks if t[3] < a.limit]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_work, tasks, chunksize=8)
    meta = pd.DataFrame([m for r in res for m in r[0]])
    for arm in RUNS:
        sel = [r for t, r in zip(tasks, res) if t[0] == arm]
        np.savez_compressed(out / f"obs_{GROUP[arm]}.npz", obs=np.concatenate([r[1] for r in sel]),
                            **({"den": np.concatenate([r[2] if r[2] is not None else np.full_like(r[1], np.nan)
                                                       for r in sel]),
                                "full": np.concatenate([r[3] if r[3] is not None else np.full_like(r[1], np.nan)
                                                        for r in sel])}))
    meta["row"] = meta.groupby("arm").cumcount()
    meta.to_csv(out / "replay_visits.csv.gz", index=False)
    # ---- verification against the saved evaluation
    saved = pd.read_csv(Path(a.eval) / "visits.csv.gz", low_memory=False)
    saved = saved[(saved.source == "report") & saved.group.isin(GROUP.values())].copy()
    saved["seed"] = saved.policy.str.extract(r"seed_(\d+)")[0].astype(int)
    saved["arm"] = saved.group.map({g: k for k, g in GROUP.items()})
    keys = ["arm", "seed", "noise", "patient_id", "anc_set", "visit"]
    j = meta.merge(saved[keys + ["request", "dose", "severe_days"]], on=keys, how="outer", suffixes=("", "_saved"),
                   indicator=True)
    if a.limit:
        j = j[j._merge != "right_only"]
    rep = {"rows_replay": int(len(meta)), "rows_matched": int((j._merge == "both").sum()),
           "rows_unmatched": int((j._merge != "both").sum())}
    both = j[j._merge == "both"]
    for c in ("request", "dose", "severe_days"):
        rep[f"max_abs_diff_{c}"] = float((both[c] - both[f"{c}_saved"]).abs().max())
    # shadow self-check: on clean visits the full-clean shadow must equal the real observation (computed in analyze)
    (out / "replay_check.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


# ------------------------------------------------------------------------------------------------ analyze
MISSING_FLAGS = ("tox_missing_frac_course", "onc_last_scan_missing")
TO_MG = 50.0  # one normalised action unit = 50 mg/m^2


def susceptibility(eval_dir: Path) -> pd.DataFrame:
    """Policy-independent susceptibility: DSN under fixed 100 mg/m^2 on the same patient x ANC model (clean)."""
    ep = pd.read_csv(eval_dir / "episodes.csv", low_memory=False)
    f = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(
        ["patient_id", "anc_set"]).dsn_days
    return pd.DataFrame({"susc": f, "tert": pd.qcut(f.rank(method="first"), 3, labels=["low", "mid", "high"])})


def network_terms(lr, obs: np.ndarray) -> dict[str, np.ndarray]:
    """Actor outputs and critic-1 partials at (o, π(o)), the point where the actor update evaluates them.

    MATD3 (critic input raw_and_min): Q(o, a_O, a_X, m) with m = min(a_O, a_X) treated as its own input, so
      g_O = ∂Q/∂a_O (raw channel), g_X = ∂Q/∂a_X (raw channel), g_m = ∂Q/∂m;
      the actor-update gradient under the hard-min is G_O = g_O + g_m·w_O, G_X = g_X + g_m·w_X with w = 1 for the
      binding (smaller) proposal, 0 otherwise and 0.5 each at an exact tie (torch.minimum convention);
      the critic's executed-dose gradient E = g_m + g_<binding>: the value change for moving the executed dose.
    The environment ignores the non-binding proposal locally, so its whole gradient G = g_<non-binding> is credit
    the environment does not pay ("misleading"); a saturated tanh (|a| > 0.99) makes the parameter gradient ~0
    ("zero").
    """
    o = torch.as_tensor(obs, dtype=torch.float32)
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        u = torch.cat([a.net(o.index_select(-1, a.index)) for a in lr.actors], dim=-1)
        acts = torch.tanh(u)
    out["u"], out["a"] = u.numpy(), acts.numpy()
    if lr.n_actions == 1:
        a = acts.clone().requires_grad_(True)
        x = torch.cat([o, a], -1)
        q1 = lr.critic1(x)
        (g,) = torch.autograd.grad(q1.sum(), (a,))
        with torch.no_grad():
            out["q2"] = lr.critic2(x)[:, 0].numpy()
        out.update(q1=q1.detach()[:, 0].numpy(), E=g[:, 0].numpy())
        return out
    if lr.spec.critic_input != "raw_and_min":
        raise ValueError("diagnostic written for the raw_and_min critic")
    a_o = acts[:, :1].clone().requires_grad_(True)
    a_x = acts[:, 1:2].clone().requires_grad_(True)
    m = torch.minimum(acts[:, :1], acts[:, 1:2]).clone().requires_grad_(True)
    q1 = lr.critic1(torch.cat([o, a_o, a_x, m], -1))
    g_o, g_x, g_m = (t[:, 0].numpy() for t in torch.autograd.grad(q1.sum(), (a_o, a_x, m)))
    ao, ax = acts[:, 0].numpy(), acts[:, 1].numpy()
    w_o = np.where(ao < ax, 1.0, np.where(ao == ax, 0.5, 0.0))
    with torch.no_grad():
        out["q2"] = lr.critic2(torch.cat([o, acts[:, :1], acts[:, 1:2], m.detach()], -1))[:, 0].numpy()
        # phantom value: move the NON-binding proposal to 0.5 mg above the binding one, executed dose unchanged
        bind = torch.minimum(acts[:, :1], acts[:, 1:2])
        near = (bind + 0.01).clamp(max=1.0)
        onc_bind = acts[:, :1] < acts[:, 1:2]
        a_o2 = torch.where(onc_bind, acts[:, :1], near)
        a_x2 = torch.where(onc_bind, near, acts[:, 1:2])
        q_ph = lr.critic1(torch.cat([o, a_o2, a_x2, bind], -1))[:, 0].numpy()
    out.update(q1=q1.detach()[:, 0].numpy(), g_O=g_o, g_X=g_x, g_m=g_m, w_O=w_o,
               G_O=g_o + g_m * w_o, G_X=g_x + g_m * (1.0 - w_o),
               E=g_m + np.where(w_o == 1.0, g_o, np.where(w_o == 0.0, g_x, 0.5 * (g_o + g_x))),
               phantom=q_ph - q1.detach()[:, 0].numpy())
    return out


def exec_dose(lr, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        a = lr.actions(torch.as_tensor(obs, dtype=torch.float32)).numpy()
    return lr.to_dose(a.min(axis=1))


def _frac(x) -> float:
    x = np.asarray(x)
    return float(x.mean()) if x.size else float("nan")


def grad_summary(t: dict, mask: np.ndarray, matd3: bool) -> dict:
    """Aggregate network terms over the states in ``mask``. Gradients are reported per +10 mg (×0.2)."""
    s = 0.2
    r = {"n_states": int(mask.sum())}
    E = t["E"][mask]
    r.update(E_mean_per10mg=float(E.mean() * s), E_abs_per10mg=float(np.abs(E).mean() * s),
             frac_E_positive=_frac(E > 0))
    if not matd3:
        a = t["a"][mask, 0]
        r.update(frac_sat=_frac(np.abs(a) > 0.99), frac_at_max=_frac(a > 0.99))
        return r
    ao, ax, w = t["a"][mask, 0], t["a"][mask, 1], t["w_O"][mask]
    onc_b, tox_b = w == 1.0, w == 0.0
    r.update(frac_onc_binds=_frac(onc_b), frac_tox_binds=_frac(tox_b), frac_tie=_frac(w == 0.5),
             mean_gap_mg=float(np.abs(ao - ax).mean() * TO_MG),
             frac_onc_at_max=_frac(ao > 0.99), frac_tox_at_max=_frac(ax > 0.99),
             frac_onc_sat=_frac(np.abs(ao) > 0.99), frac_tox_sat=_frac(np.abs(ax) > 0.99))
    gO, gX, gm = t["g_O"][mask], t["g_X"][mask], t["g_m"][mask]
    r.update(g_m_abs_per10mg=float(np.abs(gm).mean() * s))
    # binding actor: its gradient equals E; non-binding: its raw-channel gradient (misleading)
    nb_raw = np.where(onc_b, gX, gO)
    nb_valid = ~(w == 0.5)
    r.update(nonbinding_abs_per10mg=float(np.abs(nb_raw[nb_valid]).mean() * s) if nb_valid.any() else np.nan,
             ratio_nonbinding_to_exec=float(np.abs(nb_raw[nb_valid]).mean() / np.abs(E[nb_valid]).mean())
             if nb_valid.any() else np.nan,
             binding_raw_share=float((np.abs(np.where(onc_b, gO, gX)) / (np.abs(gm) + np.abs(np.where(onc_b, gO, gX))
                                                                          + 1e-12))[nb_valid].mean()))
    # directions: non-binding oncology proposal pushed UP (away from the ceiling, towards 100)?
    r.update(frac_nonbinding_onc_pushed_up=_frac(gO[tox_b] > 0), frac_nonbinding_tox_pushed_up=_frac(gX[onc_b] > 0),
             frac_nonbinding_sign_agrees_E=_frac(np.sign(nb_raw[nb_valid]) == np.sign(E[nb_valid])))
    # phantom value of the non-binding proposal (true value 0), in TC units, vs value of +10 mg executed (|E|·0.2)
    ph = t["phantom"][mask][nb_valid]
    r.update(phantom_abs=float(np.abs(ph).mean()) if ph.size else np.nan)
    # "zero" gradients: binding actor saturated (parameter gradient attenuated >= 50x)
    bsat = np.where(onc_b, np.abs(ao) > 0.99, np.abs(ax) > 0.99)
    r.update(frac_binding_actor_saturated=_frac(bsat[nb_valid]),
             frac_nonbinding_actor_saturated=_frac(np.where(onc_b, np.abs(ax) > 0.99, np.abs(ao) > 0.99)[nb_valid]))
    return r


def cmd_analyze(a) -> None:
    out = Path(a.out)
    meta = pd.read_csv(out / "replay_visits.csv.gz", low_memory=False)
    su = susceptibility(Path(a.eval))
    meta = meta.join(su, on=["patient_id", "anc_set"])
    meta = meta.sort_values(["arm", "row"]).reset_index(drop=True)
    grad_rows, buf_rows, cal_rows, noise_rows = [], [], [], []
    per_visit = []
    for arm in RUNS:
        z = np.load(out / f"obs_{GROUP[arm]}.npz")
        mm = meta[meta.arm == arm]
        obs_all, den_all, full_all = z["obs"], z["den"], z["full"]
        assert len(obs_all) == len(mm)
        for seed in SEEDS:
            run = Path(RUNS[arm]) / f"seed_{seed}"
            lr = load_learner(run / "best.pt")
            matd3 = lr.n_actions == 2
            lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
            feats = lr.layout.features
            for noise in ("clean", "medium"):
                sel = (mm.seed == seed) & (mm.noise == noise)
                g = mm[sel].copy()
                rows = g.row.to_numpy()
                obs = obs_all[rows]
                t = network_terms(lr, obs)
                # consistency with the saved actions
                dose_pred = lr.to_dose(t["a"])
                err = np.abs(dose_pred[:, 0] - g.oncology_proposal.to_numpy()).max()
                if matd3:
                    err = max(err, np.abs(dose_pred[:, 1] - g.ceiling.to_numpy()).max())
                if err > 1e-3:
                    raise RuntimeError(f"{arm} seed {seed} {noise}: replayed actions differ by {err}")
                # realized Lagrangian return-to-go with the checkpoint's multiplier
                g["r"] = g.tumour_r - lam * g.cost
                key = ["patient_id", "anc_set"]
                g = g.sort_values(key + ["visit"])
                idx = g.index
                g["G"] = g.iloc[::-1].groupby(key).r.cumsum().iloc[::-1]
                g["G_tum"] = g.iloc[::-1].groupby(key).tumour_r.cumsum().iloc[::-1]
                g["G_cost_wk"] = g.iloc[::-1].groupby(key).cost.cumsum().iloc[::-1]
                pos = pd.Series(np.arange(len(rows)), index=mm[sel].index)
                ti = pos.loc[idx].to_numpy()
                for k in ("q1", "q2", "E"):
                    g[k] = t[k][ti]
                if matd3:
                    for k in ("g_O", "g_X", "g_m", "w_O", "phantom"):
                        g[k] = t[k][ti]
                g["lam"] = lam
                per_visit.append(g.assign(a0=t["a"][ti, 0], a1=t["a"][ti, 1] if matd3 else np.nan))
                # gradient summaries: all, by tertile, and by tertile after course 1 (feedback available)
                after1 = g.visit_day >= 20.5
                tt = {k: v[ti] for k, v in t.items()}
                for tag, msk in [("all", np.ones(len(g), bool)), *[(f"tert_{q}", (g.tert == q).to_numpy())
                                                                  for q in ("low", "mid", "high")],
                                 ("low_after_course1", ((g.tert == "low") & after1).to_numpy()),
                                 ("high_after_course1", ((g.tert == "high") & after1).to_numpy())]:
                    grad_rows.append({"arm": arm, "seed": seed, "noise": noise, "subset": tag,
                                      **grad_summary(tt, msk, matd3)})
                # critic calibration
                for tag, gg in [("all", g), *[(q, g[g.tert == q]) for q in ("low", "mid", "high")]]:
                    X = np.column_stack([np.ones(len(gg)), gg.G_tum, gg.G_cost_wk, gg.visit_day / 21.0])
                    beta = np.linalg.lstsq(X, gg.q1.to_numpy(), rcond=None)[0]
                    cal_rows.append({"arm": arm, "seed": seed, "noise": noise, "subset": tag, "lam": lam,
                                     "q1_mean": gg.q1.mean(), "realized_G_mean": gg.G.mean(),
                                     "bias_q1_minus_G": (gg.q1 - gg.G).mean(),
                                     "rmse": float(np.sqrt(((gg.q1 - gg.G) ** 2).mean())),
                                     "corr_q1_G": float(np.corrcoef(gg.q1, gg.G)[0, 1]),
                                     "coef_tumour_to_go": beta[1], "coef_cost_week_to_go": beta[2],
                                     "ideal_coef_cost_week": -lam,
                                     "realized_cost_wk_to_go": gg.G_cost_wk.mean()})
                # observation noise: actions on the same medium state, shadows den/full, flags zeroed
                if noise == "medium":
                    den, full = den_all[rows], full_all[rows]
                    d_obs, d_den, d_full = exec_dose(lr, obs), exec_dose(lr, den), exec_dose(lr, full)
                    flag_idx = [feats.index(f) for f in MISSING_FLAGS]
                    o0 = obs.copy()
                    o0[:, flag_idx] = 0.0
                    d_flag0 = exec_dose(lr, o0)
                    miss = (np.abs(obs[:, flag_idx]).sum(1) > 0) | (np.abs(den - full).max(1) > 1e-6)
                    # training-distribution distance (clean replay buffer of the last checkpoint)
                    zb = np.load(run / "last_buffer.npz")
                    B = zb["obs"][: int(zb["size"])]
                    lo, hi = np.quantile(B, 0.001, axis=0), np.quantile(B, 0.999, axis=0)
                    mu, C = B.mean(0), np.cov(B.T) + 1e-4 * np.eye(B.shape[1])
                    Ci = np.linalg.inv(C)

                    def maha(x, mu=mu, Ci=Ci):
                        dx = x - mu
                        return np.sqrt(np.einsum("ij,jk,ik->i", dx, Ci, dx))

                    oor = ((obs < lo - 1e-6) | (obs > hi + 1e-6)).any(1)
                    oor_full = ((full < lo - 1e-6) | (full > hi + 1e-6)).any(1)
                    mh, mh_full = maha(obs), maha(full)
                    dev = np.abs(d_obs - d_full)
                    for tag, msk in [("all", np.ones(len(obs), bool)), ("missing_present", miss),
                                     ("no_missing", ~miss)]:
                        noise_rows.append({
                            "arm": arm, "seed": seed, "subset": tag, "n": int(msk.sum()),
                            "abs_dose_shift_total_mg": dev[msk].mean(),
                            "abs_dose_shift_value_noise_mg": np.abs(d_obs - d_den)[msk].mean(),
                            "abs_dose_shift_missingness_mg": np.abs(d_den - d_full)[msk].mean(),
                            "abs_dose_shift_flags_only_mg": np.abs(d_obs - d_flag0)[msk].mean(),
                            "mean_dose_shift_total_mg": (d_obs - d_full)[msk].mean(),
                            "pct_visits_out_of_train_range": 100 * oor[msk].mean(),
                            "pct_shadow_out_of_train_range": 100 * oor_full[msk].mean(),
                            "mahalanobis_obs": np.median(mh[msk]), "mahalanobis_shadow": np.median(mh_full[msk]),
                            "spearman_dev_vs_maha": float(pd.Series(dev[msk]).corr(pd.Series(mh[msk] - mh_full[msk]),
                                                                                    method="spearman")),
                        })
                    per_visit[-1] = per_visit[-1].assign(
                        dose_shadow_full=pd.Series(d_full, index=mm[sel].index).loc[idx].to_numpy(),
                        dose_shadow_den=pd.Series(d_den, index=mm[sel].index).loc[idx].to_numpy(),
                        missing_present=pd.Series(miss, index=mm[sel].index).loc[idx].to_numpy(),
                        maha_obs=pd.Series(mh, index=mm[sel].index).loc[idx].to_numpy(),
                        maha_shadow=pd.Series(mh_full, index=mm[sel].index).loc[idx].to_numpy())
            # training-time view: last.pt on its own replay states (what the actor update actually sees)
            lr_last = load_learner(run / "last.pt")
            zb = np.load(run / "last_buffer.npz")
            B = zb["obs"][: int(zb["size"])]
            ix = np.random.default_rng(0).choice(len(B), size=min(8192, len(B)), replace=False)
            tb = network_terms(lr_last, B[ix])
            buf_rows.append({"arm": arm, "seed": seed, **grad_summary(tb, np.ones(len(ix), bool), matd3)})
    pd.DataFrame(grad_rows).to_csv(out / "gradients_validation.csv", index=False, float_format="%.4g")
    pd.DataFrame(buf_rows).to_csv(out / "gradients_replay_last.csv", index=False, float_format="%.4g")
    pd.DataFrame(cal_rows).to_csv(out / "critic_calibration.csv", index=False, float_format="%.4g")
    pd.DataFrame(noise_rows).to_csv(out / "noise_shift.csv", index=False, float_format="%.4g")
    pv = pd.concat(per_visit)
    pv.to_csv(out / "per_visit_terms.csv.gz", index=False, float_format="%.5g")
    print("wrote", out)


# ------------------------------------------------------------------------------------------------ extras
K10_RUNS = {  # kappa = 10 study MATD3 variants (existing checkpoints / saved evaluation), for cross-variant checks
    "matd3-hard_min_clean_k10": "hard-min (raw+min critic)", "matd3-hard_min_gap_clean_k10": "hard-min + gap",
    "matd3-hard_min-exec_clean_k10": "hard-min, executed-dose critic",
    "matd3-hard_min_gap-exec_clean_k10": "hard-min + gap, executed-dose critic"}


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(score[y], score[~y]).statistic / (y.sum() * (~y).sum()))


def cmd_extras(a) -> None:
    """Saved-data tables (coordination, actions, high-risk subgroup, coverage) and critic probes on replayed states."""
    from scipy.stats import spearmanr

    out, ev = Path(a.out), Path(a.eval)
    su = susceptibility(ev)
    K = ["patient_id", "anc_set"]
    vis = pd.read_csv(ev / "visits.csv.gz", low_memory=False)
    ep = pd.read_csv(ev / "episodes.csv", low_memory=False)
    ep["ablate"] = ep.ablate.fillna("")
    vis["seed"] = vis.policy.str.extract(r"seed_(\d+)")[0]
    arm_of = {g: k for k, g in GROUP.items()}
    rep = vis[(vis.source == "report") & vis.group.isin(GROUP.values())].join(su, on=K).copy()
    rep["arm"] = rep.group.map(arm_of)
    rep = rep.sort_values(["policy", "noise", *K, "visit"])
    rep["decision_course"] = rep.groupby(["policy", "noise", *K]).dose.transform(
        lambda d: (d > 0).cumsum().shift(fill_value=0)) + 1
    # 1. coordination: % visits where the toxicity ceiling binds (ceiling < proposal), by seed / ANC model / tertile
    mat = rep[rep.ceiling.notna()].assign(binds=lambda x: x.ceiling < x.oncology_proposal)
    coord = []
    for by in (["seed"], ["anc_set"], ["tert"], ["seed", "tert"], ["tert", "decision_course"]):
        t = mat.groupby(["noise", "arm", *by], observed=True).binds.mean().mul(100).rename("pct_ceiling_binds")
        coord.append(t.reset_index().assign(breakdown="+".join(by)))
    pd.concat(coord).to_csv(out / "coordination.csv", index=False, float_format="%.4g")
    # 2. action behaviour per seed (clean and medium)
    rows = []
    for (noise, arm, seed), g in rep.groupby(["noise", "arm", "seed"]):
        day = g.visit_day.round(0)
        r = {"noise": noise, "arm": arm, "seed": seed}
        for col in ("oncology_proposal", "ceiling", "request"):
            x = g[col]
            if x.isna().all():
                continue
            r.update({f"{col}_mean": x.mean(), f"{col}_sd": x.std(), f"{col}_pct_at_100": 100 * (x >= 99.5).mean(),
                      f"{col}_pct_below_5": 100 * (x < 5).mean(),
                      f"{col}_within_day_sd": (x - x.groupby(day).transform("mean")).std(),
                      f"{col}_R2_visit_day": 1 - (x - x.groupby(day).transform("mean")).var(ddof=0) / x.var(ddof=0)})
        holds = g[g.hold_reason == "below_min_dose"]
        r.update(requested_holds_per_episode=len(holds) / g[K].drop_duplicates().shape[0],
                 pct_holds_from_ceiling=100 * (holds.ceiling < 5).mean() if g.ceiling.notna().any() else np.nan,
                 pct_holds_from_proposal=100 * (holds.oncology_proposal < 5).mean())
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "actions.csv", index=False, float_format="%.4g")
    # zero-toxicity tertile, per decision course: who sets the dose
    lo = mat[(mat.tert == "low") & (mat.noise == "clean")]
    lo.groupby(["arm", "decision_course"]).agg(
        proposal=("oncology_proposal", "mean"), ceiling=("ceiling", "mean"), request=("request", "mean"),
        pct_ceiling_binds=("binds", lambda x: 100 * x.mean()), n=("binds", "size")).reset_index().to_csv(
        out / "zero_tox_tertile_by_course.csv", index=False, float_format="%.4g")
    # 3. high-risk subgroup: all policies on the same patients (clean, reporting, best.pt), by tertile
    e = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.ablate == "") & (ep.ckpt.fillna("") != "last")]
    e = e.join(su, on=K)
    pop = e.groupby("group").agg(pop_dsn=("dsn_days", "mean"), pop_tc=("tumour_control", "mean"))
    tt = e.groupby(["group", "tert"], observed=True).agg(
        tc=("tumour_control", "mean"), dsn=("dsn_days", "mean"), cum_dose=("cum_dose", "mean"),
        pct_dsn_gt_kappa=("dsn_days", lambda x: 100 * (x > 10).mean())).reset_index().join(pop, on="group")
    pv = vis[(vis.source == "report") & (vis.noise == "clean") & (vis.group.isin(tt.group.unique()))].join(su, on=K)
    pv = pv.sort_values(["policy", *K, "visit"])
    pv["course"] = pv.groupby(["policy", *K]).dose.transform(lambda d: (d > 0).cumsum())
    c1 = pv[pv.course == 1].groupby(["group", "policy", *K]).severe_days.sum().rename("dsn_course1").reset_index()
    c1 = c1.join(su, on=K).groupby(["group", "tert"], observed=True).dsn_course1.agg(
        dsn_course1="mean", pct_course1_gt_kappa=lambda x: 100 * (x > 10).mean()).reset_index()
    tt.merge(c1, on=["group", "tert"], how="left").to_csv(out / "high_risk_by_policy.csv", index=False,
                                                         float_format="%.4g")
    # 4. replay coverage: executed dose in tolerant-looking training states (course draws all >= 1.0)
    cov = []
    for arm, path in RUNS.items():
        lay = load_learner(Path(path) / "seed_0" / "best.pt").layout.features
        for seed in SEEDS:
            z = np.load(Path(path) / f"seed_{seed}" / "last_buffer.npz")
            n = int(z["size"])
            ob, A = z["obs"][:n], z["actions"][:n]
            dose = (A.min(axis=1) + 1) * TO_MG
            tol = ((ob[:, lay.index("n_doses_frac")] > 0) & (ob[:, lay.index("tox_n_below_1_course")] == 0)
                   & (ob[:, lay.index("tox_min_anc_course")] * 5 >= 1.0))
            cov.append({"arm": arm, "seed": seed, "pct_tolerant_states": 100 * tol.mean(),
                        "pct_dose_ge95_in_tolerant": 100 * (dose[tol] >= 95).mean(),
                        "median_dose_tolerant": float(np.median(dose[tol]))})
    pd.DataFrame(cov).to_csv(out / "replay_coverage.csv", index=False, float_format="%.4g")
    # 5. critic dose preference and identifiability on replayed clean states after course 1
    meta = pd.read_csv(out / "replay_visits.csv.gz", low_memory=False).join(su, on=K)
    meta = meta.sort_values(["arm", "row"]).reset_index(drop=True)
    pref, ident = [], []
    for arm in RUNS:
        ob = np.load(out / f"obs_{GROUP[arm]}.npz")["obs"]
        mm = meta[meta.arm == arm]
        for seed in SEEDS:
            lr = load_learner(Path(RUNS[arm]) / f"seed_{seed}" / "best.pt")
            g = mm[(mm.seed == seed) & (mm.noise == "clean") & (mm.visit_day >= 20.5)]
            o = torch.as_tensor(ob[g.row.to_numpy()])
            with torch.no_grad():
                act = lr.actions(o)
                if lr.n_actions == 1:
                    def q(x, lr=lr, o=o):
                        return lr.critic1(torch.cat([o, x], -1))[:, 0]
                    m = act
                    q0, qmax = q(act), q(torch.ones_like(act))
                    qp, qm = q((act + 0.2).clamp(-1, 1)), q((act - 0.2).clamp(-1, 1))
                else:
                    def q2(ao, ax, lr=lr, o=o):
                        return lr.critic1(torch.cat([o, ao, ax, torch.minimum(ao, ax)], -1))[:, 0]
                    ao, ax = act[:, :1], act[:, 1:]
                    m = torch.minimum(ao, ax)
                    up, dn = (m + 0.2).clamp(max=1), (m - 0.2).clamp(min=-1)
                    q0, qmax = q2(ao, ax), q2(torch.ones_like(ao), torch.ones_like(ax))
                    # +10 mg executed: raise the binding proposal, and the other one too if it would then bind
                    qp = q2(torch.where(ao <= ax, up, torch.maximum(ao, up)),
                            torch.where(ax < ao, up, torch.maximum(ax, up)))
                    qm = q2(torch.where(ao <= ax, dn, ao), torch.where(ax < ao, dn, ax))
            for t in ("low", "mid", "high"):
                k = (g.tert == t).to_numpy()
                pref.append({"arm": arm, "seed": seed, "tert": t, "dQ_to_max_dose": float((qmax - q0)[k].mean()),
                             "dQ_plus10mg": float((qp - q0)[k].mean()), "dQ_minus10mg": float((qm - q0)[k].mean()),
                             "frac_states_max_preferred": float(((qmax - q0)[k] > 0).float().mean()),
                             "mean_executed_dose": float(lr.to_dose(m[k].numpy()).mean())})
            if lr.n_actions == 2:
                y = (g.tert == "low").to_numpy()
                folds = pd.factorize(g.patient_id.to_numpy())[0] % 5
                X0 = ob[g.row.to_numpy()]
                for name, idx in (("oncology actor input", lr.layout.oncology_index),
                                  ("toxicity actor input", lr.layout.toxicity_index),
                                  ("joint input (TD3 actor)", np.arange(lr.layout.dim))):
                    X = np.column_stack([np.ones(len(g)), X0[:, idx]])
                    sc = np.zeros(len(g))
                    for f in range(5):
                        tr = folds != f
                        w = np.linalg.lstsq(X[tr], y[tr].astype(float), rcond=1e-6)[0]
                        sc[~tr] = X[~tr] @ w
                    ident.append({"arm": arm, "seed": seed, "input": name, "auc_zero_tox_vs_rest": _auc(sc, y)})
    pd.DataFrame(pref).to_csv(out / "critic_dose_preference.csv", index=False, float_format="%.4g")
    pd.DataFrame(ident).to_csv(out / "identifiability.csv", index=False, float_format="%.4g")
    # 6. hidden severe courses (clean): true course nadir < 0.5 with no measured draw < 0.5
    c = meta[(meta.noise == "clean") & meta.true_min_course.notna() & (meta.visit_day >= 20.5)]
    c = c.assign(true_sev=c.true_min_course < 0.5, meas_sev=c.meas_min_course < 0.5)
    c.groupby(["arm", "tert"], observed=True).apply(lambda x: pd.Series({
        "pct_course_ends_true_severe": 100 * x.true_sev.mean(),
        "pct_course_ends_hidden_severe": 100 * (x.true_sev & ~x.meas_sev).mean(),
        "pct_of_true_severe_hidden": 100 * (x.true_sev & ~x.meas_sev).sum() / max(1, x.true_sev.sum()),
        "median_true_nadir_day": x.loc[x.true_sev, "true_nadir_day_course"].median()})).reset_index().to_csv(
        out / "hidden_severity.csv", index=False, float_format="%.4g")
    # 7. across 25 existing MATD3 runs: oncology actor pinned at 100 vs outcome (post hoc, correlational)
    v10 = pd.read_csv(a.k10 + "/visits.csv.gz", low_memory=False)
    e10 = pd.read_csv(a.k10 + "/episodes.csv", low_memory=False)
    e10["ablate"] = e10.ablate.fillna("")
    sel_v = (v10.source == "report") & (v10.resistance_scale == 1.0) & (v10.noise == "clean") & v10.group.isin(K10_RUNS)
    v10 = v10[sel_v].assign(seed=lambda x: x.policy.str.extract(r"seed_(\d+)")[0].astype(int))
    e10 = e10[(e10.source == "report") & (e10.resistance_scale == 1.0) & (e10.noise == "clean") & (e10.ablate == "")
              & e10.group.isin(K10_RUNS)]
    dv = vis[(vis.source == "report") & (vis.noise == "clean") & (vis.group == GROUP["D MATD3-history"])].assign(
        seed=lambda x: x.policy.str.extract(r"seed_(\d+)")[0].astype(int))
    de = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.ablate == "") & (ep.ckpt == "best")
            & (ep.group == GROUP["D MATD3-history"])]
    sat = pd.concat([v10, dv]).groupby(["group", "seed"]).oncology_proposal.apply(lambda s: (s >= 99).mean())
    res = pd.concat([e10, de]).groupby(["group", "seed"])[["tumour_control", "dsn_days"]].mean()
    j = sat.rename("pct_onc_at_100").to_frame().join(res)
    # frontier-adjusted TC with the titrate k10/k15 line on the same patients
    rr = ep[(ep.source == "report") & (ep.noise == "clean") & ep.group.isin(["tuned_titrate_k10", "tuned_titrate_k15"])]
    (t0, d0), (t1, d1) = [tuple(rr[rr.group == g][["tumour_control", "dsn_days"]].mean()) for g in
                          ("tuned_titrate_k10", "tuned_titrate_k15")]
    j["adj"] = j.tumour_control - (t0 + (j.dsn_days - d0) * (t1 - t0) / (d1 - d0))
    rho = spearmanr(j.pct_onc_at_100, j.adj)
    j.attrs["spearman"] = (rho.correlation, rho.pvalue)
    j.reset_index().assign(spearman_vs_adj=rho.correlation, spearman_p=rho.pvalue).to_csv(
        out / "matd3_oncology_saturation_vs_outcome.csv", index=False, float_format="%.4g")
    print("wrote extras to", out, f"(25-run Spearman sat vs adj: {rho.correlation:.2f}, p={rho.pvalue:.3f})")


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--out", default="results/v2rl/history_k10/diagnostics")
    r.add_argument("--eval", default="results/v2rl/history_k10/eval")
    r.add_argument("--workers", type=int, default=7)
    r.add_argument("--limit", type=int, default=0, help="smoke only: first N episodes per (arm, seed, noise)")
    s = sub.add_parser("shadowcheck")
    s.add_argument("--n", type=int, default=24)
    z = sub.add_parser("analyze")
    z.add_argument("--out", default="results/v2rl/history_k10/diagnostics")
    z.add_argument("--eval", default="results/v2rl/history_k10/eval")
    x = sub.add_parser("extras")
    x.add_argument("--out", default="results/v2rl/history_k10/diagnostics")
    x.add_argument("--eval", default="results/v2rl/history_k10/eval")
    x.add_argument("--k10", default="results/v2rl/study_k10")
    a = ap.parse_args()
    if a.cmd == "replay":
        cmd_replay(a)
    elif a.cmd == "shadowcheck":
        cmd_shadowcheck(a)
    elif a.cmd == "analyze":
        cmd_analyze(a)
    elif a.cmd == "extras":
        cmd_extras(a)


def cmd_shadowcheck(a) -> None:
    """On CLEAN episodes, both shadows must reproduce the real observation exactly (validates the shadow code)."""
    exp = load_experiment(CFG)
    keys = report_keys(exp, "clean")[: a.n]
    worst = 0.0
    for arm in ("A TD3", "D MATD3-history"):
        lr = load_learner(Path(RUNS[arm]) / "seed_0" / "best.pt")

        class P(AgentPolicy):
            def act(self, env):
                nonlocal worst
                o = env.observation(self.learner.layout.name)
                for fm in (False, True):
                    worst = max(worst, float(np.abs(shadow_observation(env, self.learner.layout.name, fm) - o).max()))
                o2 = env.observation(self.learner.layout.name)
                assert np.array_equal(o, o2), "environment not restored"
                return super().act(env)

        env = DosingEnv(exp.env, exp.reward)
        for k in keys:
            run_episode(env, P(lr, "x"), k, exp.noise.master_seed, exp.reward.kappa_days)
    print(f"max |shadow - real| on clean episodes: {worst:.3g}")
    if not math.isfinite(worst) or worst > 1e-5:
        raise SystemExit("shadow observation does not reproduce clean observations")


if __name__ == "__main__":
    main()
