#!/usr/bin/env python
"""n-step critic-target study at kappa = 10: critic calibration and n-step diagnostics (research only).

    python scripts/v2rl_nstep.py intervene --runs "ARM=run_dir" ... --out <dir>
    python scripts/v2rl_nstep.py calibrate --eval <eval dir> --runs <run dirs> --out <dir>
    python scripts/v2rl_nstep.py ndiag     --runs <run dirs> --out <dir>
    python scripts/v2rl_nstep.py verify    --new <episodes.csv> --old <episodes.csv> --out <json>

* ``intervene`` (counterfactual action-value accuracy): the single-visit dose intervention of the coordinated study,
  extended to two deviations. At the policy's 2nd and 4th administered dose (validation patients 100-199, clean),
  the trajectory is re-run with that one dose replaced by (a) 100 mg/m^2 ("up") or (b) max(dose - 20, 5) mg/m^2
  ("down"); everything before the visit is identical and the policy acts as usual afterwards. The critic's values
  for the three doses (down, own, up) at the same state are compared with the realised changes, giving pairwise
  ranking accuracy and calibration of action-value differences.
* ``calibrate`` (on-policy return calibration): Q1(o_t, pi(o_t)) at every validation visit vs the realised
  Lagrangian return-to-go G_t = sum_{k>=t} (tumour_k - lambda_ckpt cost_k) of the same rollout (gamma = 1).
* ``ndiag``: n-step diagnostics on each run's own training replay (last.pt): bootstrap fractions, 1- and 3-step
  target and TD-error spread, and the replay-policy mismatch of the intermediate actions used by 3-step targets.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.data import report_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from v2rl_coordinated import CFG, _boot_mean, _learner, _Override, _Recorder, critic_values  # noqa: E402

KEY = ["patient_id", "anc_set"]


# ------------------------------------------------------------------------------------------------ intervention
def _intervene_one(task):
    arm, run, idx = task
    exp = load_experiment(CFG)
    key = report_keys(exp, "clean")[idx]
    lr = _learner(run)
    lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
    env = DosingEnv(exp.env, exp.reward)
    rec = _Recorder(lr, arm)
    base, visits = run_episode(env, rec, key, exp.noise.master_seed, exp.reward.kappa_days)
    dose_visits = [v["visit"] for v in visits if v["dose"] > 0]
    feats = lr.layout.features
    rows = []
    for k in (2, 4):
        row = {"arm": arm, "run": run, "seed": int(Path(run).name.split("_")[-1]), "patient_id": base["patient_id"],
               "anc_set": base["anc_set"], "timepoint": f"dose{k}", "lam_ckpt": lam, "base_tc": base["tumour_control"],
               "base_dsn": base["dsn_days"]}
        if len(dose_visits) < k:
            rows.append({**row, "eligible": False})
            continue
        v = dose_visits[k - 1]
        d0 = visits[v]["dose"]
        o = rec.obs[v]
        f = dict(zip(feats, o))
        row.update(eligible=True, visit=v, visit_day=visits[v]["visit_day"], orig_dose=d0,
                   obs_min_anc_course=5.0 * f["tox_min_anc_course"], obs_n_below_1=round(3 * f["tox_n_below_1_course"]),
                   obs_n_below_severe=round(3 * f["tox_n_below_severe_course"]))
        row["q1_own"], row["qmin_own"] = critic_values(lr, o, None)
        for tag, dose in (("up", 100.0), ("down", max(d0 - 20.0, 5.0))):
            row[f"{tag}_dose"] = dose
            if abs(dose - d0) < 0.5:  # no meaningful change (e.g. the policy already gave ~100 mg/m^2)
                row[f"{tag}_valid"] = False
                continue
            dev, dvis = run_episode(env, _Override(AgentPolicy(lr, arm), v, dose), key, exp.noise.master_seed,
                                    exp.reward.kappa_days)
            assert all(abs(dvis[i]["dose"] - visits[i]["dose"]) < 1e-12 for i in range(v))
            assert abs(dvis[v]["dose"] - dose) < 1e-9
            q1, qmin = critic_values(lr, o, dose)
            row.update({f"{tag}_valid": True, f"{tag}_d_tc": dev["tumour_control"] - base["tumour_control"],
                        f"{tag}_d_dsn": dev["dsn_days"] - base["dsn_days"],
                        f"{tag}_dQ1": q1 - row["q1_own"], f"{tag}_dQmin": qmin - row["qmin_own"]})
        rows.append(row)
    return rows


def cmd_intervene(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(CFG)
    n = len(report_keys(exp, "clean")) if not a.limit else a.limit
    tasks = []
    for spec in a.runs:
        arm, run = spec.split("=", 1)
        tasks += [(arm, run, i) for i in range(n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_intervene_one, tasks, chunksize=8)
    df = pd.DataFrame([r for rr in res for r in rr])
    ep = pd.read_csv(a.susceptibility, low_memory=False)
    fx = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
    df = df.join(pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("susceptibility"),
                 on=KEY)
    df["observed_at_visit"] = np.select(
        [df.obs_n_below_severe > 0, (df.obs_n_below_1 == 0) & (df.obs_min_anc_course >= 1.0)],
        ["severe draw seen", "tolerant-looking"], "intermediate")
    for tag in ("up", "down"):
        df[f"{tag}_d_G"] = df[f"{tag}_d_tc"] - df.lam_ckpt * df[f"{tag}_d_dsn"] / 7.0
    # pairwise ranking of the three doses (down < own < up) by the critic vs the realised outcomes
    df["rank_up_vs_own_correct"] = np.sign(df.up_dQ1) == np.sign(df.up_d_G)
    df["rank_own_vs_down_correct"] = np.sign(-df.down_dQ1) == np.sign(-df.down_d_G)
    df["rank_up_vs_down_correct"] = np.sign(df.up_dQ1 - df.down_dQ1) == np.sign(df.up_d_G - df.down_d_G)
    df.to_csv(out / "intervention_rows.csv", index=False, float_format="%.6g")
    el = df[df.eligible]
    rows = []
    for (arm, tp), g in el.groupby(["arm", "timepoint"]):
        for kind, col in (("all", None), ("susceptibility", "susceptibility"), ("observed", "observed_at_visit")):
            parts = [("all", g)] if col is None else list(g.groupby(col, observed=True))
            for lev, gg in parts:
                r = {"arm": arm, "timepoint": tp, "subset_kind": kind, "subset": lev, "n": len(gg),
                     "mean_orig_dose": gg.orig_dose.mean()}
                for tag in ("up", "down"):
                    v = gg[gg[f"{tag}_valid"] == True]  # noqa: E712
                    for c in (f"{tag}_d_tc", f"{tag}_d_dsn", f"{tag}_d_G", f"{tag}_dQ1"):
                        m, lo, hi = _boot_mean(v, c)
                        r.update({c: m, f"{c}_lo": lo, f"{c}_hi": hi})
                    r[f"{tag}_abs_error"] = float((v[f"{tag}_dQ1"] - v[f"{tag}_d_G"]).abs().mean())
                    r[f"{tag}_n_valid"] = len(v)
                both = gg[(gg.up_valid == True) & (gg.down_valid == True)]  # noqa: E712
                for c in ("rank_up_vs_own_correct", "rank_own_vs_down_correct", "rank_up_vs_down_correct"):
                    src = gg[gg.up_valid == True] if c.startswith("rank_up_vs_own") else (  # noqa: E712
                        gg[gg.down_valid == True] if c.startswith("rank_own") else both)  # noqa: E712
                    m, lo, hi = _boot_mean(src.assign(**{c: src[c].astype(float)}), c)
                    r.update({c: m, f"{c}_lo": lo, f"{c}_hi": hi})
                rows.append(r)
    pd.DataFrame(rows).to_csv(out / "intervention_summary.csv", index=False, float_format="%.5g")
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ on-policy calibration
def cmd_calibrate(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = Path(a.eval)
    idx = pd.read_csv(ev / "obs_index.csv.gz")
    vis = pd.read_csv(ev / "visits.csv.gz", low_memory=False)
    epi = pd.read_csv(ev / "episodes.csv", low_memory=False)
    fx = epi[(epi.source == "report") & (epi.noise == "clean") & (epi.group == "fixed_100")].set_index(KEY).dsn_days
    tert = pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("tert")
    rows, binned = [], []
    for run in a.runs:
        run = Path(run)
        g, seed = run.parent.name, int(run.name.split("_")[-1])
        lr = load_learner(run / "best.pt")
        lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
        store = np.load(ev / f"obs_{g}.npz")["obs"]
        for noise in ("clean", "medium"):
            sel = idx[(idx.group == g) & (idx.seed == seed) & (idx.noise == noise)].copy()
            obs = torch.as_tensor(store[sel.row.to_numpy()], dtype=torch.float32)
            with torch.no_grad():
                x = lr.critic_input(obs, lr.actions(obs))
                sel["q1"] = lr.critic1(x)[:, 0].numpy()
            v = vis[(vis.policy == f"{g}/seed_{seed}") & (vis.noise == noise) & (vis.source == "report")][
                KEY + ["visit", "tumour_r", "cost"]]
            sel = sel.merge(v, on=KEY + ["visit"], how="left")
            if sel.tumour_r.isna().any():
                raise RuntimeError(f"{g} seed {seed} {noise}: visits and observations do not align")
            sel["r"] = sel.tumour_r - lam * sel.cost
            sel = sel.sort_values(KEY + ["visit"])
            sel["G"] = sel.iloc[::-1].groupby(KEY).r.cumsum().iloc[::-1]
            sel = sel.join(tert, on=KEY)
            for tag, gg in [("all", sel), *[(q, sel[sel.tert == q]) for q in ("zero-tox", "mid", "high")],
                            ("course_1_decision", sel[sel.visit == 0])]:
                within = gg.groupby("visit").apply(lambda z: z.q1.corr(z.G, method="spearman") if len(z) > 10
                                                   else np.nan).mean()
                rows.append({"group": g, "seed": seed, "noise": noise, "subset": tag, "lam": lam, "n": len(gg),
                             "mean_q1": gg.q1.mean(), "mean_G": gg.G.mean(), "bias": (gg.q1 - gg.G).mean(),
                             "rmse": float(np.sqrt(((gg.q1 - gg.G) ** 2).mean())),
                             "pearson": gg.q1.corr(gg.G), "spearman": gg.q1.corr(gg.G, method="spearman"),
                             "within_visit_spearman": within})
            if noise == "clean":
                sel["qbin"] = pd.qcut(sel.q1, 10, labels=False, duplicates="drop")
                binned.append(sel.groupby("qbin").agg(q1=("q1", "mean"), G=("G", "mean")).reset_index().assign(
                    group=g, seed=seed))
    pd.DataFrame(rows).to_csv(out / "onpolicy_calibration.csv", index=False, float_format="%.5g")
    pd.concat(binned).to_csv(out / "onpolicy_calibration_binned.csv", index=False, float_format="%.5g")
    print("wrote", out)


# ------------------------------------------------------------------------------------------------ n-step diagnostics
def _targets(lr, obs, acts, tumour, cost, disc, done, nxt, lam: float):
    """Deterministic targets with the run's own target networks (no smoothing noise) and its final lambda, and
    Q1 at the STORED action (so y - q is the TD error the critic is trained on)."""
    o, n_ = torch.as_tensor(obs), torch.as_tensor(nxt)
    with torch.no_grad():
        na = lr.actions(n_, target=True)
        xn = lr.critic_input(n_, na)
        tq = torch.minimum(lr.critic1_t(xn), lr.critic2_t(xn))[:, 0].numpy()
        q = lr.critic1(lr.critic_input(o, torch.as_tensor(acts)))[:, 0].numpy()
    y = (tumour - lam * cost) + disc * (1.0 - done) * tq
    return y, q


def cmd_ndiag(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, mism = [], []
    for run in a.runs:
        run = Path(run)
        lr = load_learner(run / "last.pt")
        st = json.loads((run / "trainer_state.json").read_text())
        lam = float(np.mean(st["lam"]))
        raw_path = run / "last_buffer_raw.npz"
        z = np.load(raw_path if raw_path.exists() else run / "last_buffer.npz")
        n = int(z["size"])
        R = {k: z[k][:n] for k in ("obs", "actions", "tumour", "cost", "discount", "done", "next_obs")}
        R = {k: (v[:, 0] if v.ndim == 2 and v.shape[1] == 1 and k not in ("actions",) else v) for k, v in R.items()}
        ends = np.where(R["done"] > 0.5)[0]
        ep_id = np.searchsorted(ends, np.arange(n))  # episode index of every raw transition
        left = ends[ep_id] - np.arange(n)  # transitions remaining after this one within the episode
        # 3-step aggregates rebuilt from the raw transitions (identical to NStepReplay for n = 3)
        m = np.minimum(3, left + 1)
        T3, C3, D3 = np.zeros(n), np.zeros(n), np.ones(n)
        for k in range(3):
            ok = k < m
            j = np.minimum(np.arange(n) + k, n - 1)
            T3 += np.where(ok, D3 * R["tumour"][j], 0.0)
            C3 += np.where(ok, D3 * R["cost"][j], 0.0)
            D3 = np.where(ok, D3 * R["discount"][j], D3)
        done3 = (left < 3).astype(float)
        nxt3 = R["next_obs"][np.minimum(np.arange(n) + m - 1, n - 1)]
        if raw_path.exists():  # cross-check against the stored n-step buffer
            zz = np.load(run / "last_buffer.npz")
            assert np.allclose(zz["tumour"][:n, 0], T3, atol=1e-5) and np.array_equal(zz["done"][:n, 0], done3)
        ix = np.random.default_rng(0).choice(n, size=min(8192, n), replace=False)
        y1, q = _targets(lr, R["obs"][ix], R["actions"][ix], R["tumour"][ix], R["cost"][ix], R["discount"][ix],
                         R["done"][ix], R["next_obs"][ix], lam)
        y3, _ = _targets(lr, R["obs"][ix], R["actions"][ix], T3[ix], C3[ix], D3[ix], done3[ix], nxt3[ix], lam)
        rows.append({"run": f"{run.parent.name}/{run.name}", "n_step_trained": lr.spec.n_step, "lam_final": lam,
                     "transitions": n, "pct_bootstrap_1step": 100 * (1 - R["done"]).mean(),
                     "pct_bootstrap_3step": 100 * (1 - done3).mean(),
                     "sd_target_1step": float(y1.std()), "sd_target_3step": float(y3.std()),
                     "sd_td_error_1step": float((y1 - q).std()), "sd_td_error_3step": float((y3 - q).std()),
                     "mean_td_error_1step": float((y1 - q).mean()), "mean_td_error_3step": float((y3 - q).mean())})
        # replay-policy mismatch: intermediate actions used by 3-step targets vs the final policy's actions
        mid = np.where(m >= 2)[0]
        jj = np.concatenate([mid + 1, mid[m[mid] >= 3] + 2])
        with torch.no_grad():
            a_now = lr.actions(torch.as_tensor(R["obs"][jj])).numpy()
        d_now, d_then = lr.to_dose(a_now), lr.to_dose(R["actions"][jj])
        if d_now.ndim == 2:  # hard-min MATD3 (not in this study): executed = min of the two proposals
            d_now, d_then = d_now.min(axis=1), d_then.min(axis=1)
        gap = np.abs(np.ravel(d_now) - np.ravel(d_then))
        age = pd.qcut(jj / n, 5, labels=["oldest 20%", "20-40%", "40-60%", "60-80%", "newest 20%"])
        for lev, g in pd.Series(gap).groupby(age.to_numpy(), observed=True):
            mism.append({"run": f"{run.parent.name}/{run.name}", "n_step_trained": lr.spec.n_step,
                         "buffer_position": lev, "mean_abs_dose_gap_mg": g.mean(), "median": g.median()})
    pd.DataFrame(rows).to_csv(out / "nstep_targets.csv", index=False, float_format="%.5g")
    pd.DataFrame(mism).to_csv(out / "replay_policy_mismatch.csv", index=False, float_format="%.5g")
    print("wrote", out)


# ------------------------------------------------------------------------------------------------ verification
def cmd_verify(a) -> None:
    new, old = pd.read_csv(a.new, low_memory=False), pd.read_csv(a.old, low_memory=False)
    cols = ["tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir"]
    key = ["policy", "source", "noise", "patient_id", "anc_set"]
    j = new.merge(old[key + cols], on=key, suffixes=("", "_old"))
    ok = bool(all(((j[c] - j[f"{c}_old"]).abs() <= 1e-5 * (1 + j[c].abs())).all() for c in cols))
    rep = {"rows_new": len(new), "rows_matched": len(j), "identical_to_csv_precision": ok,
           "max_abs_diff": {c: float((j[c] - j[f"{c}_old"]).abs().max()) for c in cols},
           "policies": sorted(j.policy.unique())}
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("intervene")
    i.add_argument("--runs", nargs="+", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--susceptibility", default="results/v2rl/coordinated_k10/eval/episodes.csv")
    i.add_argument("--workers", type=int, default=8)
    i.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("calibrate")
    c.add_argument("--eval", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--out", required=True)
    d = sub.add_parser("ndiag")
    d.add_argument("--runs", nargs="+", required=True)
    d.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--new", required=True)
    v.add_argument("--old", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    {"intervene": cmd_intervene, "calibrate": cmd_calibrate, "ndiag": cmd_ndiag, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
