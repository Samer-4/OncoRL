#!/usr/bin/env python
"""Engineering and mathematical audit of the OncoRL v2 learning pipeline: quantitative checks (research only).

    python scripts/v2rl_audit.py deviations --runs "ARM=run_dir" ... --out <dir>   # critic accuracy vs deviation size
    python scripts/v2rl_audit.py smoothing  --runs "ARM=run_dir" ... --out <dir>   # target-smoothing continuation gap
    python scripts/v2rl_audit.py frontier   --eval <eval dir> --out <dir>         # frontier support / extrapolation

* ``deviations``: at the policy's 2nd administered dose (validation patients 100-199, clean), the trajectory is
  re-run with that one dose changed by -20, -10, +10, +20, +40 mg/m^2 or set to 100 mg/m^2 (bounded to [5, 100]); the
  policy acts as usual afterwards and the noise seeds are identical. For each change the realised difference in the
  EXACT training objective (G = sum of tumour log-kill - lambda_ckpt * DSN / 7, gamma = 1) is compared with the
  critic's predicted difference. Two out-of-distribution indicators are recorded at the changed action: twin-critic
  disagreement |Q1 - Q2| and the share of training-replay transitions at the same decision index whose executed dose
  lies within 5 mg/m^2 of the changed dose ("local action coverage").
* ``smoothing``: the critics are trained toward a target policy with smoothing noise (TD3) and a clipped double-Q
  minimum, so Q estimates a smoothed, pessimistic policy value. This re-runs the evaluation episodes with the target
  smoothing noise added to the policy's actions at every decision and reports the realised-return gap.
* ``frontier``: checks every reported matched-toxicity comparison for interpolation within the support of the rule
  frontier, and recomputes values with the full piecewise-linear tuned-titration frontier (kappa 5/10/15/20).
"""

from __future__ import annotations

import argparse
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
from oncorl.v2rl.policies import AgentPolicy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from v2rl_coordinated import CFG, _learner, _Override, _Recorder, critic_values  # noqa: E402

KEY = ["patient_id", "anc_set"]
DEVIATIONS = (("m20", -20.0), ("m10", -10.0), ("p10", 10.0), ("p20", 20.0), ("p40", 40.0), ("to100", None))


def _both_q(lr, obs, dose):
    """(Q1, Q2) at observation ``obs`` for request ``dose`` (None = the policy's own action)."""
    q1, qmin = critic_values(lr, obs, dose)
    o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))
    with torch.no_grad():
        acts = lr.actions(o)
        kind = type(lr).__name__
        if kind == "TD3Learner":
            a = acts if dose is None else torch.full_like(acts, dose / 50.0 - 1.0)
            x = torch.cat([o, a], -1)
        elif hasattr(lr, "executed"):
            m = lr.executed(acts) if dose is None else torch.full_like(acts[:, :1], dose / 50.0 - 1.0)
            x = torch.cat([o, m], -1)
        else:
            x = lr.critic_input(o, acts if dose is None else torch.full_like(acts, dose / 50.0 - 1.0))
        q2 = float(lr.critic2(x))
    return q1, q2


_COVER: dict = {}


def _coverage(run: str, n_doses_frac: float, dose: float) -> float:
    """Share of training-replay transitions at the same decision index with executed dose within 5 mg/m^2."""
    if run not in _COVER:
        lr = _learner(run, "last")
        z = np.load(Path(run) / "last_buffer.npz")
        n = int(z["size"])
        obs, acts = z["obs"][:n], z["actions"][:n]
        idx = lr.layout.features.index("n_doses_frac")
        if type(lr).__name__ == "TD3Learner":
            d = 50.0 * (acts[:, 0] + 1.0)
        else:
            d = lr.to_dose(acts)
        _COVER[run] = (np.round(obs[:, idx] * 8).astype(int), np.ravel(d))
    nd, d = _COVER[run]
    same = nd == int(round(n_doses_frac * 8))
    return float((np.abs(d[same] - dose) <= 5.0).mean()) if same.any() else float("nan")


def _deviation_one(task):
    arm, run, idx = task
    exp = load_experiment(CFG)
    key = report_keys(exp, "clean")[idx]
    lr = _learner(run)
    lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
    env = DosingEnv(exp.env, exp.reward)
    rec = _Recorder(lr, arm)
    base, visits = run_episode(env, rec, key, exp.noise.master_seed, exp.reward.kappa_days)
    dose_visits = [v["visit"] for v in visits if v["dose"] > 0]
    row = {"arm": arm, "run": run, "seed": int(Path(run).name.split("_")[-1]), "patient_id": base["patient_id"],
           "anc_set": base["anc_set"], "lam_ckpt": lam}
    if len(dose_visits) < 2:
        return [{**row, "eligible": False}]
    v = dose_visits[1]
    d0, o = visits[v]["dose"], rec.obs[v]
    f = dict(zip(lr.layout.features, o))
    q1_own, q2_own = _both_q(lr, o, None)
    row.update(eligible=True, orig_dose=d0, q1_own=q1_own, q2_own=q2_own, disagree_own=abs(q1_own - q2_own),
               cover_own=_coverage(run, f["n_doses_frac"], d0),
               obs_min_anc_course=5.0 * f["tox_min_anc_course"], obs_n_below_1=round(3 * f["tox_n_below_1_course"]),
               obs_n_below_severe=round(3 * f["tox_n_below_severe_course"]))
    rows = []
    for tag, delta in DEVIATIONS:
        dose = 100.0 if delta is None else float(np.clip(d0 + delta, 5.0, 100.0))
        r = {**row, "deviation": tag, "new_dose": dose, "step_mg": dose - d0}
        if abs(dose - d0) < 0.5:
            rows.append({**r, "valid": False})
            continue
        dev, dvis = run_episode(env, _Override(AgentPolicy(lr, arm), v, dose), key, exp.noise.master_seed,
                                exp.reward.kappa_days)
        assert all(abs(dvis[i]["dose"] - visits[i]["dose"]) < 1e-12 for i in range(v))
        q1, q2 = _both_q(lr, o, dose)
        d_tc = dev["tumour_control"] - base["tumour_control"]
        d_dsn = dev["dsn_days"] - base["dsn_days"]
        rows.append({**r, "valid": True, "d_tc": d_tc, "d_dsn": d_dsn, "d_G": d_tc - lam * d_dsn / 7.0,
                     "dQ1": q1 - q1_own, "dQ2": q2 - q2_own, "disagree_new": abs(q1 - q2),
                     "cover_new": _coverage(run, f["n_doses_frac"], dose)})
    return rows


def cmd_deviations(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(CFG)
    n = len(report_keys(exp, "clean")) if not a.limit else a.limit
    tasks = [(s.split("=", 1)[0], s.split("=", 1)[1], i) for s in a.runs for i in range(n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_deviation_one, tasks, chunksize=8)
    df = pd.DataFrame([r for rr in res for r in rr])
    ep = pd.read_csv(a.susceptibility, low_memory=False)
    fx = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
    df = df.join(pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("susceptibility"),
                 on=KEY)
    df.to_csv(out / "deviation_rows.csv", index=False, float_format="%.6g")
    v = df[df.get("valid", False) == True].copy()  # noqa: E712
    v["rank_correct"] = np.sign(v.dQ1) == np.sign(v.d_G)
    v["material"] = v.d_G.abs() >= 0.005  # realised effect large enough for its sign to be meaningful
    v["rank_correct_material"] = np.where(v.material, v.rank_correct, np.nan)
    v["abs_err"] = (v.dQ1 - v.d_G).abs()
    summ = v.groupby(["arm", "deviation"]).agg(
        n=("d_G", "size"), mean_step_mg=("step_mg", "mean"), realised_dG=("d_G", "mean"), critic_dQ1=("dQ1", "mean"),
        rank_accuracy=("rank_correct", "mean"), rank_accuracy_material=("rank_correct_material", "mean"),
        share_material=("material", "mean"), mean_abs_error=("abs_err", "mean"),
        disagreement_new=("disagree_new", "mean"), disagreement_own=("disagree_own", "mean"),
        coverage_new=("cover_new", "mean"), coverage_own=("cover_own", "mean")).reset_index()
    summ.to_csv(out / "deviation_summary.csv", index=False, float_format="%.5g")
    # does ranking accuracy track the out-of-distribution indicators? (within arm; state-level)
    rel = []
    for arm, g in v.groupby("arm"):
        g = g.assign(cov_bin=pd.qcut(g.cover_new.rank(method="first"), 4, labels=["lowest", "low", "high", "highest"]),
                     dis_bin=pd.qcut(g.disagree_new.rank(method="first"), 4,
                                     labels=["lowest", "low", "high", "highest"]))
        for col in ("cov_bin", "dis_bin"):
            for lev, gg in g.groupby(col, observed=True):
                rel.append({"arm": arm, "indicator": "local coverage" if col == "cov_bin" else "twin disagreement",
                            "quartile": lev, "n": len(gg), "rank_accuracy": gg.rank_correct.mean(),
                            "mean_abs_error": gg.abs_err.mean(), "mean_abs_step_mg": gg.step_mg.abs().mean()})
    pd.DataFrame(rel).to_csv(out / "deviation_ood_relation.csv", index=False, float_format="%.5g")
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ smoothing gap
class _Smoothed(AgentPolicy):
    """The agent's policy with TD3 target-policy smoothing noise added to its normalised actions at every decision
    (sigma = spec.policy_noise, clipped to +-spec.noise_clip), using a fixed per-episode generator."""

    def __init__(self, learner, name, seed: int):
        super().__init__(learner, name)
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        s = self.learner.spec
        o = torch.as_tensor(np.asarray(env.observation(self.learner.layout.name), np.float32).reshape(1, -1))
        with torch.no_grad():
            if type(self.learner).__name__ in ("SequentialMATD3Learner", "SequentialBoundedMATD3Learner"):
                eps = np.clip(self.rng.normal(0, s.policy_noise, 2), -s.noise_clip, s.noise_clip)
                a_x = float(np.clip(float(self.learner.actors[1](o)) + eps[1], -1, 1))
                c = torch.full((1, 1), 0.5 * (a_x + 1.0))
                a_o = float(np.clip(float(self.learner.actors[0](o, c)) + eps[0], -1, 1))
                a = np.array([a_o, a_x], np.float32)
            else:
                a = self.learner.actions(o).numpy()[0]
                a = np.clip(a + np.clip(self.rng.normal(0, s.policy_noise, a.shape), -s.noise_clip, s.noise_clip),
                            -1, 1)
        d = self.learner.to_dose(a)
        return (float(d[0]), None, {}) if len(d) == 1 else (float(d[0]), float(d[1]), {})


def _smooth_one(task):
    arm, run, idx = task
    exp = load_experiment(CFG)
    key = report_keys(exp, "clean")[idx]
    lr = _learner(run)
    lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
    env = DosingEnv(exp.env, exp.reward)
    det, _ = run_episode(env, AgentPolicy(lr, arm), key, exp.noise.master_seed, exp.reward.kappa_days)
    smo, _ = run_episode(env, _Smoothed(lr, arm, 1000 + idx), key, exp.noise.master_seed, exp.reward.kappa_days)
    g = lambda o: o["tumour_control"] - lam * o["dsn_days"] / 7.0  # noqa: E731
    return {"arm": arm, "seed": int(Path(run).name.split("_")[-1]), "patient_id": det["patient_id"],
            "anc_set": det["anc_set"], "G_det": g(det), "G_smoothed": g(smo), "tc_det": det["tumour_control"],
            "tc_smoothed": smo["tumour_control"], "dsn_det": det["dsn_days"], "dsn_smoothed": smo["dsn_days"]}


def cmd_smoothing(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(CFG)
    n = len(report_keys(exp, "clean")) if not a.limit else a.limit
    tasks = [(s.split("=", 1)[0], s.split("=", 1)[1], i) for s in a.runs for i in range(n)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(_smooth_one, tasks, chunksize=8))
    df.to_csv(out / "smoothing_rows.csv", index=False, float_format="%.6g")
    df.assign(gap=df.G_smoothed - df.G_det).groupby("arm")[["G_det", "G_smoothed", "gap", "tc_det", "tc_smoothed",
                                                             "dsn_det", "dsn_smoothed"]].mean().to_csv(
        out / "smoothing_summary.csv", float_format="%.5g")
    print("wrote", out)


# ------------------------------------------------------------------------------------------------ frontier audit
TITRATE = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")


def polyline_adj(tc: float, dsn: float, pts: list[tuple[float, float]]) -> tuple[float, str]:
    """TC minus the piecewise-linear rule frontier at ``dsn``; also returns the support status."""
    pts = sorted(pts, key=lambda p: p[1])
    ds = [p[1] for p in pts]
    if dsn < ds[0] or dsn > ds[-1]:
        (t0, d0), (t1, d1) = (pts[0], pts[1]) if dsn < ds[0] else (pts[-2], pts[-1])
        return tc - (t0 + (dsn - d0) * (t1 - t0) / (d1 - d0)), "extrapolated"
    for (t0, d0), (t1, d1) in zip(pts[:-1], pts[1:]):
        if d0 <= dsn <= d1:
            return tc - (t0 + (dsn - d0) * (t1 - t0) / (d1 - d0)), "interpolated"
    raise RuntimeError("unreachable")


def cmd_frontier(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ev in a.eval:
        ep = pd.read_csv(Path(ev) / "episodes.csv", low_memory=False)
        for (src, noise), e in ep.groupby(["source", "noise"]):
            pts = {r: (e[e.group == r].tumour_control.mean(), e[e.group == r].dsn_days.mean()) for r in TITRATE
                   if (e.group == r).any()}
            if len(pts) < 4:
                continue
            k10, k15 = pts["tuned_titrate_k10"], pts["tuned_titrate_k15"]
            for g, gg in e[e.kind == "agent"].groupby("group"):
                tc, ds = gg.tumour_control.mean(), gg.dsn_days.mean()
                line = tc - (k10[0] + (ds - k10[1]) * (k15[0] - k10[0]) / (k15[1] - k10[1]))
                poly, status = polyline_adj(tc, ds, list(pts.values()))
                rows.append({"eval": ev, "source": src, "noise": noise, "group": g, "tc": tc, "dsn": ds,
                             "adj_k10_k15_line": line, "within_k10_k15": k10[1] <= ds <= k15[1],
                             "adj_polyline": poly, "polyline_support": status,
                             "difference": poly - line})
    df = pd.DataFrame(rows)
    df.to_csv(out / "frontier_support.csv", index=False, float_format="%.5g")
    print(df[~df.within_k10_k15][["eval", "source", "noise", "group", "dsn", "adj_k10_k15_line", "adj_polyline"]]
          .round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("deviations", "smoothing"):
        p = sub.add_parser(name)
        p.add_argument("--runs", nargs="+", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--susceptibility", default="results/v2rl/coordinated_k10/eval/episodes.csv")
    f = sub.add_parser("frontier")
    f.add_argument("--eval", nargs="+", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"deviations": cmd_deviations, "smoothing": cmd_smoothing, "frontier": cmd_frontier}[a.cmd](a)


if __name__ == "__main__":
    main()
