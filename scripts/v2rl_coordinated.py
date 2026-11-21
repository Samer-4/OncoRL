#!/usr/bin/env python
"""Sequential (toxicity-led) coordinated MATD3 experiment at kappa = 10: verification, intervention, evaluation.

Research only; simulated synthetic patients; not a dosing tool. The test cohort is never built.

    python scripts/v2rl_coordinated.py repro     --runs <original run dirs> --episodes 260 --out <dir>
    python scripts/v2rl_coordinated.py intervene --runs <run dirs> --out <dir> --workers 7
    python scripts/v2rl_coordinated.py evaluate  --runs <run dirs> --out <dir> --workers 7
    python scripts/v2rl_coordinated.py probe     --runs <run dirs> --eval <dir> --out <dir>

* ``repro``: retrain an ORIGINAL run for N episodes with the current code and compare its logs (episodes.csv,
  updates.csv, selection.csv) with the stored run, value by value.
* ``intervene``: single-visit dose intervention (diagnostic only, not a policy). For every validation episode
  (patients 100-199 x 4 ANC models, clean observations), the policy's original trajectory is compared with a
  trajectory in which ONE dose -- the policy's 2nd (or 4th) administered dose, if it was below 99.5 mg/m^2 -- is
  replaced by 100 mg/m^2. Everything before that visit is identical (deterministic simulator, identical noise
  seeds); afterwards the policy acts as usual. The critic's own prediction of the same change is recorded at the
  same state. Pre-specified decision rule: see PRE_REGISTRATION below.
* ``evaluate``: paired evaluation of learned arms (best.pt and last.pt) and rule baselines (never re-tuned).
* ``probe``: actor/critic gradient, saturation and dose-sensitivity diagnostics on replayed validation states and on
  each run's own replay buffer.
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

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import report_keys, validation_keys
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import AgentPolicy, Policy, make_policy
from oncorl.v2rl.rollout import run_episode
from oncorl.v2rl.train import train

CFG = "configs/v2rl/pilot.yaml"
TUNED = "results/v2rl/study_k10/tuned_baselines.json"

PRE_REGISTRATION = {
    "written": "2026-11-15, before the intervention was run and before any code change",
    "hypothesis": "F1 of docs/v2_rl_matd3_diagnostics.md: in patients who tolerate full dose, a higher dose raises "
                  "day-189 tumour control without adding severe neutropenia, and the critics value it below the "
                  "policy's own dose.",
    "H1_benefit": "zero-toxicity third (fixed-100 DSN = 0; analysis label only): mean dTC > 0 with the 95% CI "
                  "excluding 0, and mean dDSN < 0.5 day, in each arm and at each timepoint.",
    "H2_critic_error": "same states: mean critic dQ1 (100 mg vs the policy's dose) < 0 while the realised "
                       "Lagrangian change dG = dTC - lambda_ckpt * dDSN / 7 > 0, in each arm and at each timepoint.",
    "smoke_test": "an 8-episode-per-arm smoke test of the pipeline was run before the full intervention; the rule "
                  "was not changed after it (the text was aligned with the code, which already required every "
                  "timepoint).",
    "H3_observable": "reported, not a stop rule: the same effects in states that look tolerant AT THE VISIT "
                     "(all measured ANC draws of the current course >= 1.0), which a policy could act on.",
    "stop_rule": "stop before any training if H1 or H2 fails in either arm, or if a baseline does not reproduce.",
    "timepoints": "the visit of the policy's 2nd administered dose and of its 4th administered dose",
}


# ------------------------------------------------------------------------------------------------ repro
def _compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    drop = [c for c in ("elapsed_s",) if c in a or c in b]
    a = a.drop(columns=[c for c in drop if c in a]).reset_index(drop=True)
    b = b.drop(columns=[c for c in drop if c in b]).reset_index(drop=True)
    common = [c for c in a.columns if c in b.columns]
    same = len(a) == len(b) and a[common].equals(b[common])
    out = {"rows": [len(a), len(b)], "identical_on_common_columns": bool(same),
           "only_in_original": sorted(set(a.columns) - set(b.columns)),
           "only_in_rerun": sorted(set(b.columns) - set(a.columns))}
    if not same and len(a) == len(b):
        diff = (a[common] != b[common]) & ~(a[common].isna() & b[common].isna())
        out["differing_columns"] = diff.any()[diff.any()].index.tolist()[:10]
    return out


def _repro_one(task):
    orig, out, n = task
    orig, out = Path(orig), Path(out)
    exp = load_experiment(orig / "config.yaml")
    seed = int(orig.name.split("_")[-1])
    t0 = time.time()
    train(exp, seed, out, log=lambda *_: None, stop_after_episodes=n)
    res = {"run": f"{orig.parent.name}/{orig.name}", "episodes": n, "wall_s": round(time.time() - t0, 1)}
    for f in ("episodes.csv", "updates.csv", "selection.csv"):
        if not (out / f).exists():
            continue
        a, b = pd.read_csv(orig / f), pd.read_csv(out / f)
        a = a[a.episode < n]
        if f == "selection.csv":  # a run stopped early adds a final-episode selection row the original never had
            shared = set(a.episode) & set(b.episode)
            a, b = a[a.episode.isin(shared)], b[b.episode.isin(shared)]
        res[f] = _compare(a, b)
    return res


def cmd_repro(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(r, str(out / f"{Path(r).parent.name}__{Path(r).name}"), a.episodes) for r in a.runs]
    with mp.get_context("spawn").Pool(min(a.workers, len(tasks))) as pool:
        res = pool.map(_repro_one, tasks)
    ok = all(r[f]["identical_on_common_columns"] for r in res for f in ("episodes.csv", "updates.csv",
                                                                         "selection.csv") if f in r)
    (out / "repro_summary.json").write_text(json.dumps({"all_identical": ok, "runs": res}, indent=2))
    for r in res:
        print(r["run"], {f: r[f]["identical_on_common_columns"] for f in ("episodes.csv", "updates.csv",
                                                                         "selection.csv") if f in r},
              {f: r[f]["only_in_original"] for f in ("updates.csv",) if f in r and r[f]["only_in_original"]})
    print("ALL IDENTICAL" if ok else "MISMATCH")
    if not ok:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ intervention
class _Recorder(AgentPolicy):
    """The agent's own policy; records the observation and the administered dose count at each visit."""

    def __init__(self, learner, name):
        super().__init__(learner, name)
        self.obs: list[np.ndarray] = []

    def reset(self):
        self.obs = []

    def act(self, env):
        self.obs.append(env.observation(self.learner.layout.name))
        return super().act(env)


class _Override(Policy):
    """The agent's own policy except at ONE visit, where 100 mg/m^2 is requested instead."""

    def __init__(self, inner: AgentPolicy, visit: int, dose: float = 100.0):
        self.inner, self.visit, self.dose, self.k = inner, visit, dose, 0
        self.name = inner.name

    def reset(self):
        self.k = 0
        self.inner.reset()

    def act(self, env):
        k, self.k = self.k, self.k + 1
        if k == self.visit:
            return self.dose, None, {}
        return self.inner.act(env)


def critic_values(lr, obs: np.ndarray, dose: float | None) -> tuple[float, float]:
    """(Q1, min(Q1, Q2)) at observation ``obs`` for the requested dose ``dose`` (None = the policy's own action).
    Uses each learner's own critic input convention."""
    o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))
    with torch.no_grad():
        acts = lr.actions(o)
        if hasattr(lr, "executed"):  # sequential learners (original and bounded): executed-dose critic Q(o, m)
            m = lr.executed(acts) if dose is None else torch.full_like(acts[:, :1], dose / 50.0 - 1.0)
            x = torch.cat([o, m], dim=-1)
        else:
            if dose is not None:
                a_dose = torch.full_like(acts[:, :1], dose / 50.0 - 1.0)
                if lr.n_actions == 1:
                    acts = a_dose
                elif getattr(lr.spec, "type", "") == "matd3" and lr.spec.critic_input in ("executed", "raw_and_min"):
                    acts = torch.cat([a_dose, a_dose], dim=-1)  # both proposals at the dose -> min = dose
                else:
                    raise ValueError("unsupported learner for critic_values with a fixed dose")
            x = lr.critic_input(o, acts)
        q1, q2 = lr.critic1(x), lr.critic2(x)
    return float(q1), float(torch.minimum(q1, q2))


_LR_CACHE: dict = {}


def _learner(run: str, ckpt: str = "best"):
    key = (run, ckpt)
    if key not in _LR_CACHE:
        _LR_CACHE[key] = load_learner(Path(run) / f"{ckpt}.pt")
    return _LR_CACHE[key]


def _intervene_one(task):
    arm, run, idx, timepoints = task
    exp = load_experiment(CFG)
    key = report_keys(exp, "clean")[idx]
    lr = _learner(run)
    lam = float(lr.checkpoint_extra.get("lam_mean", np.nan))
    env = DosingEnv(exp.env, exp.reward)
    rec = _Recorder(lr, arm)
    base, visits = run_episode(env, rec, key, exp.noise.master_seed, exp.reward.kappa_days)
    feats = lr.layout.features
    rows = []
    dose_visits = [v["visit"] for v in visits if v["dose"] > 0]
    for k in timepoints:
        row = {"arm": arm, "run": run, "seed": int(Path(run).name.split("_")[-1]), "patient_id": base["patient_id"],
               "anc_set": base["anc_set"], "timepoint": f"dose{k}", "lam_ckpt": lam,
               "base_tc": base["tumour_control"], "base_dsn": base["dsn_days"], "base_cum": base["cum_dose"]}
        if len(dose_visits) < k:
            rows.append({**row, "eligible": False, "reason": "fewer doses"})
            continue
        v = dose_visits[k - 1]
        d0 = visits[v]["dose"]
        if d0 >= 99.5:
            rows.append({**row, "eligible": False, "reason": "already ~100", "visit": v, "orig_dose": d0})
            continue
        o = rec.obs[v]
        f = dict(zip(feats, o))
        dev, dvis = run_episode(env, _Override(AgentPolicy(lr, arm), v), key, exp.noise.master_seed,
                                exp.reward.kappa_days)
        assert all(abs(dvis[i]["dose"] - visits[i]["dose"]) < 1e-12 for i in range(v)), "pre-intervention diverged"
        assert abs(dvis[v]["dose"] - 100.0) < 1e-9
        q1_pi, qmin_pi = critic_values(lr, o, None)
        q1_100, qmin_100 = critic_values(lr, o, 100.0)
        later_orig = sum(x["dose"] for x in visits[v + 1:])
        later_dev = sum(x["dose"] for x in dvis[v + 1:])
        rows.append({**row, "eligible": True, "visit": v, "visit_day": visits[v]["visit_day"], "orig_dose": d0,
                     "dev_tc": dev["tumour_control"], "dev_dsn": dev["dsn_days"], "dev_cum": dev["cum_dose"],
                     "d_tc": dev["tumour_control"] - base["tumour_control"],
                     "d_dsn": dev["dsn_days"] - base["dsn_days"],
                     "d_cum": dev["cum_dose"] - base["cum_dose"], "d_later_dose": later_dev - later_orig,
                     "d_requested_holds": dev["requested_holds"] - base["requested_holds"],
                     "d_forced_holds": dev["forced_holds"] - base["forced_holds"],
                     "dQ1": q1_100 - q1_pi, "dQmin": qmin_100 - qmin_pi,
                     # what the policy could see at the intervention visit (measured labs of the current course)
                     "obs_min_anc_course": 5.0 * f["tox_min_anc_course"],
                     "obs_n_below_1": round(3 * f["tox_n_below_1_course"]),
                     "obs_n_below_severe": round(3 * f["tox_n_below_severe_course"])})
    return rows


def _boot_mean(df: pd.DataFrame, col: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a hierarchical bootstrap CI: patients resampled (all ANC rows together), seeds resampled."""
    rng = np.random.default_rng(seed)
    piv = df.pivot_table(index=["patient_id", "anc_set"], columns="seed", values=col)
    pats = piv.index.get_level_values(0)
    groups = [np.where(pats == p)[0] for p in pats.unique()]
    M = piv.to_numpy()
    reps = []
    for _ in range(n):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        cols = rng.integers(0, M.shape[1], M.shape[1])
        reps.append(np.nanmean(M[np.ix_(rows, cols)]))
    return float(np.nanmean(M)), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def cmd_intervene(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pre_registration.json").write_text(json.dumps(PRE_REGISTRATION, indent=2))
    exp = load_experiment(CFG)
    n = len(report_keys(exp, "clean"))
    tasks = []
    for spec in a.runs:  # "ARM=path"
        arm, run = spec.split("=", 1)
        tasks += [(arm, run, i, (2, 4)) for i in range(n if not a.limit else a.limit)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_intervene_one, tasks, chunksize=8)
    df = pd.DataFrame([r for rr in res for r in rr])
    # analysis-only label: susceptibility third from the saved fixed-100 evaluation (never a policy input)
    ep = pd.read_csv(a.susceptibility, low_memory=False)
    fx = ep[(ep.source == "report") & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(
        ["patient_id", "anc_set"]).dsn_days
    tert = pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("susceptibility")
    df = df.join(tert, on=["patient_id", "anc_set"])
    df["observed_at_visit"] = np.select(
        [df.obs_n_below_severe > 0, (df.obs_n_below_1 == 0) & (df.obs_min_anc_course >= 1.0)],
        ["severe draw seen", "tolerant-looking"], "intermediate")
    df["d_G"] = df.d_tc - df.lam_ckpt * df.d_dsn / 7.0
    df["d_G_frontier_price"] = df.d_tc - 0.227 * df.d_dsn / 7.0
    df.to_csv(out / "intervention_rows.csv", index=False, float_format="%.6g")
    el = df[df.eligible]
    summ = []
    for (arm, tp), g in el.groupby(["arm", "timepoint"]):
        for kind, col in (("all", None), ("susceptibility", "susceptibility"), ("observed", "observed_at_visit")):
            parts = [("all", g)] if col is None else list(g.groupby(col, observed=True))
            for lev, gg in parts:
                r = {"arm": arm, "timepoint": tp, "subset_kind": kind, "subset": lev, "n": len(gg),
                     "mean_orig_dose": gg.orig_dose.mean()}
                for c in ("d_tc", "d_dsn", "d_G", "d_G_frontier_price", "dQ1", "dQmin", "d_later_dose"):
                    m, lo, hi = _boot_mean(gg, c)
                    r.update({c: m, f"{c}_lo": lo, f"{c}_hi": hi})
                r["pct_dsn_increase"] = 100 * (gg.d_dsn > 0).mean()
                r["pct_critic_sign_matches_realised"] = 100 * (np.sign(gg.dQ1) == np.sign(gg.d_G)).mean()
                summ.append(r)
    S = pd.DataFrame(summ)
    S.to_csv(out / "intervention_summary.csv", index=False, float_format="%.5g")
    # overlap of the analysis label with what was observable at the visit
    el.groupby(["timepoint", "susceptibility", "observed_at_visit"], observed=True).size().unstack(
        "observed_at_visit").fillna(0).astype(int).to_csv(out / "intervention_label_overlap.csv")
    # decision rule
    dec = {}
    for arm in el.arm.unique():
        z = S[(S.arm == arm) & (S.subset == "zero-tox")]
        h1 = bool(((z.d_tc_lo > 0) & (z.d_dsn < 0.5)).all())
        h2 = bool(((z.dQ1 < 0) & (z.d_G > 0)).all())
        obs = S[(S.arm == arm) & (S.subset == "tolerant-looking")]
        dec[arm] = {"H1": h1, "H2": h2, "H3_dG_positive_in_tolerant_looking": bool((obs.d_G > 0).all())}
    proceed = all(v["H1"] and v["H2"] for v in dec.values())
    (out / "intervention_decision.json").write_text(json.dumps({"decision": dec, "proceed": proceed,
                                                                "wall_s": round(time.time() - t0)}, indent=2))
    print(json.dumps({"decision": dec, "proceed": proceed}, indent=2))


# ------------------------------------------------------------------------------------------------ evaluation
RECORD_FEATURES = ("n_doses_frac", "last_dose_frac", "tox_min_anc_course", "tox_n_below_severe_course",
                   "tox_n_below_1_course", "tox_below_hold", "onc_log_T_rel", "onc_log_T_trend")


def _keys(exp, source: str, noise: str):
    if source == "report":  # validation 100-199: reporting (primary)
        return report_keys(exp, noise)
    if source == "confirm":  # validation 25-99: secondary (used before in reward-design work and the history study)
        return validation_keys(exp, 25, 75, noise, exp.eval.noise_replicate)
    raise ValueError(source)


class _EvalRecorder(AgentPolicy):
    """The agent's own deterministic policy; records the observation and, for the sequential learner, both actors'
    recommendations at each visit (analysis only)."""

    def __init__(self, learner, name):
        super().__init__(learner, name)
        self.obs: list[np.ndarray] = []
        self.comp: list[dict] = []

    def reset(self):
        self.obs, self.comp = [], []

    def act(self, env):
        o = env.observation(self.learner.layout.name)
        self.obs.append(o)
        a = self.learner.act(o, explore=False)
        if hasattr(self.learner, "composition"):
            self.comp.append(self.learner.composition(a))
        doses = self.learner.to_dose(a)
        if len(doses) == 1:
            return float(doses[0]), None, {}
        return float(doses[0]), float(doses[1]), {}


_RULE_CACHE: dict = {}


def _eval_one(task):
    spec, source, noise, idx, keep_obs = task
    exp = load_experiment(CFG)
    key = _keys(exp, source, noise)[idx]
    env = DosingEnv(exp.env, exp.reward)
    obs = None
    if spec["kind"] == "agent":
        pol = _EvalRecorder(_learner(spec["run"], spec.get("ckpt", "best")), spec["name"])
    else:
        k = json.dumps(spec, sort_keys=True)
        if k not in _RULE_CACHE:
            _RULE_CACHE[k] = make_policy(spec)
        pol = _RULE_CACHE[k]
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days,
                              record_features=RECORD_FEATURES)
    if spec["kind"] == "agent":
        for v, c in zip(visits, pol.comp):
            v.update({f"seq_{k}": val for k, val in c.items()})
        if keep_obs:
            obs = np.stack(pol.obs).astype(np.float32)
    out.update(policy=spec["name"], group=spec.get("group", spec["name"]), kind=spec["kind"], source=source,
               seed=spec.get("seed", -1), ckpt=spec.get("ckpt", "best") if spec["kind"] == "agent" else "")
    for v in visits:
        v.update(policy=out["policy"], group=out["group"], source=source, ckpt=out["ckpt"])
    return out, visits, obs


def cmd_evaluate(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(CFG)
    agents = []
    for r in a.runs:
        r = Path(r)
        agents.append({"kind": "agent", "run": str(r), "name": f"{r.parent.name}/{r.name}", "group": r.parent.name,
                       "seed": int(r.name.split("_")[-1])})
    tuned = json.loads(Path(a.tuned).read_text())  # read only, never re-tuned
    refs = [{"kind": "fixed", "dose": 0.0, "name": "no_treatment"},
            {"kind": "fixed", "dose": 100.0, "name": "fixed_100"},
            {"kind": "two_draw_reduction", "name": "two_draw_reduction"},
            {"kind": "nadir_guided", "name": "nadir_guided"}]
    rules = [{**sp, "name": g} for g, sp in tuned.items()] + refs
    n = {src: len(_keys(exp, src, "clean")) for src in ("report", "confirm")}
    if a.limit:
        n = {k: min(v, a.limit) for k, v in n.items()}
    if a.part == "rules":
        agents = []
    elif a.part == "agents":
        rules = []
    tasks = []
    for noise in ("clean", "medium"):
        for src in ("report", "confirm"):
            tasks += [(sp, src, noise, i, src == "report") for sp in agents for i in range(n[src])]
            tasks += [(sp, src, noise, i, False) for sp in rules for i in range(n[src])]
        last = [{**sp, "ckpt": "last", "name": f"{sp['name']}@last", "group": f"{sp['group']}@last"} for sp in agents]
        tasks += [(sp, "report", noise, i, False) for sp in last for i in range(n["report"])]
    print(f"{len(tasks)} episodes", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_eval_one, tasks, chunksize=8)
    ep = pd.DataFrame([r[0] for r in res])
    vis = pd.DataFrame([v for r in res for v in r[1]])
    ep.to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    vis.to_csv(out / "visits.csv.gz", index=False, float_format="%.6g")
    # observations of the played validation states (report patients, best.pt) for the gradient probes
    meta, store = [], {}
    for t, r in zip(tasks, res):
        if r[2] is None:
            continue
        g = t[0]["group"]
        store.setdefault(g, []).append(r[2])
        for j in range(len(r[2])):
            meta.append({"group": g, "policy": t[0]["name"], "seed": t[0]["seed"], "noise": t[2],
                         "patient_id": r[0]["patient_id"], "anc_set": r[0]["anc_set"], "visit": j})
    if store:
        pd.DataFrame(meta).assign(row=lambda d: d.groupby("group").cumcount()).to_csv(out / "obs_index.csv.gz",
                                                                                         index=False)
        for g, arrs in store.items():
            np.savez_compressed(out / f"obs_{g}.npz", obs=np.concatenate(arrs))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


def cmd_merge(a) -> None:
    """Concatenate evaluation parts (episodes, visits, observation stores) into one evaluation directory."""
    import shutil

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.read_csv(Path(p) / "episodes.csv", low_memory=False) for p in a.parts]).to_csv(
        out / "episodes.csv", index=False, float_format="%.6g")
    pd.concat([pd.read_csv(Path(p) / "visits.csv.gz", low_memory=False) for p in a.parts]).to_csv(
        out / "visits.csv.gz", index=False, float_format="%.6g")
    idx = []
    for p in a.parts:
        for f in Path(p).glob("obs_*.npz"):
            if (out / f.name).exists():
                raise SystemExit(f"duplicate observation store {f.name}")
            shutil.copy(f, out / f.name)
        if (Path(p) / "obs_index.csv.gz").exists():
            idx.append(pd.read_csv(Path(p) / "obs_index.csv.gz"))
    if idx:  # row numbers are per observation store (group), so per-part indexes concatenate safely
        ix = pd.concat(idx)
        if ix.duplicated(["group", "row"]).any():
            raise SystemExit("an observation group appears in more than one part")
        ix.to_csv(out / "obs_index.csv.gz", index=False)
    print("merged", a.parts, "->", out)


def cmd_verify(a) -> None:
    """Recomputed rows (current code) vs the saved historical evaluations, value by value (CSV precision)."""
    new = pd.read_csv(Path(a.eval) / "episodes.csv", low_memory=False)
    cols = ["tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir"]
    key = ["policy", "source", "noise", "patient_id", "anc_set"]
    report = {}
    for label, path, _groups, filt in (
            ("history_eval", "results/v2rl/history_k10/eval/episodes.csv", None, None),
            ("study_k10", "results/v2rl/study_k10/episodes.csv", None, "rs1")):
        old = pd.read_csv(path, low_memory=False)
        old["ablate"] = old.ablate.fillna("") if "ablate" in old else ""
        old = old[old.ablate == ""]
        if filt == "rs1":
            old = old[old.resistance_scale == 1.0]
        if "ckpt" in old:
            old = old[old.ckpt.fillna("").isin(["", "best"]) | old.policy.str.endswith("@last")]
        j = new.merge(old[key + cols], on=key, suffixes=("", "_old"))
        per = {}
        grp_label = j.policy.str.split("/").str[0] + np.where(j.policy.str.endswith("@last"), "@last", "")
        for pol_group, g in j.groupby(grp_label):
            d = {c: float((g[c] - g[f"{c}_old"]).abs().max()) for c in cols}
            per[pol_group] = {"rows": int(len(g)), "max_abs_diff": d,
                              "identical_to_csv_precision": bool(all(
                                  ((g[c] - g[f"{c}_old"]).abs() <= 1e-5 * (1 + g[c].abs())).all() for c in cols))}
        report[label] = per
    ok = all(v["identical_to_csv_precision"] for per in report.values() for v in per.values())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "eval_reproduction.json").write_text(json.dumps({"all_identical": ok, **report}, indent=2))
    for lab, per in report.items():
        for g, v in per.items():
            print(f"{lab:12s} {g:40s} rows {v['rows']:6d} identical {v['identical_to_csv_precision']}")
    print("ALL IDENTICAL" if ok else "MISMATCH")


# ------------------------------------------------------------------------------------------------ probes
def _terms(lr, obs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-state actor-gradient terms at the deterministic policy, for each learner's real update pathway.

    * TD3: E = dQ1/da (a = the request).
    * MATD3 hard-min, executed-dose critic Q(o, m), m = min(a_O, a_X): the binding actor receives dQ1/dm, the other
      exactly 0 (torch.minimum gives 0.5 each at an exact tie).
    * Sequential: m = clamp(a_X + k a_O); g_O = Q_m I k, g_X = Q_m I (1 + k da_O/da_X) (SequentialMATD3Learner).
    Gradients are per normalised action unit; x0.2 converts to per +10 mg/m^2 of the request."""
    o = torch.as_tensor(obs, dtype=torch.float32)
    kind = type(lr).__name__
    if kind == "SequentialMATD3Learner":
        t = {k: v.detach().numpy() for k, v in lr.gradient_terms(o).items()}
        t["kind"] = kind
        t["dose"] = 50.0 * (np.clip(t["raw"], -1, 1) + 1.0)
        return t
    if kind == "SequentialBoundedMATD3Learner":  # headroom-scaled composition (added 2026-11-15)
        t = {k: v.detach().numpy() for k, v in lr.gradient_terms(o).items()}
        t["kind"] = kind
        t["dose"] = 50.0 * (t["m"] + 1.0)
        return t
    with torch.no_grad():
        acts = lr.actions(o)
    if kind == "TD3Learner":
        a = acts.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(lr.critic1(torch.cat([o, a], -1)).sum(), (a,))
        return {"kind": kind, "a": acts[:, 0].numpy(), "q_m": g[:, 0].numpy(), "dose": 50.0 * (acts[:, 0].numpy() + 1)}
    if lr.spec.critic_input != "executed":
        raise ValueError("probe written for TD3, the executed-dose MATD3 and the sequential MATD3")
    m = torch.minimum(acts[:, :1], acts[:, 1:]).clone().requires_grad_(True)
    (g,) = torch.autograd.grad(lr.critic1(torch.cat([o, m], -1)).sum(), (m,))
    ao, ax = acts[:, 0].numpy(), acts[:, 1].numpy()
    w = np.where(ao < ax, 1.0, np.where(ao == ax, 0.5, 0.0))
    return {"kind": kind, "a_o": ao, "a_x": ax, "q_m": g[:, 0].numpy(), "g_o": g[:, 0].numpy() * w,
            "g_x": g[:, 0].numpy() * (1 - w), "w_o": w, "dose": 50.0 * (np.minimum(ao, ax) + 1)}


def _summ(t: dict, mask: np.ndarray, forced_hold: np.ndarray | None = None) -> dict:
    s = 0.2
    r = {"n": int(mask.sum()), "dQ_per10mg_mean": float(t["q_m"][mask].mean() * s),
         "dQ_per10mg_abs": float(np.abs(t["q_m"][mask]).mean() * s),
         "frac_dQ_positive": float((t["q_m"][mask] > 0).mean()),
         "mean_dose": float(t["dose"][mask].mean())}
    if forced_hold is not None and (mask & forced_hold).any():
        r["dQ_abs_in_forced_hold_states_per10mg"] = float(np.abs(t["q_m"][mask & forced_hold]).mean() * s)
    if t["kind"] == "TD3Learner":
        a = t["a"][mask]
        r.update(actor_grad_abs_per10mg=r["dQ_per10mg_abs"], frac_actor_saturated=float((np.abs(a) > 0.99).mean()),
                 frac_at_max=float((a > 0.99).mean()), frac_at_zero=float((a < -0.99).mean()))
        return r
    ao, ax = t["a_o"][mask], t["a_x"][mask]
    r.update(onc_grad_abs_per10mg=float(np.abs(t["g_o"][mask]).mean() * s),
             tox_grad_abs_per10mg=float(np.abs(t["g_x"][mask]).mean() * s),
             frac_onc_grad_exactly_zero=float((t["g_o"][mask] == 0).mean()),
             frac_tox_grad_exactly_zero=float((t["g_x"][mask] == 0).mean()),
             frac_onc_saturated=float((np.abs(ao) > 0.99).mean()), frac_tox_saturated=float((np.abs(ax) > 0.99).mean()))
    if t["kind"] == "SequentialMATD3Learner":
        raw, resp = t["raw"][mask], t["resp"][mask]
        k = 0.4
        r.update(frac_clipped_high=float((raw > 1).mean()), frac_clipped_low=float((raw < -1).mean()),
                 frac_onc_increases=float((ao > 0).mean()), mean_adjust_mg=float(20 * ao.mean()),
                 mean_abs_adjust_mg=float(20 * np.abs(ao).mean()),
                 frac_adjust_at_bound=float((np.abs(ao) > 0.99).mean()),
                 onc_response_mg_per_mg_mean=float((k * resp).mean()),
                 onc_response_mg_per_mg_p10=float(np.percentile(k * resp, 10)),
                 onc_response_mg_per_mg_p90=float(np.percentile(k * resp, 90)),
                 tox_total_multiplier_mean=float((1 + k * resp).mean()),
                 frac_tox_multiplier_negative=float(((1 + k * resp) < 0).mean()))
    elif t["kind"] == "SequentialBoundedMATD3Learner":
        dose, d_tox = t["dose"][mask], 50.0 * (ax + 1.0)
        mult = t["dm_dx"][mask] + t["dm_do"][mask] * t["resp"][mask]  # total d m / d a_X
        r.update(frac_request_ge99=float((dose >= 99).mean()), frac_request_le1=float((dose <= 1).mean()),
                 frac_headroom_limited=float((np.abs(dose - d_tox) < 20 * np.abs(ao) - 1e-6).mean()),
                 frac_onc_increases=float((ao > 0).mean()), mean_adjust_mg=float((dose - d_tox).mean()),
                 mean_abs_adjust_mg=float(np.abs(dose - d_tox).mean()),
                 frac_adjust_at_bound=float((np.abs(ao) > 0.99).mean()),
                 min_dm_da_oncology=float(t["dm_do"][mask].min()), min_dm_da_toxicity=float(t["dm_dx"][mask].min()),
                 onc_response_mg_per_mg_mean=float((t["dm_do"][mask] * t["resp"][mask]).mean()),
                 tox_total_multiplier_mean=float(mult.mean()), frac_tox_multiplier_negative=float((mult < 0).mean()))
    else:
        r.update(frac_onc_binds=float((t["w_o"][mask] == 1).mean()))
    return r


def cmd_probe(a) -> None:
    """Gradient, saturation and dose-sensitivity diagnostics (validation states of the evaluation + replay buffer)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = Path(a.eval)
    idx = pd.read_csv(ev / "obs_index.csv.gz")
    epi = pd.read_csv(ev / "episodes.csv", low_memory=False)
    fx = epi[(epi.source == "report") & (epi.noise == "clean") & (epi.group == "fixed_100")].set_index(
        ["patient_id", "anc_set"]).dsn_days
    tert = pd.qcut(fx.rank(method="first"), 3, labels=["zero-tox", "mid", "high"]).rename("tert")
    idx = idx.join(tert, on=["patient_id", "anc_set"])
    rows, buf_rows, pref_rows, cov_rows = [], [], [], []
    for run in a.runs:
        run = Path(run)
        g = run.parent.name
        z = np.load(ev / f"obs_{g}.npz")["obs"]
        seed = int(run.name.split("_")[-1])
        lr = load_learner(run / "best.pt")
        feats = lr.layout.features
        fh_i = feats.index("tox_below_hold")
        for noise in ("clean", "medium"):
            sel = idx[(idx.group == g) & (idx.seed == seed) & (idx.noise == noise)]
            obs = z[sel.row.to_numpy()]
            t = _terms(lr, obs)
            forced = obs[:, fh_i] > 0.5
            after1 = (obs[:, feats.index("n_doses_frac")] > 0)
            for tag, msk in [("all", np.ones(len(sel), bool)), ("forced_hold_states", forced),
                             *[(f"{q}", (sel.tert == q).to_numpy()) for q in ("zero-tox", "mid", "high")],
                             *[(f"{q}_after_course1", (sel.tert == q).to_numpy() & after1)
                               for q in ("zero-tox", "high")]]:
                if msk.any():
                    rows.append({"group": g, "seed": seed, "noise": noise, "subset": tag,
                                 **_summ(t, msk, forced)})
            if noise == "clean":  # critic dose preference after course 1 (as in the diagnostics)
                o = torch.as_tensor(obs[after1], dtype=torch.float32)
                with torch.no_grad():
                    acts = lr.actions(o)
                    kind = type(lr).__name__

                    def q_at(m_norm, o=o, lr=lr):  # TD3 Q(o, a) and the executed-dose critics Q(o, m)
                        return lr.critic1(torch.cat([o, m_norm], -1))[:, 0]
                    if kind == "TD3Learner":
                        m0 = acts
                    elif hasattr(lr, "executed"):  # sequential learners (original and bounded)
                        m0 = lr.executed(acts)
                    else:
                        m0 = torch.minimum(acts[:, :1], acts[:, 1:])
                    q0 = q_at(m0)
                    qmax = q_at(torch.ones_like(m0))
                    qp = q_at((m0 + 0.2).clamp(-1, 1))
                    qm = q_at((m0 - 0.2).clamp(-1, 1))
                tt = sel[after1].tert.to_numpy()
                for q in ("zero-tox", "mid", "high"):
                    k = tt == q
                    pref_rows.append({"group": g, "seed": seed, "tert": q,
                                      "dQ_to_max_dose": float((qmax - q0)[k].mean()),
                                      "dQ_plus10mg": float((qp - q0)[k].mean()),
                                      "dQ_minus10mg": float((qm - q0)[k].mean()),
                                      "frac_states_max_preferred": float(((qmax - q0)[k] > 0).float().mean())})
        # training-time view: last.pt on its own replay states
        lr_last = load_learner(run / "last.pt")
        zb = np.load(run / "last_buffer.npz")
        B = zb["obs"][: int(zb["size"])]
        A = zb["actions"][: int(zb["size"])]
        ix = np.random.default_rng(0).choice(len(B), size=min(8192, len(B)), replace=False)
        tb = _terms(lr_last, B[ix])
        buf_rows.append({"group": g, "seed": seed, **_summ(tb, np.ones(len(ix), bool), B[ix][:, fh_i] > 0.5)})
        # exploration coverage: executed dose in tolerant-looking training states (course draws all >= 1.0)
        if hasattr(lr, "executed"):  # sequential learners (original and bounded): their own composition
            dose = lr.to_dose(A)
        elif lr.n_actions == 2:
            dose = 50 * (A.min(axis=1) + 1)
        else:
            dose = 50 * (A[:, 0] + 1)
        tol = (B[:, feats.index("n_doses_frac")] > 0) & (B[:, feats.index("tox_n_below_1_course")] == 0) & (
            B[:, feats.index("tox_min_anc_course")] * 5 >= 1.0)
        cov_rows.append({"group": g, "seed": seed, "pct_tolerant_states": 100 * tol.mean(),
                         "pct_dose_ge95_in_tolerant": 100 * (dose[tol] >= 95).mean(),
                         "median_dose_tolerant": float(np.median(dose[tol])),
                         "pct_dose_ge95_all": 100 * (dose >= 95).mean()})
    pd.DataFrame(rows).to_csv(out / "gradients_validation.csv", index=False, float_format="%.4g")
    pd.DataFrame(buf_rows).to_csv(out / "gradients_replay_last.csv", index=False, float_format="%.4g")
    pd.DataFrame(pref_rows).to_csv(out / "critic_dose_preference.csv", index=False, float_format="%.4g")
    pd.DataFrame(cov_rows).to_csv(out / "replay_coverage.csv", index=False, float_format="%.4g")
    print("wrote", out)


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("repro")
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--episodes", type=int, default=260)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    i = sub.add_parser("intervene")
    i.add_argument("--runs", nargs="+", required=True, help="ARM=run_dir")
    i.add_argument("--out", required=True)
    i.add_argument("--susceptibility", default="results/v2rl/history_k10/eval/episodes.csv")
    i.add_argument("--workers", type=int, default=7)
    i.add_argument("--limit", type=int, default=0, help="smoke test only: first N episodes per run")
    e = sub.add_parser("evaluate")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--tuned", default=TUNED)
    e.add_argument("--workers", type=int, default=7)
    e.add_argument("--limit", type=int, default=0, help="smoke test only: first N episodes per patient set")
    e.add_argument("--part", choices=["all", "rules", "agents"], default="all",
                   help="evaluate only the rules or only the agents (merge the parts with the 'merge' command)")
    mg = sub.add_parser("merge")
    mg.add_argument("--parts", nargs="+", required=True)
    mg.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--eval", required=True)
    v.add_argument("--out", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"repro": cmd_repro, "intervene": cmd_intervene, "evaluate": cmd_evaluate, "verify": cmd_verify,
     "probe": cmd_probe, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
