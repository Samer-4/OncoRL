#!/usr/bin/env python
"""OncoRL v2 MATD3 follow-up study driver (research only).

    python scripts/v2rl_study.py tune     --config configs/v2rl/pilot.yaml --out results/v2rl/study_k10
    python scripts/v2rl_study.py project  --config ... --out ... --runs results/v2rl/pilot/*/seed_*
    python scripts/v2rl_study.py evaluate --config ... --out ... --runs ... [--resistance 1.0 0.5 2.0 0.001]

Subcommands:

* **tune.** Tunes three rule-based families on TRAINING patients 0–99 × 4 ANC models (clean observations), for every
  κ in --kappas:
  * fixed dose;
  * time-only geometric taper;
  * ANC-guided titration.

  The selected parameters maximise mean tumour control subject to mean DSN ≤ κ, pooled over ANC models, which is
  the agents' constraint. Feasibility is then checked on validation selection patients 0–24. The validation
  reporting patients (100–199) and the test cohort are never used for tuning.
* **project.** For each agent run, records the mean dose request by visit day on training patients 0–49 × 4 ANC
  models (requests, not executed doses, because the replayed schedule is again subject to the mandatory holds).
  This is the agent's *open-loop projection*: a time-only schedule built from the agent's own behaviour.
* **evaluate.** Runs on identical validation reporting patients and noise seeds (paired):
  * every agent;
  * the agents' patient-history ablations (tox / onc / patient features replaced by training means);
  * the open-loop projections;
  * the tuned baselines;
  * the fixed reference rules.

  This is repeated at each evaluation noise level, and on clean observations at each resistance scale
  (sensitivity analysis).
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import EnvSpec, load_experiment
from oncorl.v2rl.data import report_keys, selection_keys, train_keys, validation_keys
from oncorl.v2rl.env import (
    HISTORY_FEATURES,
    HISTORY_ONCOLOGY_FEATURES,
    HISTORY_TOXICITY_FEATURES,
    ONCOLOGY_FEATURES,
    TOXICITY_FEATURES,
    DosingEnv,
)
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import AblatedAgentPolicy, AgentPolicy, make_policy
from oncorl.v2rl.rollout import run_episode

ABLATIONS = {"tox": TOXICITY_FEATURES, "onc": ONCOLOGY_FEATURES, "patient": ONCOLOGY_FEATURES + TOXICITY_FEATURES}
# history_v1 agents: a patient-measurement ablation also removes the history features derived from those measurements;
# "hist" removes only the 7 appended history features. Features absent from a run's layout are skipped.
ABLATIONS_HISTORY = {"tox": TOXICITY_FEATURES + HISTORY_TOXICITY_FEATURES,
                     "onc": ONCOLOGY_FEATURES + HISTORY_ONCOLOGY_FEATURES,
                     "patient": ONCOLOGY_FEATURES + TOXICITY_FEATURES + HISTORY_TOXICITY_FEATURES
                     + HISTORY_ONCOLOGY_FEATURES,
                     "hist": HISTORY_FEATURES}
_CACHE: dict = {}


def _keys(exp, source: str, noise: str):
    if source == "report":
        return report_keys(exp, noise)
    if source == "selection":
        return [k.__class__(k.draw, k.anc_set, noise, k.replicate) for k in selection_keys(exp)]
    if source == "tune":
        return train_keys(exp, 0, 100, noise)
    if source == "project":
        return train_keys(exp, 0, 50, noise)
    if source == "confirm":  # validation 25..99: never used to evaluate or choose any RL agent (history study, secondary)
        return validation_keys(exp, 25, 75, noise, exp.eval.noise_replicate)
    raise ValueError(source)


def _build(spec: dict):
    key = json.dumps(spec, sort_keys=True)
    if key not in _CACHE:
        if spec["kind"] == "agent":
            lr = load_learner(Path(spec["run"]) / f"{spec.get('ckpt', 'best')}.pt")
            if spec.get("ablate"):
                z = np.load(Path(spec["run"]) / "last_buffer.npz")
                means = z["obs"][: int(z["size"])].mean(axis=0)
                feats = lr.layout.features
                table = ABLATIONS if lr.layout.name == "base" else ABLATIONS_HISTORY
                if spec["ablate"] not in table:
                    raise ValueError(f"ablation {spec['ablate']!r} undefined for layout {lr.layout.name}")
                idx = [feats.index(f) for f in table[spec["ablate"]]]
                _CACHE[key] = AblatedAgentPolicy(lr, spec["name"], {i: float(means[i]) for i in idx})
            else:
                _CACHE[key] = AgentPolicy(lr, spec["name"])
        else:
            _CACHE[key] = make_policy(spec)
    return _CACHE[key]


RECORD_FEATURES = ("n_doses_frac", "last_dose_frac", "tox_min_anc_course", "tox_n_below_severe_course",
                   "toxh_depth_last", "onc_log_T_rel", "onc_log_T_trend")  # history study: per-visit analysis only


def _work(task):
    cfg, spec, source, noise, idx, rscale = task[:6]
    record = task[6] if len(task) > 6 else ()
    exp = load_experiment(cfg)
    key = _keys(exp, source, noise)[idx]
    env_spec = EnvSpec(**{**exp.env.__dict__, "resistance_scale": rscale})
    env = DosingEnv(env_spec, exp.reward)
    pol = _build(spec)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days, record_features=record)
    out.update(policy=spec.get("name", pol.name), group=spec.get("group", spec.get("name", pol.name)),
               kind=spec["kind"], ablate=spec.get("ablate") or "", resistance_scale=rscale, source=source,
               seed=spec.get("seed", -1), ckpt=spec.get("ckpt", "best") if spec["kind"] == "agent" else "")
    for v in visits:
        v.update(policy=out["policy"], group=out["group"], resistance_scale=rscale, source=source)
    return out, visits


def run_tasks(tasks, workers: int):
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_work, tasks, chunksize=8)
    return pd.DataFrame([r[0] for r in res]), pd.DataFrame([v for r in res for v in r[1]])


# ------------------------------------------------------------------------------------------------ tune
def tuning_grid() -> list[dict]:
    g = [{"kind": "fixed", "dose": float(d)} for d in np.arange(40, 100.01, 2.5)]
    g += [{"kind": "taper", "start": float(s), "ratio": float(r)}
          for s, r in itertools.product((60, 70, 80, 90, 100), (0.98, 0.95, 0.92, 0.90, 0.85, 0.80))]
    g += [{"kind": "titrate", "start": float(s), "down": float(d), "up": float(u)}
          for s, d, u in itertools.product((50, 60, 70, 80, 90, 100), (10, 20), (0, 10))]
    return g


def cmd_tune(a, exp, out):
    grid = tuning_grid()
    for sp in grid:
        sp["name"] = make_policy(sp).name
    n = len(_keys(exp, "tune", "clean"))
    ep, _ = run_tasks([(a.config, sp, "tune", "clean", i, 1.0) for sp in grid for i in range(n)], a.workers)
    tab = ep.groupby("policy").agg(kind=("kind", "first"), tumour_control=("tumour_control", "mean"),
                                   dsn=("dsn_days", "mean"), cum_dose=("cum_dose", "mean")).reset_index()
    tab.to_csv(out / "tuning_table.csv", index=False, float_format="%.5g")
    chosen = {}
    for kappa in a.kappas:
        for fam in ("fixed", "taper", "titrate"):
            t = tab[(tab.kind == fam) & (tab.dsn <= kappa)]
            if len(t):
                best = t.sort_values("tumour_control", ascending=False).iloc[0]
                sp = dict(next(s for s in grid if s["name"] == best.policy))
                sp.update(group=f"tuned_{fam}_k{kappa:g}", tuned_kappa=kappa, tune_dsn=float(best.dsn),
                          tune_tumour_control=float(best.tumour_control))
                chosen[sp["group"]] = sp
    # feasibility check on validation selection patients 0..24 (never the reporting patients)
    specs = list(chosen.values())
    n_sel = len(_keys(exp, "selection", "clean"))
    ep2, _ = run_tasks([(a.config, {**sp, "name": sp["group"]}, "selection", "clean", i, 1.0)
                        for sp in specs for i in range(n_sel)], a.workers)
    chk = ep2.groupby("policy").agg(sel_tumour_control=("tumour_control", "mean"), sel_dsn=("dsn_days", "mean"))
    for g, sp in chosen.items():
        sp["selection_dsn"] = float(chk.loc[g, "sel_dsn"])
        sp["selection_tumour_control"] = float(chk.loc[g, "sel_tumour_control"])
    (out / "tuned_baselines.json").write_text(json.dumps(chosen, indent=2))
    print(pd.DataFrame(chosen.values())[["group", "name", "tune_dsn", "tune_tumour_control", "selection_dsn",
                                         "selection_tumour_control"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ project
def _agent_specs(runs: list[str]) -> list[dict]:
    specs = []
    for r in runs:
        r = Path(r)
        specs.append({"kind": "agent", "run": str(r), "name": f"{r.parent.name}/{r.name}", "group": r.parent.name,
                      "seed": int(r.name.split("_")[-1])})
    return specs


def cmd_project(a, exp, out):
    specs = _agent_specs(a.runs)
    n = len(_keys(exp, "project", "clean"))
    _, vis = run_tasks([(a.config, sp, "project", "clean", i, 1.0) for sp in specs for i in range(n)], a.workers)
    proj = {}
    for (pol, grp), g in vis.groupby(["policy", "group"]):
        # mean REQUEST (min of proposal and ceiling), not executed dose: replaying the schedule re-applies the
        # environment's mandatory holds, so averaging executed doses (holds = 0) would count holds twice
        m = g.groupby("visit_day")["request"].mean()
        proj[pol] = {"kind": "schedule", "name": f"openloop[{pol}]", "group": f"openloop[{grp}]",
                     "days": m.index.tolist(), "doses": m.values.tolist(), "seed": int(pol.split("_")[-1])}
    (out / "openloop_projections.json").write_text(json.dumps(proj, indent=1))
    print(f"projected {len(proj)} agents")


# ------------------------------------------------------------------------------------------------ evaluate
def cmd_evaluate(a, exp, out):
    agents = _agent_specs(a.runs)
    tuned = json.loads((out / "tuned_baselines.json").read_text())
    pj = out / "openloop_projections.json"
    proj = json.loads(pj.read_text()) if pj.exists() else {}
    refs = [{"kind": "fixed", "dose": 0.0, "name": "no_treatment"},
            {"kind": "fixed", "dose": 100.0, "name": "fixed_100"},
            {"kind": "two_draw_reduction", "name": "two_draw_reduction"},
            {"kind": "nadir_guided", "name": "nadir_guided"}]
    tuned_specs = [{**sp, "name": g} for g, sp in tuned.items()]
    main = agents + tuned_specs + refs
    tasks = []
    nrep = len(report_keys(exp, "clean"))
    for noise in exp.eval.noise_levels:
        for sp in main:
            tasks += [(a.config, sp, "report", noise, i, 1.0) for i in range(nrep)]
    diag = [{**sp, "ablate": ab, "name": f"{sp['name']}|no-{ab}", "group": f"{sp['group']}|no-{ab}"}
            for sp in agents for ab in ABLATIONS] + list(proj.values())
    tasks += [(a.config, sp, "report", "clean", i, 1.0) for sp in diag for i in range(nrep)]
    sens = agents + [sp for sp in tuned_specs if sp.get("tuned_kappa") == 10.0] + refs
    for rs in a.resistance:
        if rs != 1.0:
            tasks += [(a.config, sp, "report", "clean", i, rs) for sp in sens for i in range(nrep)]
    print(f"{len(tasks)} episodes")
    ep, vis = run_tasks(tasks, a.workers)
    ep.to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    vis.to_csv(out / "visits.csv.gz", index=False, float_format="%.6g")
    print(f"wrote {out}")


# ------------------------------------------------------------------------------------------------ history study
def cmd_history_evaluate(a, exp, out):
    """History-aware study (κ = 10): original and history agents, rules unchanged and NOT re-tuned.

    * best.pt: reporting patients 100-199 (primary) and confirmation patients 25-99 (secondary), clean + medium;
    * last.pt (no validation-based checkpoint selection): reporting patients, clean + medium (sensitivity);
    * evaluation-time ablations (clean, reporting, best.pt): tox / onc for every agent, plus hist for history agents;
    * every tuned baseline (read from --tuned, never re-tuned) and the fixed reference rules on both patient sets.
    The test cohort is never built."""
    agents = _agent_specs(a.runs)
    tuned = json.loads(Path(a.tuned).read_text())
    refs = [{"kind": "fixed", "dose": 0.0, "name": "no_treatment"},
            {"kind": "fixed", "dose": 100.0, "name": "fixed_100"},
            {"kind": "two_draw_reduction", "name": "two_draw_reduction"},
            {"kind": "nadir_guided", "name": "nadir_guided"}]
    rules = [{**sp, "name": g} for g, sp in tuned.items()] + refs
    n = {src: len(_keys(exp, src, "clean")) for src in ("report", "confirm")}
    if a.limit_patients:  # smoke testing only: first k patients (x 4 ANC models) of each set
        n = {src: min(v, 4 * a.limit_patients) for src, v in n.items()}
    rec = RECORD_FEATURES
    tasks = []
    for noise in ("clean", "medium"):
        for src in ("report", "confirm"):
            tasks += [(a.config, sp, src, noise, i, 1.0, rec) for sp in agents + rules for i in range(n[src])]
        last = [{**sp, "ckpt": "last", "name": f"{sp['name']}@last", "group": f"{sp['group']}@last"} for sp in agents]
        tasks += [(a.config, sp, "report", noise, i, 1.0, rec) for sp in last for i in range(n["report"])]
    abl = []
    for sp in agents:
        for ab in (("tox", "onc", "hist") if "-hist" in sp["group"] else ("tox", "onc")):
            abl.append({**sp, "ablate": ab, "name": f"{sp['name']}|no-{ab}", "group": f"{sp['group']}|no-{ab}"})
    tasks += [(a.config, sp, "report", "clean", i, 1.0, rec) for sp in abl for i in range(n["report"])]
    print(f"{len(tasks)} episodes", flush=True)
    ep, vis = run_tasks(tasks, a.workers)
    ep.to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    vis.to_csv(out / "visits.csv.gz", index=False, float_format="%.6g")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["tune", "project", "evaluate", "history-evaluate"])
    ap.add_argument("--limit-patients", type=int, default=0, help="history-evaluate smoke test only")
    ap.add_argument("--tuned", default="results/v2rl/study_k10/tuned_baselines.json",
                    help="history-evaluate: tuned rule parameters (read only; never re-tuned)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--kappas", nargs="*", type=float, default=[5.0, 10.0, 15.0, 20.0])
    ap.add_argument("--resistance", nargs="*", type=float, default=[1.0])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    exp = load_experiment(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"tune": cmd_tune, "project": cmd_project, "evaluate": cmd_evaluate,
     "history-evaluate": cmd_history_evaluate}[a.command](a, exp, out)


if __name__ == "__main__":
    main()
