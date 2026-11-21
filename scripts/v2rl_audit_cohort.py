#!/usr/bin/env python
"""Pre-registered synthetic AUDIT cohort for the action-boundary study (research only): evaluated exactly once.

    python scripts/v2rl_audit_cohort.py register --out results/v2rl/bounded_k10/audit_cohort
    python scripts/v2rl_audit_cohort.py evaluate --out results/v2rl/bounded_k10/audit_cohort --workers 8
    python scripts/v2rl_audit_cohort.py analyse  --out results/v2rl/bounded_k10/audit_cohort   # read-only

Cohort: 200 synthetic patients from ``oncorl.pmx.population.draw_patient(master_seed=20261112, cohort="audit",
cohort_index=3, patient_index=0..199)``, validated exactly like ``population.build_cohort`` (every ANC parameter set;
invalid draws are excluded explicitly and never resampled). Cohort index 3 is not used by the population module
(train 0, validation 1, test 2): every patient stream and every observation-noise stream (keyed by the same spawn key)
is disjoint from the training, validation and held-out test cohorts. The held-out test cohort is never built.

``register`` (run BEFORE any bounded model exists) freezes: the cohort (SHA-256 of every patient deviate), the
policies and checkpoints to evaluate, the frozen rule parameters (SHA-256 of tuned_baselines.json), the noise levels,
the metrics, contrasts, uncertainty methods and decision rule (SHA-256 of scripts/v2rl_bounded_stats.py and of this
file). ``evaluate`` refuses to run unless every hash still matches and no evaluation exists; it evaluates once.
Nothing (model, checkpoint, rule, threshold, analysis) is changed after audit results are seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS, load_experiment  # noqa: E402
from oncorl.v2rl.data import EpisodeKey, cohort  # noqa: E402

MASTER_SEED, COHORT_NAME, COHORT_INDEX, N_PATIENTS = 20261112, "audit", 3, 200
CFG = "configs/v2rl/pilot.yaml"  # environment / reward / noise settings shared by every kappa = 10 arm
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
STATS = "scripts/v2rl_bounded_stats.py"
REG = "preregistration.json"
RUNS = {"A1": "results/v2rl/pilot/td3_clean_k10", "C1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10",
        "B1": "results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10"}
RULES = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
NOISE = ("clean", "medium")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit_draws() -> tuple[list[pop.PatientDraw], list[dict]]:
    if COHORT_INDEX in pop.COHORT_INDEX.values():
        raise RuntimeError("cohort index 3 is now used by the population module; the audit cohort must move")
    draws, excluded = [], []
    for i in range(N_PATIENTS):
        d = pop.draw_patient(MASTER_SEED, COHORT_NAME, COHORT_INDEX, i)
        try:
            for key in pop.ANC_PARAMETER_SETS:
                pop.individualize(d, key, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=5.0)
            draws.append(d)
        except pop.InvalidDrawError as exc:
            excluded.append({"patient_id": d.patient_id, "reason": f"invalid: {exc}"})
    return draws, excluded


def cohort_hash(draws) -> str:
    h = hashlib.sha256()
    for d in draws:
        h.update(json.dumps([d.patient_id, d.spawn_key, sorted(d.z.items()), d.z_lesion, d.z_iov]).encode())
    return h.hexdigest()


def _disjointness(draws) -> dict:
    keys = {d.spawn_key for d in draws}
    z = np.array([[d.z[k] for k in sorted(d.z)] for d in draws])
    out = {"audit_spawn_keys": f"({COHORT_INDEX}, 0..{N_PATIENTS - 1})", "population_cohort_indices": pop.COHORT_INDEX}
    for name in ("train", "validation"):
        c = cohort(name, MASTER_SEED)
        other = np.array([[d.z[k] for k in sorted(d.z)] for d in c])
        dist = np.sqrt(((z[:, None, :] - other[None, :, :]) ** 2).sum(-1)).min()
        out[name] = {"shared_spawn_keys": len(keys & {d.spawn_key for d in c}), "shared_patient_ids":
                     len({d.patient_id for d in draws} & {d.patient_id for d in c}),
                     "min_euclidean_distance_patient_deviates": float(dist)}
    out["test"] = "never built (the RL data module raises for 'test'); its spawn keys are (2, i), disjoint from (3, i)"
    return out


def cmd_register(a) -> None:
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / REG).exists():
        sys.exit(f"{out / REG} exists; a registration is never overwritten")
    draws, excluded = audit_draws()
    b1_exists = any((ROOT / RUNS["B1"]).glob("seed_*/best.pt"))
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip(),
        "bounded_models_existed_at_registration": b1_exists,
        "cohort": {"generator": "oncorl.pmx.population.draw_patient", "master_seed": MASTER_SEED,
                   "cohort_name": COHORT_NAME, "cohort_index": COHORT_INDEX, "patients_drawn": N_PATIENTS,
                   "validation": "individualize for every ANC parameter set (nonmem CVs, default lesions, "
                                 "circ0 5.0), as population.build_cohort", "excluded": excluded,
                   "patients_included": len(draws), "sha256_patient_deviates": cohort_hash(draws),
                   "disjointness": _disjointness(draws)},
        "episodes": {"anc_models": list(ANC_SETS), "noise_levels": list(NOISE), "noise_replicate": 0,
                     "environment_config": CFG, "environment_config_sha256": _sha(ROOT / CFG)},
        "policies": {"agents": {k: [f"{v}/seed_{s}/best.pt" for s in range(5)] for k, v in RUNS.items()},
                     "rules": list(RULES) + ["fixed_100 (susceptibility thirds only)"],
                     "rule_parameters": TUNED, "rule_parameters_sha256": _sha(ROOT / TUNED),
                     "checkpoint_hashes": "recorded by evaluate before any episode is run"},
        "analysis": {"primary": "clean noise; contrast B1 - C1 on matched-toxicity tumour control (adj)",
                     "secondary": ["B1 - A1", "B1 - D", "C1 - A1", "C1 - D", "A1 - D", "raw TC and DSN",
                                   "medium noise"],
                     "methods": "scripts/v2rl_bounded_stats.py: polyline titration frontier (kappa 5/10/15/20) "
                                "recomputed on the audit cohort with support flags; hierarchical percentile "
                                "bootstrap (2000 replicates, patients clustered, C-family seeds paired) and "
                                "seed-level t intervals",
                     "decision_rule": "a difference is called only if both 95% intervals exclude zero",
                     "stats_module_sha256": _sha(ROOT / STATS), "this_script_sha256": _sha(Path(__file__)),
                     "bootstrap_replicates": 2000},
        "single_use": "evaluated exactly once after the main validation analysis; no model, checkpoint, rule, "
                      "threshold or analysis is changed afterwards; results are reported whatever they show",
    }
    (out / REG).write_text(json.dumps(reg, indent=2))
    print("registered", out / REG, "| included", len(draws), "| excluded", len(excluded))


def _eval_one(task):
    from oncorl.v2rl.env import DosingEnv
    from oncorl.v2rl.learners import load_learner
    from oncorl.v2rl.policies import AgentPolicy, FixedDose, make_policy
    from oncorl.v2rl.rollout import run_episode

    spec, noise, pidx, anc = task
    exp = load_experiment(ROOT / CFG)
    draws, _ = _DRAWS if _DRAWS else _load_draws()
    key = EpisodeKey(draws[pidx], anc, noise, 0)
    if spec["kind"] == "agent":
        if spec["path"] not in _LR:
            _LR[spec["path"]] = load_learner(ROOT / spec["path"])
        pol = AgentPolicy(_LR[spec["path"]], spec["name"])
    elif spec["kind"] == "fixed100":
        pol = FixedDose(100.0)
    else:
        pol = make_policy(spec["params"])
    o, v = run_episode(DosingEnv(exp.env, exp.reward), pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    given = [x["dose"] for x in v if not x["held"]]
    o.update(group=spec["group"], seed=spec.get("seed", -1), kind=spec["kind"], policy=spec["name"], source="audit",
             n_visits=len(v), share_doses_ge99=float(np.mean(np.asarray(given) >= 99.0)) if given else np.nan,
             share_held=float(np.mean([x["held"] for x in v])))
    return o


_DRAWS: list = []
_LR: dict = {}


def _load_draws():
    _DRAWS.extend([audit_draws()[0], None])
    return _DRAWS


def cmd_evaluate(a) -> None:
    out = ROOT / a.out
    reg = json.loads((out / REG).read_text())
    if (out / "episodes.csv").exists():
        sys.exit("the audit cohort has already been evaluated; it is evaluated exactly once")
    draws, _ = audit_draws()
    checks = {"cohort": cohort_hash(draws) == reg["cohort"]["sha256_patient_deviates"],
              "rules": _sha(ROOT / TUNED) == reg["policies"]["rule_parameters_sha256"],
              "environment": _sha(ROOT / CFG) == reg["episodes"]["environment_config_sha256"],
              "stats": _sha(ROOT / STATS) == reg["analysis"]["stats_module_sha256"]}
    if not all(checks.values()):
        sys.exit(f"registration mismatch: {checks}")
    tuned = json.loads((ROOT / TUNED).read_text())
    specs, ck = [], {}
    for paths in reg["policies"]["agents"].values():
        for s, p in enumerate(paths):
            if not (ROOT / p).exists():
                sys.exit(f"missing registered checkpoint {p}")
            ck[p] = _sha(ROOT / p)
            g = Path(p).parent.parent.name
            specs.append({"kind": "agent", "path": p, "name": f"{g}/seed_{s}", "group": g, "seed": s})
    specs += [{"kind": "rule", "params": tuned[r], "name": r, "group": r} for r in RULES]
    specs.append({"kind": "fixed100", "name": "fixed_100", "group": "fixed_100"})
    (out / "checkpoint_hashes.json").write_text(json.dumps(ck, indent=2))
    tasks = [(sp, nz, i, anc) for nz in NOISE for sp in specs for i in range(len(draws)) for anc in ANC_SETS]
    print(f"{len(tasks)} episodes", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_eval_one, tasks, chunksize=16)
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    print(f"wrote {out / 'episodes.csv'} ({time.time() - t0:.0f} s)")
    cmd_analyse(a)


def cmd_analyse(a) -> None:
    import v2rl_bounded_stats as S

    out = ROOT / a.out
    reg = json.loads((out / REG).read_text())
    if _sha(ROOT / STATS) != reg["analysis"]["stats_module_sha256"]:
        sys.exit("analysis module changed since registration; refusing to analyse")
    ep = pd.read_csv(out / "episodes.csv", low_memory=False)
    res = []
    for noise in NOISE:
        p = S.Panel(ep[ep.noise == noise])
        res.append(S.contrast_table(p, reg["analysis"]["bootstrap_replicates"]).assign(noise=noise))
        S.arm_table(p, reg["analysis"]["bootstrap_replicates"]).assign(noise=noise).to_csv(
            out / f"arms_{noise}.csv", index=False, float_format="%.5g")
    pd.concat(res).to_csv(out / "contrasts.csv", index=False, float_format="%.5g")
    agents = ep[ep.kind == "agent"].groupby(["group", "noise"]).agg(
        share_doses_ge99=("share_doses_ge99", "mean"), share_held=("share_held", "mean")).reset_index()
    agents.to_csv(out / "behaviour.csv", index=False, float_format="%.5g")
    print(pd.concat(res).round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("register", "evaluate", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="results/v2rl/bounded_k10/audit_cohort")
        p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"register": cmd_register, "evaluate": cmd_evaluate, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
