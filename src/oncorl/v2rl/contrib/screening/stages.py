"""Post-training stages of one screening run: checkpoint selection, screening evaluation, specialist interventions and
the critic dose-direction probe (spec §9). Each stage writes into the run's own output directories only.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.probe import DELTAS
from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for, selection_metrics, write_choice
from oncorl.v2rl.counterfactual import continue_from
from oncorl.v2rl.env import DT_DAYS, DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set

from .config import load_config
from .evaluate import BASE_CONFIG, build_policy, load_learner, rule_params, run_tasks, tasks_for, write_tables

STUDY = Path("results/studies/screening_stage1")
SCREEN_SOURCE = "confirm"  # validation 25-99 x 4 ANC models (spec §3)
KIND = {"S0": "anc_first", "S6": "lexmarl", "S1": "screening", "S2": "screening", "S3": "screening",
        "S4": "screening", "S5": "screening"}
MULTI = {"S3", "S4", "S5", "S6"}


def rule_selection(study: Path = STUDY, workers: int = 1) -> dict:
    """The tuned κ10 rule on the mixture selection episodes (trivial-safety threshold of the patient-level rule)."""
    path = study / "selection" / "rule_k10_selection_mixture.json"
    if path.exists():
        return json.loads(path.read_text())
    exp = load_experiment(BASE_CONFIG)
    env = DosingEnv(exp.env, exp.reward)
    from oncorl.v2rl.policies import make_policy
    from oncorl.v2rl.rollout import run_episode

    pol = make_policy(rule_params())
    keys = selection_keys_for(exp, "mixture", ("clean", "low", "medium", "high"))
    rows = pd.DataFrame([run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys])
    out = {"condition": "mixture", **selection_metrics(rows), "episodes": len(rows)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def select_run(run_dir: Path, study: Path = STUDY) -> dict:
    rule = rule_selection(study)
    tab = pd.read_csv(run_dir / "selection.csv")
    return write_choice(run_dir, tab, rule["sel_cum_dose"], 10.0, {"train_noise": "mixture", "stage": "screening"})


def specs_for_run(run_dir: Path, sandbox: str, group: str, seed: int) -> list[dict]:
    """One spec per saved checkpoint (episodes 99, 199, 299 in Stage 1)."""
    out = []
    for snap in sorted((run_dir / "snapshots").glob("ep_*.pt")):
        out.append({"kind": KIND[sandbox], "run": str(run_dir), "ckpt": snap.stem, "sandbox": sandbox,
                    "name": f"{group}/seed_{seed}@{snap.stem}", "group": f"{group}@{snap.stem}", "seed": seed})
    return out


def evaluate_run(run_dir: Path, sandbox: str, group: str, seed: int, out: Path, workers: int = 1,
                 noises=("clean", "medium")) -> Path:
    specs = specs_for_run(run_dir, sandbox, group, seed)
    tasks = tasks_for(BASE_CONFIG, specs, [SCREEN_SOURCE], list(noises))
    ep, vis = run_tasks(tasks, workers)
    return write_tables(ep, vis, out)


def counterfactual_run(run_dir: Path, sandbox: str, group: str, seed: int, out: Path, workers: int = 1) -> Path:
    if sandbox not in MULTI:
        raise ValueError("specialist interventions apply to two-specialist sandboxes")
    ch = json.loads((run_dir / "selection_choice.json").read_text())
    ck = f"ep_{ch['pls_episode']:04d}"
    specs = [{"kind": KIND[sandbox], "run": str(run_dir), "ckpt": ck, "sandbox": sandbox, "o_mode": om, "x_mode": xm,
              "name": f"{group}~{tag}/seed_{seed}", "group": f"{group}~{tag}", "seed": seed}
             for tag, om, xm in (("o_ceiling", "ceiling", "learned"), ("x_100", "learned", "fixed100"))]
    ep, vis = run_tasks(tasks_for(BASE_CONFIG, specs, [SCREEN_SOURCE], ["clean"]), workers)
    return write_tables(ep, vis, out)


# ------------------------------------------------------------------------------------------------ critic probe
def _critics(kind: str, lr, obs, dose: float) -> dict[str, float]:
    a = torch.tensor([[2.0 * dose / lr.max_dose - 1.0]])
    x = torch.cat([torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1)), a], -1)
    with torch.no_grad():
        if kind == "anc_first":
            return {"q_t": float(lr.qt1(x)), "q_x": float(lr.qx1(x))}
        return {"q_t": float(lr.qt1(x)), "q_x": float(lr.qc1(x))}


def probe_state(task: tuple) -> list[dict]:
    """ANC-first §7 method on a screening-partition state: the second administered dose, d0 ± 10/20 mg/m², policy
    continues with identical noise; critics vs realised differences."""
    label, sandbox, run, ckpt, seed, idx = task
    kind = KIND[sandbox]
    exp = load_experiment(BASE_CONFIG)
    key = historical_patient_set(SCREEN_SOURCE, exp).keys(exp, "clean")[idx]
    lr = load_learner(kind, run, ckpt)
    pol = build_policy({"kind": kind, "run": run, "ckpt": ckpt, "name": label, "group": label})
    pol.record = False
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    pol.reset()
    admin, done, snap = 0, False, None
    while not done:
        before = copy.deepcopy(env)
        obs = env.observation("base")
        dose, cap, _ = pol.act(env)
        _, _, done, info = env.step(dose, cap)
        if info["dose"] > 0:
            admin += 1
            if admin == 2:
                snap = (before, obs, float(info["request"]))
                break
    if snap is None:
        return []
    env0, obs, d0 = snap
    past_days = float(np.sum(np.asarray(env0.anc_true_series) < exp.reward.severe_anc) * DT_DAYS)
    rows = []
    for tag, dose in [("own", d0)] + [(f"{d:+g}", float(np.clip(d0 + d, 5.0, 100.0))) for d in DELTAS]:
        r = continue_from(copy.deepcopy(env0), pol, dose)
        rows.append({"arm": label, "seed": seed, "idx": idx, "patient_id": key.draw.patient_id,
                     "anc_set": key.anc_set, "d0": d0, "deviation": tag, "dose": dose, "G_tumour": r["G_tumour"],
                     "G_cost": r["G_cost"], "first_held": r["first_held"], "past_days": past_days, "lam": np.nan,
                     **_critics(kind, lr, obs, dose)})
    return rows


def config_for(sandbox: str, stage: str = "stage1") -> str:
    return f"configs/screening/{stage}/{sandbox.lower()}.yaml"


def group_of(sandbox: str, stage: str = "stage1") -> str:
    return load_config(config_for(sandbox, stage)).group
