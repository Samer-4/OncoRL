"""Critic dose-direction probe of the lexicographic multi-agent study (spec §10; method of ANC-first §7 / audit F1).

States: the second administered dose of each arm's deterministic policy at its primary checkpoint, validation patients
100–149 × 4 ANC models, clean observations, every seed. From a copy of the simulator state before that decision the
dose is replaced by d0 ± 10 and ± 20 mg/m² (bounded to [5, 100]) and the arm's own policy continues with identical
noise. Critics compared with the realised differences:

* LX, LXn (ANC-first learner): tumour critic Q_T1 vs tumour return, toxicity critic Q_C1 vs cost;
* MA, MAn, SDC: the oncology specialist's Q_T1 vs tumour return, the toxicity specialist's Q_C1 vs cost;
* K4 (original TD3, historical rule = best.pt): the combined critic vs its own objective tumour − λ_ckpt·cost and vs
  tumour return.

Scoring, material thresholds and the patient-cluster bootstrap are the ANC-first functions, unchanged.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.probe import DELTAS, MATERIAL, N_STATES, pair_table, paired_difference, summarise
from oncorl.v2rl.counterfactual import continue_from
from oncorl.v2rl.env import DT_DAYS, DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set

from .evaluate import ckpt_path

BASE = "configs/v2rl/pilot.yaml"


def probe_arms(study: str) -> list[tuple[str, str, str, str]]:
    """(label, kind, runs dir, which checkpoint: 'pls' or 'best')."""
    r = f"{study}/runs"
    return [("LX", "anc_first", f"{r}/lex_clean_k10", "pls"), ("LXn", "anc_first", f"{r}/lex_noise_k10", "pls"),
            ("MA", "lexmarl", f"{r}/lmatd3_clean_k10", "pls"), ("MAn", "lexmarl", f"{r}/lmatd3_noise_k10", "pls"),
            ("SDC", "lexmarl", f"{r}/sdc_clean_k10", "pls"), ("K4", "historical", f"{r}/td3_k4", "best")]


_LR: dict = {}


def _load(kind: str, run: str, ckpt: str):
    if (kind, run, ckpt) not in _LR:
        path = ckpt_path(run, ckpt)
        if kind == "anc_first":
            from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner

            _LR[(kind, run, ckpt)] = AncFirstLearner.load(path)
        elif kind == "lexmarl":
            from .learner import LexMatd3Learner

            _LR[(kind, run, ckpt)] = LexMatd3Learner.load(path)
        else:
            from oncorl.v2rl.learners import load_learner

            _LR[(kind, run, ckpt)] = load_learner(path)
    return _LR[(kind, run, ckpt)]


def _lam(run: str) -> float:
    st = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
    return float(st.get("extra", {}).get("lam_mean", np.nan))


def _critics(kind: str, lr, obs, dose: float) -> dict[str, float]:
    if kind in ("anc_first", "lexmarl"):
        a = torch.tensor([[2.0 * dose / lr.max_dose - 1.0]])
        x = torch.cat([torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1)), a], -1)
        with torch.no_grad():
            if kind == "anc_first":
                return {"q_t": float(lr.qt1(x)), "q_x": float(lr.qx1(x))}
            return {"q_t": float(lr.qt1(x)), "q_x": float(lr.qc1(x))}
    from oncorl.v2rl.diagnostics.critic_probe import critic_values

    return {"q_obj": critic_values(lr, obs, dose)[0]}


def _policy(kind: str, lr, label: str):
    if kind == "anc_first":
        from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy

        return AncFirstPolicy(lr, label, record=False)
    if kind == "lexmarl":
        from .policy import LexMarlPolicy

        return LexMarlPolicy(lr, label, record=False)
    from oncorl.v2rl.policies import AgentPolicy

    return AgentPolicy(lr, label)


def run_state(task: tuple) -> list[dict]:
    label, kind, run, ckpt, seed, idx = task
    exp = load_experiment(BASE)
    key = historical_patient_set("report", exp).keys(exp, "clean")[idx]
    lr = _load(kind, run, ckpt)
    pol = _policy(kind, lr, label)
    layout = lr.layout.name
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    pol.reset()
    admin, done, snap = 0, False, None
    while not done:
        before = copy.deepcopy(env)
        obs = env.observation(layout)
        onc, cap, _ = pol.act(env)
        _, _, done, info = env.step(onc, cap)
        if info["dose"] > 0:
            admin += 1
            if admin == 2:
                snap = (before, obs, float(info["request"]))
                break
    if snap is None:
        return []
    env0, obs, d0 = snap
    past_days = float(np.sum(np.asarray(env0.anc_true_series) < exp.reward.severe_anc) * DT_DAYS)
    lam = _lam(run) if kind == "historical" else np.nan
    rows = []
    for tag, dose in [("own", d0)] + [(f"{d:+g}", float(np.clip(d0 + d, 5.0, 100.0))) for d in DELTAS]:
        r = continue_from(copy.deepcopy(env0), pol, dose)
        rows.append({"arm": label, "seed": seed, "idx": idx, "patient_id": key.draw.patient_id,
                     "anc_set": key.anc_set, "d0": d0, "deviation": tag, "dose": dose, "G_tumour": r["G_tumour"],
                     "G_cost": r["G_cost"], "first_held": r["first_held"], "past_days": past_days, "lam": lam,
                     **_critics(kind, lr, obs, dose)})
    return rows


def main(a) -> int:
    out = Path(a.out)
    if (out / "probe_rows.csv").exists():
        print(f"{out} already holds a probe", flush=True)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for label, kind, runs, which in probe_arms(a.study):
        for d in sorted(Path(runs).glob("seed_*")):
            ch = d / "selection_choice.json"
            if not ch.exists():
                continue
            ckpt = f"ep_{json.loads(ch.read_text())['pls_episode']:04d}" if which == "pls" else "best"
            tasks += [(label, kind, str(d), ckpt, int(d.name.split("_")[1]), i) for i in range(N_STATES)]
    print(f"{len(tasks)} probe states", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run_state, tasks, chunksize=4)
    rows = pd.DataFrame([r for rs in res for r in rs])
    rows.to_csv(out / "probe_rows.csv", index=False)
    pairs = pair_table(rows)
    pairs.to_csv(out / "probe_pairs.csv", index=False)
    summ = summarise(pairs)
    summ.to_csv(out / "probe_summary.csv", index=False)
    diffs = []
    tum, tox = ("dQ_t", "dG_tumour", "tumour"), ("dQ_x", "dG_cost", "toxicity")
    for x in ("MA", "MAn", "SDC", "LXn"):
        diffs.append(paired_difference(pairs, (x, *tum), ("LX", *tum)))
        diffs.append(paired_difference(pairs, (x, *tox), ("LX", *tox)))
    diffs.append(paired_difference(pairs, ("LX", *tum), ("K4", "dQ_obj", "dG_tumour", "tumour")))
    pd.DataFrame(diffs).to_csv(out / "probe_differences.csv", index=False)
    (out / "probe_meta.json").write_text(json.dumps({"states_per_seed": N_STATES, "deltas": DELTAS,
                                                     "material": MATERIAL, "tasks": len(tasks),
                                                     "continuations": int(len(rows))}, indent=2))
    print(summ.to_string(index=False))
    return 0
