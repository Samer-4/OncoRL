"""Critic dose-direction probe of Arms B and C (spec §5; the ``lexmarl`` probe states and scoring, unchanged).

States: the second administered dose of each arm's deterministic policy at its primary (patient-level rule)
checkpoint, validation patients 100–149 × 4 ANC models, clean observations, every seed. From a copy of the simulator
state before that decision the dose is replaced by d0 ± 10 and ± 20 mg/m² (bounded to [5, 100]) and the arm's own
policy continues with identical noise. The tumour critic Q_T1 (soft for SAC) is compared with the realised tumour
return and the toxicity critic Q_C1 with the realised cost. Arm A's rows are the verified LXn rows of the
``lexmarl_k10`` probe (same states, same method).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.probe import DELTAS, MATERIAL, N_STATES, pair_table, paired_difference, summarise
from oncorl.v2rl.counterfactual import continue_from
from oncorl.v2rl.env import DT_DAYS, DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set

from .plan import ARM_A, ARMS, PROBE_SOURCE, SEEDS, STUDY, Arm

BASE = "configs/v2rl/pilot.yaml"


def probe_state(arm: Arm, run: str, ckpt: str, seed: int, idx: int) -> list[dict]:
    from oncorl.v2rl.contrib.screening.evaluate import build_policy, load_learner
    from oncorl.v2rl.contrib.screening.stages import _critics

    exp = load_experiment(BASE)
    key = historical_patient_set(PROBE_SOURCE, exp).keys(exp, "clean")[idx]
    lr = load_learner("screening", run, ckpt)
    pol = build_policy({"kind": "screening", "run": run, "ckpt": ckpt, "name": arm.label, "group": arm.label})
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
        rows.append({"arm": arm.label, "seed": seed, "idx": idx, "patient_id": key.draw.patient_id,
                     "anc_set": key.anc_set, "d0": d0, "deviation": tag, "dose": dose, "G_tumour": r["G_tumour"],
                     "G_cost": r["G_cost"], "first_held": r["first_held"], "past_days": past_days, "lam": np.nan,
                     **_critics("screening", lr, obs, dose)})
    return rows


def run_seed(arm_key: str, seed: int, states: int = N_STATES) -> Path:
    arm = ARMS[arm_key]
    out = STUDY / "probe" / arm.group / f"seed_{seed}"
    if (out / "probe_rows.csv").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    rd = arm.run_dir(seed)
    ck = f"ep_{json.loads((rd / 'selection_choice.json').read_text())['pls_episode']:04d}"
    rows = [r for i in range(states) for r in probe_state(arm, str(rd), ck, seed, i)]
    tmp = out / "probe_rows.csv.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(out / "probe_rows.csv")
    return out


def summarise_all(out: Path = STUDY / "probe") -> pd.DataFrame:
    """Pairs, per-arm accuracy and paired differences (MASAC/SAC vs LXn, MASAC vs SAC) with the ANC-first bootstrap."""
    lxn = pd.read_csv(ARM_A["probe"] / "probe_rows.csv")
    parts = [lxn[lxn.arm == "LXn"]]
    for arm in ARMS.values():
        for s in SEEDS:
            f = out / arm.group / f"seed_{s}" / "probe_rows.csv"
            if f.exists():
                parts.append(pd.read_csv(f))
    rows = pd.concat(parts, ignore_index=True)
    pairs = pair_table(rows)
    pairs.to_csv(out / "probe_pairs.csv", index=False)
    summ = summarise(pairs)
    summ.to_csv(out / "probe_summary.csv", index=False)
    tum, tox = ("dQ_t", "dG_tumour", "tumour"), ("dQ_x", "dG_cost", "toxicity")
    diffs = []
    present = set(pairs.arm)
    for x, y in (("MASAC", "LXn"), ("SAC", "LXn"), ("MASAC", "SAC")):
        if x in present and y in present:
            diffs.append(paired_difference(pairs, (x, *tum), (y, *tum)))
            diffs.append(paired_difference(pairs, (x, *tox), (y, *tox)))
    pd.DataFrame(diffs).to_csv(out / "probe_differences.csv", index=False)
    (out / "probe_meta.json").write_text(json.dumps({"states_per_seed": N_STATES, "deltas": DELTAS,
                                                     "material": MATERIAL, "continuations": int(len(rows)),
                                                     "arms": sorted(present),
                                                     "lxn_rows_from": str(ARM_A["probe"] / "probe_rows.csv")},
                                                    indent=2))
    return summ
