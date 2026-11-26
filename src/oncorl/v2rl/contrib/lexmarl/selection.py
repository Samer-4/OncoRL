"""Training-noise mixture, selection episodes and the two checkpoint-selection rules (spec §7, §8).

* :func:`training_level`: the stateless per-episode noise-level draw of noise-trained arms.
* :func:`selection_keys_for`: the historical selection patients (validation 0–24 × 4 ANC models) under the arm's
  training observation condition (clean, or the balanced mixture assignment).
* :func:`historical_choice`: best mean TC with mean DSN <= κ, otherwise the smallest violation (identical to the
  trainers' ``best.pt``; the earliest checkpoint wins ties, as the trainers' strict ``>``).
* :func:`pls_choice`: the patient-level rule (trivial-safety exclusion, chance constraint P(DSN > B) <= α, highest
  TC; fallback smallest violation share).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.v2rl.config import Experiment
from oncorl.v2rl.data import selection_keys, validation_keys

ALPHA = 0.10
HOLD_SHARE_MAX = 0.25
MIN_DOSE_RATIO = 0.5
BUDGET_DAYS = 10.0


def training_level(seed: int, episode: int, levels: tuple[str, ...]) -> str:
    """Noise level of one training episode: uniform over ``levels``, SeedSequence(seed, spawn_key=(31, episode))."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(31, int(episode))))
    return levels[int(rng.integers(len(levels)))]


def with_level(key, level: str):
    return dataclasses.replace(key, noise_level=level)


def selection_keys_for(exp: Experiment, train_noise: str, levels: tuple[str, ...]) -> list:
    """Selection episodes: clean (historical) or patient p, ANC index k -> levels[(p + k) mod len(levels)]."""
    if train_noise == "clean":
        return selection_keys(exp)
    n = exp.train.selection_patients
    base = validation_keys(exp, 0, n, "clean", replicate=0)
    out = []
    n_sets = len(exp.env.anc_sets)
    for i, key in enumerate(base):  # validation_keys order: patient-major, ANC set-minor
        p, k = divmod(i, n_sets)
        out.append(with_level(key, levels[(p + k) % len(levels)]))
    return out


def selection_metrics(rows: pd.DataFrame, budget_days: float = BUDGET_DAYS) -> dict[str, float]:
    visits = rows["n_doses"] + rows["forced_holds"] + rows["requested_holds"]
    return {"sel_tumour_control": float(rows["tumour_control"].mean()), "sel_dsn": float(rows["dsn_days"].mean()),
            "sel_prolonged": float(rows["prolonged_severe"].mean()), "sel_cum_dose": float(rows["cum_dose"].mean()),
            "sel_requested_holds": float(rows["requested_holds"].mean()), "sel_n_doses": float(rows["n_doses"].mean()),
            "sel_req_hold_share": float((rows["requested_holds"] / visits).mean()),
            "sel_viol_share": float((rows["dsn_days"] > budget_days).mean()),
            "sel_viol_mean_days": float((rows["dsn_days"] - budget_days).clip(lower=0.0).mean())}


def historical_choice(tab: pd.DataFrame, kappa: float) -> int:
    viol = (tab["sel_dsn"] - kappa).clip(lower=0.0)
    score = np.where(viol == 0.0, tab["sel_tumour_control"], -1e3 - viol)
    return int(tab["episode"].iloc[int(np.argmax(score))])  # argmax = first maximum = trainer's strict '>'


def pls_table(tab: pd.DataFrame, rule_cum_dose: float, alpha: float = ALPHA) -> pd.DataFrame:
    t = tab.copy()
    t["pls_trivial"] = (t["sel_req_hold_share"] > HOLD_SHARE_MAX) | (t["sel_cum_dose"] < MIN_DOSE_RATIO * rule_cum_dose)
    t["pls_feasible"] = (~t["pls_trivial"]) & (t["sel_viol_share"] <= alpha + 1e-12)
    return t


def pls_choice(tab: pd.DataFrame, rule_cum_dose: float, alpha: float = ALPHA) -> tuple[int, pd.DataFrame, str]:
    """(episode, annotated table, reason). Feasible: highest TC (ties -> later). Otherwise smallest violation share
    among non-trivial checkpoints (ties: smaller mean excess, then higher TC), else among all."""
    t = pls_table(tab, rule_cum_dose, alpha)
    f = t[t.pls_feasible]
    if len(f):
        best = f[f.sel_tumour_control == f.sel_tumour_control.max()]
        return int(best.episode.max()), t, "feasible: highest TC"
    pool = t[~t.pls_trivial] if (~t.pls_trivial).any() else t
    pool = pool.sort_values(["sel_viol_share", "sel_viol_mean_days", "sel_tumour_control", "episode"],
                            ascending=[True, True, False, False])
    return int(pool.episode.iloc[0]), t, "no feasible checkpoint: smallest violation share"


def write_choice(run_dir: str | Path, tab: pd.DataFrame, rule_cum_dose: float, kappa: float,
                 extra: dict[str, Any] | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    ep_pls, t, reason = pls_choice(tab, rule_cum_dose)
    ep_h = historical_choice(tab, kappa)
    t.to_csv(run_dir / "selection_pls.csv", index=False)
    out = {"pls_episode": ep_pls, "pls_reason": reason, "historical_episode": ep_h, "kappa": kappa,
           "alpha": ALPHA, "rule_cum_dose_selection": rule_cum_dose,
           "pls_checkpoint": f"snapshots/ep_{ep_pls:04d}.pt", "historical_checkpoint": f"snapshots/ep_{ep_h:04d}.pt",
           **(extra or {})}
    (run_dir / "selection_choice.json").write_text(json.dumps(out, indent=2))
    return out
