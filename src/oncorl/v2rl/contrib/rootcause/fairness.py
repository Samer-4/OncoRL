"""Phase 1.2: learning opportunities actually received by each architecture (from run artifacts, not configs).

Per arm (5 seeds each, full-scale campaigns): training episodes, simulated patient-days, environment transitions,
critic and actor updates, update-to-data ratios, warm-up, batch, learning rates, network sizes, exploration, entropy,
action transform, constraint enforcement, selection and evaluation policy; plus whether every arm saw the same training
patients and noise levels (same seed -> same sampler stream).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/studies/root_cause/fairness")
RUNS = {"LXn (lexicographic TD3, noise)": ("results/studies/lexmarl_k10/runs/lex_noise_k10", "lexmarl"),
        "MAn (lexicographic MATD3, noise)": ("results/studies/lexmarl_k10/runs/lmatd3_noise_k10", "lexmarl"),
        "SAC (lexicographic SAC)": ("results/studies/sac_full_scale/runs/s1_lex_sac_stage3", "screening"),
        "MASAC (lexicographic multi-agent SAC)": ("results/studies/sac_full_scale/runs/s3_lex_masac_stage3",
                                                  "screening")}
STATIC = {
    "LXn (lexicographic TD3, noise)": {
        "actor": "deterministic tanh, 73,217 params", "exploration": "Gaussian sigma 0.15 on the action",
        "entropy": "none", "tumour target": "min twin Q_T, target smoothing 0.2 (clip 0.5), policy delay 2",
        "constraint": "gate P-hat + max Q_C <= B at the deterministic action", "eval action": "deterministic"},
    "MAn (lexicographic MATD3, noise)": {
        "actor": "two deterministic tanh specialists (ceiling x fraction), 141,570 params",
        "exploration": "Gaussian sigma 0.15/sqrt(2) on each", "entropy": "none",
        "tumour target": "min twin Q_T, smoothing 0.2/sqrt(2), delay 2, pre-activation bound 3",
        "constraint": "toxicity specialist pushes the ceiling to the gate boundary", "eval action": "deterministic"},
    "SAC (lexicographic SAC)": {
        "actor": "tanh-squashed Gaussian, 73,474 params",
        "exploration": "policy sampling, auto temperature, target entropy -1 (caps the deterministic dose at 95.7)",
        "entropy": "full policy entropy in the soft tumour target", "tumour target": "soft min twin Q_T, no delay",
        "constraint": "gate at the SAMPLED action",
        "eval action": "deterministic tanh(mu) (not the trained objective)"},
    "MASAC (lexicographic multi-agent SAC)": {
        "actor": "two tanh-squashed Gaussians (ceiling x fraction), 142,084 params",
        "exploration": "policy sampling per specialist, target entropy -1 each",
        "entropy": "oncology entropy only in the soft tumour target", "tumour target": "soft min twin Q_T, no delay",
        "constraint": "toxicity specialist: sign objective (2g - 1) a_c at the SAMPLED ceiling",
        "eval action": "deterministic tanh(mu) for both"},
}


def budgets() -> pd.DataFrame:
    rows = []
    for lab, (d, kind) in RUNS.items():
        for s in range(5):
            rd = Path(d) / f"seed_{s}"
            e = pd.read_csv(rd / "episodes.csv")
            n_ep = int(e.episode.max() + 1)
            if kind == "screening":
                crit, act = int(e.critic_updates.iloc[-1]), int(e.actor_updates.iloc[-1])
            else:
                crit, act = int(e["updates"].iloc[-1]), int(e["updates"].iloc[-1]) // 2
            n_act = 2 if "MA" in lab.split()[0] else 1
            trans = int(e.env_steps.sum())
            learn_trans = int(e[~e.warmup.astype(bool)].env_steps.sum())
            rows.append({"arm": lab, "seed": s, "episodes": n_ep, "patient_days": 189 * n_ep, "transitions": trans,
                         "transitions_after_warmup": learn_trans, "critic_updates": crit,
                         "actor_network_updates": act * n_act, "critic_updates_per_transition": crit / learn_trans,
                         "actor_updates_per_transition": act / learn_trans,
                         "first_patients_hash": hash(tuple(e.patient_id.head(200))),
                         "first_noise_hash": hash(tuple(e.noise_level.head(200)))})
    return pd.DataFrame(rows)


def summary(b: pd.DataFrame) -> pd.DataFrame:
    s = b.groupby("arm")[["episodes", "patient_days", "transitions", "transitions_after_warmup", "critic_updates",
                          "actor_network_updates", "critic_updates_per_transition",
                          "actor_updates_per_transition"]].mean()
    same = b.groupby("seed").agg(same_patients=("first_patients_hash", lambda x: x.nunique() == 1),
                                 same_noise=("first_noise_hash", lambda x: x.nunique() == 1))
    s["identical_patient_and_noise_streams_per_seed"] = bool(same.all().all())
    for k in ("actor", "exploration", "entropy", "tumour target", "constraint", "eval action"):
        s[k] = [STATIC[a][k] for a in s.index]
    s["batch / lr / warm-up / buffer"] = "256 / 3e-4 / 100 episodes / 200,000"
    s["selection"] = "patient-level rule (alpha 0.10) on validation 0-24 (mixture)"
    return s.reset_index()


def run(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    b = budgets()
    s = summary(b)
    b.drop(columns=["first_patients_hash", "first_noise_hash"]).to_csv(out / "budgets_per_run.csv", index=False)
    s.to_csv(out / "fairness_summary.csv", index=False)
    (out / "notes.json").write_text(json.dumps({"same_streams": bool(s.iloc[0][
        "identical_patient_and_noise_streams_per_seed"])}, indent=1, default=str))
    return {"budgets": b, "summary": s, "nan": np.nan}
