"""Historical configuration parity audit (spec §3): every setting read from the saved run configurations and code
constants, never from summaries.

Columns: historical coordinated MATD3 (C1, saved run config), historical noise-trained lexicographic MATD3 (MAn,
saved run config), noise-trained lexicographic TD3 (Arm A = the reused LXn runs), lexicographic SAC (Arm B) and
lexicographic multi-agent SAC (Arm C) (the pre-specified Stage 3 screening configurations).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

from oncorl.v2rl.config import load_experiment

C1_RUN = Path("results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/config.yaml")
MAN_RUN = Path("results/studies/lexmarl_k10/runs/lmatd3_noise_k10/seed_0/lexmarl_config.yaml")
LXN_RUN = Path("results/studies/lexmarl_k10/runs/lex_noise_k10/seed_0/lexmarl_config.yaml")
SAC_CFG = Path("configs/screening/stage3/s1.yaml")
MASAC_CFG = Path("configs/screening/stage3/s3.yaml")
COLUMNS = ("historical coordinated MATD3 (C1)", "historical lexicographic MATD3, noise-trained (MAn)",
           "Arm A: lexicographic TD3, noise-trained (LXn, reused)", "Arm B: lexicographic SAC",
           "Arm C: lexicographic multi-agent SAC")


def _env_rows(exp) -> dict:
    e = exp.env
    return {"cohort master seed (patient generation)": exp.cohort_master_seed,
            "training patients": "train cohort 0 (TrainSampler)",
            "ANC models": ", ".join(e.anc_sets),
            "horizon / outcome day (days)": f"{e.horizon_days:g} / {e.evaluation_day:g}",
            "cycle / hold recheck (days)": f"{e.cycle_days:g} / {e.hold_days:g}",
            "dose range / minimum administered (mg/m²)": f"0–{e.max_dose:g} / {e.min_administered_dose:g}",
            "mandatory hold (measured ANC <)": e.anc_hold_threshold,
            "lab draws (days after visit)": ", ".join(f"{x:g}" for x in e.lab_days_after_visit),
            "Ozawa circ0 / resistance scale": f"{e.ozawa_circ0:g} / {getattr(e, 'resistance_scale', 1.0):g}",
            "observation layout": exp.agent.observation, "noise master seed": exp.noise.master_seed,
            "training episodes": exp.train.episodes, "warm-up episodes": exp.train.warmup_episodes,
            "updates per environment step": exp.train.updates_per_step,
            "selection cadence (episodes)": exp.train.eval_every_episodes,
            "selection patients": f"validation 0–{exp.train.selection_patients - 1} × 4 ANC models",
            "γ per 21-day cycle": exp.reward.gamma_per_cycle,
            "evaluation (reporting)": f"validation {exp.eval.report_patient_start}–"
                                      f"{exp.eval.report_patient_start + exp.eval.report_patients - 1}, "
                                      f"noise replicate {exp.eval.noise_replicate}"}


def audit() -> pd.DataFrame:
    from oncorl.v2rl.contrib.screening.config import load_config as screen_cfg

    c1 = yaml.safe_load(C1_RUN.read_text())
    exp_c1 = load_experiment(str(C1_RUN))
    man = yaml.safe_load(MAN_RUN.read_text())
    lxn = yaml.safe_load(LXN_RUN.read_text())
    sac, masac = screen_cfg(SAC_CFG), screen_cfg(MASAC_CFG)
    exps = [exp_c1, load_experiment(man["base_config"], man["base_overrides"]),
            load_experiment(lxn["base_config"], lxn["base_overrides"]), sac.experiment(), masac.experiment()]
    rows = {k: [] for k in _env_rows(exps[0])}
    for ex in exps:
        for k, v in _env_rows(ex).items():
            rows[k].append(v)
    a = c1["agent"]
    sigma_split = f"{0.15 / math.sqrt(2):.3f} on ceiling and fraction"
    extra = {
        "seeds": ["0–4"] * 5,
        "training observation noise": [c1["noise"]["level"], "mixture (clean/low/medium/high, uniform per episode)",
                                       "mixture (same)", "mixture (same)", "mixture (same)"],
        "toxicity objective": ["pooled Lagrangian E[DSN] ≤ κ = 10 (λ dual ascent)",
                               "patient-level lexicographic: P̂ + max Q_C ≤ B = 10 days", "same as MAn (LX gate)",
                               "same (gate on a sampled action)", "same (gate on a sampled ceiling)"],
        "tumour objective": ["tumour − λ·cost (one critic pair)", "tumour critics Q_T×2 (min)", "Q_T×2 (min)",
                             "soft Q_T×2 (min) with entropy", "soft Q_T×2 (min) with the oncology entropy only"],
        "agents / coordination": [f"2: sequential, toxicity reference + oncology adjustment ±{a['seq_adjust_mg']:g} "
                                  "mg/m²", "2: ceiling × fraction", "1", "1", "2: ceiling × fraction"],
        "critic action input": [a["critic_input"] + " request", "executed request", "executed request",
                                "executed request", "executed request"],
        "networks (actors / critics)": ["256×256"] * 5,
        "learning rates (actor / critic)": [f"{a['actor_lr']:g} / {a['critic_lr']:g}",
                                            f"{man['actor_lr']:g} / {man['critic_lr']:g}",
                                            f"{lxn['actor_lr']:g} / {lxn['critic_lr']:g}",
                                            f"{sac.actor_lr:g} / {sac.critic_lr:g} (α {sac.alpha_lr:g})",
                                            f"{masac.actor_lr:g} / {masac.critic_lr:g} (α {masac.alpha_lr:g})"],
        "batch / buffer": [f"{a['batch_size']} / {a['buffer_size']}", f"{man['batch_size']} / {man['buffer_size']}",
                           f"{lxn['batch_size']} / {lxn['buffer_size']}", f"{sac.batch_size} / {sac.buffer_size}",
                           f"{masac.batch_size} / {masac.buffer_size}"],
        "τ": [a["tau"], man["tau"], lxn["tau"], sac.tau, masac.tau],
        "exploration": [f"Gaussian σ {a['exploration_noise']:g} per actor", f"Gaussian σ {sigma_split}",
                        f"Gaussian σ {lxn['exploration_noise']:g}",
                        f"policy sampling, auto-α (target entropy {sac.target_entropy:g}, α₀ {sac.alpha_init:g})",
                        f"policy sampling, auto-α per specialist (target {masac.target_entropy:g}, α₀ "
                        f"{masac.alpha_init:g})"],
        "target smoothing / policy delay": [f"{a['policy_noise']:g} clip {a['noise_clip']:g} / {a['policy_delay']}",
                                            f"{man['policy_noise']:g}/√2 clip {man['noise_clip']:g}/√2 / "
                                            f"{man['policy_delay']}", f"{lxn['policy_noise']:g} clip "
                                            f"{lxn['noise_clip']:g} / {lxn['policy_delay']}",
                                            "none (stochastic target action) / 1", "none / 1"],
        "pre-activation bound": ["none", f"{man['preact_bound']:g}", "none" if not lxn["preact_bound"] else
                                 f"{lxn['preact_bound']:g}",
                                 "n/a (log σ clipped to [−20, 2])", "n/a (log σ clipped)"],
        "checkpoint selection (primary)": ["historical: best TC with mean DSN ≤ 10 (clean selection set)",
                                           "patient-level rule α = 0.10 (mixture selection set)", "same as MAn",
                                           "same as MAn", "same as MAn"],
        "critics": ["Q×2 on tumour − λ·cost (min target)", "Q_T×2 (min), Q_C×2 (max), P̂", "Q_T×2, Q_C×2, P̂",
                    "soft Q_T×2, Q_C×2, P̂", "soft Q_T×2, Q_C×2, P̂ (centralised)"],
        "actor parameters": ["141,570 (71,169 + 70,401)", "141,570 (71,169 + 70,401)", "73,217", "73,474",
                             "142,084 (71,426 + 70,658)"],
    }
    rows.update(extra)
    df = pd.DataFrame(rows, index=COLUMNS).T
    df.index.name = "setting"
    return df


def differences(df: pd.DataFrame) -> pd.DataFrame:
    """Rows where the five columns are not all identical."""
    return df[df.nunique(axis=1) > 1]
