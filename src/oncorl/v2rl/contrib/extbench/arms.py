"""Arm registry of the external benchmark: one evaluation spec per (arm, seed).

Spec §3; ``configs/extbench/arms.yaml``.

Labels use underscores (statistics labels must match ``[A-Za-z0-9_]+``): MCTS-G -> ``MCTS_G``, MCTS-T -> ``MCTS_T``,
OC-N -> ``OC_N``, OC-NN -> ``OC_NN``. Stage 2 choices (recurrent TD3 configuration, MCTS-T mu) are read from
``results/studies/external_benchmark/stage2/choices.json`` and refused if absent.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import rules as RU

STUDY = Path("results/studies/external_benchmark")
CHOICES = STUDY / "stage2" / "choices.json"
LXN_RUNS = Path("results/studies/lexmarl_k10/runs/lex_noise_k10")
TD3_RUNS = Path("results/v2rl/pilot/td3_clean_k10")
SEEDS = (0, 1, 2, 3, 4)
DEPLOYABLE = ("LXn", "TD3", "RULE", "RTD3", "FF", "MCTS_G", "MCTS_T", "OC_N", "OC_NN")
CONFIRMATORY = ("RULE", "TD3", "RTD3", "MCTS_G", "MCTS_T", "OC_N", "OC_NN")
DETERMINISTIC = ("RULE", "MCTS_G", "MCTS_T", "OC_N", "OC_NN", "ORACLE")
NAMES = {"LXn": "noise-aware lexicographic TD3 (frozen champion)", "TD3": "standard TD3 (Lagrangian, clean-trained)",
         "RULE": "optimised titration rule (TN, kappa 10)", "RTD3": "recurrent TD3 (Kiram et al. 2026, adapted)",
         "FF": "feed-forward control of RTD3", "MCTS_G": "Bayesian DA + MCTS, grade objective (Maier et al. 2021)",
         "MCTS_T": "Bayesian DA + MCTS, common objective", "OC_N": "nominal open-loop optimal control (Eastman)",
         "OC_NN": "nearest-neighbour trajectory optimal control (Eastman NTNOC)",
         "ORACLE": "privileged full-information oracle (reference)"}
MCTS_BASE = {"n_sim": 400, "offline_episodes": 100000, "c_mult": 30.0, "eps": 0.1, "budget": 10.0}


def choices() -> dict:
    if not CHOICES.exists():
        raise FileNotFoundError(f"{CHOICES}: run the Stage 2 selection first")
    return json.loads(CHOICES.read_text())


def lxn_checkpoint(seed: int) -> str:
    ch = json.loads((LXN_RUNS / f"seed_{seed}" / "selection_choice.json").read_text())
    return Path(ch["pls_checkpoint"]).stem


def specs(arm: str, **over) -> list[dict]:
    if arm == "LXn":
        return [{"arm": arm, "kind": "anc_first", "run": str(LXN_RUNS / f"seed_{s}"), "ckpt": lxn_checkpoint(s),
                 "seed": s, "group": "lex_noise_k10"} for s in SEEDS]
    if arm == "TD3":
        return [{"arm": arm, "kind": "historical", "run": str(TD3_RUNS / f"seed_{s}"), "ckpt": "best", "seed": s,
                 "group": "td3_clean_k10"} for s in SEEDS]
    if arm == "RULE":
        g = RU.comparator_group()
        return [{"arm": arm, "kind": "titrate", "group": g, "params": RU.parse_group(g), "seed": -1}]
    if arm.startswith("T_s"):  # frontier rules keep their group names
        return [{"arm": arm, "kind": "titrate", "group": arm, "params": RU.parse_group(arm), "seed": -1}]
    if arm in ("RTD3", "FF", "RTD3pls", "FFpls"):
        base = arm.replace("pls", "")
        run = STUDY / "runs" / base.lower()
        out = []
        for s in SEEDS:
            ck = "best"
            if arm.endswith("pls"):
                ck = Path(json.loads((run / f"seed_{s}" / "selection_choice.json").read_text())["pls_checkpoint"]).stem
            out.append({"arm": arm, "kind": "rtd3", "run": str(run / f"seed_{s}"), "ckpt": ck, "seed": s,
                        "group": arm})
        return out
    if arm == "MCTS_G":
        p = {**MCTS_BASE, "objective": "grade", **over}
        return [{"arm": arm, "kind": "mcts", "params": p, "seed": 0, "group": arm}]
    if arm == "MCTS_T":
        mu = over.pop("mu", None)
        mu = choices()["mcts_t_mu"] if mu is None else mu
        p = {**MCTS_BASE, "objective": "tc", "mu": mu, **over}
        return [{"arm": arm, "kind": "mcts", "params": p, "seed": 0, "group": arm}]
    if arm == "OC_N":
        return [{"arm": arm, "kind": "ocmpc", "params": {"variant": "nominal", "budget": 10.0}, "seed": -1,
                 "group": arm}]
    if arm == "OC_NN":
        return [{"arm": arm, "kind": "ocmpc", "params": {"variant": "ntnoc", "start": 200, "n_patients": 250,
                                                         "budget": 10.0, "k": 1}, "seed": -1, "group": arm}]
    if arm.startswith("tuned_titrate_k"):  # published titration frontier (secondary adj)
        prm = json.loads(Path("results/v2rl/study_k10/tuned_baselines.json").read_text())[arm]
        return [{"arm": arm, "kind": "titrate", "group": arm, "seed": -1,
                 "params": {"start": prm["start"], "down": prm["down"], "up": prm["up"],
                            "floor": prm.get("floor", 25.0), "theta": 1.0}}]
    if arm == "FIXED100":  # subgroup definition (tolerant: DSN <= 10 under 100 mg/m2 every visit)
        return [{"arm": arm, "kind": "titrate", "group": arm, "seed": -1,
                 "params": {"start": 100.0, "down": 0.0, "up": 0.0, "floor": 100.0, "theta": 1.0}}]
    if arm == "ORACLE":
        return [{"arm": arm, "kind": "oracle", "budget": 10.0, "seed": -1, "group": arm}]
    raise ValueError(f"unknown arm {arm!r}")


def frontier_arms() -> list[str]:
    return RU.frontier_groups()


PUBLISHED_FRONTIER = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
#: POST HOC sensitivity (report deviation D-ext): the rules the root-cause T grid selects (training patients 0-99,
#: same rule: best TC with tune DSN <= kappa) for kappa = 3 and 3.5, extending the frontier below LXn's operating point
EXTENSION_RULES = ("T_s50_d30_u20_th2", "T_s50_d30_u20_th1.5")
