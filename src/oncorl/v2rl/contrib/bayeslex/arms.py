"""Arm registry of the Bayesian lexicographic study: one evaluation spec per (arm, seed). Spec §2, §6.

Checkpoints (frozen before any validation or test evaluation; ``selection_choice.json`` of every run):

* lexicographic arms (LXn, BLX): the patient-level rule (``pls_checkpoint``);
* standard TD3 arms (TD3n, BTD3, TD3c): the historical ``best.pt`` rule (``historical_checkpoint``);
* sensitivity labels ``*_alt``: the other family's rule for the new arms.
"""

from __future__ import annotations

import json
from pathlib import Path

from oncorl.v2rl.contrib.extbench import arms as XA
from oncorl.v2rl.contrib.extbench import rules as XR

STUDY = Path("results/studies/bayes_lex")
RUNS = STUDY / "runs"
SEEDS = (0, 1, 2, 3, 4)
NEW = {"TD3n": ("td3n", "td3"), "BTD3": ("btd3", "td3"), "BLX": ("blx", "lex")}
LEARNED = ("TD3n", "LXn", "BTD3", "BLX")
CONFIRMATORY = (("BLX", "LXn"), ("BLX", "BTD3"), ("BTD3", "TD3n"), ("BLX", "RULE"))
NAMES = {"TD3n": "noise-aware standard TD3 (new, base observation)",
         "LXn": "noise-aware lexicographic TD3 (frozen champion)",
         "BTD3": "Bayesian-informed standard TD3", "BLX": "Bayesian-informed lexicographic TD3",
         "RULE": "optimised titration rule (TN kappa 10)", "TD3c": "clean-trained standard TD3 (S21 reference)"}
RULE_CUM_DOSE_SELECTION = 555.95  # LXn's selection_choice.json (comparator rule on the mixture selection set)


def checkpoint(run: Path, rule: str) -> str:
    ch = json.loads((run / "selection_choice.json").read_text())
    return ch["pls_checkpoint" if rule == "pls" else "historical_checkpoint"]


def native_rule(family: str) -> str:
    return "pls" if family == "lex" else "historical"


def specs(arm: str, seeds=SEEDS) -> list[dict]:
    if arm == "LXn":
        return [{**s, "arm": "LXn"} for s in XA.specs("LXn") if s["seed"] in seeds]
    if arm == "TD3c":
        return [{**s, "arm": "TD3c", "group": "td3_clean_k10"} for s in XA.specs("TD3") if s["seed"] in seeds]
    base = arm[:-4] if arm.endswith("_alt") else arm
    if base in NEW:
        group, family = NEW[base]
        rule = native_rule(family)
        if arm.endswith("_alt"):
            rule = "historical" if rule == "pls" else "pls"
        out = []
        for s in seeds:
            run = RUNS / group / f"seed_{s}"
            out.append({"arm": arm, "kind": "bayeslex", "config": f"configs/bayeslex/{group}.yaml", "run": str(run),
                        "ckpt": checkpoint(run, rule), "seed": s, "group": arm, "rule": rule})
        return out
    if arm == "RULE":
        return [{"arm": "RULE", "kind": "replica_rule", "group": XR.comparator_group(), "seed": -1}]
    if arm == "FIXED100" or arm.startswith("T_s"):
        return [{"arm": arm, "kind": "replica_rule", "group": arm, "seed": -1}]
    raise ValueError(f"unknown arm {arm!r}")
