"""Arms, run directories and evaluation tasks of the full-scale SAC / multi-agent SAC study
(docs/sac_full_scale_specification.md §2, §5, §7).

Arm A (noise-trained lexicographic TD3) reuses the verified LXn runs and evaluation of ``lexmarl_k10``; Arms B
(lexicographic SAC, S1) and C (lexicographic multi-agent SAC, S3) are fresh runs of the unchanged Stage 3 screening
configurations. Evaluation reuses the screening evaluator (common random numbers, historical patient set: the sealed
test and audit cohorts cannot be reached) with the ``lexmarl`` checkpoint plan (patient-level rule = primary group,
``@last``, ``@hist`` where the historical rule picks a different checkpoint).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STUDY = Path("results/studies/sac_full_scale")
LEXMARL = Path("results/studies/lexmarl_k10")
SEEDS = (0, 1, 2, 3, 4)
SOURCES = ("report", "confirm")  # primary checkpoint: validation 100-199 (primary) and 25-99 (non-independent)
NOISES = ("clean", "medium")
SECONDARY_SOURCES = ("report",)  # last.pt and the historical-rule checkpoint
COUNTERFACTUALS = {"o_ceiling": {"o_mode": "ceiling"}, "x_100": {"x_mode": "fixed100"}}
PROBE_SOURCE = "report"  # validation 100-149 x 4 ANC models, clean (the lexmarl probe states)


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    sandbox: str
    config: str
    group: str
    multi: bool

    @property
    def runs(self) -> Path:
        return STUDY / "runs" / self.group

    def run_dir(self, seed: int) -> Path:
        return self.runs / f"seed_{seed}"


ARMS = {"B": Arm("B", "SAC", "S1", "configs/screening/stage3/s1.yaml", "s1_lex_sac_stage3", False),
        "C": Arm("C", "MASAC", "S3", "configs/screening/stage3/s3.yaml", "s3_lex_masac_stage3", True)}
ARM_A = {"label": "LXn", "sandbox": "S0", "config": "configs/screening/stage3/s0.yaml",
         "runs": LEXMARL / "runs" / "lex_noise_k10", "group": "lex_noise_k10",
         "eval": LEXMARL / "eval_parts" / "lex_noise", "probe": LEXMARL / "probe"}


def eval_specs(arm: Arm, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """(primary, last.pt, historical-rule) specs of one seed (``lexmarl.plan.arm_specs``, kind ``screening``)."""
    from oncorl.v2rl.contrib.lexmarl.plan import arm_specs

    main, last, hist = arm_specs(arm.runs, arm.group, "screening", primary="pls")
    pick = [[{**s, "sandbox": arm.sandbox} for s in lst if s["seed"] == seed] for lst in (main, last, hist)]
    if len(pick[0]) != 1:
        raise FileNotFoundError(f"{arm.run_dir(seed)}: no checkpoint selection")
    return pick[0], pick[1], pick[2]


def eval_tasks(arm: Arm, seed: int, config: str) -> list[tuple]:
    from oncorl.v2rl.contrib.screening.evaluate import tasks_for

    main, last, hist = eval_specs(arm, seed)
    return (tasks_for(config, main, list(SOURCES), list(NOISES)) +
            tasks_for(config, last, list(SECONDARY_SOURCES), list(NOISES)) +
            tasks_for(config, hist, list(SECONDARY_SOURCES), list(NOISES)))


def counterfactual_tasks(arm: Arm, seed: int, config: str) -> list[tuple]:
    """Paired specialist replacements at the primary checkpoint (validation 100-199, clean and medium)."""
    from oncorl.v2rl.contrib.screening.evaluate import tasks_for

    if not arm.multi:
        raise ValueError("specialist interventions apply to the two-specialist arm only")
    main, _, _ = eval_specs(arm, seed)
    base = main[0]
    specs = [{**base, **mode, "name": f"{arm.group}~{tag}/seed_{seed}", "group": f"{arm.group}~{tag}"}
             for tag, mode in COUNTERFACTUALS.items()]
    return tasks_for(config, specs, ["report"], list(NOISES))
