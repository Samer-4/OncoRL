"""Typed configuration for the OncoRL v2 RL pipeline (TD3 and MATD3 on the pharmacometric simulator).

One YAML file describes one experiment. Unknown keys raise, so typos cannot silently fall back to defaults.
Every value that is a modelling choice rather than a published quantity is marked PROPOSED in
``docs/v2_rl_architecture.md``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ANC_SETS = ("hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007")
NOISE_LEVELS = ("clean", "low", "medium", "high")
# matd3_seq: sequential toxicity-led coordination; matd3_seq_bounded: the same with a headroom-scaled (clamp-free)
# composition of the two actors' outputs (both added 2026-11-15)
AGENT_TYPES = ("td3", "matd3", "matd3_seq", "matd3_seq_bounded", "td3_struct", "matd3_seq_struct")
# *_struct (2026-11-16): the same learners with structured dose-effect critics Q = V(s) + g(s,a) - g(s,a_ref) and a
# class-balanced counterfactual dose-difference loss (oncorl.v2rl.learners, oncorl.v2rl.counterfactual)
COMBINERS = ("hard_min", "hard_min_gap", "softmin_st", "softmin_st_gap", "sequential", "sequential_bounded")
OBSERVATION_LAYOUTS = ("base", "history_v1")  # must match oncorl.v2rl.env.OBS_LAYOUTS


@dataclass
class EnvSpec:
    horizon_days: float = 168.0  # last decision strictly before day 168 (8 x 21 d)
    evaluation_day: float = 189.0  # fixed outcome day (= week-27 AVADO scan); never terminate early
    cycle_days: float = 21.0  # label q3w
    hold_days: float = 7.0  # re-check after a hold (existing OncoRL v2 convention, PROPOSED)
    max_dose: float = 100.0  # mg/m2; exploratory continuous range [0, max_dose]
    min_administered_dose: float = 5.0  # executed doses below this are treated as a hold (PROPOSED)
    anc_hold_threshold: float = 1.5  # 1e9/L; label: do not administer below 1500 cells/mm3 (mandatory)
    anc_sets: tuple[str, ...] = ANC_SETS  # sampled uniformly per training episode
    ozawa_circ0: float = 5.0  # scenario baseline for the Ozawa set (as in all earlier OncoRL v2 reports)
    lab_days_after_visit: tuple[float, ...] = (7.0, 14.0)  # interim CBCs within a 21-day course (PROPOSED)
    # SENSITIVITY ONLY (not a published value): multiplies each patient's Krishnan resistance rate lambda before the
    # simulator is built. 1.0 = published model. The published implementation (oncorl.pmx) is not modified.
    resistance_scale: float = 1.0

    def __post_init__(self) -> None:
        self.anc_sets = tuple(self.anc_sets)
        self.lab_days_after_visit = tuple(float(d) for d in self.lab_days_after_visit)
        unknown = set(self.anc_sets) - set(ANC_SETS)
        if unknown or not self.anc_sets:
            raise ValueError(f"anc_sets must be a non-empty subset of {ANC_SETS}")
        if not 0 < self.horizon_days <= self.evaluation_day:
            raise ValueError("need 0 < horizon_days <= evaluation_day")
        if not self.resistance_scale > 0:
            raise ValueError("resistance_scale must be > 0 (the Krishnan model requires lambda > 0)")
        if not 0 <= self.min_administered_dose < self.max_dose:
            raise ValueError("need 0 <= min_administered_dose < max_dose")
        for name in ("cycle_days", "hold_days", "horizon_days", "evaluation_day"):
            if (getattr(self, name) * 4) % 1:
                raise ValueError(f"{name} must be a multiple of 6 hours")


@dataclass
class NoiseSpec:
    level: str = "clean"  # training observation-noise level (evaluation sweeps all levels)
    master_seed: int = 7_000_001  # observation-noise seed, independent of patient and training seeds

    def __post_init__(self) -> None:
        if self.level not in NOISE_LEVELS:
            raise ValueError(f"noise level must be one of {NOISE_LEVELS}")


@dataclass
class RewardSpec:
    """reward_k = tumour_scale * (-delta log SLD_true) - lambda * DSN_k / cost_unit_days."""

    tumour_scale: float = 1.0
    cost_unit_days: float = 7.0  # cost in severe-neutropenia weeks
    severe_anc: float = 0.5  # CTCAE grade 4 threshold, 1e9/L
    mode: str = "lagrangian"  # "fixed" (preference sweep) or "lagrangian" (constraint sweep)
    lam: float = 0.2  # fixed lambda, or initial lambda for the Lagrangian
    kappa_days: float = 10.0  # constraint: E[DSN over 0..evaluation_day] <= kappa (research threshold)
    dual_lr: float = 0.05  # lambda += dual_lr * (mean DSN - kappa) / kappa, per dual update
    dual_every_episodes: int = 20
    lam_max: float = 5.0
    per_config_multiplier: bool = False  # True: one multiplier per ANC configuration (robust constraint)
    gamma_per_cycle: float = 1.0  # discount per 21 days; per transition gamma ** (dt / 21 d)

    def __post_init__(self) -> None:
        if self.mode not in ("fixed", "lagrangian"):
            raise ValueError("reward mode must be 'fixed' or 'lagrangian'")
        if not 0 < self.gamma_per_cycle <= 1:
            raise ValueError("gamma_per_cycle must be in (0, 1]")
        if self.lam < 0 or self.lam_max <= 0 or self.kappa_days <= 0 or self.cost_unit_days <= 0:
            raise ValueError("lam >= 0, lam_max > 0, kappa_days > 0, cost_unit_days > 0 required")


@dataclass
class AgentSpec:
    # "td3" (single agent, union observation), "matd3" (two actors, centralised critics, min-combiner) or
    # "matd3_seq" (two actors; the oncology actor adjusts the toxicity actor's proposal; executed-dose critics)
    type: str = "td3"
    combiner: str = "hard_min"  # MATD3 only: see COMBINERS
    softmin_temperature_mg: float = 5.0  # Boltzmann soft-min temperature in mg/m2 (softmin_* combiners)
    gap_coef: float = 0.05  # weight of the normalised action-gap regulariser (*_gap combiners)
    # MATD3 critic input: "raw_and_min" = (o, a_O, a_X, min(a_O, a_X)) [pilot default];
    # "executed" = (o, min(a_O, a_X)) only -- the executed-dose critic ablation (exact hard-min, no raw proposals)
    critic_input: str = "raw_and_min"
    # Observation layout the networks consume: "base" = the original 27 features (all runs before 2026-11-15);
    # "history_v1" = base + 7 appended treatment-response history features (oncorl.v2rl.env.HISTORY_FEATURES)
    observation: str = "base"
    # matd3_seq only: bound R on the oncology actor's adjustment, D_req = clip(D_tox + dD, 0, max_dose), |dD| <= R
    # (an experimental design choice, not a clinically validated safety margin)
    seq_adjust_mg: float = 20.0
    # critic target horizon: 1 = the original one-step TD target; n > 1 = n-step targets built by
    # oncorl.v2rl.buffer.NStepReplay (added 2026-11-15). Every other learner setting is unchanged.
    n_step: int = 1
    hidden_sizes: tuple[int, ...] = (256, 256)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    tau: float = 0.005
    policy_noise: float = 0.2  # target-policy smoothing std (normalised action units)
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.15
    batch_size: int = 256
    buffer_size: int = 200_000
    grad_clip: float = 10.0  # max global grad-norm per network (diagnostic safety; logged when active)
    # *_struct only (structured dose-effect critic + counterfactual supervision; unused by every other type)
    cf_every_episodes: int = 4  # one counterfactual decision state from every k-th learning episode
    cf_buffer_states: int = 300  # FIFO capacity (states); older states were generated by older policies
    cf_batch_states: int = 32  # counterfactual states per critic update
    cf_min_states: int = 8  # the counterfactual loss starts once the store holds this many states
    cf_weight: float = 1.0  # weight of the class-balanced dose-difference loss (as validated offline)
    cf_material: float = 0.005  # |dG| below which a pair carries no weight
    cf_huber_beta: float = 1.0
    head_l2: float = 1e-3  # L2 on the dose-effect head weights
    ref_default_mg: float = 75.0  # reference dose before any dose has been given

    def __post_init__(self) -> None:
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        if self.type not in AGENT_TYPES:
            raise ValueError(f"agent type must be one of {AGENT_TYPES}")
        if self.combiner not in COMBINERS:
            raise ValueError(f"combiner must be one of {COMBINERS}")
        if self.observation not in OBSERVATION_LAYOUTS:
            raise ValueError(f"observation must be one of {OBSERVATION_LAYOUTS}")
        if self.critic_input not in ("raw_and_min", "executed"):
            raise ValueError("critic_input must be 'raw_and_min' or 'executed'")
        if self.critic_input == "executed" and self.combiner.startswith("softmin"):
            raise ValueError("the executed-dose critic uses the exact hard-min; combine it with hard_min[_gap] only")
        if (self.type in ("matd3_seq", "matd3_seq_struct")) != (self.combiner == "sequential"):
            raise ValueError("combiner 'sequential' is used exactly by agent types 'matd3_seq' and 'matd3_seq_struct'")
        if (self.type == "matd3_seq_bounded") != (self.combiner == "sequential_bounded"):
            raise ValueError("combiner 'sequential_bounded' is used exactly by agent type 'matd3_seq_bounded'")
        if self.type in ("matd3_seq", "matd3_seq_bounded", "matd3_seq_struct") and self.critic_input != "executed":
            raise ValueError("sequential MATD3 critics see only the executed request (critic_input='executed')")
        if not self.seq_adjust_mg > 0:
            raise ValueError("seq_adjust_mg must be > 0")
        if int(self.n_step) != self.n_step or self.n_step < 1:
            raise ValueError("n_step must be an integer >= 1")
        self.n_step = int(self.n_step)
        if self.softmin_temperature_mg <= 0 or self.gap_coef < 0:
            raise ValueError("softmin_temperature_mg > 0 and gap_coef >= 0 required")
        if min(self.policy_noise, self.noise_clip, self.exploration_noise) < 0 or self.policy_delay < 1:
            raise ValueError("invalid noise or policy_delay")


@dataclass
class TrainSpec:
    episodes: int = 3000
    warmup_episodes: int = 100  # uniform-random proposals; learning starts afterwards
    updates_per_step: int = 2
    eval_every_episodes: int = 250
    checkpoint_every_episodes: int = 250
    selection_patients: int = 25  # validation patients 0..n-1 (all ANC sets) used for checkpoint selection
    torch_threads: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.warmup_episodes < 0 or self.updates_per_step < 1:
            raise ValueError("invalid training budget")


@dataclass
class EvalSpec:
    report_patient_start: int = 100  # validation patients [start, start+n) are used for reporting only,
    report_patients: int = 100  # disjoint from the selection patients; the test cohort is never used here
    noise_levels: tuple[str, ...] = ("clean", "medium")
    noise_replicate: int = 0
    bootstrap_samples: int = 2000

    def __post_init__(self) -> None:
        self.noise_levels = tuple(self.noise_levels)
        if set(self.noise_levels) - set(NOISE_LEVELS):
            raise ValueError(f"noise levels must be in {NOISE_LEVELS}")


@dataclass
class Experiment:
    name: str
    output_dir: str
    seeds: list[int] = field(default_factory=lambda: [0])
    cohort_master_seed: int = 20261112  # patient generation (oncorl.pmx.population.DEFAULT_MASTER_SEED)
    env: EnvSpec = field(default_factory=EnvSpec)
    noise: NoiseSpec = field(default_factory=NoiseSpec)
    reward: RewardSpec = field(default_factory=RewardSpec)
    agent: AgentSpec = field(default_factory=AgentSpec)
    train: TrainSpec = field(default_factory=TrainSpec)
    eval: EvalSpec = field(default_factory=EvalSpec)

    def __post_init__(self) -> None:
        if self.train.selection_patients > self.eval.report_patient_start:
            raise ValueError("selection patients overlap the reporting patients")
        if self.eval.report_patient_start + self.eval.report_patients > 200:
            raise ValueError("reporting patients exceed the 200-patient validation cohort")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for sec in d.values():
            if isinstance(sec, dict):
                for k, v in sec.items():
                    if isinstance(v, tuple):
                        sec[k] = list(v)
        return d


_SECTIONS = {"env": EnvSpec, "noise": NoiseSpec, "reward": RewardSpec, "agent": AgentSpec, "train": TrainSpec,
             "eval": EvalSpec}


def _build(cls, data: dict[str, Any] | None, where: str):
    data = dict(data or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)} in '{where}'; allowed: {sorted(known)}")
    return cls(**data)


def experiment_from_dict(data: dict[str, Any]) -> Experiment:
    data = dict(data)
    top = {f.name for f in dataclasses.fields(Experiment)}
    unknown = set(data) - top
    if unknown:
        raise ValueError(f"unknown top-level key(s) {sorted(unknown)}")
    for req in ("name", "output_dir"):
        if req not in data:
            raise ValueError(f"missing required key {req!r}")
    kwargs = {k: _build(cls, data.get(k), k) for k, cls in _SECTIONS.items()}
    return Experiment(name=str(data["name"]), output_dir=str(data["output_dir"]),
                      seeds=[int(s) for s in data.get("seeds", [0])],
                      cohort_master_seed=int(data.get("cohort_master_seed", 20261112)), **kwargs)


def load_experiment(path: str | Path, overrides: dict[str, Any] | None = None) -> Experiment:
    with open(path) as f:
        data = yaml.safe_load(f)
    for dotted, value in (overrides or {}).items():
        node = data
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return experiment_from_dict(data)


def save_experiment(exp: Experiment, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(exp.to_dict(), f, sort_keys=False)
