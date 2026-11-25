"""Configuration of the ANC-first arms (``docs/anc_first_k10_specification.md``).

An arm file names a *base* historical experiment configuration (environment, reward components, noise, training
schedule, evaluation sets) and adds the arm's own fields. The base supplies everything the arms share with the original
TD3 runs; nothing in it is changed except through explicit ``base_overrides`` (used by the smoke tests only).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from oncorl.v2rl.config import Experiment, load_experiment

ARMS = ("lex", "pcc", "sep", "shield")
#: label used in the statistics design for each arm
ARM_LABELS = {"lex": "LX", "pcc": "PC", "sep": "SC", "shield": "SH"}
#: registry id of each arm
AGENT_IDS = {"lex": "td3_lex", "pcc": "td3_patient_constrained", "sep": "td3_sepcrit", "shield": "td3_shield"}


class ArmConfigError(ValueError):
    """An ANC-first arm configuration is invalid."""


@dataclass(frozen=True)
class ArmConfig:
    arm: str
    group: str
    base_config: str
    base_overrides: dict[str, Any] = field(default_factory=dict)
    # patient-level toxicity requirement
    budget_days: float = 10.0
    violation_eps_days: float = 0.5
    # multiplier (pcc: nu on patient-level violation; sep: historical pooled lambda)
    dual_init: float = 0.2
    dual_lr: float = 0.05
    dual_every_episodes: int = 20
    dual_max: float = 5.0
    # TD3 (historical values)
    hidden_sizes: tuple[int, ...] = (256, 256)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.15
    batch_size: int = 256
    buffer_size: int = 200_000
    grad_clip: float = 10.0
    # actor pre-activation bound (0 = off): penalty w * mean(relu(|z| - bound)^2) keeps tanh out of exact float32
    # saturation (audit F13) where the optimum sits on the action boundary (shield arm; pre-launch fix)
    preact_bound: float = 0.0
    preact_weight: float = 1.0
    # past-toxicity estimator
    phat_hidden: tuple[int, ...] = (64, 64)
    phat_lr: float = 1e-3
    # lexicographic gradient-scale EMA rate
    lex_scale_rate: float = 0.01
    # predictive shield
    shield_members: int = 5
    shield_hidden: tuple[int, ...] = (64, 64)
    shield_lr: float = 1e-3
    shield_steps: int = 1500
    shield_batch: int = 256
    shield_z: float = 1.0
    shield_grid_step: float = 2.5
    shield_refit_every: int = 250

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ArmConfigError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not self.group or not isinstance(self.group, str):
            raise ArmConfigError("group must be a non-empty string")
        for name in ("budget_days", "dual_lr", "dual_max", "actor_lr", "critic_lr", "tau", "phat_lr", "shield_lr",
                     "shield_grid_step"):
            if not float(getattr(self, name)) > 0:
                raise ArmConfigError(f"{name} must be positive")
        if self.violation_eps_days < 0 or self.dual_init < 0 or self.shield_z < 0 or self.preact_bound < 0:
            raise ArmConfigError("violation_eps_days, dual_init and shield_z must be non-negative")
        for name in ("dual_every_episodes", "policy_delay", "batch_size", "buffer_size", "shield_members",
                     "shield_steps", "shield_batch", "shield_refit_every"):
            if int(getattr(self, name)) < 1:
                raise ArmConfigError(f"{name} must be >= 1")
        object.__setattr__(self, "hidden_sizes", tuple(int(h) for h in self.hidden_sizes))
        object.__setattr__(self, "phat_hidden", tuple(int(h) for h in self.phat_hidden))
        object.__setattr__(self, "shield_hidden", tuple(int(h) for h in self.shield_hidden))
        object.__setattr__(self, "base_overrides", dict(self.base_overrides))

    @property
    def agent_id(self) -> str:
        return AGENT_IDS[self.arm]

    @property
    def label(self) -> str:
        return ARM_LABELS[self.arm]

    def experiment(self) -> Experiment:
        """The base historical experiment (with ``base_overrides`` applied, smoke tests only)."""
        exp = load_experiment(self.base_config, self.base_overrides)
        if exp.agent.observation != "base":
            raise ArmConfigError("the ANC-first arms use the base observation layout")
        return exp

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in ("hidden_sizes", "phat_hidden", "shield_hidden"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArmConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ArmConfigError(f"unknown ANC-first config key(s): {sorted(unknown)}")
        return cls(**data)


def load_arm_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ArmConfig:
    data = yaml.safe_load(Path(path).read_text())
    data.update(overrides or {})
    return ArmConfig.from_dict(data)


def save_arm_config(cfg: ArmConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
