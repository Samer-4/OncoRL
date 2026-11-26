"""Configuration of the lexicographic multi-agent study (``docs/lexmarl_specification.md``).

An arm file names a *base* historical experiment configuration (environment, reward components, training schedule,
evaluation sets) and adds the arm's own fields. Arms:

* ``lex``:    the ANC-first lexicographic TD3 learner, unchanged (``oncorl.v2rl.contrib.anc_first``); this config
              converts to the identical ``ArmConfig`` so the learner is bit-for-bit the historical one;
* ``lmatd3``: lexicographic MATD3 (toxicity specialist sets a ceiling, oncology specialist chooses a fraction of it);
* ``sdc``:    single-agent decomposed control (one network with both heads; capacity- and information-matched).

``train_noise`` is ``clean`` (historical) or ``mixture`` (per-episode level drawn uniformly from ``noise_levels``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from oncorl.v2rl.config import NOISE_LEVELS, Experiment, load_experiment

ARMS = ("lex", "lmatd3", "sdc")
AGENT_IDS = {"lex": "td3_lex", "lmatd3": "lex_matd3", "sdc": "lex_sdc"}
TRAIN_NOISE = ("clean", "mixture")


class LexMarlConfigError(ValueError):
    """A lexicographic multi-agent arm configuration is invalid."""


@dataclass(frozen=True)
class LexMarlConfig:
    arm: str
    group: str
    base_config: str
    base_overrides: dict[str, Any] = field(default_factory=dict)
    train_noise: str = "clean"
    noise_levels: tuple[str, ...] = ("clean", "low", "medium", "high")
    budget_days: float = 10.0
    # TD3 (historical values)
    hidden_sizes: tuple[int, ...] = (256, 256)
    sdc_hidden: tuple[int, ...] = (362, 362)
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
    # actor pre-activation bound (0 = off); lex keeps the historical 0
    preact_bound: float = 3.0
    preact_weight: float = 1.0
    # past-toxicity estimator
    phat_hidden: tuple[int, ...] = (64, 64)
    phat_lr: float = 1e-3
    # EMA rate of the gradient-scale normalisers (LX's lex_scale_rate; SDC's s_O)
    scale_rate: float = 0.01
    # split exploration / target-smoothing noise between the two decision components (sigma / sqrt(2) each)
    noise_split: bool = True
    # critic-grid boundary diagnostics (mg/m2)
    grid_step: float = 5.0

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise LexMarlConfigError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not self.group or not isinstance(self.group, str):
            raise LexMarlConfigError("group must be a non-empty string")
        if self.train_noise not in TRAIN_NOISE:
            raise LexMarlConfigError(f"train_noise must be one of {TRAIN_NOISE}")
        object.__setattr__(self, "noise_levels", tuple(str(x) for x in self.noise_levels))
        if not self.noise_levels or set(self.noise_levels) - set(NOISE_LEVELS):
            raise LexMarlConfigError(f"noise_levels must be a non-empty subset of {NOISE_LEVELS}")
        for name in ("budget_days", "actor_lr", "critic_lr", "tau", "phat_lr", "scale_rate", "grid_step"):
            if not float(getattr(self, name)) > 0:
                raise LexMarlConfigError(f"{name} must be positive")
        if self.preact_bound < 0 or self.preact_weight < 0:
            raise LexMarlConfigError("preact_bound and preact_weight must be non-negative")
        if self.arm == "lex" and self.preact_bound != 0.0:
            raise LexMarlConfigError("arm 'lex' is the unchanged ANC-first learner: preact_bound must be 0")
        for name in ("policy_delay", "batch_size", "buffer_size"):
            if int(getattr(self, name)) < 1:
                raise LexMarlConfigError(f"{name} must be >= 1")
        for name in ("hidden_sizes", "sdc_hidden", "phat_hidden"):
            object.__setattr__(self, name, tuple(int(h) for h in getattr(self, name)))
        object.__setattr__(self, "base_overrides", dict(self.base_overrides))

    @property
    def agent_id(self) -> str:
        return AGENT_IDS[self.arm]

    def experiment(self) -> Experiment:
        exp = load_experiment(self.base_config, self.base_overrides)
        if exp.agent.observation != "base":
            raise LexMarlConfigError("the lexmarl arms use the base observation layout")
        if exp.noise.level != "clean":
            raise LexMarlConfigError("set training noise with train_noise, not in the base config")
        return exp

    def arm_config(self):
        """The ANC-first ``ArmConfig`` of arm ``lex`` (identical field values to the historical lex_k10 runs)."""
        if self.arm != "lex":
            raise LexMarlConfigError("only arm 'lex' maps to an ANC-first ArmConfig")
        from oncorl.v2rl.contrib.anc_first.config import ArmConfig

        return ArmConfig(arm="lex", group=self.group, base_config=self.base_config,
                         base_overrides=dict(self.base_overrides), budget_days=self.budget_days,
                         hidden_sizes=self.hidden_sizes, actor_lr=self.actor_lr, critic_lr=self.critic_lr,
                         tau=self.tau, policy_noise=self.policy_noise, noise_clip=self.noise_clip,
                         policy_delay=self.policy_delay, exploration_noise=self.exploration_noise,
                         batch_size=self.batch_size, buffer_size=self.buffer_size, grad_clip=self.grad_clip,
                         preact_bound=0.0, phat_hidden=self.phat_hidden, phat_lr=self.phat_lr,
                         lex_scale_rate=self.scale_rate)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in ("hidden_sizes", "sdc_hidden", "phat_hidden", "noise_levels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LexMarlConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise LexMarlConfigError(f"unknown lexmarl config key(s): {sorted(unknown)}")
        return cls(**data)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> LexMarlConfig:
    data = yaml.safe_load(Path(path).read_text())
    data.update(overrides or {})
    return LexMarlConfig.from_dict(data)


def save_config(cfg: LexMarlConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
