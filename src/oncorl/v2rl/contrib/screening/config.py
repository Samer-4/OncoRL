"""Configuration of the architecture-screening sandboxes (``docs/screening_specification.md``).

One frozen dataclass for every sandbox. ``base_overrides`` sets the schedule (episodes, warm-up, checkpoint cadence) on
the historical experiment configuration; the environment, reward components, protocol and evaluation sets are never
changed. S0 and S6 are the unchanged ``lexmarl`` learners and convert to a ``LexMarlConfig``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from oncorl.v2rl.config import NOISE_LEVELS, Experiment, load_experiment

SANDBOXES = {
    "S0": ("td3", False, "noise-trained lexicographic TD3 (reference)"),
    "S1": ("sac", False, "lexicographic SAC"),
    "S2": ("ppo", False, "lexicographic PPO"),
    "S3": ("sac", True, "lexicographic multi-agent SAC"),
    "S4": ("ppo", True, "lexicographic MAPPO"),
    "S5": ("maddpg", True, "lexicographic MADDPG"),
    "S6": ("matd3", True, "noise-trained lexicographic MATD3 (reference)"),
}
AGENT_IDS = {"S1": "lex_sac", "S2": "lex_ppo", "S3": "lex_masac", "S4": "lex_mappo", "S5": "lex_maddpg"}
LABELS = {k: k for k in SANDBOXES}


class ScreenConfigError(ValueError):
    """A screening sandbox configuration is invalid."""


@dataclass(frozen=True)
class ScreenConfig:
    sandbox: str
    group: str
    base_config: str
    base_overrides: dict[str, Any] = field(default_factory=dict)
    noise_levels: tuple[str, ...] = ("clean", "low", "medium", "high")
    budget_days: float = 10.0
    coordination: str = "ceiling_fraction"
    # shared network sizes and estimator
    hidden_sizes: tuple[int, ...] = (256, 256)
    phat_hidden: tuple[int, ...] = (64, 64)
    phat_lr: float = 1e-3
    scale_rate: float = 0.01
    grad_clip: float = 10.0
    # off-policy (SAC, MADDPG)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 200_000
    exploration_noise: float = 0.15  # MADDPG (split sigma / sqrt(2) between the two components)
    preact_bound: float = 3.0  # MADDPG actors, as S6
    preact_weight: float = 1.0
    # SAC
    alpha_init: float = 0.1
    alpha_lr: float = 3e-4
    target_entropy: float = -1.0
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    # PPO / MAPPO
    ppo_lr: float = 3e-4
    ppo_adam_eps: float = 1e-5
    rollout_episodes: int = 10
    ppo_epochs: int = 10
    minibatch_size: int = 32
    clip_ratio: float = 0.2
    gae_lambda: float = 0.95
    ppo_max_grad_norm: float = 0.5
    entropy_coef: float = 0.0
    log_std_init: float = 0.0
    phat_steps_per_transition: int = 2
    phat_batch: int = 256

    def __post_init__(self) -> None:
        if self.sandbox not in SANDBOXES:
            raise ScreenConfigError(f"sandbox must be one of {sorted(SANDBOXES)}, got {self.sandbox!r}")
        if not self.group:
            raise ScreenConfigError("group must be a non-empty string")
        if self.coordination != "ceiling_fraction":
            raise ScreenConfigError("Stage 1 uses only the ceiling_fraction coordination (spec §4)")
        object.__setattr__(self, "noise_levels", tuple(str(x) for x in self.noise_levels))
        if not self.noise_levels or set(self.noise_levels) - set(NOISE_LEVELS):
            raise ScreenConfigError(f"noise_levels must be a non-empty subset of {NOISE_LEVELS}")
        for name in ("budget_days", "actor_lr", "critic_lr", "tau", "alpha_init", "alpha_lr", "ppo_lr", "clip_ratio",
                     "phat_lr", "scale_rate"):
            if not float(getattr(self, name)) > 0:
                raise ScreenConfigError(f"{name} must be positive")
        if not 0 <= self.gae_lambda <= 1:
            raise ScreenConfigError("gae_lambda must lie in [0, 1]")
        for name in ("batch_size", "buffer_size", "rollout_episodes", "ppo_epochs", "minibatch_size",
                     "phat_steps_per_transition", "phat_batch"):
            if int(getattr(self, name)) < 1:
                raise ScreenConfigError(f"{name} must be >= 1")
        for name in ("hidden_sizes", "phat_hidden"):
            object.__setattr__(self, name, tuple(int(h) for h in getattr(self, name)))
        object.__setattr__(self, "base_overrides", dict(self.base_overrides))

    @property
    def algorithm(self) -> str:
        return SANDBOXES[self.sandbox][0]

    @property
    def multi_agent(self) -> bool:
        return SANDBOXES[self.sandbox][1]

    @property
    def description(self) -> str:
        return SANDBOXES[self.sandbox][2]

    @property
    def on_policy(self) -> bool:
        return self.algorithm == "ppo"

    def experiment(self) -> Experiment:
        exp = load_experiment(self.base_config, self.base_overrides)
        if exp.agent.observation != "base" or exp.noise.level != "clean":
            raise ScreenConfigError("the base config must use the base layout; training noise is set by the sandbox")
        if self.on_policy:
            if exp.train.checkpoint_every_episodes % self.rollout_episodes or \
                    exp.train.eval_every_episodes % self.rollout_episodes or exp.train.episodes % self.rollout_episodes:
                raise ScreenConfigError("rollout_episodes must divide the episode count and the checkpoint cadence")
        return exp

    def lexmarl_config(self):
        """S0 / S6: the unchanged lexmarl learner (noise mixture) with this sandbox's schedule."""
        from oncorl.v2rl.contrib.lexmarl.config import LexMarlConfig

        if self.sandbox not in ("S0", "S6"):
            raise ScreenConfigError("only S0 and S6 are lexmarl reference learners")
        arm = "lex" if self.sandbox == "S0" else "lmatd3"
        return LexMarlConfig(arm=arm, group=self.group, base_config=self.base_config,
                             base_overrides=dict(self.base_overrides), train_noise="mixture",
                             noise_levels=self.noise_levels, budget_days=self.budget_days,
                             preact_bound=0.0 if arm == "lex" else 3.0)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in ("hidden_sizes", "phat_hidden", "noise_levels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScreenConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ScreenConfigError(f"unknown screening config key(s): {sorted(unknown)}")
        return cls(**data)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ScreenConfig:
    data = yaml.safe_load(Path(path).read_text())
    data.update(overrides or {})
    return ScreenConfig.from_dict(data)


def save_config(cfg: ScreenConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
