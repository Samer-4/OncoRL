"""Experiment configuration: typed dataclasses loaded from YAML.

One YAML file describes one experiment (one environment setting). The *same* ``env`` and ``eval``
sections are used by the baseline script, the TD3 trainer and the evaluator, which guarantees that
TD3 and the baselines are compared on matched environment settings and matched test patients.
Unknown keys raise an error so that typos cannot silently fall back to defaults.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from oncorl.seeding import DEFAULT_TEST_SEED_BASE, DEFAULT_VALIDATION_SEED_BASE


@dataclass
class EnvConfig:
    """Which upstream environment to build (see ``oncorl.envs.CONTINUOUS_ENV_IDS``)."""

    env_id: str = "AhnChemoEnv-continuous-setting1"
    max_t: int = 600  # 6-hour steps; 600 = 150 days (upstream default)
    env_kwargs: dict[str, Any] = field(default_factory=dict)  # only for the generic env id


@dataclass
class TD3Config:
    """TD3 hyperparameters (Fujimoto et al., 2018). Actions are normalised to [-1, 1] internally."""

    hidden_sizes: tuple[int, ...] = (256, 256)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005  # Polyak coefficient for target networks
    policy_noise: float = 0.2  # std of target-policy-smoothing noise (normalised action units)
    noise_clip: float = 0.5  # clip of target-policy-smoothing noise (normalised action units)
    policy_delay: int = 2  # critic updates per actor/target update
    exploration_noise: float = 0.1  # std of Gaussian behaviour noise (normalised action units)
    batch_size: int = 256
    buffer_size: int = 1_000_000

    def __post_init__(self) -> None:
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if self.policy_delay < 1 or self.batch_size < 1 or self.buffer_size < 1:
            raise ValueError("policy_delay, batch_size and buffer_size must be >= 1")
        if min(self.policy_noise, self.noise_clip, self.exploration_noise) < 0:
            raise ValueError("noise parameters must be non-negative")


@dataclass
class TrainConfig:
    """Training-loop settings."""

    total_steps: int = 100_000  # environment steps per training run
    start_steps: int = 10_000  # uniform-random warm-up steps; gradient updates start afterwards
    updates_per_step: int = 1
    eval_interval: int = 5_000  # environment steps between validation evaluations
    checkpoint_interval: int = 0  # also keep step_<n>.pt every n steps (0 = only best.pt / last.pt)
    torch_threads: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.total_steps < 1 or self.eval_interval < 1 or self.updates_per_step < 1:
            raise ValueError("total_steps, eval_interval and updates_per_step must be >= 1")
        if self.start_steps < 0 or self.checkpoint_interval < 0:
            raise ValueError("start_steps and checkpoint_interval must be >= 0")


@dataclass
class EvalConfig:
    """Patient seeds used for validation (model selection) and testing (reporting)."""

    validation_episodes: int = 10
    validation_seed_base: int = DEFAULT_VALIDATION_SEED_BASE
    test_episodes: int = 100
    test_seed_base: int = DEFAULT_TEST_SEED_BASE
    bootstrap_samples: int = 2000  # for confidence intervals of means

    def __post_init__(self) -> None:
        val = range(self.validation_seed_base, self.validation_seed_base + self.validation_episodes)
        test = range(self.test_seed_base, self.test_seed_base + self.test_episodes)
        if set(val) & set(test):
            raise ValueError("validation and test patient seeds overlap; change the seed bases")


@dataclass
class BaselineSpec:
    """A non-learning reference policy (see ``oncorl.policies.baselines``)."""

    type: str  # "constant" | "random" | "tumor_feedback"
    name: str | None = None
    dose: float | None = None  # for "constant"
    seed: int = 0  # for "random"
    t_ref: float = 0.2  # for "tumor_feedback"
    gain: float = 1.0  # for "tumor_feedback"


@dataclass
class ExperimentConfig:
    name: str
    output_dir: str
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    env: EnvConfig = field(default_factory=EnvConfig)
    td3: TD3Config = field(default_factory=TD3Config)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    baselines: list[BaselineSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["td3"]["hidden_sizes"] = list(self.td3.hidden_sizes)
        return d


def _build(cls, data: dict[str, Any] | None, where: str):
    data = dict(data or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) {sorted(unknown)} in '{where}'. Allowed: {sorted(known)}")
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    data = dict(data)
    top_known = {f.name for f in dataclasses.fields(ExperimentConfig)}
    unknown = set(data) - top_known
    if unknown:
        raise ValueError(f"Unknown top-level key(s) {sorted(unknown)}. Allowed: {sorted(top_known)}")
    for required in ("name", "output_dir"):
        if required not in data:
            raise ValueError(f"Missing required key '{required}'")
    return ExperimentConfig(
        name=str(data["name"]),
        output_dir=str(data["output_dir"]),
        seeds=[int(s) for s in data.get("seeds", [0, 1, 2, 3, 4])],
        env=_build(EnvConfig, data.get("env"), "env"),
        td3=_build(TD3Config, data.get("td3"), "td3"),
        train=_build(TrainConfig, data.get("train"), "train"),
        eval=_build(EvalConfig, data.get("eval"), "eval"),
        baselines=[_build(BaselineSpec, b, f"baselines[{i}]") for i, b in enumerate(data.get("baselines", []))],
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        return config_from_dict(yaml.safe_load(f))


def apply_smoke_overrides(cfg: ExperimentConfig) -> ExperimentConfig:
    """Shrink an experiment to a seconds-long smoke test (same env, same algorithm, tiny budget).

    Outputs go to ``results/smoke/<name>`` so smoke artefacts never mix with real results.
    """
    d = cfg.to_dict()
    d["output_dir"] = str(Path("results") / "smoke" / cfg.name)
    d["seeds"] = d["seeds"][:1]
    d["train"].update(total_steps=1200, start_steps=300, eval_interval=600, checkpoint_interval=0)
    d["eval"].update(validation_episodes=2, test_episodes=3, bootstrap_samples=200)
    return config_from_dict(d)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
