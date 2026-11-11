"""Experiment orchestration shared by the command-line scripts (kept here so scripts stay thin)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from oncorl.config import ExperimentConfig, apply_smoke_overrides, load_config
from oncorl.envs.ahn_chemo import make_env
from oncorl.evaluation.rollout import EpisodeRecord, evaluate_policy
from oncorl.policies.base import Policy
from oncorl.policies.baselines import DEFAULT_BASELINES, make_baseline
from oncorl.seeding import preserved_global_numpy_rng, test_seeds, validation_seeds


def load_experiment(path: str | Path, smoke: bool = False, output_dir: str | None = None) -> ExperimentConfig:
    cfg = load_config(path)
    if smoke:
        cfg = apply_smoke_overrides(cfg)
    if output_dir is not None:
        cfg.output_dir = output_dir
    return cfg


def make_experiment_env(cfg: ExperimentConfig) -> gym.Env:
    return make_env(cfg.env.env_id, cfg.env.max_t, cfg.env.env_kwargs)


def build_baselines(cfg: ExperimentConfig, action_space: gym.spaces.Box) -> list[Policy]:
    specs = cfg.baselines or list(DEFAULT_BASELINES)
    policies = [make_baseline(s, action_space) for s in specs]
    names = [p.name for p in policies]
    if len(set(names)) != len(names):
        raise ValueError(f"baseline names must be unique, got {names}")
    return policies


def experiment_test_seeds(cfg: ExperimentConfig) -> list[int]:
    return test_seeds(cfg.eval.test_episodes, cfg.eval.test_seed_base)


def experiment_validation_seeds(cfg: ExperimentConfig) -> list[int]:
    return validation_seeds(cfg.eval.validation_episodes, cfg.eval.validation_seed_base)


def run_policies(
    env: gym.Env, policies: Sequence[Policy], seeds: Sequence[int]
) -> dict[str, list[EpisodeRecord]]:
    """Evaluate every policy on the *same* patient seeds (common random numbers)."""
    out: dict[str, list[EpisodeRecord]] = {}
    for policy in policies:
        with preserved_global_numpy_rng():
            out[policy.name] = evaluate_policy(env, policy, seeds)
    return out


def records_long_frame(records_by_policy: Mapping[str, Sequence[EpisodeRecord]]) -> pd.DataFrame:
    """Long-format time series ("table view" of trajectory figures).

    Columns ``N, T, I, B`` are the full simulator state (analysis only); ``obs_T, obs_I, obs_B`` are
    what the agent observed; ``dose`` / ``reward`` are the action taken and reward received *from*
    that row's state (NaN on the final row).
    """
    frames = []
    for name, recs in records_by_policy.items():
        for r in recs:
            n = r.length + 1
            frames.append(
                pd.DataFrame(
                    {
                        "policy": name,
                        "episode_seed": r.episode_seed,
                        "step": np.arange(n),
                        "day": r.times_days,
                        "N": r.states[:, 0],
                        "T": r.states[:, 1],
                        "I": r.states[:, 2],
                        "B": r.states[:, 3],
                        "obs_T": r.observations[:, 0],
                        "obs_I": r.observations[:, 1],
                        "obs_B": r.observations[:, 2],
                        "dose": np.append(r.actions[:, 0], np.nan),
                        "reward": np.append(r.rewards, np.nan),
                        "terminated": r.terminated,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def save_records_npz(records_by_policy: Mapping[str, Sequence[EpisodeRecord]], path: str | Path) -> Path:
    """Compressed archive of every trajectory (bulky; git-ignored)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, recs in records_by_policy.items():
        for r in recs:
            key = f"{name}__{r.episode_seed}"
            arrays[f"{key}__observations"] = r.observations
            arrays[f"{key}__states"] = r.states
            arrays[f"{key}__actions"] = r.actions
            arrays[f"{key}__rewards"] = r.rewards
            arrays[f"{key}__flags"] = np.array([r.terminated, r.truncated])
    np.savez_compressed(path, **arrays)
    return path


def discover_td3_runs(cfg: ExperimentConfig) -> dict[int, Path]:
    """Map training seed -> run directory for every ``td3/seed_<n>`` folder that has checkpoints."""
    root = Path(cfg.output_dir) / "td3"
    runs = {}
    for d in sorted(root.glob("seed_*")):
        if (d / "checkpoints" / "last.pt").exists():
            runs[int(d.name.split("_", 1)[1])] = d
    return runs
