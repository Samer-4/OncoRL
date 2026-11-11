"""TD3 training loop for the upstream AhnChemoEnv.

Per environment step:
  * warm-up (first ``start_steps`` steps): uniform random actions;
  * afterwards: ``a = clip(mu(o) + N(0, exploration_noise^2), -1, 1)`` (normalised), mapped to the
    env bounds; then ``updates_per_step`` TD3 gradient steps on uniformly sampled minibatches.
Every ``eval_interval`` steps the deterministic actor is evaluated on fixed *validation* patients
(disjoint from training and test patients); ``best.pt`` keeps the checkpoint with the highest mean
validation return and ``last.pt`` the latest one. The global NumPy RNG (owned by the simulator) is
saved/restored around validation so evaluation does not perturb the training episode's noise stream.
"""

from __future__ import annotations

import json
import math
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncorl.agents.replay_buffer import ReplayBuffer
from oncorl.agents.td3 import TD3Agent, TD3Policy
from oncorl.config import ExperimentConfig, save_config
from oncorl.envs.ahn_chemo import env_settings, make_env, provenance
from oncorl.evaluation.rollout import evaluate_policy
from oncorl.seeding import (
    configure_torch,
    preserved_global_numpy_rng,
    set_global_seeds,
    train_episode_seed,
    validation_seeds,
)


@dataclass
class TrainResult:
    run_dir: Path
    best_val_return: float
    best_step: int
    final_val_return: float
    episodes: int
    wall_time_s: float


def _log_flush(msg: str) -> None:
    print(msg, flush=True)  # flush so progress is visible when stdout is redirected to a log file


def run_dir_for(cfg: ExperimentConfig, seed: int) -> Path:
    return Path(cfg.output_dir) / "td3" / f"seed_{seed}"


def train_td3(
    cfg: ExperimentConfig,
    seed: int,
    run_dir: str | Path | None = None,
    log_fn: Callable[[str], None] | None = _log_flush,
) -> TrainResult:
    """Train one TD3 agent with training seed ``seed``; write logs/checkpoints to ``run_dir``."""
    run_dir = Path(run_dir) if run_dir is not None else run_dir_for(cfg, seed)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = log_fn or (lambda _msg: None)

    set_global_seeds(seed)
    configure_torch(cfg.train.torch_threads, deterministic=True)
    env = make_env(cfg.env.env_id, cfg.env.max_t, cfg.env.env_kwargs)
    eval_env = make_env(cfg.env.env_id, cfg.env.max_t, cfg.env.env_kwargs)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    agent = TD3Agent(
        obs_dim, act_dim, env.action_space.low, env.action_space.high, cfg.td3, seed=seed, device=cfg.train.device
    )
    buffer = ReplayBuffer(obs_dim, act_dim, capacity=min(cfg.td3.buffer_size, cfg.train.total_steps), seed=seed + 3)
    val_seeds = validation_seeds(cfg.eval.validation_episodes, cfg.eval.validation_seed_base)
    val_policy = TD3Policy(agent)

    save_config(cfg, run_dir / "config.yaml")
    metadata: dict[str, Any] = {
        "train_seed": seed,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "env_settings": env_settings(env),
        "provenance": provenance(),
        "validation_seeds": val_seeds,
        "train_episode_seed_rule": "1_000_000 * (train_seed + 1) + episode_index",
    }

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    loss_acc: dict[str, list[float]] = {}
    best_val, best_step = -math.inf, 0
    t_start = time.time()

    episode_idx = 0
    obs, _ = env.reset(seed=train_episode_seed(seed, episode_idx))
    ep_return, ep_len, ep_dose = 0.0, 0, 0.0

    for step in range(1, cfg.train.total_steps + 1):
        if step <= cfg.train.start_steps:
            a_norm = agent.random_action()
        else:
            a_norm = agent.select_action(obs, explore=True)
        a_env = agent.to_env_action(a_norm)
        next_obs, reward, terminated, truncated, _info = env.step(a_env)
        # Only true terminations (death) stop bootstrapping; time-limit truncation does not.
        buffer.add(obs, a_norm, reward, next_obs, terminal=terminated)
        obs = next_obs
        ep_return += float(reward)
        ep_len += 1
        ep_dose += float(a_env[0])

        if step > cfg.train.start_steps and len(buffer) >= cfg.td3.batch_size:
            for _ in range(cfg.train.updates_per_step):
                for k, v in agent.update(buffer.sample(cfg.td3.batch_size)).items():
                    loss_acc.setdefault(k, []).append(v)

        if terminated or truncated:
            train_rows.append(
                {
                    "episode": episode_idx,
                    "episode_seed": train_episode_seed(seed, episode_idx),
                    "end_step": step,
                    "return": ep_return,
                    "length": ep_len,
                    "died": int(terminated),
                    "mean_dose": ep_dose / max(ep_len, 1),
                }
            )
            episode_idx += 1
            obs, _ = env.reset(seed=train_episode_seed(seed, episode_idx))
            ep_return, ep_len, ep_dose = 0.0, 0, 0.0

        if step % cfg.train.eval_interval == 0 or step == cfg.train.total_steps:
            with preserved_global_numpy_rng():
                records = evaluate_policy(eval_env, val_policy, val_seeds)
            returns = np.array([r.episode_return for r in records])
            row = {
                "step": step,
                "val_return_mean": float(returns.mean()),
                "val_return_std": float(returns.std(ddof=1)) if returns.size > 1 else 0.0,
                "val_died_frac": float(np.mean([r.terminated for r in records])),
                "val_mean_dose": float(np.mean([r.actions.mean() for r in records])),
                "episodes_completed": episode_idx,
                "updates": agent.total_updates,
                "wall_time_s": time.time() - t_start,
            }
            for k, vals in loss_acc.items():
                row[f"{k}_avg"] = float(np.mean(vals))
            loss_acc = {}
            eval_rows.append(row)
            extra = {"step": step, "val_return_mean": row["val_return_mean"], "train_seed": seed}
            agent.save(ckpt_dir / "last.pt", extra=extra)
            if row["val_return_mean"] > best_val:
                best_val, best_step = row["val_return_mean"], step
                agent.save(ckpt_dir / "best.pt", extra=extra)
            if cfg.train.checkpoint_interval and step % cfg.train.checkpoint_interval == 0:
                agent.save(ckpt_dir / f"step_{step}.pt", extra=extra)
            log(
                f"[seed {seed}] step {step:>7d}/{cfg.train.total_steps} | episodes {episode_idx:>4d} | "
                f"val return {row['val_return_mean']:9.2f} ± {row['val_return_std']:7.2f} | "
                f"val died {row['val_died_frac']:.2f} | best {best_val:9.2f} @ {best_step} | "
                f"{row['wall_time_s']:6.1f}s"
            )

    wall = time.time() - t_start
    pd.DataFrame(train_rows).to_csv(run_dir / "train_episodes.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(run_dir / "validation.csv", index=False)
    metadata.update(
        {
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_s": wall,
            "total_steps": cfg.train.total_steps,
            "episodes": episode_idx,
            "gradient_updates": agent.total_updates,
            "best_val_return": best_val,
            "best_step": best_step,
            "final_val_return": eval_rows[-1]["val_return_mean"],
        }
    )
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    env.close()
    eval_env.close()
    return TrainResult(run_dir, best_val, best_step, eval_rows[-1]["val_return_mean"], episode_idx, wall)
