"""Twin Delayed Deep Deterministic Policy Gradient (TD3).

Reference: S. Fujimoto, H. van Hoof, D. Meger (2018). "Addressing Function Approximation Error in
Actor-Critic Methods." ICML 2018 (arXiv:1802.09477). The structure follows the authors' reference
implementation (https://github.com/sfujim/TD3), with actions normalised to [-1, 1] and mapped to the
environment's bounds by :class:`~oncorl.agents.action_scaling.ActionScaler`.

One call to :meth:`TD3Agent.update` performs, on a minibatch ``(o, a, r, o', d)``:

1. target policy smoothing  ``a' = clip(mu_phi'(o') + clip(eps, -c, c), -1, 1)``,  ``eps ~ N(0, sigma^2)``
2. clipped double-Q target  ``y = r + gamma * (1 - d) * min_i Q_theta'_i(o', a')``
3. regression of *each* critic independently:  ``L(theta_i) = mean((Q_theta_i(o, a) - y)^2)``
4. every ``policy_delay`` calls (delayed policy update):
   actor step on ``-mean(Q_theta_1(o, mu_phi(o)))`` and Polyak averaging of all three target networks,
   ``theta' <- tau * theta + (1 - tau) * theta'``.

``d`` is 1 only when the episode *terminated* (patient death); time-limit truncation bootstraps.
See docs/td3_explained.md for the derivation and how this interacts with AhnChemoEnv.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oncorl.agents.action_scaling import ActionScaler
from oncorl.agents.networks import Actor, Critic
from oncorl.agents.replay_buffer import Batch
from oncorl.config import TD3Config
from oncorl.policies.base import Policy

CHECKPOINT_FORMAT_VERSION = 1


@contextmanager
def _frozen(module: nn.Module) -> Iterator[None]:
    """Temporarily disable gradients for ``module`` (used for the critic during the actor step)."""
    flags = [p.requires_grad for p in module.parameters()]
    for p in module.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(module.parameters(), flags):
            p.requires_grad_(flag)


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak averaging ``target <- tau * source + (1 - tau) * target`` (in place)."""
    for t_param, s_param in zip(target.parameters(), source.parameters()):
        t_param.lerp_(s_param, tau)


class TD3Agent:
    """TD3 learner: actor, two independent critics, their target copies and optimisers."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low,
        action_high,
        config: TD3Config | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.config = config or TD3Config()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.scaler = ActionScaler(action_low, action_high)
        if self.scaler.shape != (self.act_dim,):
            raise ValueError(f"action bounds shape {self.scaler.shape} != ({self.act_dim},)")
        cfg = self.config

        # Network initialisation is seeded without touching the global torch RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.actor = Actor(self.obs_dim, self.act_dim, cfg.hidden_sizes).to(self.device)
            self.critic1 = Critic(self.obs_dim, self.act_dim, cfg.hidden_sizes).to(self.device)
            self.critic2 = Critic(self.obs_dim, self.act_dim, cfg.hidden_sizes).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)
        for target in (self.actor_target, self.critic1_target, self.critic2_target):
            target.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=cfg.critic_lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=cfg.critic_lr)

        # Private random streams: target-policy smoothing (torch) and behaviour/warm-up noise (numpy).
        self.noise_gen = torch.Generator(device=self.device)
        self.noise_gen.manual_seed(self.seed + 1)
        self.np_rng = np.random.default_rng(self.seed + 2)

        self.total_updates = 0  # critic updates performed
        self.actor_updates = 0  # delayed actor/target updates performed

    # ------------------------------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def select_action(self, obs: np.ndarray, explore: bool = False) -> np.ndarray:
        """Normalised action in [-1, 1]; with ``explore`` adds N(0, exploration_noise^2) then clips."""
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1), device=self.device)
        action = self.actor(o).cpu().numpy()[0]
        if explore and self.config.exploration_noise > 0:
            action = action + self.np_rng.normal(0.0, self.config.exploration_noise, size=action.shape)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def random_action(self) -> np.ndarray:
        """Uniform normalised action for the warm-up phase (uniform over the env Box after scaling)."""
        return self.np_rng.uniform(-1.0, 1.0, size=self.act_dim).astype(np.float32)

    def to_env_action(self, a_norm: np.ndarray) -> np.ndarray:
        return self.scaler.to_env(a_norm)

    # ------------------------------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------------------------------
    def compute_target(self, rewards: torch.Tensor, next_obs: torch.Tensor, terminals: torch.Tensor) -> torch.Tensor:
        """Clipped double-Q TD target with target policy smoothing (no gradient)."""
        cfg = self.config
        with torch.no_grad():
            next_actions = self.actor_target(next_obs)
            noise = torch.randn(next_actions.shape, generator=self.noise_gen, device=self.device) * cfg.policy_noise
            noise = noise.clamp(-cfg.noise_clip, cfg.noise_clip)
            next_actions = (next_actions + noise).clamp(-1.0, 1.0)
            target_q = torch.min(
                self.critic1_target(next_obs, next_actions),
                self.critic2_target(next_obs, next_actions),
            )
            return rewards + cfg.gamma * (1.0 - terminals) * target_q

    def update(self, batch: Batch) -> dict[str, float]:
        """One TD3 gradient step on a minibatch. Returns scalar diagnostics."""
        cfg = self.config
        obs = torch.as_tensor(batch.obs, device=self.device)
        actions = torch.as_tensor(batch.actions, device=self.device)
        rewards = torch.as_tensor(batch.rewards, device=self.device)
        next_obs = torch.as_tensor(batch.next_obs, device=self.device)
        terminals = torch.as_tensor(batch.terminals, device=self.device)

        y = self.compute_target(rewards, next_obs, terminals)

        # Each critic regresses independently onto the shared target y.
        q1 = self.critic1(obs, actions)
        critic1_loss = F.mse_loss(q1, y)
        self.critic1_opt.zero_grad(set_to_none=True)
        critic1_loss.backward()
        self.critic1_opt.step()

        q2 = self.critic2(obs, actions)
        critic2_loss = F.mse_loss(q2, y)
        self.critic2_opt.zero_grad(set_to_none=True)
        critic2_loss.backward()
        self.critic2_opt.step()

        self.total_updates += 1
        info = {
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": float(critic2_loss.item()),
            "q1_mean": float(q1.mean().item()),
            "q2_mean": float(q2.mean().item()),
            "target_mean": float(y.mean().item()),
        }

        # Delayed policy update + target network update.
        if self.total_updates % cfg.policy_delay == 0:
            with _frozen(self.critic1):
                actor_loss = -self.critic1(obs, self.actor(obs)).mean()
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_opt.step()
            soft_update(self.actor_target, self.actor, cfg.tau)
            soft_update(self.critic1_target, self.critic1, cfg.tau)
            soft_update(self.critic2_target, self.critic2, cfg.tau)
            self.actor_updates += 1
            info["actor_loss"] = float(actor_loss.item())
        return info

    # ------------------------------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        config = dataclasses.asdict(self.config)
        config["hidden_sizes"] = list(self.config.hidden_sizes)
        return {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "action_low": self.scaler.low.tolist(),
            "action_high": self.scaler.high.tolist(),
            "seed": self.seed,
            "config": config,
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic1_opt": self.critic1_opt.state_dict(),
            "critic2_opt": self.critic2_opt.state_dict(),
            "total_updates": self.total_updates,
            "actor_updates": self.actor_updates,
            "noise_gen_state": self.noise_gen.get_state(),
            "np_rng_state": self.np_rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"unsupported checkpoint format {state.get('format_version')}")
        for name in ("actor", "critic1", "critic2", "actor_target", "critic1_target", "critic2_target"):
            getattr(self, name).load_state_dict(state[name])
        for name in ("actor_opt", "critic1_opt", "critic2_opt"):
            getattr(self, name).load_state_dict(state[name])
        self.total_updates = int(state["total_updates"])
        self.actor_updates = int(state["actor_updates"])
        self.noise_gen.set_state(state["noise_gen_state"].cpu())
        self.np_rng.bit_generator.state = state["np_rng_state"]

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Write a self-contained checkpoint (networks, optimisers, RNG states, config) atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["extra"] = extra or {}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> TD3Agent:
        """Rebuild an agent from :meth:`save` output (safe ``weights_only`` unpickling)."""
        with warnings.catch_warnings():
            # torch 2.1's weights_only loader uses TypedStorage internally and warns about it; harmless.
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated", category=UserWarning)
            payload = torch.load(Path(path), map_location=device, weights_only=True)
        agent = cls(
            obs_dim=payload["obs_dim"],
            act_dim=payload["act_dim"],
            action_low=payload["action_low"],
            action_high=payload["action_high"],
            config=TD3Config(**payload["config"]),
            seed=payload["seed"],
            device=device,
        )
        agent.load_state_dict(payload)
        agent.checkpoint_extra = payload.get("extra", {})
        return agent


class TD3Policy(Policy):
    """Deterministic (noise-free) TD3 actor exposed through the common :class:`Policy` interface."""

    def __init__(self, agent: TD3Agent, name: str = "td3"):
        self.agent = agent
        self.name = name

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.agent.to_env_action(self.agent.select_action(obs, explore=False))
