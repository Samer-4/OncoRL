"""Episode rollouts that record the agent's observations and the full simulator state separately.

``EpisodeRecord.observations`` is exactly what the policy saw (``[T, I, B]`` with upstream noise,
clipping and missingness applied). ``EpisodeRecord.states`` is the full simulator state
``[N, T, I, B]`` taken from ``info["state"]`` -- privileged information kept for analysis and plots
only. The policy is called with ``obs`` alone (a copy), never with ``info``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from oncorl.envs.ahn_chemo import OBS_KEYS, STATE_KEYS, full_state_from_info, step_days
from oncorl.policies.base import Policy


@dataclass
class EpisodeRecord:
    policy_name: str
    env_id: str
    episode_seed: int
    step_days: float
    observations: np.ndarray  # (L+1, 3): o_0 .. o_L, agent observations [T, I, B]
    states: np.ndarray  # (L+1, 4): s_0 .. s_L, full simulator state [N, T, I, B] (analysis only)
    actions: np.ndarray  # (L, act_dim): environment-scale doses a_0 .. a_{L-1}
    rewards: np.ndarray  # (L,): r_0 .. r_{L-1} as returned by the upstream env
    terminated: bool  # upstream termination = death (N < 0.7 * N_0)
    truncated: bool  # time limit reached (t = max_t)

    obs_keys: tuple[str, ...] = OBS_KEYS
    state_keys: tuple[str, ...] = STATE_KEYS

    @property
    def length(self) -> int:
        return int(len(self.rewards))

    @property
    def episode_return(self) -> float:
        return float(np.sum(self.rewards))

    @property
    def times_days(self) -> np.ndarray:
        """Time stamps (days) of the L+1 recorded states/observations."""
        return np.arange(self.length + 1) * self.step_days


def run_episode(env: gym.Env, policy: Policy, episode_seed: int) -> EpisodeRecord:
    """Roll out ``policy`` for one episode on the patient defined by ``episode_seed``."""
    obs, info = env.reset(seed=int(episode_seed))
    policy.reset(seed=int(episode_seed))
    observations = [np.array(obs, dtype=np.float32, copy=True)]
    states = [full_state_from_info(info)]
    actions, rewards = [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.asarray(policy.act(np.array(obs, dtype=np.float32, copy=True)), dtype=np.float32)
        action = action.reshape(env.action_space.shape)
        if not env.action_space.contains(action):
            raise ValueError(f"policy {policy.name!r} produced an invalid action {action}")
        obs, reward, terminated, truncated, info = env.step(action)
        observations.append(np.array(obs, dtype=np.float32, copy=True))
        states.append(full_state_from_info(info))
        actions.append(action.copy())
        rewards.append(float(reward))
    return EpisodeRecord(
        policy_name=policy.name,
        env_id=env.spec.id if env.spec is not None else "unknown",
        episode_seed=int(episode_seed),
        step_days=step_days(env),
        observations=np.stack(observations),
        states=np.stack(states),
        actions=np.stack(actions),
        rewards=np.asarray(rewards, dtype=np.float64),
        terminated=bool(terminated),
        truncated=bool(truncated),
    )


def evaluate_policy(env: gym.Env, policy: Policy, seeds: Iterable[int]) -> list[EpisodeRecord]:
    """Run one episode per patient seed (the same seeds are used for every policy being compared)."""
    return [run_episode(env, policy, s) for s in seeds]
