"""Shared building blocks of the screening learners: squashed-Gaussian policies, value networks, helpers.

Squashed Gaussian (Haarnoja et al. 2018b, App. C): u ~ N(μ, σ²), a = tanh(u),
log π(a) = Σ [log N(u_i; μ_i, σ_i²) − log(1 − tanh² u_i)], with log(1 − tanh² u) = 2(log 2 − u − softplus(−2u)).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oncorl.agents.networks import mlp

LOG2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
DAYS_PER_WEEK = 7.0


def tanh_log_det(u: torch.Tensor) -> torch.Tensor:
    """log(1 − tanh(u)²), numerically stable."""
    return 2.0 * (LOG2 - u - F.softplus(-2.0 * u))


def gaussian_log_prob(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Elementwise log N(u; μ, σ²)."""
    return -0.5 * ((u - mu) / log_std.exp()).pow(2) - log_std - HALF_LOG_2PI


def squashed_log_prob(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """log π(tanh u) for a squashed Gaussian, summed over the last dimension, shape (N, 1)."""
    if u.shape != mu.shape or log_std.shape != mu.shape:
        raise ValueError(f"shape mismatch u {tuple(u.shape)}, mu {tuple(mu.shape)}, log_std {tuple(log_std.shape)}")
    return (gaussian_log_prob(u, mu, log_std) - tanh_log_det(u)).sum(-1, keepdim=True)


@contextmanager
def no_param_grad(*modules: nn.Module | None):
    params = [p for m in modules if m is not None for p in m.parameters()]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in zip(params, flags):
            p.requires_grad_(f)


def grad_norm(params) -> float:
    g = [p.grad.detach().flatten() for p in params if p.grad is not None]
    return float(torch.cat(g).norm()) if g else 0.0


def n_params(module: nn.Module | None) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


class GaussianHead(nn.Module):
    """State-dependent squashed-Gaussian policy (SAC): observation slice (+ conditioning) -> (μ, log σ)."""

    def __init__(self, obs_index: np.ndarray, cond_dim: int, hidden: tuple[int, ...], log_std_min: float,
                 log_std_max: float):
        super().__init__()
        self.register_buffer("index", torch.as_tensor(obs_index, dtype=torch.long))
        self.cond_dim = int(cond_dim)
        self.net = mlp(len(obs_index) + self.cond_dim, 2, hidden)
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)

    def forward(self, obs: torch.Tensor, cond: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs.index_select(-1, self.index)
        if self.cond_dim:
            x = torch.cat([x, cond], dim=-1)
        out = self.net(x)
        mu, log_std = out[:, :1], out[:, 1:2]
        return mu, log_std.clamp(self.log_std_min, self.log_std_max)


class MeanActor(nn.Module):
    """PPO policy: state-dependent mean, state-independent log σ (Schulman et al. 2017)."""

    def __init__(self, obs_index: np.ndarray, cond_dim: int, hidden: tuple[int, ...], log_std_init: float):
        super().__init__()
        self.register_buffer("index", torch.as_tensor(obs_index, dtype=torch.long))
        self.cond_dim = int(cond_dim)
        self.net = mlp(len(obs_index) + self.cond_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((1,), float(log_std_init)))

    def forward(self, obs: torch.Tensor, cond: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs.index_select(-1, self.index)
        if self.cond_dim:
            x = torch.cat([x, cond], dim=-1)
        mu = self.net(x)
        return mu, self.log_std.expand_as(mu)


def ema(old: float | None, new: float, rate: float) -> float:
    return new if old is None else (1 - rate) * old + rate * new


def standardise(x: torch.Tensor) -> torch.Tensor:
    s = x.std()
    return (x - x.mean()) / (s + 1e-8) if x.numel() > 1 else x - x.mean()


def gae(x: torch.Tensor, v: torch.Tensor, v_next: torch.Tensor, discount: torch.Tensor, done: torch.Tensor,
        lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation (Schulman et al. 2016) over transitions stored in time order, episodes
    separated by ``done``, with a per-transition discount (γ^{Δt/21}). No bootstrap after ``done``.
    Returns (advantages, value targets = advantages + v). All inputs shape (N,)."""
    adv = torch.zeros_like(x)
    last = torch.zeros(())
    for t in range(len(x) - 1, -1, -1):
        nonterminal = 1.0 - done[t]
        delta = x[t] + discount[t] * nonterminal * v_next[t] - v[t]
        last = delta + discount[t] * lam * nonterminal * last
        adv[t] = last
    return adv, adv + v
