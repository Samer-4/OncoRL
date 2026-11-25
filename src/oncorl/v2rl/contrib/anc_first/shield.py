"""Predictive ANC shield (arm C): a monotone, ensemble Poisson model of severe-neutropenia days in the next interval.

For observation o (the 27 measured features) and an administered dose d (mg/m²), member k predicts

    mu_k(o, d) = exp(alpha_k(o) + softplus(beta_k(o)) * d / 100)     [expected days with ANC < 0.5 in the interval]

which is non-decreasing in d by construction, so the predicted feasible doses form an interval [0, c(o)]. The
conservative risk is mu+ = mean_k mu_k + z * sd_k mu_k. Each member is fitted on its own bootstrap resample of the
arm's replay (observation, administered dose, realised severe days), with the Poisson deviance. Inputs are
standardised with the training data's mean and sd, which are stored with the weights. Nothing here reads hidden
simulator state: the label (true severe days) is a training target only.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oncorl.agents.networks import mlp

LOG_MU_MAX = 4.0  # exp(4) ~ 55 days > the 21-day interval; guards against overflow only


class ShieldEnsemble(nn.Module):
    def __init__(self, obs_dim: int, members: int, hidden: tuple[int, ...], seed: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 303)
            self.nets = nn.ModuleList([mlp(obs_dim, 2, hidden) for _ in range(int(members))])
        self.register_buffer("x_mean", torch.zeros(obs_dim))
        self.register_buffer("x_sd", torch.ones(obs_dim))
        self.register_buffer("fitted", torch.zeros(()))
        self.register_buffer("n_fits", torch.zeros(()))

    @property
    def is_fitted(self) -> bool:
        return bool(self.fitted.item() > 0)

    def mu_grid(self, obs: torch.Tensor, grid_mg: torch.Tensor) -> torch.Tensor:
        """(K, N, G) expected severe days at every grid dose."""
        x = (obs - self.x_mean) / self.x_sd
        out = torch.stack([net(x) for net in self.nets])
        alpha, beta = out[..., 0], F.softplus(out[..., 1])
        return torch.exp((alpha.unsqueeze(-1) + beta.unsqueeze(-1) * (grid_mg / 100.0).view(1, 1, -1))
                         .clamp(max=LOG_MU_MAX))

    def mu_at(self, obs: torch.Tensor, dose_mg: torch.Tensor) -> torch.Tensor:
        """(K, N) expected severe days at one dose per row."""
        x = (obs - self.x_mean) / self.x_sd
        out = torch.stack([net(x) for net in self.nets])
        alpha, beta = out[..., 0], F.softplus(out[..., 1])
        return torch.exp((alpha + beta * (dose_mg / 100.0).view(1, -1)).clamp(max=LOG_MU_MAX))

    @staticmethod
    def upper(mu: torch.Tensor, z: float) -> torch.Tensor:
        """Conservative risk over the member axis (axis 0): mean + z * sd (sd = 0 for one member)."""
        if mu.shape[0] == 1:
            return mu[0]
        return mu.mean(0) + z * mu.std(0, unbiased=True)

    def ceiling(self, obs: torch.Tensor, allowance_days: torch.Tensor, grid_mg: torch.Tensor, z: float) -> torch.Tensor:
        """Largest grid dose whose conservative risk, and that of every smaller grid dose, is within the allowance.
        0 when even the smallest grid dose is predicted infeasible. Returns (N,) mg/m²."""
        risk = self.upper(self.mu_grid(obs, grid_mg), z)  # (N, G)
        ok = (risk <= allowance_days.view(-1, 1)).to(torch.int64)
        n_ok = torch.cumprod(ok, dim=1).sum(dim=1)  # length of the feasible prefix
        idx = (n_ok - 1).clamp(min=0)
        return torch.where(n_ok > 0, grid_mg[idx], torch.zeros_like(grid_mg[idx]))

    def fit(self, obs: np.ndarray, dose_mg: np.ndarray, severe_days: np.ndarray, steps: int, batch: int, lr: float,
            gen: torch.Generator) -> dict[str, float]:
        """Fit every member on its own bootstrap resample (warm start from the current weights)."""
        X = torch.as_tensor(np.asarray(obs, np.float32))
        d = torch.as_tensor(np.asarray(dose_mg, np.float32))
        y = torch.as_tensor(np.asarray(severe_days, np.float32))
        n = X.shape[0]
        if n < 2:
            raise ValueError("the shield needs at least two transitions to fit")
        self.x_mean.copy_(X.mean(0))
        self.x_sd.copy_(X.std(0).clamp(min=1e-3))
        losses = []
        for net in self.nets:
            boot = torch.randint(0, n, (n,), generator=gen)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            for _ in range(int(steps)):
                idx = boot[torch.randint(0, n, (min(batch, n),), generator=gen)]
                xb = (X[idx] - self.x_mean) / self.x_sd
                out = net(xb)
                log_mu = (out[:, 0] + F.softplus(out[:, 1]) * d[idx] / 100.0).clamp(max=LOG_MU_MAX)
                loss = F.poisson_nll_loss(log_mu, y[idx], log_input=True, full=False)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite shield loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            losses.append(float(loss))
        self.fitted.fill_(1.0)
        self.n_fits += 1
        with torch.no_grad():
            mu = self.upper(self.mu_at(X, d), 0.0)
            mae = float((mu - y).abs().mean())
        return {"shield_fit_loss": float(np.mean(losses)), "shield_fit_mae_days": mae, "shield_fit_n": float(n)}
