"""Lexicographic MATD3 and the single-agent decomposed control (``docs/lexmarl_specification.md`` §6).

Both arms decide two quantities per visit:

* a ceiling c = 50(a_c + 1) mg/m² (the toxicity decision), a_c = tanh(z_c);
* a fraction f = (a_f + 1)/2 of the ceiling (the oncology decision), a_f = tanh(z_f);

and the executed request is d = f·c (a_exec = ½(a_f + 1)(a_c + 1) − 1), followed by the environment's mandatory
protocol. ``lmatd3`` has two specialist actors with distinct parameters, observations and optimisers:

* toxicity specialist X: z_c = π_X(o_X), o_X = shared + toxicity features; owns Q_C1, Q_C2 (cost, max-of-twins target)
  and P̂ (past severe weeks); objective L_X = mean[(2g − 1)·a_c] with g = 1[P̂(o) + max_i Q_Ci(o, a_c) > B];
* oncology specialist O: z_f = π_O(o_O, c/100), o_O = shared + oncology features; owns Q_T1, Q_T2 (tumour reward,
  clipped double-Q target); objective L_O = −mean Q_T1(o, a_exec) with a_c detached.

``sdc`` is one network on the full observation with two linear heads (z_c, z_f), the same objectives and one
optimiser: L = L_X + L_O / ŝ_O, ŝ_O an EMA of mean |∂L_O,i/∂a_f|.

Critics are centralised (full observation, executed request only). Both actors carry a pre-activation bound
(penalty w·mean(relu(|z| − b)²)). Exploration and target smoothing are split between the components (σ/√2 each).
"""

from __future__ import annotations

import ast
import copy
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oncorl.agents.networks import mlp
from oncorl.agents.td3 import soft_update
from oncorl.v2rl.env import obs_layout
from oncorl.v2rl.learners import _Actor, _ConditionalActor, _Critic

from .config import LexMarlConfig

CHECKPOINT_FORMAT = "oncorl.v2rl.contrib.lexmarl/1"
DAYS_PER_WEEK = 7.0


@contextmanager
def _no_param_grad(*modules: nn.Module | None):
    params = [p for m in modules if m is not None for p in m.parameters()]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in zip(params, flags):
            p.requires_grad_(f)


def _grad_norm(params) -> float:
    g = [p.grad.detach().flatten() for p in params if p.grad is not None]
    return float(torch.cat(g).norm()) if g else 0.0


class TwoHeadActor(nn.Module):
    """Single-agent actor: full observation -> (z_c, z_f) pre-activations (shared trunk, two linear heads)."""

    def __init__(self, obs_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = mlp(obs_dim, 2, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def n_params(module: nn.Module | None) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


class LexMatd3Learner:
    n_actions = 2

    def __init__(self, cfg: LexMarlConfig, seed: int, max_dose: float = 100.0, horizon_days: float = 168.0,
                 cycle_days: float = 21.0, device: str = "cpu"):
        if cfg.arm not in ("lmatd3", "sdc"):
            raise ValueError("LexMatd3Learner implements arms 'lmatd3' and 'sdc'")
        self.cfg, self.arm, self.seed = cfg, cfg.arm, int(seed)
        self.max_dose, self.horizon_days, self.cycle_days = float(max_dose), float(horizon_days), float(cycle_days)
        self.device = torch.device(device)
        self.layout = obs_layout("base")
        self.obs_dim = self.layout.dim
        self.budget_w = cfg.budget_days / DAYS_PER_WEEK
        split = math.sqrt(2.0) if cfg.noise_split else 1.0
        self.sigma_explore = cfg.exploration_noise / split
        self.sigma_target = cfg.policy_noise / split
        self.clip_target = cfg.noise_clip / split
        h = cfg.hidden_sizes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            if self.arm == "lmatd3":
                self.actor_x = _Actor(self.layout.toxicity_index, h)
                self.actor_o = _ConditionalActor(self.layout.oncology_index, 1, h)
                self.actor = None
            else:
                self.actor_x = self.actor_o = None
                self.actor = TwoHeadActor(self.obs_dim, cfg.sdc_hidden)
            self.qt1 = _Critic(self.obs_dim + 1, h)
            self.qt2 = _Critic(self.obs_dim + 1, h)
            self.qc1 = _Critic(self.obs_dim + 1, h)
            self.qc2 = _Critic(self.obs_dim + 1, h)
            self.phat = mlp(self.obs_dim, 1, cfg.phat_hidden)
        def cp(m):
            return None if m is None else copy.deepcopy(m).requires_grad_(False)

        self.actor_x_t, self.actor_o_t, self.actor_t = cp(self.actor_x), cp(self.actor_o), cp(self.actor)
        self.qt1_t, self.qt2_t, self.qc1_t, self.qc2_t = cp(self.qt1), cp(self.qt2), cp(self.qc1), cp(self.qc2)
        def opt(m, lr):
            return None if m is None else torch.optim.Adam(m.parameters(), lr=lr)

        self.actor_x_opt, self.actor_o_opt = opt(self.actor_x, cfg.actor_lr), opt(self.actor_o, cfg.actor_lr)
        self.actor_opt = opt(self.actor, cfg.actor_lr)
        self.qt1_opt, self.qt2_opt = opt(self.qt1, cfg.critic_lr), opt(self.qt2, cfg.critic_lr)
        self.qc1_opt, self.qc2_opt = opt(self.qc1, cfg.critic_lr), opt(self.qc2, cfg.critic_lr)
        self.phat_opt = opt(self.phat, cfg.phat_lr)
        self.torch_gen = torch.Generator().manual_seed(self.seed + 101)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(17,)))
        self.phat_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(23,)))
        self.scale_o: float | None = None
        self.updates = 0
        self.actor_updates = 0
        self.grid = torch.arange(5.0, self.max_dose + 1e-9, cfg.grid_step)

    # ------------------------------------------------------------------------------------------ bookkeeping
    _MODULES = ("actor_x", "actor_o", "actor", "qt1", "qt2", "qc1", "qc2", "phat", "actor_x_t", "actor_o_t",
                "actor_t", "qt1_t", "qt2_t", "qc1_t", "qc2_t")
    _OPTS = ("actor_x_opt", "actor_o_opt", "actor_opt", "qt1_opt", "qt2_opt", "qc1_opt", "qc2_opt", "phat_opt")

    def _present(self, names) -> list[str]:
        return [n for n in names if getattr(self, n) is not None]

    def parameters_finite(self) -> bool:
        return all(torch.isfinite(p).all() for n in self._present(self._MODULES) for p in getattr(self, n).parameters())

    def actor_parameter_counts(self) -> dict[str, int]:
        return {"actor_x": n_params(self.actor_x), "actor_o": n_params(self.actor_o), "actor": n_params(self.actor)}

    # ------------------------------------------------------------------------------------------ decision pieces
    def _t(self, obs) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, np.float32).reshape(-1, self.obs_dim), device=self.device)

    def pre_c(self, o: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Ceiling pre-activation z_c (N, 1). lmatd3: toxicity actor on o_X only."""
        if self.arm == "lmatd3":
            a = self.actor_x_t if target else self.actor_x
            return a.net(o.index_select(-1, a.index))
        return (self.actor_t if target else self.actor).net(o)[:, :1]

    def pre_f(self, o: torch.Tensor, ceil_frac: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Fraction pre-activation z_f (N, 1). lmatd3: oncology actor on o_O and c/100; sdc: second head."""
        if self.arm == "lmatd3":
            a = self.actor_o_t if target else self.actor_o
            return a.net(torch.cat([o.index_select(-1, a.index), ceil_frac], dim=-1))
        return (self.actor_t if target else self.actor).net(o)[:, 1:2]

    @staticmethod
    def a_exec_of(a_c: torch.Tensor, a_f: torch.Tensor) -> torch.Tensor:
        """Normalised executed request for normalised ceiling a_c and fraction a_f: ½(a_f + 1)(a_c + 1) − 1."""
        return 0.5 * (a_f + 1.0) * (a_c + 1.0) - 1.0

    def phat_weeks(self, o: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.phat(o)).squeeze(-1)

    def d_hat(self, o: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Predicted final patient DSN in weeks, P̂(o) + max_i Q_Ci(o, a). (N,)"""
        x = torch.cat([o, a], dim=-1)
        return self.phat_weeks(o) + torch.max(self.qc1(x), self.qc2(x)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool, ceiling_override: float | None = None) -> np.ndarray:
        """(a_c, a_f). With exploration the oncology actor observes the toxicity actor's actual (noisy) ceiling.
        ``ceiling_override`` (mg/m², analysis only) replaces the toxicity decision."""
        o = self._t(obs)
        eps = self.np_rng.normal(0.0, self.sigma_explore, size=2) if explore else np.zeros(2)
        if ceiling_override is None:
            a_c = float(np.clip(float(torch.tanh(self.pre_c(o))[0, 0]) + eps[0], -1.0, 1.0))
        else:
            a_c = float(np.clip(2.0 * ceiling_override / self.max_dose - 1.0, -1.0, 1.0))
        cf = torch.full((1, 1), 0.5 * (a_c + 1.0))
        a_f = float(np.clip(float(torch.tanh(self.pre_f(o, cf))[0, 0]) + eps[1], -1.0, 1.0))
        return np.array([a_c, a_f], dtype=np.float32)

    def random_action(self) -> np.ndarray:
        """Warm-up: ceiling at the maximum (no learned decision) and a uniform fraction from the same RNG call as
        TD3/LX, so the executed request 50(u + 1) has the TD3/LX warm-up distribution."""
        u = self.np_rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        return np.array([1.0, float(u[0])], dtype=np.float32)

    def ceiling_mg(self, action: np.ndarray) -> float:
        return float(0.5 * self.max_dose * (float(action[0]) + 1.0))

    def fraction(self, action: np.ndarray) -> float:
        return float(0.5 * (float(action[1]) + 1.0))

    def request_mg(self, action: np.ndarray) -> float:
        return float(np.clip(self.fraction(action) * self.ceiling_mg(action), 0.0, self.max_dose))

    @torch.no_grad()
    def decision_diagnostics(self, obs: np.ndarray, action: np.ndarray) -> dict[str, float]:
        """Analysis-only quantities at one decision (never fed back into acting)."""
        o = self._t(obs)
        a_c = torch.tensor([[float(action[0])]])
        req = self.request_mg(action)
        a_x = torch.tensor([[2.0 * req / self.max_dose - 1.0]])
        dh_c, dh_x = float(self.d_hat(o, a_c)[0]), float(self.d_hat(o, a_x)[0])
        xx = torch.cat([o, a_x], -1)
        grid_a = (2.0 * self.grid / self.max_dose - 1.0).view(-1, 1)
        dh_g = self.d_hat(o.expand(len(self.grid), -1), grid_a).numpy()
        feas = dh_g <= self.budget_w
        if feas.all():
            dc = float(self.grid[-1])
        else:
            k = int(np.argmin(feas))  # first infeasible grid point
            dc = float(self.grid[k - 1]) if k > 0 else 0.0
        anyf = float(self.grid[np.flatnonzero(feas)[-1]]) if feas.any() else 0.0
        return {"mx_phat_days": float(DAYS_PER_WEEK * self.phat_weeks(o)[0]),
                "mx_pred_dsn_ceiling": DAYS_PER_WEEK * dh_c, "mx_pred_dsn_exec": DAYS_PER_WEEK * dh_x,
                "mx_ceiling_infeasible": float(dh_c > self.budget_w), "mx_exec_infeasible": float(dh_x > self.budget_w),
                "mx_qt": float(self.qt1(xx)), "mx_qc": float(self.qc1(xx)),
                "mx_grid_ceiling_dc": dc, "mx_grid_ceiling_any": anyf}

    @torch.no_grad()
    def grid_ceiling_mg(self, obs: np.ndarray) -> float:
        """X's own critic boundary: the largest grid dose with every lower grid dose feasible (0 if 5 mg/m² is not)."""
        return self.decision_diagnostics(obs, np.array([1.0, 1.0], np.float32))["mx_grid_ceiling_dc"]

    # ------------------------------------------------------------------------------------------ learning
    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        c = self.cfg
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        cont = T["discount"] * (1.0 - T["done"])
        with torch.no_grad():
            o2 = T["next_obs"]
            eps = (torch.randn((o2.shape[0], 2), generator=self.torch_gen) * self.sigma_target).clamp(
                -self.clip_target, self.clip_target)
            a_c2 = (torch.tanh(self.pre_c(o2, target=True)) + eps[:, :1]).clamp(-1.0, 1.0)
            a_f2 = (torch.tanh(self.pre_f(o2, 0.5 * (a_c2 + 1.0), target=True)) + eps[:, 1:]).clamp(-1.0, 1.0)
            xn = torch.cat([o2, self.a_exec_of(a_c2, a_f2)], dim=-1)
            y_t = T["tumour"] + cont * torch.min(self.qt1_t(xn), self.qt2_t(xn))
            y_c = T["cost"] + cont * torch.max(self.qc1_t(xn), self.qc2_t(xn))
        x = torch.cat([T["obs"], T["a_exec"]], dim=-1)
        info: dict[str, float] = {}
        for tag, c1, o1, c2, o2_, y in (("t", self.qt1, self.qt1_opt, self.qt2, self.qt2_opt, y_t),
                                        ("c", self.qc1, self.qc1_opt, self.qc2, self.qc2_opt, y_c)):
            qs = []
            for i, (crit, opt) in enumerate(((c1, o1), (c2, o2_)), 1):
                q = crit(x)
                loss = F.mse_loss(q, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite critic {tag}{i} loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                info[f"q{tag}{i}_grad_norm"] = float(nn.utils.clip_grad_norm_(crit.parameters(), c.grad_clip))
                opt.step()
                info[f"q{tag}{i}_loss"] = float(loss)
                qs.append(q.detach())
            info[f"q{tag}_mean"] = float(qs[0].mean())
            info[f"q{tag}_target_mean"] = float(y.mean())
            info[f"q{tag}_td_abs"] = float((qs[0] - y).abs().mean())
            info[f"q{tag}_twin_gap"] = float((qs[0] - qs[1]).abs().mean())
        p = self.phat_weeks(T["obs"])
        p_loss = F.mse_loss(p, T["past"].squeeze(-1))
        self.phat_opt.zero_grad(set_to_none=True)
        p_loss.backward()
        self.phat_opt.step()
        info["phat_mae_days"] = float(DAYS_PER_WEEK * (p.detach() - T["past"].squeeze(-1)).abs().mean())
        info["tumour_mean"] = float(T["tumour"].mean())
        info["cost_mean"] = float(T["cost"].mean())
        self.updates += 1
        if self.updates % c.policy_delay == 0:
            info.update(self._actor_step(T["obs"]))
            pairs = ((self.actor_x, self.actor_x_t), (self.actor_o, self.actor_o_t), (self.actor, self.actor_t),
                     (self.qt1, self.qt1_t), (self.qt2, self.qt2_t), (self.qc1, self.qc1_t), (self.qc2, self.qc2_t))
            for net, tgt in pairs:
                if net is not None:
                    soft_update(tgt, net, c.tau)
            self.actor_updates += 1
        return info

    def actor_losses(self, obs: torch.Tensor) -> dict[str, Any]:
        """The two specialist objectives on a batch (graph kept for backward). Exposed for the gradient tests."""
        b, w = self.cfg.preact_bound, self.cfg.preact_weight
        z_c = self.pre_c(obs)
        a_c = torch.tanh(z_c)
        with torch.no_grad():
            dh = self.d_hat(obs, a_c)
            gate = (dh > self.budget_w).float().unsqueeze(-1)
        l_x = ((2.0 * gate - 1.0) * a_c).mean()
        a_c_det = a_c.detach()
        z_f = self.pre_f(obs, 0.5 * (a_c_det + 1.0))
        a_f = torch.tanh(z_f)
        a_exec = self.a_exec_of(a_c_det, a_f)
        l_o = -self.qt1(torch.cat([obs, a_exec], dim=-1)).mean()
        pen_x = F.relu(z_c.abs() - b).pow(2).mean() if b > 0 else torch.zeros(())
        pen_o = F.relu(z_f.abs() - b).pow(2).mean() if b > 0 else torch.zeros(())
        return {"l_x": l_x, "l_o": l_o, "pen_x": w * pen_x, "pen_o": w * pen_o, "z_c": z_c, "z_f": z_f, "a_c": a_c,
                "a_f": a_f, "a_exec": a_exec, "gate": gate, "d_hat": dh}

    def _actor_step(self, obs: torch.Tensor) -> dict[str, float]:
        c = self.cfg
        info: dict[str, float] = {}
        with _no_param_grad(self.qt1, self.qt2, self.qc1, self.qc2, self.phat):
            L = self.actor_losses(obs)
            leaf = L["a_exec"].detach().requires_grad_(True)
            g_t = torch.autograd.grad(self.qt1(torch.cat([obs, leaf], -1)).sum(), leaf)[0]
            leaf_c = L["a_c"].detach().requires_grad_(True)
            g_c = torch.autograd.grad(self.qc1(torch.cat([obs, leaf_c], -1)).sum(), leaf_c)[0]
            info["dq_da_t"] = float(g_t.abs().mean())
            info["dq_da_c_at_ceiling"] = float(g_c.mean())
            if self.arm == "lmatd3":
                loss_x = L["l_x"] + L["pen_x"]
                loss_o = L["l_o"] + L["pen_o"]
                if not (torch.isfinite(loss_x) and torch.isfinite(loss_o)):
                    raise FloatingPointError("non-finite actor loss")
                self.actor_x_opt.zero_grad(set_to_none=True)
                loss_x.backward()
                info["x_grad_norm"] = _grad_norm(self.actor_x.parameters())
                nn.utils.clip_grad_norm_(self.actor_x.parameters(), c.grad_clip)
                self.actor_x_opt.step()
                self.actor_o_opt.zero_grad(set_to_none=True)
                loss_o.backward()
                info["o_grad_norm"] = _grad_norm(self.actor_o.parameters())
                nn.utils.clip_grad_norm_(self.actor_o.parameters(), c.grad_clip)
                self.actor_o_opt.step()
                info["x_loss"], info["o_loss"] = float(L["l_x"]), float(L["l_o"])
            else:
                m = float((g_t * (L["a_c"].detach() + 1.0)).abs().mean())
                r = c.scale_rate
                self.scale_o = m if self.scale_o is None else (1 - r) * self.scale_o + r * m
                loss = L["l_x"] + L["l_o"] / (self.scale_o + 1e-8) + L["pen_x"] + L["pen_o"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite actor loss")
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                head = self.actor.net[-1].weight.grad  # rows: 0 = ceiling head, 1 = fraction head
                info["x_grad_norm"] = float(head[0].norm())
                info["o_grad_norm"] = float(head[1].norm())
                info["actor_grad_norm"] = _grad_norm(self.actor.parameters())
                nn.utils.clip_grad_norm_(self.actor.parameters(), c.grad_clip)
                self.actor_opt.step()
                info["x_loss"], info["o_loss"] = float(L["l_x"]), float(L["l_o"])
                info["scale_o"] = float(self.scale_o)
        a_c, a_f, z_c, z_f = (L[k].detach() for k in ("a_c", "a_f", "z_c", "z_f"))
        ceil = 0.5 * self.max_dose * (a_c + 1.0)
        info.update({
            "x_infeasible_frac": float(L["gate"].mean()),
            "pred_dsn_ceiling_mean": float(DAYS_PER_WEEK * L["d_hat"].mean()),
            "ceiling_mean": float(ceil.mean()), "ceil_sat_high": float((a_c > 0.98).float().mean()),
            "ceil_sat_low": float((a_c < -0.98).float().mean()), "no_freedom_frac": float((ceil < 5.0).float().mean()),
            "frac_mean": float((0.5 * (a_f + 1.0)).mean()), "frac_at_ceiling": float((a_f > 0.96).float().mean()),
            "frac_low": float((a_f < -0.9).float().mean()), "frac_sat_high": float((a_f > 0.98).float().mean()),
            "frac_sat_low": float((a_f < -0.98).float().mean()),
            "exec_mean_mg": float((0.5 * self.max_dose * (L["a_exec"].detach() + 1.0)).mean()),
            "preact_c_abs": float(z_c.abs().mean()), "preact_f_abs": float(z_f.abs().mean()),
            "preact_pen_x": float(L["pen_x"]), "preact_pen_o": float(L["pen_o"]),
            "frac_preact_gt9": float(((z_c.abs() > 9.0) | (z_f.abs() > 9.0)).float().mean()),
            # bound-aware saturation (spec amendment A1): more than one unit beyond the pre-activation bound
            "c_preact_beyond": float((z_c.abs() > self.cfg.preact_bound + 1.0).float().mean()),
            "f_preact_beyond": float((z_f.abs() > self.cfg.preact_bound + 1.0).float().mean())})
        return info

    def pretrain_phat(self, buffer, steps: int = 1000, batch: int = 256) -> dict[str, float]:
        v = buffer.view()
        n = len(v["obs"])
        for _ in range(int(steps)):
            idx = self.phat_rng.integers(0, n, size=min(batch, n))
            o = torch.as_tensor(v["obs"][idx])
            loss = F.mse_loss(self.phat_weeks(o), torch.as_tensor(v["past"][idx, 0]))
            self.phat_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.phat_opt.step()
        with torch.no_grad():
            err = DAYS_PER_WEEK * (self.phat_weeks(torch.as_tensor(v["obs"])) - torch.as_tensor(v["past"][:, 0]))
        return {"phat_pretrain_mae_days": float(err.abs().mean())}

    # ------------------------------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT, "agent_id": self.cfg.agent_id, "config": self.cfg.to_dict(),
            "seed": self.seed, "max_dose": self.max_dose, "horizon_days": self.horizon_days,
            "cycle_days": self.cycle_days, "observation_layout": self.layout.name,
            **{n: getattr(self, n).state_dict() for n in self._present(self._MODULES + self._OPTS)},
            "torch_gen": self.torch_gen.get_state(), "np_rng": repr(self.np_rng.bit_generator.state),
            "phat_rng": repr(self.phat_rng.bit_generator.state), "scale_o": self.scale_o, "updates": self.updates,
            "actor_updates": self.actor_updates,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if st.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"not a lexmarl checkpoint (format {st.get('format')!r})")
        if st["config"]["arm"] != self.arm:
            raise ValueError("checkpoint arm differs from this learner's arm")
        for n in self._present(self._MODULES + self._OPTS):
            getattr(self, n).load_state_dict(st[n])
        self.torch_gen.set_state(st["torch_gen"])
        self.np_rng.bit_generator.state = ast.literal_eval(st["np_rng"])
        self.phat_rng.bit_generator.state = ast.literal_eval(st["phat_rng"])
        self.scale_o = st["scale_o"]
        self.updates, self.actor_updates = int(st["updates"]), int(st["actor_updates"])

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["extra"] = extra or {}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> LexMatd3Learner:
        st = torch.load(path, map_location=device, weights_only=True)
        if st.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: not a lexmarl checkpoint")
        lr = cls(LexMarlConfig.from_dict(st["config"]), st["seed"], st["max_dose"], st["horizon_days"],
                 st["cycle_days"], device)
        lr.load_state_dict(st)
        lr.extra = st.get("extra", {})
        return lr


def read_header(path: str | Path) -> dict[str, Any]:
    st = torch.load(path, map_location="cpu", weights_only=True)
    if st.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a lexmarl checkpoint")
    return {k: st[k] for k in ("format", "agent_id", "config", "seed", "max_dose", "observation_layout")}
