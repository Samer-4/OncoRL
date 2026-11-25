"""ANC-first TD3 learners (arms A, B, B0 and C of ``docs/anc_first_k10_specification.md``).

One class, four formulations selected by ``ArmConfig.arm``. Shared TD3 machinery (Fujimoto et al. 2018): twin tumour
critics with a clipped double-Q (min) target, target-policy smoothing, delayed actor and target updates, soft target
updates and the historical hyper-parameters.

* ``lex`` (A):    toxicity critics Q_C (cost, max-of-twins target) and the past-toxicity estimator P̂. The predicted
                   final patient DSN D̂(o, a) = P̂(o) + max_i Q_Ci(o, a). The actor ascends lexicographically: where
                   D̂ > B it descends Q_C1; where D̂ <= B it ascends Q_T1 (gated, never both in one state).
* ``pcc`` (B):    toxicity critics Q_V on the patient-level violation increment; actor maximises Q_T1 − ν·Q_V1 with
                   one global multiplier ν on E[(DSN − B)+] <= ε (updated by the trainer).
* ``sep`` (B0):   toxicity critics Q_C on cost; actor maximises Q_T1 − λ·Q_C1 with the historical pooled λ.
* ``shield`` (C): no toxicity critic; tumour reward only; the action is a fraction of the shield ceiling c(o), so the
                   executed request is d = ½(u + 1)·c(o) and the critic sees a_exec = 2d/100 − 1.

For every arm the critics take the *executed* request a_exec (identical to u without a shield). The actor and the
tumour critics are created first under ``torch.manual_seed(seed)`` with the historical module classes, so for a given
seed they start from the same weights as the original TD3 learner.
"""

from __future__ import annotations

import ast
import copy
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
from oncorl.v2rl.learners import _Actor, _Critic

from .config import ArmConfig
from .shield import ShieldEnsemble

CHECKPOINT_FORMAT = "oncorl.v2rl.contrib.anc_first/1"
DAYS_PER_WEEK = 7.0


@contextmanager
def _no_param_grad(*modules: nn.Module):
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


class AncFirstLearner:
    n_actions = 1

    def __init__(self, cfg: ArmConfig, seed: int, max_dose: float = 100.0, horizon_days: float = 168.0,
                 cycle_days: float = 21.0, device: str = "cpu"):
        self.cfg, self.arm, self.seed = cfg, cfg.arm, int(seed)
        self.max_dose, self.horizon_days, self.cycle_days = float(max_dose), float(horizon_days), float(cycle_days)
        self.device = torch.device(device)
        self.layout = obs_layout("base")
        self.obs_dim = self.layout.dim
        self.i_time = self.layout.features.index("time_frac")
        self.budget_w = cfg.budget_days / DAYS_PER_WEEK
        self.has_x = self.arm != "shield"
        h = cfg.hidden_sizes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.actor = _Actor(np.arange(self.obs_dim), h)
            self.qt1 = _Critic(self.obs_dim + 1, h)
            self.qt2 = _Critic(self.obs_dim + 1, h)
            self.qx1 = _Critic(self.obs_dim + 1, h) if self.has_x else None
            self.qx2 = _Critic(self.obs_dim + 1, h) if self.has_x else None
            self.phat = mlp(self.obs_dim, 1, cfg.phat_hidden)
        self.shield = (ShieldEnsemble(self.obs_dim, cfg.shield_members, cfg.shield_hidden, self.seed)
                       if self.arm == "shield" else None)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.qt1_t = copy.deepcopy(self.qt1).requires_grad_(False)
        self.qt2_t = copy.deepcopy(self.qt2).requires_grad_(False)
        self.qx1_t = copy.deepcopy(self.qx1).requires_grad_(False) if self.has_x else None
        self.qx2_t = copy.deepcopy(self.qx2).requires_grad_(False) if self.has_x else None
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.qt1_opt = torch.optim.Adam(self.qt1.parameters(), lr=cfg.critic_lr)
        self.qt2_opt = torch.optim.Adam(self.qt2.parameters(), lr=cfg.critic_lr)
        self.qx1_opt = torch.optim.Adam(self.qx1.parameters(), lr=cfg.critic_lr) if self.has_x else None
        self.qx2_opt = torch.optim.Adam(self.qx2.parameters(), lr=cfg.critic_lr) if self.has_x else None
        self.phat_opt = torch.optim.Adam(self.phat.parameters(), lr=cfg.phat_lr)
        self.torch_gen = torch.Generator().manual_seed(self.seed + 101)
        self.shield_gen = torch.Generator().manual_seed(self.seed + 505)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(17,)))
        self.phat_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(23,)))
        self.dual = float(cfg.dual_init) if self.arm in ("pcc", "sep") else 0.0
        self.scale_t: float | None = None
        self.scale_x: float | None = None
        self.updates = 0
        self.actor_updates = 0
        self.grid = torch.arange(5.0, self.max_dose + 1e-9, cfg.shield_grid_step)

    # ------------------------------------------------------------------------------------------ module bookkeeping
    _MODULES = ("actor", "qt1", "qt2", "qx1", "qx2", "phat", "actor_t", "qt1_t", "qt2_t", "qx1_t", "qx2_t", "shield")
    _OPTS = ("actor_opt", "qt1_opt", "qt2_opt", "qx1_opt", "qx2_opt", "phat_opt")

    def _present(self, names) -> list[str]:
        return [n for n in names if getattr(self, n) is not None]

    def parameters_finite(self) -> bool:
        return all(torch.isfinite(p).all() for n in self._present(self._MODULES) for p in getattr(self, n).parameters())

    # ------------------------------------------------------------------------------------------ acting
    def _t(self, obs) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, np.float32).reshape(-1, self.obs_dim), device=self.device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool) -> np.ndarray:
        u = self.actor(self._t(obs)).cpu().numpy()[0]
        if explore and self.cfg.exploration_noise > 0:
            u = u + self.np_rng.normal(0.0, self.cfg.exploration_noise, size=u.shape)
        return np.clip(u, -1.0, 1.0).astype(np.float32)

    def random_action(self) -> np.ndarray:
        return self.np_rng.uniform(-1.0, 1.0, size=1).astype(np.float32)

    def phat_weeks(self, o: torch.Tensor) -> torch.Tensor:
        """Estimated true severe weeks already experienced (>= 0), from the observation only. (N,)"""
        return F.softplus(self.phat(o)).squeeze(-1)

    def remaining_opportunities(self, o: torch.Tensor) -> torch.Tensor:
        t = o[:, self.i_time] * self.horizon_days
        return torch.clamp(torch.ceil((self.horizon_days - t) / self.cycle_days - 1e-6), min=1.0)

    def allowance_days(self, o: torch.Tensor) -> torch.Tensor:
        """Per-decision severe-day allowance: remaining patient budget spread over remaining opportunities. (N,)"""
        remaining = (self.cfg.budget_days - DAYS_PER_WEEK * self.phat_weeks(o)).clamp(min=0.0)
        return remaining / self.remaining_opportunities(o)

    @property
    def shield_active(self) -> bool:
        return self.shield is not None and self.shield.is_fitted

    def ceiling_t(self, o: torch.Tensor) -> torch.Tensor:
        """Shield ceiling (mg/m²) per row; the maximum dose without an active shield. (N,)"""
        if not self.shield_active:
            return torch.full((o.shape[0],), self.max_dose, device=o.device)
        return self.shield.ceiling(o, self.allowance_days(o), self.grid, self.cfg.shield_z)

    @torch.no_grad()
    def ceiling_mg(self, obs: np.ndarray) -> float:
        return float(self.ceiling_t(self._t(obs))[0])

    def request_mg(self, u: float, ceiling: float) -> float:
        """Executed request: a fraction ½(u + 1) of the ceiling (the maximum dose without a shield)."""
        return float(np.clip(0.5 * (float(np.asarray(u).reshape(-1)[0]) + 1.0) * ceiling, 0.0, self.max_dose))

    def a_exec(self, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Normalised executed request for proposals u (N, 1) and ceilings c (N,)."""
        return (u + 1.0) * c.view(-1, 1) / self.max_dose - 1.0

    @torch.no_grad()
    def decision_diagnostics(self, obs: np.ndarray, request_mg: float) -> dict[str, float]:
        """Analysis-only quantities at one decision (never fed back into acting)."""
        o = self._t(obs)
        a = torch.tensor([[2.0 * request_mg / self.max_dose - 1.0]])
        x = torch.cat([o, a], dim=-1)
        out = {"af_phat_days": float(DAYS_PER_WEEK * self.phat_weeks(o)[0]), "af_qt": float(self.qt1(x))}
        if self.has_x:
            qx = torch.max(self.qx1(x), self.qx2(x))
            out["af_qx"] = float(self.qx1(x))
            if self.arm == "lex":
                d_hat = self.phat_weeks(o)[0] + qx[0, 0]
                out["af_pred_final_dsn"] = float(DAYS_PER_WEEK * d_hat)
                out["af_gate_infeasible"] = float(d_hat > self.budget_w)
        if self.shield is not None:
            out["af_allowance_days"] = float(self.allowance_days(o)[0])
            if self.shield_active:
                mu = self.shield.mu_at(o, torch.tensor([request_mg]))
                out["af_pred_severe_mean"] = float(mu.mean(0)[0])
                out["af_pred_severe_upper"] = float(self.shield.upper(mu, self.cfg.shield_z)[0])
        return out

    # ------------------------------------------------------------------------------------------ learning
    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        c = self.cfg
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        cont = T["discount"] * (1.0 - T["done"])
        with torch.no_grad():
            nu = self.actor_t(T["next_obs"])
            noise = (torch.randn(nu.shape, generator=self.torch_gen) * c.policy_noise).clamp(-c.noise_clip,
                                                                                               c.noise_clip)
            nu = (nu + noise).clamp(-1.0, 1.0)
            na = self.a_exec(nu, self.ceiling_t(T["next_obs"]))
            xn = torch.cat([T["next_obs"], na], dim=-1)
            y_t = T["tumour"] + cont * torch.min(self.qt1_t(xn), self.qt2_t(xn))
            if self.has_x:
                sig = T["viol"] if self.arm == "pcc" else T["cost"]
                y_x = sig + cont * torch.max(self.qx1_t(xn), self.qx2_t(xn))
        x = torch.cat([T["obs"], T["a_exec"]], dim=-1)
        info: dict[str, float] = {}
        pairs = [("t", self.qt1, self.qt1_opt, self.qt2, self.qt2_opt, y_t)]
        if self.has_x:
            pairs.append(("x", self.qx1, self.qx1_opt, self.qx2, self.qx2_opt, y_x))
        for tag, c1, o1, c2, o2, y in pairs:
            qs = []
            for i, (crit, opt) in enumerate(((c1, o1), (c2, o2)), 1):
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
        info["viol_mean"] = float(T["viol"].mean())
        self.updates += 1
        if self.updates % c.policy_delay == 0:
            info.update(self._actor_step(T["obs"]))
            soft_update(self.actor_t, self.actor, c.tau)
            for net, tgt in ((self.qt1, self.qt1_t), (self.qt2, self.qt2_t), (self.qx1, self.qx1_t),
                             (self.qx2, self.qx2_t)):
                if net is not None:
                    soft_update(tgt, net, c.tau)
            self.actor_updates += 1
        return info

    def _actor_step(self, obs: torch.Tensor) -> dict[str, float]:
        c = self.cfg
        info: dict[str, float] = {}
        with _no_param_grad(self.qt1, self.qt2, self.qx1, self.qx2, self.phat, self.shield):
            z = self.actor.net(obs.index_select(-1, self.actor.index))  # pre-activation; u = tanh(z) = actor(obs)
            u = torch.tanh(z)
            ceil = self.ceiling_t(obs).detach()
            a = self.a_exec(u, ceil)
            leaf = a.detach().requires_grad_(True)
            g_t = torch.autograd.grad(self.qt1(torch.cat([obs, leaf], -1)).sum(), leaf)[0]
            info["dq_da_t"] = float(g_t.abs().mean())
            if self.has_x:
                g_x = torch.autograd.grad(self.qx1(torch.cat([obs, leaf], -1)).sum(), leaf)[0]
                info["dq_da_x"] = float(g_x.abs().mean())
            xa = torch.cat([obs, a], dim=-1)
            qt = self.qt1(xa)
            if self.arm == "lex":
                with torch.no_grad():
                    d_hat = self.phat_weeks(obs) + torch.max(self.qx1(xa), self.qx2(xa)).squeeze(-1)
                    gate = (d_hat > self.budget_w).float().unsqueeze(-1)
                    r = c.lex_scale_rate
                    mt, mx = float(g_t.abs().mean()), float(g_x.abs().mean())
                    self.scale_t = mt if self.scale_t is None else (1 - r) * self.scale_t + r * mt
                    self.scale_x = mx if self.scale_x is None else (1 - r) * self.scale_x + r * mx
                qx = self.qx1(xa)
                loss = (gate * qx / (self.scale_x + 1e-8) - (1.0 - gate) * qt / (self.scale_t + 1e-8)).mean()
                info["feasible_frac"] = float(1.0 - gate.mean())
                info["pred_final_dsn_mean"] = float(DAYS_PER_WEEK * d_hat.mean())
            elif self.arm in ("pcc", "sep"):
                loss = -(qt - self.dual * self.qx1(xa)).mean()
            else:
                loss = -qt.mean()
                info["ceiling_mean"] = float(ceil.mean())
                info["ceiling_zero_frac"] = float((ceil < 5.0).float().mean())
            if c.preact_bound > 0:
                pre = F.relu(z.abs() - c.preact_bound).pow(2).mean()
                loss = loss + c.preact_weight * pre
                info["preact_penalty"] = float(pre)
            info["preact_abs_mean"] = float(z.detach().abs().mean())
            info["frac_preact_gt9"] = float((z.detach().abs() > 9.0).float().mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite actor loss")
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            info["actor_grad_norm"] = _grad_norm(self.actor.parameters())
            nn.utils.clip_grad_norm_(self.actor.parameters(), c.grad_clip)
            self.actor_opt.step()
        info["actor_loss"] = float(loss)
        u_d = u.detach()
        info["act_mean"] = float(u_d.mean())
        info["act_sat_low"] = float((u_d < -0.98).float().mean())
        info["act_sat_high"] = float((u_d > 0.98).float().mean())
        info["exec_mean_mg"] = float(((a.detach() + 1.0) * 0.5 * self.max_dose).mean())
        return info

    def pretrain_phat(self, buffer, steps: int = 1000, batch: int = 256) -> dict[str, float]:
        """Fit P̂ on the warm-up data before it is first used (shield allowance); own RNG stream."""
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

    def fit_shield(self, buffer) -> dict[str, float]:
        if self.shield is None:
            return {}
        v = buffer.view()
        c = self.cfg
        return self.shield.fit(v["obs"], v["dose"][:, 0], v["cost"][:, 0] * DAYS_PER_WEEK, c.shield_steps,
                               c.shield_batch, c.shield_lr, self.shield_gen)

    # ------------------------------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT, "agent_id": self.cfg.agent_id, "arm_config": self.cfg.to_dict(),
            "seed": self.seed, "max_dose": self.max_dose, "horizon_days": self.horizon_days,
            "cycle_days": self.cycle_days, "observation_layout": self.layout.name,
            **{n: getattr(self, n).state_dict() for n in self._present(self._MODULES + self._OPTS)},
            "torch_gen": self.torch_gen.get_state(), "shield_gen": self.shield_gen.get_state(),
            "np_rng": repr(self.np_rng.bit_generator.state), "phat_rng": repr(self.phat_rng.bit_generator.state),
            "dual": self.dual, "scale_t": self.scale_t, "scale_x": self.scale_x, "updates": self.updates,
            "actor_updates": self.actor_updates,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if st.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"not an ANC-first checkpoint (format {st.get('format')!r})")
        if st["arm_config"]["arm"] != self.arm:
            raise ValueError("checkpoint arm differs from this learner's arm")
        for n in self._present(self._MODULES + self._OPTS):
            getattr(self, n).load_state_dict(st[n])
        self.torch_gen.set_state(st["torch_gen"])
        self.shield_gen.set_state(st["shield_gen"])
        self.np_rng.bit_generator.state = ast.literal_eval(st["np_rng"])
        self.phat_rng.bit_generator.state = ast.literal_eval(st["phat_rng"])
        self.dual, self.scale_t, self.scale_x = float(st["dual"]), st["scale_t"], st["scale_x"]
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
    def load(cls, path: str | Path, device: str = "cpu") -> AncFirstLearner:
        st = torch.load(path, map_location=device, weights_only=True)
        if st.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: not an ANC-first checkpoint")
        lr = cls(ArmConfig.from_dict(st["arm_config"]), st["seed"], st["max_dose"], st["horizon_days"],
                 st["cycle_days"], device)
        lr.load_state_dict(st)
        lr.extra = st.get("extra", {})
        return lr


def read_header(path: str | Path) -> dict[str, Any]:
    """Checkpoint metadata without building networks (for the agent registry)."""
    st = torch.load(path, map_location="cpu", weights_only=True)
    if st.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not an ANC-first checkpoint")
    return {k: st[k] for k in ("format", "agent_id", "arm_config", "seed", "max_dose", "observation_layout")}
