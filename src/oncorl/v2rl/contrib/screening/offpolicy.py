"""Off-policy screening learners: lexicographic SAC (S1), multi-agent SAC (S3) and MADDPG (S5).

See ``docs/screening_specification.md`` §4 for the equations. Shared: critics on (o, a_exec), the past-toxicity
estimator P̂, D̂(o, a) = P̂(o) + Q_C(o, a) (max of twins for SAC, the single critic for MADDPG), the patient budget
B_w = budget/7 weeks, one learner-owned torch generator for update noise, one for acting, and NumPy streams with the
TD3 spawn keys (17: exploration/warm-up, 23: P̂ pre-fit) so the warm-up draws equal those of TD3/LX.
"""

from __future__ import annotations

import ast
import copy
import math
import os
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

from . import coordination
from .common import DAYS_PER_WEEK, GaussianHead, ema, grad_norm, n_params, no_param_grad, squashed_log_prob
from .config import ScreenConfig

CHECKPOINT_FORMAT = "oncorl.v2rl.contrib.screening/1"


class _OffPolicyBase:
    on_policy = False
    twin = True
    _POLICY_MODULES: tuple[str, ...] = ()
    _POLICY_OPTS: tuple[str, ...] = ()

    def __init__(self, cfg: ScreenConfig, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        self.cfg, self.sandbox, self.seed = cfg, cfg.sandbox, int(seed)
        self.multi = cfg.multi_agent
        self.max_dose = float(max_dose)
        self.device = torch.device(device)
        self.layout = obs_layout("base")
        self.obs_dim = self.layout.dim
        self.budget_w = cfg.budget_days / DAYS_PER_WEEK
        self.coord = coordination.make(cfg.coordination, max_dose)
        h = cfg.hidden_sizes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self._build_policy(h)
            self.qt1 = _Critic(self.obs_dim + 1, h)
            self.qc1 = _Critic(self.obs_dim + 1, h)
            self.qt2 = _Critic(self.obs_dim + 1, h) if self.twin else None
            self.qc2 = _Critic(self.obs_dim + 1, h) if self.twin else None
            self.phat = mlp(self.obs_dim, 1, cfg.phat_hidden)

        def cp(m):
            return None if m is None else copy.deepcopy(m).requires_grad_(False)

        self.qt1_t, self.qc1_t, self.qt2_t, self.qc2_t = cp(self.qt1), cp(self.qc1), cp(self.qt2), cp(self.qc2)

        def opt(m, lr):
            return None if m is None else torch.optim.Adam(m.parameters(), lr=lr)

        self.qt1_opt, self.qc1_opt = opt(self.qt1, cfg.critic_lr), opt(self.qc1, cfg.critic_lr)
        self.qt2_opt, self.qc2_opt = opt(self.qt2, cfg.critic_lr), opt(self.qc2, cfg.critic_lr)
        self.phat_opt = opt(self.phat, cfg.phat_lr)
        self._build_policy_opts()
        self.torch_gen = torch.Generator().manual_seed(self.seed + 101)
        self.act_gen = torch.Generator().manual_seed(self.seed + 303)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(17,)))
        self.phat_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(23,)))
        self.updates = 0
        self.actor_updates = 0

    # ---------------------------------------------------------------------------------------------- to override
    def _build_policy(self, hidden):
        raise NotImplementedError

    def _build_policy_opts(self):
        raise NotImplementedError

    # ---------------------------------------------------------------------------------------------- bookkeeping
    _CRITIC_MODULES = ("qt1", "qt2", "qc1", "qc2", "phat", "qt1_t", "qt2_t", "qc1_t", "qc2_t")
    _CRITIC_OPTS = ("qt1_opt", "qt2_opt", "qc1_opt", "qc2_opt", "phat_opt")

    def _present(self, names) -> list[str]:
        return [n for n in names if getattr(self, n, None) is not None]

    def modules(self) -> dict[str, nn.Module]:
        return {n: getattr(self, n) for n in self._present(self._POLICY_MODULES + self._CRITIC_MODULES)}

    def parameters_finite(self) -> bool:
        return all(torch.isfinite(p).all() for m in self.modules().values() for p in m.parameters())

    def parameter_counts(self) -> dict[str, int]:
        return {n: n_params(m) for n, m in self.modules().items() if not n.endswith("_t")}

    def _t(self, obs) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, np.float32).reshape(-1, self.obs_dim), device=self.device)

    def phat_weeks(self, o: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.phat(o)).squeeze(-1)

    def q_cost_pessimistic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.max(self.qc1(x), self.qc2(x)) if self.twin else self.qc1(x)

    def d_hat(self, o: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.phat_weeks(o) + self.q_cost_pessimistic(torch.cat([o, a], dim=-1)).squeeze(-1)

    # ---------------------------------------------------------------------------------------------- actions
    def random_action(self) -> np.ndarray:
        u = self.np_rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        return self.coord.warmup_action(float(u[0])) if self.multi else u

    def request_mg(self, a: np.ndarray) -> float:
        if self.multi:
            return self.coord.request_mg(a[0], a[1])
        return float(np.clip(0.5 * self.max_dose * (float(a[0]) + 1.0), 0.0, self.max_dose))

    def ceiling_mg(self, a: np.ndarray) -> float:
        return self.coord.ceiling_mg(a[0]) if self.multi else self.max_dose

    def fraction(self, a: np.ndarray) -> float:
        return self.coord.fraction(a[1]) if self.multi else float("nan")

    def stored_u(self, a: np.ndarray) -> float:
        """The value kept in the replay's proposal column (the oncology decision for two-specialist learners)."""
        return float(a[1]) if self.multi else float(a[0])

    # ---------------------------------------------------------------------------------------------- critics
    def _critic_step(self, x: torch.Tensor, y_t: torch.Tensor, y_c: torch.Tensor, info: dict) -> None:
        c = self.cfg
        groups = [("t", [(self.qt1, self.qt1_opt), (self.qt2, self.qt2_opt)], y_t),
                  ("c", [(self.qc1, self.qc1_opt), (self.qc2, self.qc2_opt)], y_c)]
        for tag, pairs, y in groups:
            qs = []
            for i, (crit, opt) in enumerate(pairs, 1):
                if crit is None:
                    continue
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
            if len(qs) > 1:
                info[f"q{tag}_twin_gap"] = float((qs[0] - qs[1]).abs().mean())

    def _phat_step(self, o: torch.Tensor, past: torch.Tensor, info: dict) -> None:
        p = self.phat_weeks(o)
        loss = F.mse_loss(p, past.squeeze(-1))
        self.phat_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.phat_opt.step()
        info["phat_mae_days"] = float(DAYS_PER_WEEK * (p.detach() - past.squeeze(-1)).abs().mean())

    def _soft_update_critics(self) -> None:
        for net, tgt in ((self.qt1, self.qt1_t), (self.qt2, self.qt2_t), (self.qc1, self.qc1_t),
                         (self.qc2, self.qc2_t)):
            if net is not None:
                soft_update(tgt, net, self.cfg.tau)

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

    @torch.no_grad()
    def decision_diagnostics(self, obs: np.ndarray, a: np.ndarray) -> dict[str, float]:
        o = self._t(obs)
        req = self.request_mg(a)
        ax = torch.tensor([[2.0 * req / self.max_dose - 1.0]])
        x = torch.cat([o, ax], -1)
        dh = float(self.d_hat(o, ax)[0])
        out = {"sc_phat_days": float(DAYS_PER_WEEK * self.phat_weeks(o)[0]), "sc_qt": float(self.qt1(x)),
               "sc_qc": float(self.qc1(x)), "sc_pred_dsn_exec": DAYS_PER_WEEK * dh,
               "sc_exec_infeasible": float(dh > self.budget_w)}
        if self.multi:
            ac = torch.tensor([[float(a[0])]])
            dc = float(self.d_hat(o, ac)[0])
            out.update(sc_pred_dsn_ceiling=DAYS_PER_WEEK * dc, sc_ceiling_infeasible=float(dc > self.budget_w))
        return out

    # ---------------------------------------------------------------------------------------------- checkpoints
    def _extra_state(self) -> dict[str, Any]:
        return {}

    def _load_extra_state(self, st: dict[str, Any]) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        names = self._present(self._POLICY_MODULES + self._CRITIC_MODULES + self._POLICY_OPTS + self._CRITIC_OPTS)
        return {"format": CHECKPOINT_FORMAT, "sandbox": self.sandbox, "config": self.cfg.to_dict(), "seed": self.seed,
                "max_dose": self.max_dose, "observation_layout": self.layout.name,
                **{n: getattr(self, n).state_dict() for n in names},
                "torch_gen": self.torch_gen.get_state(), "act_gen": self.act_gen.get_state(),
                "np_rng": repr(self.np_rng.bit_generator.state), "phat_rng": repr(self.phat_rng.bit_generator.state),
                "updates": self.updates, "actor_updates": self.actor_updates, **self._extra_state()}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if st.get("format") != CHECKPOINT_FORMAT or st.get("sandbox") != self.sandbox:
            raise ValueError("checkpoint format or sandbox differs from this learner")
        for n in self._present(self._POLICY_MODULES + self._CRITIC_MODULES + self._POLICY_OPTS + self._CRITIC_OPTS):
            getattr(self, n).load_state_dict(st[n])
        self.torch_gen.set_state(st["torch_gen"])
        self.act_gen.set_state(st["act_gen"])
        self.np_rng.bit_generator.state = ast.literal_eval(st["np_rng"])
        self.phat_rng.bit_generator.state = ast.literal_eval(st["phat_rng"])
        self.updates, self.actor_updates = int(st["updates"]), int(st["actor_updates"])
        self._load_extra_state(st)

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["extra"] = extra or {}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path


# ======================================================================================================== SAC
class LexSACLearner(_OffPolicyBase):
    """S1 (single agent) and S3 (two specialists with ceiling × fraction coordination)."""

    _POLICY_MODULES = ("pi", "pi_x", "pi_o")
    _POLICY_OPTS = ("pi_opt", "pi_x_opt", "pi_o_opt", "alpha_opt", "alpha_x_opt", "alpha_o_opt")

    def _build_policy(self, h):
        c = self.cfg
        if self.multi:
            self.pi = None
            self.pi_x = GaussianHead(self.layout.toxicity_index, 0, h, c.log_std_min, c.log_std_max)
            self.pi_o = GaussianHead(self.layout.oncology_index, 1, h, c.log_std_min, c.log_std_max)
        else:
            self.pi_x = self.pi_o = None
            self.pi = GaussianHead(np.arange(self.obs_dim), 0, h, c.log_std_min, c.log_std_max)

    def _build_policy_opts(self):
        c = self.cfg
        a0 = math.log(c.alpha_init)
        if self.multi:
            self.pi_opt = self.alpha_opt = None
            self.pi_x_opt = torch.optim.Adam(self.pi_x.parameters(), lr=c.actor_lr)
            self.pi_o_opt = torch.optim.Adam(self.pi_o.parameters(), lr=c.actor_lr)
            self.log_alpha_x = torch.tensor([a0], requires_grad=True)
            self.log_alpha_o = torch.tensor([a0], requires_grad=True)
            self.alpha_x_opt = torch.optim.Adam([self.log_alpha_x], lr=c.alpha_lr)
            self.alpha_o_opt = torch.optim.Adam([self.log_alpha_o], lr=c.alpha_lr)
        else:
            self.pi_x_opt = self.pi_o_opt = self.alpha_x_opt = self.alpha_o_opt = None
            self.pi_opt = torch.optim.Adam(self.pi.parameters(), lr=c.actor_lr)
            self.log_alpha = torch.tensor([a0], requires_grad=True)
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.alpha_lr)
        self.scale_t: float | None = None
        self.scale_c: float | None = None

    def _extra_state(self):
        out = {"scale_t": self.scale_t, "scale_c": self.scale_c}
        for n in ("log_alpha", "log_alpha_x", "log_alpha_o"):
            if hasattr(self, n):
                out[n] = getattr(self, n).detach().clone()
        return out

    def _load_extra_state(self, st):
        self.scale_t, self.scale_c = st["scale_t"], st["scale_c"]
        for n in ("log_alpha", "log_alpha_x", "log_alpha_o"):
            if hasattr(self, n):
                with torch.no_grad():
                    getattr(self, n).copy_(st[n])

    # ---------------------------------------------------------------------------------------------- sampling
    @staticmethod
    def _sample(head, o, cond, gen, deterministic: bool):
        mu, log_std = head(o, cond)
        u = mu if deterministic else mu + log_std.exp() * torch.randn(mu.shape, generator=gen)
        return torch.tanh(u), squashed_log_prob(u, mu, log_std), u

    def policy_sample(self, o: torch.Tensor, gen, deterministic: bool = False,
                      ceiling_override: torch.Tensor | None = None):
        """Returns dict with the action pieces and log-probabilities (reparameterised when not deterministic)."""
        if not self.multi:
            a, logp, _ = self._sample(self.pi, o, None, gen, deterministic)
            return {"a": a, "logp": logp, "a_exec": a}
        if ceiling_override is None:
            a_c, logp_x, _ = self._sample(self.pi_x, o, None, gen, deterministic)
        else:
            a_c, logp_x = ceiling_override, torch.zeros_like(ceiling_override)
        a_f, logp_o, _ = self._sample(self.pi_o, o, self.coord.condition(a_c.detach()), gen, deterministic)
        return {"a_c": a_c, "a_f": a_f, "logp_x": logp_x, "logp_o": logp_o,
                "a_exec": self.coord.compose(a_c.detach(), a_f)}

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool, ceiling_override: float | None = None) -> np.ndarray:
        o = self._t(obs)
        co = None if ceiling_override is None else torch.tensor([[self.coord.ceiling_to_action(ceiling_override)]])
        s = self.policy_sample(o, self.act_gen, deterministic=not explore, ceiling_override=co)
        if not self.multi:
            return np.array([float(s["a"][0, 0])], dtype=np.float32)
        return np.array([float(s["a_c"][0, 0]), float(s["a_f"][0, 0])], dtype=np.float32)

    def alphas(self) -> dict[str, torch.Tensor]:
        if self.multi:
            return {"x": self.log_alpha_x.exp().detach(), "o": self.log_alpha_o.exp().detach()}
        return {"a": self.log_alpha.exp().detach()}

    # ---------------------------------------------------------------------------------------------- update
    def soft_targets(self, T: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Soft tumour target (entropy of the tumour-optimising policy only) and hard cost target."""
        cont = T["discount"] * (1.0 - T["done"])
        with torch.no_grad():
            s = self.policy_sample(T["next_obs"], self.torch_gen)
            xn = torch.cat([T["next_obs"], s["a_exec"]], dim=-1)
            al = self.alphas()
            ent = al["o"] * s["logp_o"] if self.multi else al["a"] * s["logp"]
            y_t = T["tumour"] + cont * (torch.min(self.qt1_t(xn), self.qt2_t(xn)) - ent)
            y_c = T["cost"] + cont * torch.max(self.qc1_t(xn), self.qc2_t(xn))
        return y_t, y_c

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        info: dict[str, float] = {}
        y_t, y_c = self.soft_targets(T)
        self._critic_step(torch.cat([T["obs"], T["a_exec"]], dim=-1), y_t, y_c, info)
        self._phat_step(T["obs"], T["past"], info)
        info.update(self._actor_step(T["obs"]))
        self._soft_update_critics()
        self.updates += 1
        self.actor_updates += 1
        return info

    def actor_losses(self, o: torch.Tensor) -> dict[str, Any]:
        """The actor objectives on a batch (graph kept). Exposed for the gradient tests."""
        s = self.policy_sample(o, self.torch_gen)
        al = self.alphas()
        if not self.multi:
            a = s["a"]
            x = torch.cat([o, a], dim=-1)
            with torch.no_grad():
                gate = (self.d_hat(o, a) > self.budget_w).float().unsqueeze(-1)
            leaf = a.detach().requires_grad_(True)
            g_t = torch.autograd.grad(self.qt1(torch.cat([o, leaf], -1)).sum(), leaf)[0]
            leaf2 = a.detach().requires_grad_(True)
            g_c = torch.autograd.grad(self.qc1(torch.cat([o, leaf2], -1)).sum(), leaf2)[0]
            scale_t = ema(self.scale_t, float(g_t.abs().mean()), self.cfg.scale_rate)
            scale_c = ema(self.scale_c, float(g_c.abs().mean()), self.cfg.scale_rate)
            loss = (gate * (scale_t / (scale_c + 1e-8)) * self.qc1(x) - (1.0 - gate) * self.qt1(x)
                    + al["a"] * s["logp"]).mean()
            return {"loss": loss, "gate": gate, "logp": s["logp"], "a": a, "scale_t": scale_t, "scale_c": scale_c,
                    "dq_t": float(g_t.abs().mean()), "dq_c": float(g_c.abs().mean())}
        a_c = s["a_c"]
        with torch.no_grad():
            gate = (self.d_hat(o, a_c) > self.budget_w).float().unsqueeze(-1)
        l_x = ((2.0 * gate - 1.0) * a_c + al["x"] * s["logp_x"]).mean()
        l_o = (-self.qt1(torch.cat([o, s["a_exec"]], dim=-1)) + al["o"] * s["logp_o"]).mean()
        return {"l_x": l_x, "l_o": l_o, "gate": gate, "logp_x": s["logp_x"], "logp_o": s["logp_o"], "a_c": a_c,
                "a_f": s["a_f"], "a_exec": s["a_exec"]}

    def _alpha_step(self, log_alpha, opt, logp) -> float:
        loss = -(log_alpha * (logp.detach() + self.cfg.target_entropy)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(log_alpha.exp())

    def _actor_step(self, o: torch.Tensor) -> dict[str, float]:
        c = self.cfg
        info: dict[str, float] = {}
        with no_param_grad(self.qt1, self.qt2, self.qc1, self.qc2, self.phat):
            L = self.actor_losses(o)
            if not self.multi:
                self.scale_t, self.scale_c = L["scale_t"], L["scale_c"]
                if not torch.isfinite(L["loss"]):
                    raise FloatingPointError("non-finite actor loss")
                self.pi_opt.zero_grad(set_to_none=True)
                L["loss"].backward()
                info["actor_grad_norm"] = grad_norm(self.pi.parameters())
                nn.utils.clip_grad_norm_(self.pi.parameters(), c.grad_clip)
                self.pi_opt.step()
                info["alpha"] = self._alpha_step(self.log_alpha, self.alpha_opt, L["logp"])
                a = L["a"].detach()
                info.update(actor_loss=float(L["loss"]), entropy=float(-L["logp"].mean()),
                            feasible_frac=float(1.0 - L["gate"].mean()), dq_da_t=L["dq_t"], dq_da_c=L["dq_c"],
                            act_mean=float(a.mean()), act_sat=float((a.abs() > 0.98).float().mean()))
            else:
                if not (torch.isfinite(L["l_x"]) and torch.isfinite(L["l_o"])):
                    raise FloatingPointError("non-finite actor loss")
                self.pi_x_opt.zero_grad(set_to_none=True)
                L["l_x"].backward()
                info["x_grad_norm"] = grad_norm(self.pi_x.parameters())
                nn.utils.clip_grad_norm_(self.pi_x.parameters(), c.grad_clip)
                self.pi_x_opt.step()
                self.pi_o_opt.zero_grad(set_to_none=True)
                L["l_o"].backward()
                info["o_grad_norm"] = grad_norm(self.pi_o.parameters())
                nn.utils.clip_grad_norm_(self.pi_o.parameters(), c.grad_clip)
                self.pi_o_opt.step()
                info["alpha_x"] = self._alpha_step(self.log_alpha_x, self.alpha_x_opt, L["logp_x"])
                info["alpha_o"] = self._alpha_step(self.log_alpha_o, self.alpha_o_opt, L["logp_o"])
                a_c, a_f = L["a_c"].detach(), L["a_f"].detach()
                ceil = 0.5 * self.max_dose * (a_c + 1.0)
                info.update(x_loss=float(L["l_x"]), o_loss=float(L["l_o"]), entropy_x=float(-L["logp_x"].mean()),
                            entropy_o=float(-L["logp_o"].mean()), x_infeasible_frac=float(L["gate"].mean()),
                            ceiling_mean=float(ceil.mean()), no_freedom_frac=float((ceil < 5.0).float().mean()),
                            frac_mean=float((0.5 * (a_f + 1.0)).mean()),
                            frac_at_ceiling=float((a_f > 0.96).float().mean()),
                            ceil_sat=float((a_c.abs() > 0.98).float().mean()),
                            frac_sat=float((a_f.abs() > 0.98).float().mean()))
        return info


# ======================================================================================================== MADDPG
class LexMADDPGLearner(_OffPolicyBase):
    """S5: deterministic specialists (as S6) with centralised single critics and DDPG updates (Lowe et al. 2017):
    no twin critics, no target-policy smoothing, actor update after every critic update."""

    twin = False
    _POLICY_MODULES = ("actor_x", "actor_o", "actor_x_t", "actor_o_t")
    _POLICY_OPTS = ("actor_x_opt", "actor_o_opt")

    def _build_policy(self, h):
        if not self.multi:
            raise ValueError("MADDPG is a two-specialist sandbox")
        self.actor_x = _Actor(self.layout.toxicity_index, h)
        self.actor_o = _ConditionalActor(self.layout.oncology_index, 1, h)

    def _build_policy_opts(self):
        c = self.cfg
        self.actor_x_t = copy.deepcopy(self.actor_x).requires_grad_(False)
        self.actor_o_t = copy.deepcopy(self.actor_o).requires_grad_(False)
        self.actor_x_opt = torch.optim.Adam(self.actor_x.parameters(), lr=c.actor_lr)
        self.actor_o_opt = torch.optim.Adam(self.actor_o.parameters(), lr=c.actor_lr)
        self.sigma_explore = c.exploration_noise / math.sqrt(2.0)

    def pre_c(self, o, target=False):
        a = self.actor_x_t if target else self.actor_x
        return a.net(o.index_select(-1, a.index))

    def pre_f(self, o, cond, target=False):
        a = self.actor_o_t if target else self.actor_o
        return a.net(torch.cat([o.index_select(-1, a.index), cond], dim=-1))

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool, ceiling_override: float | None = None) -> np.ndarray:
        o = self._t(obs)
        eps = self.np_rng.normal(0.0, self.sigma_explore, size=2) if explore else np.zeros(2)
        if ceiling_override is None:
            a_c = float(np.clip(float(torch.tanh(self.pre_c(o))[0, 0]) + eps[0], -1.0, 1.0))
        else:
            a_c = self.coord.ceiling_to_action(ceiling_override)
        cond = self.coord.condition(torch.full((1, 1), a_c))
        a_f = float(np.clip(float(torch.tanh(self.pre_f(o, cond))[0, 0]) + eps[1], -1.0, 1.0))
        return np.array([a_c, a_f], dtype=np.float32)

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        cont = T["discount"] * (1.0 - T["done"])
        with torch.no_grad():
            o2 = T["next_obs"]
            a_c2 = torch.tanh(self.pre_c(o2, target=True))
            a_f2 = torch.tanh(self.pre_f(o2, self.coord.condition(a_c2), target=True))
            xn = torch.cat([o2, self.coord.compose(a_c2, a_f2)], dim=-1)
            y_t = T["tumour"] + cont * self.qt1_t(xn)
            y_c = T["cost"] + cont * self.qc1_t(xn)
        info: dict[str, float] = {}
        self._critic_step(torch.cat([T["obs"], T["a_exec"]], dim=-1), y_t, y_c, info)
        self._phat_step(T["obs"], T["past"], info)
        info.update(self._actor_step(T["obs"]))
        for net, tgt in ((self.actor_x, self.actor_x_t), (self.actor_o, self.actor_o_t)):
            soft_update(tgt, net, self.cfg.tau)
        self._soft_update_critics()
        self.updates += 1
        self.actor_updates += 1
        return info

    def actor_losses(self, o: torch.Tensor) -> dict[str, Any]:
        b, w = self.cfg.preact_bound, self.cfg.preact_weight
        z_c = self.pre_c(o)
        a_c = torch.tanh(z_c)
        with torch.no_grad():
            gate = (self.d_hat(o, a_c) > self.budget_w).float().unsqueeze(-1)
        l_x = ((2.0 * gate - 1.0) * a_c).mean()
        a_c_det = a_c.detach()
        z_f = self.pre_f(o, self.coord.condition(a_c_det))
        a_f = torch.tanh(z_f)
        a_exec = self.coord.compose(a_c_det, a_f)
        l_o = -self.qt1(torch.cat([o, a_exec], dim=-1)).mean()
        pen_x = w * F.relu(z_c.abs() - b).pow(2).mean()
        pen_o = w * F.relu(z_f.abs() - b).pow(2).mean()
        return {"l_x": l_x, "l_o": l_o, "pen_x": pen_x, "pen_o": pen_o, "z_c": z_c, "z_f": z_f, "a_c": a_c,
                "a_f": a_f, "a_exec": a_exec, "gate": gate}

    def _actor_step(self, o: torch.Tensor) -> dict[str, float]:
        c = self.cfg
        info: dict[str, float] = {}
        with no_param_grad(self.qt1, self.qc1, self.phat):
            L = self.actor_losses(o)
            loss_x, loss_o = L["l_x"] + L["pen_x"], L["l_o"] + L["pen_o"]
            if not (torch.isfinite(loss_x) and torch.isfinite(loss_o)):
                raise FloatingPointError("non-finite actor loss")
            self.actor_x_opt.zero_grad(set_to_none=True)
            loss_x.backward()
            info["x_grad_norm"] = grad_norm(self.actor_x.parameters())
            nn.utils.clip_grad_norm_(self.actor_x.parameters(), c.grad_clip)
            self.actor_x_opt.step()
            self.actor_o_opt.zero_grad(set_to_none=True)
            loss_o.backward()
            info["o_grad_norm"] = grad_norm(self.actor_o.parameters())
            nn.utils.clip_grad_norm_(self.actor_o.parameters(), c.grad_clip)
            self.actor_o_opt.step()
        a_c, a_f, z_c, z_f = (L[k].detach() for k in ("a_c", "a_f", "z_c", "z_f"))
        ceil = 0.5 * self.max_dose * (a_c + 1.0)
        info.update(x_loss=float(L["l_x"]), o_loss=float(L["l_o"]), x_infeasible_frac=float(L["gate"].mean()),
                    ceiling_mean=float(ceil.mean()), no_freedom_frac=float((ceil < 5.0).float().mean()),
                    frac_mean=float((0.5 * (a_f + 1.0)).mean()), frac_at_ceiling=float((a_f > 0.96).float().mean()),
                    ceil_sat=float((a_c.abs() > 0.98).float().mean()),
                    frac_sat=float((a_f.abs() > 0.98).float().mean()),
                    c_preact_beyond=float((z_c.abs() > c.preact_bound + 1.0).float().mean()),
                    f_preact_beyond=float((z_f.abs() > c.preact_bound + 1.0).float().mean()))
        return info
