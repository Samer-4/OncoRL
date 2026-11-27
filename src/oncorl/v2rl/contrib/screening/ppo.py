"""On-policy screening learners: lexicographic PPO (S2) and lexicographic MAPPO (S4).

See ``docs/screening_specification.md`` §4. Squashed-Gaussian policies with state-independent log σ; the pre-squash
sample u and its log-probability are stored at collection and the update recomputes log π from the stored u, so the
likelihood ratio refers exactly to the sampled action. Value functions V_T, V_C on the full observation (centralised
for MAPPO), GAE with per-transition discounts and no bootstrap after termination, and a **state-level** lexicographic
gate g = 1[P̂(o) + V_C(o) > B_w] (a flagged formulation difference from the action-level gate of S0/S6).

The supervised P̂ is trained on every training transition seen so far (kept in an ``anc_first`` Replay, which also
provides the P̂ minibatch RNG), ``phat_steps_per_transition`` steps per collected transition.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oncorl.agents.networks import mlp
from oncorl.v2rl.env import obs_layout

from . import coordination
from .common import DAYS_PER_WEEK, MeanActor, gae, grad_norm, n_params, squashed_log_prob, standardise
from .config import ScreenConfig
from .offpolicy import CHECKPOINT_FORMAT

ROLLOUT_KEYS = ("obs", "next_obs", "tumour", "cost", "discount", "done", "past", "u", "logp", "u_x", "u_o", "logp_x",
                "logp_o", "a_c", "a_c_mean")
#: stored pieces that enter a network as an action-like column: shape (N, 1); every other scalar is (N,)
COLUMN_KEYS = ("u", "u_x", "u_o", "a_c")


def rollout_tensors(rollout: list[dict]) -> dict[str, torch.Tensor]:
    keys = [k for k in ROLLOUT_KEYS if k in rollout[0]]
    R = {k: torch.as_tensor(np.array([r[k] for r in rollout], dtype=np.float32)) for k in keys}
    for k in COLUMN_KEYS:
        if k in R:
            R[k] = R[k].reshape(-1, 1)
    for k, v in R.items():
        if k not in COLUMN_KEYS and k not in ("obs", "next_obs") and v.dim() != 1:
            raise ValueError(f"rollout field {k} must be one scalar per transition")
    return R


class LexPPOLearner:
    on_policy = True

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
            if self.multi:
                self.pi = None
                self.pi_x = MeanActor(self.layout.toxicity_index, 0, h, cfg.log_std_init)
                self.pi_o = MeanActor(self.layout.oncology_index, 1, h, cfg.log_std_init)
            else:
                self.pi_x = self.pi_o = None
                self.pi = MeanActor(np.arange(self.obs_dim), 0, h, cfg.log_std_init)
            self.v_t = mlp(self.obs_dim, 1, h)
            self.v_c = mlp(self.obs_dim, 1, h)
            self.phat = mlp(self.obs_dim, 1, cfg.phat_hidden)

        def opt(m):
            return None if m is None else torch.optim.Adam(m.parameters(), lr=cfg.ppo_lr, eps=cfg.ppo_adam_eps)

        self.pi_opt, self.pi_x_opt, self.pi_o_opt = opt(self.pi), opt(self.pi_x), opt(self.pi_o)
        self.v_t_opt, self.v_c_opt = opt(self.v_t), opt(self.v_c)
        self.phat_opt = torch.optim.Adam(self.phat.parameters(), lr=cfg.phat_lr)
        self.act_gen = torch.Generator().manual_seed(self.seed + 303)
        self.mb_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(19,)))
        self.phat_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(23,)))
        self.phat_pretrained = False
        self.updates = 0
        self.actor_updates = 0
        self.rollouts = 0

    _MODULES = ("pi", "pi_x", "pi_o", "v_t", "v_c", "phat")
    _OPTS = ("pi_opt", "pi_x_opt", "pi_o_opt", "v_t_opt", "v_c_opt", "phat_opt")

    def _present(self, names):
        return [n for n in names if getattr(self, n) is not None]

    def modules(self) -> dict[str, nn.Module]:
        return {n: getattr(self, n) for n in self._present(self._MODULES)}

    def parameters_finite(self) -> bool:
        return all(torch.isfinite(p).all() for m in self.modules().values() for p in m.parameters())

    def parameter_counts(self) -> dict[str, int]:
        return {n: n_params(m) for n, m in self.modules().items()}

    def _t(self, obs) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, np.float32).reshape(-1, self.obs_dim), device=self.device)

    def phat_weeks(self, o: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.phat(o)).squeeze(-1)

    def gate(self, o: torch.Tensor) -> torch.Tensor:
        """State-level lexicographic gate: the current policy's predicted final DSN exceeds the budget. (N,)"""
        return (self.phat_weeks(o) + self.v_c(o).squeeze(-1) > self.budget_w).float()

    # ---------------------------------------------------------------------------------------------- acting
    def random_action(self):
        raise RuntimeError("PPO has no warm-up; it samples from its policy from the first episode")

    @torch.no_grad()
    def sample(self, obs: np.ndarray) -> dict[str, Any]:
        """Stochastic action for collection, with the stored pieces needed for an exact likelihood ratio."""
        o = self._t(obs)
        g = self.act_gen
        if not self.multi:
            mu, ls = self.pi(o)
            u = mu + ls.exp() * torch.randn(mu.shape, generator=g)
            return {"a": np.array([float(torch.tanh(u)[0, 0])], np.float32), "u": float(u[0, 0]),
                    "logp": float(squashed_log_prob(u, mu, ls)[0, 0])}
        mu_x, ls_x = self.pi_x(o)
        u_x = mu_x + ls_x.exp() * torch.randn(mu_x.shape, generator=g)
        a_c = torch.tanh(u_x)
        mu_o, ls_o = self.pi_o(o, self.coord.condition(a_c))
        u_o = mu_o + ls_o.exp() * torch.randn(mu_o.shape, generator=g)
        a_f = torch.tanh(u_o)
        return {"a": np.array([float(a_c[0, 0]), float(a_f[0, 0])], np.float32), "u_x": float(u_x[0, 0]),
                "u_o": float(u_o[0, 0]), "logp_x": float(squashed_log_prob(u_x, mu_x, ls_x)[0, 0]),
                "logp_o": float(squashed_log_prob(u_o, mu_o, ls_o)[0, 0]), "a_c": float(a_c[0, 0]),
                "a_c_mean": float(torch.tanh(mu_x)[0, 0])}

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool = False, ceiling_override: float | None = None) -> np.ndarray:
        """Deterministic evaluation action (mean of the pre-squash Gaussian); ``explore`` samples."""
        if explore and ceiling_override is None:
            return self.sample(obs)["a"]
        o = self._t(obs)
        if not self.multi:
            return np.array([float(torch.tanh(self.pi(o)[0])[0, 0])], np.float32)
        a_c = torch.tanh(self.pi_x(o)[0]) if ceiling_override is None else \
            torch.tensor([[self.coord.ceiling_to_action(ceiling_override)]])
        a_f = torch.tanh(self.pi_o(o, self.coord.condition(a_c))[0])
        return np.array([float(a_c[0, 0]), float(a_f[0, 0])], np.float32)

    def request_mg(self, a: np.ndarray) -> float:
        if self.multi:
            return self.coord.request_mg(a[0], a[1])
        return float(np.clip(0.5 * self.max_dose * (float(a[0]) + 1.0), 0.0, self.max_dose))

    def ceiling_mg(self, a: np.ndarray) -> float:
        return self.coord.ceiling_mg(a[0]) if self.multi else self.max_dose

    def fraction(self, a: np.ndarray) -> float:
        return self.coord.fraction(a[1]) if self.multi else float("nan")

    def stored_u(self, a: np.ndarray) -> float:
        return float(a[1]) if self.multi else float(a[0])

    def log_probs(self, o: torch.Tensor, R: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Current-policy log-probabilities of the stored samples (graph kept)."""
        if not self.multi:
            mu, ls = self.pi(o)
            return {"logp": squashed_log_prob(R["u"], mu, ls).squeeze(-1)}
        mu_x, ls_x = self.pi_x(o)
        mu_o, ls_o = self.pi_o(o, self.coord.condition(R["a_c"]))
        return {"logp_x": squashed_log_prob(R["u_x"], mu_x, ls_x).squeeze(-1),
                "logp_o": squashed_log_prob(R["u_o"], mu_o, ls_o).squeeze(-1)}

    # ---------------------------------------------------------------------------------------------- learning
    def _phat_fit(self, store, steps: int) -> float:
        v = store.view()
        n = len(v["obs"])
        loss = torch.zeros(())
        for _ in range(int(steps)):
            idx = self.phat_rng.integers(0, n, size=min(self.cfg.phat_batch, n))
            loss = F.mse_loss(self.phat_weeks(torch.as_tensor(v["obs"][idx])), torch.as_tensor(v["past"][idx, 0]))
            self.phat_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.phat_opt.step()
        return float(loss)

    def advantages(self, R: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """GAE for tumour and cost, value targets, the gate and the specialist advantages (no gradient)."""
        lam = self.cfg.gae_lambda
        with torch.no_grad():
            o, o2 = R["obs"], R["next_obs"]
            vt, vt2 = self.v_t(o).squeeze(-1), self.v_t(o2).squeeze(-1)
            vc, vc2 = self.v_c(o).squeeze(-1), self.v_c(o2).squeeze(-1)
            a_t, ret_t = gae(R["tumour"], vt, vt2, R["discount"], R["done"], lam)
            a_c, ret_c = gae(R["cost"], vc, vc2, R["discount"], R["done"], lam)
            g = self.gate(o)
            at_s, ac_s = standardise(a_t), standardise(a_c)
            out = {"adv_t": a_t, "adv_c": a_c, "ret_t": ret_t, "ret_c": ret_c, "gate": g, "v_t": vt, "v_c": vc}
            if not self.multi:
                out["adv"] = (1.0 - g) * at_s - g * ac_s
            else:
                out["adv_o"] = at_s
                out["adv_x"] = (1.0 - g) * standardise(R["a_c"].squeeze(-1) - R["a_c_mean"]) - g * ac_s
        return out

    def _surrogate(self, logp_new, logp_old, adv) -> tuple[torch.Tensor, float, float]:
        ratio = torch.exp(logp_new - logp_old)
        eps = self.cfg.clip_ratio
        loss = -torch.min(ratio * adv, ratio.clamp(1.0 - eps, 1.0 + eps) * adv).mean()
        with torch.no_grad():
            clipfrac = float(((ratio - 1.0).abs() > eps).float().mean())
            approx_kl = float((logp_old - logp_new).mean())
        return loss, clipfrac, approx_kl

    def _step(self, module, opt, loss) -> float:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_norm(module.parameters())
        nn.utils.clip_grad_norm_(module.parameters(), self.cfg.ppo_max_grad_norm)
        opt.step()
        return gn

    def update_rollout(self, rollout: list[dict], store) -> dict[str, float]:
        """One PPO update on a batch of complete episodes (transitions in time order)."""
        c = self.cfg
        if not self.phat_pretrained:
            self._phat_fit(store, 1000)
            self.phat_pretrained = True
        R = rollout_tensors(rollout)
        A = self.advantages(R)
        n = len(rollout)
        info: dict[str, float] = {"rollout_transitions": float(n), "gate_infeasible_frac": float(A["gate"].mean())}
        with torch.no_grad():
            for name, ret, v in (("t", A["ret_t"], A["v_t"]), ("c", A["ret_c"], A["v_c"])):
                info[f"v{name}_explained_var"] = float(1.0 - (ret - v).var() / (ret.var() + 1e-12))
        stats: dict[str, list[float]] = {}
        for _ in range(c.ppo_epochs):
            perm = self.mb_rng.permutation(n)
            for s in range(0, n, c.minibatch_size):
                idx = torch.as_tensor(perm[s:s + c.minibatch_size])
                o = R["obs"][idx]
                lp = self.log_probs(o, {k: R[k][idx] for k in R})
                if not self.multi:
                    loss, cf, kl = self._surrogate(lp["logp"], R["logp"][idx], A["adv"][idx])
                    if c.entropy_coef:
                        loss = loss - c.entropy_coef * self.pi.log_std.sum()
                    stats.setdefault("actor_grad_norm", []).append(self._step(self.pi, self.pi_opt, loss))
                    stats.setdefault("clipfrac", []).append(cf)
                    stats.setdefault("approx_kl", []).append(kl)
                else:
                    lx, cfx, klx = self._surrogate(lp["logp_x"], R["logp_x"][idx], A["adv_x"][idx])
                    lo, cfo, klo = self._surrogate(lp["logp_o"], R["logp_o"][idx], A["adv_o"][idx])
                    stats.setdefault("x_grad_norm", []).append(self._step(self.pi_x, self.pi_x_opt, lx))
                    stats.setdefault("o_grad_norm", []).append(self._step(self.pi_o, self.pi_o_opt, lo))
                    stats.setdefault("clipfrac_x", []).append(cfx)
                    stats.setdefault("clipfrac_o", []).append(cfo)
                    stats.setdefault("approx_kl_x", []).append(klx)
                    stats.setdefault("approx_kl_o", []).append(klo)
                vt_loss = F.mse_loss(self.v_t(o).squeeze(-1), A["ret_t"][idx])
                vc_loss = F.mse_loss(self.v_c(o).squeeze(-1), A["ret_c"][idx])
                self._step(self.v_t, self.v_t_opt, vt_loss)
                self._step(self.v_c, self.v_c_opt, vc_loss)
                stats.setdefault("vt_loss", []).append(float(vt_loss))
                stats.setdefault("vc_loss", []).append(float(vc_loss))
                self.updates += 1
            self.actor_updates += 1
        info["phat_loss"] = self._phat_fit(store, c.phat_steps_per_transition * n)
        info.update({k: float(np.mean(v)) for k, v in stats.items()})
        info["log_std"] = float(self.pi.log_std) if not self.multi else float(self.pi_x.log_std)
        if self.multi:
            info["log_std_o"] = float(self.pi_o.log_std)
            ceil = 50.0 * (R["a_c"] + 1.0)
            info.update(ceiling_mean=float(ceil.mean()), no_freedom_frac=float((ceil < 5.0).float().mean()))
        self.rollouts += 1
        return info

    @torch.no_grad()
    def decision_diagnostics(self, obs: np.ndarray, a: np.ndarray) -> dict[str, float]:
        o = self._t(obs)
        vc = float(self.v_c(o))
        p = float(self.phat_weeks(o)[0])
        return {"sc_phat_days": DAYS_PER_WEEK * p, "sc_vt": float(self.v_t(o)), "sc_vc": vc,
                "sc_pred_dsn_state": DAYS_PER_WEEK * (p + vc), "sc_state_infeasible": float(p + vc > self.budget_w)}

    # ---------------------------------------------------------------------------------------------- checkpoints
    def state_dict(self) -> dict[str, Any]:
        names = self._present(self._MODULES + self._OPTS)
        return {"format": CHECKPOINT_FORMAT, "sandbox": self.sandbox, "config": self.cfg.to_dict(), "seed": self.seed,
                "max_dose": self.max_dose, "observation_layout": self.layout.name,
                **{n: getattr(self, n).state_dict() for n in names}, "act_gen": self.act_gen.get_state(),
                "mb_rng": repr(self.mb_rng.bit_generator.state), "phat_rng": repr(self.phat_rng.bit_generator.state),
                "phat_pretrained": self.phat_pretrained, "updates": self.updates,
                "actor_updates": self.actor_updates, "rollouts": self.rollouts}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if st.get("format") != CHECKPOINT_FORMAT or st.get("sandbox") != self.sandbox:
            raise ValueError("checkpoint format or sandbox differs from this learner")
        for n in self._present(self._MODULES + self._OPTS):
            getattr(self, n).load_state_dict(st[n])
        self.act_gen.set_state(st["act_gen"])
        self.mb_rng.bit_generator.state = ast.literal_eval(st["mb_rng"])
        self.phat_rng.bit_generator.state = ast.literal_eval(st["phat_rng"])
        self.phat_pretrained = bool(st["phat_pretrained"])
        self.updates, self.actor_updates = int(st["updates"]), int(st["actor_updates"])
        self.rollouts = int(st["rollouts"])

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["extra"] = extra or {}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path
