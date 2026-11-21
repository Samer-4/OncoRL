"""Continuous-action learners for the OncoRL v2 dosing environment.

* ``TD3Learner``: single agent. The actor sees the joint (union) observation and outputs one normalised dose.
  The twin critics are Q(o, a). This is Fujimoto et al. 2018 (clipped double-Q, delayed policy updates,
  target-policy smoothing).
* ``MATD3Learner``: two deterministic actors. The oncology actor sees shared + oncology features; the toxicity
  actor sees shared + toxicity features. Centralised twin critics Q(o_joint, a_O, a_X, m), with m = hard-min of
  the raw proposals, i.e. the combiner output executed by the environment before the safety rules. Raw proposals
  are always critic inputs. m is a deterministic feature of them, supplied so that the critic does not have to
  learn the min non-linearity from data.

  Actor update. With both actions from the current actors,
  L = −mean Q1(o, a_O, a_X, m(a_O, a_X)) + β·gap. Under the combiners:
  * ``hard_min``: m = min(a_O, a_X). The non-binding actor gets gradient only through the critic's partial
    derivative in its raw input, which is ≈ 0 for a correct critic (the flat-gradient problem, logged as
    |∂Q/∂a| per actor);
  * ``softmin_st``: the same forward value, with log-sum-exp gradient shares (``combiner.softmin_st``);
  * ``*_gap``: adds β·((a_O − a_X)/2)².

  The joint backward pass gives each actor the gradient of Q with respect to its own action, with the partner's
  action at its current policy value. That equals separate per-actor updates with the partner's action detached.
* ``SequentialMATD3Learner`` (added 2026-11-15, experimental): toxicity-led sequential coordination. The toxicity
  actor proposes a reference dose; the oncology actor, conditioned on that proposal, adds a bounded adjustment; the
  critics see only the combined (executed) request. Equations and gradient pathways are in its docstring.

Reward: r = tumour − λ[config]·cost, formed from stored components with the current λ vector. The TD target is
y = r + discount·(1 − done)·min_i Q'_i(o', a'), with discount = γ^{Δt/21 d} per transition. With
``agent.n_step`` = n > 1 the replay stores n-step sums of the components, the product of the n per-transition
discounts, the done flag after n steps and o' = o_{t+n} (``oncorl.v2rl.buffer.NStepReplay``), so the same line is
the n-step target; the learners themselves are unchanged.
"""

from __future__ import annotations

import copy
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from oncorl.agents.networks import mlp
from oncorl.agents.td3 import _frozen, soft_update
from oncorl.v2rl.combiner import gap_penalty, hard_min, softmin_st, temperature_normalised
from oncorl.v2rl.config import AgentSpec
from oncorl.v2rl.env import obs_layout

CHECKPOINT_VERSION = 1


class _Actor(nn.Module):
    def __init__(self, obs_index: np.ndarray, hidden: tuple[int, ...]):
        super().__init__()
        self.register_buffer("index", torch.as_tensor(obs_index, dtype=torch.long))
        self.net = mlp(len(obs_index), 1, hidden)

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(joint_obs.index_select(-1, self.index)))


class _ConditionalActor(nn.Module):
    """Deterministic actor on its own observation slice PLUS a conditioning vector (here: the partner's proposal)."""

    def __init__(self, obs_index: np.ndarray, cond_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.register_buffer("index", torch.as_tensor(obs_index, dtype=torch.long))
        self.cond_dim = int(cond_dim)
        self.net = mlp(len(obs_index) + self.cond_dim, 1, hidden)

    def forward(self, joint_obs: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([joint_obs.index_select(-1, self.index), cond], dim=-1)))


class _Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = mlp(in_dim, 1, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _check_finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        raise FloatingPointError(f"non-finite {name}")


def _grad_norm(params) -> float:
    g = [p.grad.detach().flatten() for p in params if p.grad is not None]
    return float(torch.cat(g).norm()) if g else 0.0


class _Learner:
    n_actions: int
    actor_names: tuple[str, ...]
    actor_indices: tuple[np.ndarray, ...]

    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        self.spec, self.seed, self.max_dose = spec, int(seed), float(max_dose)
        self.device = torch.device(device)
        self.layout = obs_layout(spec.observation)  # joint observation layout (base = original 27 features)
        self.obs_dim = self.layout.dim
        self.actor_indices = self._actor_indices()
        h = spec.hidden_sizes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.actors = self._make_actors(h).to(self.device)
            self.critic1 = _Critic(self.critic_in_dim, h).to(self.device)
            self.critic2 = _Critic(self.critic_in_dim, h).to(self.device)
        self.actors_t = copy.deepcopy(self.actors).requires_grad_(False)
        self.critic1_t = copy.deepcopy(self.critic1).requires_grad_(False)
        self.critic2_t = copy.deepcopy(self.critic2).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=spec.actor_lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=spec.critic_lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=spec.critic_lr)
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.seed + 101)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(17,)))
        self.updates = 0
        self.actor_updates = 0

    # ------------------------------------------------------------------ to override
    def _actor_indices(self) -> tuple[np.ndarray, ...]:
        raise NotImplementedError

    def _make_actors(self, hidden: tuple[int, ...]) -> nn.ModuleList:
        return nn.ModuleList([_Actor(idx, hidden) for idx in self.actor_indices])

    @property
    def critic_in_dim(self) -> int:
        raise NotImplementedError

    def critic_input(self, obs: torch.Tensor, acts: torch.Tensor, combine: str = "hard_min") -> torch.Tensor:
        raise NotImplementedError

    def actor_extra_loss(self, acts: torch.Tensor) -> torch.Tensor:
        return acts.new_zeros(())

    # ------------------------------------------------------------------ acting
    def actions(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        nets = self.actors_t if target else self.actors
        return torch.cat([a(obs) for a in nets], dim=-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=self.device)
        a = self.actions(o).cpu().numpy()[0]
        if explore and self.spec.exploration_noise > 0:
            a = a + self.np_rng.normal(0.0, self.spec.exploration_noise, size=a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def random_action(self) -> np.ndarray:
        return self.np_rng.uniform(-1.0, 1.0, size=self.n_actions).astype(np.float32)

    def to_dose(self, a: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(a, np.float64) + 1.0) * 0.5 * self.max_dose, 0.0, self.max_dose)

    # ------------------------------------------------------------------ learning
    def update(self, batch: dict[str, np.ndarray], lam: np.ndarray) -> dict[str, float]:
        s = self.spec
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        lam_t = torch.as_tensor(np.asarray(lam, np.float32), device=self.device)[T["config"]].unsqueeze(-1)
        reward = T["tumour"] - lam_t * T["cost"]
        with torch.no_grad():
            na = self._smoothed_target_actions(T["next_obs"])
            x_next = self.critic_input(T["next_obs"], na)
            tq = torch.min(self.critic1_t(x_next), self.critic2_t(x_next))
            y = reward + T["discount"] * (1.0 - T["done"]) * tq
        x = self.critic_input(T["obs"], T["actions"])
        info: dict[str, float] = {}
        for i, (crit, opt) in enumerate(((self.critic1, self.critic1_opt), (self.critic2, self.critic2_opt)), 1):
            q = crit(x)
            loss = F.mse_loss(q, y)
            _check_finite(f"critic{i} loss", loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            info[f"critic{i}_grad_norm"] = float(nn.utils.clip_grad_norm_(crit.parameters(), s.grad_clip))
            opt.step()
            info[f"critic{i}_loss"] = float(loss)
            info[f"q{i}_mean"] = float(q.mean())
        info["target_mean"] = float(y.mean())
        info["reward_mean"] = float(reward.mean())
        self.updates += 1
        if self.updates % s.policy_delay == 0:
            info.update(self._actor_step(T["obs"]))
            soft_update(self.actors_t, self.actors, s.tau)
            soft_update(self.critic1_t, self.critic1, s.tau)
            soft_update(self.critic2_t, self.critic2, s.tau)
            self.actor_updates += 1
        return info

    def _smoothed_target_actions(self, next_obs: torch.Tensor) -> torch.Tensor:
        """TD3 target-policy smoothing: clip(pi'(o') + clip(N(0, sigma^2), +-c), -1, 1). Called under no_grad."""
        s = self.spec
        na = self.actions(next_obs, target=True)
        noise = (torch.randn(na.shape, generator=self.torch_gen, device=self.device) * s.policy_noise).clamp(
            -s.noise_clip, s.noise_clip)
        return (na + noise).clamp(-1.0, 1.0)

    def _actor_step(self, obs: torch.Tensor) -> dict[str, float]:
        s = self.spec
        info: dict[str, float] = {}
        with _frozen(self.critic1):
            acts = self.actions(obs)
            acts_leaf = acts.detach().requires_grad_(True)  # diagnostic copy for dQ/da per actor
            q_diag = self.critic1(self.critic_input(obs, acts_leaf, combine=self.actor_combine))
            dq = torch.autograd.grad(q_diag.sum(), acts_leaf)[0]
            for j, name in enumerate(self.actor_names):
                info[f"dq_da_{name}"] = float(dq[:, j].abs().mean())
            if self.n_actions == 2:  # split by which proposal binds under the hard-min
                onc_binds = acts_leaf[:, 0] < acts_leaf[:, 1]
                info["frac_oncology_binding"] = float(onc_binds.float().mean())
                for j, name in enumerate(self.actor_names):
                    binds = onc_binds if j == 0 else ~onc_binds
                    for tag, mask in (("binding", binds), ("nonbinding", ~binds)):
                        info[f"dq_da_{name}_{tag}"] = float(dq[mask, j].abs().mean()) if mask.any() else float("nan")
            q = self.critic1(self.critic_input(obs, acts, combine=self.actor_combine))
            extra = self.actor_extra_loss(acts)
            loss = -q.mean() + extra
            _check_finite("actor loss", loss)
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            for name, actor in zip(self.actor_names, self.actors):
                info[f"actor_grad_norm_{name}"] = _grad_norm(actor.parameters())
            nn.utils.clip_grad_norm_(self.actors.parameters(), s.grad_clip)
            self.actor_opt.step()
        info["actor_loss"] = float(loss)
        info["actor_extra_loss"] = float(extra)
        for j, name in enumerate(self.actor_names):
            info[f"act_mean_{name}"] = float(acts[:, j].mean())
            info[f"act_sat_low_{name}"] = float((acts[:, j] < -0.98).float().mean())
            info[f"act_sat_high_{name}"] = float((acts[:, j] > 0.98).float().mean())
        return info

    actor_combine = "hard_min"

    # ------------------------------------------------------------------ checks and checkpoints
    def parameters_finite(self) -> bool:
        mods = (self.actors, self.critic1, self.critic2, self.actors_t, self.critic1_t, self.critic2_t)
        return all(torch.isfinite(p).all() for m in mods for p in m.parameters())

    def state_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        spec = asdict(self.spec)
        spec["hidden_sizes"] = list(self.spec.hidden_sizes)
        return {
            "version": CHECKPOINT_VERSION, "kind": type(self).__name__, "spec": spec, "seed": self.seed,
            "max_dose": self.max_dose,
            **{k: getattr(self, k).state_dict() for k in ("actors", "critic1", "critic2", "actors_t", "critic1_t",
                                                           "critic2_t", "actor_opt", "critic1_opt", "critic2_opt")},
            "updates": self.updates, "actor_updates": self.actor_updates,
            "torch_gen": self.torch_gen.get_state(), "np_rng": repr(self.np_rng.bit_generator.state),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        import ast

        if st.get("version") != CHECKPOINT_VERSION or st.get("kind") != type(self).__name__:
            raise ValueError("checkpoint incompatible with this learner")
        for k in ("actors", "critic1", "critic2", "actors_t", "critic1_t", "critic2_t", "actor_opt", "critic1_opt",
                  "critic2_opt"):
            getattr(self, k).load_state_dict(st[k])
        self.updates, self.actor_updates = int(st["updates"]), int(st["actor_updates"])
        self.torch_gen.set_state(st["torch_gen"].cpu())
        self.np_rng.bit_generator.state = ast.literal_eval(st["np_rng"])

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["extra"] = extra or {}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path


class TD3Learner(_Learner):
    n_actions = 1
    actor_names = ("dose",)

    def _actor_indices(self):
        return (np.arange(self.obs_dim),)  # the single actor sees the union of both actors' features

    @property
    def critic_in_dim(self) -> int:
        return self.obs_dim + 1

    def critic_input(self, obs, acts, combine="hard_min"):
        return torch.cat([obs, acts], dim=-1)


class MATD3Learner(_Learner):
    n_actions = 2
    actor_names = ("oncology", "toxicity")

    def _actor_indices(self):
        return (self.layout.oncology_index, self.layout.toxicity_index)

    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        super().__init__(spec, seed, max_dose, device)
        self.temperature = temperature_normalised(spec.softmin_temperature_mg, max_dose)
        self.actor_combine = "softmin_st" if spec.combiner.startswith("softmin") else "hard_min"
        self.gap_coef = spec.gap_coef if spec.combiner.endswith("_gap") else 0.0

    @property
    def critic_in_dim(self) -> int:
        return self.obs_dim + (1 if self.spec.critic_input == "executed" else 3)

    def critic_input(self, obs, acts, combine="hard_min"):
        a_o, a_x = acts[:, :1], acts[:, 1:2]
        m = softmin_st(a_o, a_x, self.temperature) if combine == "softmin_st" else hard_min(a_o, a_x)
        if self.spec.critic_input == "executed":
            # Executed-dose critic: Q(o, m) with m = min(a_O, a_X), exactly the request the environment executes.
            # Gradients: dQ/da_O = Q_m * 1[a_O < a_X], dQ/da_X = Q_m * 1[a_X < a_O]; at a tie torch assigns
            # Q_m / 2 to each (an element of the Clarke subdifferential; it equals the central finite difference).
            return torch.cat([obs, m], dim=-1)
        return torch.cat([obs, a_o, a_x, m], dim=-1)

    def actor_extra_loss(self, acts):
        if self.gap_coef == 0.0:
            return acts.new_zeros(())
        return self.gap_coef * gap_penalty(acts[:, :1], acts[:, 1:2])


class SequentialMATD3Learner(_Learner):
    """Sequential (toxicity-led) coordinated MATD3: the oncology actor adjusts the toxicity actor's proposal.

    Normalised actions, each in [-1, 1]; the stored action vector is a = (a_O, a_X):

      a_X = π_X(o_X)                        toxicity actor -> reference dose D_tox = 50 (a_X + 1) ∈ [0, 100] mg/m²
      c   = (a_X + 1) / 2 = D_tox / 100     conditioning input: the toxicity actor's CURRENT proposal, normalised
      a_O = π_O(o_O, c)                     oncology actor -> adjustment ΔD = R a_O ∈ [-R, +R] mg/m² (R = seq_adjust_mg)
      m   = clamp(a_X + k a_O, -1, 1),  k = R / 50    <=>   D_req = clip(D_tox + ΔD, 0, 100) = 50 (m + 1)

    The environment receives D_req as a single request and applies its mandatory hold rules unchanged (measured visit
    ANC < 1.5 -> no dose; request < 5 mg/m² -> hold). o_X and o_O are the unchanged toxicity and oncology partitions.

    Critics (executed-dose critic, as the existing ``critic_input=executed`` MATD3): Q_i(o, m). The independent
    proposals never enter the critic.
      target  y = r + γ^{Δt/21} (1 - done) min_i Q'_i(o', m'),  m' from the TARGET actors with sequential smoothing:
              a_X' = clip(π'_X(o') + ε_X, -1, 1),  a_O' = clip(π'_O(o', (a_X' + 1)/2) + ε_O, -1, 1),
              ε ~ clip(N(0, σ_pol²), ±noise_clip).
    Actor loss (one joint Adam step every ``policy_delay`` critic updates, critic 1 frozen):
      L(θ_X, θ_O) = - mean_batch Q_1(o, m(o; θ_X, θ_O)),   with a_X = π_X(o; θ_X), a_O = π_O(o, (a_X + 1)/2; θ_O)
    The proposal c is NOT detached, so with Q_m = ∂Q_1/∂m and I = 1[|a_X + k a_O| < 1] (the clip is inactive):
      ∂L/∂θ_O = - Q_m · I · k · ∂a_O/∂θ_O
      ∂L/∂θ_X = - Q_m · I · (1 + k ∂a_O/∂a_X) · ∂a_X/∂θ_X        direct path + path through the oncology response
    where ∂a_O/∂a_X = ½ ∂π_O/∂c. Both gradients are exactly zero while the request is clipped at 0 or 100 mg/m², and
    a saturated tanh attenuates them. The hold rules act on the request after the actors, so no hold enters the actor
    pathway; in hold states the critic can only learn that the request does not matter (diagnosed, not masked).
    Exploration: the oncology actor observes the toxicity actor's actual (noisy) proposal:
      a_X = clip(π_X(o_X) + ε_X, -1, 1),  a_O = clip(π_O(o_O, (a_X + 1)/2) + ε_O, -1, 1),  ε ~ N(0, σ_expl²).
    """

    n_actions = 2
    actor_names = ("oncology", "toxicity")
    actor_combine = "sequential"

    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        self.adjust_mg = float(spec.seq_adjust_mg)
        self.k = self.adjust_mg / (0.5 * float(max_dose))  # adjustment bound in normalised action units
        super().__init__(spec, seed, max_dose, device)

    def _actor_indices(self):
        return (self.layout.oncology_index, self.layout.toxicity_index)

    def _make_actors(self, hidden) -> nn.ModuleList:
        onc_idx, tox_idx = self.actor_indices
        return nn.ModuleList([_ConditionalActor(onc_idx, 1, hidden), _Actor(tox_idx, hidden)])

    @property
    def critic_in_dim(self) -> int:
        return self.obs_dim + 1

    # ---------------------------------------------------------------- composition
    def executed(self, acts: torch.Tensor) -> torch.Tensor:
        """Normalised executed request m = clamp(a_X + k a_O, -1, 1)."""
        return (acts[:, 1:2] + self.k * acts[:, :1]).clamp(-1.0, 1.0)

    def critic_input(self, obs, acts, combine="sequential"):
        return torch.cat([obs, self.executed(acts)], dim=-1)

    def actions(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        nets = self.actors_t if target else self.actors
        a_x = nets[1](obs)
        a_o = nets[0](obs, 0.5 * (a_x + 1.0))
        return torch.cat([a_o, a_x], dim=-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=self.device)
        if explore and self.spec.exploration_noise > 0:
            eps = self.np_rng.normal(0.0, self.spec.exploration_noise, size=2)
        else:
            eps = np.zeros(2)
        a_x = np.float32(np.clip(float(self.actors[1](o)[0, 0]) + eps[1], -1.0, 1.0))
        cond = torch.full((1, 1), 0.5 * (float(a_x) + 1.0), dtype=torch.float32, device=self.device)
        a_o = np.float32(np.clip(float(self.actors[0](o, cond)[0, 0]) + eps[0], -1.0, 1.0))
        return np.array([a_o, a_x], dtype=np.float32)

    def to_dose(self, a: np.ndarray) -> np.ndarray:
        """The requested dose D_req = clip(D_tox + ΔD, 0, max_dose) (one value per action vector)."""
        a = np.asarray(a, np.float64)
        d = 0.5 * self.max_dose * (a[..., 1] + 1.0) + self.adjust_mg * a[..., 0]
        return np.atleast_1d(np.clip(d, 0.0, self.max_dose))

    def composition(self, a: np.ndarray) -> dict[str, float]:
        a = np.asarray(a, np.float64)
        d_tox = 0.5 * self.max_dose * (a[1] + 1.0)
        d_adj = self.adjust_mg * a[0]
        return {"d_tox": d_tox, "d_adj": d_adj, "d_req": float(np.clip(d_tox + d_adj, 0.0, self.max_dose))}

    # ---------------------------------------------------------------- learning
    def _smoothed_target_actions(self, next_obs: torch.Tensor) -> torch.Tensor:
        s = self.spec
        noise = (torch.randn((next_obs.shape[0], 2), generator=self.torch_gen, device=self.device)
                 * s.policy_noise).clamp(-s.noise_clip, s.noise_clip)
        a_x = (self.actors_t[1](next_obs) + noise[:, 1:2]).clamp(-1.0, 1.0)
        a_o = (self.actors_t[0](next_obs, 0.5 * (a_x + 1.0)) + noise[:, :1]).clamp(-1.0, 1.0)
        return torch.cat([a_o, a_x], dim=-1)

    def gradient_terms(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-state terms of the actor gradient (diagnostics; no parameter is changed)."""
        with torch.no_grad():
            a_x0 = self.actors[1](obs)
        a_x = a_x0.clone().requires_grad_(True)
        a_o_resp = self.actors[0](obs, 0.5 * (a_x + 1.0))
        (resp,) = torch.autograd.grad(a_o_resp.sum(), (a_x,))  # ∂a_O/∂a_X (through the conditioning input)
        a_o = a_o_resp.detach()
        raw = a_x0 + self.k * a_o
        m = raw.clamp(-1.0, 1.0).requires_grad_(True)
        with _frozen(self.critic1):
            (q_m,) = torch.autograd.grad(self.critic1(torch.cat([obs, m], -1)).sum(), (m,))
        interior = (raw.abs() < 1.0).to(raw.dtype)
        return {"a_o": a_o[:, 0], "a_x": a_x0[:, 0], "raw": raw[:, 0], "q_m": q_m[:, 0], "interior": interior[:, 0],
                "resp": resp[:, 0], "g_o": (q_m * interior * self.k)[:, 0],
                "g_x": (q_m * interior * (1.0 + self.k * resp))[:, 0]}

    def _actor_step(self, obs: torch.Tensor) -> dict[str, float]:
        s = self.spec
        t = self.gradient_terms(obs)
        info = {"dq_dm": float(t["q_m"].abs().mean()), "dq_da_oncology": float(t["g_o"].abs().mean()),
                "dq_da_toxicity": float(t["g_x"].abs().mean()),
                "dq_da_toxicity_direct": float((t["q_m"] * t["interior"]).abs().mean()),
                "onc_response_mg_per_mg": float((self.k * t["resp"]).mean()),
                "frac_clip_high": float((t["raw"] > 1.0).float().mean()),
                "frac_clip_low": float((t["raw"] < -1.0).float().mean()),
                "frac_onc_increase": float((t["a_o"] > 0).float().mean()),
                "mean_adjust_mg": float(t["a_o"].mean() * self.adjust_mg),
                "mean_abs_adjust_mg": float(t["a_o"].abs().mean() * self.adjust_mg)}
        with _frozen(self.critic1):
            acts = self.actions(obs)  # conditional path attached: a_O depends on a_X
            q = self.critic1(self.critic_input(obs, acts))
            loss = -q.mean()
            _check_finite("actor loss", loss)
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            for name, actor in zip(self.actor_names, self.actors):
                info[f"actor_grad_norm_{name}"] = _grad_norm(actor.parameters())
            nn.utils.clip_grad_norm_(self.actors.parameters(), s.grad_clip)
            self.actor_opt.step()
        info["actor_loss"] = float(loss)
        info["actor_extra_loss"] = 0.0
        for j, name in enumerate(self.actor_names):
            info[f"act_mean_{name}"] = float(acts[:, j].mean())
            info[f"act_sat_low_{name}"] = float((acts[:, j] < -0.98).float().mean())
            info[f"act_sat_high_{name}"] = float((acts[:, j] > 0.98).float().mean())
        return info


class SequentialBoundedMATD3Learner(SequentialMATD3Learner):
    """Sequential coordinated MATD3 with a HEADROOM-SCALED adjustment (added 2026-11-15; ``agent.type =
    matd3_seq_bounded``). Identical to ``SequentialMATD3Learner`` except the composition of the two actors' outputs.

    Old composition: D_req = clip(D_tox + R a_O, 0, 100). On the set {D_tox + R a_O > 100} (or < 0) the request is
    constant, so BOTH actors receive exactly zero gradient there; the n = 3 study showed whole batches can enter
    that set and never leave it.

    New composition (normalised units, a_X, a_O in (-1, 1), k = R / 50, D = 50 (m + 1)):
        r_up = min(k, 1 - a_X),   r_down = min(k, 1 + a_X)        (available headroom, capped at the +-R bound)
        m = a_X + a_O r_up    if a_O >= 0
        m = a_X + a_O r_down  if a_O <  0
    Hence m in [-1, 1] by construction (no clamp in the training path), |D_req - D_tox| <= R, and for
    20 <= D_tox <= 80 mg/m^2 the map is exactly the old one (D_tox + R a_O). It is continuous and piecewise linear in
    (a_X, a_O), with
        dm/da_O = r_up or r_down  (> 0 whenever |a_X| < 1),
        dm/da_X = 1, or 1 - a_O when a_O > 0 and a_X > 1 - k, or 1 + a_O when a_O < 0 and a_X < k - 1  (> 0 when
        |a_O| < 1),
    so the request is strictly increasing in both actors everywhere in the open action box: there is no
    zero-gradient plateau. Gradients still shrink near the physical bounds (headroom -> 0) and through tanh
    saturation of either actor (exactly 0 in float32 for pre-activations beyond ~9); those regions are measured,
    not assumed away. Holds are unchanged: the environment applies the mandatory ANC hold and treats requests below
    the minimum administered dose as holds, as before.
    """

    actor_combine = "sequential_bounded"

    def executed(self, acts: torch.Tensor) -> torch.Tensor:
        a_o, a_x = acts[:, :1], acts[:, 1:2]
        r_up = torch.minimum(torch.full_like(a_x, self.k), 1.0 - a_x)
        r_down = torch.minimum(torch.full_like(a_x, self.k), 1.0 + a_x)
        return a_x + torch.where(a_o >= 0, a_o * r_up, a_o * r_down)

    def to_dose(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float64)
        d_tox = 0.5 * self.max_dose * (a[..., 1] + 1.0)
        up = np.minimum(self.adjust_mg, self.max_dose - d_tox)
        down = np.minimum(self.adjust_mg, d_tox)
        d = d_tox + np.where(a[..., 0] >= 0, a[..., 0] * up, a[..., 0] * down)
        # execution-only guard against floating-point rounding; never part of the differentiable path
        return np.atleast_1d(np.clip(d, 0.0, self.max_dose))

    def composition(self, a: np.ndarray) -> dict[str, float]:
        a = np.asarray(a, np.float64)
        d_tox = 0.5 * self.max_dose * (a[1] + 1.0)
        up, down = min(self.adjust_mg, self.max_dose - d_tox), min(self.adjust_mg, d_tox)
        d_adj = a[0] * (up if a[0] >= 0 else down)
        return {"d_tox": d_tox, "d_adj": d_adj, "d_adj_nominal": self.adjust_mg * a[0],
                "d_req": float(np.clip(d_tox + d_adj, 0.0, self.max_dose)), "headroom_up": up, "headroom_down": down}

    def gradient_terms(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-state actor-gradient terms (diagnostics). g_x is the TOTAL derivative of Q1 with respect to a_X
        (direct path plus the path through the oncology actor's response), g_o the partial with respect to a_O."""
        with torch.no_grad():
            a_x0 = self.actors[1](obs)
        a_x = a_x0.clone().requires_grad_(True)
        a_o_resp = self.actors[0](obs, 0.5 * (a_x + 1.0))
        (resp,) = torch.autograd.grad(a_o_resp.sum(), (a_x,), retain_graph=False)
        a_o_leaf = a_o_resp.detach().requires_grad_(True)
        a_x_leaf = a_x0.clone().requires_grad_(True)
        m = self.executed(torch.cat([a_o_leaf, a_x_leaf], -1))
        m_leaf = m.detach().requires_grad_(True)
        with _frozen(self.critic1):
            (q_m,) = torch.autograd.grad(self.critic1(torch.cat([obs, m_leaf], -1)).sum(), (m_leaf,))
        dm_do, dm_dx = torch.autograd.grad(m.sum(), (a_o_leaf, a_x_leaf))
        return {"a_o": a_o_leaf.detach()[:, 0], "a_x": a_x0[:, 0], "m": m.detach()[:, 0], "q_m": q_m[:, 0],
                "dm_do": dm_do[:, 0], "dm_dx": dm_dx[:, 0], "resp": resp[:, 0],
                "g_o": (q_m * dm_do)[:, 0], "g_x": (q_m * (dm_dx + dm_do * resp))[:, 0]}

    def _preactivations(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            onc, tox = self.actors
            u_x = tox.net(obs.index_select(-1, tox.index))
            c = 0.5 * (torch.tanh(u_x) + 1.0)
            u_o = onc.net(torch.cat([obs.index_select(-1, onc.index), c], -1))
        return u_o[:, 0], u_x[:, 0]

    def _actor_step(self, obs: torch.Tensor) -> dict[str, float]:
        s = self.spec
        t = self.gradient_terms(obs)
        u_o, u_x = self._preactivations(obs)
        dose = 50.0 * (t["m"] + 1.0)
        d_tox = 50.0 * (t["a_x"] + 1.0)
        info = {"dq_dm": float(t["q_m"].abs().mean()), "dq_da_oncology": float(t["g_o"].abs().mean()),
                "dq_da_toxicity": float(t["g_x"].abs().mean()),
                "frac_zero_grad_oncology": float((t["g_o"] == 0).float().mean()),
                "frac_zero_grad_toxicity": float((t["g_x"] == 0).float().mean()),
                "min_dm_do": float(t["dm_do"].min()), "min_dm_dx": float(t["dm_dx"].min()),
                "onc_response_mg_per_mg": float((self.k * t["resp"]).mean()),
                "mean_request_mg": float(dose.mean()), "mean_tox_proposal_mg": float(d_tox.mean()),
                "mean_adjust_mg": float((dose - d_tox).mean()),
                "frac_request_ge99": float((dose >= 99.0).float().mean()),
                "frac_request_le1": float((dose <= 1.0).float().mean()),
                "frac_request_lt5": float((dose < 5.0).float().mean()),
                "frac_onc_induced_hold": float(((dose < 5.0) & (d_tox >= 5.0)).float().mean()),
                "frac_onc_increase": float((t["a_o"] > 0).float().mean()),
                "preact_abs_mean_toxicity": float(u_x.abs().mean()), "preact_abs_max_toxicity": float(u_x.abs().max()),
                "preact_abs_mean_oncology": float(u_o.abs().mean()), "preact_abs_max_oncology": float(u_o.abs().max()),
                "frac_preact_gt5_toxicity": float((u_x.abs() > 5).float().mean()),
                "frac_preact_gt5_oncology": float((u_o.abs() > 5).float().mean())}
        with _frozen(self.critic1):
            acts = self.actions(obs)
            q = self.critic1(self.critic_input(obs, acts))
            loss = -q.mean()
            _check_finite("actor loss", loss)
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            for name, actor in zip(self.actor_names, self.actors):
                info[f"actor_grad_norm_{name}"] = _grad_norm(actor.parameters())
            nn.utils.clip_grad_norm_(self.actors.parameters(), s.grad_clip)
            self.actor_opt.step()
        qd = q.detach()[:, 0]
        info.update(actor_loss=float(loss), actor_extra_loss=0.0, q_policy_mean=float(qd.mean()),
                    q_policy_std=float(qd.std()), q_policy_p05=float(torch.quantile(qd, 0.05)),
                    q_policy_p95=float(torch.quantile(qd, 0.95)))
        for j, name in enumerate(self.actor_names):
            info[f"act_mean_{name}"] = float(acts[:, j].mean())
            info[f"act_sat_low_{name}"] = float((acts[:, j] < -0.98).float().mean())
            info[f"act_sat_high_{name}"] = float((acts[:, j] > 0.98).float().mean())
            info[f"act_sat999_{name}"] = float((acts[:, j].abs() > 0.999).float().mean())
        return info


# ---------------------------------------------------------------------------------------------------------------
# Structured dose-effect critics (added 2026-11-16; approved design; validated offline in
# scripts/v2rl_structured_critic.py, docs/v2_rl_structured_critic.md). The existing learners above are unchanged.
#
#   Q(s, a) = V(s) + g(s, a) - g(s, a_ref(s)),   V(s) = Qbase(s, a_ref(s)) (the original critic network),
#   g(s, a) = u(s) a + v(s) a^2,                  (u, v) = W phi(s) + b, phi = standardised observation,
#   a_ref   = last administered dose (observation last_dose_frac) if has_dosed, else ref_default_mg.
#
# The TD target and the twin minimum are those of the original learners (n = 1). The Bellman MSE is divided by an
# EMA of the target variance (Adam is scale-invariant, so on its own this leaves the update direction unchanged).
# This fixes its weight relative to the class-balanced counterfactual dose-difference loss, as validated offline.
# Counterfactual states are collected by the training loop (oncorl.v2rl.train) from snapshots of its own episodes,
# with the current deterministic policy as the continuation. They are critic targets only.
# ---------------------------------------------------------------------------------------------------------------
from oncorl.v2rl.counterfactual import CounterfactualStore, rng_state, set_rng_state  # noqa: E402


class DoseEffectHead(nn.Module):
    """g(s, a) = u(s) a + v(s) a^2; (u, v) linear in the standardised observation; zero-initialised; no sign
    constraint. ``mu``/``sd`` are set once from the warm-up replay buffer (observation statistics only)."""

    def __init__(self, obs_dim: int):
        super().__init__()
        self.lin = nn.Linear(obs_dim, 2)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.register_buffer("mu", torch.zeros(obs_dim))
        self.register_buffer("sd", torch.ones(obs_dim))

    def coef(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        uv = self.lin((obs - self.mu) / self.sd)
        return uv[:, :1], uv[:, 1:2]

    def forward(self, obs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        u, v = self.coef(obs)
        return u * a + v * a * a


class StructuredCritic(nn.Module):
    """Q(s, a) = Qbase(s, a_ref) + g(s, a) - g(s, a_ref); the input is the original cat(observation, action)."""

    def __init__(self, base: nn.Module, obs_dim: int, i_last: int, i_has: int, a_default: float):
        super().__init__()
        self.base, self.head = base, DoseEffectHead(obs_dim)
        self.i_last, self.i_has, self.a_default = int(i_last), int(i_has), float(a_default)

    def ref_action(self, obs: torch.Tensor) -> torch.Tensor:
        has = obs[:, self.i_has:self.i_has + 1] > 0.5
        return torch.where(has, 2.0 * obs[:, self.i_last:self.i_last + 1] - 1.0,
                           torch.full_like(obs[:, :1], self.a_default))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        obs, a = x[:, :-1], x[:, -1:]
        ar = self.ref_action(obs)
        return self.base(torch.cat([obs, ar], -1)) + self.head(obs, a) - self.head(obs, ar)


class _StructuredCriticMixin:
    """Replaces the twin critics (and their targets and optimisers) by structured critics. The base networks keep
    the original initialisation for the seed. Adds the counterfactual store and loss."""

    def _init_structured(self) -> None:
        s, f = self.spec, list(self.layout.features)
        a_def = s.ref_default_mg / (0.5 * self.max_dose) - 1.0
        mk = lambda base: StructuredCritic(base, self.obs_dim, f.index("last_dose_frac"), f.index("has_dosed"),  # noqa: E731
                                           a_def).to(self.device)
        self.critic1, self.critic2 = mk(self.critic1), mk(self.critic2)
        self.critic1_t = copy.deepcopy(self.critic1).requires_grad_(False)
        self.critic2_t = copy.deepcopy(self.critic2).requires_grad_(False)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=s.critic_lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=s.critic_lr)
        self.cf_store = CounterfactualStore(s.cf_buffer_states, self.obs_dim)
        self.cf_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(29,)))
        self.cf_scale, self.var_y, self.stats_set = 1.0, None, False

    def on_learning_start(self, buffer) -> None:
        """Freeze the head's observation standardisation from the warm-up replay (observations only)."""
        obs = np.asarray(buffer.obs[:len(buffer)], np.float32)
        mu, sd = torch.as_tensor(obs.mean(0)), torch.as_tensor(obs.std(0) + 1e-6)
        for c in (self.critic1, self.critic2, self.critic1_t, self.critic2_t):
            c.head.mu.copy_(mu)
            c.head.sd.copy_(sd)
        self.stats_set = True

    def cf_add(self, obs, doses, g_tumour, g_cost, config: int, env_steps: int, lam: np.ndarray) -> None:
        self.cf_store.add(obs, doses, g_tumour, g_cost, config, env_steps)
        self.cf_scale = self.cf_store.pair_scale(np.asarray(lam), self.spec.cf_material)

    def update(self, batch: dict[str, np.ndarray], lam: np.ndarray) -> dict[str, float]:
        s = self.spec
        T = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        lam_t = torch.as_tensor(np.asarray(lam, np.float32), device=self.device)[T["config"]].unsqueeze(-1)
        reward = T["tumour"] - lam_t * T["cost"]
        with torch.no_grad():
            na = self._smoothed_target_actions(T["next_obs"])
            x_next = self.critic_input(T["next_obs"], na)
            tq = torch.min(self.critic1_t(x_next), self.critic2_t(x_next))
            y = reward + T["discount"] * (1.0 - T["done"]) * tq
            vy = float(y.var()) + 1e-8
            self.var_y = vy if self.var_y is None else 0.99 * self.var_y + 0.01 * vy
        x = self.critic_input(T["obs"], T["actions"])
        cf = (self.cf_store.minibatch(self.cf_rng, s.cf_batch_states, np.asarray(lam), s.cf_material)
              if len(self.cf_store) >= s.cf_min_states else None)
        if cf is not None:
            cx = torch.cat([torch.as_tensor(cf["obs"]), torch.as_tensor(cf["a"])], -1).to(self.device)
            ci, cj = torch.as_tensor(cf["i"]), torch.as_tensor(cf["j"])
            cdg, cw = torch.as_tensor(cf["dg"]), torch.as_tensor(cf["w"])
        info: dict[str, float] = {"cf_loss1": float("nan"), "cf_loss2": float("nan")}  # constant log columns
        for i, (crit, opt) in enumerate(((self.critic1, self.critic1_opt), (self.critic2, self.critic2_opt)), 1):
            q = crit(x)
            l_bell = F.mse_loss(q, y)
            loss = l_bell / self.var_y + s.head_l2 * crit.head.lin.weight.pow(2).sum()
            if cf is not None:
                qc = crit(cx)[:, 0]
                r = (qc[cj] - qc[ci] - cdg) / self.cf_scale
                l_cf = (cw * F.smooth_l1_loss(r, torch.zeros_like(r), beta=s.cf_huber_beta, reduction="none")).sum()
                loss = loss + s.cf_weight * l_cf
                info[f"cf_loss{i}"] = float(l_cf)
            _check_finite(f"critic{i} loss", loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            info[f"critic{i}_grad_norm"] = float(nn.utils.clip_grad_norm_(crit.parameters(), s.grad_clip))
            opt.step()
            info[f"critic{i}_loss"] = float(l_bell)
            info[f"q{i}_mean"] = float(q.mean())
        with torch.no_grad():
            u, v = self.critic1.head.coef(T["obs"])
        info.update(target_mean=float(y.mean()), reward_mean=float(reward.mean()), head_abs_u=float(u.abs().mean()),
                    head_abs_v=float(v.abs().mean()), cf_states=float(len(self.cf_store)), cf_active=float(cf is not None),
                    cf_n_down=float(cf["n_down"]) if cf is not None else float("nan"))
        self.updates += 1
        if self.updates % s.policy_delay == 0:
            info.update(self._actor_step(T["obs"]))
            soft_update(self.actors_t, self.actors, s.tau)
            soft_update(self.critic1_t, self.critic1, s.tau)
            soft_update(self.critic2_t, self.critic2, s.tau)
            self.actor_updates += 1
        return info

    def state_dict(self) -> dict[str, Any]:
        st = super().state_dict()
        st["structured"] = {"cf": self.cf_store.state(), "cf_rng": rng_state(self.cf_rng), "cf_scale": float(self.cf_scale),
                            "var_y": None if self.var_y is None else float(self.var_y), "stats_set": bool(self.stats_set)}
        return st

    def load_state_dict(self, st: dict[str, Any]) -> None:
        super().load_state_dict(st)
        x = st["structured"]
        self.cf_store.load(x["cf"])
        set_rng_state(self.cf_rng, x["cf_rng"])
        self.cf_scale, self.var_y, self.stats_set = float(x["cf_scale"]), x["var_y"], bool(x["stats_set"])


class TD3StructuredLearner(_StructuredCriticMixin, TD3Learner):
    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        TD3Learner.__init__(self, spec, seed, max_dose, device)
        self._init_structured()


class SequentialStructuredMATD3Learner(_StructuredCriticMixin, SequentialMATD3Learner):
    def __init__(self, spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu"):
        SequentialMATD3Learner.__init__(self, spec, seed, max_dose, device)
        self._init_structured()


_LEARNERS = {"td3": TD3Learner, "matd3": MATD3Learner, "matd3_seq": SequentialMATD3Learner,
             "matd3_seq_bounded": SequentialBoundedMATD3Learner, "td3_struct": TD3StructuredLearner,
             "matd3_seq_struct": SequentialStructuredMATD3Learner}


def build_learner(spec: AgentSpec, seed: int, max_dose: float = 100.0, device: str = "cpu") -> _Learner:
    return _LEARNERS[spec.type](spec, seed, max_dose, device)


def load_learner(path: str | Path, device: str = "cpu") -> _Learner:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="TypedStorage is deprecated", category=UserWarning)
        st = torch.load(Path(path), map_location=device, weights_only=True)
    spec = AgentSpec(**st["spec"])
    learner = build_learner(spec, st["seed"], st["max_dose"], device)
    learner.load_state_dict(st)
    learner.checkpoint_extra = st.get("extra", {})
    return learner
