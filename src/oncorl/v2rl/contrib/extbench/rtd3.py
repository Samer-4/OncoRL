"""Recurrent TD3 (Kiram et al., arXiv:2605.02552; architecture of Ni et al. 2022) adapted to OncoRL.

Research only; simulated patients. This is a FAITHFUL ADAPTATION, not a reproduction (no official code exists; the
preprint reports almost no hyper-parameters; see ``docs/research/external_benchmark_literature.md`` §B).

Published methodology kept:

* separate recurrent (LSTM) history encoders for the actor and the critic; twin critics with target networks; TD3
  target policy smoothing, clipped double-Q and delayed actor updates;
* the current observation is fed to the heads through a shortcut (actor: (h_t, o_t); critic: (h_t, o_t, a_t));
* replay stores whole episodes; sequences are sampled with a zero initial hidden state, no burn-in, and padded steps
  are masked. OncoRL episodes have 8-24 decisions, shorter than the preprint's 32-step chunks, so every sampled chunk
  is a whole episode (no truncation is ever needed).

Adaptations (documented, pre-registered):

* **History input = (a_{t-1}, o_t), without r_t.** OncoRL rewards are computed from the TRUE tumour size and TRUE
  ANC; feeding them to the policy would leak hidden state that no other competitor receives (information parity).
* **Objective = the repository's standard scalar objective**, the same as standard TD3: r = tumour - lambda * cost
  (severe-neutropenia weeks) with the pooled dual update lambda <- clip(lambda + eta (mean DSN - kappa)/kappa, 0, 5)
  every 20 episodes (``oncorl.v2rl.train.Multipliers``, unchanged), per-transition discount gamma^(dt/21).
* **Training protocol = the established full-scale protocol** (3000 episodes, 100 warm-up episodes with uniform
  actions, 2 updates per environment step, selection every 250 episodes with snapshots), under the champion's
  training observation-noise mixture (uniform over clean/low/medium/high per episode, the same stateless draw).

The observation o_t is the champion's measured ``base`` vector (27 features); the action is the normalised request
a in [-1, 1] -> dose 50 (a + 1) mg/m2 (requests < 5 are holds, the environment enforces mandatory holds).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from oncorl.seeding import configure_torch
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for, selection_metrics, training_level, with_level
from oncorl.v2rl.data import TrainSampler
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv, obs_layout
from oncorl.v2rl.policies import Policy
from oncorl.v2rl.rollout import run_episode
from oncorl.v2rl.train import Multipliers

FORMAT = "oncorl.extbench-rtd3/1"
LEVELS = ("clean", "low", "medium", "high")


@dataclass
class RTD3Config:
    """Hyper-parameters (defaults = the pre-registered starting configuration, spec §6)."""

    base_config: str = "configs/v2rl/pilot.yaml"
    train_noise: str = "mixture"
    # recurrent architecture (Ni et al. 2022 separate-RNN TD3, standard-POMDP defaults; the preprint uses an LSTM)
    rnn: str = "lstm"
    rnn_hidden: int = 128
    obs_embed: int = 32
    act_embed: int = 16
    actor_layers: tuple[int, ...] = (256, 256)
    critic_layers: tuple[int, ...] = (256, 256)
    shortcut: bool = True
    # TD3 constants (Fujimoto et al. defaults, as in Ni et al.'s td3.py); budget = the repository protocol
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.1
    batch_episodes: int = 64
    buffer_episodes: int = 25000
    grad_clip: float = 10.0
    episodes: int = 3000
    warmup_episodes: int = 100
    updates_per_step: int = 2
    eval_every: int = 250
    tag: str = "rtd3"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["actor_layers"], d["critic_layers"] = list(self.actor_layers), list(self.critic_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> RTD3Config:
        d = dict(d)
        for k in ("actor_layers", "critic_layers"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _mlp(i: int, layers, o: int) -> nn.Sequential:
    mods, d = [], i
    for h in layers:
        mods += [nn.Linear(d, h), nn.ReLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Encoder(nn.Module):
    """History encoder: embed (a_{t-1}, o_t) and run the RNN. Input (B, L, .); output (B, L, H) and the final
    state. A zero initial state is used for every sampled sequence and at every episode start. With
    ``rnn = "none"`` (feed-forward control) the encoder outputs nothing and only the current observation is used."""

    def __init__(self, obs_dim: int, cfg: RTD3Config):
        super().__init__()
        self.none = cfg.rnn == "none"
        self.out_dim = 0 if self.none else cfg.rnn_hidden
        if not self.none:
            self.eo = nn.Linear(obs_dim, cfg.obs_embed)
            self.ea = nn.Linear(1, cfg.act_embed)
            rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cfg.rnn]
            self.rnn = rnn(cfg.obs_embed + cfg.act_embed, cfg.rnn_hidden, batch_first=True)

    def forward(self, obs, prev_a, state=None):
        if self.none:
            return obs[..., :0], None
        x = torch.cat([Fn.relu(self.eo(obs)), Fn.relu(self.ea(prev_a))], -1)
        return self.rnn(x, state)


class Actor(nn.Module):
    """pi(h_t, o_t): RNN history encoding concatenated with an embedding of the current observation (shortcut)."""

    def __init__(self, obs_dim: int, cfg: RTD3Config):
        super().__init__()
        self.enc, self.shortcut = Encoder(obs_dim, cfg), cfg.shortcut
        self.so = nn.Linear(obs_dim, cfg.obs_embed) if cfg.shortcut else None
        self.head = _mlp(self.enc.out_dim + (cfg.obs_embed if cfg.shortcut else 0), cfg.actor_layers, 1)

    def forward(self, obs, prev_a, state=None):
        h, st = self.enc(obs, prev_a, state)
        z = torch.cat([h, Fn.relu(self.so(obs))], -1) if self.shortcut else h
        return torch.tanh(self.head(z)), st


class Critic(nn.Module):
    """Q(h_t, o_t, a_t): one critic RNN encoder; twin Q heads on [h_t, embed(o_t), embed(a_t)]."""

    def __init__(self, obs_dim: int, cfg: RTD3Config):
        super().__init__()
        self.enc, self.shortcut = Encoder(obs_dim, cfg), cfg.shortcut
        self.so = nn.Linear(obs_dim, cfg.obs_embed) if cfg.shortcut else None
        self.sa = nn.Linear(1, cfg.act_embed)
        d = self.enc.out_dim + (cfg.obs_embed if cfg.shortcut else 0) + cfg.act_embed
        self.q1, self.q2 = _mlp(d, cfg.critic_layers, 1), _mlp(d, cfg.critic_layers, 1)

    def encode(self, obs, prev_a):
        h, _ = self.enc(obs, prev_a)
        return torch.cat([h, Fn.relu(self.so(obs))], -1) if self.shortcut else h

    def heads(self, z, a):
        x = torch.cat([z, Fn.relu(self.sa(a))], -1)
        return self.q1(x), self.q2(x)


class EpisodeReplay:
    """Whole-episode replay (ring buffer of episodes); sampling pads to the batch's longest episode and masks."""

    def __init__(self, obs_dim: int, capacity: int, seed: int):
        self.obs_dim, self.capacity = obs_dim, capacity
        self.eps: list[dict[str, np.ndarray]] = []
        self.pos = 0
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(53,)))

    def __len__(self) -> int:
        return len(self.eps)

    def add(self, ep: dict[str, np.ndarray]) -> None:
        if len(self.eps) < self.capacity:
            self.eps.append(ep)
        else:
            self.eps[self.pos] = ep
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, n: int) -> dict[str, np.ndarray]:
        idx = self.rng.integers(0, len(self.eps), n)
        sel = [self.eps[i] for i in idx]
        T = max(len(e["act"]) for e in sel)
        B = len(sel)
        obs = np.zeros((B, T + 1, self.obs_dim), np.float32)
        prev = np.zeros((B, T + 1, 1), np.float32)
        act = np.zeros((B, T, 1), np.float32)
        out = {k: np.zeros((B, T, 1), np.float32) for k in ("tumour", "cost", "discount", "done", "mask")}
        cfg = np.zeros((B, T, 1), np.int64)
        for b, e in enumerate(sel):
            n_t = len(e["act"])
            obs[b, : n_t + 1] = e["obs"]
            act[b, :n_t, 0] = e["act"]
            prev[b, 1: n_t + 1, 0] = e["act"]  # a_{t-1} input; a_{-1} = 0 (zero action at the episode start)
            for k in ("tumour", "cost", "discount", "done"):
                out[k][b, :n_t, 0] = e[k]
            out["mask"][b, :n_t, 0] = 1.0
            cfg[b, :, 0] = e["config"]
        return {"obs": obs, "prev": prev, "act": act, "config": cfg, **out}

    def save(self, path: Path) -> None:
        flat = {f"{i}_{k}": v for i, e in enumerate(self.eps) for k, v in e.items()}
        np.savez_compressed(path, n=len(self.eps), pos=self.pos, **flat)
        (Path(str(path) + ".rng.json")).write_text(json.dumps(self.rng.bit_generator.state))

    def load(self, path: Path) -> None:
        z = np.load(path)
        n = int(z["n"])
        keys = ("obs", "act", "tumour", "cost", "discount", "done", "config")
        self.eps = [{k: z[f"{i}_{k}"] for k in keys} for i in range(n)]
        self.pos = int(z["pos"])
        self.rng.bit_generator.state = json.loads(Path(str(path) + ".rng.json").read_text())


class RTD3Learner:
    def __init__(self, cfg: RTD3Config, seed: int, obs_dim: int, max_dose: float = 100.0):
        self.cfg, self.seed, self.obs_dim, self.max_dose = cfg, int(seed), obs_dim, float(max_dose)
        torch.manual_seed(self.seed)
        self.actor = Actor(obs_dim, cfg)
        self.critic = Critic(obs_dim, cfg)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        for m in (self.actor_t, self.critic_t):
            for p in m.parameters():
                p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.gen = torch.Generator().manual_seed(self.seed + 7)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(59,)))
        self.updates = 0
        self.extra: dict = {}

    # ------------------------------------------------------------------------------------------------ acting
    def to_dose(self, a: float) -> float:
        return float(0.5 * self.max_dose * (float(a) + 1.0))

    def random_action(self) -> float:
        return float(self.np_rng.uniform(-1.0, 1.0))

    @torch.no_grad()
    def step(self, obs: np.ndarray, prev_a: float, state, explore: bool):
        o = torch.as_tensor(np.asarray(obs, np.float32)).view(1, 1, -1)
        pa = torch.tensor([[[float(prev_a)]]], dtype=torch.float32)
        a, st = self.actor(o, pa, state)
        a = float(a.item())
        if explore:
            a = float(np.clip(a + self.cfg.exploration_noise * self.np_rng.standard_normal(), -1.0, 1.0))
        return a, st

    # ------------------------------------------------------------------------------------------------ learning
    def update(self, batch: dict[str, np.ndarray], lam: np.ndarray) -> dict[str, float]:
        c = self.cfg
        T = {k: torch.as_tensor(v) for k, v in batch.items()}
        mask = T["mask"]
        lam_t = torch.as_tensor(np.asarray(lam, np.float32))[T["config"].squeeze(-1)].unsqueeze(-1)
        reward = T["tumour"] - lam_t * T["cost"]
        obs, prev, act = T["obs"], T["prev"], T["act"]
        with torch.no_grad():
            a_next, _ = self.actor_t(obs, prev)  # (B, L+1, 1): action at every history prefix
            noise = (torch.randn(a_next.shape, generator=self.gen) * c.policy_noise).clamp(-c.noise_clip, c.noise_clip)
            a_next = (a_next + noise).clamp(-1.0, 1.0)
            zt = self.critic_t.encode(obs, prev)
            q1t, q2t = self.critic_t.heads(zt[:, 1:], a_next[:, 1:])
            y = reward + T["discount"] * (1.0 - T["done"]) * torch.min(q1t, q2t)
        z = self.critic.encode(obs, prev)
        q1, q2 = self.critic.heads(z[:, :-1], act)
        n = mask.sum().clamp(min=1.0)
        critic_loss = (((q1 - y) ** 2 + (q2 - y) ** 2) * mask).sum() / n
        self.critic_opt.zero_grad()
        critic_loss.backward()
        gn_c = float(nn.utils.clip_grad_norm_(self.critic.parameters(), c.grad_clip))
        self.critic_opt.step()
        self.updates += 1
        out = {"critic_loss": float(critic_loss.item()), "q_mean": float((q1 * mask).sum() / n),
               "critic_grad_norm": gn_c}
        if self.updates % c.policy_delay == 0:
            a_pi, _ = self.actor(obs, prev)
            for p in self.critic.parameters():
                p.requires_grad_(False)
            zq = self.critic.encode(obs, prev)
            q_pi, _ = self.critic.heads(zq[:, :-1], a_pi[:, :-1])
            actor_loss = -(q_pi * mask).sum() / n
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), c.grad_clip)
            self.actor_opt.step()
            for p in self.critic.parameters():
                p.requires_grad_(True)
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1.0 - c.tau).add_(c.tau * p)
            out["actor_loss"] = float(actor_loss.item())
        return out

    def parameters_finite(self) -> bool:
        return all(torch.isfinite(p).all() for m in (self.actor, self.critic) for p in m.parameters())

    def n_parameters(self) -> dict[str, int]:
        return {"actor": sum(p.numel() for p in self.actor.parameters()),
                "critic_twin": sum(p.numel() for p in self.critic.parameters())}

    # ------------------------------------------------------------------------------------------------ io
    def state_dict(self) -> dict:
        return {"format": FORMAT, "cfg": self.cfg.to_dict(), "seed": self.seed, "obs_dim": self.obs_dim,
                "max_dose": self.max_dose, "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "actor_t": self.actor_t.state_dict(), "critic_t": self.critic_t.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "gen": self.gen.get_state(), "np_rng": self.np_rng.bit_generator.state, "updates": self.updates,
                "extra": self.extra}

    def save(self, path: Path, extra: dict | None = None) -> None:
        if extra is not None:
            self.extra = extra
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> RTD3Learner:
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} checkpoint")
        lr = cls(RTD3Config.from_dict(st["cfg"]), st["seed"], st["obs_dim"], st["max_dose"])
        for k in ("actor", "critic", "actor_t", "critic_t", "actor_opt", "critic_opt"):
            getattr(lr, k).load_state_dict(st[k])
        lr.gen.set_state(st["gen"])
        lr.np_rng.bit_generator.state = st["np_rng"]
        lr.updates, lr.extra = st["updates"], st.get("extra", {})
        return lr


_CACHE: dict = {}


def load_cached(run: str, ckpt: str) -> RTD3Learner:
    key = (run, ckpt)
    if key not in _CACHE:
        p = Path(run) / (f"{ckpt}.pt" if ckpt in ("best", "last") else f"snapshots/{ckpt}.pt")
        _CACHE[key] = RTD3Learner.load(p)
    return _CACHE[key]


class RecurrentPolicy(Policy):
    """Deterministic recurrent policy: reads the measured ``base`` observation each visit; the hidden state and the
    previous action are reset at every episode start."""

    status = "learned (recurrent)"

    def __init__(self, learner: RTD3Learner, name: str):
        self.learner, self.name = learner, name
        self.reset()

    def reset(self):
        self.state, self.prev = None, 0.0

    def act(self, env):
        a, self.state = self.learner.step(env.observation("base"), self.prev, self.state, explore=False)
        self.prev = a
        return self.learner.to_dose(a), None, {"a_norm": [a]}


# ------------------------------------------------------------------------------------------------ training
def selection_eval(exp, cfg: RTD3Config, learner: RTD3Learner) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = RecurrentPolicy(learner, "selection")
    keys = selection_keys_for(exp, cfg.train_noise, LEVELS)
    rows = pd.DataFrame([run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys])
    out = selection_metrics(rows, 10.0)
    violation = max(0.0, out["sel_dsn"] - exp.reward.kappa_days)  # historical rule (standard TD3's criterion)
    out["sel_feasible"] = float(violation == 0.0)
    out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


def train(cfg: RTD3Config, seed: int, run_dir: str | Path, resume: bool = True, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    exp = load_experiment(cfg.base_config)
    configure_torch(1, deterministic=True)
    (run_dir / "rtd3_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    env = DosingEnv(exp.env, exp.reward, layout="base")
    obs_dim = obs_layout("base").dim
    learner = RTD3Learner(cfg, seed, obs_dim, exp.env.max_dose)
    buffer = EpisodeReplay(obs_dim, cfg.buffer_episodes, seed)
    sampler = TrainSampler(exp, seed)
    mult = Multipliers(exp)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1, "transitions": 0, "wall_s": 0.0}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = RTD3Learner.load(run_dir / "last.pt")
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        mult.lam = np.array(st["lam"])
        mult.window = [tuple(x) for x in st["dual_window"]]
        state = {k: st[k] for k in state}
        log(f"resumed at episode {state['episode']}")
    logs = {k: run_dir / f"{k}.csv" for k in ("episodes", "updates", "selection")}
    for f in logs.values():
        if f.exists():
            df = pd.read_csv(f)
            df[df["episode"] < state["episode"]].to_csv(f, index=False)

    def append(name: str, row: dict) -> None:
        f = logs[name]
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists() or f.stat().st_size == 0, index=False)

    t0 = time.time() - state["wall_s"]
    end = cfg.episodes if stop_after_episodes is None else min(cfg.episodes, stop_after_episodes)
    for ep in range(state["episode"], end):
        learning = ep >= cfg.warmup_episodes
        key = sampler.sample(ep)
        level = "clean" if cfg.train_noise == "clean" else training_level(seed, ep, LEVELS)
        if level != key.noise_level:
            key = with_level(key, level)
        cfg_idx = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, prev, hstate = False, 0.0, None
        rec = {k: [] for k in ("obs", "act", "tumour", "cost", "discount", "done")}
        upd: dict[str, list] = {}
        n_steps = 0
        while not done:
            if learning:
                a, hstate = learner.step(obs, prev, hstate, explore=True)
            else:
                a = learner.random_action()
            nxt, comps, done, info = env.step(learner.to_dose(a))
            rec["obs"].append(np.asarray(obs, np.float32))
            rec["act"].append(a)
            for k in ("tumour", "cost", "discount"):
                rec[k].append(float(comps[k]))
            rec["done"].append(float(done))
            prev, obs = a, nxt
            n_steps += 1
            state["transitions"] += 1
            if learning and len(buffer) >= cfg.batch_episodes:
                for _ in range(cfg.updates_per_step):
                    for k, v in learner.update(buffer.sample(cfg.batch_episodes), mult.lam).items():
                        upd.setdefault(k, []).append(v)
        rec["obs"].append(np.asarray(obs, np.float32))  # terminal next observation
        buffer.add({"obs": np.stack(rec["obs"]), "act": np.array(rec["act"], np.float32),
                    **{k: np.array(rec[k], np.float32) for k in ("tumour", "cost", "discount", "done")},
                    "config": np.int64(cfg_idx)})
        out = env.outcome(exp.reward.kappa_days)
        lam_used = float(mult.lam[cfg_idx])
        if learning:
            mult.record(cfg_idx, out["dsn_days"])
            mult.maybe_update(ep)
        append("episodes", {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set,
                            "noise_level": level, "warmup": not learning, "lam": lam_used,
                            **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                                   "cum_dose", "n_doses", "forced_holds", "requested_holds")},
                            "env_steps": n_steps, "updates": learner.updates, "elapsed_s": time.time() - t0})
        if upd:
            append("updates", {"episode": ep, **{k: float(np.mean(v)) for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % cfg.eval_every == 0 or last):
            sel = selection_eval(exp, cfg, learner)
            sel.update(episode=ep, lam_mean=float(mult.lam.mean()))
            append("selection", sel)
            learner.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt", extra={"episode": ep, **sel})
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{cfg.tag} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} DSN {sel['sel_dsn']:.2f} "
                f"viol>B {sel['sel_viol_share']:.2f} lam {mult.lam.mean():.3f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % cfg.eval_every == 0 or last:
            state["episode"] = ep + 1
            state["wall_s"] = time.time() - t0
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "lam": mult.lam.tolist(), "dual_window": mult.window,
                "seed": seed}, default=str))
    summary = {"run_dir": str(run_dir), **state, "lam": mult.lam.tolist(), "wall_s": time.time() - t0,
               "n_parameters": learner.n_parameters(), "updates": learner.updates, "torch": torch.__version__}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary

