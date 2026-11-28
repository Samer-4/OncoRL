"""Track B (exploratory): recurrent TD3 in the published AhnChemoEnv (DTRGym v0.1.0, pinned; unmodified).

Research only; simulated, qualitative model. Separate from Track A; no number is combined with it.

* Environment: ``AhnChemoEnv-continuous-setting4`` (obs noise 0.5, state noise 0.2, PK/PD variability 0.1). It is
  the closest registered partially observed setting; the preprint's own noise levels are unreported.
* Protocol: the repository's S0 TD3 protocol (``configs/ahn_setting4.yaml``): 200k environment steps, 10k uniform
  warm-up steps, 1 update per step, validation on 20 patients (seeds 10000-10019) every 5000 steps (best.pt), test
  on the S0 test patients (seeds 20000-20099). Only true terminations stop bootstrapping.
* Recurrent TD3 (faithful to the preprint where stated, Ni et al. 2022 defaults otherwise): separate LSTM encoders
  (128 units; embeddings obs 32 / action 16 / reward 16), [256, 256] heads, overlapping 32-step chunks with a zero
  initial state, no burn-in, masking; TD3 constants 0.1 / 0.2 / 0.5 / delay 2; lr 3e-4; batch 64 chunks.
* Variants: ``reward_input = True`` (faithful: history (a_{t-1}, r_{t-1}, o_t)) and ``False`` (information parity).
  In AhnChemoEnv r = N/N0 - T/T0 - u is computed from the HIDDEN normal-cell count N, so the reward input reveals
  hidden state that feed-forward TD3 never receives; the two variants measure how much of the recurrent gain is due
  to that channel.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from oncorl.seeding import configure_torch

ENV_ID = "AhnChemoEnv-continuous-setting4"
OUT = Path("results/studies/external_benchmark/trackb")


@dataclass
class AhnRTD3Config:
    reward_input: bool = True
    rnn_hidden: int = 128
    obs_embed: int = 32
    act_embed: int = 16
    rew_embed: int = 16
    layers: tuple[int, ...] = (256, 256)
    lr: float = 3e-4
    tau: float = 0.005
    gamma: float = 0.99
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.1
    batch: int = 64
    chunk: int = 32
    total_steps: int = 200_000
    start_steps: int = 10_000
    updates_per_step: int = 1
    eval_interval: int = 5000
    val_seeds: tuple[int, ...] = tuple(range(10000, 10020))
    max_t: int = 600


def _mlp(i, layers, o):
    mods, d = [], i
    for h in layers:
        mods += [nn.Linear(d, h), nn.ReLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Enc(nn.Module):
    def __init__(self, od, c: AhnRTD3Config):
        super().__init__()
        self.ri = c.reward_input
        self.eo, self.ea = nn.Linear(od, c.obs_embed), nn.Linear(1, c.act_embed)
        self.er = nn.Linear(1, c.rew_embed) if c.reward_input else None
        self.rnn = nn.LSTM(c.obs_embed + c.act_embed + (c.rew_embed if c.reward_input else 0), c.rnn_hidden,
                           batch_first=True)

    def forward(self, o, pa, pr, st=None):
        x = [Fn.relu(self.eo(o)), Fn.relu(self.ea(pa))]
        if self.ri:
            x.append(Fn.relu(self.er(pr)))
        return self.rnn(torch.cat(x, -1), st)


class AActor(nn.Module):
    def __init__(self, od, c):
        super().__init__()
        self.enc, self.so = Enc(od, c), nn.Linear(od, c.obs_embed)
        self.head = _mlp(c.rnn_hidden + c.obs_embed, c.layers, 1)

    def forward(self, o, pa, pr, st=None):
        h, st = self.enc(o, pa, pr, st)
        return torch.tanh(self.head(torch.cat([h, Fn.relu(self.so(o))], -1))), st


class ACritic(nn.Module):
    def __init__(self, od, c):
        super().__init__()
        self.enc, self.so, self.sa = Enc(od, c), nn.Linear(od, c.obs_embed), nn.Linear(1, c.act_embed)
        d = c.rnn_hidden + c.obs_embed + c.act_embed
        self.q1, self.q2 = _mlp(d, c.layers, 1), _mlp(d, c.layers, 1)

    def z(self, o, pa, pr):
        h, _ = self.enc(o, pa, pr)
        return torch.cat([h, Fn.relu(self.so(o))], -1)

    def heads(self, z, a):
        x = torch.cat([z, Fn.relu(self.sa(a))], -1)
        return self.q1(x), self.q2(x)


class ChunkReplay:
    """Episodes stored whole; overlapping chunks of ``chunk`` steps sampled uniformly over start positions."""

    def __init__(self, od, chunk, seed):
        self.od, self.chunk = od, chunk
        self.eps: list[dict] = []
        self.starts: list[tuple[int, int]] = []
        self.rng = np.random.default_rng(seed)

    def add(self, ep):
        i = len(self.eps)
        self.eps.append(ep)
        self.starts += [(i, t) for t in range(len(ep["a"]))]

    def __len__(self):
        return len(self.starts)

    def sample(self, n):
        L = self.chunk
        o = np.zeros((n, L + 1, self.od), np.float32)
        pa = np.zeros((n, L + 1, 1), np.float32)
        pr = np.zeros((n, L + 1, 1), np.float32)
        a = np.zeros((n, L, 1), np.float32)
        r = np.zeros((n, L, 1), np.float32)
        term = np.zeros((n, L, 1), np.float32)
        mask = np.zeros((n, L, 1), np.float32)
        for b, k in enumerate(self.rng.integers(0, len(self.starts), n)):
            i, t0 = self.starts[k]
            e = self.eps[i]
            T = len(e["a"])
            m = min(L, T - t0)
            o[b, : m + 1] = e["o"][t0: t0 + m + 1]
            a[b, :m, 0] = e["a"][t0: t0 + m]
            r[b, :m, 0] = e["r"][t0: t0 + m]
            full_a = np.r_[0.0, e["a"]]  # a_{t-1}, zero at the episode start
            full_r = np.r_[0.0, e["r"]]
            pa[b, : m + 1, 0] = full_a[t0: t0 + m + 1]
            pr[b, : m + 1, 0] = full_r[t0: t0 + m + 1]
            term[b, :m, 0] = e["term"][t0: t0 + m]
            mask[b, :m, 0] = 1.0
        return {k: torch.as_tensor(v) for k, v in dict(o=o, pa=pa, pr=pr, a=a, r=r, term=term, mask=mask).items()}


class AhnRTD3:
    def __init__(self, c: AhnRTD3Config, seed: int, od: int):
        torch.manual_seed(seed)
        self.c, self.seed, self.od = c, seed, od
        self.actor, self.critic = AActor(od, c), ACritic(od, c)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.ao = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.co = torch.optim.Adam(self.critic.parameters(), lr=c.lr)
        self.gen = torch.Generator().manual_seed(seed + 7)
        self.rng = np.random.default_rng(seed + 11)
        self.updates = 0

    @torch.no_grad()
    def step(self, o, pa, pr, st, explore):
        t = lambda x: torch.tensor(np.asarray(x, np.float32)).view(1, 1, -1)  # noqa: E731
        a, st = self.actor(t(o), t([pa]), t([pr]), st)
        a = float(a.item())
        if explore:
            a = float(np.clip(a + self.c.exploration_noise * self.rng.standard_normal(), -1, 1))
        return a, st

    def update(self, B):
        c = self.c
        with torch.no_grad():
            an, _ = self.actor_t(B["o"], B["pa"], B["pr"])
            nz = (torch.randn(an.shape, generator=self.gen) * c.policy_noise).clamp(-c.noise_clip, c.noise_clip)
            an = (an + nz).clamp(-1, 1)
            q1t, q2t = self.critic_t.heads(self.critic_t.z(B["o"], B["pa"], B["pr"])[:, 1:], an[:, 1:])
            y = B["r"] + c.gamma * (1 - B["term"]) * torch.min(q1t, q2t)
        z = self.critic.z(B["o"], B["pa"], B["pr"])
        q1, q2 = self.critic.heads(z[:, :-1], B["a"])
        n = B["mask"].sum().clamp(min=1)
        loss = (((q1 - y) ** 2 + (q2 - y) ** 2) * B["mask"]).sum() / n
        self.co.zero_grad()
        loss.backward()
        self.co.step()
        self.updates += 1
        if self.updates % c.policy_delay == 0:
            ap, _ = self.actor(B["o"], B["pa"], B["pr"])
            for p in self.critic.parameters():
                p.requires_grad_(False)
            qp, _ = self.critic.heads(self.critic.z(B["o"], B["pa"], B["pr"])[:, :-1], ap[:, :-1])
            al = -(qp * B["mask"]).sum() / n
            self.ao.zero_grad()
            al.backward()
            self.ao.step()
            for p in self.critic.parameters():
                p.requires_grad_(True)
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - c.tau).add_(c.tau * p)
        return float(loss)

    def save(self, path):
        torch.save({"cfg": asdict(self.c), "seed": self.seed, "od": self.od, "actor": self.actor.state_dict(),
                    "critic": self.critic.state_dict(), "updates": self.updates}, path)

    @classmethod
    def load(cls, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        cfg = st["cfg"]
        cfg["layers"], cfg["val_seeds"] = tuple(cfg["layers"]), tuple(cfg["val_seeds"])
        m = cls(AhnRTD3Config(**cfg), st["seed"], st["od"])
        m.actor.load_state_dict(st["actor"])
        m.critic.load_state_dict(st["critic"])
        m.updates = st["updates"]
        return m


def rollout(env, model: AhnRTD3, seed: int) -> dict:
    """Deterministic episode. The policy receives (o_t, a_{t-1}, r_{t-1} if reward_input); outcome metrics read
    the hidden state only for reporting."""
    from oncorl.envs.ahn_chemo import full_state_from_info

    o, info = env.reset(seed=int(seed))
    s0 = full_state_from_info(info)
    st, pa, pr, ret, doses, done, n_min = None, 0.0, 0.0, 0.0, [], False, s0[0]
    term = False
    while not done:
        a, st = model.step(o, pa, pr if model.c.reward_input else 0.0, st, False)
        u = np.array([(a + 1) / 2], np.float32)
        o, r, term, trunc, info = env.step(u)
        s = full_state_from_info(info)
        n_min = min(n_min, s[0])
        ret += float(r)
        doses.append(float(u[0]))
        pa, pr, done = a, float(r), term or trunc
    return {"seed": seed, "return": ret, "died": int(term), "length": len(doses), "mean_dose": float(np.mean(doses)),
            "final_T": float(s[1]), "min_N": float(n_min)}


def train(c: AhnRTD3Config, seed: int, run_dir: Path, log=print) -> dict:
    from oncorl.envs.ahn_chemo import make_env

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "train_summary.json").exists():
        return json.loads((run_dir / "train_summary.json").read_text())
    configure_torch(1, deterministic=True)
    env, eval_env = make_env(ENV_ID, c.max_t), make_env(ENV_ID, c.max_t)
    od = int(env.observation_space.shape[0])
    m = AhnRTD3(c, seed, od)
    rep = ChunkReplay(od, c.chunk, seed + 3)
    t0, ep_i, best, rows = time.time(), 0, -np.inf, []
    o, _ = env.reset(seed=1_000_000 * (seed + 1) + ep_i)
    cur = {"o": [o], "a": [], "r": [], "term": []}
    st, pa, pr = None, 0.0, 0.0
    for step in range(1, c.total_steps + 1):
        if step <= c.start_steps:
            a = float(m.rng.uniform(-1, 1))
        else:
            a, st = m.step(o, pa, pr if c.reward_input else 0.0, st, True)
        o2, r, term, trunc, _ = env.step(np.array([(a + 1) / 2], np.float32))
        cur["a"].append(a)
        cur["r"].append(float(r))
        cur["term"].append(float(term))
        cur["o"].append(o2)
        o, pa, pr = o2, a, float(r)
        if term or trunc:
            rep.add({k: np.array(v, np.float32) for k, v in cur.items()})
            ep_i += 1
            o, _ = env.reset(seed=1_000_000 * (seed + 1) + ep_i)
            cur = {"o": [o], "a": [], "r": [], "term": []}
            st, pa, pr = None, 0.0, 0.0
        if step > c.start_steps and len(rep) >= c.batch:
            for _ in range(c.updates_per_step):
                m.update(rep.sample(c.batch))
        if step % c.eval_interval == 0:
            v = pd.DataFrame([rollout(eval_env, m, s) for s in c.val_seeds])
            row = {"step": step, "val_return": v["return"].mean(), "val_died": v.died.mean(),
                   "val_dose": v.mean_dose.mean(), "episodes": ep_i, "updates": m.updates, "wall_s": time.time() - t0}
            rows.append(row)
            pd.DataFrame(rows).to_csv(run_dir / "validation.csv", index=False)
            if row["val_return"] > best:
                best = row["val_return"]
                m.save(run_dir / "best.pt")
            m.save(run_dir / "last.pt")
            log(f"[trackb ri={int(c.reward_input)} s{seed}] step {step} val {row['val_return']:.1f} "
                f"died {row['val_died']:.2f} ({row['wall_s']:.0f}s)")
    out = {"seed": seed, "best_val": best, "episodes": ep_i, "updates": m.updates, "wall_s": time.time() - t0,
           "cfg": asdict(c)}
    (run_dir / "train_summary.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def evaluate(run_dir: Path, test_seeds=tuple(range(20000, 20100)), ckpt="best") -> pd.DataFrame:
    from oncorl.envs.ahn_chemo import make_env

    m = AhnRTD3.load(Path(run_dir) / f"{ckpt}.pt")
    env = make_env(ENV_ID, m.c.max_t)
    return pd.DataFrame([rollout(env, m, s) for s in test_seeds])
