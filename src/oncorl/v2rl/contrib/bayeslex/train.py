"""Training loops of the Bayesian-informed lexicographic TD3 study (resumable, deterministic on CPU).

Four arms = {standard TD3, lexicographic TD3} x {base observation, base + belief features}, all trained with the
frozen champion's noise-mixture protocol: 3000 episodes, 100 warm-up episodes, 2 updates per step, the training
sampler of the historical runs, a per-episode observation-noise level drawn statelessly from {clean, low, medium,
high} (``lexmarl.selection.training_level``), selection every 250 episodes on validation patients 0-24 x 4 ANC
models under the balanced mixture assignment, a snapshot at every selection point.

* ``lex``: step for step ``oncorl.v2rl.contrib.lexmarl.train`` arm ``lex`` (the champion's loop). With
  ``bayes = False`` it reproduces the champion's run bit for bit (tested on its first episodes).
* ``td3``: step for step the historical ``oncorl.v2rl.train`` loop (Lagrangian reward with the pooled dual update,
  ``best.pt`` by the historical rule), plus the noise mixture, the mixture selection set and snapshots.

Bayesian arms: at every visit a :class:`~.belief.BeliefTracker` assimilates the ``MeasuredView`` of that visit and
the belief features are appended to the base observation (identically in training, selection and evaluation). The
tracker is reset per episode with a seed from the measured baseline record; for a training patient who is one of the
filter's prior patients, that patient's particles are excluded (leave-one-out). The transition that ends the episode
repeats the last features for its (masked) next observation, so no measurement after the horizon is assimilated.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from oncorl.seeding import configure_torch
from oncorl.v2rl.buffer import make_replay
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner
from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy
from oncorl.v2rl.contrib.anc_first.replay import Replay
from oncorl.v2rl.contrib.anc_first.train import _episode_stats, violation_increment
from oncorl.v2rl.contrib.lexmarl.config import LexMarlConfig, load_config, save_config
from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for, selection_metrics, training_level, with_level
from oncorl.v2rl.data import TrainSampler
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.observation import MeasuredView
from oncorl.v2rl.policies import AgentPolicy
from oncorl.v2rl.rollout import run_episode
from oncorl.v2rl.train import Multipliers, _episode_action_stats

from .belief import BeliefTracker
from .learners import BayesLexLearner, BayesTD3Learner, load_td3
from .policy import BayesAgentPolicy, augment, view_seed

DAYS_PER_WEEK = 7.0
PHAT_PRETRAIN_STEPS = 1000
ARMS = ("lex", "td3")


@dataclass(frozen=True)
class RunConfig:
    arm: str
    group: str
    bayes: bool
    lexmarl_config: str = "configs/lexmarl/lex_noise_k10.yaml"  # lex hyper-parameters + base experiment
    base_config: str = "configs/v2rl/pilot.yaml"                # td3: historical experiment (Lagrangian TD3)
    train_noise: str = "mixture"
    noise_levels: tuple[str, ...] = ("clean", "low", "medium", "high")
    base_overrides: dict = field(default_factory=dict)  # smoke tests only (empty for every full-scale run)

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if self.train_noise not in ("clean", "mixture"):
            raise ValueError("train_noise must be clean or mixture")
        object.__setattr__(self, "noise_levels", tuple(self.noise_levels))
        object.__setattr__(self, "base_overrides", dict(self.base_overrides))

    def lex(self) -> LexMarlConfig:
        cfg = load_config(self.lexmarl_config)
        if cfg.arm != "lex":
            raise ValueError("lexmarl_config must be an arm-'lex' configuration")
        return LexMarlConfig.from_dict({**cfg.to_dict(), "train_noise": self.train_noise,
                                        "noise_levels": list(self.noise_levels),
                                        "base_overrides": {**cfg.base_overrides, **self.base_overrides}})

    def experiment(self):
        if self.arm == "lex":
            return self.lex().experiment()
        return load_experiment(self.base_config, self.base_overrides or None)


def load_run_config(path: str | Path, **over) -> RunConfig:
    d = yaml.safe_load(Path(path).read_text())
    d.update(over)
    return RunConfig(**d)


def save_run_config(rc: RunConfig, path: Path) -> None:
    d = asdict(rc)
    d["noise_levels"] = list(d["noise_levels"])
    path.write_text(yaml.safe_dump(d, sort_keys=False))


# ------------------------------------------------------------------------------------------------ learners/policies
def build(rc: RunConfig, seed: int, exp):
    if rc.arm == "lex":
        cls = BayesLexLearner if rc.bayes else AncFirstLearner
        return cls(rc.lex().arm_config(), seed, exp.env.max_dose, exp.env.horizon_days, exp.env.cycle_days,
                   exp.train.device)
    if rc.bayes:
        return BayesTD3Learner(exp.agent, seed, exp.env.max_dose, exp.train.device)
    return build_learner(exp.agent, seed, exp.env.max_dose, exp.train.device)


def load(rc: RunConfig, path: str | Path):
    if rc.arm == "lex":
        return (BayesLexLearner if rc.bayes else AncFirstLearner).load(path)
    return load_td3(path) if rc.bayes else load_learner(path)


def make_policy(rc: RunConfig, learner, name: str, record: bool = False):
    if rc.bayes:
        return BayesAgentPolicy(learner, name, rc.arm, record=record)
    if rc.arm == "lex":
        return AncFirstPolicy(learner, name, record=record)
    return AgentPolicy(learner, name)


def selection_eval(rc: RunConfig, exp, learner, lam: np.ndarray | None = None) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = make_policy(rc, learner, "selection")
    keys = selection_keys_for(exp, rc.train_noise, rc.noise_levels)
    rows = []
    for k in keys:
        lm = 0.0 if lam is None else float(lam[CONFIG_INDEX[k.anc_set]])
        rows.append(run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days, lam=lm)[0])
    df = pd.DataFrame(rows)
    out = selection_metrics(df, 10.0)
    if lam is not None:  # historical TD3 selection fields
        out.update(sel_lagrangian=float(df["lagrangian_return"].mean()),
                   sel_max_config_dsn=float(df.groupby("anc_set")["dsn_days"].mean().max()))
    violation = max(0.0, out["sel_dsn"] - exp.reward.kappa_days)  # historical selection rule, unchanged
    out["sel_feasible"] = float(violation == 0.0)
    out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


# ------------------------------------------------------------------------------------------------ shared helpers
class _Logs:
    def __init__(self, run_dir: Path, resume: bool, episode: int):
        self.f = {k: run_dir / f"{k}.csv" for k in ("episodes", "updates", "selection")}
        for f in self.f.values():  # drop rows written after the checkpoint we resume from
            if f.exists():
                df = pd.read_csv(f)
                (df[df["episode"] < episode] if resume else df.iloc[:0]).to_csv(f, index=False)

    def append(self, name: str, row: dict) -> None:
        f = self.f[name]
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists() or f.stat().st_size == 0, index=False)


def _first_obs(rc, tracker, env, obs, key, training: bool):
    if not rc.bayes:
        return obs
    view = MeasuredView.from_env(env)
    tracker.reset(view_seed(view), exclude_patient_id=key.draw.patient_id if training else None)
    return augment(obs, tracker.observe(view))


def _next_obs(rc, tracker, env, nxt, done: bool):
    if not rc.bayes:
        return nxt
    f = tracker.last if done else tracker.observe(MeasuredView.from_env(env))
    return augment(nxt, f)


def _belief_row(rc, tracker) -> dict:
    return tracker.stats() if rc.bayes else {}


# ------------------------------------------------------------------------------------------------ train
def train(rc: RunConfig, seed: int, run_dir: str | Path, resume: bool = False, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshots").mkdir(exist_ok=True)
    save_run_config(rc, run_dir / "bayeslex_run.yaml")
    exp = rc.experiment()
    configure_torch(exp.train.torch_threads, deterministic=True)
    fn = _train_lex if rc.arm == "lex" else _train_td3
    return fn(rc, exp, seed, run_dir, resume, log, stop_after_episodes)


def _train_lex(rc, exp, seed, run_dir, resume, log, stop_after_episodes):
    cfg = rc.lex()
    save_config(cfg, run_dir / "lexmarl_config.yaml")
    learner = build(rc, seed, exp)
    buffer = Replay(learner.obs_dim, cfg.buffer_size, seed)
    sampler = TrainSampler(exp, seed)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1, "phat_pretrained": False}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = load(rc, run_dir / "last.pt")
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        state = {k: st[k] for k in ("episode", "best_score", "best_episode", "phat_pretrained")}
        log(f"resumed at episode {state['episode']}")
    logs = _Logs(run_dir, resume, state["episode"])
    env = DosingEnv(exp.env, exp.reward, layout="base")
    tracker = BeliefTracker()
    t0 = time.time()
    end = exp.train.episodes if stop_after_episodes is None else min(exp.train.episodes, stop_after_episodes)
    warm = exp.train.warmup_episodes
    for ep in range(state["episode"], end):
        learning = ep >= warm
        if learning and not state["phat_pretrained"]:
            info = learner.pretrain_phat(buffer, PHAT_PRETRAIN_STEPS)
            state["phat_pretrained"] = True
            log(f"[ep {ep}] P-hat pre-fit on warm-up data: {info}")
        key = sampler.sample(ep)
        level = "clean" if rc.train_noise == "clean" else training_level(seed, ep, rc.noise_levels)
        if level != key.noise_level:
            key = with_level(key, level)
        cfg_idx = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        obs = _first_obs(rc, tracker, env, obs, key, training=True)
        done, visits, upd, past = False, [], defaultdict(list), 0.0
        ceilings, props = [], []
        while not done:
            u = learner.act(obs, explore=True) if learning else learner.random_action()
            ceil = learner.ceiling_mg(obs) if learning else exp.env.max_dose
            req = learner.request_mg(u, ceil)
            u_store = float(u[0])
            nxt, comps, done, info = env.step(req)
            if abs(info["request"] - req) > 1e-9 or info["dose"] not in (0.0, info["request"]):
                raise AssertionError("proposed/executed inconsistency between the learner and the environment")
            nxt = _next_obs(rc, tracker, env, nxt, done)
            a_exec = 2.0 * req / exp.env.max_dose - 1.0
            viol = violation_increment(past, comps["cost"], cfg.budget_days / DAYS_PER_WEEK)
            buffer.add(obs, u_store, a_exec, info["dose"], comps["tumour"], comps["cost"], viol, past,
                       comps["discount"], done, cfg_idx, nxt)
            past += comps["cost"]
            visits.append(info)
            ceilings.append(ceil)
            props.append(u_store)
            obs = nxt
            if learning and len(buffer) >= cfg.batch_size:
                for _ in range(exp.train.updates_per_step):
                    for k, v in learner.update(buffer.sample(cfg.batch_size)).items():
                        upd[k].append(v)
        out = env.outcome(exp.reward.kappa_days)
        if abs(DAYS_PER_WEEK * past - out["dsn_days"]) > 1e-6:
            raise AssertionError("cost components do not sum to the episode DSN")
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "noise_level": level,
               "warmup": not learning,
               **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                      "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds",
                                      "requested_holds")},
               "viol_days": max(0.0, out["dsn_days"] - cfg.budget_days), **_episode_stats(visits, ceilings, props),
               "updates": learner.updates, "env_steps": len(visits), **_belief_row(rc, tracker),
               "elapsed_s": time.time() - t0}
        logs.append("episodes", row)
        if upd:
            logs.append("updates", {"episode": ep, **{k: float(np.nanmean(v)) for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % exp.train.eval_every_episodes == 0 or last):
            sel = selection_eval(rc, exp, learner)
            sel.update(episode=ep)
            logs.append("selection", sel)
            learner.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt", extra={"episode": ep, **sel})
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{rc.group} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} DSN {sel['sel_dsn']:.2f}d "
                f"viol>B {sel['sel_viol_share']:.2f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "seed": seed}, default=str))
    return {"run_dir": str(run_dir), **state, "wall_s": time.time() - t0, "torch_version": torch.__version__}


def _train_td3(rc, exp, seed, run_dir, resume, log, stop_after_episodes):
    learner = build(rc, seed, exp)
    buffer = make_replay(learner.obs_dim, learner.n_actions, exp.agent.buffer_size, seed, exp.agent.n_step)
    sampler = TrainSampler(exp, seed)
    mult = Multipliers(exp)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = load(rc, run_dir / "last.pt")
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        mult.lam = np.array(st["lam"])
        mult.window = [tuple(x) for x in st["dual_window"]]
        state = {k: st[k] for k in ("episode", "best_score", "best_episode")}
        log(f"resumed at episode {state['episode']}")
    logs = _Logs(run_dir, resume, state["episode"])
    env = DosingEnv(exp.env, exp.reward, layout="base")
    tracker = BeliefTracker()
    t0 = time.time()
    end = exp.train.episodes if stop_after_episodes is None else min(exp.train.episodes, stop_after_episodes)
    for ep in range(state["episode"], end):
        key = sampler.sample(ep)
        level = "clean" if rc.train_noise == "clean" else training_level(seed, ep, rc.noise_levels)
        if level != key.noise_level:
            key = with_level(key, level)
        cfg = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        obs = _first_obs(rc, tracker, env, obs, key, training=True)
        done, visits, upd = False, [], defaultdict(list)
        learning = ep >= exp.train.warmup_episodes
        while not done:
            a = learner.act(obs, explore=True) if learning else learner.random_action()
            doses = learner.to_dose(a)
            nxt, comps, done, info = env.step(float(doses[0]))
            nxt = _next_obs(rc, tracker, env, nxt, done)
            buffer.add(obs, a, comps["tumour"], comps["cost"], comps["discount"], done, cfg, nxt)
            visits.append(info)
            obs = nxt
            if learning and len(buffer) >= exp.agent.batch_size:
                for _ in range(exp.train.updates_per_step):
                    for k, v in learner.update(buffer.sample(exp.agent.batch_size), mult.lam).items():
                        upd[k].append(v)
        out = env.outcome(exp.reward.kappa_days)
        lam_used = float(mult.lam[cfg])
        if learning:  # the dual variable tracks the learning policy, not the uniform-random warm-up
            mult.record(cfg, out["dsn_days"])
            mult.maybe_update(ep)
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "noise_level": level,
               "warmup": not learning, "lam": lam_used,
               **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                      "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds",
                                      "requested_holds")},
               **_episode_action_stats(visits), "updates": learner.updates, **_belief_row(rc, tracker),
               "elapsed_s": time.time() - t0}
        logs.append("episodes", row)
        if upd:
            logs.append("updates", {"episode": ep, **{k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                                                      for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % exp.train.eval_every_episodes == 0 or last):
            sel = selection_eval(rc, exp, learner, mult.lam)
            sel.update(episode=ep, lam_mean=float(mult.lam.mean()))
            logs.append("selection", sel)
            learner.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt", extra={"episode": ep, **sel})
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{rc.group} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} DSN {sel['sel_dsn']:.2f}d "
                f"viol>B {sel['sel_viol_share']:.2f} lam {mult.lam.mean():.3f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "lam": mult.lam.tolist(), "dual_window": mult.window,
                "seed": seed}, default=str))
    return {"run_dir": str(run_dir), **state, "lam": mult.lam.tolist(), "wall_s": time.time() - t0,
            "torch_version": torch.__version__}
