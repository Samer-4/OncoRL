"""Training loop of one screening sandbox run (resumable, deterministic on CPU).

* S0, S6: the unchanged ``lexmarl.train`` (noise mixture) with the sandbox's schedule — the reference learners and
  their trainer are not modified (regression gate in ``tests/test_screening.py``).
* S1, S3, S5 (off-policy): the ``lexmarl``/``anc_first`` loop step for step — training sampler, stateless noise-level
  draw, warm-up with uniform requests, replay, updates per step, P̂ pre-fit at the first learning episode, selection
  on validation 0–24 (mixture assignment) every ``eval_every_episodes`` with a snapshot, best.pt by the historical rule,
  resumable checkpoints.
* S2, S4 (on-policy): episodes are collected with the stochastic policy; every ``rollout_episodes`` complete episodes
  form one PPO update; the rollout is always empty at checkpoints (the cadence is a multiple of the rollout size), so
  resume is exact. Every transition is also kept in an ``anc_first`` Replay that serves as the P̂ training set.

Experience is logged per episode: transitions, cumulative critic/actor updates; every episode simulates exactly the
189-day course (evaluation day), so simulated patient-days are 189 per episode in every sandbox.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from oncorl.seeding import configure_torch
from oncorl.v2rl.contrib.anc_first.replay import Replay
from oncorl.v2rl.contrib.anc_first.train import violation_increment
from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for, selection_metrics, training_level, with_level
from oncorl.v2rl.data import TrainSampler
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
from oncorl.v2rl.rollout import run_episode

from . import learners
from .common import DAYS_PER_WEEK
from .config import ScreenConfig, save_config
from .policy import ScreeningPolicy

PHAT_PRETRAIN_STEPS = 1000


def selection_eval(exp, cfg: ScreenConfig, learner) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = ScreeningPolicy(learner, "selection", record=False)
    keys = selection_keys_for(exp, "mixture", cfg.noise_levels)
    rows = pd.DataFrame([run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys])
    out = selection_metrics(rows, cfg.budget_days)
    violation = max(0.0, out["sel_dsn"] - exp.reward.kappa_days)
    out["sel_feasible"] = float(violation == 0.0)
    out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


def _episode_stats(visits, ceilings, fracs, multi: bool) -> dict[str, float]:
    req = np.array([v["request"] for v in visits])
    given = [v["dose"] for v in visits if v["dose"] > 0]
    out = {"mean_request": float(req.mean()), "mean_dose_given": float(np.mean([v["dose"] for v in visits])),
           "safety_holds": sum(v["hold_reason"] == "anc_below_threshold" for v in visits),
           "min_dose_holds": sum(v["hold_reason"] == "below_min_dose" for v in visits),
           "mean_abs_dose_change": float(np.mean(np.abs(np.diff(given)))) if len(given) > 1 else 0.0,
           "frac_request_ge99": float(np.mean(req >= 99.0))}
    if multi:
        c = np.array(ceilings)
        out.update(mean_ceiling=float(c.mean()), mean_frac=float(np.mean(fracs)), x_holds=int((c < 5.0).sum()),
                   o_holds=int(((req < 5.0) & (c >= 5.0)).sum()),
                   frac_at_ceiling=float(np.mean(np.array(fracs) > 0.98)))
    return out


def train(cfg: ScreenConfig, seed: int, run_dir: str | Path, resume: bool = False, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "screen_config.yaml")
    if cfg.sandbox in ("S0", "S6"):
        from oncorl.v2rl.contrib.lexmarl.train import train as lexmarl_train

        res = lexmarl_train(cfg.lexmarl_config(), seed, run_dir, resume=resume, log=log,
                            stop_after_episodes=stop_after_episodes)
        return {**res, "sandbox": cfg.sandbox}
    (run_dir / "snapshots").mkdir(exist_ok=True)
    exp = cfg.experiment()
    configure_torch(exp.train.torch_threads, deterministic=True)
    learner = learners.build(cfg, seed, exp.env.max_dose, exp.train.device)
    on_policy = learner.on_policy
    buffer = Replay(learner.obs_dim, cfg.buffer_size, seed)
    sampler = TrainSampler(exp, seed)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1, "phat_pretrained": False, "transitions": 0}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = learners.load(run_dir / "last.pt", exp.train.device)
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        state = {k: st[k] for k in state}
        log(f"resumed at episode {state['episode']}")
    logs = {k: run_dir / f"{k}.csv" for k in ("episodes", "updates", "selection")}
    for f in logs.values():
        if f.exists():
            df = pd.read_csv(f)
            (df[df["episode"] < state["episode"]] if resume else df.iloc[:0]).to_csv(f, index=False)

    def append(name: str, row: dict) -> None:
        f = logs[name]
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists() or f.stat().st_size == 0, index=False)

    env = DosingEnv(exp.env, exp.reward, layout="base")
    t0 = time.time()
    end = exp.train.episodes if stop_after_episodes is None else min(exp.train.episodes, stop_after_episodes)
    warm = 0 if on_policy else exp.train.warmup_episodes
    rollout: list[dict] = []
    for ep in range(state["episode"], end):
        learning = ep >= warm
        if (not on_policy) and learning and not state["phat_pretrained"]:
            info = learner.pretrain_phat(buffer, PHAT_PRETRAIN_STEPS)
            state["phat_pretrained"] = True
            log(f"[ep {ep}] P-hat pre-fit on warm-up data: {info}")
        key = sampler.sample(ep)
        level = training_level(seed, ep, cfg.noise_levels)
        key = with_level(key, level)
        cfg_idx = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, visits, upd, past, ceilings, fracs = False, [], defaultdict(list), 0.0, [], []
        while not done:
            s = None
            if on_policy:
                s = learner.sample(obs)
                a = s["a"]
            else:
                a = learner.act(obs, explore=True) if learning else learner.random_action()
            req = learner.request_mg(a)
            ceil = learner.ceiling_mg(a)
            if req > ceil + 1e-6:
                raise AssertionError("composition violated: the request exceeds the ceiling")
            nxt, comps, done, info = env.step(req)
            if abs(info["request"] - req) > 1e-9 or info["dose"] not in (0.0, info["request"]):
                raise AssertionError("proposed/executed inconsistency between the learner and the environment")
            a_exec = 2.0 * req / exp.env.max_dose - 1.0
            viol = violation_increment(past, comps["cost"], cfg.budget_days / DAYS_PER_WEEK)
            buffer.add(obs, learner.stored_u(a), a_exec, info["dose"], comps["tumour"], comps["cost"], viol, past,
                       comps["discount"], done, cfg_idx, nxt)
            if on_policy:
                rollout.append({**{k: v for k, v in s.items() if k != "a"}, "obs": np.asarray(obs, np.float32),
                                "next_obs": np.asarray(nxt, np.float32), "tumour": comps["tumour"],
                                "cost": comps["cost"], "discount": comps["discount"], "done": float(done),
                                "past": past})
            past += comps["cost"]
            visits.append(info)
            ceilings.append(ceil)
            fracs.append(learner.fraction(a))
            obs = nxt
            if (not on_policy) and learning and len(buffer) >= cfg.batch_size:
                for _ in range(exp.train.updates_per_step):
                    for k, v in learner.update(buffer.sample(cfg.batch_size)).items():
                        upd[k].append(v)
        if on_policy and (ep + 1) % cfg.rollout_episodes == 0:
            for k, v in learner.update_rollout(rollout, buffer).items():
                upd[k].append(v)
            rollout = []
        out = env.outcome(exp.reward.kappa_days)
        if abs(DAYS_PER_WEEK * past - out["dsn_days"]) > 1e-6:
            raise AssertionError("cost components do not sum to the episode DSN")
        state["transitions"] += len(visits)
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "noise_level": level,
               "warmup": not learning,
               **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                      "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds",
                                      "requested_holds")},
               "viol_days": max(0.0, out["dsn_days"] - cfg.budget_days),
               **_episode_stats(visits, ceilings, fracs, learner.multi), "env_steps": len(visits),
               "transitions_total": state["transitions"], "critic_updates": learner.updates,
               "actor_updates": learner.actor_updates, "elapsed_s": time.time() - t0}
        append("episodes", row)
        if upd:
            append("updates", {"episode": ep, **{k: float(np.nanmean(v)) for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if (ep + 1) % exp.train.eval_every_episodes == 0 or last:
            if on_policy and rollout:
                raise AssertionError("checkpoint inside a rollout")
            sel = selection_eval(exp, cfg, learner)
            sel.update(episode=ep)
            append("selection", sel)
            learner.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt", extra={"episode": ep, **sel})
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{cfg.sandbox} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} DSN {sel['sel_dsn']:.2f}d "
                f"viol>B {sel['sel_viol_share']:.2f} holds {sel['sel_req_hold_share']:.2f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            if on_policy and rollout:
                raise AssertionError("checkpoint inside a rollout")
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({**state, "sampler": sampler.state(),
                                                                    "seed": seed}, default=str))
    return {"run_dir": str(run_dir), "sandbox": cfg.sandbox, **state, "critic_updates": learner.updates,
            "actor_updates": learner.actor_updates, "wall_s": time.time() - t0, "torch_version": torch.__version__,
            "parameter_counts": learner.parameter_counts()}
