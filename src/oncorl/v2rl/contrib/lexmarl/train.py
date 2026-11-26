"""Training loop of the lexicographic multi-agent study (resumable, deterministic on CPU).

It follows ``oncorl.v2rl.contrib.anc_first.train`` (and through it the frozen historical loop) step for step: the same
training sampler, warm-up, updates per step, replay, selection set, historical selection rule (``best.pt``) and
checkpoint cadence. For arm ``lex`` with clean training it runs the unchanged ANC-first learner and reproduces the
ANC-first runs bit for bit (tested). Additions, none of which draws from any RNG stream used by the learner:

* every selection-point checkpoint is saved as ``snapshots/ep_XXXX.pt`` (for the patient-level rule);
* the selection log carries the patient-level metrics of :func:`.selection.selection_metrics`;
* ``train_noise = mixture``: each episode's observation-noise level is drawn statelessly
  (:func:`.selection.training_level`) and the selection episodes use the balanced mixture assignment;
* arms ``lmatd3`` and ``sdc`` act through the ceiling × fraction composition, with a hard check that the
  environment received d = f·c and per-episode specialist statistics.

Logs: ``episodes.csv``, ``updates.csv``, ``selection.csv``. Checkpoints: ``best.pt`` (historical rule), ``last.pt``,
``last_buffer.npz``, ``trainer_state.json``, ``snapshots/``.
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
from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner
from oncorl.v2rl.contrib.anc_first.policy import AncFirstPolicy
from oncorl.v2rl.contrib.anc_first.replay import Replay
from oncorl.v2rl.contrib.anc_first.train import _episode_stats, violation_increment
from oncorl.v2rl.data import TrainSampler
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
from oncorl.v2rl.rollout import run_episode

from .config import LexMarlConfig, save_config
from .learner import DAYS_PER_WEEK, LexMatd3Learner
from .policy import LexMarlPolicy
from .selection import selection_keys_for, selection_metrics, training_level, with_level

PHAT_PRETRAIN_STEPS = 1000


def build_learner(cfg: LexMarlConfig, seed: int, exp):
    if cfg.arm == "lex":
        return AncFirstLearner(cfg.arm_config(), seed, exp.env.max_dose, exp.env.horizon_days, exp.env.cycle_days,
                               exp.train.device)
    return LexMatd3Learner(cfg, seed, exp.env.max_dose, exp.env.horizon_days, exp.env.cycle_days, exp.train.device)


def load_learner(cfg: LexMarlConfig, path: str | Path, device: str = "cpu"):
    return AncFirstLearner.load(path, device) if cfg.arm == "lex" else LexMatd3Learner.load(path, device)


def make_policy(learner, name: str, record: bool = False):
    if isinstance(learner, AncFirstLearner):
        return AncFirstPolicy(learner, name, record=record)
    return LexMarlPolicy(learner, name, record=record)


def selection_eval(exp, cfg: LexMarlConfig, learner) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = make_policy(learner, "selection")
    keys = selection_keys_for(exp, cfg.train_noise, cfg.noise_levels)
    rows = pd.DataFrame([run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys])
    out = selection_metrics(rows, cfg.budget_days)
    violation = max(0.0, out["sel_dsn"] - exp.reward.kappa_days)  # historical selection rule, unchanged
    out["sel_feasible"] = float(violation == 0.0)
    out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


def _ma_episode_stats(visits: list[dict], ceil: list[float], frac: list[float], det_req: list[float]) -> dict:
    req = np.array([v["request"] for v in visits])
    given = [v["dose"] for v in visits if v["dose"] > 0]
    c = np.array(ceil)
    return {"mean_ceiling": float(c.mean()), "mean_frac": float(np.mean(frac)), "mean_request": float(req.mean()),
            "mean_dose_given": float(np.mean([v["dose"] for v in visits])),
            "x_holds": int((c < 5.0).sum()), "o_holds": int(((req < 5.0) & (c >= 5.0)).sum()),
            "safety_holds": sum(v["hold_reason"] == "anc_below_threshold" for v in visits),
            "min_dose_holds": sum(v["hold_reason"] == "below_min_dose" for v in visits),
            "frac_at_ceiling": float(np.mean(np.array(frac) > 0.98)),
            "mean_abs_dose_change": float(np.mean(np.abs(np.diff(given)))) if len(given) > 1 else 0.0,
            "frac_request_ge99": float(np.mean(req >= 99.0)),
            "explore_gap_mg": float(np.mean(req - np.array(det_req)))}


def train(cfg: LexMarlConfig, seed: int, run_dir: str | Path, resume: bool = False, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshots").mkdir(exist_ok=True)
    exp = cfg.experiment()
    configure_torch(exp.train.torch_threads, deterministic=True)
    save_config(cfg, run_dir / "lexmarl_config.yaml")
    learner = build_learner(cfg, seed, exp)
    is_lex = cfg.arm == "lex"
    buffer = Replay(learner.obs_dim, cfg.buffer_size, seed)
    sampler = TrainSampler(exp, seed)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1, "phat_pretrained": False}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = load_learner(cfg, run_dir / "last.pt", exp.train.device)
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        state = {k: st[k] for k in ("episode", "best_score", "best_episode", "phat_pretrained")}
        log(f"resumed at episode {state['episode']}")
    logs = {k: run_dir / f"{k}.csv" for k in ("episodes", "updates", "selection")}
    for f in logs.values():  # drop rows written after the checkpoint we resume from
        if f.exists():
            df = pd.read_csv(f)
            (df[df["episode"] < state["episode"]] if resume else df.iloc[:0]).to_csv(f, index=False)

    def append(name: str, row: dict) -> None:
        f = logs[name]
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists() or f.stat().st_size == 0, index=False)

    env = DosingEnv(exp.env, exp.reward, layout="base")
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
        level = "clean" if cfg.train_noise == "clean" else training_level(seed, ep, cfg.noise_levels)
        if level != key.noise_level:
            key = with_level(key, level)
        cfg_idx = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, visits, upd, past = False, [], defaultdict(list), 0.0
        ceilings, props, fracs, det_req = [], [], [], []
        while not done:
            if is_lex:
                u = learner.act(obs, explore=True) if learning else learner.random_action()
                ceil = learner.ceiling_mg(obs) if learning else exp.env.max_dose
                req = learner.request_mg(u, ceil)
                u_store = float(u[0])
            else:
                a = learner.act(obs, explore=True) if learning else learner.random_action()
                ceil, f = learner.ceiling_mg(a), learner.fraction(a)
                req = learner.request_mg(a)
                if learning:
                    det_req.append(learner.request_mg(learner.act(obs, explore=False)))
                else:
                    det_req.append(req)
                if abs(req - min(f * ceil, exp.env.max_dose)) > 1e-6 or req > ceil + 1e-6:
                    raise AssertionError("composition violated: request must equal fraction x ceiling <= ceiling")
                u_store = float(a[1])
                fracs.append(f)
            nxt, comps, done, info = env.step(req)
            if abs(info["request"] - req) > 1e-9 or info["dose"] not in (0.0, info["request"]):
                raise AssertionError("proposed/executed inconsistency between the learner and the environment")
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
        viol_days = max(0.0, out["dsn_days"] - cfg.budget_days)
        stats = _episode_stats(visits, ceilings, props) if is_lex else _ma_episode_stats(visits, ceilings, fracs,
                                                                                          det_req)
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "noise_level": level,
               "warmup": not learning,
               **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                      "longest_severe_run_days", "cum_dose", "n_doses", "forced_holds",
                                      "requested_holds")},
               "viol_days": viol_days, **stats, "updates": learner.updates, "env_steps": len(visits),
               "elapsed_s": time.time() - t0}
        append("episodes", row)
        if upd:
            append("updates", {"episode": ep, **{k: float(np.nanmean(v)) for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % exp.train.eval_every_episodes == 0 or last):
            sel = selection_eval(exp, cfg, learner)
            sel.update(episode=ep)
            append("selection", sel)
            learner.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt", extra={"episode": ep, **sel})
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{cfg.arm}/{cfg.train_noise} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} "
                f"DSN {sel['sel_dsn']:.2f}d viol>B {sel['sel_viol_share']:.2f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "seed": seed}, default=str))
    return {"run_dir": str(run_dir), **state, "wall_s": time.time() - t0, "torch_version": torch.__version__}
