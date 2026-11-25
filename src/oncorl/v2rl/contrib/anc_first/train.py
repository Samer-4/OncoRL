"""Training loop for the ANC-first arms (resumable, deterministic on CPU).

It follows the frozen historical loop (``oncorl.v2rl.train``) step for step, with the same training sampler, warm-up,
updates per step, selection set, selection rule (best mean TC among checkpoints with mean DSN <= κ, otherwise the
smallest violation) and checkpoint cadence. The differences are only those of the formulations:

* the replay stores the proposed action, the executed request, the administered dose, the patient-level violation
  increment and the true past severe weeks C_<t (training labels);
* the multiplier is ν on the patient-level violation (``pcc``), the historical pooled λ (``sep``) or absent;
* the shield (``shield``) is fitted on the arm's own replay at the end of warm-up and every ``shield_refit_every``
  episodes; P̂ is pre-fitted on the warm-up data before its first use.

Logs: ``episodes.csv``, ``updates.csv`` (episode means of the update diagnostics), ``selection.csv``,
``shield_fits.csv`` (shield arm). Checkpoints: ``best.pt``, ``last.pt``, ``last_buffer.npz``, ``trainer_state.json``.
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
from oncorl.v2rl.data import TrainSampler, selection_keys
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
from oncorl.v2rl.rollout import run_episode

from .config import ArmConfig, save_arm_config
from .learner import DAYS_PER_WEEK, AncFirstLearner
from .policy import AncFirstPolicy
from .replay import Replay

PHAT_PRETRAIN_STEPS = 1000


def violation_increment(past_w: float, cost_w: float, budget_w: float) -> float:
    """((C_<t + c_t) − B)+ − (C_<t − B)+ in weeks; sums to (DSN − B)+ / 7 over an episode."""
    return max(0.0, past_w + cost_w - budget_w) - max(0.0, past_w - budget_w)


def patient_metrics(df: pd.DataFrame, budget_days: float) -> dict[str, float]:
    exc = (df["dsn_days"] - budget_days).clip(lower=0.0)
    return {"viol_share": float((df["dsn_days"] > budget_days).mean()), "viol_mean_days": float(exc.mean())}


def selection_eval(exp, learner: AncFirstLearner) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = AncFirstPolicy(learner, "selection", record=False)
    rows = [run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in selection_keys(exp)]
    df = pd.DataFrame(rows)
    out = {"sel_tumour_control": df["tumour_control"].mean(), "sel_dsn": df["dsn_days"].mean(),
           "sel_prolonged": df["prolonged_severe"].mean(), "sel_cum_dose": df["cum_dose"].mean(),
           "sel_requested_holds": df["requested_holds"].mean(), "sel_n_doses": df["n_doses"].mean(),
           **{f"sel_{k}": v for k, v in patient_metrics(df, learner.cfg.budget_days).items()}}
    violation = max(0.0, out["sel_dsn"] - exp.reward.kappa_days)  # historical selection rule, unchanged
    out["sel_feasible"] = float(violation == 0.0)
    out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


def _episode_stats(visits: list[dict], ceilings: list[float], props: list[float]) -> dict[str, float]:
    given = [v["dose"] for v in visits if v["dose"] > 0]
    out = {"mean_proposal_u": float(np.mean(props)), "mean_request": float(np.mean([v["request"] for v in visits])),
           "mean_dose_given": float(np.mean([v["dose"] for v in visits])),
           "safety_holds": sum(v["hold_reason"] == "anc_below_threshold" for v in visits),
           "min_dose_holds": sum(v["hold_reason"] == "below_min_dose" for v in visits),
           "mean_abs_dose_change": float(np.mean(np.abs(np.diff(given)))) if len(given) > 1 else 0.0,
           "frac_request_ge99": float(np.mean([v["request"] >= 99.0 for v in visits])),
           "mean_ceiling": float(np.mean(ceilings)),
           "frac_ceiling_lt100": float(np.mean([c < 99.999 for c in ceilings])),
           "shield_holds": int(sum(c < 5.0 for c in ceilings))}
    return out


def train(cfg: ArmConfig, seed: int, run_dir: str | Path, resume: bool = False, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    exp = cfg.experiment()
    configure_torch(exp.train.torch_threads, deterministic=True)
    save_arm_config(cfg, run_dir / "arm_config.yaml")
    learner = AncFirstLearner(cfg, seed, exp.env.max_dose, exp.env.horizon_days, exp.env.cycle_days,
                              exp.train.device)
    buffer = Replay(learner.obs_dim, cfg.buffer_size, seed)
    sampler = TrainSampler(exp, seed)
    window: list[float] = []
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1, "phat_pretrained": False}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = AncFirstLearner.load(run_dir / "last.pt", exp.train.device)
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        window = list(st["dual_window"])
        state = {k: st[k] for k in ("episode", "best_score", "best_episode", "phat_pretrained")}
        log(f"resumed at episode {state['episode']}")
    logs = {k: run_dir / f"{k}.csv" for k in ("episodes", "updates", "selection", "shield_fits")}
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
        if learning and learner.shield is not None and (ep == warm or (ep - warm) % cfg.shield_refit_every == 0):
            info = learner.fit_shield(buffer)
            append("shield_fits", {"episode": ep, **info})
        key = sampler.sample(ep)
        cfg_idx = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, visits, upd, past, ceilings, props = False, [], defaultdict(list), 0.0, [], []
        while not done:
            u = learner.act(obs, explore=True) if learning else learner.random_action()
            ceil = learner.ceiling_mg(obs) if learning else exp.env.max_dose
            req = learner.request_mg(u, ceil)
            nxt, comps, done, info = env.step(req)
            if abs(info["request"] - req) > 1e-9 or info["dose"] not in (0.0, info["request"]):
                raise AssertionError("proposed/executed inconsistency between the learner and the environment")
            a_exec = 2.0 * req / exp.env.max_dose - 1.0
            viol = violation_increment(past, comps["cost"], learner.budget_w)
            buffer.add(obs, float(u[0]), a_exec, info["dose"], comps["tumour"], comps["cost"], viol, past,
                       comps["discount"], done, cfg_idx, nxt)
            past += comps["cost"]
            visits.append(info)
            ceilings.append(ceil)
            props.append(float(u[0]))
            obs = nxt
            if learning and len(buffer) >= cfg.batch_size:
                for _ in range(exp.train.updates_per_step):
                    for k, v in learner.update(buffer.sample(cfg.batch_size)).items():
                        upd[k].append(v)
        out = env.outcome(exp.reward.kappa_days)
        if abs(DAYS_PER_WEEK * past - out["dsn_days"]) > 1e-6:
            raise AssertionError("cost components do not sum to the episode DSN")
        viol_days = max(0.0, out["dsn_days"] - cfg.budget_days)
        dual_used = learner.dual
        if learning and cfg.arm in ("pcc", "sep"):
            window.append(viol_days if cfg.arm == "pcc" else out["dsn_days"])
            if (ep + 1) % cfg.dual_every_episodes == 0 and window:
                m = float(np.mean(window))
                if cfg.arm == "pcc":  # nu on E[(DSN - B)+] <= eps
                    step = (m - cfg.violation_eps_days) / cfg.budget_days
                else:  # historical pooled lambda on E[DSN] <= kappa
                    step = (m - exp.reward.kappa_days) / exp.reward.kappa_days
                learner.dual = float(np.clip(learner.dual + cfg.dual_lr * step, 0.0, cfg.dual_max))
                window = []
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "warmup": not learning,
               "dual": dual_used, **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                                          "longest_severe_run_days", "cum_dose", "n_doses",
                                                          "forced_holds", "requested_holds")},
               "viol_days": viol_days, **_episode_stats(visits, ceilings, props), "updates": learner.updates,
               "env_steps": len(visits), "elapsed_s": time.time() - t0}
        append("episodes", row)
        if upd:
            append("updates", {"episode": ep, **{k: float(np.nanmean(v)) for k, v in upd.items()}})
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % exp.train.eval_every_episodes == 0 or last):
            sel = selection_eval(exp, learner)
            sel.update(episode=ep, dual=learner.dual)
            append("selection", sel)
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[{cfg.arm} s{seed} ep {ep + 1}] sel TC {sel['sel_tumour_control']:.3f} DSN {sel['sel_dsn']:.2f}d "
                f"viol>B {sel['sel_viol_share']:.2f} dual {learner.dual:.3f} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "dual_window": window, "seed": seed}, default=str))
    return {"run_dir": str(run_dir), **state, "dual": learner.dual, "wall_s": time.time() - t0,
            "torch_version": torch.__version__}
