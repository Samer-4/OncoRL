"""Training loop shared by TD3 and MATD3 (episode-based, resumable, deterministic on CPU).

Per training episode:

1. **Episode.** Sample a training patient and an ANC configuration (``TrainSampler``), with fresh
   observation noise at the configured level.
2. **Acting.** Act with uniform-random proposals during ``warmup_episodes``, then with the deterministic actor(s)
   plus Gaussian exploration noise.
3. **Updates.** After each transition, perform ``updates_per_step`` learner updates once the warm-up has ended.
4. **Dual update** (Lagrangian mode). Every ``dual_every_episodes`` episodes:
   λ ← clip(λ + η·(mean DSN − κ)/κ, 0, λ_max), pooled or per configuration.
5. **Selection** (every ``eval_every_episodes``). Run the deterministic policy on the selection patients
   (validation 0..n−1 × all configurations, training noise level). ``best.pt`` is the best *feasible*
   checkpoint by mean tumour control (mean DSN ≤ κ). If none is feasible yet, it is the checkpoint with the
   smallest violation. In fixed-λ mode the criterion is the mean Lagrangian return.

Resume restores networks, optimisers, every RNG, the replay buffer, the multipliers and the logs. An
interrupted-then-resumed run is bit-identical to an uninterrupted one (tested).
"""

from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from oncorl.seeding import configure_torch
from oncorl.v2rl.buffer import make_replay
from oncorl.v2rl.config import ANC_SETS, Experiment, save_experiment
from oncorl.v2rl.counterfactual import candidate_doses, continue_from
from oncorl.v2rl.data import TrainSampler, selection_keys
from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.policies import AgentPolicy
from oncorl.v2rl.rollout import run_episode


class Multipliers:
    def __init__(self, exp: Experiment):
        self.r = exp.reward
        self.lam = np.full(len(ANC_SETS), self.r.lam, dtype=np.float64)
        self.window: list[tuple[int, float]] = []

    def record(self, config_index: int, dsn: float) -> None:
        self.window.append((config_index, dsn))

    def maybe_update(self, episode: int) -> None:
        if self.r.mode != "lagrangian" or (episode + 1) % self.r.dual_every_episodes or not self.window:
            return
        k = self.r.kappa_days
        if self.r.per_config_multiplier:
            by: dict[int, list[float]] = defaultdict(list)
            for c, d in self.window:
                by[c].append(d)
            for c, ds in by.items():
                self.lam[c] = np.clip(self.lam[c] + self.r.dual_lr * (np.mean(ds) - k) / k, 0.0, self.r.lam_max)
        else:
            mean = np.mean([d for _, d in self.window])
            self.lam[:] = np.clip(self.lam[0] + self.r.dual_lr * (mean - k) / k, 0.0, self.r.lam_max)
        self.window = []


def selection_eval(exp: Experiment, learner, lam: np.ndarray) -> dict[str, float]:
    env = DosingEnv(exp.env, exp.reward)
    pol = AgentPolicy(learner, "agent")
    rows = [run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days,
                        lam=float(lam[CONFIG_INDEX[k.anc_set]]))[0] for k in selection_keys(exp)]
    df = pd.DataFrame(rows)
    out = {"sel_tumour_control": df["tumour_control"].mean(), "sel_dsn": df["dsn_days"].mean(),
           "sel_prolonged": df["prolonged_severe"].mean(), "sel_cum_dose": df["cum_dose"].mean(),
           "sel_lagrangian": df["lagrangian_return"].mean(),
           "sel_max_config_dsn": df.groupby("anc_set")["dsn_days"].mean().max()}
    dsn_for_constraint = out["sel_max_config_dsn"] if exp.reward.per_config_multiplier else out["sel_dsn"]
    violation = max(0.0, dsn_for_constraint - exp.reward.kappa_days)
    out["sel_feasible"] = float(violation == 0.0)
    if exp.reward.mode == "fixed":
        out["sel_score"] = out["sel_lagrangian"]
    else:  # feasible checkpoints rank above infeasible ones
        out["sel_score"] = out["sel_tumour_control"] if violation == 0.0 else -1e3 - violation
    return out


def _counterfactual_state(learner, snaps: list, visits: list[dict], cfg: int, lam: np.ndarray, exp: Experiment) -> None:
    """Structured learners only: one patient-paired counterfactual decision state from this episode. Choice (own
    RNG): the 2nd administered dose, or with probability 1/2 a uniformly chosen later administered dose. From the
    snapshot, each candidate dose is requested and the CURRENT deterministic policy continues; the G parts are
    stored, with the extra simulator steps counted. Nothing here enters an observation."""
    admin = [t for t, v in enumerate(visits) if v["dose"] > 0 and not v["held"]]
    if len(admin) < 2:
        return
    later = admin[2:]
    pick_later = bool(later) and learner.cf_rng.random() < 0.5
    t = later[int(learner.cf_rng.random() * len(later))] if pick_later else admin[1]
    env_t, obs_t = snaps[t]
    d0 = float(learner.to_dose(learner.act(obs_t, explore=False))[0])
    if d0 < exp.env.min_administered_dose:  # the deterministic policy would hold here
        return
    pol = AgentPolicy(learner, "counterfactual")
    doses, gt, gc, steps = [], [], [], 0
    for _, dose in candidate_doses(d0, exp.env.max_dose, exp.env.min_administered_dose):
        r = continue_from(copy.deepcopy(env_t), pol, dose)
        doses.append(dose)
        gt.append(r["G_tumour"])
        gc.append(r["G_cost"])
        steps += r["n_steps"]
    learner.cf_add(obs_t, doses, gt, gc, cfg, steps, lam)


def _episode_action_stats(visits: list[dict]) -> dict[str, float]:
    props = np.array([v["oncology_proposal"] for v in visits])
    out = {"mean_proposal": props.mean(), "mean_request": np.mean([v["request"] for v in visits]),
           "mean_dose_given": np.mean([v["dose"] for v in visits]),
           "safety_holds": sum(v["hold_reason"] == "anc_below_threshold" for v in visits),
           "min_dose_holds": sum(v["hold_reason"] == "below_min_dose" for v in visits)}
    if visits[0]["ceiling"] is not None:
        caps = np.array([v["ceiling"] for v in visits])
        out.update(mean_ceiling=caps.mean(), override_rate=float(np.mean(caps < props)),
                   mean_disagreement=float(np.mean(np.abs(props - caps))))
    return out


def train(exp: Experiment, seed: int, run_dir: str | Path, resume: bool = False, log=print,
          stop_after_episodes: int | None = None) -> dict[str, Any]:
    """Train one run. ``stop_after_episodes`` stops early with a resumable checkpoint (used by the resume test)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_torch(exp.train.torch_threads, deterministic=True)
    save_experiment(exp, run_dir / "config.yaml")
    learner = build_learner(exp.agent, seed, exp.env.max_dose, exp.train.device)
    buffer = make_replay(learner.obs_dim, learner.n_actions, exp.agent.buffer_size, seed, exp.agent.n_step)
    sampler = TrainSampler(exp, seed)
    mult = Multipliers(exp)
    state = {"episode": 0, "best_score": -np.inf, "best_episode": -1}
    if resume and (run_dir / "trainer_state.json").exists():
        st = json.loads((run_dir / "trainer_state.json").read_text())
        learner = load_learner(run_dir / "last.pt", exp.train.device)
        buffer.load(run_dir / "last_buffer.npz")
        sampler.set_state(st["sampler"])
        mult.lam = np.array(st["lam"])
        mult.window = [tuple(x) for x in st["dual_window"]]
        state = {k: st[k] for k in ("episode", "best_score", "best_episode")}
        log(f"resumed at episode {state['episode']}")
    ep_log = run_dir / "episodes.csv"
    upd_log = run_dir / "updates.csv"
    eval_log = run_dir / "selection.csv"
    for f in (ep_log, upd_log, eval_log):  # drop rows written after the checkpoint we resume from
        if f.exists():
            df = pd.read_csv(f)
            (df[df["episode"] < state["episode"]] if resume else df.iloc[:0]).to_csv(f, index=False)
    env = DosingEnv(exp.env, exp.reward, layout=exp.agent.observation)
    t0 = time.time()
    end = exp.train.episodes if stop_after_episodes is None else min(exp.train.episodes, stop_after_episodes)
    structured = hasattr(learner, "cf_store")  # *_struct learners only; every other learner takes the original path
    for ep in range(state["episode"], end):
        key = sampler.sample(ep)
        cfg = CONFIG_INDEX[key.anc_set]
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, visits, upd = False, [], defaultdict(list)
        learning = ep >= exp.train.warmup_episodes
        cf_ep = structured and learning and ep % exp.agent.cf_every_episodes == 0
        snaps = []
        while not done:
            if cf_ep:  # simulator state + random streams before acting (no random number is drawn)
                snaps.append((copy.deepcopy(env), np.array(obs, dtype=np.float32, copy=True)))
            a = learner.act(obs, explore=True) if learning else learner.random_action()
            doses = learner.to_dose(a)
            nxt, comps, done, info = env.step(float(doses[0]), float(doses[1]) if len(doses) > 1 else None)
            buffer.add(obs, a, comps["tumour"], comps["cost"], comps["discount"], done, cfg, nxt)
            visits.append(info)
            obs = nxt
            if learning and len(buffer) >= exp.agent.batch_size:
                if structured and not learner.stats_set:
                    learner.on_learning_start(buffer)
                for _ in range(exp.train.updates_per_step):
                    for k, v in learner.update(buffer.sample(exp.agent.batch_size), mult.lam).items():
                        upd[k].append(v)
        out = env.outcome(exp.reward.kappa_days)
        if cf_ep:
            _counterfactual_state(learner, snaps, visits, cfg, mult.lam, exp)
        lam_used = float(mult.lam[cfg])
        if learning:  # the dual variable tracks the learning policy, not the uniform-random warm-up
            mult.record(cfg, out["dsn_days"])
            mult.maybe_update(ep)
        row = {"episode": ep, "patient_id": out["patient_id"], "anc_set": key.anc_set, "warmup": not learning,
               "lam": lam_used, **{k: out[k] for k in ("tumour_control", "dsn_days", "anc_nadir", "prolonged_severe",
                                                         "cum_dose", "n_doses", "forced_holds", "requested_holds")},
               **_episode_action_stats(visits), "updates": learner.updates,
               **({"cf_states": len(learner.cf_store), "cf_added": learner.cf_store.added,
                   "cf_env_steps": learner.cf_store.env_steps} if structured else {}), "elapsed_s": time.time() - t0}
        pd.DataFrame([row]).to_csv(ep_log, mode="a", header=not ep_log.exists() or ep_log.stat().st_size == 0,
                                   index=False)
        if upd:
            urow = {"episode": ep, **{k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                                      for k, v in upd.items()}}  # split gradient diagnostics may be empty (NaN)
            pd.DataFrame([urow]).to_csv(upd_log, mode="a", header=not upd_log.exists() or
                                        upd_log.stat().st_size == 0, index=False)
            if not learner.parameters_finite():
                raise FloatingPointError(f"non-finite network parameters at episode {ep}")
        last = ep + 1 == end
        if learning and ((ep + 1) % exp.train.eval_every_episodes == 0 or last):
            sel = selection_eval(exp, learner, mult.lam)
            sel.update(episode=ep, lam_mean=float(mult.lam.mean()))
            pd.DataFrame([sel]).to_csv(eval_log, mode="a", header=not eval_log.exists() or
                                       eval_log.stat().st_size == 0, index=False)
            if sel["sel_score"] > state["best_score"]:
                state["best_score"], state["best_episode"] = float(sel["sel_score"]), ep
                learner.save(run_dir / "best.pt", extra={"episode": ep, **{k: float(v) for k, v in sel.items()}})
            log(f"[ep {ep + 1}] sel tumour {sel['sel_tumour_control']:.3f} dsn {sel['sel_dsn']:.2f}d "
                f"lam {mult.lam.mean():.3f} feasible {bool(sel['sel_feasible'])} ({time.time() - t0:.0f}s)")
        if (ep + 1) % exp.train.checkpoint_every_episodes == 0 or last:
            state["episode"] = ep + 1
            learner.save(run_dir / "last.pt")
            buffer.save(run_dir / "last_buffer.npz")
            (run_dir / "trainer_state.json").write_text(json.dumps({
                **state, "sampler": sampler.state(), "lam": mult.lam.tolist(), "dual_window": mult.window,
                "seed": seed}, default=str))
    return {"run_dir": str(run_dir), **state, "lam": mult.lam.tolist(), "wall_s": time.time() - t0,
            "torch_version": torch.__version__}
