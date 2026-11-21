#!/usr/bin/env python
"""Engineering preflight gates for OncoRL v2 learning experiments (research only). Run BEFORE any training.

    python scripts/v2rl_preflight.py --config configs/v2rl/bounded_k10.yaml --out results/v2rl/bounded_k10/preflight

Exits with status 1 if any check fails, and writes ``preflight_report.json`` and ``preflight_report.md`` to
``--out``. A failed gate means: stop, document the failure, do not launch training.

Gate 1 Baseline integrity    every historical result file still matches its frozen SHA-256 manifest; saved
                             evaluations of the original TD3, coordinated MATD3 and tuned-titration baselines
                             reproduce from the original checkpoints / rule parameters; the original training runs
                             reproduce value by value (episode and update logs) from their saved configs.
Gate 2 Numerical integrity   the configured learner's actions, requested doses, losses, targets, gradients and
                             parameters are finite; requested doses lie in [0, max] for every action in the box
                             (including corners) WITHOUT the execution guard acting; analytic / autograd /
                             finite-difference derivatives agree; actor gradients are non-zero in interior states;
                             mandatory ANC holds are enforced for every ANC model.
Gate 3 Temporal integrity    on complete training replay buffers (original TD3 and coordinated runs here, a fresh run
                             of the configured learner in Gate 5): rewards sum to each logged episode outcome,
                             discounts and visit intervals follow the dose/hold rule, transitions chain exactly,
                             terminal flags are correct, the stored action reproduces the executed request, and hold
                             counts reproduce the logged counts; historical n = 1 learners are bit-for-bit unchanged.
Gate 4 Biology/observations  simulator golden record, observation construction and measured timing unchanged; no
                             hidden-state reads, no future dependence, no analysis-only labels; actor inputs are the
                             declared partitions; the test cohort cannot be built.
Gate 5 Integration           rollouts complete for every ANC model and noise level; a small training run performs
                             updates, writes checkpoints, resumes bit-identically, passes the replay-integrity check
                             and evaluates reproducibly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oncorl.v2rl.config import ANC_SETS, experiment_from_dict, load_experiment  # noqa: E402
from oncorl.v2rl.data import report_keys, train_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import build_learner, load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from oncorl.v2rl.train import train  # noqa: E402

MANIFEST = "results/v2rl/bounded_k10/verification/baseline_manifest.json"
BASE_RUNS = {"TD3 n=1": "results/v2rl/pilot/td3_clean_k10/seed_0",
             "coordinated MATD3 n=1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0"}
SAVED_EVAL = "results/v2rl/coordinated_k10/eval/episodes.csv"
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
RULE = "tuned_titrate_k10"
OUTCOME_COLS = ("tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir")
RESULTS: list[dict] = []


def check(gate: int, name: str):
    """Record a check; an exception inside a check is a failed check (never a silent pass)."""
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                details = fn(*a, **k) or {}
                ok = bool(details.pop("_ok"))
            except Exception as exc:
                ok, details = False, {"error": repr(exc), "traceback": traceback.format_exc(limit=6)}
            RESULTS.append({"gate": gate, "check": name, "passed": ok, "seconds": round(time.time() - t0, 1),
                            "details": details})
            print(f"[gate {gate}] {'PASS' if ok else 'FAIL'}  {name}  ({time.time() - t0:.1f} s)", flush=True)
            if not ok:
                print(json.dumps(details, indent=1, default=str)[:3000], flush=True)
            return ok
        return run
    return deco


def _pytest(nodeids: list[str]) -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *nodeids], cwd=ROOT,
                       capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    return {"_ok": r.returncode == 0, "pytest": lines[-1] if lines else r.stderr[-400:], "nodeids": nodeids,
            **({"output_tail": "\n".join(lines[-30:])} if r.returncode else {})}


def _requests(lr, acts: np.ndarray) -> np.ndarray:
    """The executed request (mg/m^2) that the training loop / policy sends for stored action vectors."""
    d = np.asarray(lr.to_dose(acts), np.float64)
    return d.min(axis=1) if d.ndim == 2 else d


def _normalised_request(lr, acts: torch.Tensor) -> torch.Tensor:
    """Normalised request m in the learner's differentiable path (before any execution guard)."""
    if hasattr(lr, "executed"):
        return lr.executed(acts)[:, 0]
    return acts.min(dim=1).values if acts.shape[1] > 1 else acts[:, 0]


def _replay_states(lr, n: int = 4096) -> np.ndarray:
    """Real training states (original coordinated run, base observation layout)."""
    z = np.load(ROOT / BASE_RUNS["coordinated MATD3 n=1"] / "last_buffer.npz")
    obs = z["obs"][: int(z["size"])]
    if obs.shape[1] != lr.obs_dim:
        raise ValueError(f"reference states have {obs.shape[1]} features, learner expects {lr.obs_dim}")
    return obs[np.random.default_rng(0).choice(len(obs), size=min(n, len(obs)), replace=False)]


# ================================================================================================ Gate 1
@check(1, "historical result files unchanged (frozen SHA-256 manifest)")
def g1_manifest():
    man = json.loads((ROOT / MANIFEST).read_text())
    changed, missing = [], []
    for path, meta in man["files"].items():
        p = ROOT / path
        if not p.exists():
            missing.append(path)
        elif hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
            changed.append(path)
    return {"_ok": not changed and not missing, "files_checked": len(man["files"]), "changed": changed[:20],
            "missing": missing[:20], "manifest_created": man.get("created")}


def _rel_diff(new: pd.Series, old: pd.Series) -> float:
    """Largest difference relative to the saved value (saved CSVs keep 6 significant digits)."""
    return float(((new - old).abs() / np.maximum(1.0, old.abs())).max())


@check(1, "saved evaluations reproduce (original TD3 / coordinated checkpoints, tuned titration rule)")
def g1_eval(n_episodes: int, workers: int):
    from v2rl_coordinated import _eval_one

    tuned = json.loads((ROOT / TUNED).read_text())
    specs = []
    for run in BASE_RUNS.values():
        r = Path(run)
        specs.append({"kind": "agent", "run": run, "name": f"{r.parent.name}/{r.name}", "group": r.parent.name,
                      "seed": int(r.name.split("_")[-1])})
    specs.append({**tuned[RULE], "name": RULE})
    tasks = [(sp, "report", "clean", i, False) for sp in specs for i in range(n_episodes)]
    with mp.get_context("spawn").Pool(workers) as pool:
        new = pd.DataFrame([r[0] for r in pool.map(_eval_one, tasks, chunksize=8)])
    old = pd.read_csv(ROOT / SAVED_EVAL, low_memory=False)
    old = old[(old.source == "report") & (old.noise == "clean")]
    j = new.merge(old, on=["policy", "patient_id", "anc_set"], suffixes=("", "_old"))
    out, ok = {}, True
    for pol, g in j.groupby("policy"):
        diff = max(_rel_diff(g[c], g[f"{c}_old"]) for c in OUTCOME_COLS)
        same = len(g) == n_episodes and diff <= 2e-5
        ok &= same
        out[pol] = {"episodes_matched": len(g), "max_rel_diff": diff}
    ok &= len(out) == len(specs)
    return {"_ok": ok, "episodes_per_policy": n_episodes, "source": "validation 100-199 (report), clean", **out}


@check(1, "original training runs reproduce value by value from their saved configs")
def g1_train(n_episodes: int, scratch: Path):
    out, ok = {}, True
    for label, run in BASE_RUNS.items():
        orig = ROOT / run
        exp = load_experiment(orig / "config.yaml")
        dst = scratch / f"repro_{orig.parent.name}"
        train(exp, int(orig.name.split("_")[-1]), dst, log=lambda *_: None, stop_after_episodes=n_episodes)
        res = {}
        for f in ("episodes.csv", "updates.csv"):
            a = pd.read_csv(orig / f)
            a = a[a.episode < n_episodes].drop(columns=["elapsed_s"], errors="ignore").reset_index(drop=True)
            b = pd.read_csv(dst / f).drop(columns=["elapsed_s"], errors="ignore").reset_index(drop=True)
            common = [c for c in a.columns if c in b.columns]
            only_orig = [c for c in a.columns if c not in b.columns]
            res[f] = {"rows": [len(a), len(b)], "columns_only_in_original": only_orig,
                      "columns_only_in_rerun": [c for c in b.columns if c not in a.columns],
                      "identical_values": bool(len(a) == len(b) and a[common].equals(b[common]))}
            ok &= res[f]["identical_values"] and not only_orig and len(a) > 0
        out[label] = res
    return {"_ok": ok, "episodes": n_episodes, "note": "covers warm-up and the first learning updates", **out}


# ================================================================================================ Gate 2
@check(2, "actions, requested doses, losses, targets, gradients and parameters finite; doses in range unguarded")
def g2_numeric(exp):
    lr = build_learner(exp.agent, seed=0, max_dose=exp.env.max_dose)
    obs = _replay_states(lr)
    with torch.no_grad():
        a = lr.actions(torch.as_tensor(obs)).numpy()
    det = _requests(lr, a)
    explore = np.stack([lr.act(x, explore=True) for x in obs[:1024]])
    ex = _requests(lr, explore)
    rng = np.random.default_rng(1)
    box = rng.uniform(-1, 1, size=(50000, lr.n_actions)).astype(np.float32)
    box[:4096] = np.sign(box[:4096])  # exact corners of the action box
    box[4096:8192] = np.clip(np.sign(box[4096:8192]) - 1e-3 * box[4096:8192], -1, 1)  # just inside the corners
    with torch.no_grad():
        m = _normalised_request(lr, torch.as_tensor(box)).numpy().astype(np.float64)
    unguarded = 0.5 * exp.env.max_dose * (m + 1.0)
    guarded = _requests(lr, box)
    z = np.load(ROOT / BASE_RUNS["coordinated MATD3 n=1"] / "last_buffer.npz")
    n = int(z["size"])
    infos = []
    for s in range(6):
        idx = np.random.default_rng(10 + s).choice(n, exp.agent.batch_size)
        batch = {k: z[k][:n][idx] for k in ("obs", "tumour", "cost", "discount", "done", "config", "next_obs")}
        batch["actions"] = np.random.default_rng(20 + s).uniform(-1, 1, (len(idx), lr.n_actions)).astype(np.float32)
        infos.append(lr.update(batch, np.full(len(ANC_SETS), exp.reward.lam)))
    # split hard-min diagnostics of the old MATD3 learner may be NaN by design (empty masks); nothing else may be
    finite_info = all(np.isfinite(v) for inf in infos for k, v in inf.items() if not k.endswith("binding"))
    grads = [p.grad for p in lr.actors.parameters() if p.grad is not None]
    ok = bool(np.isfinite(a).all() and np.isfinite(det).all() and np.isfinite(ex).all()
              and det.min() >= 0 and det.max() <= exp.env.max_dose and ex.min() >= 0 and ex.max() <= exp.env.max_dose
              and np.isfinite(m).all() and unguarded.min() >= -1e-9 and unguarded.max() <= exp.env.max_dose + 1e-9
              and np.abs(guarded - unguarded).max() <= 1e-4 and finite_info and len(grads) > 0
              and all(bool(torch.isfinite(g).all()) for g in grads) and lr.parameters_finite())
    return {"_ok": ok, "learner": type(lr).__name__, "states": len(obs),
            "request_range_deterministic_mg": [float(det.min()), float(det.max())],
            "request_range_exploring_mg": [float(ex.min()), float(ex.max())],
            "box_actions": len(box), "box_request_range_unguarded_mg": [float(unguarded.min()), float(unguarded.max())],
            "max_execution_guard_correction_mg": float(np.abs(guarded - unguarded).max()),
            "updates_run": len(infos), "update_diagnostics_finite": finite_info, "actor_grads_present": len(grads) > 0}


def _actor_output_grads(lr, obs: torch.Tensor):
    """Per-state derivative of Q1(o, request(a(o))) with respect to each actor's output (total derivative)."""
    if hasattr(lr, "gradient_terms"):
        t = lr.gradient_terms(obs)
        m = t["m"] if "m" in t else t["raw"].clamp(-1.0, 1.0)
        return {"oncology": t["g_o"], "toxicity": t["g_x"]}, m.detach(), t
    acts = lr.actions(obs).detach().requires_grad_(True)
    x = lr.critic_input(obs, acts, combine=lr.actor_combine) if lr.n_actions > 1 else lr.critic_input(obs, acts)
    (g,) = torch.autograd.grad(lr.critic1(x).sum(), acts)
    return {nm: g[:, j] for j, nm in enumerate(lr.actor_names)}, _normalised_request(lr, acts.detach()), {}


@check(2, "derivatives (analytic / autograd / finite differences) agree; interior actor gradients non-zero")
def g2_gradients(exp):
    res = _pytest(["tests/test_v2rl_gradients.py",
                   "tests/test_v2rl_bounded.py::test_analytic_autograd_and_finite_difference_derivatives",
                   "tests/test_v2rl_bounded.py::test_strictly_increasing_in_both_actors_no_plateau",
                   "tests/test_v2rl_bounded.py::test_kink_at_zero_adjustment_is_continuous",
                   "tests/test_v2rl_bounded.py::test_float32_near_boundary_gradients_through_tanh",
                   "tests/test_v2rl_bounded.py::test_recovery_from_saturated_maximum_dose"])
    lr = build_learner(exp.agent, seed=0, max_dose=exp.env.max_dose)
    g, m, t = _actor_output_grads(lr, torch.as_tensor(_replay_states(lr)))
    interior = m.abs() < 0.98  # requests strictly between 1 and 99 mg/m^2
    n_int = float(interior.float().sum().clamp(min=1))
    zero = {nm: float(((v == 0) & interior).float().sum()) / n_int for nm, v in g.items()}
    out = {"pytest": res["pytest"], "learner": type(lr).__name__, "interior_states": int(interior.sum()),
           "share_interior_states_with_zero_actor_gradient": zero}
    ok = res["_ok"] and all(v < 0.01 for v in zero.values())
    if "dm_do" in t:  # clamp-free composition: dm/da > 0 everywhere in the open box (grid incl. near the bounds)
        u = torch.linspace(-0.999, 0.999, 401, dtype=torch.float64)
        ao, ax = torch.meshgrid(u, u, indexing="ij")
        a_o = ao.reshape(-1, 1).clone().requires_grad_(True)
        a_x = ax.reshape(-1, 1).clone().requires_grad_(True)
        mm = lr.executed(torch.cat([a_o, a_x], -1))
        d_o, d_x = torch.autograd.grad(mm.sum(), (a_o, a_x))
        out.update(grid_points=int(a_o.numel()), grid_min_dm_da_oncology=float(d_o.min()),
                   grid_min_dm_da_toxicity=float(d_x.min()), grid_m_range=[float(mm.min()), float(mm.max())])
        ok = ok and float(d_o.min()) > 0 and float(d_x.min()) > 0 and float(mm.abs().max()) <= 1.0
    return {"_ok": bool(ok), **out}


@check(2, "mandatory ANC holds enforced for every ANC model; sub-minimum requests are holds")
def g2_holds(exp):
    res = _pytest(["tests/test_v2rl_env.py::test_mandatory_anc_hold_uses_measured_visit_count",
                   "tests/test_v2rl_env.py::test_zero_dose_and_sub_minimum_dose_are_the_same_hold",
                   "tests/test_v2rl_bounded.py::test_hold_semantics_unchanged"])
    lr = build_learner(exp.agent, seed=0, max_dose=exp.env.max_dose)
    per_model = {}
    for anc in ANC_SETS:
        k = next(k for k in train_keys(exp, 0, 1, "clean") if k.anc_set == anc)
        env = DosingEnv(exp.env, exp.reward, layout=exp.agent.observation)
        env.reset(k.draw, k.anc_set, k.noise(exp.noise.master_seed))
        env.course.draws[-1].value = 1.2  # measured pre-dose count below the 1.5 x 10^9/L label threshold
        req = float(_requests(lr, np.ones((1, lr.n_actions), np.float32))[0])  # largest request the learner makes
        _, _, _, info = env.step(req)
        per_model[anc] = {"request_mg": req, "held": info["held"], "reason": info["hold_reason"],
                          "dose": info["dose"], "forced_holds": env.forced_holds}
    ok = res["_ok"] and all(v["held"] and v["reason"] == "anc_below_threshold" and v["dose"] == 0.0
                            for v in per_model.values())
    return {"_ok": bool(ok), "pytest": res["pytest"], **per_model}


# ================================================================================================ Gate 3
def replay_integrity(run_dir: Path) -> dict:
    """Check a COMPLETE (never wrapped, n = 1) training replay buffer against the run's episode log."""
    run_dir = Path(run_dir)
    exp = load_experiment(run_dir / "config.yaml")
    lr = load_learner(run_dir / "last.pt")
    z = np.load(run_dir / "last_buffer.npz")
    n = int(z["size"])
    if exp.agent.n_step != 1 or n >= exp.agent.buffer_size:
        return {"applicable": False, "reason": "n-step or wrapped buffer"}
    s, rw = exp.env, exp.reward
    F = {f: i for i, f in enumerate(lr.layout.features)}
    obs, nxt, acts = z["obs"][:n].astype(np.float64), z["next_obs"][:n].astype(np.float64), z["actions"][:n]
    tum, cost, disc = z["tumour"][:n, 0].astype(np.float64), z["cost"][:n, 0].astype(np.float64), z["discount"][:n, 0]
    done, cfg = z["done"][:n, 0] > 0.5, z["config"][:n]
    ep = pd.read_csv(run_dir / "episodes.csv")
    ends = np.flatnonzero(done)
    starts = np.r_[0, ends[:-1] + 1]
    problems: dict[str, int] = {}

    def bad(name: str, mask) -> None:
        k = int(np.sum(mask))
        if k:
            problems[name] = problems.get(name, 0) + k

    bad("rows after the last terminal transition", n - (ends[-1] + 1) if len(ends) else n)
    bad("episode count differs from episodes.csv", len(ends) != len(ep))
    bad("non-finite or out-of-box actions", ~(np.isfinite(acts).all(1) & (np.abs(acts) <= 1.0).all(1)))
    cont = ~done[:-1]  # chaining and resets
    bad("next_obs[i] != obs[i+1] within an episode", ~np.all(nxt[:-1][cont] == obs[1:][cont], axis=1))
    first = obs[starts]
    bad("episode does not start at day 0 with no doses",
        (first[:, F["time_frac"]] != 0) | (first[:, F["n_doses_frac"]] != 0))
    bad("ANC model changes within an episode", np.repeat(cfg[starts], np.diff(np.r_[starts, n])) != cfg)
    t0, t1 = obs[:, F["time_frac"]] * s.horizon_days, nxt[:, F["time_frac"]] * s.horizon_days
    held = nxt[:, F["last_was_hold"]] > 0.5
    wait = np.where(held, s.hold_days, s.cycle_days)
    final = t0 + wait >= s.horizon_days - 1e-3  # visit days are multiples of 7; float32 time features
    bad("terminal flag does not match the visit schedule", final != done)
    bad("visit interval does not follow the dose/hold rule", np.abs(t1 - np.where(done, s.evaluation_day, t0 + wait))
        > 1e-3)
    bad("discount != gamma^(dt/21)", np.abs(disc - rw.gamma_per_cycle ** ((t1 - t0) / s.cycle_days)) > 1e-6)
    req = _requests(lr, acts)  # executed request reproduced from the stored action, and the hold rule
    below = obs[:, F["tox_below_hold"]] > 0.5
    given = nxt[:, F["last_dose_frac"]] * s.max_dose
    bad("administered dose != request reproduced from the stored action", (~held) & (np.abs(given - req) > 1e-3))
    bad("dose given although the measured visit ANC was below the hold threshold", (~held) & below)
    bad("dose given although the request was below the minimum", (~held) & (req < s.min_administered_dose - 1e-9))
    bad("hold without a hold reason", held & ~below & (req >= s.min_administered_dose))
    forced, requested = (held & below).astype(int), (held & ~below).astype(int)
    m = min(len(ends), len(ep))
    e, st = ep.iloc[:m], starts[:m]
    sums = {"tumour": np.add.reduceat(tum, st) / rw.tumour_scale, "dsn": np.add.reduceat(cost, st) * rw.cost_unit_days,
            "forced": np.add.reduceat(forced, st), "requested": np.add.reduceat(requested, st),
            "n_doses": np.add.reduceat((~held).astype(int), st),
            "cum_dose": np.add.reduceat(np.where(held, 0.0, req), st)}
    bad("sum of tumour rewards != logged tumour control", np.abs(sums["tumour"] - e.tumour_control.to_numpy()) > 1e-4)
    bad("sum of costs x cost unit != logged DSN", np.abs(sums["dsn"] - e.dsn_days.to_numpy()) > 1e-3)
    bad("forced-hold count != logged", sums["forced"] != e.forced_holds.to_numpy())
    bad("requested-hold count != logged", sums["requested"] != e.requested_holds.to_numpy())
    bad("dose count != logged", sums["n_doses"] != e.n_doses.to_numpy())
    bad("cumulative dose != logged", np.abs(sums["cum_dose"] - e.cum_dose.to_numpy()) > 1e-2)
    bad("ANC model != logged", np.array(ANC_SETS)[cfg[st]] != e.anc_set.to_numpy())
    ep_cfg = cfg[st]
    return {"applicable": True, "learner": type(lr).__name__, "transitions": n, "episodes": int(len(ends)),
            "problems": problems,
            "forced_holds_by_anc_model": {a: int(sums["forced"][ep_cfg == i].sum()) for i, a in enumerate(ANC_SETS)},
            "requested_holds": int(requested.sum()), "max_dose_mismatch_mg": float(np.abs(given - req)[~held].max())}


@check(3, "replay buffers of the original runs: rewards, discounts, intervals, chaining, actions and holds")
def g3_replay_original():
    out = {label: replay_integrity(ROOT / run) for label, run in BASE_RUNS.items()}
    ok = all(v["applicable"] and not v["problems"] for v in out.values())
    return {"_ok": ok, **out}


@check(3, "historical n = 1 learners bit-for-bit unchanged; reward telescoping; n-step identity")
def g3_golden():
    return _pytest(["tests/test_v2rl_coordinated.py::test_preexisting_learners_are_bit_for_bit_unchanged",
                    "tests/test_v2rl_env.py::test_tumour_reward_telescopes_and_cost_matches_dsn",
                    "tests/test_v2rl_env.py::test_discount_uses_interval_length",
                    "tests/test_v2rl_nstep.py"])


# ================================================================================================ Gate 4
@check(4, "simulator biology, observation construction and measured timing unchanged")
def g4_bio():
    return _pytest(["tests/test_v2rl_integrity.py::test_simulator_matches_pre_hardening_golden_record",
                    "tests/test_v2rl_integrity.py::test_measured_observation_timing",
                    "tests/test_v2rl_history.py::test_base_observation_is_unchanged",
                    "tests/test_v2rl_env.py::test_clean_observations_equal_true_values",
                    "tests/test_v2rl_env.py::test_noise_never_changes_hidden_dynamics"])


@check(4, "no privileged, future or analysis-only information reaches either actor; test cohort unreachable")
def g4_leak(exp):
    res = _pytest(["tests/test_v2rl_history.py::test_history_does_not_read_hidden_state",
                   "tests/test_v2rl_history.py::test_history_does_not_depend_on_future_actions",
                   "tests/test_v2rl_env.py::test_observations_do_not_depend_on_future_actions",
                   "tests/test_v2rl_env.py::test_actor_observation_partition",
                   "tests/test_v2rl_integrity.py::test_rl_pipeline_cannot_build_the_test_cohort",
                   "tests/test_v2rl_integrity.py::test_no_analysis_only_labels_in_agent_sources"])
    lr = build_learner(exp.agent, seed=0, max_dose=exp.env.max_dose)
    feats = lr.layout.features
    parts = {}
    for name, actor, idx in zip(lr.actor_names, lr.actors, lr.actor_indices):
        extra = int(getattr(actor, "cond_dim", 0))
        got = actor.index.tolist()
        parts[name] = {"inputs": [feats[i] for i in got] + (["partner_proposal_D_tox/100"] if extra else []),
                       "matches_declared_partition": got == [int(i) for i in idx]
                       and actor.net[0].in_features == len(idx) + extra}
    ok = res["_ok"] and all(v["matches_declared_partition"] for v in parts.values())
    return {"_ok": bool(ok), "pytest": res["pytest"], "actor_inputs": parts}


# ================================================================================================ Gate 5
@check(5, "rollouts complete for every ANC model and noise level")
def g5_rollouts(exp):
    lr = build_learner(exp.agent, seed=0, max_dose=exp.env.max_dose)
    out = {}
    for noise in ("clean", "medium"):
        for anc in ANC_SETS:
            k = next(k for k in report_keys(exp, noise) if k.anc_set == anc)
            env = DosingEnv(exp.env, exp.reward)
            o, v = run_episode(env, AgentPolicy(lr, "preflight"), k, exp.noise.master_seed, exp.reward.kappa_days)
            out[f"{anc}/{noise}"] = bool(np.isfinite([o["tumour_control"], o["dsn_days"]]).all() and len(v) >= 8)
    return {"_ok": all(out.values()), **out}


@check(5, "small training run: updates, checkpoints, bit-identical resume, replay integrity, reproducible eval")
def g5_integration(exp, scratch: Path):
    d = exp.to_dict()
    d["train"].update(episodes=12, warmup_episodes=4, eval_every_episodes=6, checkpoint_every_episodes=6,
                      selection_patients=1)
    d["agent"].update(batch_size=16)
    d["output_dir"] = str(scratch)
    tiny = experiment_from_dict(d)
    for sub in ("a", "b"):
        for f in (scratch / sub).glob("*"):
            f.unlink()
    train(tiny, 0, scratch / "a", log=lambda *_: None)
    train(tiny, 0, scratch / "b", log=lambda *_: None, stop_after_episodes=6)
    train(tiny, 0, scratch / "b", resume=True, log=lambda *_: None)
    ea = pd.read_csv(scratch / "a" / "episodes.csv").drop(columns="elapsed_s")
    eb = pd.read_csv(scratch / "b" / "episodes.csv").drop(columns="elapsed_s")
    ua, ub = pd.read_csv(scratch / "a" / "updates.csv"), pd.read_csv(scratch / "b" / "updates.csv")
    lr_a, lr_b = load_learner(scratch / "a" / "last.pt"), load_learner(scratch / "b" / "last.pt")
    same_params = all(torch.equal(x, y) for x, y in zip(lr_a.actors.parameters(), lr_b.actors.parameters()))
    finite = bool(np.isfinite(ua.select_dtypes("number").to_numpy()).all())
    rep = replay_integrity(scratch / "a")
    keys = report_keys(exp, "clean")[:8]
    env = DosingEnv(exp.env, exp.reward)
    r1 = [run_episode(env, AgentPolicy(lr_a, "x"), k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys]
    r2 = [run_episode(env, AgentPolicy(load_learner(scratch / "a" / "last.pt"), "x"), k, exp.noise.master_seed,
                      exp.reward.kappa_days)[0] for k in keys]
    reproducible = all(x[c] == y[c] for x, y in zip(r1, r2) for c in OUTCOME_COLS)
    best_ok = load_learner(scratch / "a" / "best.pt").parameters_finite()
    ok = (ea.equals(eb) and ua.equals(ub) and same_params and finite and len(ua) > 0 and reproducible
          and rep["applicable"] and not rep["problems"] and best_ok)
    return {"_ok": bool(ok), "learner": type(lr_a).__name__, "update_rows": len(ua),
            "resume_bit_identical": bool(ea.equals(eb) and ua.equals(ub) and same_params),
            "update_logs_finite": finite, "evaluation_reproducible": reproducible, "best_checkpoint_loads": best_ok,
            "replay_integrity": rep}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v2rl/bounded_k10.yaml")
    ap.add_argument("--out", default="results/v2rl/bounded_k10/preflight")
    ap.add_argument("--eval-episodes", type=int, default=400, help="report episodes re-evaluated per baseline")
    ap.add_argument("--repro-episodes", type=int, default=130, help="training episodes re-run per original run")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.chdir(ROOT)  # historical configs and helpers use repository-relative paths
    torch.set_num_threads(1)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    exp = load_experiment(ROOT / a.config)
    t0 = time.time()
    g1_manifest()
    g1_eval(a.eval_episodes, a.workers)
    g1_train(a.repro_episodes, scratch)
    g2_numeric(exp)
    g2_gradients(exp)
    g2_holds(exp)
    g3_replay_original()
    g3_golden()
    g4_bio()
    g4_leak(exp)
    g5_rollouts(exp)
    g5_integration(exp, scratch / "integration")
    passed = all(r["passed"] for r in RESULTS)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report = {"config": a.config, "git_head": git, "working_tree": "uncommitted changes present", "passed": passed,
              "seconds": round(time.time() - t0), "torch": torch.__version__, "checks": RESULTS}
    (out / "preflight_report.json").write_text(json.dumps(report, indent=2, default=str))
    lines = [f"# Preflight report ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"config `{a.config}` · git HEAD `{git}` (plus uncommitted working-tree changes) · "
             f"**{'ALL GATES PASSED' if passed else 'FAILED: do not launch training'}**", "",
             "| gate | check | result | seconds |", "|---|---|---|---|"]
    lines += [f"| {r['gate']} | {r['check']} | {'pass' if r['passed'] else '**FAIL**'} | {r['seconds']} |"
              for r in RESULTS]
    lines += ["", "Details for every check: `preflight_report.json`."]
    (out / "preflight_report.md").write_text("\n".join(lines) + "\n")
    print("ALL GATES PASSED" if passed else "PREFLIGHT FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
