"""Batch 0 golden regression cases (Phase 2A safety net). Research simulation only; synthetic patients.

Each ``compute_*`` function recomputes one family of behaviours with the CURRENT implementation, using only existing
code paths: the v2rl package, and the historical scripts imported read-only. Running this file writes the results as
fixtures next to it. ``tests/test_golden_*.py`` recompute the same cases and compare them with the fixtures.

The fixtures were generated from the unmodified implementation (branch ``phase2-refactor`` at commit ``eccc8a2``;
Batch 0 adds tests only). ``metadata.json`` records the platform, library versions, seeds and settings.

Comparison policy (approved for Phase 2):

* **Exact equality** when the current platform matches ``metadata.json``: same OS, machine, Python, PyTorch, NumPy,
  SciPy and pandas.
* **Elsewhere:** numerical tolerances for simulator, statistics and learner outputs, and behavioural checks for training
  traces (chaotic under floating-point differences). ``ONCORL_GOLDEN_PORTABLE=1`` forces this mode.

Usage::

    python tests/data/golden/batch0_cases.py     # (re)generate every fixture and metadata.json

Never regenerate after an intentional behaviour change without recording why. The fixtures are evidence of how the
historical implementation behaved.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PILOT = ROOT / "configs" / "v2rl" / "pilot.yaml"
TUNED = ROOT / "results" / "v2rl" / "study_k10" / "tuned_baselines.json"
EXACT_KEYS = ("system", "machine", "python", "torch", "numpy", "scipy", "pandas")
MASTER_SEED = 20261112

from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.buffer import ComponentReplay  # noqa: E402
from oncorl.v2rl.config import ANC_SETS, AgentSpec, experiment_from_dict, load_experiment  # noqa: E402
from oncorl.v2rl.data import cohort, train_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import build_learner, load_learner  # noqa: E402
from oncorl.v2rl.policies import make_policy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from oncorl.v2rl.train import train  # noqa: E402


# ------------------------------------------------------------------------------------------------ helpers
def fingerprint() -> dict:
    import scipy

    return {"system": platform.system(), "machine": platform.machine(),
            "os_release": platform.mac_ver()[0] or platform.release(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}


def load_metadata() -> dict:
    return json.loads((HERE / "metadata.json").read_text())


def is_exact_platform(meta: dict | None = None) -> bool:
    """True when this platform matches the one the fixtures were generated on (exact comparisons apply).

    Set ``ONCORL_GOLDEN_PORTABLE=1`` to force the portable (tolerance and behavioural) comparisons, e.g. to
    exercise them on the recorded platform."""
    if os.environ.get("ONCORL_GOLDEN_PORTABLE") == "1":
        return False
    meta = meta or load_metadata()
    now = fingerprint()
    return all(now[k] == meta["platform"][k] for k in EXACT_KEYS)


def to_py(x):
    """Recursively convert numpy / pandas scalars and arrays to plain Python types (JSON-safe, exact floats)."""
    if isinstance(x, dict):
        return {str(k): to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, np.ndarray):
        return [to_py(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def compare(ref, now, exact: bool, rtol: float, atol: float, path: str = "") -> list[str]:
    """Recursive comparison. Returns human-readable differences (empty list = equal under the policy).

    Strings, booleans, ints and None must always match exactly. Floats must be identical (NaN equals NaN) in exact
    mode, and within ``rtol``/``atol`` otherwise."""
    out: list[str] = []
    if isinstance(ref, dict) and isinstance(now, dict):
        if set(ref) != set(now):
            missing, extra = sorted(set(ref) - set(now)), sorted(set(now) - set(ref))
            out.append(f"{path}: keys differ: missing {missing}, extra {extra}")
        for k in sorted(set(ref) & set(now)):
            out += compare(ref[k], now[k], exact, rtol, atol, f"{path}/{k}")
        return out
    if isinstance(ref, list) and isinstance(now, list):
        if len(ref) != len(now):
            return [f"{path}: length {len(now)} != {len(ref)}"]
        for i, (a, b) in enumerate(zip(ref, now)):
            out += compare(a, b, exact, rtol, atol, f"{path}[{i}]")
        return out
    if isinstance(ref, float) or isinstance(now, float):
        if isinstance(ref, bool) or isinstance(now, bool) or ref is None or now is None:
            return [] if ref == now else [f"{path}: {now!r} != {ref!r}"]
        a, b = float(ref), float(now)
        if np.isnan(a) and np.isnan(b):
            return []
        if exact:
            return [] if a == b else [f"{path}: {b!r} != {a!r}"]
        return [] if np.isclose(b, a, rtol=rtol, atol=atol) else [f"{path}: {b!r} vs {a!r} (rtol {rtol}, atol {atol})"]
    return [] if ref == now else [f"{path}: {now!r} != {ref!r}"]


def _flat(lr) -> np.ndarray:
    mods = (lr.actors, lr.critic1, lr.critic2, lr.actors_t, lr.critic1_t, lr.critic2_t)
    return torch.cat([p.detach().flatten() for m in mods for p in m.parameters()]).numpy().copy()


def _single_thread(fn: Callable) -> Callable:
    def wrapper(*a, **kw):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return fn(*a, **kw)
        finally:
            if torch.get_num_threads() != threads:
                with warnings.catch_warnings():  # restoring after parallel work only emits a cosmetic warning
                    warnings.filterwarnings("ignore", message="Cannot set number of intraop threads")
                    torch.set_num_threads(threads)
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


def _scripts():
    path = str(ROOT / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)


def _tuned() -> dict:
    return json.loads(TUNED.read_text())


# ------------------------------------------------------------------------------------------------ 1. learners
#: Learner types added after the original golden record (tests/data/v2rl_learner_golden.npz, 5 earlier specs).
LEARNER_SPECS = {
    "matd3_seq": dict(type="matd3_seq", combiner="sequential", critic_input="executed"),
    "matd3_seq_bounded": dict(type="matd3_seq_bounded", combiner="sequential_bounded", critic_input="executed"),
    "td3_struct": dict(type="td3_struct"),
    "matd3_seq_struct": dict(type="matd3_seq_struct", combiner="sequential", critic_input="executed"),
    "td3_history": dict(type="td3", observation="history_v1"),
}


def _action_grid(n_actions: int) -> np.ndarray:
    v = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
    if n_actions == 1:
        return np.linspace(-1.0, 1.0, 21, dtype=np.float32)[:, None]
    return np.array([(a_o, a_x) for a_x in v for a_o in v], dtype=np.float32)


@_single_thread
def compute_learners() -> dict[str, np.ndarray]:
    """Initial weights, weights after 6 deterministic updates on a fixed replay sample (with counterfactual states
    for structured critics), greedy and exploratory actions, update losses, and the action→dose map (action semantics)
    for every learner type not covered by the original golden record."""
    out: dict[str, np.ndarray] = {}
    lam = np.array([0.2, 0.1, 0.3, 0.05])
    for name, kw in LEARNER_SPECS.items():
        spec = AgentSpec(hidden_sizes=(16, 16), batch_size=32, buffer_size=400, policy_delay=2, **kw)
        lr = build_learner(spec, seed=7)
        d, na = lr.obs_dim, lr.n_actions
        obs_eval = np.random.default_rng(11).normal(size=(16, d)).astype(np.float32)
        out[f"{name}/init"] = _flat(lr)
        buf = ComponentReplay(d, na, 400, 3)
        r = np.random.default_rng(5)
        for _ in range(120):
            buf.add(r.normal(size=d), r.uniform(-1, 1, na), r.normal(0, 0.1), r.uniform(0, 1), r.uniform(0.5, 1),
                    r.random() < 0.1, int(r.integers(4)), r.normal(size=d))
        if hasattr(lr, "cf_store"):  # structured critics: standardisation, then counterfactual states (as in training)
            lr.on_learning_start(buf)
            c = np.random.default_rng(9)
            for _ in range(10):
                doses = np.sort(c.uniform(5.0, 100.0, 5))
                lr.cf_add(c.normal(size=d).astype(np.float32), doses.tolist(), c.normal(0, 0.2, 5).tolist(),
                          c.uniform(0, 2, 5).tolist(), int(c.integers(4)), 40, lam)
        losses = []
        for _ in range(6):
            info = lr.update(buf.sample(32), lam)
            losses.append([info["critic1_loss"], info["critic2_loss"], info.get("actor_loss", float("nan"))])
        out[f"{name}/after_updates"] = _flat(lr)
        out[f"{name}/losses"] = np.asarray(losses, np.float64)
        out[f"{name}/actions"] = np.stack([lr.act(o, explore=False) for o in obs_eval])
        out[f"{name}/explore_actions"] = np.stack([lr.act(o, explore=True) for o in obs_eval])
        grid = _action_grid(na)
        out[f"{name}/to_dose"] = np.stack([np.asarray(lr.to_dose(a), np.float64) for a in grid])
        if hasattr(lr, "executed"):
            with torch.no_grad():
                out[f"{name}/executed"] = lr.executed(torch.as_tensor(grid)).numpy().astype(np.float64)
    return out


# ------------------------------------------------------------------------------------------------ 2. training traces
TRACE_AGENTS = {
    "td3": {"type": "td3"},
    "matd3_hard_min_raw": {"type": "matd3", "combiner": "hard_min", "critic_input": "raw_and_min"},
    "matd3_seq": {"type": "matd3_seq", "combiner": "sequential", "critic_input": "executed"},
    "matd3_seq_bounded": {"type": "matd3_seq_bounded", "combiner": "sequential_bounded", "critic_input": "executed"},
    "td3_struct": {"type": "td3_struct"},
    "matd3_seq_struct": {"type": "matd3_seq_struct", "combiner": "sequential", "critic_input": "executed"},
    "td3_nstep3": {"type": "td3", "n_step": 3},
    "td3_history": {"type": "td3", "observation": "history_v1"},
}
TRACE_SEED = 3
TRACE_EPISODE_COLUMNS = ("tumour_control", "dsn_days", "cum_dose", "lam", "n_doses", "mean_dose_given")


def tiny_experiment(agent: dict, out: str):
    """The tiny end-to-end configuration of tests/test_v2rl_train.py (6 episodes, 2 warm-up, selection on one
    validation patient x 2 ANC models, medium noise, Lagrangian dual every 2 episodes)."""
    return experiment_from_dict({
        "name": "golden_trace", "output_dir": out,
        "env": {"anc_sets": ["hansson_2010", "friberg_2002"]},
        "noise": {"level": "medium"},
        "reward": {"mode": "lagrangian", "dual_every_episodes": 2, "kappa_days": 10.0},
        "agent": {"hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500, **agent},
        "train": dict(episodes=6, warmup_episodes=2, updates_per_step=1, eval_every_episodes=3,
                      checkpoint_every_episodes=3, selection_patients=1),
    })


def _df_sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


@_single_thread
def compute_traces() -> dict:
    """End-to-end training traces of the frozen training loop (oncorl.v2rl.train.train) for every agent type,
    n-step targets and the history layout: hashes of the episode, update and selection logs and of the final
    weights, plus key per-episode values. Runs in a temporary directory; nothing in the repository is written."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, agent in TRACE_AGENTS.items():
            run = Path(tmp) / name
            res = train(tiny_experiment(agent, tmp), seed=TRACE_SEED, run_dir=run, log=lambda *_: None)
            ep = pd.read_csv(run / "episodes.csv").drop(columns="elapsed_s")
            up = pd.read_csv(run / "updates.csv")
            sel = pd.read_csv(run / "selection.csv")
            lr = load_learner(run / "last.pt")
            out[name] = {
                "episodes_sha256": _df_sha(ep), "updates_sha256": _df_sha(up), "selection_sha256": _df_sha(sel),
                "weights_sha256": hashlib.sha256(_flat(lr).tobytes()).hexdigest(),
                "n_episodes": len(ep), "n_update_rows": len(up), "n_selection_rows": len(sel),
                "episode_columns": list(ep.columns), "best_episode": int(res["best_episode"]),
                "lam_final": to_py(res["lam"]),
                "episodes": {c: to_py(ep[c].to_numpy()) for c in TRACE_EPISODE_COLUMNS},
            }
    return out


# ------------------------------------------------------------------------------------------------ 3. rule policies
def rule_specs() -> dict[str, dict]:
    t = _tuned()
    return {"no_treatment": {"kind": "fixed", "dose": 0.0}, "fixed_55": {"kind": "fixed", "dose": 55.0},
            "fixed_100": {"kind": "fixed", "dose": 100.0}, "two_draw_reduction": {"kind": "two_draw_reduction"},
            "nadir_guided": {"kind": "nadir_guided"}, "tuned_taper_k10": t["tuned_taper_k10"],
            "tuned_titrate_k10": t["tuned_titrate_k10"], "tuned_titrate_k15": t["tuned_titrate_k15"]}


OUTCOME_KEYS = ("tumour_control", "dsn_days", "anc_nadir", "longest_severe_run_days", "prolonged_severe", "cum_dose",
                "n_doses", "forced_holds", "requested_holds", "progression_obs", "pr_true_any", "tumour_return",
                "cost_return")
VISIT_KEYS = ("visit_day", "dt_days", "request", "dose", "held", "hold_reason", "anc_visit_measured", "severe_days")


def compute_policies() -> dict:
    """Per-visit decisions and episode outcomes of every reference / tuned rule on training patients 0 (clean
    observations) and 1 (medium noise) under all four ANC models. Pins rule logic, the mandatory hold rules,
    measurement noise and the simulator outcomes seen by rules."""
    exp = load_experiment(PILOT)
    keys = train_keys(exp, 0, 1, "clean") + train_keys(exp, 1, 1, "medium")
    out = {}
    for name, spec in rule_specs().items():
        eps = []
        for k in keys:
            o, vis = run_episode(DosingEnv(exp.env, exp.reward), make_policy(spec), k, exp.noise.master_seed,
                                 exp.reward.kappa_days)
            eps.append({"patient_id": o["patient_id"], "anc_set": o["anc_set"], "noise": o["noise"],
                        **{k2: to_py(o[k2]) for k2 in OUTCOME_KEYS},
                        "visits": [{k2: to_py(v[k2]) for k2 in VISIT_KEYS} for v in vis]})
        out[name] = eps
    return out


# ------------------------------------------------------------------------------------------------ 4. evaluation rows
EVAL_RULES = ("tuned_titrate_k10", "two_draw_reduction", "fixed_100")
EVAL_AGENTS = {"td3": (dict(type="td3"), 3),
               "matd3_hard_min_raw": (dict(type="matd3", combiner="hard_min", critic_input="raw_and_min"), 4),
               "matd3_seq": (dict(type="matd3_seq", combiner="sequential", critic_input="executed"), 5),
               "matd3_seq_bounded": (dict(type="matd3_seq_bounded", combiner="sequential_bounded",
                                          critic_input="executed"), 6)}


@_single_thread
def compute_evaluation() -> dict:
    """Evaluation rows (episode outcome, per-visit records, recorded features, sequential-actor composition and
    played observations) produced by the historical canonical evaluator ``scripts/v2rl_coordinated._eval_one`` for
    rules and for deterministically initialised (untrained) agents of four learner types. Uses confirmation patients
    25-26 (validation cohort), clean and medium noise. Agent checkpoints are written to a temporary directory only."""
    _scripts()
    import v2rl_coordinated as C

    tuned = _tuned()
    rules = {"tuned_titrate_k10": {**tuned["tuned_titrate_k10"], "name": "tuned_titrate_k10"},
             "two_draw_reduction": {"kind": "two_draw_reduction", "name": "two_draw_reduction"},
             "fixed_100": {"kind": "fixed", "dose": 100.0, "name": "fixed_100"}}
    prev = os.getcwd()
    os.chdir(ROOT)  # the historical evaluator resolves configs/v2rl/pilot.yaml relative to the repository root
    rows = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tasks = []
            for name in EVAL_RULES:
                sp = rules[name]
                tasks += [(sp, "confirm", "clean", i, False) for i in range(4)] + [(sp, "confirm", "medium", 0, False)]
            for name, (kw, seed) in EVAL_AGENTS.items():
                run = Path(tmp) / name / "seed_0"
                build_learner(AgentSpec(hidden_sizes=(32, 32), **kw), seed=seed).save(run / "best.pt")
                sp = {"kind": "agent", "run": str(run), "name": f"{name}/seed_0", "group": name, "seed": 0}
                tasks += [(sp, "confirm", "clean", i, True) for i in range(2)] + [(sp, "confirm", "medium", 0, False)]
            for t in tasks:
                o, visits, obs = C._eval_one(t)
                rows.append({"task": [t[0]["name"], t[1], t[2], t[3]], "episode": to_py(o), "visits": to_py(visits),
                             "obs": None if obs is None else to_py(obs.astype(np.float64))})
            for key in [k for k in C._LR_CACHE if str(k[0]).startswith(tmp)]:
                del C._LR_CACHE[key]
    finally:
        os.chdir(prev)
    return {"rows": rows}


# ------------------------------------------------------------------------------------------------ 5. statistics
FRONTIER_BASE = {"tuned_titrate_k5": (0.00, 4.0), "tuned_titrate_k10": (0.15, 8.0), "tuned_titrate_k15": (0.28, 12.0),
                 "tuned_titrate_k20": (0.35, 16.0)}
ARM_BASE = {"td3_clean_k10": (0.20, 9.4), "matd3_seq-adj20_clean_k10": (0.22, 8.9),
            "matd3_seqb-adj20_clean_k10": (0.21, 9.6), "td3s_clean_k10": (0.28, 10.0),
            "matd3_seqs-adj20_clean_k10": (0.25, 9.7)}


def synthetic_episodes(groups: list[str], seed: int = 20261120, n_patients: int = 24) -> pd.DataFrame:
    """Deterministic synthetic episodes table in the evaluator's schema (rules + agent arms with 5 seeds)."""
    rng = np.random.default_rng(seed)
    pats = [f"syn-{i:03d}" for i in range(n_patients)]
    pe_tc, pe_ds = rng.normal(0, 0.15, n_patients), rng.normal(0, 3.0, n_patients)
    rows = []
    for g in [*FRONTIER_BASE, *groups]:
        rule = g in FRONTIER_BASE
        tc0, ds0 = FRONTIER_BASE[g] if rule else ARM_BASE[g]
        for s in ([-1] if rule else range(5)):
            st, sd = (0.0, 0.0) if rule else (rng.normal(0, 0.03), rng.normal(0, 0.8))
            for i, p in enumerate(pats):
                for a in ANC_SETS:
                    rows.append({"group": g, "seed": s, "kind": "titrate" if rule else "agent", "patient_id": p,
                                 "anc_set": a, "noise": "clean", "source": "report",
                                 "tumour_control": tc0 + pe_tc[i] + st + rng.normal(0, 0.05),
                                 "dsn_days": max(0.0, ds0 + pe_ds[i] + sd + rng.normal(0, 1.0))})
    return pd.DataFrame(rows)


def _records(df: pd.DataFrame) -> list[dict]:
    return to_py(df.to_dict(orient="records"))


def compute_statistics() -> dict:
    """Outputs of the hash-frozen statistics module (scripts/v2rl_bounded_stats.py) in its registered configuration
    and in the structured-critic configuration (applied exactly as scripts/v2rl_structured_report.configure_stats does,
    then restored), plus the preserved helpers in src/oncorl/v2rl/analysis.py, all on deterministic synthetic data."""
    _scripts()
    import v2rl_bounded_stats as S
    import v2rl_structured_report as R
    from oncorl.v2rl.analysis import cluster_boot, paired_comparisons

    out = {}
    pts = [(0.0, 4.0), (0.15, 8.0), (0.28, 12.0), (0.35, 16.0)]
    out["polyline"] = [to_py(S.polyline(d, pts)) for d in (2.0, 4.0, 6.5, 8.0, 11.0, 15.9, 18.0)]
    p = S.Panel(synthetic_episodes(list(S.ARMS.values())))
    out["bounded"] = {"contrasts": _records(S.contrast_table(p, 300)), "arms": _records(S.arm_table(p, 300)),
                      "per_seed": {k: _records(v) for k, v in p.per_seed().items()}}
    saved = (dict(S.NAMES), dict(S.FAMILY), S.CONTRASTS)
    try:
        R.configure_stats(dict(R.ARMS))
        p2 = S.Panel(synthetic_episodes(list(R.ARMS.values())), arms=dict(R.ARMS))
        out["structured"] = {"contrasts": _records(S.contrast_table(p2, 300)), "arms": _records(S.arm_table(p2, 300)),
                             "interaction": to_py(R.interaction(p2, 300))}
    finally:
        S.NAMES.clear()
        S.NAMES.update(saved[0])
        S.FAMILY.clear()
        S.FAMILY.update(saved[1])
        S.CONTRASTS = saved[2]
    rng = np.random.default_rng(7)
    groups = {"agent_a": "agent", "agent_b": "agent", "fixed_55": "baseline", "fixed_100": "baseline",
              "label_reduction": "baseline", "two_draw_reduction": "baseline", "nadir_guided": "baseline"}
    rows = [{"policy_group": g, "kind": k, "patient_id": f"syn-{i:03d}", "anc_set": a, "noise": n,
             "tumour_control": rng.normal(0.2, 0.2), "dsn_days": abs(rng.normal(9, 4)),
             "cum_dose": rng.uniform(300, 800)}  # draw order unchanged: tumour, DSN, dose
            for g, k in groups.items() for i in range(12) for a in ANC_SETS for n in ("clean", "medium")]
    ep = pd.DataFrame(rows)
    out["analysis"] = {"cluster_boot": to_py(cluster_boot(ep[ep.policy_group == "agent_a"], "tumour_control", 500)),
                       "paired_comparisons": _records(paired_comparisons(ep, 200))}
    return out


# ------------------------------------------------------------------------------------------------ 6. cohorts
LEDGER = {4: "offline_critic", 5: "offline_critic2", 6: "critic_fix_confirm", 7: "structured_dev",
          8: "structured_confirm", 9: "structured_posttrain", 10: "showcase_demo"}


def _draw_record(d) -> dict:
    return {"patient_id": d.patient_id, "spawn_key": to_py(d.spawn_key), "z": to_py(sorted(d.z.items())),
            "z_lesion": to_py(d.z_lesion), "z_iov_first2": to_py(d.z_iov[:2])}


def compute_cohorts() -> dict:
    """Synthetic-cohort definitions: hashes of the training and validation cohorts (as the RL pipeline builds them),
    the audit cohort (via the frozen scripts/v2rl_audit_cohort.py; also checked against its registered hash by the
    test), the first patients of cohorts 4-10, and individual parameters of one patient under each ANC model."""
    _scripts()
    import v2rl_audit_cohort as A

    tr, va = cohort("train", MASTER_SEED), cohort("validation", MASTER_SEED)
    audit, excluded = A.audit_draws()
    out = {"train": {"n": len(tr), "sha256": A.cohort_hash(tr), "first": [_draw_record(d) for d in tr[:3]]},
           "validation": {"n": len(va), "sha256": A.cohort_hash(va), "first": [_draw_record(d) for d in va[:3]]},
           "audit": {"n": len(audit), "excluded": len(excluded), "sha256": A.cohort_hash(audit),
                     "first": [_draw_record(d) for d in audit[:2]]}}
    for idx, name in LEDGER.items():
        draws = [pop.draw_patient(MASTER_SEED, name, idx, i) for i in range(4)]
        out[f"cohort_{idx}"] = {"name": name, "sha256": A.cohort_hash(draws), "first": [_draw_record(d) for d in draws]}
    params = {}
    for key in ANC_SETS:
        p = pop.individualize(tr[0], key, circ0_scenario=5.0)
        params[key] = to_py({**p.as_row(), "tgi_kgrow": p.tgi_kgrow, "tgi_kdrug": p.tgi_kdrug, "tgi_ld0": p.tgi_ld0,
                             "occasion_mtt_first3": p.occasion_mtt[:3], "occasion_slope_first3": p.occasion_slope[:3]})
    out["individual_parameters_train0"] = params
    return out


# ------------------------------------------------------------------------------------------------ writing
JSON_FIXTURES = {"traces.json": compute_traces, "policies.json": compute_policies,
                 "evaluation.json": compute_evaluation, "statistics.json": compute_statistics,
                 "cohorts.json": compute_cohorts}


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=True) + "\n")


def main() -> None:
    np.savez_compressed(HERE / "learners.npz", **compute_learners())
    for fname, fn in JSON_FIXTURES.items():
        dump_json(fn(), HERE / fname)

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    dump_json({
        "generated_from_commit": git("rev-parse", "HEAD"),
        "implementation_changes_since_commit": git("status", "--porcelain", "--", "src", "scripts", "configs"),
        "generator": "python tests/data/golden/batch0_cases.py",
        "platform": fingerprint(),
        "settings": {"torch_num_threads": 1, "device": "cpu",
                     "note": "compute_traces runs the frozen training loop, which calls "
                             "torch.use_deterministic_algorithms(True, warn_only=True) and torch.set_num_threads(1)"},
        "seeds": {"learner_build": 7, "replay_fill": 5, "counterfactual_states": 9, "eval_observations": 11,
                  "training_trace": TRACE_SEED, "evaluation_agents": {k: v[1] for k, v in EVAL_AGENTS.items()},
                  "synthetic_statistics": 20261120, "bootstrap_frozen_default": 20261115,
                  "cohort_master_seed": MASTER_SEED},
        "comparison_policy": "exact on the recorded platform (keys: " + ", ".join(EXACT_KEYS) + "); otherwise "
                             "numerical tolerances (learners, policies, evaluation, statistics, cohorts) and "
                             "behavioural checks (training traces)",
    }, HERE / "metadata.json")
    print("wrote fixtures to", HERE)


if __name__ == "__main__":
    main()
