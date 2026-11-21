#!/usr/bin/env python
"""Online integration of the structured dose-effect critic: canary gate (research only; simulated patients).

    python scripts/v2rl_structured_online.py canary-register      # BEFORE the canary runs exist
    bash   scripts/v2rl_structured_online.sh canary               # 1,000-episode seed-0 canaries (TD3, MATD3)
    python scripts/v2rl_structured_online.py canary-evaluate       # registered criteria; halts on failure
    python scripts/v2rl_structured_online.py canary-dryrun         # evaluator on historical runs (parsing check)

Canary criteria (both canaries must pass all; thresholds as in the boundary-study canary where applicable):
  K1  1,000 episodes completed; finite parameters; replay-integrity check clean
  K2  gradients alive: every 100-episode block after warm-up has mean actor gradient norm > 0 for every actor, and
      once counterfactual supervision is active a mean |u(s)| of the dose-effect head > 0
  K3  no saturation collapse: in every block the share of training-batch requests at the ceiling < 0.9
      (TD3: actor output > 0.98; MATD3: request clipped at 100)
  K4  non-degenerate dosing, last.pt on validation patients 0-24 x 4 ANC models (clean): doses >= 99 mg/m2 < 0.75
      and held visits < 0.5
  K5  dual not pinned: final lambda < 1.0
  K6  >= 1 selection evaluation with selection DSN <= kappa (sel_feasible is stored as 1.0/0.0)
  K7  no divergence: every block has mean |Q1| < 10, finite critic losses, and mean |u|, |v| < 10
  K8  counterfactual machinery: >= 150 states added; loss active in >= 90% of updates once the store holds
      cf_min_states; extra simulator steps > 0 and reported
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.data import selection_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402

OUT = ROOT / "results/v2rl/structured_critic/online"
CANARY = {"td3": OUT / "canary/td3s_clean_k10/seed_0", "matd3": OUT / "canary/matd3_seqs-adj20_clean_k10/seed_0"}
CONFIGS = {"td3": "configs/v2rl/structured_td3_canary.yaml", "matd3": "configs/v2rl/structured_matd3_canary.yaml"}
HIST = {"td3": ROOT / "results/v2rl/pilot/td3_clean_k10/seed_0",
        "matd3": ROOT / "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0"}
EPISODES, BLOCK, WARMUP = 1000, 100, 100
CEIL = {"td3": "act_sat_high_dose", "matd3": "frac_clip_high"}
FILES = ["src/oncorl/v2rl/learners.py", "src/oncorl/v2rl/counterfactual.py", "src/oncorl/v2rl/train.py",
         "src/oncorl/v2rl/config.py", "configs/v2rl/structured_td3_k10.yaml", "configs/v2rl/structured_matd3_k10.yaml",
         "configs/v2rl/structured_td3_canary.yaml", "configs/v2rl/structured_matd3_canary.yaml"]


def _sha(p) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def evaluate_run(kind: str, run: Path, structured: bool) -> dict:
    from v2rl_preflight import replay_integrity

    ep = pd.read_csv(run / "episodes.csv")
    up = pd.read_csv(run / "updates.csv")
    sel = pd.read_csv(run / "selection.csv")
    lr = load_learner(run / "last.pt")
    ep = ep[ep.episode < EPISODES]
    up = up[(up.episode < EPISODES) & (up.episode >= WARMUP)].assign(block=lambda x: x.episode // BLOCK)
    sel = sel[sel.episode < EPISODES]
    blk = up.groupby("block").mean(numeric_only=True)
    actors = [c for c in up.columns if c.startswith("actor_grad_norm_")]
    rep = replay_integrity(run)
    c = {}
    c["K1"] = {"passed": bool(len(ep) == EPISODES and lr.parameters_finite() and rep["applicable"] and not rep["problems"]),
               "episodes": len(ep), "finite": lr.parameters_finite(), "replay_problems": rep["problems"]}
    g_ok = bool((blk[actors] > 0).all().all())
    if structured:
        act = blk[blk.cf_active > 0.5]
        g_ok &= bool(len(act) > 0 and (act.head_abs_u > 0).all())
    c["K2"] = {"passed": g_ok, "min_block_actor_grad": {a: float(blk[a].min()) for a in actors}}
    c["K3"] = {"passed": bool((blk[CEIL[kind]] < 0.9).all()), "max_block_ceiling_share": float(blk[CEIL[kind]].max())}
    exp = load_experiment(run / "config.yaml")
    env, pol = DosingEnv(exp.env, exp.reward), AgentPolicy(lr, "canary")
    vis = [v for k in selection_keys(exp) for v in run_episode(env, pol, k, exp.noise.master_seed,
                                                               exp.reward.kappa_days)[1]]
    given = np.array([v["dose"] for v in vis if not v["held"]])
    s99, held = float((given >= 99.0).mean()) if len(given) else 1.0, float(np.mean([v["held"] for v in vis]))
    c["K4"] = {"passed": bool(s99 < 0.75 and held < 0.5), "share_doses_ge99": s99, "share_held": held}
    c["K5"] = {"passed": bool(ep.lam.iloc[-1] < 1.0), "final_lambda": float(ep.lam.iloc[-1]), "max_lambda": float(ep.lam.max())}
    feas = sel.sel_feasible.astype(float) > 0.5
    c["K6"] = {"passed": bool(feas.any()), "feasible": int(feas.sum()), "of": len(sel),
               "selection_dsn": sel.sel_dsn.round(2).tolist()}
    losses = [x for x in ("critic1_loss", "critic2_loss") if x in up]
    k7 = bool((blk.q1_mean.abs() < 10).all() and np.isfinite(up[losses].to_numpy()).all())
    if structured:
        k7 &= bool((blk.head_abs_u < 10).all() and (blk.head_abs_v < 10).all())
    c["K7"] = {"passed": k7, "max_block_abs_q1": float(blk.q1_mean.abs().max()),
               **({"max_block_head_u": float(blk.head_abs_u.max()), "max_block_head_v": float(blk.head_abs_v.max())}
                  if structured else {})}
    if structured:
        start = up[up.cf_states >= lr.spec.cf_min_states]
        steps_train = float(ep.n_visits.sum()) if "n_visits" in ep else float("nan")
        c["K8"] = {"passed": bool(ep.cf_added.iloc[-1] >= 150 and start.cf_active.mean() >= 0.9 and ep.cf_env_steps.iloc[-1] > 0),
                   "cf_added": int(ep.cf_added.iloc[-1]), "cf_active_share": float(start.cf_active.mean()),
                   "cf_env_steps": int(ep.cf_env_steps.iloc[-1]), "training_visits": steps_train,
                   "extra_sim_steps_per_training_step": float(ep.cf_env_steps.iloc[-1] / steps_train)}
    c["seconds_per_episode"] = float(ep.elapsed_s.iloc[-1] / len(ep))
    return c


def cmd_register(a) -> None:
    f = OUT / "canary_preregistration.json"
    if f.exists():
        sys.exit(f"{f} exists; a registration is never overwritten")
    if any((p / "episodes.csv").exists() for p in CANARY.values()):
        sys.exit("canary runs already exist; register before running")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"registered_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                             "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                        text=True).stdout.strip(),
                             "criteria": __doc__.split("Canary criteria")[1].strip(), "runs": {k: str(v) for k, v in CANARY.items()},
                             "configs": CONFIGS, "sha256": {p: _sha(p) for p in FILES}}, indent=2))
    print("registered", f)


def cmd_evaluate(a) -> None:
    reg = json.loads((OUT / "canary_preregistration.json").read_text())
    changed = [p for p, h in reg["sha256"].items() if _sha(p) != h]
    res = {"code_or_config_changed_since_registration": changed}
    for k, run in CANARY.items():
        res[k] = evaluate_run(k, run, True)
    passed = not changed and all(v["passed"] for k in CANARY for kk, v in res[k].items() if kk.startswith("K"))
    res["passed"] = passed
    out = OUT / "canary_result.json"
    if out.exists():
        sys.exit(f"{out} exists; the canary result is never overwritten")
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: ({kk: v["passed"] for kk, v in res[k].items() if kk.startswith("K")} if k in CANARY else res[k])
                      for k in res}, indent=1, default=str))
    sys.exit(0 if passed else 1)


def cmd_dryrun(a) -> None:
    """The evaluator on the historical healthy baselines (first 1,000 episodes): K1, K3-K7 must pass there."""
    for k, run in HIST.items():
        r = evaluate_run(k, run, False)
        print(k, {kk: v["passed"] for kk, v in r.items() if kk.startswith("K")}, "| K6", r["K6"]["feasible"], "of",
              r["K6"]["of"], "| K4", round(r["K4"]["share_doses_ge99"], 3), round(r["K4"]["share_held"], 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["canary-register", "canary-evaluate", "canary-dryrun"])
    a = ap.parse_args()
    {"canary-register": cmd_register, "canary-evaluate": cmd_evaluate, "canary-dryrun": cmd_dryrun}[a.cmd](a)


if __name__ == "__main__":
    main()
