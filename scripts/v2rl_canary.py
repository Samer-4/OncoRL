#!/usr/bin/env python
"""Pre-registered fixed-seed canary for a new learner configuration (research only). A failed canary halts.

    python scripts/v2rl_canary.py register --config configs/v2rl/bounded_k10.yaml --out results/v2rl/bounded_k10/canary
    python scripts/v2rl_canary.py run      --out results/v2rl/bounded_k10/canary
    python scripts/v2rl_canary.py evaluate --out results/v2rl/bounded_k10/canary   # re-applies the criteria only

``register`` writes ``canary_preregistration.json`` (criteria, thresholds, seed, episode budget, SHA-256 of the
config, git HEAD, time) and refuses to overwrite an existing registration. ``run`` refuses to start unless that
registration exists, the config is byte-identical to the registered one and no canary has been run before; it trains
the registered seed for the registered number of episodes with the UNCHANGED experiment config (i.e. the first
episodes of that seed's full run) and then applies the criteria. There is no retry: a failed canary halts the
pipeline, hyperparameters are not changed and seeds are not rerolled.

Criteria test engineering health (no collapse, live gradients, sane dual variable, a feasible checkpoint, a
non-degenerate dose response), not performance. Their thresholds were calibrated on historical logs only (13 healthy
runs and the 2 collapsed coordinated n = 3 runs, first 1000 episodes; behavioural thresholds on validation patients
25-99 of the saved evaluation), never on the new learner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.data import selection_keys  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy, FixedDose  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from oncorl.v2rl.train import train  # noqa: E402
from v2rl_preflight import replay_integrity  # noqa: E402

REG, RESULT = "canary_preregistration.json", "canary_result.json"
SEED, EPISODES, BLOCK = 0, 1000, 100
THRESHOLDS = {"zero_grad_block_max": 0.05, "saturation_block_max": 0.9, "preact_gt5_last200_max": 0.25,
              "lambda_end_max": 1.0, "max_dose_share_max": 0.75, "hold_share_max": 0.5, "spearman_max": 0.0}
CRITERIA = {
    "C1": "training completes the registered episodes; last.pt and best.pt parameters finite; the replay-integrity "
          "check of the preflight reports no problem on the canary's complete replay buffer",
    "C2": "actor gradients alive: in every 100-episode block of learning, the block mean of frac_zero_grad_oncology "
          "and of frac_zero_grad_toxicity is < 0.05, and every logged actor gradient norm is > 0",
    "C3": "no saturation collapse: in every 100-episode block of learning, the mean share of batch requests >= 99 "
          "mg/m2 (frac_request_ge99) and the mean share of each actor's outputs with |a| > 0.999 are < 0.9",
    "C4": "pre-activations bounded: mean frac_preact_gt5 of each actor over the last 200 episodes < 0.25",
    "C5": "dual variable not pinned: lambda (mean over ANC configurations) at the last selection evaluation < 1.0 "
          "(cap 5.0)",
    "C6": "at least one of the selection evaluations (every 250 episodes) is feasible (selection DSN <= kappa)",
    "C7": "non-degenerate dosing: best.pt on validation patients 0-24 x 4 ANC models (clean; the checkpoint-selection "
          "patients) gives a share of administered doses >= 99 mg/m2 < 0.75 and a share of visits held < 0.5",
    "C8": "dose responds to toxicity susceptibility: on the same episodes, the Spearman correlation between the "
          "per-episode mean administered dose and that patient/ANC model's fixed-100 DSN is < 0 (undefined or "
          "fewer than 20 dosed episodes counts as failure)",
}
CALIBRATION = {
    "C5_C6": "first 1000 episodes of the 13 healthy historical runs (TD3 n=1, coordinated n=1, coordinated n=3 seeds "
             "0/2/3): lambda at episode 1000 in [0.0, 0.13], every run has >= 1 feasible selection checkpoint; the 2 "
             "collapsed coordinated n=3 runs (seeds 1, 4): lambda 2.9-3.0, no feasible checkpoint",
    "C3": "old composition, share of batch requests clipped at 100 mg/m2 per 100-episode block: healthy max "
          "0.15-0.49, collapsed 1.0",
    "C7_C8": "final best.pt of 15 historical agents on validation patients 25-99 (clean): share of doses >= 99 mg/m2 "
             "0.02-0.31, share held 0.008-0.054, Spearman(mean dose, fixed-100 DSN) -0.10 to -0.86; fixed-100: 1.0",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def cmd_register(a) -> None:
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / REG).exists():
        sys.exit(f"{out / REG} exists; a registration is never overwritten")
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "git_head": _git(),
           "working_tree": "uncommitted changes present", "config": a.config, "config_sha256": _sha(ROOT / a.config),
           "seed": SEED, "episodes": EPISODES, "block_episodes": BLOCK, "criteria": CRITERIA,
           "thresholds": THRESHOLDS, "calibration_basis": CALIBRATION,
           "halting_rule": "any failed criterion halts the pipeline: no full training, no hyperparameter change, no "
                           "seed reroll, no rerun of the canary",
           "note": "the canary is the first 1000 episodes of the seed-0 run with the unchanged config; the full run "
                   "retrains seed 0 from scratch and its first 1000 episodes must reproduce the canary exactly"}
    (out / REG).write_text(json.dumps(reg, indent=2))
    print("registered", out / REG)


def feasible_flags(col: pd.Series) -> pd.Series:
    """Parse selection.csv ``sel_feasible``. The training loop writes float(selection DSN <= kappa), i.e. 1.0 / 0.0;
    booleans and their string forms are accepted too. Anything else is an error (never a silent False).
    (Erratum 2026-11-15: the first version compared the column to the string 'true' and therefore always returned
    False for the 1.0 / 0.0 floats; see results/v2rl/bounded_k10/canary/implementation_erratum.json.)"""
    def one(v) -> bool:
        t = str(v).strip().lower()
        if t in ("1", "1.0", "true"):
            return True
        if t in ("0", "0.0", "false"):
            return False
        raise ValueError(f"unparseable sel_feasible value {v!r}")
    return col.map(one).astype(bool)


def _blocks(up: pd.DataFrame, warmup: int) -> pd.DataFrame:
    u = up[up.episode >= warmup]
    return u.groupby(u.episode // BLOCK).mean(numeric_only=True)


def evaluate(out: Path, result_name: str = RESULT) -> dict:
    reg = json.loads((out / REG).read_text())
    th = reg["thresholds"]
    run = out / f"seed_{reg['seed']}"
    exp = load_experiment(run / "config.yaml")
    ep, up, sel = (pd.read_csv(run / f) for f in ("episodes.csv", "updates.csv", "selection.csv"))
    lr_last, lr_best = load_learner(run / "last.pt"), load_learner(run / "best.pt")
    res: dict[str, dict] = {}
    rep = replay_integrity(run)
    res["C1"] = {"passed": bool(len(ep) == reg["episodes"] and lr_last.parameters_finite()
                                and lr_best.parameters_finite() and rep["applicable"] and not rep["problems"]),
                 "episodes_logged": len(ep), "replay_integrity": rep}
    blk = _blocks(up, exp.train.warmup_episodes)
    zg = blk[["frac_zero_grad_oncology", "frac_zero_grad_toxicity"]].max()
    gn = up[["actor_grad_norm_oncology", "actor_grad_norm_toxicity"]].min()
    res["C2"] = {"passed": bool((zg < th["zero_grad_block_max"]).all() and (gn > 0).all()),
                 "max_block_mean_zero_grad_share": zg.to_dict(), "min_actor_grad_norm": gn.to_dict()}
    sat = blk[["frac_request_ge99", "act_sat999_oncology", "act_sat999_toxicity"]].max()
    res["C3"] = {"passed": bool((sat < th["saturation_block_max"]).all()), "max_block_mean": sat.to_dict(),
                 "block_mean_frac_request_ge99": blk.frac_request_ge99.round(4).tolist()}
    late = up[up.episode >= reg["episodes"] - 200][["frac_preact_gt5_oncology", "frac_preact_gt5_toxicity"]].mean()
    res["C4"] = {"passed": bool((late < th["preact_gt5_last200_max"]).all()), "last200_mean": late.to_dict()}
    lam_end = float(sel.lam_mean.iloc[-1])
    res["C5"] = {"passed": lam_end < th["lambda_end_max"], "lambda_end": lam_end, "lambda_cap": exp.reward.lam_max}
    feas = feasible_flags(sel.sel_feasible)
    res["C6"] = {"passed": bool(feas.any()), "n_feasible": int(feas.sum()), "n_selection_evals": len(sel),
                 "selection": sel[["episode", "sel_tumour_control", "sel_dsn", "sel_feasible",
                                   "lam_mean"]].to_dict("records")}
    env = DosingEnv(exp.env, exp.reward)
    pol, fixed = AgentPolicy(lr_best, "canary_best"), FixedDose(100.0)
    rows, doses, held = [], [], []
    for k in selection_keys(exp):
        o, v = run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)
        f, _ = run_episode(env, fixed, k, exp.noise.master_seed, exp.reward.kappa_days)
        given = [x["dose"] for x in v if not x["held"]]
        doses += given
        held += [x["held"] for x in v]
        rows.append({"patient_id": o["patient_id"], "anc_set": o["anc_set"], "tumour_control": o["tumour_control"],
                     "dsn_days": o["dsn_days"], "mean_dose": float(np.mean(given)) if given else np.nan,
                     "fixed100_dsn": f["dsn_days"]})
    sel_eval = pd.DataFrame(rows)
    sel_eval.to_csv(out / "canary_selection_patients.csv", index=False, float_format="%.6g")
    doses = np.asarray(doses)
    share_max = float((doses >= 99.0).mean()) if len(doses) else 1.0
    share_held = float(np.mean(held))
    res["C7"] = {"passed": share_max < th["max_dose_share_max"] and share_held < th["hold_share_max"],
                 "share_doses_ge99": share_max, "share_visits_held": share_held,
                 "mean_tumour_control": float(sel_eval.tumour_control.mean()),
                 "mean_dsn": float(sel_eval.dsn_days.mean())}
    d = sel_eval.dropna(subset=["mean_dose"])
    rho = float(spearmanr(d.mean_dose, d.fixed100_dsn).correlation) if len(d) >= 20 else float("nan")
    res["C8"] = {"passed": bool(np.isfinite(rho) and rho < th["spearman_max"]), "spearman": rho,
                 "dosed_episodes": len(d)}
    passed = all(r["passed"] for r in res.values())
    report = {"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "passed": passed, "criteria": res,
              "registration_sha256": _sha(out / REG)}
    (out / result_name).write_text(json.dumps(report, indent=2, default=str))
    lines = [f"# Canary result: {'PASSED' if passed else 'FAILED (pipeline halted)'}", "",
             f"registration `{REG}` (sha256 {report['registration_sha256'][:12]}), seed {reg['seed']}, "
             f"{reg['episodes']} episodes, config `{reg['config']}`", "", "| criterion | rule | result |",
             "|---|---|---|"]
    lines += [f"| {c} | {reg['criteria'][c]} | {'pass' if r['passed'] else '**FAIL**'} |" for c, r in res.items()]
    (out / result_name.replace(".json", ".md")).write_text("\n".join(lines) + "\n")
    for c, r in res.items():
        print(c, "PASS" if r["passed"] else "FAIL", {k: v for k, v in r.items() if k not in ("passed", "selection",
                                                                                         "replay_integrity")})
    print("CANARY PASSED" if passed else "CANARY FAILED: pipeline halted")
    return report


def cmd_run(a) -> None:
    out = ROOT / a.out
    reg = json.loads((out / REG).read_text())
    if _sha(ROOT / reg["config"]) != reg["config_sha256"]:
        sys.exit("config changed since registration; refusing to run")
    run = out / f"seed_{reg['seed']}"
    if (out / RESULT).exists() or (run / "episodes.csv").exists():
        sys.exit("a canary has already been run; it is never rerun")
    exp = load_experiment(ROOT / reg["config"])
    t0 = time.time()
    summary = train(exp, reg["seed"], run, stop_after_episodes=reg["episodes"])
    (run / "train_summary.json").write_text(json.dumps({**summary, "wall_s": time.time() - t0}, indent=2,
                                                       default=str))
    report = evaluate(out)
    sys.exit(0 if report["passed"] else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    sub.add_parser("run").add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--result-name", default=RESULT, help="never overwrites an existing result file")
    a = ap.parse_args()
    if a.cmd == "register":
        cmd_register(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        if (ROOT / a.out / a.result_name).exists():
            sys.exit(f"{a.result_name} exists; results are never overwritten (use --result-name)")
        sys.exit(0 if evaluate(ROOT / a.out, a.result_name)["passed"] else 1)


if __name__ == "__main__":
    main()
