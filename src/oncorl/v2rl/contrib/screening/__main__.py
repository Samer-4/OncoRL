"""Command line of the architecture screening (research only; simulated patients).

    python -m oncorl.v2rl.contrib.screening train --config configs/screening/stage1/s1.yaml --seed 0 \
        --out results/studies/screening_stage1/runs/s1_lex_sac [--resume]
    python -m oncorl.v2rl.contrib.screening post-run --sandbox S1 --seed 0      # selection, evaluation, interventions
    python -m oncorl.v2rl.contrib.screening probe --sandbox S1                  # critic dose-direction probe
    python -m oncorl.v2rl.contrib.screening campaign --phase train|post|probe [--workers 3]
    python -m oncorl.v2rl.contrib.screening report --out results/studies/screening_stage1/report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[5]
STUDY = Path("results/studies/screening_stage1")
SANDBOX_ORDER = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
Q_SANDBOXES = ("S0", "S1", "S3", "S5", "S6")
SEEDS = (0, 1, 2)
PROBE_STATES = 100  # validation 25-49 x 4 ANC models


def _provenance(files, config, extra) -> dict:
    from oncorl.provenance import collect

    return collect(files=[f for f in files if Path(f).exists()], config=config, root=ROOT, strict=False, extra=extra)


def run_dir_of(sandbox: str, seed: int, stage: str = "stage1") -> Path:
    from .stages import group_of

    return STUDY / "runs" / group_of(sandbox, stage) / f"seed_{seed}"


def cmd_train(a) -> int:
    import time

    from oncorl.provenance import write_json

    from .config import load_config
    from .train import train

    cfg = load_config(a.config)
    run_dir = Path(a.out) / f"seed_{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    resume = a.resume or (run_dir / "trainer_state.json").exists()
    write_json(_provenance([a.config, cfg.base_config], cfg.to_dict(),
                           {"command": "train", "sandbox": cfg.sandbox, "seed": a.seed, "resume": resume}),
               run_dir / ("run_metadata_resume.json" if resume else "run_metadata.json"))
    t0 = time.time()
    res = train(cfg, a.seed, run_dir, resume=resume, log=lambda m: print(m, flush=True))
    res["wall_s_this_invocation"] = time.time() - t0
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return 0


def cmd_post_run(a) -> int:
    from oncorl.provenance import write_json

    from .stages import MULTI, counterfactual_run, evaluate_run, group_of, select_run

    group = group_of(a.sandbox, a.stage)
    rd = run_dir_of(a.sandbox, a.seed, a.stage)
    if not (rd / "train_summary.json").exists():
        print(f"{rd}: training not finished", file=sys.stderr)
        return 1
    ch = select_run(rd)
    ev = STUDY / "eval" / group / f"seed_{a.seed}"
    if not (ev / "episodes.csv").exists():
        evaluate_run(rd, a.sandbox, group, a.seed, ev, a.workers)
        write_json(_provenance([], None, {"command": "post-run/evaluate", "sandbox": a.sandbox, "seed": a.seed,
                                          "selection": ch}), ev / "run_metadata.json")
    if a.sandbox in MULTI:
        cf = STUDY / "counterfactual" / group / f"seed_{a.seed}"
        if not (cf / "episodes.csv").exists():
            counterfactual_run(rd, a.sandbox, group, a.seed, cf, a.workers)
            write_json(_provenance([], None, {"command": "post-run/counterfactual", "sandbox": a.sandbox,
                                              "seed": a.seed}), cf / "run_metadata.json")
    (STUDY / "eval" / group / f"seed_{a.seed}" / "post_done.json").write_text(json.dumps({"selection": ch}, indent=2))
    return 0


def cmd_probe(a) -> int:
    import pandas as pd

    from oncorl.v2rl.contrib.anc_first.probe import pair_table, summarise

    from .stages import probe_state

    out = STUDY / "probe" / a.sandbox
    if (out / "probe_summary.csv").exists():
        print(f"{out} already holds a probe")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SEEDS:
        rd = run_dir_of(a.sandbox, s, a.stage)
        ck = f"ep_{json.loads((rd / 'selection_choice.json').read_text())['pls_episode']:04d}"
        for i in range(a.states):
            rows += probe_state((a.sandbox, a.sandbox, str(rd), ck, s, i))
    df = pd.DataFrame(rows)
    df.to_csv(out / "probe_rows.csv", index=False)
    pairs = pair_table(df)
    pairs.to_csv(out / "probe_pairs.csv", index=False)
    summarise(pairs).to_csv(out / "probe_summary.csv", index=False)
    return 0


STAGE0_SCHEDULE = {"train.episodes": 30, "train.warmup_episodes": 10, "train.eval_every_episodes": 10,
                   "train.checkpoint_every_episodes": 10}


def cmd_stage0(a) -> int:
    """Controlled problem for every learner and a 30-episode OncoRL smoke run per sandbox (seed 99)."""
    import pandas as pd

    from .config import load_config
    from .gates import controlled_problem
    from .train import train

    out = STUDY / "stage0"
    out.mkdir(parents=True, exist_ok=True)
    if a.part in ("all", "controlled"):
        rows = [controlled_problem(sb, 1 if sb in ("S2", "S4") else 0) for sb in SANDBOX_ORDER]
        (out / "controlled_problem.json").write_text(json.dumps(rows, indent=2))
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if a.part in ("all", "smoke"):
        summ = []
        for sb in SANDBOX_ORDER:
            cfg = load_config(f"configs/screening/stage1/{sb.lower()}.yaml", {"base_overrides": STAGE0_SCHEDULE})
            rd = out / "smoke" / sb
            res = train(cfg, 99, rd, resume=(rd / "trainer_state.json").exists(), log=lambda m: print(m, flush=True))
            ep = pd.read_csv(rd / "episodes.csv")
            upd = pd.read_csv(rd / "updates.csv") if (rd / "updates.csv").exists() else pd.DataFrame()
            late = upd[upd.episode >= upd.episode.quantile(0.5)] if len(upd) else upd
            rec = {"sandbox": sb, "episodes": int(res["episode"]), "finite": bool(
                pd.api.types.is_numeric_dtype(ep.tumour_control) and ep.select_dtypes("number").notna().all().all()),
                   "mean_request_last10": float(ep.mean_request.tail(10).mean()),
                   "share_requests_ge99_last10": float(ep.frac_request_ge99.tail(10).mean()),
                   "requested_hold_share_last10": float((ep.requested_holds / ep.env_steps).tail(10).mean())}
            for col in ("act_sat", "ceil_sat", "frac_sat", "act_sat_low", "act_sat_high", "ceil_sat_high",
                        "frac_sat_high", "x_grad_norm", "o_grad_norm", "actor_grad_norm", "clipfrac", "clipfrac_x",
                        "alpha", "alpha_x", "alpha_o", "gate_infeasible_frac", "x_infeasible_frac"):
                if col in late:
                    rec[f"late_{col}"] = float(late[col].mean())
            summ.append(rec)
        pd.DataFrame(summ).to_csv(out / "smoke_summary.csv", index=False)
        print(pd.DataFrame(summ).T.to_string(), flush=True)
    return 0


def jobs_for(phase: str, stage: str, py: str):
    from .launcher import Job
    from .stages import MULTI, config_for, group_of

    jobs = []
    logs = STUDY / "logs"
    for sb in SANDBOX_ORDER:
        group = group_of(sb, stage)
        if phase == "probe":
            if sb in Q_SANDBOXES:
                jobs.append(Job(f"probe/{sb}", [py, "-m", "oncorl.v2rl.contrib.screening", "probe", "--sandbox", sb],
                                STUDY / "probe" / sb / "probe_summary.csv", STUDY / "probe" / sb / ".lock",
                                logs / f"probe_{sb}.log"))
            continue
        for s in SEEDS:
            rd = STUDY / "runs" / group / f"seed_{s}"
            if phase == "train":
                jobs.append(Job(f"train/{sb}/seed_{s}", [py, "-m", "oncorl.v2rl.contrib.screening", "train",
                                                         "--config", config_for(sb, stage), "--seed", str(s),
                                                         "--out", str(rd.parent)],
                                rd / "train_summary.json", rd / ".lock", logs / f"train_{sb}_s{s}.log"))
            else:
                ev = STUDY / "eval" / group / f"seed_{s}"
                jobs.append(Job(f"post/{sb}/seed_{s}", [py, "-m", "oncorl.v2rl.contrib.screening", "post-run",
                                                        "--sandbox", sb, "--seed", str(s)],
                                ev / "post_done.json", ev.parent / f".lock_seed_{s}", logs / f"post_{sb}_s{s}.log",
                                extra={"multi": sb in MULTI}))
    return jobs


def cmd_campaign(a) -> int:
    from .launcher import Launcher

    jobs = jobs_for(a.phase, a.stage, sys.executable)
    res = Launcher(jobs, max_workers=a.workers, start_level=a.start_level, pause_level=a.pause_level,
                   resume_level=a.start_level, resource_log=STUDY / "resources.csv",
                   summary=STUDY / "launcher_summary.json", log=lambda m: print(m, flush=True)).run()
    failed = [j for j in res["jobs"] if j["status"] in ("failed", "interrupted")]
    print(json.dumps({"jobs": len(res["jobs"]), "failed": failed, "incidents": len(res["incidents"])}, indent=1))
    return 1 if failed else 0


def main(argv=None) -> int:
    import oncorl.v2rl.contrib.screening  # noqa: F401  (registers the agents)

    p = argparse.ArgumentParser(prog="python -m oncorl.v2rl.contrib.screening")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume", action="store_true")
    r = sub.add_parser("post-run")
    r.add_argument("--sandbox", choices=SANDBOX_ORDER, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--stage", default="stage1")
    r.add_argument("--workers", type=int, default=1)
    q = sub.add_parser("probe")
    q.add_argument("--sandbox", choices=Q_SANDBOXES, required=True)
    q.add_argument("--stage", default="stage1")
    q.add_argument("--states", type=int, default=PROBE_STATES)
    c = sub.add_parser("campaign")
    c.add_argument("--phase", choices=("train", "post", "probe"), required=True)
    c.add_argument("--stage", default="stage1")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--start-level", type=int, default=20)
    c.add_argument("--pause-level", type=int, default=10)
    z = sub.add_parser("stage0")
    z.add_argument("--part", choices=("all", "controlled", "smoke"), default="all")
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--study", default=str(STUDY))
    a = p.parse_args(argv)
    if a.cmd == "report":
        from .report import main as report_main

        return report_main(a)
    return {"train": cmd_train, "post-run": cmd_post_run, "probe": cmd_probe, "campaign": cmd_campaign,
            "stage0": cmd_stage0}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
