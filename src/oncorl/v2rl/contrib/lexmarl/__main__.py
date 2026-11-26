"""Command line of the lexicographic multi-agent study (research only; simulated patients).

    python -m oncorl.v2rl.contrib.lexmarl train --config configs/lexmarl/lmatd3_clean_k10.yaml --seed 0 \
        --out results/studies/lexmarl_k10/runs/lmatd3_clean_k10 [--resume]
    python -m oncorl.v2rl.contrib.lexmarl train-k4 --seed 0 --out results/studies/lexmarl_k10/runs/td3_k4
    python -m oncorl.v2rl.contrib.lexmarl select --runs <arm runs dir> --kind lexmarl|k4 [--train-noise mixture]
    python -m oncorl.v2rl.contrib.lexmarl evaluate --kind lexmarl|anc_first|historical --runs DIR --group G --out DIR
    python -m oncorl.v2rl.contrib.lexmarl counterfactual --runs DIR --group G --out DIR
    python -m oncorl.v2rl.contrib.lexmarl probe|report --out DIR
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
STUDY = "results/studies/lexmarl_k10"
K4_CONFIG = "configs/lexmarl/td3_k4.yaml"


def _provenance(files, config, extra) -> dict:
    from oncorl.provenance import collect

    return collect(files=[f for f in files if Path(f).exists()], config=config, root=ROOT, strict=False, extra=extra)


def cmd_train(a) -> int:
    from oncorl.provenance import write_json

    from .config import load_config
    from .train import train

    cfg = load_config(a.config)
    run_dir = Path(a.out) / f"seed_{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(_provenance([a.config, cfg.base_config], cfg.to_dict(),
                           {"command": "train", "arm": cfg.arm, "train_noise": cfg.train_noise, "seed": a.seed,
                            "resume": a.resume}),
               run_dir / ("run_metadata_resume.json" if a.resume else "run_metadata.json"))
    res = train(cfg, a.seed, run_dir, resume=a.resume, log=lambda m: print(m, flush=True))
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return 0


def cmd_train_k4(a) -> int:
    from oncorl.provenance import write_json

    from .frozen import train_chunked

    run_dir = Path(a.out) / f"seed_{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    resumed = (run_dir / "trainer_state.json").exists()
    write_json(_provenance([a.config, "src/oncorl/v2rl/train.py", "src/oncorl/v2rl/learners.py"], None,
                           {"command": "train-k4", "seed": a.seed, "resume": resumed,
                            "trainer": "frozen oncorl.v2rl.train, chunked resume"}),
               run_dir / ("run_metadata_resume.json" if resumed else "run_metadata.json"))
    import time

    t0 = time.time()
    res = train_chunked(a.config, a.seed, run_dir, log=lambda m: print(m, flush=True))
    res["wall_s_this_invocation"] = time.time() - t0
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return 0


def cmd_select(a) -> int:
    from .selection_run import select_runs

    select_runs(a.runs, a.kind, a.train_noise, a.workers, a.config)
    return 0


def cmd_evaluate(a) -> int:
    from oncorl.provenance import write_json

    from .evaluate import run_tasks, tasks_for, write_tables
    from .plan import arm_specs

    if (Path(a.out) / "episodes.csv").exists():
        print(f"{a.out} already holds an evaluation", file=sys.stderr)
        return 1
    main_specs, last_specs, hist_specs = arm_specs(a.runs, a.group, a.kind, primary=a.primary)
    if not main_specs:
        print("no checkpoints found", file=sys.stderr)
        return 1
    tasks = tasks_for(a.config, main_specs, a.sources, a.noise) + tasks_for(a.config, last_specs, ["report"], a.noise)
    tasks += tasks_for(a.config, hist_specs, a.hist_sources, a.noise)
    print(f"{len(tasks)} episodes ({len(main_specs)} seeds; {len(hist_specs)} distinct secondary-rule checkpoints)",
          flush=True)
    ep, vis = run_tasks(tasks, a.workers)
    write_tables(ep, vis, a.out)
    ckpts = [s["ckpt"] for s in main_specs + last_specs + hist_specs]
    write_json(_provenance([a.config], None, {"command": "evaluate", "kind": a.kind, "runs": a.runs,
                                              "group": a.group, "primary": a.primary, "checkpoints": ckpts}),
               Path(a.out) / "run_metadata.json")
    return 0


def cmd_counterfactual(a) -> int:
    from oncorl.provenance import write_json

    from .evaluate import run_tasks, tasks_for, write_tables
    from .plan import counterfactual_specs

    if (Path(a.out) / "episodes.csv").exists():
        print(f"{a.out} already holds an evaluation", file=sys.stderr)
        return 1
    tasks = []
    for specs, nz in counterfactual_specs(a.runs, a.group, a.arm).values():
        tasks += tasks_for(a.config, specs, ["report"], nz)
    print(f"{len(tasks)} counterfactual episodes", flush=True)
    ep, vis = run_tasks(tasks, a.workers)
    write_tables(ep, vis, a.out)
    write_json(_provenance([a.config], None, {"command": "counterfactual", "runs": a.runs, "group": a.group}),
               Path(a.out) / "run_metadata.json")
    return 0


def main(argv=None) -> int:
    import oncorl.v2rl.contrib.lexmarl  # noqa: F401  (registers the agents)

    p = argparse.ArgumentParser(prog="python -m oncorl.v2rl.contrib.lexmarl")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume", action="store_true")
    k = sub.add_parser("train-k4")
    k.add_argument("--config", default=K4_CONFIG)
    k.add_argument("--seed", type=int, required=True)
    k.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--runs", required=True)
    s.add_argument("--kind", choices=("lexmarl", "k4", "anc_first_log"), required=True)
    s.add_argument("--train-noise", default="clean", choices=("clean", "mixture"))
    s.add_argument("--config", default="configs/v2rl/pilot.yaml")
    s.add_argument("--workers", type=int, default=7)
    e = sub.add_parser("evaluate")
    e.add_argument("--kind", choices=("lexmarl", "anc_first", "historical"), required=True)
    e.add_argument("--runs", required=True)
    e.add_argument("--group", required=True)
    e.add_argument("--primary", choices=("pls", "historical"), default="pls")
    e.add_argument("--config", default="configs/v2rl/pilot.yaml")
    e.add_argument("--sources", nargs="+", default=["report", "confirm"])
    e.add_argument("--noise", nargs="+", default=["clean", "medium"])
    e.add_argument("--hist-sources", nargs="+", default=["report"])
    e.add_argument("--workers", type=int, default=7)
    e.add_argument("--out", required=True)
    c = sub.add_parser("counterfactual")
    c.add_argument("--runs", required=True)
    c.add_argument("--group", required=True)
    c.add_argument("--arm", choices=("lmatd3", "sdc"), required=True)
    c.add_argument("--config", default="configs/v2rl/pilot.yaml")
    c.add_argument("--workers", type=int, default=7)
    c.add_argument("--out", required=True)
    for name in ("probe", "report"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--workers", type=int, default=7)
        q.add_argument("--study", default=STUDY)
    a = p.parse_args(argv)
    if a.cmd in ("probe", "report"):
        mod = __import__(f"oncorl.v2rl.contrib.lexmarl.{a.cmd}", fromlist=["main"])
        return mod.main(a)
    return {"train": cmd_train, "train-k4": cmd_train_k4, "select": cmd_select, "evaluate": cmd_evaluate,
            "counterfactual": cmd_counterfactual}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
