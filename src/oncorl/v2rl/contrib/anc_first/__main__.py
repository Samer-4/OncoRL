"""Command line for the ANC-first study (research only; simulated patients).

    python -m oncorl.v2rl.contrib.anc_first train --config configs/anc_first/lex_k10.yaml --seed 0 \
        --out results/studies/anc_first_k10/runs/lex_k10 [--resume]
    python -m oncorl.v2rl.contrib.anc_first select-delta --out results/studies/anc_first_k10/arm_d_selection
    python -m oncorl.v2rl.contrib.anc_first evaluate --kind anc_first --runs <arm runs dir> --group lex_k10 --out DIR
    python -m oncorl.v2rl.contrib.anc_first evaluate --kind rate_limited --runs results/v2rl/pilot/td3_clean_k10 \
        --group td3_stable_k10 --delta 10 --out DIR
    python -m oncorl.v2rl.contrib.anc_first probe --out DIR [...]
    python -m oncorl.v2rl.contrib.anc_first report --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

BASE_CONFIG = "configs/v2rl/pilot.yaml"
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
ROOT = Path(__file__).resolve().parents[5]


def _provenance(files, config, extra) -> dict:
    from oncorl.provenance import collect

    return collect(files=[f for f in files if Path(f).exists()], config=config, root=ROOT, strict=False, extra=extra)


def cmd_train(a) -> int:
    from oncorl.provenance import write_json

    from .config import load_arm_config
    from .train import train

    cfg = load_arm_config(a.config)
    run_dir = Path(a.out) / f"seed_{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(_provenance([a.config, cfg.base_config], cfg.to_dict(),
                           {"command": "train", "arm": cfg.arm, "seed": a.seed, "resume": a.resume}),
               run_dir / ("run_metadata_resume.json" if a.resume else "run_metadata.json"))
    res = train(cfg, a.seed, run_dir, resume=a.resume, log=lambda m: print(m, flush=True))
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return 0


def cmd_select_delta(a) -> int:
    from oncorl.provenance import write_json

    from .evaluate import select_delta

    out = Path(a.out)
    if (out / "selected_delta.json").exists():
        print(f"{out} already holds a selection; refusing to overwrite", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    tab, chosen = select_delta(a.config, a.runs, a.tuned, a.workers)
    tab.to_csv(out / "delta_selection_per_seed.csv", index=False)
    tab.attrs["frontier"].to_csv(out / "tune_frontier.csv", index=False)
    summ = tab.groupby("delta_up")[["tc", "dsn", "adj", "cum_dose"]].mean().reset_index()
    summ.to_csv(out / "delta_selection_summary.csv", index=False)
    (out / "selected_delta.json").write_text(json.dumps(
        {"selected_delta_up_mg": chosen if math.isfinite(chosen) else "inf",
         "criterion": "max mean over seeds of adj on train patients 0-99 x 4 ANC models (clean); tie -> larger delta",
         "base_runs": a.runs, "source": "tune", "noise": "clean"}, indent=2))
    write_json(_provenance([a.config, a.tuned], None, {"command": "select-delta"}), out / "run_metadata.json")
    print(summ.to_string(index=False))
    print(f"selected delta_up = {chosen}")
    return 0


def cmd_evaluate(a) -> int:
    from oncorl.provenance import write_json

    from .evaluate import anc_first_specs, rate_limited_specs, run_tasks, tasks_for, write_tables

    if (Path(a.out) / "episodes.csv").exists():
        print(f"{a.out} already holds an evaluation", file=sys.stderr)
        return 1
    mk = (lambda ck: anc_first_specs(a.runs, a.group, ck)) if a.kind == "anc_first" else \
        (lambda ck: rate_limited_specs(a.runs, a.group, float(a.delta), ck))
    best, last = mk("best"), mk("last")
    if not best:
        print("no checkpoints found", file=sys.stderr)
        return 1
    tasks = tasks_for(a.config, best, a.sources, a.noise) + tasks_for(a.config, last, ["report"], a.noise)
    print(f"{len(tasks)} episodes ({len(best)} seeds)", flush=True)
    ep, vis = run_tasks(tasks, a.workers)
    write_tables(ep, vis, a.out)
    write_json(_provenance([a.config], None, {"command": "evaluate", "kind": a.kind, "runs": a.runs,
                                              "group": a.group, "delta": a.delta, "seeds": len(best)}),
               Path(a.out) / "run_metadata.json")
    return 0


def cmd_rules_grid(a) -> int:
    """Post-hoc frontier sensitivity: the full historical ANC-titration grid (scripts/v2rl_study.py tuning_grid, 24
    rules) evaluated on the reporting and confirmation patients, clean and medium. Used to (a) add the rules tuned
    for intermediate kappa on training patients and (b) build a hindsight upper envelope on the evaluation patients."""
    import itertools

    from oncorl.provenance import write_json

    from .evaluate import run_tasks, tasks_for, write_tables

    if (Path(a.out) / "episodes.csv").exists():
        print(f"{a.out} already holds an evaluation", file=sys.stderr)
        return 1
    specs = []
    for st, dn, up in itertools.product((50, 60, 70, 80, 90, 100), (10, 20), (0, 10)):
        name = f"titrate_{st:g}_d{dn:g}_u{up:g}"
        specs.append({"kind": "rule", "params": {"kind": "titrate", "start": float(st), "down": float(dn),
                                                 "up": float(up)}, "name": name, "group": f"grid_{name}"})
    tasks = tasks_for(a.config, specs, ["report", "confirm"], ["clean", "medium"])
    print(f"{len(tasks)} episodes ({len(specs)} rules)", flush=True)
    ep, vis = run_tasks(tasks, a.workers)
    write_tables(ep, vis, a.out)
    write_json(_provenance([a.config], None, {"command": "rules-grid", "rules": len(specs)}),
               Path(a.out) / "run_metadata.json")
    return 0


def main(argv=None) -> int:
    import oncorl.v2rl.contrib.anc_first  # noqa: F401  (registers the agents)

    p = argparse.ArgumentParser(prog="python -m oncorl.v2rl.contrib.anc_first")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume", action="store_true")
    s = sub.add_parser("select-delta")
    s.add_argument("--config", default=BASE_CONFIG)
    s.add_argument("--runs", default="results/v2rl/pilot/td3_clean_k10")
    s.add_argument("--tuned", default=TUNED)
    s.add_argument("--workers", type=int, default=7)
    s.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--kind", choices=("anc_first", "rate_limited"), required=True)
    e.add_argument("--runs", required=True)
    e.add_argument("--group", required=True)
    e.add_argument("--delta", type=float, default=None)
    e.add_argument("--config", default=BASE_CONFIG)
    e.add_argument("--sources", nargs="+", default=["report", "confirm"])
    e.add_argument("--noise", nargs="+", default=["clean", "medium"])
    e.add_argument("--workers", type=int, default=7)
    e.add_argument("--out", required=True)
    g = sub.add_parser("rules-grid")
    g.add_argument("--config", default=BASE_CONFIG)
    g.add_argument("--workers", type=int, default=7)
    g.add_argument("--out", required=True)
    for name in ("probe", "report", "posthoc"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--workers", type=int, default=7)
        q.add_argument("--study", default="results/studies/anc_first_k10")
    a = p.parse_args(argv)
    if a.cmd == "evaluate" and a.kind == "rate_limited" and a.delta is None:
        p.error("--delta is required for rate_limited")
    if a.cmd in ("probe", "report"):
        mod = __import__(f"oncorl.v2rl.contrib.anc_first.{a.cmd}", fromlist=["main"])
        return mod.main(a)
    if a.cmd == "posthoc":
        from .report import main_posthoc

        return main_posthoc(a)
    return {"train": cmd_train, "select-delta": cmd_select_delta, "evaluate": cmd_evaluate,
            "rules-grid": cmd_rules_grid}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
