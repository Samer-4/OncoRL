#!/usr/bin/env python
"""Train TD3 or MATD3 on the OncoRL v2 dosing environment (research only; not a clinical tool).

    python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0
    python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0 \
        --set agent.type=matd3 --set agent.combiner=hard_min --set noise.level=medium
    python scripts/v2rl_train.py ... --resume          # continue from <run_dir>/last.pt

The run directory is <output_dir>/<run name>/seed_<seed>. The run name defaults to
<agent>[-<combiner>][-exec][-hist]_<noise>_k<kappa> (matd3_seq: matd3_seq-adj<R>_<noise>_k<kappa>).
Set OMP_NUM_THREADS=1 when running several trainings in parallel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.train import train


def run_name(exp) -> str:
    a = exp.agent.type + (f"-{exp.agent.combiner}" if exp.agent.type == "matd3" else "")
    if exp.agent.type == "matd3_seq":
        a += f"-adj{exp.agent.seq_adjust_mg:g}"
    if exp.agent.type == "matd3_seq_bounded":
        a = f"matd3_seqb-adj{exp.agent.seq_adjust_mg:g}"
    if exp.agent.type == "matd3" and exp.agent.critic_input == "executed":
        a += "-exec"
    if exp.agent.n_step != 1:
        a += f"-n{exp.agent.n_step}"
    if exp.agent.observation != "base":
        a += "-hist" if exp.agent.observation == "history_v1" else f"-{exp.agent.observation}"
    k = f"k{exp.reward.kappa_days:g}" if exp.reward.mode == "lagrangian" else f"lam{exp.reward.lam:g}"
    return f"{a}_{exp.noise.level}_{k}"


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: every seed in the config, sequentially")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    exp = load_experiment(args.config, parse_sets(args.set))
    name = args.run_name or run_name(exp)
    seeds = [args.seed] if args.seed is not None else exp.seeds
    for s in seeds:
        run_dir = Path(exp.output_dir) / name / f"seed_{s}"
        print(f"training {name} seed {s} -> {run_dir}", flush=True)
        res = train(exp, s, run_dir, resume=args.resume, log=lambda m: print(m, flush=True))
        (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
