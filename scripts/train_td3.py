#!/usr/bin/env python
"""Phase 3: train TD3 on the upstream AhnChemoEnv.

    # seconds-long smoke test (tiny budget, results/smoke/...)
    python scripts/train_td3.py --config configs/ahn_setting1.yaml --smoke

    # full training as configured (all seeds in the config), 4 seeds in parallel processes
    python scripts/train_td3.py --config configs/ahn_setting1.yaml --jobs 4

    # selected seeds / custom budget
    python scripts/train_td3.py --config configs/ahn_setting3.yaml --seeds 0 1 --total-steps 50000

Each run writes ``<output_dir>/td3/seed_<n>/`` with config.yaml, metadata.json, train_episodes.csv,
validation.csv and checkpoints/{best,last}.pt (+ step_<k>.pt if checkpoint_interval > 0).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from oncorl.config import ExperimentConfig
from oncorl.experiment import load_experiment
from oncorl.training import train_td3


def _train_one(cfg: ExperimentConfig, seed: int):
    return train_td3(cfg, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny budget, outputs under results/smoke/")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the config's training seeds")
    parser.add_argument("--total-steps", type=int, help="override train.total_steps")
    parser.add_argument("--output-dir", help="override output_dir")
    parser.add_argument("--jobs", type=int, default=1, help="train this many seeds in parallel processes")
    args = parser.parse_args()

    cfg = load_experiment(args.config, smoke=args.smoke, output_dir=args.output_dir)
    if args.seeds is not None:
        cfg.seeds = args.seeds
    if args.total_steps is not None:
        cfg.train.total_steps = args.total_steps
    print(f"Training TD3 on {cfg.env.env_id}: seeds {cfg.seeds}, {cfg.train.total_steps} steps each "
          f"-> {cfg.output_dir}/td3", flush=True)

    if args.jobs > 1 and len(cfg.seeds) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_train_one, [cfg] * len(cfg.seeds), cfg.seeds))
    else:
        results = [_train_one(cfg, s) for s in cfg.seeds]

    rows = [{"seed": s, **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(r).items()}}
            for s, r in zip(cfg.seeds, results)]
    summary = pd.DataFrame(rows)
    summary_path = Path(cfg.output_dir) / "td3" / "training_summary.csv"
    if summary_path.exists() and args.seeds is not None:  # keep rows of seeds trained in other invocations
        previous = pd.read_csv(summary_path)
        summary = pd.concat([previous[~previous["seed"].isin(cfg.seeds)], summary]).sort_values("seed")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
