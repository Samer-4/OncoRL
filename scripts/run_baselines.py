#!/usr/bin/env python
"""Phase 2: simulate patients under the non-learning baseline policies and plot the results.

Every baseline is run on the same held-out test patients (``eval.test_episodes`` seeds starting at
``eval.test_seed_base``), so these numbers are directly comparable with the TD3 evaluation.

    python scripts/run_baselines.py --config configs/ahn_setting1.yaml
    python scripts/run_baselines.py --config configs/ahn_setting3.yaml --smoke

Outputs (under ``<output_dir>/baselines/``): episodes.csv (one row per episode), summary.csv,
example_patient_trajectories.csv (table view of the trajectory figure), trajectories.npz (all
trajectories, git-ignored) and figures/*.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from oncorl.envs import env_settings, provenance
from oncorl.evaluation.metrics import SUMMARY_METRICS, metrics_frame, summarize
from oncorl.evaluation.plotting import plot_episode_panels, plot_metric_strips, plot_population_panels
from oncorl.experiment import (
    build_baselines,
    experiment_test_seeds,
    load_experiment,
    make_experiment_env,
    records_long_frame,
    run_policies,
    save_records_npz,
)

METRICS_TO_PLOT = [
    ("return", "Return (undiscounted)"),
    ("cumulative_dose", "Cumulative dose Σu·Δt"),
    ("min_N_ratio", r"Normal-cell nadir min $N/N_0$"),
    ("final_T_ratio", r"Final tumour $T/T_0$"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny run written to results/smoke/")
    parser.add_argument("--episodes", type=int, help="override eval.test_episodes")
    parser.add_argument("--output-dir", help="override output_dir")
    args = parser.parse_args()

    cfg = load_experiment(args.config, smoke=args.smoke, output_dir=args.output_dir)
    if args.episodes is not None:
        cfg.eval.test_episodes = args.episodes
    out = Path(cfg.output_dir) / "baselines"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    env = make_experiment_env(cfg)
    seeds = experiment_test_seeds(cfg)
    policies = build_baselines(cfg, env.action_space)
    print(f"Running {len(policies)} baselines x {len(seeds)} patients on {cfg.env.env_id} ...")
    records = run_policies(env, policies, seeds)

    df = pd.concat([metrics_frame(recs) for recs in records.values()], ignore_index=True)
    df.to_csv(out / "episodes.csv", index=False)
    summary = summarize(df, ("policy",), SUMMARY_METRICS, n_boot=cfg.eval.bootstrap_samples)
    summary.to_csv(out / "summary.csv", index=False)
    with open(out / "run_info.json", "w") as f:
        json.dump({"env_settings": env_settings(env), "test_seeds": seeds, "provenance": provenance()}, f, indent=2)

    example_seed = seeds[0]  # first test patient: fixed in advance, not cherry-picked
    example = {name: recs[0] for name, recs in records.items()}
    example_table = records_long_frame({n: [r] for n, r in example.items()})
    example_table.to_csv(out / "example_patient_trajectories.csv", index=False)
    save_records_npz(records, out / "trajectories.npz")

    setting = cfg.env.env_id
    plot_episode_panels(
        example, out / "figures" / f"example_patient_{example_seed}.png",
        f"Baseline policies on one simulated patient (seed {example_seed}) — {setting}",
    )
    plot_population_panels(records, out / "figures" / "population.png",
                           f"Baseline policies across {len(seeds)} simulated patients — {setting}")
    plot_metric_strips(df, METRICS_TO_PLOT, out / "figures" / "metric_distributions.png",
                       f"Baseline outcomes on {len(seeds)} test patients — {setting}",
                       order=list(records), n_boot=cfg.eval.bootstrap_samples)

    cols = ["policy", "n_episodes", "return_mean", "return_std", "return_ci_lo", "return_ci_hi",
            "died_mean", "survival_days_mean", "cumulative_dose_mean", "min_N_ratio_mean", "final_T_ratio_median"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
