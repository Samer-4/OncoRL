#!/usr/bin/env python
"""Phase 4: evaluate trained TD3 checkpoints against the baselines on matched, held-out test patients.

    python scripts/evaluate.py --config configs/ahn_setting1.yaml
    python scripts/evaluate.py --config configs/ahn_setting1.yaml --smoke        # after train_td3.py --smoke

For every training seed found under ``<output_dir>/td3/seed_*`` and every requested checkpoint
(``best``, ``last``), the deterministic actor is rolled out on the same test-patient seeds as every
baseline. Outputs go to ``<output_dir>/evaluation/``: episodes.csv, summary_pooled.csv,
td3_per_seed.csv, td3_across_seeds.csv, paired_differences.csv, summary.md and figures/*.png
(each figure has a CSV table view next to it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.agents.td3 import TD3Agent, TD3Policy
from oncorl.envs import UPSTREAM_COMMIT, env_settings, provenance
from oncorl.evaluation.metrics import (
    SUMMARY_METRICS,
    TIE_TOLERANCE,
    across_seed_summary,
    metrics_frame,
    paired_difference,
    summarize,
)
from oncorl.evaluation.plotting import (
    plot_dose_schedules,
    plot_episode_panels,
    plot_learning_curves,
    plot_metric_strips,
    plot_population_panels,
)
from oncorl.evaluation.report import build_report
from oncorl.evaluation.rollout import evaluate_policy
from oncorl.experiment import (
    build_baselines,
    discover_td3_runs,
    experiment_test_seeds,
    experiment_validation_seeds,
    load_experiment,
    make_experiment_env,
    records_long_frame,
    run_policies,
)
from oncorl.seeding import preserved_global_numpy_rng

STRIP_METRICS = [
    ("return", "Return (undiscounted)"),
    ("died", "Died (mean = death rate)"),
    ("cumulative_dose", "Cumulative dose Σu·Δt"),
    ("min_N_ratio", r"Normal-cell nadir min $N/N_0$"),
    ("final_T_ratio", r"Final tumour $T/T_0$"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoints", nargs="+", default=["best", "last"], choices=["best", "last"])
    parser.add_argument("--episodes", type=int, help="override eval.test_episodes")
    parser.add_argument("--output-dir", help="override output_dir")
    parser.add_argument("--example-exclude", nargs="*", default=["random_uniform"],
                        help="baselines left out of the single-patient figure (clutter)")
    args = parser.parse_args()

    cfg = load_experiment(args.config, smoke=args.smoke, output_dir=args.output_dir)
    if args.episodes is not None:
        cfg.eval.test_episodes = args.episodes
    runs = discover_td3_runs(cfg)
    if not runs:
        raise SystemExit(f"No TD3 runs with checkpoints under {cfg.output_dir}/td3 — run scripts/train_td3.py first.")
    out = Path(cfg.output_dir) / "evaluation"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    env = make_experiment_env(cfg)
    seeds = experiment_test_seeds(cfg)
    val_seeds = experiment_validation_seeds(cfg)
    baselines = build_baselines(cfg, env.action_space)
    baseline_names = [p.name for p in baselines]
    print(f"Evaluating TD3 seeds {sorted(runs)} ({', '.join(args.checkpoints)}) and {len(baselines)} baselines "
          f"on {len(seeds)} test patients of {cfg.env.env_id} ...")

    # ---- rollouts on matched test patients --------------------------------------------------
    base_records = run_policies(env, baselines, seeds)
    frames = [metrics_frame(recs, checkpoint="-", train_seed=-1, checkpoint_step=np.nan)
              for recs in base_records.values()]
    td3_records: dict[tuple[str, int], list] = {}
    for seed, run_dir in runs.items():
        for ckpt in args.checkpoints:
            agent = TD3Agent.load(run_dir / "checkpoints" / f"{ckpt}.pt")
            with preserved_global_numpy_rng():
                recs = evaluate_policy(env, TD3Policy(agent, name="td3"), seeds)
            td3_records[(ckpt, seed)] = recs
            frames.append(metrics_frame(recs, checkpoint=ckpt, train_seed=seed,
                                        checkpoint_step=agent.checkpoint_extra.get("step", np.nan)))
    df = pd.concat(frames, ignore_index=True)
    df["label"] = np.where(df["policy"] == "td3", "td3_" + df["checkpoint"].astype(str), df["policy"])
    df.to_csv(out / "episodes.csv", index=False)

    # ---- statistics ------------------------------------------------------------------------
    order = [f"td3_{c}" for c in args.checkpoints] + baseline_names
    pooled = summarize(df, ("label",), SUMMARY_METRICS, n_boot=cfg.eval.bootstrap_samples)
    pooled = pooled.set_index("label").loc[order].reset_index()
    pooled.to_csv(out / "summary_pooled.csv", index=False)
    td3_df = df[df["policy"] == "td3"]
    per_seed = summarize(td3_df, ("label", "train_seed"), ("return", "died", "cumulative_dose", "min_N_ratio",
                                                           "final_T_ratio"), n_boot=cfg.eval.bootstrap_samples)
    per_seed.to_csv(out / "td3_per_seed.csv", index=False)
    across = across_seed_summary(td3_df)
    across.to_csv(out / "td3_across_seeds.csv", index=False)

    paired_rows = []
    for ckpt in args.checkpoints:
        for b in baseline_names:
            diffs = []
            for seed in runs:
                a = td3_df[(td3_df["checkpoint"] == ckpt) & (td3_df["train_seed"] == seed)]
                res = paired_difference(a, df[df["policy"] == b], "return", n_boot=cfg.eval.bootstrap_samples)
                diffs.append(res)
                paired_rows.append({"checkpoint": ckpt, "baseline": b, "train_seed": seed, **res})
            md = np.array([d["mean_diff"] for d in diffs])
            paired_rows.append({
                "checkpoint": ckpt, "baseline": b, "train_seed": "all",
                "mean_diff": float(md.mean()),
                "seed_std": float(md.std(ddof=1)) if md.size > 1 else float("nan"),
                "n_seeds": int(md.size),
                "n_seeds_positive": int(np.sum(md > TIE_TOLERANCE)),
                "n_seeds_tied": int(np.sum(np.abs(md) <= TIE_TOLERANCE)),
                "n_seeds_ci_above_0": int(sum(d["ci_lo"] > TIE_TOLERANCE for d in diffs)),
                "n_seeds_ci_below_0": int(sum(d["ci_hi"] < -TIE_TOLERANCE for d in diffs)),
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out / "paired_differences.csv", index=False)

    # ---- figures ---------------------------------------------------------------------------
    figures = []
    # learning curves, with baselines evaluated on the *validation* patients for reference
    eval_logs = {s: pd.read_csv(d / "validation.csv") for s, d in runs.items()}
    train_logs = {s: pd.read_csv(d / "train_episodes.csv") if (d / "train_episodes.csv").stat().st_size > 1
                  else pd.DataFrame() for s, d in runs.items()}
    val_records = run_policies(env, baselines, val_seeds)
    val_means = {n: float(np.mean([r.episode_return for r in recs])) for n, recs in val_records.items()}
    refs = dict(sorted(val_means.items(), key=lambda kv: -kv[1])[:2])
    figures.append(plot_learning_curves(eval_logs, train_logs, fig_dir / "learning_curves.png",
                                        f"TD3 learning curves — {cfg.env.env_id}", references=refs))
    curves_table = pd.concat([d.assign(train_seed=s) for s, d in eval_logs.items()])
    curves_table.to_csv(fig_dir / "learning_curves.csv", index=False)
    pd.DataFrame([{"baseline": n, "validation_return_mean": v} for n, v in val_means.items()]).to_csv(
        fig_dir / "learning_curves_baseline_refs.csv", index=False)

    figures.append(plot_metric_strips(df, STRIP_METRICS, fig_dir / "test_metric_distributions.png",
                                      f"Test outcomes on {len(seeds)} matched patients — {cfg.env.env_id}",
                                      order=order, policy_col="label", n_boot=cfg.eval.bootstrap_samples))
    seed_means = (td3_df.groupby(["label", "train_seed"])[["return", "cumulative_dose", "died"]].mean().reset_index())
    base_means = df[df["policy"] != "td3"].groupby("label")[["return", "cumulative_dose", "died"]].mean().reset_index()
    seed_table = pd.concat([seed_means, base_means.assign(train_seed=-1)], ignore_index=True)
    seed_table.to_csv(fig_dir / "seed_means.csv", index=False)
    figures.append(plot_metric_strips(
        seed_table, [("return", "Mean test return"), ("cumulative_dose", "Mean cumulative dose"),
                     ("died", "Death rate")],
        fig_dir / "seed_means.png",
        "Per-training-seed means over the test patients (TD3: one dot per training seed; baselines: one value)",
        order=order, policy_col="label", n_boot=cfg.eval.bootstrap_samples,
        note="dots: training seeds · bar: mean over seeds · line: bootstrap 95% CI over seeds (coarse with 5 seeds)"))

    # representative TD3 seed = the one with the median mean test return (not the best one)
    main_ckpt = args.checkpoints[0]
    seed_rank = td3_df[td3_df["checkpoint"] == main_ckpt].groupby("train_seed")["return"].mean().sort_values()
    rep_seed = int(seed_rank.index[(len(seed_rank) - 1) // 2])
    td3_label = f"td3_{main_ckpt}"
    example = {td3_label: td3_records[(main_ckpt, rep_seed)][0]}
    example.update({n: recs[0] for n, recs in base_records.items() if n not in args.example_exclude})
    figures.append(plot_episode_panels(
        example, fig_dir / f"example_patient_{seeds[0]}.png",
        f"Illustrative single patient (test seed {seeds[0]}); TD3 = median-performing training seed "
        f"{rep_seed} — {cfg.env.env_id}"))
    records_long_frame({k: [v] for k, v in example.items()}).to_csv(
        fig_dir / f"example_patient_{seeds[0]}.csv", index=False)

    population = {td3_label: [r for (c, _s), recs in td3_records.items() if c == main_ckpt for r in recs]}
    population.update(base_records)
    figures.append(plot_population_panels(
        population, fig_dir / "population.png",
        f"Test patients (n={len(seeds)}); {td3_label} pools {len(runs)} training seed(s) — {cfg.env.env_id}"))

    schedules = {f"{td3_label} · seed {s}": td3_records[(main_ckpt, s)] for s in sorted(runs)}
    schedules.update({n: base_records[n] for n in ("tumor_feedback", "constant_0.5", "max_dose") if n in base_records})
    figures.append(plot_dose_schedules(schedules, fig_dir / "dose_schedules.png",
                                       f"Dose schedules on test patients — {cfg.env.env_id}"))

    # ---- report ----------------------------------------------------------------------------
    settings = env_settings(env)
    report = build_report(
        name=cfg.name, env_settings=settings, upstream_commit=UPSTREAM_COMMIT, test_seeds=seeds,
        validation_seeds=val_seeds, train_seeds=sorted(runs), total_steps=cfg.train.total_steps,
        pooled=pooled, across=across, paired=paired,
        figures=[str(Path(f).relative_to(out)) for f in figures],
    )
    (out / "summary.md").write_text(report)
    with open(out / "run_info.json", "w") as f:
        json.dump({"env_settings": settings, "test_seeds": seeds, "validation_seeds": val_seeds,
                   "td3_runs": {s: str(d) for s, d in runs.items()}, "representative_seed": rep_seed,
                   "provenance": provenance()}, f, indent=2)
    print(report)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
