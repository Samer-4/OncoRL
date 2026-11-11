"""Per-episode metrics and summary statistics.

All metrics are computed from quantities the upstream simulator actually produces. Two of them use an
analysis threshold chosen by this project (not defined upstream) and are labelled as such:
``days_to_T_1pct`` / ``tumor_below_1pct`` use ``T / T_0 < 0.01``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from oncorl.envs.ahn_chemo import DEATH_THRESHOLD_FRACTION
from oncorl.evaluation.rollout import EpisodeRecord

#: Analysis threshold (this project's choice, *not* an upstream quantity) for "tumour reduced to 1 %".
TUMOR_RESPONSE_FRACTION = 0.01

#: Metrics summarised in tables (mean / std / median, and a bootstrap CI for the mean).
SUMMARY_METRICS: tuple[str, ...] = (
    "return",
    "died",
    "survival_days",
    "cumulative_dose",
    "mean_dose",
    "min_N_ratio",
    "final_N_ratio",
    "final_T_ratio",
    "mean_T_ratio",
    "tumor_below_1pct",
    "min_I",
    "max_B",
)


def episode_metrics(rec: EpisodeRecord) -> dict[str, float | int | str]:
    """Scalar outcome, toxicity-proxy, dosing and termination metrics for one episode."""
    n, t, i, b = (rec.states[:, k] for k in range(4))
    n0, t0 = float(n[0]), float(t[0])
    dose = rec.actions.sum(axis=1)  # act_dim == 1 for AhnChemoEnv
    t_ratio = t / t0
    below = np.flatnonzero(t_ratio < TUMOR_RESPONSE_FRACTION)
    return {
        "policy": rec.policy_name,
        "episode_seed": rec.episode_seed,
        "return": rec.episode_return,
        "length_steps": rec.length,
        "survival_days": rec.length * rec.step_days,
        "died": int(rec.terminated),  # upstream termination: N_{t+1} < 0.7 * N_0
        "truncated": int(rec.truncated),
        # Dose rate u is held constant over each step, so the administered amount is sum(u) * dt.
        "cumulative_dose": float(dose.sum() * rec.step_days),
        "mean_dose": float(dose.mean()),
        "min_N_ratio": float(np.min(n / n0)),  # normal-cell nadir; death threshold is 0.7
        "N_margin_to_death": float(np.min(n / n0) - DEATH_THRESHOLD_FRACTION),
        "final_N_ratio": float(n[-1] / n0),
        "final_T_ratio": float(t_ratio[-1]),
        "mean_T_ratio": float(np.mean(t_ratio)),
        "tumor_below_1pct": int(t_ratio[-1] < TUMOR_RESPONSE_FRACTION),
        "days_to_T_1pct": float(below[0] * rec.step_days) if below.size else float("nan"),
        "min_I": float(np.min(i)),
        "max_B": float(np.max(b)),
        "N0": n0,
        "T0": t0,
    }


def metrics_frame(records: Iterable[EpisodeRecord], **extra_columns) -> pd.DataFrame:
    """One row per episode; ``extra_columns`` (e.g. ``train_seed=0``) are broadcast to every row."""
    rows = [episode_metrics(r) for r in records]
    df = pd.DataFrame(rows)
    for key, value in extra_columns.items():
        df[key] = value
    return df


def bootstrap_mean_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for the mean (NaNs dropped)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("policy",),
    metrics: Sequence[str] = SUMMARY_METRICS,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean, std, median and bootstrap 95% CI of each metric for every group (over episodes)."""
    rows = []
    for key, g in df.groupby(list(group_cols), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row: dict[str, float | int | str] = dict(zip(group_cols, key))
        row["n_episodes"] = len(g)
        for m in metrics:
            v = g[m].to_numpy(dtype=np.float64)
            v = v[~np.isnan(v)]
            row[f"{m}_mean"] = float(v.mean()) if v.size else float("nan")
            row[f"{m}_std"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
            row[f"{m}_median"] = float(np.median(v)) if v.size else float("nan")
            lo, hi = bootstrap_mean_ci(v, n_boot=n_boot, seed=seed)
            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def across_seed_summary(df: pd.DataFrame, metric: str = "return", seed_col: str = "train_seed") -> pd.DataFrame:
    """Variability *between training seeds*: statistics of the per-seed mean of ``metric``."""
    rows = []
    for (policy, checkpoint), g in df.groupby(["policy", "checkpoint"], sort=False):
        per_seed = g.groupby(seed_col)[metric].mean()
        rows.append(
            {
                "policy": policy,
                "checkpoint": checkpoint,
                "n_seeds": int(per_seed.size),
                f"{metric}_seed_mean": float(per_seed.mean()),
                f"{metric}_seed_std": float(per_seed.std(ddof=1)) if per_seed.size > 1 else float("nan"),
                f"{metric}_seed_min": float(per_seed.min()),
                f"{metric}_seed_max": float(per_seed.max()),
                "per_seed": "; ".join(f"{int(s)}:{v:.2f}" for s, v in per_seed.items()),
            }
        )
    return pd.DataFrame(rows)


#: Differences smaller than this (in return units) are treated as ties. It absorbs numerical noise such as a
#: saturated actor emitting doses of 1e-8 instead of exactly 0, which otherwise shows up as a "significant"
#: difference of ~1e-5 against the no-treatment baseline.
TIE_TOLERANCE = 1e-2


def paired_difference(
    a: pd.DataFrame,
    b: pd.DataFrame,
    metric: str = "return",
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = TIE_TOLERANCE,
) -> dict[str, float]:
    """Paired comparison on matched patients: statistics of ``a[metric] - b[metric]`` per episode seed.

    ``frac_a_better`` / ``frac_tied`` use the practical-equivalence tolerance ``tol``.
    """
    merged = a[["episode_seed", metric]].merge(b[["episode_seed", metric]], on="episode_seed", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("no matched episode seeds between the two policies")
    diff = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).to_numpy(dtype=np.float64)
    lo, hi = bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
    return {
        "n_matched": int(diff.size),
        "mean_diff": float(diff.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "frac_a_better": float(np.mean(diff > tol)),
        "frac_tied": float(np.mean(np.abs(diff) <= tol)),
    }
