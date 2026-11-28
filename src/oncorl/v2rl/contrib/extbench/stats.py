"""Statistics of the external benchmark: the canonical method at pre-specified, multiplicity-adjusted levels.

The estimators are those of :mod:`oncorl.v2rl.stats` (``Panel``; hierarchical patient x seed bootstrap; seed-level t
interval; matched-toxicity ``adj = TC - F(DSN)``), unchanged. Two additions, both pre-registered
(``docs/research/external_benchmark_specification.md`` §9):

* :func:`boot_replicates` runs the canonical bootstrap loop (same random-number order as
  ``oncorl.v2rl.stats.bootstrap``) and keeps the replicates, so percentile intervals can be read at any level;
  at 95 % it reproduces ``bootstrap`` exactly (tested).
* :func:`seed_interval` is ``oncorl.v2rl.stats.seed_t`` at a chosen level (identical at 95 %, tested).

Deterministic competitors (the optimised rule, planners with a fixed planning seed, the oracle) enter the panel as
arms whose single outcome is replicated over the champion's five seed labels in their own family. For a contrast
``champion - deterministic`` the bootstrap then resamples only patients and champion seeds, and the Welch interval
with zero variance in the second arm equals the one-sample t against a fixed comparator, i.e. exactly the
canonical ``X - D`` treatment of the rule (tested).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from oncorl.v2rl.stats import Panel, StudyDesign
from oncorl.v2rl.stats.design import DEFAULT_SEED

MARGIN = 0.05  # equivalence / practical-significance margin on adj (as in the SAC study, P3)


def replicate_deterministic(rows: pd.DataFrame, seeds) -> pd.DataFrame:
    """Rows of a deterministic arm (one outcome per patient x ANC model) replicated over ``seeds``."""
    if rows.duplicated(["patient_id", "anc_set"]).any():
        raise ValueError("a deterministic arm must have one row per patient x ANC model")
    return pd.concat([rows.assign(seed=int(s)) for s in seeds], ignore_index=True)


def boot_replicates(p: Panel, n: int, seed: int = DEFAULT_SEED) -> tuple[dict, pd.DataFrame]:
    """(point metrics, replicate table) with the canonical hierarchical bootstrap's random-number order."""
    families = p.design.families
    rng = np.random.default_rng(seed)
    point = p.metrics()
    reps = []
    for _ in range(n):
        rows = p.resample_rows(rng)
        fam, sd = {}, {}
        for L, (tc, _) in p.arms.items():
            k = tc.shape[1]
            if families[L] not in fam:
                fam[families[L]] = rng.integers(0, k, k)
            sd[L] = fam[families[L]] if len(fam[families[L]]) == k else rng.integers(0, k, k)
        reps.append(p.metrics(rows, sd))
    return point, pd.DataFrame(reps)


def seed_interval(p: Panel, x: str, y: str, m: str, level: float = 0.95) -> dict:
    """Seed-level t interval of ``x - y`` for metric ``m`` at ``level`` (canonical estimator)."""
    ps = p.per_seed()
    d = p.design
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if d.families[x] == d.families[y]:
            a = ps[x].set_index("seed")[m]
            b = ps[y].set_index("seed")[m].reindex(a.index)
            dd = (a - b).to_numpy()
            se, df, est, kind = dd.std(ddof=1) / np.sqrt(len(dd)), len(dd) - 1, dd.mean(), "paired t (seeds)"
        else:
            a, b = ps[x][m].to_numpy(), ps[y][m].to_numpy()
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            se = np.sqrt(va + vb)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            est, kind = a.mean() - b.mean(), "Welch t (seeds)"
        q = sps.t.ppf(0.5 + level / 2, df)
    return {"t_point": float(est), "t_lo": float(est - q * se), "t_hi": float(est + q * se), "t_df": float(df),
            "t_kind": kind}


@dataclass(frozen=True)
class Call:
    label: str
    reason: str


def call(boot_lo, boot_hi, t_lo, t_hi, eq_boot, eq_t, margin: float = MARGIN) -> Call:
    """Pre-registered decision: superior / inferior if both test intervals exclude 0 on the same side; equivalent if
    both equivalence intervals lie inside (-margin, +margin); otherwise inconclusive."""
    vals = [boot_lo, boot_hi, t_lo, t_hi]
    if not np.all(np.isfinite(vals)):
        return Call("inconclusive", "an interval is undefined")
    if boot_lo > 0 and t_lo > 0:
        return Call("superior", "both intervals > 0")
    if boot_hi < 0 and t_hi < 0:
        return Call("inferior", "both intervals < 0")
    if np.all(np.isfinite(list(eq_boot) + list(eq_t))) and min(eq_boot[0], eq_t[0]) > -margin and \
            max(eq_boot[1], eq_t[1]) < margin:
        return Call("equivalent", f"both equivalence intervals within +-{margin}")
    return Call("inconclusive", "intervals include 0 and exceed the equivalence margin")


def contrast_report(p: Panel, contrasts, n_boot: int = 2000, family_size: int | None = None,
                    seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Every contrast (x, y) on tc / dsn / adj: point, 95 % and multiplicity-adjusted intervals, decision.

    ``family_size`` = number of contrasts in the confirmatory family (Bonferroni); test level 1 - 0.05/m, equivalence
    level 1 - 2 * 0.05/m (two one-sided tests)."""
    point, R = boot_replicates(p, n_boot, seed)
    m = family_size or len(contrasts)
    a = 0.05 / m
    out = []
    for x, y in contrasts:
        for metric in ("tc", "dsn", "adj"):
            k = f"{x}:{metric}", f"{y}:{metric}"
            if k[0] not in point or k[1] not in point:
                continue
            diff = R[k[0]] - R[k[1]]
            est = point[k[0]] - point[k[1]]
            row = {"contrast": f"{x}-{y}", "x": x, "y": y, "metric": metric, "point": est,
                   "boot_lo95": float(np.nanpercentile(diff, 2.5)), "boot_hi95": float(np.nanpercentile(diff, 97.5)),
                   "boot_lo_adj": float(np.nanpercentile(diff, 100 * a / 2)),
                   "boot_hi_adj": float(np.nanpercentile(diff, 100 * (1 - a / 2))),
                   "boot_lo_eq": float(np.nanpercentile(diff, 100 * a)),
                   "boot_hi_eq": float(np.nanpercentile(diff, 100 * (1 - a))), "family_size": m}
            t95 = seed_interval(p, x, y, metric, 0.95)
            tad = seed_interval(p, x, y, metric, 1 - a)
            teq = seed_interval(p, x, y, metric, 1 - 2 * a)
            row.update(t_lo95=t95["t_lo"], t_hi95=t95["t_hi"], t_lo_adj=tad["t_lo"], t_hi_adj=tad["t_hi"],
                       t_lo_eq=teq["t_lo"], t_hi_eq=teq["t_hi"], t_kind=t95["t_kind"], t_df=t95["t_df"])
            if metric == "adj":
                c = call(row["boot_lo_adj"], row["boot_hi_adj"], row["t_lo_adj"], row["t_hi_adj"],
                         (row["boot_lo_eq"], row["boot_hi_eq"]), (row["t_lo_eq"], row["t_hi_eq"]))
                c95 = call(row["boot_lo95"], row["boot_hi95"], row["t_lo95"], row["t_hi95"], (np.nan, np.nan),
                           (np.nan, np.nan))
                row.update(decision=c.label, decision_reason=c.reason, unadjusted_call=c95.label,
                           practically_meaningful=bool(abs(est) >= MARGIN))
            out.append(row)
    return pd.DataFrame(out)


def arm_report(p: Panel, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Per-arm tc / dsn / adj with 95 % bootstrap intervals and support flag (within the frontier's DSN range)."""
    point, R = boot_replicates(p, n_boot, seed)
    rows = []
    for L in list(p.arms):
        r = {"arm": L, "n_seeds": len(p.seeds[L])}
        for m in ("tc", "dsn", "adj"):
            r[m] = point[f"{L}:{m}"]
            r[f"{m}_lo"] = float(np.nanpercentile(R[f"{L}:{m}"], 2.5))
            r[f"{m}_hi"] = float(np.nanpercentile(R[f"{L}:{m}"], 97.5))
        r["supported"] = bool(point[f"{L}:supported"])
        rows.append(r)
    return pd.DataFrame(rows)


def design(arms: dict[str, str], families: dict[str, str], contrasts, frontier: list[str], rule: str,
           name: str = "external_benchmark") -> StudyDesign:
    return StudyDesign(name=name, arms=arms, families=families, contrasts=tuple(contrasts), rule=rule,
                       frontier_rules=tuple(frontier), names={})
