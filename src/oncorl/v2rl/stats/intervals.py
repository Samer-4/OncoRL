"""The two 95% intervals of the CURRENT method (ported from ``scripts/v2rl_bounded_stats.py``).

1. :func:`bootstrap`: hierarchical percentile bootstrap. Each replicate resamples patients with replacement (all
   four ANC rows of a patient together, shared by every arm and rule, so the frontier is recomputed in every
   replicate). It then resamples each arm's seeds with replacement: paired by index within a seed family, and
   independent otherwise. Percentiles use ``numpy.nanpercentile`` with its default linear interpolation.
2. :func:`seed_t`: seed-level t interval on per-seed arm means with patients fixed. It is a paired t for arms of one
   family, a Welch t across families, and a one-sample t against the deterministic rule.

The random-number consumption order is the historical one: one ``integers(0, n_patients, n_patients)`` call per
replicate, then one ``integers(0, k, k)`` call per family, in arm order. An arm whose seed count differs from its
family's first draw takes its own independent ``integers(0, k, k)`` call.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .design import DEFAULT_SEED
from .panel import Panel, StatsWarning


class SeedSampleWarning(StatsWarning):
    """The seed-level t interval is undefined or degenerate (fewer than two seeds, zero variance, or NaN)."""


def bootstrap(p: Panel, n: int, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Point estimates and 95% hierarchical-bootstrap intervals for every metric of :meth:`Panel.metrics`.

    Columns ``metric``, ``point``, ``boot_lo`` and ``boot_hi``, in the order of the metrics dictionary.
    """
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError("the number of bootstrap replicates must be a positive integer")
    families = p.design.families
    rng = np.random.default_rng(seed)
    point = p.metrics()
    reps = []
    for _ in range(n):
        rows = p.resample_rows(rng)
        fam, seeds = {}, {}
        for L, (tc, _) in p.arms.items():
            k = tc.shape[1]
            if families[L] not in fam:
                fam[families[L]] = rng.integers(0, k, k)
            seeds[L] = fam[families[L]] if len(fam[families[L]]) == k else rng.integers(0, k, k)
        reps.append(p.metrics(rows, seeds))
    R = pd.DataFrame(reps)
    return pd.DataFrame([{"metric": k, "point": v, "boot_lo": float(np.nanpercentile(R[k], 2.5)),
                          "boot_hi": float(np.nanpercentile(R[k], 97.5))} for k, v in point.items()])


def seed_t(p: Panel, x: str, y: str, m: str) -> dict[str, float]:
    """Seed-level 95% t interval for metric ``m`` of contrast ``x - y`` (patients fixed).

    Same estimator, degrees of freedom and quantile (``scipy.stats.t.ppf(0.975, df)``) as the historical function.
    Undefined cases return NaN bounds, as historically, so the calling rule reports no difference. These cases are
    fewer than two seeds, and paired seeds missing from the second arm. Seed samples without variation give a zero
    or rounding-level interval width, as historically. Both situations emit a :class:`SeedSampleWarning`, which
    replaces NumPy's runtime warnings. The numbers are never changed.
    """
    design = p.design
    if x not in p.arms or (y != design.rule_label and y not in p.arms):
        raise KeyError(f"contrast {x}-{y}: arm not present in the panel")
    ps = p.per_seed()
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if y == design.rule_label:
            rule = p.metrics()[f"{y}:{m}"]
            a = ps[x][m].to_numpy()
            se, df, est, kind = a.std(ddof=1) / np.sqrt(len(a)), len(a) - 1, a.mean() - rule, "one-sample t vs rule"
            samples = [a]
        elif design.families[x] == design.families[y]:
            a = ps[x].set_index("seed")[m]
            b = ps[y].set_index("seed")[m].reindex(a.index)
            d = (a - b).to_numpy()
            se, df, est, kind = d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1, d.mean(), "paired t (seeds)"
            samples = [d]
        else:
            a, b = ps[x][m].to_numpy(), ps[y][m].to_numpy()
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            se = np.sqrt(va + vb)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            est, kind = a.mean() - b.mean(), "Welch t (seeds)"
            samples = [a, b]
        q = stats.t.ppf(0.975, df)
        res = {"t_point": float(est), "t_lo": float(est - q * se), "t_hi": float(est + q * se), "t_df": float(df),
               "t_kind": kind}
    if not np.isfinite([res["t_lo"], res["t_hi"]]).all():
        warnings.warn(f"{x}-{y} {m}: seed-level t interval is undefined (NaN); {kind}, df={res['t_df']:g}",
                      SeedSampleWarning, stacklevel=2)
    elif all(np.ptp(v) == 0 for v in samples):
        warnings.warn(f"{x}-{y} {m}: no seed-to-seed variation; the seed-level t interval has zero or "
                      "rounding-level width", SeedSampleWarning, stacklevel=2)
    return res
