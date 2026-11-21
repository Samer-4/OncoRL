"""Contrast and arm summary tables (ported from ``scripts/v2rl_bounded_stats.py``; same columns and order).

``contrast_table`` columns: contrast, metric, point, boot_lo, boot_hi, t_point, t_lo, t_hi, t_df, t_kind,
boot_excludes_0, t_excludes_0, called.

``arm_table`` columns: arm, name, supported, tc, tc_lo, tc_hi, dsn, dsn_lo, dsn_hi, adj, adj_lo, adj_hi, and for
learned arms seeds, seeds_feasible (per-seed mean DSN <= kappa) and seed_sd_adj.

``called`` follows ``calling_rule``. The default is the historical both-intervals rule, which reproduces every
historical call; ``"direction_consistent"`` is the opt-in alternative (:mod:`~oncorl.v2rl.stats.calling`).

Historically each table ran its own bootstrap with the default seed. Both functions still do that by default. A
precomputed :func:`~oncorl.v2rl.stats.intervals.bootstrap` result for the same panel, replicate count and seed can be
passed as ``boot`` to avoid the repeat; the numbers are identical.
"""

from __future__ import annotations

import pandas as pd

from .calling import DEFAULT_CALLING_RULE, excludes_zero, get_calling_rule
from .design import DEFAULT_SEED, METRICS
from .intervals import bootstrap, seed_t
from .panel import Panel


def _boot(p: Panel, n_boot: int, seed: int, boot: pd.DataFrame | None) -> pd.DataFrame:
    b = bootstrap(p, n_boot, seed) if boot is None else boot
    return b.set_index("metric")


def contrast_table(p: Panel, n_boot: int, seed: int = DEFAULT_SEED, boot: pd.DataFrame | None = None,
                   calling_rule: str = DEFAULT_CALLING_RULE) -> pd.DataFrame:
    """Every design contrast whose arms are present: both intervals and the call under ``calling_rule``."""
    rule = get_calling_rule(calling_rule)
    b = _boot(p, n_boot, seed, boot)
    rows = []
    for x, y in p.design.contrasts:
        if f"{x}-{y}:tc" not in b.index:
            continue
        for m in METRICS:
            r = b.loc[f"{x}-{y}:{m}"]
            t = seed_t(p, x, y, m)
            excl_b = excludes_zero(r.boot_lo, r.boot_hi)
            excl_t = excludes_zero(t["t_lo"], t["t_hi"])
            rows.append({"contrast": f"{x}-{y}", "metric": m, "point": r.point, "boot_lo": r.boot_lo,
                         "boot_hi": r.boot_hi, **t, "boot_excludes_0": excl_b, "t_excludes_0": excl_t,
                         "called": rule(r.point, r.boot_lo, r.boot_hi, t["t_lo"], t["t_hi"])})
    return pd.DataFrame(rows)


def arm_table(p: Panel, n_boot: int, seed: int = DEFAULT_SEED, boot: pd.DataFrame | None = None) -> pd.DataFrame:
    """Level of every present arm and the rule, with bootstrap intervals, support flag and seed summaries."""
    design = p.design
    b = _boot(p, n_boot, seed, boot)
    ps = p.per_seed()
    rows = []
    for L in [*p.arms, design.rule_label]:
        r = {"arm": L, "name": design.display_name(L), "supported": bool(b.loc[f"{L}:supported", "point"])}
        for m in METRICS:
            r.update({m: b.loc[f"{L}:{m}", "point"], f"{m}_lo": b.loc[f"{L}:{m}", "boot_lo"],
                      f"{m}_hi": b.loc[f"{L}:{m}", "boot_hi"]})
        if L in ps:
            r.update(seeds=len(ps[L]), seeds_feasible=int((ps[L].dsn <= design.kappa).sum()),
                     seed_sd_adj=float(ps[L].adj.std(ddof=1)))
        rows.append(r)
    return pd.DataFrame(rows)


def per_seed_table(p: Panel) -> pd.DataFrame:
    """Per-seed metrics of every arm in one table (as the report scripts write ``per_seed*.csv``)."""
    ps = p.per_seed()
    if not ps:
        return pd.DataFrame(columns=["seed", "tc", "dsn", "adj", "supported", "arm"])
    return pd.concat([d.assign(arm=L) for L, d in ps.items()])
