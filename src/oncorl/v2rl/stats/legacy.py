"""LEGACY matched-toxicity frontier: the straight line through the κ10 and κ15 titration rules.

**For historical re-analysis only. Do not use it for new results.** The history (S5), coordinated (S7) and n-step
(S8) reports (``scripts/v2rl_history_report.py``, ``v2rl_coordinated_report.py``, ``v2rl_nstep_report.py``) defined
``adj = tc - F(dsn)``, with ``F`` the straight line through the tuned κ10 and κ15 rules. That line is supported only
between the two rules' DSN values (6.9–11.1 days on validation patients 100–199). Arms outside that range were
extrapolated, which overstated one reported contrast roughly fourfold (errata E1). The CURRENT method is the polyline
through the κ5, 10, 15 and 20 rules (:mod:`oncorl.v2rl.stats.frontier`).

Inside ``[d_k10, d_k15]`` the two frontiers coincide exactly whenever κ10 and κ15 are adjacent in DSN order (as
in the historical panels), because the polyline then uses the same segment with the same arithmetic.

Every function here emits a :class:`LegacyMethodWarning`. The formulas are the historical ones, kept exactly:

* ``linear_frontier``: ``t0 + (d - d0) * slope_scale * (t1 - t0) / (d1 - d0)``, with ``(t0, d0)`` from κ10 and
  ``(t1, d1)`` from κ15. ``slope_scale`` is the slope-sensitivity factor of the coordinated and n-step reports, and
  is 1 otherwise.
* ``legacy_extrapolated``: the history report's flag, ``not (d_k10 <= d <= d_k15)``.
"""

from __future__ import annotations

import warnings

import pandas as pd

from .frontier import polyline
from .panel import Panel, StatsWarning

LEGACY_FRONTIER_RULES = ("tuned_titrate_k10", "tuned_titrate_k15")
LEGACY_LABEL = "LEGACY κ10–κ15 straight-line frontier (historical re-analysis only; superseded, errata E1)"


class LegacyMethodWarning(StatsWarning):
    """A superseded statistical method was used (historical re-analysis only)."""


def _warn() -> None:
    warnings.warn(LEGACY_LABEL, LegacyMethodWarning, stacklevel=3)


def linear_frontier(dsn: float, k10: tuple[float, float], k15: tuple[float, float],
                    slope_scale: float = 1.0) -> float:
    """LEGACY frontier TC at ``dsn`` on the line through the κ10 and κ15 rules' ``(tc, dsn)`` points."""
    _warn()
    (t0, d0), (t1, d1) = k10, k15
    if slope_scale != 1.0:
        return t0 + (dsn - d0) * slope_scale * (t1 - t0) / (d1 - d0)
    return t0 + (dsn - d0) * (t1 - t0) / (d1 - d0)


def legacy_adj(tc: float, dsn: float, k10: tuple[float, float], k15: tuple[float, float],
               slope_scale: float = 1.0) -> float:
    """LEGACY matched-toxicity tumour control ``tc - linear_frontier(dsn)``."""
    _warn()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LegacyMethodWarning)
        return tc - linear_frontier(dsn, k10, k15, slope_scale)


def legacy_extrapolated(dsn: float, k10: tuple[float, float], k15: tuple[float, float]) -> bool:
    """LEGACY extrapolation flag of the history report: True unless ``d_k10 <= dsn <= d_k15``."""
    _warn()
    return not (k10[1] <= dsn <= k15[1])


def compare_frontiers(p: Panel) -> pd.DataFrame:
    """Point estimates of every arm and the rule under the CURRENT polyline and the LEGACY straight line.

    For documenting re-analyses such as errata E1. The panel's frontier rules must include κ10 and κ15. Columns: arm,
    tc, dsn, adj_polyline, supported_polyline, adj_legacy_linear, extrapolated_legacy, difference
    (adj_legacy_linear - adj_polyline).
    """
    _warn()
    missing = [r for r in LEGACY_FRONTIER_RULES if r not in p.rules]
    if missing:
        raise ValueError(f"the panel's frontier rules lack {missing}")
    pts = p.frontier_points()
    rr = dict(zip(p.rules, pts))
    k10, k15 = rr[LEGACY_FRONTIER_RULES[0]], rr[LEGACY_FRONTIER_RULES[1]]
    m = p.metrics()
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LegacyMethodWarning)
        for L in [*p.arms, p.design.rule_label]:
            tc, ds = m[f"{L}:tc"], m[f"{L}:dsn"]
            f, inside = polyline(ds, pts)
            la = legacy_adj(tc, ds, k10, k15)
            rows.append({"arm": L, "tc": tc, "dsn": ds, "adj_polyline": tc - f, "supported_polyline": inside,
                         "adj_legacy_linear": la, "extrapolated_legacy": legacy_extrapolated(ds, k10, k15),
                         "difference": la - (tc - f)})
    return pd.DataFrame(rows)
