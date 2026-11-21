"""Matched-toxicity frontier: CURRENT method (polyline through the tuned titration rules).

Matched-toxicity tumour control is ``adj = tc - F(dsn)``. ``F`` is the piecewise-linear frontier through the
(tumour control, DSN) points of the tuned ANC-titration rules for κ = 5, 10, 15 and 20, evaluated on the same
patients. An arm whose mean DSN lies outside the frontier's DSN range is *unsupported*: its ``adj`` is a linear
extrapolation of the nearest segment and is not interpreted (errata E1).

Ported unchanged from ``polyline`` in ``scripts/v2rl_bounded_stats.py``. The superseded straight line through the
κ10 and κ15 rules only is in :mod:`oncorl.v2rl.stats.legacy`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def polyline(dsn: float, pts: Sequence[tuple[float, float]]) -> tuple[float, bool]:
    """Frontier TC at ``dsn`` through ``(tc, dsn)`` points; second value True if ``dsn`` is inside the DSN range.

    Same arithmetic, ordering and tie handling as the historical function. Points are sorted by DSN (stable), and a
    zero-length segment returns its first point's TC. Outside the range, the nearest end segment is extrapolated. The
    only addition is an explicit error for a NaN ``dsn`` or fewer than two points, where the historical function
    raised ``RuntimeError("unreachable")`` or ``IndexError``.
    """
    if len(pts) < 2:
        raise ValueError("the frontier needs at least two points")
    if dsn != dsn or any(t != t or d != d for t, d in pts):  # NaN never compares equal to itself
        raise ValueError("the frontier cannot be evaluated at a NaN DSN or through NaN points")
    pts = sorted(pts, key=lambda p: p[1])
    ds = [p[1] for p in pts]
    if dsn < ds[0] or dsn > ds[-1]:
        (t0, d0), (t1, d1) = (pts[0], pts[1]) if dsn < ds[0] else (pts[-2], pts[-1])
        return t0 + (dsn - d0) * (t1 - t0) / (d1 - d0), False
    for (t0, d0), (t1, d1) in zip(pts[:-1], pts[1:]):
        if d0 <= dsn <= d1:
            return (t0 if d1 == d0 else t0 + (dsn - d0) * (t1 - t0) / (d1 - d0)), True
    raise RuntimeError("unreachable")  # pragma: no cover


def is_supported(dsn: float, pts: Sequence[tuple[float, float]]) -> bool:
    """True if ``dsn`` lies within the frontier's DSN range (where ``adj`` is interpreted)."""
    ds = [d for _, d in pts]
    return not math.isnan(dsn) and min(ds) <= dsn <= max(ds)
