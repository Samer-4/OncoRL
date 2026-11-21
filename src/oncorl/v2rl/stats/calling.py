"""The both-intervals calling rule (CURRENT method; unchanged from ``scripts/v2rl_bounded_stats.py``).

A contrast ``x - y`` is called only if BOTH 95% intervals exclude zero: the hierarchical bootstrap interval and the
seed-level t interval. The direction then comes from the sign of the bootstrap point estimate ("higher" if it is
positive, otherwise "lower"). In every other case the result is "no detectable difference". A NaN bound never
excludes zero.

Historical behaviour kept exactly: the rule does **not** check that the two intervals exclude zero on the same side.
If they disagree in direction, the contrast is still called, in the direction of the point estimate.
:func:`intervals_agree` reports that situation, but it is not part of the rule and does not change the call.
"""

from __future__ import annotations

HIGHER, LOWER, NO_DIFFERENCE = "higher", "lower", "no detectable difference"


def excludes_zero(lo: float, hi: float) -> bool:
    """True if the interval [lo, hi] lies entirely above or below zero (NaN bounds never exclude zero)."""
    return lo > 0 or hi < 0


def call(point: float, boot_lo: float, boot_hi: float, t_lo: float, t_hi: float) -> str:
    """The call for one contrast: ``"higher"``, ``"lower"`` or ``"no detectable difference"``."""
    if excludes_zero(boot_lo, boot_hi) and excludes_zero(t_lo, t_hi):
        return HIGHER if point > 0 else LOWER
    return NO_DIFFERENCE


def intervals_agree(boot_lo: float, boot_hi: float, t_lo: float, t_hi: float) -> bool | None:
    """Diagnostic only: whether both intervals exclude zero on the same side (``None`` unless both exclude zero)."""
    if not (excludes_zero(boot_lo, boot_hi) and excludes_zero(t_lo, t_hi)):
        return None
    return (boot_lo > 0) == (t_lo > 0)
