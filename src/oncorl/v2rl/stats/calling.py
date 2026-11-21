"""Calling rules for a contrast with two 95% intervals (the bootstrap and the seed-level t interval).

Two named rules are available. The default is the historical one.

* ``historical_both_intervals`` (DEFAULT, unchanged from ``scripts/v2rl_bounded_stats.py``): a contrast is called
  only if BOTH intervals exclude zero. The direction comes from the sign of the bootstrap point estimate ("higher"
  if it is positive, otherwise "lower"). This rule does **not** check that the two intervals exclude zero on the same
  side; if they disagree in direction, the contrast is still called in the direction of the point estimate. Every
  historical study used this rule, and its calls are reproduced exactly.
* ``direction_consistent`` (added in Phase 2 Batch 3; opt-in): a contrast is called only if both intervals exclude
  zero on the SAME side, and the point estimate lies strictly on that side too. If both intervals exclude zero but
  on opposite sides, or the point estimate contradicts them, the result is "inconclusive (direction
  disagreement)". Otherwise it is "no detectable difference".

Both rules use strict exclusion: a bound exactly at zero does not exclude zero, and a NaN bound never does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

HIGHER, LOWER, NO_DIFFERENCE = "higher", "lower", "no detectable difference"
INCONCLUSIVE = "inconclusive (direction disagreement)"
HISTORICAL_BOTH_INTERVALS = "historical_both_intervals"
DIRECTION_CONSISTENT = "direction_consistent"
DEFAULT_CALLING_RULE = HISTORICAL_BOTH_INTERVALS


def excludes_zero(lo: float, hi: float) -> bool:
    """True if the interval [lo, hi] lies entirely above or below zero (NaN bounds never exclude zero)."""
    return lo > 0 or hi < 0


def historical_both_intervals(point: float, boot_lo: float, boot_hi: float, t_lo: float, t_hi: float) -> str:
    """The historical rule: both intervals exclude zero; the direction is the sign of the point estimate."""
    if excludes_zero(boot_lo, boot_hi) and excludes_zero(t_lo, t_hi):
        return HIGHER if point > 0 else LOWER
    return NO_DIFFERENCE


def direction_consistent(point: float, boot_lo: float, boot_hi: float, t_lo: float, t_hi: float) -> str:
    """Both intervals exclude zero on the same side, and the point estimate agrees; opposing directions are
    inconclusive."""
    if not (excludes_zero(boot_lo, boot_hi) and excludes_zero(t_lo, t_hi)):
        return NO_DIFFERENCE
    if boot_lo > 0 and t_lo > 0 and point > 0:
        return HIGHER
    if boot_hi < 0 and t_hi < 0 and point < 0:
        return LOWER
    return INCONCLUSIVE


CALLING_RULES: Mapping[str, Callable[[float, float, float, float, float], str]] = MappingProxyType(
    {HISTORICAL_BOTH_INTERVALS: historical_both_intervals, DIRECTION_CONSISTENT: direction_consistent})


def get_calling_rule(name: str) -> Callable[[float, float, float, float, float], str]:
    try:
        return CALLING_RULES[name]
    except KeyError:
        raise ValueError(f"unknown calling rule {name!r}; available: {sorted(CALLING_RULES)}") from None


def call(point: float, boot_lo: float, boot_hi: float, t_lo: float, t_hi: float,
         rule: str = DEFAULT_CALLING_RULE) -> str:
    """The call for one contrast under ``rule`` (default: the historical both-intervals rule)."""
    return get_calling_rule(rule)(point, boot_lo, boot_hi, t_lo, t_hi)


def intervals_agree(boot_lo: float, boot_hi: float, t_lo: float, t_hi: float) -> bool | None:
    """Diagnostic only: whether both intervals exclude zero on the same side (``None`` unless both exclude zero)."""
    if not (excludes_zero(boot_lo, boot_hi) and excludes_zero(t_lo, t_hi)):
        return None
    return (boot_lo > 0) == (t_lo > 0)
