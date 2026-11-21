"""Canonical statistics for OncoRL v2 experiments (research only; simulated patients; no clinical claims).

A faithful port of the hash-frozen ``scripts/v2rl_bounded_stats.py``. That file is not modified, and the tests
compare this package with it exactly. Configuration is an explicit :class:`StudyDesign`, not module globals.

CURRENT method (the bounded and structured studies, and the pre-registered audit cohort):

* matched-toxicity tumour control ``adj = tc - F(dsn)``, with ``F`` the polyline through the tuned titration rules
  for κ5, 10, 15 and 20 on the same patients (:mod:`.frontier`). An arm outside the frontier's DSN range is flagged
  unsupported and its ``adj`` is not interpreted;
* two 95% intervals per contrast: the hierarchical patient/seed bootstrap and the seed-level t (:mod:`.intervals`);
* the both-intervals calling rule (:mod:`.calling`).
"""

from .calling import HIGHER, LOWER, NO_DIFFERENCE, call, excludes_zero, intervals_agree
from .design import (
    BOUNDED_K10,
    DEFAULT_SEED,
    DESIGNS,
    KEY,
    METRICS,
    REFERENCE_RULE,
    STRUCTURED_K10,
    TITRATE_RULES,
    DesignError,
    StudyDesign,
    get_design,
)
from .frontier import is_supported, polyline
from .intervals import SeedSampleWarning, bootstrap, seed_t
from .panel import MissingArmWarning, Panel, PanelError, SeedPairingWarning, StatsWarning
from .tables import arm_table, contrast_table, per_seed_table

__all__ = [
    "BOUNDED_K10", "DEFAULT_SEED", "DESIGNS", "HIGHER", "KEY", "LOWER", "METRICS", "NO_DIFFERENCE", "REFERENCE_RULE",
    "STRUCTURED_K10", "TITRATE_RULES", "DesignError", "MissingArmWarning", "Panel", "PanelError", "SeedPairingWarning",
    "SeedSampleWarning", "StatsWarning", "StudyDesign", "arm_table", "bootstrap", "call", "contrast_table",
    "excludes_zero", "get_design", "intervals_agree", "is_supported", "per_seed_table", "polyline", "seed_t",
]
