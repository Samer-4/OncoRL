"""Canonical statistics for OncoRL v2 experiments (research only; simulated patients; no clinical claims).

A faithful port of the hash-frozen ``scripts/v2rl_bounded_stats.py`` and of ``src/oncorl/v2rl/analysis.py``.
Neither file is modified, and the tests compare this package with both, exactly. Configuration is an explicit
:class:`StudyDesign`, not module globals.

CURRENT method (the bounded and structured studies, and the pre-registered audit cohort):

* matched-toxicity tumour control ``adj = tc - F(dsn)``, with ``F`` the polyline through the tuned titration rules
  for κ5, 10, 15 and 20 on the same patients (:mod:`.frontier`). An arm outside the frontier's DSN range is flagged
  unsupported and its ``adj`` is not interpreted;
* two 95% intervals per contrast: the hierarchical patient/seed bootstrap and the seed-level t (:mod:`.intervals`);
* the both-intervals calling rule (:mod:`.calling`). The historical rule is the default; the opt-in
  ``direction_consistent`` rule also requires both intervals, and the point estimate, to agree in direction.

LEGACY method, for historical re-analysis only: the κ10–κ15 straight-line frontier (:mod:`.legacy`; errata E1).

Also: the patient-cluster bootstrap and paired comparisons, with the ``label_reduction`` -> ``two_draw_reduction``
alias (:mod:`.cluster`; errata N1). Command line: ``python -m oncorl.v2rl.stats --help``.
"""

from .calling import (
    CALLING_RULES,
    DEFAULT_CALLING_RULE,
    DIRECTION_CONSISTENT,
    HIGHER,
    HISTORICAL_BOTH_INTERVALS,
    INCONCLUSIVE,
    LOWER,
    NO_DIFFERENCE,
    call,
    direction_consistent,
    excludes_zero,
    get_calling_rule,
    historical_both_intervals,
    intervals_agree,
)
from .cluster import (
    POLICY_ALIASES,
    AliasConflictError,
    canonical_policy_name,
    cluster_boot,
    normalize_policy_names,
    paired_comparisons,
)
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
    "CALLING_RULES", "DEFAULT_CALLING_RULE", "DIRECTION_CONSISTENT", "HISTORICAL_BOTH_INTERVALS", "INCONCLUSIVE",
    "direction_consistent", "get_calling_rule", "historical_both_intervals",
    "BOUNDED_K10", "DEFAULT_SEED", "DESIGNS", "HIGHER", "KEY", "LOWER", "METRICS", "NO_DIFFERENCE", "POLICY_ALIASES",
    "REFERENCE_RULE", "STRUCTURED_K10", "TITRATE_RULES", "AliasConflictError", "DesignError", "MissingArmWarning",
    "Panel", "PanelError", "SeedPairingWarning", "SeedSampleWarning", "StatsWarning", "StudyDesign", "arm_table",
    "bootstrap", "call", "canonical_policy_name", "cluster_boot", "contrast_table", "excludes_zero", "get_design",
    "intervals_agree", "is_supported", "normalize_policy_names", "paired_comparisons", "per_seed_table", "polyline",
    "seed_t",
]
