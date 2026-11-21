"""Patient-cluster bootstrap and paired comparisons (ported from ``src/oncorl/v2rl/analysis.py``).

``analysis.py`` is preserved unchanged, because ``scripts/v2rl_evaluate.py`` and ``scripts/v2rl_pilot_figures.py``
import it. This module is the canonical replacement. It has the same estimators, the same bootstrap (one generator per
call, seeded 0 by default) and the same output columns. There is one approved difference: policy names are
normalised through :data:`POLICY_ALIASES` before reference groups are chosen.

Why (errata N1): the pilot evaluation wrote the PROPOSED two-draw rule as ``label_reduction``, later renamed
``two_draw_reduction`` (``src/oncorl/v2rl/policies.py``). ``analysis.paired_comparisons`` still looks for
``label_reduction``, so on current evaluation tables it silently drops that baseline. Here both names map to
``two_draw_reduction``. Output rows use the canonical name, and the input table is never modified. A table holding
both an alias and its canonical name is ambiguous and is rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd

#: historical policy name -> canonical name (approved for Phase 2 Batch 2)
POLICY_ALIASES: Mapping[str, str] = MappingProxyType({"label_reduction": "two_draw_reduction"})
#: non-agent reference groups compared with every agent, after the fixed-dose groups (canonical names)
REFERENCE_BASELINES = ("two_draw_reduction", "nadir_guided")
PAIR_KEYS = ["patient_id", "anc_set", "noise"]


class AliasConflictError(ValueError):
    """A table contains both a historical alias and the canonical policy name it maps to."""


def canonical_policy_name(name: str) -> str:
    return POLICY_ALIASES.get(name, name)


def normalize_policy_names(df: pd.DataFrame, column: str = "policy_group") -> pd.DataFrame:
    """A copy of ``df`` with ``column`` mapped through :data:`POLICY_ALIASES` (the input is not modified)."""
    present = set(df[column].unique())
    conflicts = sorted(a for a, c in POLICY_ALIASES.items() if a in present and c in present)
    if conflicts:
        raise AliasConflictError(f"column {column!r} contains both {conflicts} and their canonical names "
                                 f"{[POLICY_ALIASES[a] for a in conflicts]}; refusing to merge two groups")
    out = df.copy()
    out[column] = out[column].map(canonical_policy_name)
    return out


def cluster_boot(df: pd.DataFrame, col: str, n: int, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling patients (all of a patient's ANC-configuration rows together).

    Identical to ``analysis.cluster_boot``: a patient-level ratio of sums, ``n`` x ``n_patients`` indices drawn in one
    ``integers`` call, and ``numpy.percentile`` with linear interpolation.
    """
    g = df.groupby("patient_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_comparisons(ep: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Paired differences between policy groups on identical (patient, ANC set, eval noise) episodes.

    Same algorithm as ``analysis.paired_comparisons``. Learned groups are first averaged over their training seeds,
    per episode key. Every agent is compared with every later agent (alphabetically), every ``fixed_*`` group
    (ascending dose), ``two_draw_reduction`` and ``nadir_guided``. Episodes without a partner are dropped, and ``n``
    counts the pairs kept. Positive delta tumour control favours A; negative delta DSN favours A. The only difference
    is the policy-name normalisation (module docstring).
    """
    ep = normalize_policy_names(ep, "policy_group")
    keys = PAIR_KEYS
    g = ep.groupby(["policy_group", *keys])[["tumour_control", "dsn_days", "cum_dose"]].mean().reset_index()
    agents = sorted(ep.loc[ep.kind == "agent", "policy_group"].unique())
    fixed = sorted((x for x in ep.policy_group.unique() if x.startswith("fixed_")), key=lambda x: float(x[6:]))
    refs = agents + fixed + list(REFERENCE_BASELINES)
    rows = []
    for a in agents:
        for b in refs:
            if a >= b and b in agents:
                continue
            A = g[g.policy_group == a].set_index(keys).drop(columns="policy_group")
            B = g[g.policy_group == b].set_index(keys).drop(columns="policy_group")
            d = (A - B.reindex(A.index)).dropna().reset_index()
            for noise, dn in d.groupby("noise"):
                ci_t, ci_d = cluster_boot(dn, "tumour_control", n_boot), cluster_boot(dn, "dsn_days", n_boot)
                rows.append({"A": a, "B": b, "noise": noise, "n": len(dn),
                             "delta_tumour_control": dn.tumour_control.mean(),
                             "dtc_ci_lo": ci_t[0], "dtc_ci_hi": ci_t[1],
                             "delta_dsn_days": dn.dsn_days.mean(), "ddsn_ci_lo": ci_d[0], "ddsn_ci_hi": ci_d[1],
                             "delta_cum_dose": dn.cum_dose.mean()})
    return pd.DataFrame(rows)
