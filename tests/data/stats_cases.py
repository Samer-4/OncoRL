"""Shared helpers for the canonical-statistics tests (Phase 2 Batch 2). Research simulation only; synthetic data.

* :func:`load_reference` loads a FRESH, isolated instance of the hash-frozen ``scripts/v2rl_bounded_stats.py``, after
  checking its SHA-256 against the audit-cohort registration. Configuring that instance, by rewriting its module
  globals exactly as the historical scripts did, cannot leak into other tests.
* :func:`configure_reference` applies a :class:`StudyDesign` to such an instance in the historical way.
* :func:`synthetic_episodes` builds deterministic episodes tables in the evaluator's schema.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "scripts" / "v2rl_bounded_stats.py"
REGISTRATION = ROOT / "results" / "v2rl" / "bounded_k10" / "audit_cohort" / "preregistration.json"
ANC_SETS = ("hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007")
FRONTIER_BASE = {"tuned_titrate_k5": (0.00, 4.0), "tuned_titrate_k10": (0.15, 8.0),
                 "tuned_titrate_k15": (0.28, 12.0), "tuned_titrate_k20": (0.35, 16.0)}
_counter = itertools.count()


def load_reference():
    """A new module object for the frozen reference (never the shared ``sys.modules`` entry)."""
    registered = json.loads(REGISTRATION.read_text())["analysis"]["stats_module_sha256"]
    actual = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    assert actual == registered, "scripts/v2rl_bounded_stats.py no longer matches its registered SHA-256"
    spec = importlib.util.spec_from_file_location(f"_frozen_bounded_stats_{next(_counter)}", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_reference(S, design) -> dict:
    """Rewrite the reference instance's globals for ``design`` (as ``configure_stats`` does); returns its arms."""
    S.FAMILY.clear()
    S.FAMILY.update(dict(design.families))
    S.NAMES.update(dict(design.names))
    S.CONTRASTS = tuple(design.contrasts)
    S.RULE = design.rule
    S.TITRATE = tuple(design.frontier_rules)
    return dict(design.arms)


def synthetic_episodes(arms: dict[str, tuple[float, float]], *, seed: int = 20261121, n_patients: int = 20,
                       seeds: dict[str, list] | None = None, rules: dict[str, tuple[float, float]] | None = None,
                       source: str = "report", noise: str = "clean", string_ids: bool = False) -> pd.DataFrame:
    """Rules (one row per patient x ANC model) and learned arms (one row per patient x ANC model x seed).

    ``arms`` maps group -> (base tumour control, base DSN); ``seeds`` optionally gives each group's seed labels
    (default 0-4). Patient and seed effects make the bootstrap and the seed-level intervals non-trivial.
    """
    rng = np.random.default_rng(seed)
    rules = FRONTIER_BASE if rules is None else rules
    pats = [f"syn-{i:03d}" if string_ids else 100 + i for i in range(n_patients)]
    pe_tc, pe_ds = rng.normal(0, 0.15, n_patients), rng.normal(0, 3.0, n_patients)
    rows = []
    for g, (tc0, ds0) in [*rules.items(), *arms.items()]:
        rule = g in rules
        labels = [np.nan] if rule else (seeds or {}).get(g, list(range(5)))
        for s in labels:
            st, sd = (0.0, 0.0) if rule else (rng.normal(0, 0.03), rng.normal(0, 0.8))
            for i, p in enumerate(pats):
                for a in ANC_SETS:
                    rows.append({"group": g, "seed": s, "kind": "rule" if rule else "agent", "patient_id": p,
                                 "anc_set": a, "noise": noise, "source": source,
                                 "tumour_control": tc0 + pe_tc[i] + st + rng.normal(0, 0.05),
                                 "dsn_days": max(0.0, ds0 + pe_ds[i] + sd + rng.normal(0, 1.0))})
    return pd.DataFrame(rows)
