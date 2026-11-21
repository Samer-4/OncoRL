"""Aligned evaluation panel for one study design (ported from ``Panel`` in ``scripts/v2rl_bounded_stats.py``).

A panel holds, for one noise level and one patient source, matrices with rows = patient x ANC model and columns =
seeds, for every learned arm, plus one column for each frontier rule. The patient set is defined by the comparator
rule's rows, as in the historical module.

The arithmetic, row and seed ordering, and resampling are the historical ones. Construction adds explicit input
validation. Every check rejects an input the historical class would also have failed on, or would have turned into
undefined numbers. The two exceptions are documented choices:

* **Mixed sources or noise levels:** if the panel's rows carry more than one ``source`` or ``noise`` value, an error
  is raised. A panel is defined for one of each, and the historical class silently pooled such rows when their
  patient keys were disjoint.
* **Keys outside the patient set:** an arm or frontier-rule row whose patient x ANC key the comparator rule does not
  have raises an error, where the historical class silently dropped it.

Arms without any rows are skipped, as historically, but a :class:`MissingArmWarning` names them.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .design import KEY, StudyDesign
from .frontier import polyline

REQUIRED_COLUMNS = ("group", "seed", "patient_id", "anc_set", "tumour_control", "dsn_days")


class PanelError(ValueError):
    """The episodes cannot form a valid panel for the design."""


class StatsWarning(UserWarning):
    """Base class for warnings from the canonical statistics."""


class MissingArmWarning(StatsWarning):
    """A design arm has no rows; it and its contrasts are skipped."""


class SeedPairingWarning(StatsWarning):
    """Arms of one seed family do not have identical seed labels, so seeds cannot all be paired."""


def _check_values(rows: pd.DataFrame, what: str) -> None:
    for col in ("tumour_control", "dsn_days"):
        v = rows[col]
        if not (pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)):
            raise PanelError(f"{what}: column {col!r} must be numeric (found dtype {v.dtype})")
        bad = ~np.isfinite(v.to_numpy(dtype=float))
        if bad.any():
            raise PanelError(f"{what}: {int(bad.sum())} missing or non-finite {col!r} value(s)")
    if (rows["dsn_days"] < 0).any():
        raise PanelError(f"{what}: negative 'dsn_days' value(s)")


def _check_single(rows: pd.DataFrame, col: str) -> None:
    if col in rows and rows[col].nunique(dropna=False) > 1:
        raise PanelError(f"the panel rows mix {col} values {sorted(map(str, rows[col].unique()))}; a panel is "
                         f"defined for one {col}, so filter the episodes first")


def _unexpected_keys(rows: pd.DataFrame, idx: pd.MultiIndex) -> int:
    keys = pd.MultiIndex.from_frame(rows[KEY])
    return int((~keys.isin(idx)).sum())


class Panel:
    """Aligned matrices for one noise level and patient source: rows = patient x ANC model, columns = seeds.

    Attributes (as in the historical class): ``index`` (sorted patient x ANC keys of the comparator rule), ``rules``
    (frontier rule -> (tc, dsn) vectors, in design order), ``arms`` (arm -> (tc, dsn) matrices, in design order,
    present arms only), ``seeds`` (arm -> seed labels in column order), ``groups`` (row positions per patient, in
    order of first appearance). Additionally ``design`` and ``missing_arms``.
    """

    def __init__(self, ep: pd.DataFrame, design: StudyDesign):
        if not isinstance(design, StudyDesign):
            raise TypeError("Panel needs an explicit StudyDesign")
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in ep.columns]
        if missing_cols:
            raise PanelError(f"episodes table lacks required column(s) {missing_cols}")
        self.design = design
        rules = ep[ep.group.isin(design.frontier_rules)]
        ref = rules[rules.group == design.rule]
        if ref.empty:
            raise PanelError(f"the comparator rule {design.rule!r} has no rows; it defines the patient set")
        used = pd.concat([rules, ep[ep.group.isin(list(design.arms.values()))]])
        for col in ("source", "noise"):
            _check_single(used, col)
        if ref.duplicated(KEY).any():
            raise PanelError(f"rule {design.rule} has duplicate patient x ANC model rows (mixed sources?)")
        idx = ref.set_index(KEY).sort_index().index
        self.index = idx
        self.rules = {}
        for r in design.frontier_rules:
            g0 = rules[rules.group == r]
            _check_values(g0, f"rule {r}")
            if g0.duplicated(KEY).any():
                raise PanelError(f"rule {r} has duplicate patient x ANC model rows (mixed sources?)")
            extra = _unexpected_keys(g0, idx)
            if extra:
                raise PanelError(f"rule {r} has {extra} patient x ANC model row(s) outside the comparator rule's "
                                 "patient set (invalid cohort assignment?)")
            g = g0.set_index(KEY).reindex(idx)
            if g.tumour_control.isna().any():
                raise PanelError(f"rule {r} does not cover every patient")
            self.rules[r] = (g.tumour_control.to_numpy(), g.dsn_days.to_numpy())
        self.arms, self.seeds, self.missing_arms = {}, {}, []
        for L, grp in design.arms.items():
            g = ep[ep.group == grp]
            if g.empty:
                self.missing_arms.append(L)
                continue
            _check_values(g, f"arm {L}")
            if g.seed.isna().any():
                raise PanelError(f"arm {L} has rows without a seed")
            if g.duplicated(KEY + ["seed"]).any():
                raise PanelError(f"arm {L} has duplicate patient x ANC model x seed rows (mixed sources?)")
            extra = _unexpected_keys(g, idx)
            if extra:
                raise PanelError(f"arm {L} has {extra} row(s) outside the comparator rule's patient set "
                                 "(invalid cohort assignment?)")
            tc = g.pivot_table(index=KEY, columns="seed", values="tumour_control").reindex(idx)
            ds = g.pivot_table(index=KEY, columns="seed", values="dsn_days").reindex(idx)
            if tc.isna().any().any() or ds.isna().any().any():
                raise PanelError(f"arm {L} does not cover every patient x seed")
            self.arms[L] = (tc.to_numpy(), ds.to_numpy())
            self.seeds[L] = list(tc.columns)
        if self.missing_arms:
            warnings.warn(f"design {design.name}: arm(s) {self.missing_arms} have no rows; they and their contrasts "
                          "are skipped", MissingArmWarning, stacklevel=2)
        self._warn_unpaired()
        pats = idx.get_level_values(0)
        self.groups = [np.flatnonzero(pats == p) for p in pd.unique(pats)]

    def _warn_unpaired(self) -> None:
        by_family: dict[str, list[str]] = {}
        for L in self.arms:
            by_family.setdefault(self.design.families[L], []).append(L)
        for fam, labels in by_family.items():
            if any(self.seeds[L] != self.seeds[labels[0]] for L in labels[1:]):
                warnings.warn(f"family {fam}: arms {labels} have different seeds "
                              f"({ {L: self.seeds[L] for L in labels} }). The bootstrap pairs seeds by position when "
                              "the counts match and otherwise resamples them independently. The paired t matches seed "
                              "labels and is NaN when the first arm of a contrast has a seed the second lacks",
                              SeedPairingWarning, stacklevel=3)

    # ------------------------------------------------------------------------------------------------ historical
    def resample_rows(self, rng) -> np.ndarray:
        pick = rng.integers(0, len(self.groups), len(self.groups))
        return np.concatenate([self.groups[i] for i in pick])

    def frontier_points(self, rows=None) -> list[tuple[float, float]]:
        rows = slice(None) if rows is None else rows
        return [(tc[rows].mean(), ds[rows].mean()) for tc, ds in self.rules.values()]

    def metrics(self, rows=None, seeds: dict[str, np.ndarray] | None = None) -> dict[str, float]:
        d_ = self.design
        rows = slice(None) if rows is None else rows
        pts = [(tc[rows].mean(), ds[rows].mean()) for tc, ds in self.rules.values()]
        out = {}
        for L, (tc, ds) in self.arms.items():
            s = slice(None) if seeds is None else seeds[L]
            t, d = tc[rows][:, s].mean(), ds[rows][:, s].mean()
            f, inside = polyline(d, pts)
            out.update({f"{L}:tc": t, f"{L}:dsn": d, f"{L}:adj": t - f, f"{L}:supported": float(inside)})
        D = d_.rule_label
        t, d = self.rules[d_.rule][0][rows].mean(), self.rules[d_.rule][1][rows].mean()
        out.update({f"{D}:tc": t, f"{D}:dsn": d, f"{D}:adj": t - polyline(d, pts)[0], f"{D}:supported": 1.0})
        for x, y in d_.contrasts:
            if f"{x}:tc" in out and f"{y}:tc" in out:
                for m in ("tc", "dsn", "adj"):
                    out[f"{x}-{y}:{m}"] = out[f"{x}:{m}"] - out[f"{y}:{m}"]
        return out

    def per_seed(self) -> dict[str, pd.DataFrame]:
        """Per-seed arm metrics with patients fixed (frontier on all patients)."""
        pts = [(tc.mean(), ds.mean()) for tc, ds in self.rules.values()]
        res = {}
        for L, (tc, ds) in self.arms.items():
            rows = []
            for j, s in enumerate(self.seeds[L]):
                t, d = tc[:, j].mean(), ds[:, j].mean()
                f, inside = polyline(d, pts)
                rows.append({"seed": s, "tc": t, "dsn": d, "adj": t - f, "supported": inside})
            res[L] = pd.DataFrame(rows)
        return res
