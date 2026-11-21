"""Pre-specified statistics for the action-boundary study at kappa = 10 (research only; simulated patients).

Imported by the study report and by the audit-cohort analysis. Its SHA-256 is recorded in the audit-cohort
pre-registration (written before any bounded model was trained), so the analysis cannot drift after results are seen.

Input: an episodes table, one row per policy x patient x ANC model x noise level, with columns ``group``, ``seed``,
``kind`` (agent / rule kinds), ``patient_id``, ``anc_set``, ``noise``, ``tumour_control``, ``dsn_days``.

Arms: A1 TD3 n=1, C1 coordinated MATD3 n=1, B1 bounded coordinated MATD3 n=1 (five seeds each, best.pt) and D the
tuned titrate-kappa10 rule (deterministic, parameters frozen in results/v2rl/study_k10/tuned_baselines.json).

Metrics per arm (mean over patients x ANC models, then over seeds): ``tc`` tumour control = -log(SLD_189 / SLD_0);
``dsn`` days of severe neutropenia (ANC < 0.5); ``adj`` matched-toxicity tumour control = tc - F(dsn), where F is the
piecewise-linear frontier through the tuned titration rules for kappa 5, 10, 15, 20 evaluated on the SAME patients
(D lies on F, so adj(D) = 0 exactly). An arm whose mean DSN lies outside the frontier's DSN range is flagged
"extrapolated" (its adj is then a linear extrapolation of the nearest segment and is not interpreted).

Each contrast X - Y gets two 95% intervals:
 (1) hierarchical percentile bootstrap: patients resampled with replacement (all four ANC rows of a patient together,
     shared by every arm and rule, so the frontier is recomputed in every replicate); seeds resampled with
     replacement, paired by index within the coordinated family (C1 and B1 seed k share initial weights and the
     training-patient sequence) and independent otherwise;
 (2) seed-level t interval on per-seed arm means with patients fixed: paired t (4 df) for B1 - C1, Welch t for
     contrasts involving A1, one-sample t against the deterministic rule D.
A difference is called only if BOTH intervals exclude zero; otherwise the result is "no detectable difference".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ARMS = {"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10", "B1": "matd3_seqb-adj20_clean_k10"}
NAMES = {"A1": "TD3, n=1", "C1": "coordinated MATD3, n=1", "B1": "bounded coordinated MATD3, n=1",
         "D": "titrate-κ10 rule"}
FAMILY = {"A1": "A", "C1": "C", "B1": "C"}
RULE = "tuned_titrate_k10"
TITRATE = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
CONTRASTS = (("B1", "C1"), ("B1", "A1"), ("B1", "D"), ("C1", "A1"), ("C1", "D"), ("A1", "D"))
METRICS = ("tc", "dsn", "adj")
KEY = ["patient_id", "anc_set"]


def polyline(dsn: float, pts: list[tuple[float, float]]) -> tuple[float, bool]:
    """Frontier TC at ``dsn`` through (tc, dsn) points; second value True if ``dsn`` is inside the DSN range."""
    pts = sorted(pts, key=lambda p: p[1])
    ds = [p[1] for p in pts]
    if dsn < ds[0] or dsn > ds[-1]:
        (t0, d0), (t1, d1) = (pts[0], pts[1]) if dsn < ds[0] else (pts[-2], pts[-1])
        return t0 + (dsn - d0) * (t1 - t0) / (d1 - d0), False
    for (t0, d0), (t1, d1) in zip(pts[:-1], pts[1:]):
        if d0 <= dsn <= d1:
            return (t0 if d1 == d0 else t0 + (dsn - d0) * (t1 - t0) / (d1 - d0)), True
    raise RuntimeError("unreachable")


class Panel:
    """Aligned matrices for one noise level (and patient source): rows = patient x ANC model, columns = seeds."""

    def __init__(self, ep: pd.DataFrame, arms: dict[str, str] | None = None):
        arms = ARMS if arms is None else arms
        rules = ep[ep.group.isin(TITRATE)]
        idx = rules[rules.group == RULE].set_index(KEY).sort_index().index
        self.index = idx
        self.rules = {}
        for r in TITRATE:
            g = rules[rules.group == r].set_index(KEY).reindex(idx)
            if g.tumour_control.isna().any():
                raise ValueError(f"rule {r} does not cover every patient")
            self.rules[r] = (g.tumour_control.to_numpy(), g.dsn_days.to_numpy())
        self.arms, self.seeds = {}, {}
        for L, grp in arms.items():
            g = ep[ep.group == grp]
            if g.empty:
                continue
            if g.duplicated(KEY + ["seed"]).any():
                raise ValueError(f"arm {L} has duplicate patient x ANC model x seed rows (mixed sources?)")
            tc = g.pivot_table(index=KEY, columns="seed", values="tumour_control").reindex(idx)
            ds = g.pivot_table(index=KEY, columns="seed", values="dsn_days").reindex(idx)
            if tc.isna().any().any():
                raise ValueError(f"arm {L} does not cover every patient x seed")
            self.arms[L] = (tc.to_numpy(), ds.to_numpy())
            self.seeds[L] = list(tc.columns)
        pats = idx.get_level_values(0)
        self.groups = [np.flatnonzero(pats == p) for p in pd.unique(pats)]

    def resample_rows(self, rng) -> np.ndarray:
        pick = rng.integers(0, len(self.groups), len(self.groups))
        return np.concatenate([self.groups[i] for i in pick])

    def metrics(self, rows=None, seeds: dict[str, np.ndarray] | None = None) -> dict[str, float]:
        rows = slice(None) if rows is None else rows
        pts = [(tc[rows].mean(), ds[rows].mean()) for tc, ds in self.rules.values()]
        out = {}
        for L, (tc, ds) in self.arms.items():
            s = slice(None) if seeds is None else seeds[L]
            t, d = tc[rows][:, s].mean(), ds[rows][:, s].mean()
            f, inside = polyline(d, pts)
            out.update({f"{L}:tc": t, f"{L}:dsn": d, f"{L}:adj": t - f, f"{L}:supported": float(inside)})
        t, d = self.rules[RULE][0][rows].mean(), self.rules[RULE][1][rows].mean()
        out.update({"D:tc": t, "D:dsn": d, "D:adj": t - polyline(d, pts)[0], "D:supported": 1.0})
        for x, y in CONTRASTS:
            if f"{x}:tc" in out and f"{y}:tc" in out:
                for m in METRICS:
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


def bootstrap(p: Panel, n: int, seed: int = 20261115) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    point = p.metrics()
    reps = []
    for _ in range(n):
        rows = p.resample_rows(rng)
        fam, seeds = {}, {}
        for L, (tc, _) in p.arms.items():
            k = tc.shape[1]
            if FAMILY[L] not in fam:
                fam[FAMILY[L]] = rng.integers(0, k, k)
            seeds[L] = fam[FAMILY[L]] if len(fam[FAMILY[L]]) == k else rng.integers(0, k, k)
        reps.append(p.metrics(rows, seeds))
    R = pd.DataFrame(reps)
    return pd.DataFrame([{"metric": k, "point": v, "boot_lo": float(np.nanpercentile(R[k], 2.5)),
                          "boot_hi": float(np.nanpercentile(R[k], 97.5))} for k, v in point.items()])


def seed_t(p: Panel, x: str, y: str, m: str) -> dict[str, float]:
    """Seed-level 95% t interval for metric m of contrast x - y (patients fixed)."""
    ps = p.per_seed()
    if y == "D":
        rule = p.metrics()[f"D:{m}"]
        a = ps[x][m].to_numpy()
        se, df, est, kind = a.std(ddof=1) / np.sqrt(len(a)), len(a) - 1, a.mean() - rule, "one-sample t vs rule"
    elif FAMILY[x] == FAMILY[y]:
        a = ps[x].set_index("seed")[m]
        b = ps[y].set_index("seed")[m].reindex(a.index)
        d = (a - b).to_numpy()
        se, df, est, kind = d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1, d.mean(), "paired t (seeds)"
    else:
        a, b = ps[x][m].to_numpy(), ps[y][m].to_numpy()
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        est, kind = a.mean() - b.mean(), "Welch t (seeds)"
    q = stats.t.ppf(0.975, df)
    return {"t_point": float(est), "t_lo": float(est - q * se), "t_hi": float(est + q * se), "t_df": float(df),
            "t_kind": kind}


def contrast_table(p: Panel, n_boot: int) -> pd.DataFrame:
    b = bootstrap(p, n_boot).set_index("metric")
    rows = []
    for x, y in CONTRASTS:
        if f"{x}-{y}:tc" not in b.index:
            continue
        for m in METRICS:
            r = b.loc[f"{x}-{y}:{m}"]
            t = seed_t(p, x, y, m)
            excl_b = r.boot_lo > 0 or r.boot_hi < 0
            excl_t = t["t_lo"] > 0 or t["t_hi"] < 0
            rows.append({"contrast": f"{x}-{y}", "metric": m, "point": r.point, "boot_lo": r.boot_lo,
                         "boot_hi": r.boot_hi, **t, "boot_excludes_0": excl_b, "t_excludes_0": excl_t,
                         "called": ("higher" if r.point > 0 else "lower") if (excl_b and excl_t) else
                         "no detectable difference"})
    return pd.DataFrame(rows)


def arm_table(p: Panel, n_boot: int) -> pd.DataFrame:
    b = bootstrap(p, n_boot).set_index("metric")
    ps = p.per_seed()
    rows = []
    for L in [*p.arms, "D"]:
        r = {"arm": L, "name": NAMES[L], "supported": bool(b.loc[f"{L}:supported", "point"])}
        for m in METRICS:
            r.update({m: b.loc[f"{L}:{m}", "point"], f"{m}_lo": b.loc[f"{L}:{m}", "boot_lo"],
                      f"{m}_hi": b.loc[f"{L}:{m}", "boot_hi"]})
        if L in ps:
            r.update(seeds=len(ps[L]), seeds_feasible=int((ps[L].dsn <= 10.0).sum()),
                     seed_sd_adj=float(ps[L].adj.std(ddof=1)))
        rows.append(r)
    return pd.DataFrame(rows)
