"""Paired statistics for v2 RL evaluations (patient-cluster bootstrap)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_boot(df: pd.DataFrame, col: str, n: int, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling patients (all of a patient's ANC-configuration rows together)."""
    g = df.groupby("patient_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_comparisons(ep: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Paired differences between policy groups on identical (patient, ANC set, eval noise) episodes.

    Learned groups are first averaged over their training seeds, per episode key. Positive Δ tumour control
    favours A; negative Δ DSN favours A. Seed-to-seed variation is reported separately (per-seed rows in
    summary.csv); with two seeds it cannot be estimated reliably.
    """
    keys = ["patient_id", "anc_set", "noise"]
    g = ep.groupby(["policy_group", *keys])[["tumour_control", "dsn_days", "cum_dose"]].mean().reset_index()
    agents = sorted(ep.loc[ep.kind == "agent", "policy_group"].unique())
    fixed = sorted((x for x in ep.policy_group.unique() if x.startswith("fixed_")), key=lambda x: float(x[6:]))
    refs = agents + fixed + ["label_reduction", "nadir_guided"]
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
