"""Paired evaluation statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl.analysis import cluster_boot, paired_comparisons


def _episodes():
    rows = []
    rng = np.random.default_rng(0)
    for p in range(30):
        base = rng.normal()
        for anc in ("h", "f"):
            for grp, kind, shift, seeds in (("agentA", "agent", 0.1, 2), ("fixed_65", "baseline", 0.0, 1)):
                for s in range(seeds):
                    rows.append(dict(policy_group=grp, kind=kind, patient_id=f"p{p}", anc_set=anc, noise="clean",
                                     tumour_control=base + shift + 0.01 * s, dsn_days=5.0 + shift, cum_dose=500.0))
    return pd.DataFrame(rows)


def test_paired_difference_recovers_known_shift_with_seed_averaging():
    pc = paired_comparisons(_episodes(), 500)
    r = pc[(pc.A == "agentA") & (pc.B == "fixed_65")].iloc[0]
    assert r.n == 60
    assert r.delta_tumour_control == pytest.approx(0.105)  # +0.1 shift, seeds 0/1 average +0.005
    assert r.dtc_ci_lo == pytest.approx(0.105) and r.dtc_ci_hi == pytest.approx(0.105)  # constant difference


def test_cluster_bootstrap_resamples_patients():
    df = pd.DataFrame({"patient_id": ["a", "a", "b", "b"], "x": [1.0, 1.0, 3.0, 3.0]})
    lo, hi = cluster_boot(df, "x", 2000)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(3.0)
