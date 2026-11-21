"""Focused tests for the class-balanced critic fix (scripts/v2rl_critic_fix.py). Research only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v2rl_critic_fix as cf  # noqa: E402
import v2rl_offline_critic as oc  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402


def _toy():
    # one state, four doses: two material higher-is-better pairs dominate, one material lower-is-better, others tiny
    df = pd.DataFrame({"pidx": 0, "state_kind": "course2", "dose": [40.0, 50.0, 60.0, 100.0],
                       "G": [0.100, 0.150, 0.152, 0.120], **{f"o{k}": 0.0 for k in range(3)}})
    return oc._Data(df, [f"o{k}" for k in range(3)])


def test_class_balanced_weights_split_half_and_ignore_immaterial():
    d = _toy()
    w = cf.cb_weights(d)
    dg = d.g[d.j] - d.g[d.i]
    mat = dg.abs() >= cf.SET["material"]
    assert abs(float(w.sum()) - 1.0) < 1e-6 and float(w[~mat].abs().sum()) == 0.0
    assert abs(float(w[mat & (dg > 0)].sum()) - 0.5) < 1e-6 and abs(float(w[mat & (dg < 0)].sum()) - 0.5) < 1e-6
    # labels are untouched: the loss is zero exactly at the factual differences, whatever the weights
    assert float(cf.cb_huber(d.g.clone() + 3.0, d, w, 0.05, 1.0)) < 1e-9
    assert float(cf.cb_huber(d.g.clone() * 0.0, d, w, 0.05, 1.0)) > 0


def test_confirmation_cohort_is_new_and_validation_split_balanced():
    assert cf.COHORT_INDEX not in pop.COHORT_INDEX.values() and cf.COHORT_INDEX not in cf.USED
    r = pd.DataFrame({"p": list(range(48)) + [1000 + i for i in range(80)]})
    r["val"] = (r.p.map(cf.local_index) // 4) % 4 == 3
    assert int(r.val.sum()) == 32 and int((~r.val).sum()) == 96
    assert (r[r.val].p.map(cf.local_index) % 4).value_counts().nunique() == 1  # one patient per ANC model per block
