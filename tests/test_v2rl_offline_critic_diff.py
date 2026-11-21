"""Focused tests for the final offline critic experiment (scripts/v2rl_offline_critic_diff.py). Research only."""


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v2rl_offline_critic as oc  # noqa: E402
import v2rl_offline_critic_diff as dx  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402


def test_new_cohort_and_partitions():
    assert dx.COHORT_INDEX not in pop.COHORT_INDEX.values() and dx.COHORT_INDEX not in dx.USED_INDICES
    r = pd.DataFrame({"p": range(dx.N_PATIENTS)}).assign(role=lambda x: x.p.map(dx.role_of), anc=lambda x: x.p % 4)
    assert r.role.value_counts().to_dict() == {"eval": 48, "train": 48, "val": 24}
    for (role, _anc), n in r.groupby(["role", "anc"]).size().items():  # each ANC model is 1/4 of every partition
        assert n == (r.role == role).sum() / 4
    for sb in range(dx.N_PATIENTS // dx.SUPER):  # every super-block has the same 8/4/8 layout
        assert r[r.p // dx.SUPER == sb].role.value_counts().to_dict() == {"eval": 8, "train": 8, "val": 4}


@pytest.mark.requires_artifacts(*(oc.POLICIES[a] + f"/seed_0/{f}" for a in ("A1", "C1")
                                  for f in ("best.pt", "last_buffer.npz")))
def test_bellman_targets_equal_learners_own_update_target():
    for run in (oc.POLICIES["A1"] + "/seed_0", oc.POLICIES["C1"] + "/seed_0"):
        lr = load_learner(ROOT / run / "best.pt")
        z = np.load(ROOT / run / "last_buffer.npz")
        b = {k: np.asarray(z[k][:256]) for k in ("obs", "actions", "tumour", "cost", "discount", "done", "next_obs")}
        b["config"] = np.asarray(z["config"][:256]).astype(np.int64)
        lam = float(lr.checkpoint_extra["lam_mean"])
        ref = load_learner(ROOT / run / "best.pt")  # a separate instance: update() changes it
        ref.torch_gen.manual_seed(7)
        info = ref.update({k: (v.astype(np.float32) if k != "config" else v) for k, v in b.items()}, np.full(4, lam))
        T = {k: torch.as_tensor(v.astype(np.float32)) for k, v in b.items() if k != "config"}
        _, y = dx.bellman_targets(lr, T, lam, 7)
        assert abs(float(y.mean()) - info["target_mean"]) < 1e-6


def test_pair_huber_zero_at_true_differences_and_stable():
    df = pd.DataFrame({"pidx": [0, 0, 0], "state_kind": "course2", "dose": [40.0, 50.0, 60.0], "G": [0.1, 0.3, 0.2],
                       **{f"o{k}": 0.0 for k in range(3)}})
    d = oc._Data(df, [f"o{k}" for k in range(3)])
    assert float(dx.pair_huber(d.g.clone() + 5.0, d, 0.1, 1.0)) < 1e-9  # a constant offset does not matter
    for scale in (1e-3, 1.0, 1e4):
        assert torch.isfinite(dx.pair_huber(torch.tensor([0.0, 1.0, -1.0]) * scale, d, 0.1, 1.0))
