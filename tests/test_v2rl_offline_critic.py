"""Focused tests for the offline critic benchmark (scripts/v2rl_offline_critic.py). Research only."""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v2rl_offline_critic as oc  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS  # noqa: E402
from oncorl.v2rl.data import EpisodeKey  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402
from v2rl_coordinated import _Override  # noqa: E402


def test_cohort_is_new_and_split_is_balanced():
    assert oc.COHORT_INDEX not in pop.COHORT_INDEX.values() and oc.COHORT_INDEX != oc.AUDIT_COHORT_INDEX
    d = pop.draw_patient(oc.MASTER_SEED, oc.COHORT_NAME, oc.COHORT_INDEX, 7)
    assert d.spawn_key == (oc.COHORT_INDEX, 7)
    sp = pd.DataFrame({"i": range(120)}).assign(split=lambda x: x.i.map(oc.split_of), inner=lambda x: x.i.map(oc.inner_of),
                                                anc=lambda x: x.i % 4)
    assert (sp.split == "dev").sum() == 60 and (sp.split == "eval").sum() == 60
    assert (sp.groupby(["split", "anc"]).size() == 15).all()
    assert set(sp[sp.split == "eval"].inner) == {"eval"} and {"inner_train", "inner_val"} == set(
        sp[sp.split == "dev"].inner)


def test_candidate_doses_bounded_and_deduplicated():
    for d0 in (5.0, 37.2, 95.0, 100.0):
        c = oc.candidate_doses(d0)
        doses = [x for _, x in c]
        assert c[0] == ("own", d0) and all(5.0 <= x <= 100.0 for x in doses)
        assert all(abs(a - b) >= 0.5 for k, a in enumerate(doses) for b in doses[k + 1:])


def test_pairwise_loss_stable_and_minimal_at_true_difference():
    dg = torch.tensor([0.3, -0.2, 1e-6, 50.0])
    for scale in (1e-3, 1.0, 1e3):
        dq = torch.tensor([1.0, -1.0, 0.5, -1.0]) * scale
        assert torch.isfinite(oc.pairwise_loss(dq, dg, 0.05))
    dq = dg.clone().requires_grad_(True)
    loss = oc.pairwise_loss(dq, dg, 0.05)
    (g,) = torch.autograd.grad(loss, dq)
    assert abs(float(loss)) < 1e-5 and float(g.abs().max()) < 1e-5


def test_pair_metrics_on_toy_states():
    base = {"arm": "A1", "seed": 0, "pidx": 0, "state_kind": "course2", "anc_set": "x", "split": "eval",
            "course": 2, "d0": 50.0, "dsn_fixed100": 1.0}
    rows = pd.DataFrame([{**base, "tag": t, "dose": d, "G": g, "Q1": q} for t, d, g, q in
                         [("own", 50.0, 0.0, 0.0), ("p5", 55.0, 0.1, 0.2), ("m5", 45.0, -0.1, 0.1)]])
    p = oc.pair_table(rows)
    assert len(p) == 3 and set(p.gap_mg) == {5.0, 10.0}
    acc = (np.sign(p.dQ) == np.sign(p.dG)).mean()
    assert abs(acc - 2 / 3) < 1e-12  # (45,50): critic says lower is better -> wrong; the other two are right


@pytest.mark.requires_artifacts(oc.POLICIES["A1"] + "/seed_0/best.pt")
def test_snapshot_restore_equals_full_replay():
    """Continuing from a deep-copied snapshot reproduces the trajectory exactly, and a forced dose from the
    snapshot equals the existing full-replay intervention (_Override) from the start of the episode."""
    oc._init(time.time() + 600, 4)
    exp, d = oc._W["exp"], oc._W["draws"][1]
    lr = oc._learner(oc.POLICIES["A1"] + "/seed_0")
    lam = float(lr.checkpoint_extra["lam_mean"])
    key = EpisodeKey(d, ANC_SETS[1], "clean", 0)
    env = DosingEnv(exp.env, exp.reward)
    pol = AgentPolicy(lr, "A1")
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    snaps, rs, done = [], [], False
    while not done:
        snaps.append(copy.deepcopy(env))
        _, comps, done, info = env.step(*pol.act(env)[:2])
        rs.append(comps["tumour"] - lam * comps["cost"])
    v = 2
    own = oc.continue_from(copy.deepcopy(snaps[v]), pol, lam, None)
    assert abs(own["G"] - sum(rs[v:])) < 1e-12
    alt = oc.continue_from(copy.deepcopy(snaps[v]), pol, lam, 100.0)
    _, vis = run_episode(DosingEnv(exp.env, exp.reward), _Override(AgentPolicy(lr, "A1"), v, 100.0), key,
                         exp.noise.master_seed, exp.reward.kappa_days)
    replay = sum(x["tumour_r"] - lam * x["cost"] for x in vis[v:])
    assert abs(alt["G"] - replay) < 1e-12 and abs(alt["first_dose"] - 100.0) < 1e-9
    assert abs(alt["G"] - own["G"]) > 0  # the intervention changes the outcome
