"""End-to-end smoke tests of the v2 RL training loop (seconds; tiny networks and budgets)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl.config import experiment_from_dict
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.train import train


def tiny(agent: dict, out: str, **train_kw) -> object:
    t = dict(episodes=6, warmup_episodes=2, updates_per_step=1, eval_every_episodes=3, checkpoint_every_episodes=3,
             selection_patients=1)
    t.update(train_kw)
    return experiment_from_dict({
        "name": "tiny", "output_dir": out,
        "env": {"anc_sets": ["hansson_2010", "friberg_2002"]},
        "noise": {"level": "medium"},
        "reward": {"mode": "lagrangian", "dual_every_episodes": 2, "kappa_days": 10.0},
        "agent": {"hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500, **agent},
        "train": t,
    })


@pytest.mark.slow
@pytest.mark.parametrize("agent", [{"type": "td3"}, {"type": "matd3", "combiner": "hard_min"},
                                   {"type": "matd3", "combiner": "hard_min_gap"},
                                   {"type": "matd3", "combiner": "softmin_st"},
                                   {"type": "matd3", "combiner": "softmin_st_gap"}])
def test_training_smoke_produces_finite_logs_and_checkpoints(tmp_path, agent):
    exp = tiny(agent, str(tmp_path))
    res = train(exp, seed=0, run_dir=tmp_path / "run", log=lambda *_: None)
    run = tmp_path / "run"
    for f in ("best.pt", "last.pt", "last_buffer.npz", "trainer_state.json", "episodes.csv", "updates.csv",
              "selection.csv", "config.yaml"):
        assert (run / f).exists(), f
    ep = pd.read_csv(run / "episodes.csv")
    assert list(ep["episode"]) == list(range(6))
    upd = pd.read_csv(run / "updates.csv")
    core = upd[[c for c in upd.columns if "binding" not in c]]  # binding splits are NaN when a split is empty
    assert np.isfinite(core.select_dtypes("number").to_numpy()).all()
    assert res["lam"] and all(np.isfinite(res["lam"]))
    lr = load_learner(run / "best.pt")
    assert lr.parameters_finite()
    if agent["type"] == "matd3":
        assert {"mean_ceiling", "override_rate", "mean_disagreement"} <= set(ep.columns)
        assert {"dq_da_oncology", "dq_da_toxicity", "act_sat_low_oncology"} <= set(upd.columns)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["td3", "matd3"])
def test_resume_is_bit_identical(tmp_path, kind):
    exp = tiny({"type": kind}, str(tmp_path))
    train(exp, seed=4, run_dir=tmp_path / "full", log=lambda *_: None)
    train(exp, seed=4, run_dir=tmp_path / "split", log=lambda *_: None, stop_after_episodes=3)
    train(exp, seed=4, run_dir=tmp_path / "split", resume=True, log=lambda *_: None)
    a, b = load_learner(tmp_path / "full" / "last.pt"), load_learner(tmp_path / "split" / "last.pt")
    for pa, pb in zip(a.actors.parameters(), b.actors.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(a.critic2_t.parameters(), b.critic2_t.parameters()):
        assert torch.equal(pa, pb)
    ea, eb = pd.read_csv(tmp_path / "full" / "episodes.csv"), pd.read_csv(tmp_path / "split" / "episodes.csv")
    cols = [c for c in ea.columns if c != "elapsed_s"]
    pd.testing.assert_frame_equal(ea[cols], eb[cols])


def test_config_rejects_unknown_keys_and_overlapping_patients():
    with pytest.raises(ValueError):
        experiment_from_dict({"name": "x", "output_dir": "y", "agent": {"typo": 1}})
    with pytest.raises(ValueError):
        experiment_from_dict({"name": "x", "output_dir": "y", "train": {"selection_patients": 150}})
