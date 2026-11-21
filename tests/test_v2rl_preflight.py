"""The preflight's replay-integrity check must detect corrupted training data (it is not allowed to be vacuous).

A tiny training run of the bounded learner is checked clean, then copies of its replay buffer are corrupted one
way at a time (shifted action, perturbed reward, wrong discount, flipped terminal flag, broken transition chain) and
each corruption must be reported."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from oncorl.v2rl.config import experiment_from_dict, load_experiment
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v2rl_preflight import replay_integrity  # noqa: E402


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = load_experiment(ROOT / "configs" / "v2rl" / "bounded_k10.yaml").to_dict()
    d["train"].update(episodes=8, warmup_episodes=3, eval_every_episodes=8, checkpoint_every_episodes=8,
                      selection_patients=1)
    d["agent"].update(batch_size=16, hidden_sizes=[16, 16])
    out = tmp_path_factory.mktemp("pf") / "run"
    train(experiment_from_dict({**d, "output_dir": str(out)}), 0, out, log=lambda *_: None)
    return out


def _corrupt(run_dir: Path, tmp_path: Path, fn) -> Path:
    dst = tmp_path / "corrupt"
    shutil.copytree(run_dir, dst)
    z = dict(np.load(dst / "last_buffer.npz"))
    fn(z)
    np.savez_compressed(dst / "last_buffer.npz", **z)
    return dst


def test_clean_run_passes(run_dir):
    r = replay_integrity(run_dir)
    assert r["applicable"] and r["problems"] == {} and r["episodes"] == 8


def _first_dosed_row(z):
    from oncorl.v2rl.env import JOINT_FEATURES

    held = z["next_obs"][: int(z["size"]), JOINT_FEATURES.index("last_was_hold")] > 0.5
    return int(np.flatnonzero(~held)[2])


@pytest.mark.parametrize("name,fn,expect", [
    ("action", lambda z: z["actions"].__setitem__(_first_dosed_row(z), z["actions"][_first_dosed_row(z)] * 0.5),
     "administered dose != request reproduced from the stored action"),
    ("reward", lambda z: z["tumour"].__setitem__((5, 0), z["tumour"][5, 0] + 0.01),
     "sum of tumour rewards != logged tumour control"),
    ("cost", lambda z: z["cost"].__setitem__((4, 0), z["cost"][4, 0] + 0.5), "sum of costs x cost unit != logged DSN"),
    ("discount", lambda z: z["discount"].__setitem__((3, 0), 0.9), "discount != gamma^(dt/21)"),
    ("terminal", lambda z: z["done"].__setitem__((2, 0), 1.0), "terminal flag does not match the visit schedule"),
    ("chain", lambda z: z["next_obs"].__setitem__((1, 9), z["next_obs"][1, 9] + 0.1),
     "next_obs[i] != obs[i+1] within an episode"),
])
def test_corruption_is_detected(run_dir, tmp_path, name, fn, expect):
    r = replay_integrity(_corrupt(run_dir, tmp_path, fn))
    assert expect in r["problems"], (name, r["problems"])
