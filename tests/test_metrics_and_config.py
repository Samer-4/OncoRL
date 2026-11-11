"""Episode metrics, summary statistics and configuration loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.config import EvalConfig, TD3Config, apply_smoke_overrides, config_from_dict, load_config
from oncorl.envs import CONTINUOUS_ENV_IDS
from oncorl.evaluation.metrics import (
    across_seed_summary,
    bootstrap_mean_ci,
    episode_metrics,
    paired_difference,
    summarize,
)
from oncorl.evaluation.rollout import EpisodeRecord

REPO = Path(__file__).resolve().parents[1]


def _record(terminated=False) -> EpisodeRecord:
    states = np.array([[1.0, 0.2, 0.01, 0.0], [0.8, 0.1, 0.5, 0.3], [0.9, 0.001, 1.0, 0.6]])
    return EpisodeRecord(
        policy_name="p", env_id="x", episode_seed=7, step_days=0.25,
        observations=states[:, 1:].astype(np.float32), states=states,
        actions=np.array([[0.5], [1.0]], np.float32), rewards=np.array([0.1, -0.2]),
        terminated=terminated, truncated=not terminated,
    )


def test_episode_metrics_values():
    m = episode_metrics(_record())
    assert m["return"] == pytest.approx(-0.1)
    assert m["length_steps"] == 2 and m["survival_days"] == pytest.approx(0.5)
    assert m["cumulative_dose"] == pytest.approx(1.5 * 0.25)
    assert m["mean_dose"] == pytest.approx(0.75)
    assert m["min_N_ratio"] == pytest.approx(0.8)
    assert m["N_margin_to_death"] == pytest.approx(0.1)
    assert m["final_T_ratio"] == pytest.approx(0.005)
    assert m["tumor_below_1pct"] == 1 and m["days_to_T_1pct"] == pytest.approx(0.5)
    assert m["max_B"] == pytest.approx(0.6) and m["min_I"] == pytest.approx(0.01)
    assert m["died"] == 0 and m["truncated"] == 1
    assert episode_metrics(_record(terminated=True))["died"] == 1


def test_bootstrap_ci():
    lo, hi = bootstrap_mean_ci(np.full(10, 3.0))
    assert lo == hi == 3.0
    assert all(np.isnan(bootstrap_mean_ci([1.0])))
    v = np.random.default_rng(0).normal(size=200)
    lo, hi = bootstrap_mean_ci(v)
    assert lo < v.mean() < hi


def test_paired_difference_and_summaries():
    a = pd.DataFrame({"episode_seed": [1, 2, 3], "return": [10.0, 20.0, 30.0]})
    b = pd.DataFrame({"episode_seed": [3, 2, 1], "return": [25.0, 15.0, 5.0]})
    res = paired_difference(a, b)
    assert res["n_matched"] == 3 and res["mean_diff"] == pytest.approx(5.0) and res["frac_a_better"] == 1.0
    with pytest.raises(ValueError):
        paired_difference(a, pd.DataFrame({"episode_seed": [9], "return": [0.0]}))
    # Numerical noise (e.g. a saturated actor dosing 1e-8 instead of 0) must count as a tie, not a win.
    noisy = a.assign(**{"return": a["return"] + 1e-5})
    tie = paired_difference(noisy, a)
    assert tie["frac_a_better"] == 0.0 and tie["frac_tied"] == 1.0
    df = pd.DataFrame({"policy": ["td3"] * 4, "checkpoint": ["best"] * 4, "train_seed": [0, 0, 1, 1],
                       "return": [1.0, 3.0, 5.0, 7.0], "died": [0, 0, 1, 0]})
    s = summarize(df, ("policy",), ("return", "died"), n_boot=100)
    assert s.loc[0, "return_mean"] == pytest.approx(4.0) and s.loc[0, "died_mean"] == pytest.approx(0.25)
    acr = across_seed_summary(df)
    assert acr.loc[0, "n_seeds"] == 2 and acr.loc[0, "return_seed_mean"] == pytest.approx(4.0)
    assert acr.loc[0, "return_seed_std"] == pytest.approx(np.std([2.0, 6.0], ddof=1))


@pytest.mark.parametrize("path", sorted((REPO / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.env.env_id in CONTINUOUS_ENV_IDS
    assert len({b.name for b in cfg.baselines}) == len(cfg.baselines)
    smoke = apply_smoke_overrides(cfg)
    assert smoke.output_dir.startswith("results/smoke") and smoke.train.total_steps <= 2000


def test_unknown_or_missing_keys_are_rejected():
    base = {"name": "x", "output_dir": "out"}
    with pytest.raises(ValueError):
        config_from_dict({**base, "td3": {"lr": 1e-3}})
    with pytest.raises(ValueError):
        config_from_dict({**base, "trian": {}})
    with pytest.raises(ValueError):
        config_from_dict({"name": "x"})


def test_config_validation():
    with pytest.raises(ValueError):
        TD3Config(gamma=0.0)
    with pytest.raises(ValueError):
        EvalConfig(validation_episodes=20_000)  # would overlap the test seeds starting at 20,000
