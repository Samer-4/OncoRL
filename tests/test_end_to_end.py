"""End-to-end: smoke training (artefacts + determinism) and the full CLI pipeline on the real simulator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from oncorl.agents import TD3Agent
from oncorl.config import config_from_dict
from oncorl.training import train_td3

from conftest import SETTING3

REPO = Path(__file__).resolve().parents[1]


def tiny_config(tmp_path: Path) -> dict:
    return {
        "name": "e2e",
        "output_dir": str(tmp_path / "out"),
        "seeds": [0, 1],
        "env": {"env_id": SETTING3, "max_t": 60},
        "td3": {"hidden_sizes": [32, 32], "batch_size": 32, "buffer_size": 10_000},
        "train": {"total_steps": 400, "start_steps": 100, "eval_interval": 200},
        "eval": {"validation_episodes": 2, "test_episodes": 3, "bootstrap_samples": 50},
    }


def test_smoke_training_writes_artifacts_and_is_deterministic(tmp_path):
    cfg = config_from_dict(tiny_config(tmp_path))
    train_td3(cfg, seed=0, run_dir=tmp_path / "a", log_fn=None)
    train_td3(cfg, seed=0, run_dir=tmp_path / "b", log_fn=None)
    train_td3(cfg, seed=1, run_dir=tmp_path / "c", log_fn=None)
    for name in ("config.yaml", "metadata.json", "train_episodes.csv", "validation.csv",
                 "checkpoints/best.pt", "checkpoints/last.pt"):
        assert (tmp_path / "a" / name).exists(), name
    va, vb = (pd.read_csv(tmp_path / d / "validation.csv").drop(columns="wall_time_s") for d in ("a", "b"))
    assert len(va) == 2  # evaluations at steps 200 and 400
    pd.testing.assert_frame_equal(va, vb)  # same seed -> identical learning curve
    wa, wb, wc = (TD3Agent.load(tmp_path / d / "checkpoints" / "last.pt").actor.state_dict() for d in "abc")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert not all(torch.equal(wa[k], wc[k]) for k in wa)


@pytest.mark.slow
def test_cli_pipeline_baselines_train_evaluate(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config(tmp_path)))

    def run(script, *extra):
        proc = subprocess.run([sys.executable, str(REPO / "scripts" / script), "--config", str(cfg_path), *extra],
                              cwd=REPO, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        return proc.stdout

    run("run_baselines.py")
    run("train_td3.py", "--jobs", "2")
    report = run("evaluate.py")

    out = tmp_path / "out"
    for rel in ("baselines/summary.csv", "baselines/figures/population.png",
                "td3/training_summary.csv", "td3/seed_0/checkpoints/best.pt", "td3/seed_1/checkpoints/last.pt",
                "evaluation/summary.md", "evaluation/paired_differences.csv",
                "evaluation/figures/learning_curves.png", "evaluation/figures/test_metric_distributions.png",
                "evaluation/figures/dose_schedules.png", "evaluation/figures/population.png"):
        assert (out / rel).exists(), rel
    ev = pd.read_csv(out / "evaluation" / "episodes.csv")
    # Matched comparison: every policy / checkpoint / training seed saw exactly the same test patients.
    per_group = ev.groupby(["label", "train_seed"])["episode_seed"].apply(lambda s: tuple(sorted(s)))
    assert per_group.nunique() == 1 and len(per_group.iloc[0]) == 3
    assert {"td3_best", "td3_last", "no_treatment", "max_dose", "tumor_feedback"} <= set(ev["label"])
    assert "Paired return differences" in report
