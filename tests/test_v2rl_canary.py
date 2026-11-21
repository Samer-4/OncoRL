"""Canary machinery: criteria are applied from the registration, failures are reported (never silently passed), and
the canary refuses to run with a changed config or a second time."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from oncorl.v2rl.config import experiment_from_dict, load_experiment, save_experiment
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_canary as C  # noqa: E402


def _tiny_config(path: Path) -> Path:
    d = load_experiment(ROOT / "configs" / "v2rl" / "bounded_k10.yaml").to_dict()
    d["train"].update(episodes=12, warmup_episodes=3, eval_every_episodes=6, checkpoint_every_episodes=6,
                      selection_patients=1)
    d["agent"].update(batch_size=16, hidden_sizes=[16, 16])
    save_experiment(experiment_from_dict({**d, "output_dir": str(path.parent)}), path)
    return path


def _register(out: Path, cfg: Path, episodes: int) -> None:
    C.cmd_register(SimpleNamespace(config=str(cfg.relative_to(ROOT)) if cfg.is_relative_to(ROOT) else str(cfg),
                                   out=str(out)))
    reg = json.loads((out / C.REG).read_text())
    reg["episodes"] = episodes  # tiny smoke budget (the real registration uses 1000)
    (out / C.REG).write_text(json.dumps(reg))


def test_evaluate_applies_every_criterion_and_reports_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    cfg = _tiny_config(tmp_path / "tiny.yaml")
    out = tmp_path / "canary"
    _register(out, cfg, 12)
    with pytest.raises(SystemExit):  # a registration is never overwritten
        C.cmd_register(SimpleNamespace(config=str(cfg), out=str(out)))
    train(load_experiment(cfg), 0, out / "seed_0", log=lambda *_: None, stop_after_episodes=12)
    rep = C.evaluate(out)
    assert set(rep["criteria"]) == set(C.CRITERIA)
    # only 4 selection episodes exist in the tiny setup, so C8 must fail (fewer than 20 dosed episodes)
    assert rep["criteria"]["C8"]["passed"] is False and rep["passed"] is False
    assert rep["criteria"]["C1"]["passed"] is True  # complete, finite, intact replay buffer
    assert (out / "canary_result.md").exists()


def test_run_refuses_changed_config_or_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    cfg = _tiny_config(tmp_path / "tiny.yaml")
    out = tmp_path / "canary"
    _register(out, cfg, 12)
    cfg.write_text(cfg.read_text() + "\n# edited after registration\n")
    with pytest.raises(SystemExit, match="config changed"):
        C.cmd_run(SimpleNamespace(out=str(out)))
    _register(tmp_path / "canary2", _tiny_config(tmp_path / "tiny2.yaml"), 12)
    (tmp_path / "canary2" / C.RESULT).write_text("{}")
    with pytest.raises(SystemExit, match="never rerun"):
        C.cmd_run(SimpleNamespace(out=str(tmp_path / "canary2")))


def test_feasible_flags_reads_real_training_logs():
    """Erratum regression: selection.csv stores sel_feasible as float(selection DSN <= kappa)."""
    import pandas as pd

    sel = pd.read_csv(ROOT / "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/selection.csv")
    f = C.feasible_flags(sel.sel_feasible)
    assert f.tolist() == (sel.sel_dsn <= 10.0).tolist()
    assert f.any() and not f.all()
    assert not sel.sel_feasible.astype(str).str.lower().eq("true").any()  # the original parser could never pass
    for bad in ("yes", 2.0, None):
        with pytest.raises(ValueError):
            C.feasible_flags(pd.Series([bad]))
