"""Shared helpers for the canonical-evaluation tests (Phase 2 Batch 3). Research simulation only.

* :func:`load_script` loads a historical script as an isolated module (never the shared ``sys.modules`` entry).
* :func:`train_smoke_runs` trains tiny agents of every learner family into a temporary directory, named
  ``<root>/<group>/seed_<k>`` like real runs. The tests never load or modify a research checkpoint.
* :func:`same_record` / :func:`same_records` compare episode or visit dicts exactly: same keys in the same order,
  same values and types (NaN equals NaN).
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "v2rl" / "pilot.yaml"
SMOKE = ROOT / "configs" / "v2rl" / "smoke.yaml"
TUNED = ROOT / "results" / "v2rl" / "study_k10" / "tuned_baselines.json"
TINY = {"train.episodes": 6, "train.warmup_episodes": 2, "train.eval_every_episodes": 3,
        "train.checkpoint_every_episodes": 3, "train.selection_patients": 1}
AGENT_SETTINGS = {
    "td3": {"agent.type": "td3"},
    "matd3": {"agent.type": "matd3", "agent.combiner": "hard_min"},
    "matd3_seq": {"agent.type": "matd3_seq", "agent.combiner": "sequential", "agent.critic_input": "executed"},
    "matd3_seq_bounded": {"agent.type": "matd3_seq_bounded", "agent.combiner": "sequential_bounded",
                          "agent.critic_input": "executed"},
}
_counter = itertools.count()


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    added = str(ROOT / "scripts") not in sys.path
    if added:
        sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(f"_hist_{name}_{next(_counter)}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if added:
            sys.path.remove(str(ROOT / "scripts"))
    if hasattr(module, "CFG"):
        module.CFG = str(CONFIG)  # the historical scripts used a path relative to the repository root
    if hasattr(module, "TUNED"):
        module.TUNED = str(TUNED)
    return module


def train_smoke_runs(root: Path, runs: dict[str, tuple[str, int]]) -> dict[str, Path]:
    """``runs``: label -> (learner family, seed). Returns label -> run directory ``root/smoke_<family>/seed_<k>``."""
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.train import train

    out = {}
    for label, (family, seed) in runs.items():
        exp = load_experiment(SMOKE, {**TINY, **AGENT_SETTINGS[family], "output_dir": str(root)})
        run = root / f"smoke_{family}" / f"seed_{seed}"
        train(exp, seed, run, log=lambda *_: None)
        out[label] = run
    return out


def _same_value(a, b) -> bool:
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b and type(a) is type(b)


def same_record(a: dict, b: dict) -> bool:
    return list(a) == list(b) and all(_same_value(a[k], b[k]) for k in a)


def same_records(a: list[dict], b: list[dict]) -> bool:
    return len(a) == len(b) and all(same_record(x, y) for x, y in zip(a, b))
