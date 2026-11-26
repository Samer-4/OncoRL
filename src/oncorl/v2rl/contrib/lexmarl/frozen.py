"""Control 1 (K4): the original population-constrained TD3, trained by the frozen ``oncorl.v2rl.train`` unchanged.

The frozen trainer keeps only ``best.pt`` and ``last.pt``. To make every selection-point checkpoint available to the
patient-level rule without touching frozen code, the run is executed in chunks of ``eval_every_episodes`` with the
frozen trainer's own resume (bit-identical to an uninterrupted run; tested in ``tests/test_lexmarl.py``), and
``last.pt`` is copied to ``snapshots/ep_XXXX.pt`` after each chunk. Chunk ends coincide with the frozen trainer's
selection and checkpoint cadence, so no extra selection evaluation or computation occurs.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from oncorl.v2rl.config import load_experiment


def train_chunked(config_path: str, seed: int, run_dir: str | Path, log=print,
                  overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    from oncorl.v2rl.train import train

    exp = load_experiment(config_path, overrides)
    run_dir = Path(run_dir)
    snaps = run_dir / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    chunk = exp.train.eval_every_episodes
    if exp.train.checkpoint_every_episodes != chunk or exp.train.episodes % chunk:
        raise ValueError("chunked training needs checkpoint cadence == selection cadence dividing the episode count")
    res: dict[str, Any] = {}
    for end in range(chunk, exp.train.episodes + 1, chunk):
        snap = snaps / f"ep_{end - 1:04d}.pt"
        if snap.exists():
            continue
        res = train(exp, seed, run_dir, resume=True, log=log, stop_after_episodes=end)
        shutil.copy2(run_dir / "last.pt", snap)
    return res
