"""Tiny smoke-trained learners for the diagnostics parity tests (Phase 2 Batch 5).

Each run trains for 8 episodes with small networks into a temporary directory (never into results/). The learners
are fixed by their seed and configuration; they are only reference inputs for comparing a canonical function with
the historical script function on the same learner, not research results.
"""

from __future__ import annotations

from pathlib import Path

from oncorl.v2rl.config import experiment_from_dict, load_experiment
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {"td3": "pilot.yaml", "matd3_seq": "coordinated_k10.yaml", "matd3_seq_bounded": "bounded_k10.yaml",
           "td3_struct": "structured_td3_k10.yaml", "matd3_seq_struct": "structured_matd3_k10.yaml"}


def smoke_run(out_dir: Path, kind: str, seed: int = 0) -> Path:
    """Train a tiny ``kind`` learner into ``out_dir / <kind> / seed_<seed>`` and return that run directory."""
    d = load_experiment(ROOT / "configs" / "v2rl" / CONFIGS[kind]).to_dict()
    d["train"].update(episodes=8, warmup_episodes=3, eval_every_episodes=8, checkpoint_every_episodes=8,
                      selection_patients=1)
    d["agent"].update(batch_size=16, hidden_sizes=[16, 16])
    if kind.endswith("_struct"):
        d["agent"].update(cf_every_episodes=1, cf_min_states=1, cf_batch_states=4)
    run = Path(out_dir) / kind / f"seed_{seed}"
    train(experiment_from_dict({**d, "output_dir": str(run)}), seed, run, log=lambda *_: None)
    if not (run / "best.pt").is_file():
        raise RuntimeError(f"smoke run {run} wrote no best.pt")
    return run
