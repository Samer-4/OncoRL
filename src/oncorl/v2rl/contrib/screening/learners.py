"""Build and load screening learners (S1–S5). S0 and S6 are the unchanged ``anc_first`` / ``lexmarl`` learners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ScreenConfig
from .offpolicy import CHECKPOINT_FORMAT, LexMADDPGLearner, LexSACLearner
from .ppo import LexPPOLearner

CLASSES = {"sac": LexSACLearner, "maddpg": LexMADDPGLearner, "ppo": LexPPOLearner}


def build(cfg: ScreenConfig, seed: int, max_dose: float = 100.0, device: str = "cpu"):
    if cfg.algorithm not in CLASSES:
        raise ValueError(f"{cfg.sandbox} ({cfg.algorithm}) is a lexmarl reference sandbox; use its own learner")
    return CLASSES[cfg.algorithm](cfg, seed, max_dose, device)


def load(path: str | Path, device: str = "cpu"):
    st = torch.load(path, map_location=device, weights_only=True)
    if st.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a screening checkpoint")
    lr = build(ScreenConfig.from_dict(st["config"]), st["seed"], st["max_dose"], device)
    lr.load_state_dict(st)
    lr.extra = st.get("extra", {})
    return lr


def read_header(path: str | Path) -> dict[str, Any]:
    st = torch.load(path, map_location="cpu", weights_only=True)
    if st.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a screening checkpoint")
    return {k: st[k] for k in ("format", "sandbox", "config", "seed", "max_dose", "observation_layout")}


def state_fingerprint(learner) -> str:
    """SHA-256 over every parameter, optimiser state and RNG state (isolation tests)."""
    import hashlib
    import io

    buf = io.BytesIO()
    torch.save(learner.state_dict(), buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()
