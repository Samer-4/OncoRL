"""Seeding helpers and the patient-seed scheme.

Why this module exists
----------------------
The upstream simulator draws *all* of its randomness -- patient PK/PD parameters, initial state,
state noise, observation noise and missingness -- from NumPy's **global** RNG, and
``AhnChemoEnv.reset(seed)`` calls ``np.random.seed(seed)``. Consequences:

1. Every ``env.reset`` must receive an explicit integer seed. ``reset(seed=None)`` re-seeds the
   global RNG from OS entropy, which silently destroys reproducibility.
2. Agent-side randomness (warm-up actions, exploration noise, replay sampling, target-policy
   smoothing, random baselines) uses dedicated generators (``np.random.Generator`` /
   ``torch.Generator``) so it neither perturbs nor is perturbed by the simulator's global stream.
3. Evaluation rollouts interleaved with training are wrapped in :func:`preserved_global_numpy_rng`
   so that they do not alter the noise stream of the training environment's current episode.

Patient seeds
-------------
An episode seed fully determines the simulated patient (parameters + initial state) and, given the
action sequence, every noise realisation. Three disjoint seed ranges are used:

* training episodes:   ``TRAIN_SEED_STRIDE * (run_seed + 1) + episode_index``  (>= 1,000,000)
* validation episodes: ``validation_seed_base + i``  (default 10,000 + i; checkpoint selection)
* test episodes:       ``test_seed_base + i``        (default 20,000 + i; final reporting only)

so no test patient is ever seen during training or used for model selection.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

TRAIN_SEED_STRIDE = 1_000_000
DEFAULT_VALIDATION_SEED_BASE = 10_000
DEFAULT_TEST_SEED_BASE = 20_000
_MAX_NUMPY_SEED = 2**32 - 1


def set_global_seeds(seed: int) -> None:
    """Seed Python's ``random``, NumPy's global RNG and PyTorch's default generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch(num_threads: int = 1, deterministic: bool = True) -> None:
    """Set the CPU thread count and request deterministic kernels.

    One thread is both the fastest option for these small MLPs on a laptop CPU and removes
    thread-count-dependent floating-point reduction order.
    """
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


@contextmanager
def preserved_global_numpy_rng() -> Iterator[None]:
    """Run a block without leaking changes to NumPy's global RNG state (e.g. evaluation rollouts)."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def train_episode_seed(run_seed: int, episode_index: int) -> int:
    """Patient seed for training episode ``episode_index`` of training run ``run_seed``."""
    if run_seed < 0 or episode_index < 0:
        raise ValueError("run_seed and episode_index must be non-negative")
    if episode_index >= TRAIN_SEED_STRIDE:
        raise ValueError(f"episode_index must be < {TRAIN_SEED_STRIDE}")
    seed = TRAIN_SEED_STRIDE * (run_seed + 1) + episode_index
    if seed > _MAX_NUMPY_SEED:
        raise ValueError("run_seed too large for np.random.seed")
    return seed


def validation_seeds(n: int, base: int = DEFAULT_VALIDATION_SEED_BASE) -> list[int]:
    """Patient seeds used for periodic evaluation / checkpoint selection during training."""
    return _seed_range(n, base)


def test_seeds(n: int, base: int = DEFAULT_TEST_SEED_BASE) -> list[int]:
    """Held-out patient seeds used only for final evaluation of every policy (matched across policies)."""
    return _seed_range(n, base)


def _seed_range(n: int, base: int) -> list[int]:
    if n < 0:
        raise ValueError("n must be non-negative")
    if base < 0 or base + n >= TRAIN_SEED_STRIDE:
        raise ValueError(f"evaluation seeds must lie in [0, {TRAIN_SEED_STRIDE}) to stay disjoint from training seeds")
    return [base + i for i in range(n)]
