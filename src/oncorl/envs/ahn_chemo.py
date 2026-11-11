"""Thin adapter around the *unmodified* upstream DTRGym ``AhnChemoEnv``.

Nothing in this module changes the simulator's dynamics, reward, termination rule or observation
model. It only:

* imports DTRGym while silencing a fixed list of known deprecation warnings emitted by its legacy
  dependency chain (``DTRGym`` -> ``simglucose==0.2.3`` -> ``gym==0.9.4`` -> ``pkg_resources``);
* creates environments through ``gymnasium.make`` (this is required: the upstream ``reset`` writes to
  ``self.spec.reward_threshold``, and ``spec`` only exists for registered environments);
* converts the upstream ``info["state"]`` dictionary -- the *full* simulator state, including the
  normal-cell count ``N`` that is hidden from the agent -- into a fixed-order array for analysis
  logging (it must never be fed to a policy); and
* records provenance (pinned commit, source-file hash, noise settings) for reproducibility.

Upstream source: https://github.com/GilesLuo/DTRGym/blob/1f4fed49769b371c01d90959d2e012154068b3be/DTRGym/ahn_chemo_env.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

# --------------------------------------------------------------------------------------------------
# Provenance of the upstream simulator.
# --------------------------------------------------------------------------------------------------
UPSTREAM_REPO_URL = "https://github.com/GilesLuo/DTRGym"
UPSTREAM_COMMIT = "1f4fed49769b371c01d90959d2e012154068b3be"  # tag v0.1.0, 2024-03-19
UPSTREAM_VERSION = "0.1.0"
#: sha256 of ``DTRGym/ahn_chemo_env.py`` at ``UPSTREAM_COMMIT`` (identical in the PyPI 0.1.0 wheel).
UPSTREAM_AHN_SHA256 = "0c0232520f67f0b7cdbddbed3400a4bcc3f6e124914457277205e9362e2b5a0e"

#: Continuous-action AhnChemoEnv variants registered by ``DTRGym/__init__.py``.
#: settings 1-5 are fixed upstream configurations; the bare id uses the ``AhnChemoEnv`` defaults
#: (obs_noise=0.2, state_noise=0.5, pkpd_noise=0.1, missing_rate=0.0) and accepts overrides.
CONTINUOUS_ENV_IDS: tuple[str, ...] = (
    "AhnChemoEnv-continuous",
    "AhnChemoEnv-continuous-setting1",
    "AhnChemoEnv-continuous-setting2",
    "AhnChemoEnv-continuous-setting3",
    "AhnChemoEnv-continuous-setting4",
    "AhnChemoEnv-continuous-setting5",
)
GENERIC_ENV_ID = "AhnChemoEnv-continuous"

#: Order of the full simulator state used throughout this project (analysis/logging only).
STATE_KEYS: tuple[str, ...] = ("N", "T", "I", "B")
#: Upstream ``info["state"]`` keys (see ``AhnChemoEnv.state_map`` upstream).
UPSTREAM_STATE_NAMES: dict[str, str] = {
    "N": "Normal Cell Population",
    "T": "Tumor Cell Population",
    "I": "Immune Cell Population",
    "B": "Drug Concentration",
}
#: What the agent observes, in order (upstream ``_state2obs``: ``[T, I, B]``; ``N`` is hidden).
OBS_KEYS: tuple[str, ...] = ("T", "I", "B")
#: Upstream hard-codes death as ``N_{t+1} < 0.7 * N_0`` in ``AhnChemoEnv.step``.
DEATH_THRESHOLD_FRACTION = 0.7

# Known warnings from legacy upstream dependencies. They are cosmetic and documented in
# docs/upstream_environment.md; anything else is left visible.
_IMPORT_WARNING_PATTERNS: tuple[tuple[str, type[Warning]], ...] = (
    (r"distutils Version classes are deprecated", DeprecationWarning),  # gym==0.9.4
    (r"pkg_resources is deprecated", UserWarning),  # gym==0.9.4 imports pkg_resources
    (r"Deprecated call to `pkg_resources.declare_namespace", DeprecationWarning),
)
# Emitted on every step by ``float(reward)`` at DTRGym/ahn_chemo_env.py:44, because the upstream
# reward is a shape-(1,) array. Harmless with numpy==1.25.2 (a reason numpy is pinned).
_STEP_WARNING_PATTERN = r"Conversion of an array with ndim > 0 to a scalar is deprecated"

_DTRGYM_IMPORTED = False


def import_dtrgym():
    """Import ``DTRGym`` (which registers its environments with gymnasium) and return the module."""
    global _DTRGYM_IMPORTED
    # Record every warning raised while importing, then re-emit all but the known legacy ones through
    # the normal filters. (Plain "ignore" filters are not enough: tianshou==0.5.0, imported by
    # DTRGym.base, calls ``warnings.simplefilter("once", DeprecationWarning)`` mid-import, which would
    # pre-empt them. Leaving the ``catch_warnings`` context also undoes that process-wide change.)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import DTRGym  # noqa: F401  (import has the side effect of registering environments)
    for w in caught:
        known = any(
            re.match(pattern, str(w.message)) and issubclass(w.category, category)
            for pattern, category in _IMPORT_WARNING_PATTERNS
        )
        if not known:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if not _DTRGYM_IMPORTED:
        warnings.filterwarnings(
            "ignore", message=_STEP_WARNING_PATTERN, category=DeprecationWarning, module=r"DTRGym\..*"
        )
        _DTRGYM_IMPORTED = True
    return DTRGym


def make_env(env_id: str, max_t: int | None = None, env_kwargs: dict[str, Any] | None = None) -> gym.Env:
    """Create an upstream AhnChemoEnv through ``gymnasium.make``.

    Args:
        env_id: one of :data:`CONTINUOUS_ENV_IDS`.
        max_t: episode length in 6-hour steps (upstream default 600 = 150 days). ``None`` keeps the
            upstream default.
        env_kwargs: extra ``AhnChemoEnv`` constructor arguments (``obs_noise``, ``state_noise``,
            ``pkpd_noise``, ``missing_rate``, ``delayed_steps``). Only accepted for the generic id,
            because the ``-settingN`` factories upstream do not forward them.
    """
    if env_id not in CONTINUOUS_ENV_IDS:
        raise ValueError(f"Unsupported env_id {env_id!r}; expected one of {CONTINUOUS_ENV_IDS}.")
    import_dtrgym()
    kwargs: dict[str, Any] = {}
    if max_t is not None:
        if int(max_t) <= 0:
            raise ValueError("max_t must be positive")
        kwargs["max_t"] = int(max_t)
    if env_kwargs:
        if env_id != GENERIC_ENV_ID:
            raise ValueError(
                f"env_kwargs are only supported for {GENERIC_ENV_ID!r}; the settings variants are fixed upstream."
            )
        kwargs.update(env_kwargs)
    return gym.make(env_id, **kwargs)


def full_state_from_info(info: dict[str, Any]) -> np.ndarray:
    """Return the full simulator state ``[N, T, I, B]`` from an upstream ``info`` dict.

    This is privileged information (``N`` is hidden from the agent). Use it for analysis and
    plotting only -- never as a policy input.
    """
    state = info["state"]
    return np.array([float(state[UPSTREAM_STATE_NAMES[k]]) for k in STATE_KEYS], dtype=np.float64)


def step_days(env: gym.Env) -> float:
    """Simulated duration of one environment step in days (upstream ``AhnODE.time_interv`` = 0.25)."""
    return float(env.unwrapped.Simulator.time_interv)


def env_settings(env: gym.Env) -> dict[str, Any]:
    """Noise/missingness/horizon settings of an upstream AhnChemoEnv instance."""
    u = env.unwrapped
    return {
        "env_id": env.spec.id if env.spec is not None else None,
        "max_t": int(u.max_t),
        "step_days": step_days(env),
        "horizon_days": int(u.max_t) * step_days(env),
        "obs_noise": float(u.obs_noise),
        "state_noise": float(u.state_noise),
        "pkpd_noise": float(u.pkpd_noise),
        "missing_rate": float(u.missing_rate),
        "delayed_steps": int(u.delayed_steps),
        "observation_space": repr(env.observation_space),
        "action_space": repr(env.action_space),
        "obs_keys": list(OBS_KEYS),
        "state_keys": list(STATE_KEYS),
    }


def upstream_source_path() -> Path:
    """Location of the installed ``DTRGym/ahn_chemo_env.py`` (found without importing DTRGym)."""
    spec = importlib.util.find_spec("DTRGym")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("DTRGym is not installed; see README.md for setup instructions.")
    return Path(list(spec.submodule_search_locations)[0]) / "ahn_chemo_env.py"


def verify_upstream_source(strict: bool = False) -> dict[str, Any]:
    """Check that the installed upstream simulator file matches the pinned commit byte-for-byte.

    Args:
        strict: raise ``RuntimeError`` on mismatch instead of returning ``match=False``.
    """
    path = upstream_source_path()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "path": str(path),
        "sha256": digest,
        "expected_sha256": UPSTREAM_AHN_SHA256,
        "match": digest == UPSTREAM_AHN_SHA256,
    }
    if strict and not result["match"]:
        raise RuntimeError(
            f"Installed DTRGym/ahn_chemo_env.py ({digest}) does not match the pinned upstream commit "
            f"{UPSTREAM_COMMIT} ({UPSTREAM_AHN_SHA256})."
        )
    return result


def provenance() -> dict[str, Any]:
    """Versions of the simulator and the numerical stack, for run metadata."""
    from importlib.metadata import PackageNotFoundError, version

    def _v(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "upstream_repo": UPSTREAM_REPO_URL,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_version": UPSTREAM_VERSION,
        "upstream_source_check": verify_upstream_source(strict=False),
        "packages": {
            name: _v(name)
            for name in (
                "DTRGym",
                "gymnasium",
                "numpy",
                "scipy",
                "torch",
                "pandas",
                "matplotlib",
                "simglucose",
                "gym",
                "tianshou",
                "setuptools",
            )
        },
    }
