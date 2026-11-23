"""Replay-buffer integrity, selection-log parsing and manifest verification (research only).

Extracted from ``scripts/v2rl_preflight.py`` (``replay_integrity`` and Gate 1's manifest check, ``g1_manifest``) and
``scripts/v2rl_canary.py`` (``feasible_flags``), which are unchanged. File hashing reuses the canonical
:mod:`oncorl.artifacts` (``sha256_file``, ``validate_relpath``, ``status``) rather than a second implementation.

* :func:`replay_integrity` re-derives, from a complete n = 1 training replay buffer, everything the training loop
  logged: transition chaining, episode starts, the visit schedule and terminal flags, discounts, the executed request
  reproduced from each stored action, the mandatory and requested holds, and the per-episode sums of rewards, costs,
  holds, doses and cumulative dose against ``episodes.csv``. Every inconsistency is counted by name; the check is not
  allowed to be vacuous (the tests corrupt buffers one way at a time).
* :func:`feasible_flags` parses ``selection.csv``'s ``sel_feasible`` column strictly (the 2026-11-15 erratum).
* :func:`verify_manifest` checks a JSON SHA-256 manifest (``{"files": {path: {"sha256": ...}}}``, such as the frozen
  ``baseline_manifest.json``): a listed file is *changed* if its SHA-256 differs and *missing* if absent; the check
  passes only with neither. Manifest paths must be relative and normalised (``oncorl.artifacts.validate_relpath``);
  the historical gate never met any other path.
* :func:`verify_artifacts` is ``oncorl.artifacts.status`` for ``ARTIFACTS.sha256`` (matching, missing, corrupted,
  unsafe).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl import artifacts
from oncorl.v2rl.config import ANC_SETS, load_experiment
from oncorl.v2rl.learners import load_learner

BASELINE_MANIFEST = "results/v2rl/bounded_k10/verification/baseline_manifest.json"


# ------------------------------------------------------------------------------------------------ replay buffers
def executed_requests(lr, acts: np.ndarray) -> np.ndarray:
    """The executed request (mg/m^2) that the training loop / policy sends for stored action vectors."""
    d = np.asarray(lr.to_dose(acts), np.float64)
    return d.min(axis=1) if d.ndim == 2 else d


def replay_integrity(run_dir: str | Path) -> dict:
    """Check a COMPLETE (never wrapped, n = 1) training replay buffer against the run's episode log
    (``v2rl_preflight.replay_integrity``). ``problems`` maps each failed check to its count; empty when clean."""
    run_dir = Path(run_dir)
    exp = load_experiment(run_dir / "config.yaml")
    lr = load_learner(run_dir / "last.pt")
    z = np.load(run_dir / "last_buffer.npz")
    n = int(z["size"])
    if exp.agent.n_step != 1 or n >= exp.agent.buffer_size:
        return {"applicable": False, "reason": "n-step or wrapped buffer"}
    s, rw = exp.env, exp.reward
    F = {f: i for i, f in enumerate(lr.layout.features)}
    obs, nxt, acts = z["obs"][:n].astype(np.float64), z["next_obs"][:n].astype(np.float64), z["actions"][:n]
    tum, cost, disc = z["tumour"][:n, 0].astype(np.float64), z["cost"][:n, 0].astype(np.float64), z["discount"][:n, 0]
    done, cfg = z["done"][:n, 0] > 0.5, z["config"][:n]
    ep = pd.read_csv(run_dir / "episodes.csv")
    ends = np.flatnonzero(done)
    starts = np.r_[0, ends[:-1] + 1]
    problems: dict[str, int] = {}

    def bad(name: str, mask) -> None:
        k = int(np.sum(mask))
        if k:
            problems[name] = problems.get(name, 0) + k

    bad("rows after the last terminal transition", n - (ends[-1] + 1) if len(ends) else n)
    bad("episode count differs from episodes.csv", len(ends) != len(ep))
    bad("non-finite or out-of-box actions", ~(np.isfinite(acts).all(1) & (np.abs(acts) <= 1.0).all(1)))
    cont = ~done[:-1]  # chaining and resets
    bad("next_obs[i] != obs[i+1] within an episode", ~np.all(nxt[:-1][cont] == obs[1:][cont], axis=1))
    first = obs[starts]
    bad("episode does not start at day 0 with no doses",
        (first[:, F["time_frac"]] != 0) | (first[:, F["n_doses_frac"]] != 0))
    bad("ANC model changes within an episode", np.repeat(cfg[starts], np.diff(np.r_[starts, n])) != cfg)
    t0, t1 = obs[:, F["time_frac"]] * s.horizon_days, nxt[:, F["time_frac"]] * s.horizon_days
    held = nxt[:, F["last_was_hold"]] > 0.5
    wait = np.where(held, s.hold_days, s.cycle_days)
    final = t0 + wait >= s.horizon_days - 1e-3  # visit days are multiples of 7; float32 time features
    bad("terminal flag does not match the visit schedule", final != done)
    bad("visit interval does not follow the dose/hold rule", np.abs(t1 - np.where(done, s.evaluation_day, t0 + wait))
        > 1e-3)
    bad("discount != gamma^(dt/21)", np.abs(disc - rw.gamma_per_cycle ** ((t1 - t0) / s.cycle_days)) > 1e-6)
    req = executed_requests(lr, acts)  # executed request reproduced from the stored action, and the hold rule
    below = obs[:, F["tox_below_hold"]] > 0.5
    given = nxt[:, F["last_dose_frac"]] * s.max_dose
    bad("administered dose != request reproduced from the stored action", (~held) & (np.abs(given - req) > 1e-3))
    bad("dose given although the measured visit ANC was below the hold threshold", (~held) & below)
    bad("dose given although the request was below the minimum", (~held) & (req < s.min_administered_dose - 1e-9))
    bad("hold without a hold reason", held & ~below & (req >= s.min_administered_dose))
    forced, requested = (held & below).astype(int), (held & ~below).astype(int)
    m = min(len(ends), len(ep))
    e, st = ep.iloc[:m], starts[:m]
    sums = {"tumour": np.add.reduceat(tum, st) / rw.tumour_scale, "dsn": np.add.reduceat(cost, st) * rw.cost_unit_days,
            "forced": np.add.reduceat(forced, st), "requested": np.add.reduceat(requested, st),
            "n_doses": np.add.reduceat((~held).astype(int), st),
            "cum_dose": np.add.reduceat(np.where(held, 0.0, req), st)}
    bad("sum of tumour rewards != logged tumour control", np.abs(sums["tumour"] - e.tumour_control.to_numpy()) > 1e-4)
    bad("sum of costs x cost unit != logged DSN", np.abs(sums["dsn"] - e.dsn_days.to_numpy()) > 1e-3)
    bad("forced-hold count != logged", sums["forced"] != e.forced_holds.to_numpy())
    bad("requested-hold count != logged", sums["requested"] != e.requested_holds.to_numpy())
    bad("dose count != logged", sums["n_doses"] != e.n_doses.to_numpy())
    bad("cumulative dose != logged", np.abs(sums["cum_dose"] - e.cum_dose.to_numpy()) > 1e-2)
    bad("ANC model != logged", np.array(ANC_SETS)[cfg[st]] != e.anc_set.to_numpy())
    ep_cfg = cfg[st]
    return {"applicable": True, "learner": type(lr).__name__, "transitions": n, "episodes": int(len(ends)),
            "problems": problems,
            "forced_holds_by_anc_model": {a: int(sums["forced"][ep_cfg == i].sum()) for i, a in enumerate(ANC_SETS)},
            "requested_holds": int(requested.sum()), "max_dose_mismatch_mg": float(np.abs(given - req)[~held].max())}


# ------------------------------------------------------------------------------------------------ selection logs
def feasible_flags(col: pd.Series) -> pd.Series:
    """Parse ``selection.csv``'s ``sel_feasible`` (``v2rl_canary.feasible_flags``). The training loop writes
    float(selection DSN <= kappa), i.e. 1.0 / 0.0; booleans and their string forms are accepted too. Anything else is
    an error, never a silent False."""
    def one(v) -> bool:
        t = str(v).strip().lower()
        if t in ("1", "1.0", "true"):
            return True
        if t in ("0", "0.0", "false"):
            return False
        raise ValueError(f"unparseable sel_feasible value {v!r}")
    return col.map(one).astype(bool)


# ------------------------------------------------------------------------------------------------ manifests
@dataclass(frozen=True)
class ManifestCheck:
    manifest: str
    files_checked: int
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    created: str | None = None

    @property
    def ok(self) -> bool:
        return not self.changed and not self.missing


def verify_manifest(root: str | Path, manifest: str | Path = BASELINE_MANIFEST) -> ManifestCheck:
    """Check every file of a JSON SHA-256 manifest under ``root`` (Gate 1 of ``v2rl_preflight``). Raises
    :class:`oncorl.artifacts.ManifestError` for a malformed manifest."""
    root = Path(root)
    path = manifest if Path(manifest).is_absolute() else root / manifest
    try:
        man = json.loads(Path(path).read_text())
        files = man["files"]
        items = [(rel, meta["sha256"]) for rel, meta in files.items()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise artifacts.ManifestError(f"{manifest}: unreadable or malformed manifest ({exc!r})") from exc
    changed, missing = [], []
    for rel, digest in items:
        try:
            artifacts.validate_relpath(rel)
        except artifacts.ArtifactPathError as exc:
            raise artifacts.ManifestError(f"{manifest}: {exc}") from exc
        if not isinstance(digest, str) or len(digest) != 64:
            raise artifacts.ManifestError(f"{manifest}: {rel}: malformed SHA-256 {digest!r}")
        p = root / rel
        if not p.exists():
            missing.append(rel)
        elif artifacts.sha256_file(p) != digest:
            changed.append(rel)
    return ManifestCheck(str(manifest), len(items), changed, missing, man.get("created"))


def verify_artifacts(root: str | Path = artifacts.DEFAULT_ROOT) -> artifacts.ArtifactStatus:
    """``oncorl.artifacts.status`` for the gitignored research artifacts listed in ``ARTIFACTS.sha256``."""
    return artifacts.status(root)
