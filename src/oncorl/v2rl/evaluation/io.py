"""Read, validate, write, merge and verify evaluation outputs (historical file layout and schemas).

An evaluation directory holds:

* ``episodes.csv``: one row per episode;
* ``visits.csv.gz``: one row per visit;
* ``obs_index.csv.gz`` and ``obs_<group>.npz``: the observations report-source agents acted on, when kept.

Numbers are written with ``%.6g``, as historically. Rules enforced here:

* **Never overwrite.** Files are created exclusively. Directories inside the repository's ``results/`` tree are
  refused, so historical evaluations cannot be replaced.
* **Never silently discard or alter.** Validation reports duplicate episode keys, missing columns, visits without an
  episode, episodes with missing visits, and observation stores that do not match their index; it removes nothing.
  ``merge`` rejects incompatible schemas and duplicate keys (the historical merge concatenated them silently), and
  it re-reads its output to confirm that every value survived unchanged.
* Corrupted or truncated files raise :class:`EvaluationIOError` naming the file.
"""

from __future__ import annotations

import gzip
import io as _io
import os
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .recorders import (
    EPISODE_COLUMNS,
    EPISODE_KEY,
    VISIT_ANNOTATION_COLUMNS,
    VISIT_CORE_COLUMNS,
    VISIT_ID_COLUMNS,
    VISIT_OPTIONAL_PREFIX,
)
from .runner import EvaluationResult

ROOT = Path(__file__).resolve().parents[4]
FLOAT_FORMAT = "%.6g"
#: numeric episode columns that must be present and finite in every row
REQUIRED_NUMERIC = ("log_ratio_d189", "pct_change_d189", "tumour_control", "dsn_days", "anc_nadir",
                    "longest_severe_run_days", "prolonged_severe", "cum_dose", "n_doses", "forced_holds",
                    "requested_holds", "progression_obs", "best_pct_true", "pr_true_any", "tumour_return",
                    "cost_return", "lagrangian_return", "n_visits")
#: columns compared by the historical ``v2rl_coordinated.py verify``
VERIFY_COLUMNS = ("tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir")
_READ_ERRORS = (OSError, EOFError, zlib.error, gzip.BadGzipFile, UnicodeDecodeError, pd.errors.ParserError,
                pd.errors.EmptyDataError, ValueError)


class EvaluationIOError(ValueError):
    """An evaluation file is missing, unreadable, inconsistent or would overwrite something."""


@dataclass
class EvaluationTables:
    episodes: pd.DataFrame
    visits: pd.DataFrame | None = None
    obs_index: pd.DataFrame | None = None
    observations: dict[str, np.ndarray] = field(default_factory=dict)
    path: Path | None = None


# ------------------------------------------------------------------------------------------------ writing
def check_output_dir(out: str | Path, names: Sequence[str]) -> Path:
    """Refuse paths inside ``<repo>/results`` and existing output files; returns the resolved directory."""
    out = Path(out).resolve()
    protected = (ROOT / "results").resolve()
    if out == protected or protected in out.parents:
        raise EvaluationIOError(f"refusing to write inside the repository's results/ tree ({out}); use a scratch "
                                "directory")
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise EvaluationIOError(f"refusing to overwrite existing file(s) in {out}: {existing}")
    return out


def _publish(write, final: Path) -> None:
    """Write via ``write(fileobj)`` to a temporary file in the same directory, then link it into place (fails if
    ``final`` exists: never overwrites)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{final.name}.", suffix=".tmp", dir=final.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)  # the usual permissions of a newly created file (mkstemp uses 0600)
        try:
            os.link(tmp, final)
        except FileExistsError:
            raise EvaluationIOError(f"refusing to overwrite {final}") from None
    finally:
        os.unlink(tmp)


def _csv_bytes(df: pd.DataFrame, float_format: str | None, gz: bool) -> bytes:
    text = df.to_csv(index=False, float_format=float_format)
    return gzip.compress(text.encode(), mtime=0) if gz else text.encode()


def output_names(result_or_tables) -> list[str]:
    names = ["episodes.csv", "visits.csv.gz"]
    if result_or_tables.observations:
        names += ["obs_index.csv.gz", *[f"obs_{g}.npz" for g in result_or_tables.observations]]
    return names


def write_evaluation(result: EvaluationResult | EvaluationTables, out: str | Path,
                     float_format: str | None = FLOAT_FORMAT) -> list[Path]:
    """Write the historical file set to ``out`` (exclusive creation). Gzip headers carry no timestamp."""
    names = output_names(result)
    out = check_output_dir(out, names)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    _publish(lambda f: f.write(_csv_bytes(result.episodes, float_format, False)), out / "episodes.csv")
    written.append(out / "episodes.csv")
    visits = result.visits if result.visits is not None else pd.DataFrame()
    _publish(lambda f: f.write(_csv_bytes(visits, float_format, True)), out / "visits.csv.gz")
    written.append(out / "visits.csv.gz")
    if result.observations:
        _publish(lambda f: f.write(_csv_bytes(result.obs_index, None, True)), out / "obs_index.csv.gz")
        written.append(out / "obs_index.csv.gz")
        for g, arr in result.observations.items():
            _publish(lambda f, a=arr: np.savez_compressed(f, obs=a), out / f"obs_{g}.npz")
            written.append(out / f"obs_{g}.npz")
    return written


# ------------------------------------------------------------------------------------------------ reading
def _read_csv(path: Path, what: str) -> pd.DataFrame:
    if not path.is_file():
        raise EvaluationIOError(f"{what}: {path.name} is missing")
    try:
        return pd.read_csv(path, low_memory=False)
    except _READ_ERRORS as exc:
        raise EvaluationIOError(f"{what}: {path.name} is corrupted or unreadable ({exc.__class__.__name__}: {exc})"
                                ) from exc


def read_evaluation(path: str | Path, require_visits: bool = True, validate: bool = True) -> EvaluationTables:
    """Read an evaluation directory (episodes, visits, observation stores) and validate it."""
    path = Path(path)
    if not path.is_dir():
        raise EvaluationIOError(f"evaluation directory {path} does not exist")
    ep = _read_csv(path / "episodes.csv", "episodes")
    vis = None
    if (path / "visits.csv.gz").exists() or require_visits:
        vis = _read_csv(path / "visits.csv.gz", "visits")
    idx, obs = None, {}
    if (path / "obs_index.csv.gz").exists():
        idx = _read_csv(path / "obs_index.csv.gz", "observation index")
        for g in idx["group"].unique() if "group" in idx else []:
            f = path / f"obs_{g}.npz"
            if not f.is_file():
                raise EvaluationIOError(f"observation store {f.name} listed in obs_index.csv.gz is missing")
            try:
                with np.load(f) as z:
                    obs[g] = z["obs"]
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError, zlib.error) as exc:
                raise EvaluationIOError(f"observation store {f.name} is corrupted ({exc.__class__.__name__})"
                                        ) from exc
    tables = EvaluationTables(ep, vis, idx, obs, path)
    if validate:
        validate_tables(tables)
    return tables


# ------------------------------------------------------------------------------------------------ validation
def _examples(df: pd.DataFrame, mask, cols, k: int = 3) -> list:
    return [tuple(r) for r in df.loc[mask, list(cols)].head(k).itertuples(index=False)]


def validate_tables(t: EvaluationTables) -> None:
    """Raise :class:`EvaluationIOError` listing every problem found (nothing is dropped or changed)."""
    problems: list[str] = []
    ep = t.episodes
    missing = [c for c in EPISODE_COLUMNS if c not in ep.columns]
    if missing:
        problems.append(f"episodes: incompatible schema, missing columns {missing}")
    else:
        dup = ep.duplicated(list(EPISODE_KEY), keep=False)
        if dup.any():
            problems.append(f"episodes: {int(dup.sum())} rows share an episode key {list(EPISODE_KEY)}, e.g. "
                            f"{_examples(ep, dup, EPISODE_KEY)}")
        for c in REQUIRED_NUMERIC:
            col = ep[c]
            if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                problems.append(f"episodes: column {c!r} is not numeric (dtype {col.dtype})")
            elif not np.isfinite(col.to_numpy(dtype=float)).all():
                problems.append(f"episodes: column {c!r} has {int((~np.isfinite(col.to_numpy(dtype=float))).sum())}"
                                " missing or non-finite value(s)")
        for c in ("policy", "source", "noise", "patient_id", "anc_set", "group", "kind"):
            if ep[c].isna().any():
                problems.append(f"episodes: column {c!r} has missing values")
    vis = t.visits
    if vis is not None and not missing:
        need = VISIT_CORE_COLUMNS + VISIT_ID_COLUMNS + VISIT_ANNOTATION_COLUMNS
        vmissing = [c for c in need if c not in vis.columns]
        if vmissing:
            problems.append(f"visits: incompatible schema, missing columns {vmissing}")
        else:
            vkey = ["policy", "source", "noise", "patient_id", "anc_set"]
            counts = vis.groupby(vkey, sort=False).size()
            eidx = pd.MultiIndex.from_frame(ep[vkey])
            orphan = ~counts.index.isin(eidx)
            if orphan.any():
                problems.append(f"visits: {int(counts[orphan].sum())} visit rows belong to no episode, e.g. "
                                f"{list(counts.index[orphan][:3])}")
            expected = pd.Series(ep["n_visits"].to_numpy(), index=eidx)
            expected = expected[~expected.index.duplicated()]
            got = counts.reindex(expected.index).fillna(0).astype(int)
            short = got.to_numpy() != expected.to_numpy()
            if short.any():
                problems.append(f"visits: {int(short.sum())} episode(s) do not have n_visits visit rows "
                                f"(incomplete output?), e.g. {list(expected.index[short][:3])}")
            if not short.any() and not orphan.any():
                numbered = vis.groupby(vkey, sort=False)["visit"].apply(lambda v: list(v) == list(range(len(v))))
                if not numbered.all():
                    problems.append(f"visits: {int((~numbered).sum())} episode(s) have visits out of order or "
                                    "renumbered")
    if t.obs_index is not None:
        ix = t.obs_index
        need = ("group", "policy", "seed", "noise", "patient_id", "anc_set", "visit", "row")
        imissing = [c for c in need if c not in ix.columns]
        if imissing:
            problems.append(f"obs_index: missing columns {imissing}")
        else:
            for g, sub in ix.groupby("group", sort=False):
                arr = t.observations.get(g)
                if arr is None:
                    problems.append(f"obs_index: no observation store for group {g!r}")
                elif arr.ndim != 2 or len(arr) != len(sub) or list(sub["row"]) != list(range(len(sub))):
                    problems.append(f"obs_{g}.npz: {len(arr) if arr.ndim else 0} rows do not match its {len(sub)} "
                                    "index rows")
    if problems:
        where = f" in {t.path}" if getattr(t, "path", None) else ""
        raise EvaluationIOError(f"invalid evaluation output{where}:\n  - " + "\n  - ".join(problems))


# ------------------------------------------------------------------------------------------------ merge
def _core_visit_columns(cols) -> set[str]:
    return {c for c in cols if not c.startswith(VISIT_OPTIONAL_PREFIX)}


def merge_evaluations(parts: Sequence[str | Path], out: str | Path, float_format: str | None = FLOAT_FORMAT
                      ) -> dict[str, Any]:
    """Concatenate evaluation parts, in order, into ``out`` (the historical ``merge``, with validation)."""
    if len(parts) < 2:
        raise EvaluationIOError("merge needs at least two parts")
    tables = [read_evaluation(p) for p in parts]
    cols0, vcols0 = set(tables[0].episodes.columns), _core_visit_columns(tables[0].visits.columns)
    for p, t in zip(parts[1:], tables[1:]):
        if set(t.episodes.columns) != cols0:
            raise EvaluationIOError(f"incompatible episode schemas: {Path(p).name} differs by "
                                    f"{sorted(set(t.episodes.columns) ^ cols0)}")
        vcols = _core_visit_columns(t.visits.columns)
        if vcols != vcols0:
            raise EvaluationIOError(f"incompatible visit schemas: {Path(p).name} differs by {sorted(vcols ^ vcols0)}")
    ep = pd.concat([t.episodes for t in tables])
    dup = ep.duplicated(list(EPISODE_KEY), keep=False)
    if dup.any():
        raise EvaluationIOError(f"{int(dup.sum())} episode rows appear in more than one part, e.g. "
                                f"{_examples(ep, dup, EPISODE_KEY)}; refusing to merge")
    groups: dict[str, str] = {}
    for p, t in zip(parts, tables):
        for g in t.observations:
            if g in groups:
                raise EvaluationIOError(f"observation group {g!r} appears in {groups[g]} and {Path(p).name}")
            groups[g] = Path(p).name
    vis = pd.concat([t.visits for t in tables])
    idx = [t.obs_index for t in tables if t.obs_index is not None]
    merged = EvaluationTables(ep, vis, pd.concat(idx) if idx else None,
                              {g: a for t in tables for g, a in t.observations.items()})
    written = write_evaluation(merged, out, float_format)
    back = read_evaluation(out)
    for name, a, b in (("episodes", ep, back.episodes), ("visits", vis, back.visits)):
        if not a.reset_index(drop=True).equals(b.reset_index(drop=True)):
            raise EvaluationIOError(f"merged {name} did not round-trip unchanged; output in {out} is suspect")
    return {"parts": [str(p) for p in parts], "episodes": len(ep), "visits": len(vis),
            "observation_groups": sorted(groups), "files": [p.name for p in written]}


# ------------------------------------------------------------------------------------------------ verify
def _csv_round(x):
    return float(FLOAT_FORMAT % x) if pd.notna(x) else x


def verify_against(new: pd.DataFrame, saved: pd.DataFrame, columns: Sequence[str] | None = None,
                   key: Sequence[str] = EPISODE_KEY, rtol: float = 1e-5) -> dict[str, Any]:
    """Compare recomputed episode rows with saved ones, per policy group, without dropping anything silently.

    Reports matched rows, saved rows not recomputed and recomputed rows not saved. For every matched value it
    reports the maximum absolute difference, whether the values agree within the historical tolerance
    (``rtol * (1 + |x|)``, as ``v2rl_coordinated.py verify``), and whether they agree exactly once the new value is
    printed with ``%.6g`` like the saved file.
    """
    key = list(key)
    for name, df in (("new", new), ("saved", saved)):
        if df.duplicated(key).any():
            raise EvaluationIOError(f"{name} rows have duplicate keys {key}")
    columns = list(columns) if columns is not None else [c for c in REQUIRED_NUMERIC if c in new and c in saved]
    j = new.merge(saved[key + columns], on=key, how="outer", suffixes=("", "_saved"), indicator=True)
    both = j[j._merge == "both"]
    report: dict[str, Any] = {"matched_rows": int(len(both)),
                              "saved_rows_not_recomputed": int((j._merge == "right_only").sum()),
                              "recomputed_rows_not_in_saved": int((j._merge == "left_only").sum()), "groups": {}}
    for g, sub in both.groupby("policy", sort=True) if len(both) else []:
        grp = g.split("/")[0] + ("@last" if str(g).endswith("@last") and "/" in str(g) else "")
        r = report["groups"].setdefault(grp, {"rows": 0, "max_abs_diff": {}, "within_tolerance": True,
                                              "exact_at_csv_precision": True})
        r["rows"] += len(sub)
        for c in columns:
            a, b = sub[c].astype(float), sub[f"{c}_saved"].astype(float)
            d = float((a - b).abs().max())
            r["max_abs_diff"][c] = max(d, r["max_abs_diff"].get(c, 0.0))
            r["within_tolerance"] &= bool(((a - b).abs() <= rtol * (1 + a.abs())).all())
            r["exact_at_csv_precision"] &= bool((a.map(_csv_round) == b).all())
    report["all_within_tolerance"] = all(v["within_tolerance"] for v in report["groups"].values())
    report["all_exact_at_csv_precision"] = all(v["exact_at_csv_precision"] for v in report["groups"].values())
    return report


def csv_text(df: pd.DataFrame, float_format: str | None = FLOAT_FORMAT) -> str:
    """The exact text a table is written as (for byte-level comparisons)."""
    buf = _io.StringIO()
    df.to_csv(buf, index=False, float_format=float_format)
    return buf.getvalue()
