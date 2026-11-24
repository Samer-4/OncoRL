"""The study registry: a directory of versioned study files (default ``configs/studies/``) with unique identifiers.

Listing parses each file's structure only. It reads no referenced file and imports no agent code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from oncorl.artifacts import DEFAULT_ROOT
from oncorl.v2rl.studies.spec import StudySpec, StudySpecError

DEFAULT_DIRECTORY = Path("configs") / "studies"
STUDY_SUFFIXES = (".yaml", ".yml", ".json")


def read_study_file(path: str | Path) -> Any:
    """The raw content of a YAML or JSON study file (one mapping). Raises :class:`StudySpecError`."""
    path = Path(path)
    if path.suffix.lower() not in STUDY_SUFFIXES:
        raise StudySpecError(f"{path.name}: a study file must be .yaml, .yml or .json")
    try:
        text = path.read_text()
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            import yaml

            data = yaml.safe_load(text)
    except Exception as exc:  # missing, unreadable, or invalid YAML / JSON
        raise StudySpecError(f"{path.name}: cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise StudySpecError(f"{path.name}: a study file must hold one mapping")
    return data


def load_study(path: str | Path) -> StudySpec:
    """Parse a study file (structure only; see :func:`oncorl.v2rl.studies.validate_study_file` for validation)."""
    return StudySpec.from_dict(read_study_file(path))


@dataclass(frozen=True)
class StudyListing:
    path: str
    id: str | None
    status: str | None
    title: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "id": self.id, "status": self.status, "title": self.title, "error": self.error}


def list_studies(directory: str | Path | None = None, *, root: str | Path = DEFAULT_ROOT) -> tuple[StudyListing, ...]:
    """Every study file in ``directory`` (default ``<root>/configs/studies``), sorted by file name."""
    directory = Path(root) / DEFAULT_DIRECTORY if directory is None else Path(directory)
    if not directory.is_dir():
        return ()
    out = []
    for path in sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in STUDY_SUFFIXES):
        try:
            spec = load_study(path)
        except StudySpecError as exc:
            out.append(StudyListing(str(path), None, None, None, str(exc)))
        else:
            out.append(StudyListing(str(path), spec.id, spec.status, spec.title))
    return tuple(out)


def duplicate_ids(listings: tuple[StudyListing, ...]) -> dict[str, list[str]]:
    """Study identifiers used by more than one file."""
    seen: dict[str, list[str]] = {}
    for item in listings:
        if item.id is not None:
            seen.setdefault(item.id, []).append(item.path)
    return {k: v for k, v in seen.items() if len(v) > 1}
