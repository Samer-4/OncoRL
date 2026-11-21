"""Provenance records for OncoRL outputs (schema ``oncorl.provenance/1``). Research simulation only.

``collect()`` gathers what is needed to tie an output to the exact code and environment that produced it:

* the git commit, branch, ``git describe`` output, and dirty state (changed tracked paths, untracked count);
* Python, operating system and machine;
* versions of the relevant packages;
* SHA-256 of explicitly supplied files;
* the SHA-256 of the effective experiment configuration (canonical JSON);
* a UTC timestamp and the schema version.

Guarantees:

* **No random state is touched.** No random-number generator is used, seeded or advanced. PyTorch is never imported
  here; its runtime settings are read only if the caller has already imported it.
* **Privacy.** Paths inside the repository are recorded relative to its root. Paths outside it are recorded by file
  name only, and the home directory is masked as ``~`` in free text. No user or host names are recorded.
* **Strict by default.** If any part cannot be collected (git metadata, a requested file, the configuration),
  ``ProvenanceError`` is raised instead of returning a silently incomplete record. ``strict=False`` records the
  failures explicitly under ``"errors"``.

Command line::

    python -m oncorl.provenance [--file PATH ...] [--config YAML] [--out FILE] [--allow-incomplete]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA = "oncorl.provenance/1"
#: distributions whose versions are recorded (absent ones are recorded as ``None``)
PACKAGES = ("oncorl", "numpy", "scipy", "pandas", "torch", "gymnasium", "PyYAML", "matplotlib", "DTRGym")
MAX_DIRTY_PATHS = 50
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]


class ProvenanceError(RuntimeError):
    """A provenance record could not be collected completely."""


# ------------------------------------------------------------------------------------------------ helpers
def mask_home(text: str) -> str:
    home = str(Path.home())
    return text.replace(home, "~") if home and home != "/" else text


def display_path(path: str | Path, root: Path) -> str:
    """Repository-relative POSIX path, or ``<outside repository>/<name>`` (never an absolute path)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"<outside repository>/{p.name}"


def sha256_file(path: str | Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def config_sha256(config: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON form of a configuration mapping (key order does not matter)."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise ProvenanceError(f"git {' '.join(args)} failed: {out.stderr.strip() or out.returncode}")
    return out.stdout.strip()


# ------------------------------------------------------------------------------------------------ parts
def git_info(root: Path) -> dict[str, Any]:
    """Commit, branch, describe and dirty state of the repository containing ``root``."""
    try:
        top = Path(_git(root, "rev-parse", "--show-toplevel"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProvenanceError(f"git is not available: {exc}") from exc
    status = _git(top, "status", "--porcelain")
    changed = [line[3:] for line in status.splitlines() if line and not line.startswith("??")]
    untracked = sum(line.startswith("??") for line in status.splitlines())
    return {"commit": _git(top, "rev-parse", "HEAD"),
            "branch": _git(top, "rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _git(top, "describe", "--tags", "--always", "--dirty", "--long"),
            "dirty": bool(changed), "changed_tracked_paths": changed[:MAX_DIRTY_PATHS],
            "changed_tracked_count": len(changed), "untracked_count": untracked}


def environment_info(packages: Iterable[str] = PACKAGES) -> dict[str, Any]:
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
            "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                         "description": platform.platform()},
            "packages": versions}


def torch_runtime() -> dict[str, Any] | None:
    """PyTorch runtime settings, read only if the caller already imported PyTorch (never imported here)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    return {"num_threads": int(torch.get_num_threads()),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())}


def file_records(files: Iterable[str | Path], root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in files:
        p = Path(f)
        if not p.is_file():
            raise ProvenanceError(f"cannot hash {display_path(p, root)}: not an existing regular file")
        digest, size = sha256_file(p)
        out[display_path(p, root)] = {"sha256": digest, "bytes": size}
    return out


# ------------------------------------------------------------------------------------------------ record
def collect(files: Iterable[str | Path] = (), config: Mapping[str, Any] | None = None, *,
            root: str | Path | None = None, strict: bool = True,
            extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Collect a provenance record. Raises ``ProvenanceError`` in strict mode if any part is missing."""
    root = Path(root) if root is not None else _DEFAULT_ROOT
    record: dict[str, Any] = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    errors: list[str] = []
    try:
        record["git"] = git_info(root)
    except ProvenanceError as exc:
        errors.append(str(exc))
        record["git"] = None
    record.update(environment_info())
    record["torch_runtime"] = torch_runtime()
    try:
        record["files"] = file_records(files, root)
    except ProvenanceError as exc:
        errors.append(str(exc))
        record["files"] = None
    if config is not None:
        try:
            record["config"] = {"sha256": config_sha256(config)}
        except (TypeError, ValueError) as exc:
            errors.append(f"configuration could not be hashed: {exc}")
            record["config"] = None
    if extra:
        record["extra"] = json.loads(mask_home(json.dumps(dict(extra), default=str)))
    if errors:
        if strict:
            raise ProvenanceError("incomplete provenance: " + "; ".join(mask_home(e) for e in errors))
        record["errors"] = [mask_home(e) for e in errors]
    return record


def write_json(record: Mapping[str, Any], path: str | Path) -> Path:
    """Write ``record`` atomically (temporary file in the same directory, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.provenance", description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", action="append", default=[], help="file to hash (repeatable)")
    ap.add_argument("--config", help="YAML or JSON configuration whose canonical content is hashed")
    ap.add_argument("--out", help="write the record here instead of printing it")
    ap.add_argument("--allow-incomplete", action="store_true", help="record failures under 'errors' instead of failing")
    args = ap.parse_args(argv)
    config = None
    files = list(args.file)
    if args.config:
        import yaml

        config = yaml.safe_load(Path(args.config).read_text())
        files.append(args.config)
    try:
        record = collect(files, config, strict=not args.allow_incomplete)
    except ProvenanceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        write_json(record, args.out)
    else:
        print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
