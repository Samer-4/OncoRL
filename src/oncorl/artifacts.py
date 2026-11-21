"""Research-artifact manifest, verification and bundle fetching (registry schema ``oncorl.artifact-bundles/1``).

Trained checkpoints, replay buffers and per-episode tables are gitignored. ``ARTIFACTS.sha256`` is the authoritative
list of them, one ``<sha256>  <relative path>`` line per file. This module provides three commands:

* **status:** classifies every listed artifact as *matching*, *missing*, *corrupted* (present but with a different
  SHA-256), or *unsafe* (a symbolic link, under a symlinked directory, or not a regular file).
* **verify:** the same check. It fails (exit 1) on any corrupted or unsafe artifact, and with ``--require-all`` also on
  missing ones.
* **fetch:** installs one bundle listed in ``artifacts/bundles.json`` from a **local** archive file.

**Remote hosting is not implemented.** The registry lists no bundles and no download URLs yet, and ``fetch`` never
accesses the network.

Fetch safety, in order:

1. The archive's SHA-256 and size must match the registry entry. This catches partial downloads and corruption.
2. Every destination is checked first: no symlinked path component, and no existing file with different content. An
   existing identical file is reported as already present. A conflict aborts the fetch before anything is extracted.
3. Every archive member must be a regular file with a relative, normalised path. It must be listed in the registry
   entry and in ``ARTIFACTS.sha256``, and must not be duplicated. Symlinks, hard links, devices and traversal paths are
   rejected. All expected members must be present.
4. Every member is extracted to a staging directory inside the destination root. Its SHA-256 must match
   ``ARTIFACTS.sha256``.
5. Only then are files placed, by hard-linking verified staged files. That is atomic and never overwrites. The staging
   directory is always removed.

Command line::

    python -m oncorl.artifacts status [--json] [--show missing|corrupted|unsafe|matching]
    python -m oncorl.artifacts verify [--require-all]
    python -m oncorl.artifacts fetch --bundle NAME --source PATH [--registry FILE] [--dry-run]
"""

from __future__ import annotations

import argparse
import errno
import functools
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

REGISTRY_SCHEMA = "oncorl.artifact-bundles/1"
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "ARTIFACTS.sha256"
REGISTRY_PATH = Path("artifacts") / "bundles.json"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_BUNDLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_REGISTRY_KEYS = {"schema", "manifest", "hosting", "bundles"}
_BUNDLE_KEYS = {"name", "version", "description", "format", "sha256", "bytes", "url", "members"}


class ArtifactError(Exception):
    """Base class for artifact errors."""


class ArtifactPathError(ArtifactError):
    """A path is not a safe, normalised, relative path inside the destination root."""


class ManifestError(ArtifactError):
    """ARTIFACTS.sha256 is malformed."""


class RegistryError(ArtifactError):
    """artifacts/bundles.json is malformed."""


class BundleError(ArtifactError):
    """A bundle could not be installed safely; nothing unsafe was written."""


# ------------------------------------------------------------------------------------------------ paths and hashes
def validate_relpath(path: str) -> str:
    """Return ``path`` if it is a non-empty, normalised, relative POSIX path without traversal; raise otherwise."""
    if not isinstance(path, str) or not path:
        raise ArtifactPathError("empty path")
    if "\x00" in path or "\\" in path:
        raise ArtifactPathError(f"{path!r}: NUL or backslash in path")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise ArtifactPathError(f"{path!r}: absolute path")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ArtifactPathError(f"{path!r}: empty, '.' or '..' path component")
    return path


def resolve_destination(root: Path, rel: str) -> Path:
    """Destination of ``rel`` under ``root``. Rejects symlinked components and non-directory parents."""
    rel = validate_relpath(rel)
    root = Path(root).resolve()
    parts = rel.split("/")
    cur = root
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ArtifactPathError(f"{rel}: path component {cur.relative_to(root).as_posix()!r} is a symbolic link")
        if cur.exists() and not cur.is_dir():
            raise ArtifactPathError(f"{rel}: path component {cur.relative_to(root).as_posix()!r} is not a directory")
    dest = cur / parts[-1]
    if dest.is_symlink():
        raise ArtifactPathError(f"{rel} is a symbolic link")
    return dest


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ manifest
def parse_manifest(path: str | Path) -> dict[str, str]:
    """Parse ``<sha256>  <relative path>`` lines. Rejects malformed lines, unsafe paths and duplicates."""
    out: dict[str, str] = {}
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    for n, line in enumerate(text.splitlines(), 1):
        m = _LINE.match(line)
        if not m:
            raise ManifestError(f"{Path(path).name}:{n}: expected '<64 lowercase hex>  <path>', got {line[:80]!r}")
        digest, rel = m.groups()
        try:
            validate_relpath(rel)
        except ArtifactPathError as exc:
            raise ManifestError(f"{Path(path).name}:{n}: {exc}") from exc
        if rel in out:
            raise ManifestError(f"{Path(path).name}:{n}: duplicate path {rel!r}")
        out[rel] = digest
    if not out:
        raise ManifestError(f"{Path(path).name} lists no artifacts")
    return out


@dataclass
class ArtifactStatus:
    matching: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    corrupted: list[str] = field(default_factory=list)
    unsafe: list[tuple[str, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.matching) + len(self.missing) + len(self.corrupted) + len(self.unsafe)

    def summary(self) -> str:
        return (f"{self.total} listed: {len(self.matching)} matching, {len(self.missing)} missing, "
                f"{len(self.corrupted)} corrupted, {len(self.unsafe)} unsafe")


def status(root: str | Path = DEFAULT_ROOT, manifest_path: str | Path | None = None) -> ArtifactStatus:
    root = Path(root)
    manifest = parse_manifest(manifest_path or root / MANIFEST_NAME)
    st = ArtifactStatus()
    for rel, digest in sorted(manifest.items()):
        try:
            dest = resolve_destination(root, rel)
        except ArtifactPathError as exc:
            st.unsafe.append((rel, str(exc)))
            continue
        if not dest.exists():
            st.missing.append(rel)
        elif not dest.is_file():
            st.unsafe.append((rel, "not a regular file"))
        elif sha256_file(dest) == digest:
            st.matching.append(rel)
        else:
            st.corrupted.append(rel)
    return st


# ------------------------------------------------------------------------------------------------ registry
def load_registry(path: str | Path) -> dict:
    """Load and validate artifacts/bundles.json (schema oncorl.artifact-bundles/1)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise RegistryError(f"cannot read registry {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != REGISTRY_SCHEMA:
        raise RegistryError(f"registry schema must be {REGISTRY_SCHEMA!r}")
    if set(data) - _REGISTRY_KEYS:
        raise RegistryError(f"unknown registry keys: {sorted(set(data) - _REGISTRY_KEYS)}")
    if not isinstance(data.get("manifest"), str) or not isinstance(data.get("bundles"), list):
        raise RegistryError("registry needs a 'manifest' string and a 'bundles' list")
    names = set()
    for b in data["bundles"]:
        if not isinstance(b, dict) or set(b) - _BUNDLE_KEYS or not {"name", "version", "format", "sha256", "bytes",
                                                                       "url", "members"} <= set(b):
            raise RegistryError(f"malformed bundle entry: {b!r}"[:200])
        if not isinstance(b["name"], str) or not _BUNDLE_NAME.match(b["name"]) or b["name"] in names:
            raise RegistryError(f"invalid or duplicate bundle name {b.get('name')!r}")
        names.add(b["name"])
        if not isinstance(b["version"], str) or not b["version"]:
            raise RegistryError(f"bundle {b['name']}: version must be a non-empty string")
        if b["format"] != "tar.gz":
            raise RegistryError(f"bundle {b['name']}: unsupported format {b['format']!r} (only 'tar.gz')")
        if not isinstance(b["sha256"], str) or not _HEX64.match(b["sha256"]):
            raise RegistryError(f"bundle {b['name']}: sha256 must be 64 lowercase hex characters")
        if not isinstance(b["bytes"], int) or isinstance(b["bytes"], bool) or b["bytes"] <= 0:
            raise RegistryError(f"bundle {b['name']}: bytes must be a positive integer")
        if b["url"] is not None and not isinstance(b["url"], str):
            raise RegistryError(f"bundle {b['name']}: url must be a string or null")
        members = b["members"]
        if not isinstance(members, list) or not members:
            raise RegistryError(f"bundle {b['name']}: members must be a non-empty list")
        for m in members:
            try:
                validate_relpath(m)
            except ArtifactPathError as exc:
                raise RegistryError(f"bundle {b['name']}: {exc}") from exc
        if len({m.casefold() for m in members}) != len(members):  # also catches case-insensitive collisions
            raise RegistryError(f"bundle {b['name']}: duplicate members")
    return data


# ------------------------------------------------------------------------------------------------ fetch
@dataclass
class FetchReport:
    bundle: str
    new: list[str] = field(default_factory=list)  # verified members whose destination did not exist
    placed: list[str] = field(default_factory=list)  # members actually placed (empty in a dry run)
    already_present: list[str] = field(default_factory=list)  # destination already held identical content
    dry_run: bool = False


def _make_parents(root: Path, dest: Path) -> None:
    root = root.resolve()
    cur = root
    for part in dest.relative_to(root).parts[:-1]:
        cur = cur / part
        if not cur.exists():
            cur.mkdir()
        if cur.is_symlink() or not cur.is_dir():
            raise BundleError(f"destination directory {cur.relative_to(root).as_posix()!r} is not a plain directory")


def _place(staged: Path, dest: Path) -> bool:
    """Place ``staged`` at ``dest`` without ever overwriting. Returns False if ``dest`` already exists."""
    try:
        os.link(staged, dest)
        return True
    except FileExistsError:
        return False
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EMLINK):
            raise
    try:  # filesystems without hard links: exclusive create, so an existing file is still never replaced
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "wb") as out, open(staged, "rb") as src:
            shutil.copyfileobj(src, out)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        os.unlink(dest)
        raise
    return True


def fetch(bundle: str, source: str | Path | None, root: str | Path = DEFAULT_ROOT,
          registry_path: str | Path | None = None, manifest_path: str | Path | None = None,
          dry_run: bool = False) -> FetchReport:
    """Install bundle ``bundle`` from the local archive ``source`` into ``root`` (see module docstring)."""
    root = Path(root).resolve()
    manifest = parse_manifest(manifest_path or root / MANIFEST_NAME)
    registry = load_registry(registry_path or root / REGISTRY_PATH)
    entry = next((b for b in registry["bundles"] if b["name"] == bundle), None)
    if entry is None:
        raise BundleError(f"unknown bundle {bundle!r}; the registry lists {[b['name'] for b in registry['bundles']]}")
    unlisted = [m for m in entry["members"] if m not in manifest]
    if unlisted:
        raise BundleError(f"bundle {bundle}: members not listed in {MANIFEST_NAME}: {unlisted[:5]}")
    if source is None:
        where = f" (registered URL: {entry['url']})" if entry["url"] else ""
        raise BundleError(f"remote download is not implemented{where}; pass --source with a local copy of the bundle")
    if "://" in str(source):
        raise BundleError("remote URLs are not supported (no network access); pass a local file path")
    src = Path(source)
    if not src.is_file():
        raise BundleError(f"bundle source {src.name!r} is not an existing regular file")
    if src.stat().st_size != entry["bytes"] or sha256_file(src) != entry["sha256"]:
        raise BundleError(f"bundle {bundle}: archive SHA-256 or size does not match the registry "
                          "(corrupted or incomplete download); nothing was extracted")

    report = FetchReport(bundle, dry_run=dry_run)
    todo, conflicts = [], []
    for rel in entry["members"]:
        try:
            dest = resolve_destination(root, rel)
        except ArtifactPathError as exc:
            raise BundleError(f"unsafe destination: {exc}") from exc
        if not dest.exists():
            todo.append(rel)
        elif not dest.is_file():
            conflicts.append(rel)
        elif sha256_file(dest) == manifest[rel]:
            report.already_present.append(rel)
        else:
            conflicts.append(rel)
    if conflicts:
        raise BundleError(f"refusing to overwrite {len(conflicts)} existing path(s) whose content differs: "
                          f"{conflicts[:5]}; nothing was extracted")

    expected, seen, staged = set(entry["members"]), set(), {}
    staging = Path(tempfile.mkdtemp(prefix=".artifact-staging-", dir=root))
    try:
        try:
            with tarfile.open(src, mode="r:gz") as tf:
                for i, member in enumerate(tf):
                    name = member.name
                    try:
                        validate_relpath(name)
                    except ArtifactPathError as exc:
                        raise BundleError(f"unsafe archive member: {exc}") from exc
                    if not member.isreg():
                        raise BundleError(f"archive member {name!r} is not a regular file (type {member.type!r})")
                    if name in seen:
                        raise BundleError(f"duplicate archive member {name!r}")
                    if name not in expected:
                        raise BundleError(f"unexpected archive member {name!r}")
                    seen.add(name)
                    tmp, h, size = staging / f"{i:06d}", hashlib.sha256(), 0
                    read = functools.partial(tf.extractfile(member).read, 1 << 20)
                    with open(tmp, "xb") as out:
                        for chunk in iter(read, b""):
                            out.write(chunk)
                            h.update(chunk)
                            size += len(chunk)
                    if size != member.size or h.hexdigest() != manifest[name]:
                        raise BundleError(f"archive member {name!r} does not match its SHA-256 in {MANIFEST_NAME}")
                    staged[name] = tmp
        except (tarfile.TarError, EOFError, zlib.error) as exc:
            raise BundleError(f"bundle {bundle}: unreadable archive ({exc}); nothing was placed") from exc
        missing = sorted(expected - seen)
        if missing:
            raise BundleError(f"bundle {bundle}: archive lacks {len(missing)} expected member(s): {missing[:5]}")
        report.new = list(todo)
        if not dry_run:
            for rel in todo:
                try:  # re-checked at placement time
                    dest = resolve_destination(root, rel)
                except ArtifactPathError as exc:
                    raise BundleError(f"unsafe destination: {exc} (placed so far: {report.placed})") from exc
                _make_parents(root, dest)
                if _place(staged[rel], dest):
                    report.placed.append(rel)
                elif sha256_file(dest) == manifest[rel]:
                    report.already_present.append(rel)
                else:
                    raise BundleError(f"{rel} appeared during the fetch with different content; it was not "
                                      f"overwritten (placed so far: {report.placed})")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return report


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.artifacts", description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="repository root (default: this checkout)")
    ap.add_argument("--manifest", help=f"manifest file (default: <root>/{MANIFEST_NAME})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="classify every listed artifact")
    s.add_argument("--json", action="store_true")
    s.add_argument("--show", choices=("missing", "corrupted", "unsafe", "matching"), action="append", default=[])
    v = sub.add_parser("verify", help="fail on corrupted or unsafe artifacts")
    v.add_argument("--require-all", action="store_true", help="also fail if any artifact is missing")
    f = sub.add_parser("fetch", help="install a bundle from a local archive (remote hosting is not implemented)")
    f.add_argument("--bundle", required=True)
    f.add_argument("--source", help="path to a local copy of the bundle archive")
    f.add_argument("--registry", help=f"bundle registry (default: <root>/{REGISTRY_PATH.as_posix()})")
    f.add_argument("--dry-run", action="store_true", help="verify everything but place nothing")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        if args.cmd in ("status", "verify"):
            st = status(root, args.manifest)
            if args.cmd == "status" and args.json:
                print(json.dumps(asdict(st), indent=2))
                return 0
            print(f"{MANIFEST_NAME}: {st.summary()}")
            shown = args.show if args.cmd == "status" else ["corrupted", "unsafe"]
            for kind in shown:
                for item in getattr(st, kind):
                    print(f"  {kind}: {item if isinstance(item, str) else ' - '.join(item)}")
            if args.cmd == "verify":
                bad = bool(st.corrupted or st.unsafe or (args.require_all and st.missing))
                print("verify: FAILED" if bad else "verify: OK")
                return 1 if bad else 0
            return 0
        rep = fetch(args.bundle, args.source, root, args.registry, args.manifest, dry_run=args.dry_run)
        if rep.dry_run:
            print(f"bundle {rep.bundle}: verified; dry run would place {len(rep.new)} file(s); "
                  f"{len(rep.already_present)} already present")
        else:
            print(f"bundle {rep.bundle}: verified and placed {len(rep.placed)} file(s); "
                  f"{len(rep.already_present)} already present")
        return 0
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ManifestError, RegistryError, ArtifactPathError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
