#!/usr/bin/env python
"""Assemble the deployable static Hugging Face Space into showcase/static_space/ (standard library only).

    python3 showcase/export_population.py     # frozen research tables  -> showcase/data/population.json
    python3 showcase/build_static_space.py    # static_src/ + data/     -> showcase/static_space/

Sources:

* ``showcase/static_src/``: the front end (index.html, css/, js/, fonts/) and the Space's README.md (YAML header:
  ``sdk: static``) and LICENSE (MIT, code only);
* ``showcase/data/``: the cached patient trajectories exported by ``export_demo_data.py`` (manifest.json, one shard
  per policy x ANC model x noise level, per-policy provenance.json, patients.json) and ``population.json``.

The build copies files byte for byte, then checks that every shard named by the manifest exists with its recorded
SHA-256, that every policy's provenance is present, that the page's assets exist, and that nothing private or
unneeded is shipped (no checkpoints, caches, local absolute paths, e-mail addresses or tokens). It writes
``build_manifest.json`` with the SHA-256 of every deployed file. The browser never simulates anything: it replays
these files.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SHOWCASE = Path(__file__).resolve().parent
ROOT = SHOWCASE.parent
SRC = SHOWCASE / "static_src"
DATA = SHOWCASE / "data"
OUT = SHOWCASE / "static_space"
SRC_FILES = ("index.html", "README.md", "LICENSE")
SRC_DIRS = ("css", "js", "fonts")
ALLOWED_SUFFIX = {".html", ".css", ".js", ".woff2", ".txt", ".md", ".json", ".gz", ""}
FORBIDDEN = [re.compile(p) for p in (r"/Users/", r"/home/", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(edu|com|org)\b",
                                       r"\bhf_[A-Za-z0-9]{20,}", r"ghp_[A-Za-z0-9]{20,}", r"BEGIN (RSA|OPENSSH) PRIVATE")]
EMDASH = "—"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def fail(msg: str) -> None:
    raise SystemExit(f"build failed: {msg}")


def main() -> None:
    man_p, pop_p = DATA / "manifest.json", DATA / "population.json"
    if not man_p.exists() or not pop_p.exists():
        fail("run export_demo_data.py and export_population.py first")
    man = json.loads(man_p.read_text())
    if man.get("schema_version") != 2:
        fail("unexpected manifest schema")
    if "blx" not in man["policies"]:
        fail("the manifest has no Bayesian LexTD3 trajectories")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in SRC_FILES:
        shutil.copy2(SRC / f, OUT / f)
    for d in SRC_DIRS:
        shutil.copytree(SRC / d, OUT / d, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    (OUT / "data").mkdir()
    for f in ("manifest.json", "population.json", "patients.json"):
        shutil.copy2(DATA / f, OUT / "data" / f)
    n_ep = 0
    for pid, pol in man["policies"].items():
        prov = DATA / "episodes" / pid / "provenance.json"
        if not prov.exists():
            fail(f"{pid}: provenance missing")
        (OUT / "data" / "episodes" / pid).mkdir(parents=True)
        shutil.copy2(prov, OUT / "data" / "episodes" / pid / "provenance.json")
        for sh in pol["shards"].values():
            src = DATA / sh["file"]
            if not src.exists() or sha256(src) != sh["sha256"]:
                fail(f"{sh['file']}: missing or checksum mismatch")
            shutil.copy2(src, OUT / "data" / sh["file"])
            n_ep += sh["episodes"]
    if n_ep != man["totals"]["episodes"]:
        fail("episode total differs from the manifest")
    # page assets referenced by index.html must exist
    html = (OUT / "index.html").read_text()
    for ref in re.findall(r'(?:href|src)="([^"#:]+)"', html):
        if not (OUT / ref).exists():
            fail(f"index.html references a missing file: {ref}")
    # public-artifact checks
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(OUT)
        if p.suffix not in ALLOWED_SUFFIX or p.name.startswith(".") or "__pycache__" in rel.parts:
            fail(f"unexpected file in the deployment: {rel}")
        if p.suffix in (".html", ".css", ".js", ".json", ".md", ".txt"):
            text = p.read_text(errors="replace")
            for rx in FORBIDDEN:
                if rx.search(text):
                    fail(f"{rel}: contains a private or forbidden pattern ({rx.pattern})")
            if p.suffix in (".html", ".js") and EMDASH in text:
                fail(f"{rel}: user-facing text contains an em dash")
    total = sum(p.stat().st_size for p in files)
    bm = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_head": git("rev-parse", "HEAD"),
          "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
          "data_manifest_sha256": sha256(OUT / "data" / "manifest.json"),
          "population_sha256": sha256(OUT / "data" / "population.json"),
          "policies": sorted(man["policies"]), "episodes": n_ep, "bytes": total,
          "files": {str(p.relative_to(OUT)): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}}
    (OUT / "build_manifest.json").write_text(json.dumps(bm, indent=1))
    print(f"built {OUT.relative_to(ROOT)}: {len(files) + 1} files, {total / 1e6:.2f} MB, {len(man['policies'])} policies, "
          f"{n_ep} episodes")


if __name__ == "__main__":
    sys.exit(main())
