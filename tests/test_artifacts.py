"""Artifact tooling (src/oncorl/artifacts.py): manifest parsing, status/verify, and safe local bundle fetching.

Every fetch test runs in a temporary repository root with a synthetic manifest, registry and tar.gz bundles. Nothing
here touches the real artifacts or the network.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from oncorl import artifacts as A

ROOT = Path(__file__).resolve().parents[1]
CONTENT = {"results/run/a.pt": b"alpha checkpoint", "results/run/b.csv": b"episode,return\n0,1.5\n"}
OTHER = {"results/other.npz": b"not in the bundle"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_manifest(root: Path, entries: dict[str, bytes]) -> Path:
    path = root / A.MANIFEST_NAME
    path.write_text("".join(f"{sha(v)}  {k}\n" for k, v in sorted(entries.items())))
    return path


def make_tar(path: Path, entries: list) -> Path:
    """entries: (name, bytes) for regular files, or a ready tarfile.TarInfo for special members."""
    with tarfile.open(path, "w:gz") as tf:
        for e in entries:
            if isinstance(e, tarfile.TarInfo):
                tf.addfile(e)
            else:
                name, data = e
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return path


def register(root: Path, archive: Path, members, name: str = "demo") -> Path:
    data = archive.read_bytes()
    reg = {"schema": A.REGISTRY_SCHEMA, "manifest": A.MANIFEST_NAME, "hosting": "local test bundles only",
           "bundles": [{"name": name, "version": "1", "format": "tar.gz", "sha256": sha(data), "bytes": len(data),
                        "url": None, "members": list(members)}]}
    path = root / "artifacts" / "bundles.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(reg))
    return path


@pytest.fixture
def repo(tmp_path):
    """A repository root (tmp/repo) with a manifest of CONTENT + OTHER, none present; tmp/outside is a sentinel."""
    root = tmp_path / "repo"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    write_manifest(root, {**CONTENT, **OTHER})
    return root


@pytest.fixture
def bundle(repo, tmp_path):
    archive = make_tar(tmp_path / "demo.tar.gz", list(CONTENT.items()))
    register(repo, archive, CONTENT)
    return archive


def tree(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*")}


def assert_nothing_placed(root: Path) -> None:
    assert tree(root) == {A.MANIFEST_NAME, "artifacts", "artifacts/bundles.json"}  # no files, no staging residue


# ------------------------------------------------------------------------------------------------ paths and manifest
@pytest.mark.parametrize("bad", ["", "/abs/x.pt", "../x.pt", "a/../b.pt", "a//b.pt", "./a.pt", "a/.", "a/b/",
                                 "a\\b.pt", "C:x.pt", "a\x00b"])
def test_validate_relpath_rejects_unsafe_paths(bad):
    with pytest.raises(A.ArtifactPathError):
        A.validate_relpath(bad)


def test_validate_relpath_accepts_normal_paths():
    assert A.validate_relpath("results/v2rl/run name/seed_0/best.pt") == "results/v2rl/run name/seed_0/best.pt"


@pytest.mark.parametrize("text, match", [
    ("", "lists no artifacts"),
    (f"{'A' * 64}  results/x.pt\n", "expected"),  # uppercase hex
    (f"{'a' * 64} results/x.pt\n", "expected"),  # one space
    (f"{'a' * 63}  results/x.pt\n", "expected"),
    (f"{'a' * 64}  \n", "expected"),
    (f"{'a' * 64}  results/x.pt\n\n", ":2: expected"),  # blank line
    (f"{'a' * 64}  /etc/passwd\n", ":1: .*absolute"),
    (f"{'a' * 64}  results/../../x.pt\n", ":1: .*'\\.\\.'"),
    (f"{'a' * 64}  results/x.pt\n{'b' * 64}  results/x.pt\n", ":2: duplicate"),
])
def test_malformed_manifests_are_rejected(tmp_path, text, match):
    path = tmp_path / A.MANIFEST_NAME
    path.write_text(text)
    with pytest.raises(A.ManifestError, match=match):
        A.parse_manifest(path)


def test_repository_manifest_parses():
    manifest = A.parse_manifest(ROOT / A.MANIFEST_NAME)
    assert len(manifest) == 937 and all(len(d) == 64 for d in manifest.values())


# ------------------------------------------------------------------------------------------------ status / verify
def test_status_reports_missing_matching_corrupted_and_unsafe_distinctly(tmp_path):
    root = tmp_path / "repo"
    files = {"r/match.pt": b"ok", "r/missing.pt": b"gone", "r/corrupt.pt": b"original", "r/link.pt": b"x",
             "s/under_link.pt": b"y", "r/dir.pt": b"z"}
    root.mkdir()
    write_manifest(root, files)
    (root / "r").mkdir()
    (root / "r/match.pt").write_bytes(b"ok")
    (root / "r/corrupt.pt").write_bytes(b"tampered")
    (tmp_path / "x.pt").write_bytes(b"x")
    (root / "r/link.pt").symlink_to(tmp_path / "x.pt")  # same content, but a symlink is never accepted
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/under_link.pt").write_bytes(b"y")
    (root / "s").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (root / "r/dir.pt").mkdir()
    st = A.status(root)
    assert st.matching == ["r/match.pt"] and st.missing == ["r/missing.pt"] and st.corrupted == ["r/corrupt.pt"]
    assert {rel for rel, _ in st.unsafe} == {"r/link.pt", "s/under_link.pt", "r/dir.pt"}
    assert st.total == len(files)


def test_verify_and_status_command_line(repo, capsys):
    assert A.main(["--root", str(repo), "verify"]) == 0  # all missing: not an error by default
    assert A.main(["--root", str(repo), "verify", "--require-all"]) == 1
    for rel, data in {**CONTENT, **OTHER}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(data)
    assert A.main(["--root", str(repo), "verify", "--require-all"]) == 0
    (repo / "results/run/a.pt").write_bytes(b"corrupted")
    capsys.readouterr()
    assert A.main(["--root", str(repo), "verify"]) == 1
    out = capsys.readouterr().out
    assert "1 corrupted" in out and "corrupted: results/run/a.pt" in out and "verify: FAILED" in out
    assert A.main(["--root", str(repo), "status", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["corrupted"] == ["results/run/a.pt"] and len(doc["matching"]) == 2
    (repo / A.MANIFEST_NAME).write_text("not a manifest\n")
    assert A.main(["--root", str(repo), "verify"]) == 2
    assert "expected" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ registry
def test_repository_registry_is_valid_and_publishes_nothing():
    reg = A.load_registry(ROOT / "artifacts" / "bundles.json")
    assert reg["schema"] == "oncorl.artifact-bundles/1" and reg["manifest"] == "ARTIFACTS.sha256"
    assert reg["bundles"] == []
    assert "http" not in (ROOT / "artifacts" / "bundles.json").read_text()


GOOD_BUNDLE = {"name": "demo", "version": "1", "format": "tar.gz", "sha256": "a" * 64, "bytes": 10, "url": None,
               "members": ["results/run/a.pt"]}


@pytest.mark.parametrize("change, match", [
    ({"schema": "oncorl.artifact-bundles/2"}, "schema"),
    ({"extra": 1}, "unknown registry keys"),
    ({"bundles": {}}, "bundles"),
    ({"bundles": [{**GOOD_BUNDLE, "sha256": "A" * 64}]}, "sha256"),
    ({"bundles": [{**GOOD_BUNDLE, "bytes": 0}]}, "bytes"),
    ({"bundles": [{**GOOD_BUNDLE, "bytes": True}]}, "bytes"),
    ({"bundles": [{**GOOD_BUNDLE, "format": "zip"}]}, "format"),
    ({"bundles": [{**GOOD_BUNDLE, "url": 5}]}, "url"),
    ({"bundles": [{**GOOD_BUNDLE, "name": "../demo"}]}, "name"),
    ({"bundles": [GOOD_BUNDLE, GOOD_BUNDLE]}, "duplicate bundle name|invalid or duplicate"),
    ({"bundles": [{**GOOD_BUNDLE, "members": []}]}, "members"),
    ({"bundles": [{**GOOD_BUNDLE, "members": ["results/../x.pt"]}]}, "'\\.\\.'"),
    ({"bundles": [{**GOOD_BUNDLE, "members": ["r/A.pt", "r/a.pt"]}]}, "duplicate members"),
    ({"bundles": [{k: v for k, v in GOOD_BUNDLE.items() if k != "url"}]}, "malformed bundle"),
])
def test_malformed_registries_are_rejected(tmp_path, change, match):
    reg = {"schema": A.REGISTRY_SCHEMA, "manifest": A.MANIFEST_NAME, "bundles": [GOOD_BUNDLE], **change}
    path = tmp_path / "bundles.json"
    path.write_text(json.dumps(reg))
    with pytest.raises(A.RegistryError, match=match):
        A.load_registry(path)


def test_unparseable_registry_is_rejected(tmp_path):
    (tmp_path / "bundles.json").write_text("{not json")
    with pytest.raises(A.RegistryError, match="cannot read"):
        A.load_registry(tmp_path / "bundles.json")


# ------------------------------------------------------------------------------------------------ fetch: success
def test_fetch_places_verified_members_and_is_idempotent(repo, bundle):
    rep = A.fetch("demo", bundle, repo)
    assert sorted(rep.placed) == sorted(CONTENT) and rep.already_present == []
    for rel, data in CONTENT.items():
        assert (repo / rel).read_bytes() == data
    assert not any(p.name.startswith(".artifact-staging-") for p in repo.iterdir())
    st = A.status(repo)
    assert sorted(st.matching) == sorted(CONTENT) and st.missing == list(OTHER) and not st.corrupted
    again = A.fetch("demo", bundle, repo)  # identical existing files are reported, not rewritten
    assert again.placed == [] and sorted(again.already_present) == sorted(CONTENT)


def test_fetch_dry_run_verifies_but_places_nothing(repo, bundle):
    rep = A.fetch("demo", bundle, repo, dry_run=True)
    assert rep.placed == [] and sorted(rep.new) == sorted(CONTENT)
    assert_nothing_placed(repo)


def test_fetch_command_line(repo, bundle, capsys):
    assert A.main(["--root", str(repo), "fetch", "--bundle", "demo", "--source", str(bundle), "--dry-run"]) == 0
    assert "dry run would place 2 file(s)" in capsys.readouterr().out
    assert A.main(["--root", str(repo), "fetch", "--bundle", "demo", "--source", str(bundle)]) == 0
    assert "placed 2 file(s)" in capsys.readouterr().out
    assert A.main(["--root", str(repo), "fetch", "--bundle", "demo"]) == 1
    assert "remote download is not implemented" in capsys.readouterr().err
    (repo / "artifacts" / "bundles.json").write_text("[]")
    assert A.main(["--root", str(repo), "fetch", "--bundle", "demo", "--source", str(bundle)]) == 2


# ------------------------------------------------------------------------------------------------ fetch: refusals
def test_fetch_never_uses_the_network(repo, bundle):
    with pytest.raises(A.BundleError, match="remote download is not implemented"):
        A.fetch("demo", None, repo)
    with pytest.raises(A.BundleError, match="remote URLs are not supported"):
        A.fetch("demo", "https://example.org/demo.tar.gz", repo)
    assert_nothing_placed(repo)


def test_unknown_bundle_and_unlisted_members_are_rejected(repo, tmp_path):
    archive = make_tar(tmp_path / "x.tar.gz", [("results/new.pt", b"n")])
    register(repo, archive, ["results/new.pt"])
    with pytest.raises(A.BundleError, match="unknown bundle"):
        A.fetch("nope", archive, repo)
    with pytest.raises(A.BundleError, match="not listed in ARTIFACTS.sha256"):
        A.fetch("demo", archive, repo)
    assert_nothing_placed(repo)


def test_partial_download_is_rejected(repo, bundle):
    partial = bundle.with_name("partial.tar.gz")
    partial.write_bytes(bundle.read_bytes()[: bundle.stat().st_size // 2])
    with pytest.raises(A.BundleError, match="SHA-256 or size does not match"):
        A.fetch("demo", partial, repo)
    assert_nothing_placed(repo)


def test_corrupted_bundle_of_the_right_size_is_rejected(repo, bundle):
    data = bytearray(bundle.read_bytes())
    data[len(data) // 2] ^= 0xFF
    corrupt = bundle.with_name("corrupt.tar.gz")
    corrupt.write_bytes(bytes(data))
    with pytest.raises(A.BundleError, match="SHA-256 or size does not match"):
        A.fetch("demo", corrupt, repo)
    assert_nothing_placed(repo)


def test_truncated_archive_is_rejected_even_if_registered(repo, bundle):
    truncated = bundle.with_name("truncated.tar.gz")
    truncated.write_bytes(bundle.read_bytes()[:-30])
    register(repo, truncated, CONTENT)  # registry matches the broken file, so the archive reader must catch it
    with pytest.raises(A.BundleError, match="unreadable archive"):
        A.fetch("demo", truncated, repo)
    assert_nothing_placed(repo)


def test_member_that_does_not_match_the_manifest_is_rejected(repo, tmp_path):
    archive = make_tar(tmp_path / "bad.tar.gz", [("results/run/a.pt", b"alpha checkpoint"),
                                                 ("results/run/b.csv", b"tampered table")])
    register(repo, archive, CONTENT)
    with pytest.raises(A.BundleError, match="'results/run/b.csv' does not match its SHA-256"):
        A.fetch("demo", archive, repo)
    assert_nothing_placed(repo)  # a.pt verified fine, but nothing is placed unless every member verifies


@pytest.mark.parametrize("evil", ["../evil.txt", "../outside/evil.txt", "/tmp/evil.txt", "results/../../evil.txt",
                                  "./results/run/a.pt", "results//run/a.pt", "results\\..\\evil.txt"])
def test_malicious_member_paths_are_rejected(repo, tmp_path, evil):
    archive = make_tar(tmp_path / "evil.tar.gz", [(evil, b"pwned"), *CONTENT.items()])
    register(repo, archive, CONTENT)
    with pytest.raises(A.BundleError, match="unsafe archive member"):
        A.fetch("demo", archive, repo)
    assert_nothing_placed(repo)
    assert tree(tmp_path / "outside") == set() and not (tmp_path / "evil.txt").exists()


def special(name: str, kind: bytes, linkname: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, linkname
    return info


@pytest.mark.parametrize("member", [
    special("results/run/a.pt", tarfile.SYMTYPE, "../../../outside/target"),
    special("results/run/a.pt", tarfile.LNKTYPE, "results/run/b.csv"),
    special("results/run/a.pt", tarfile.DIRTYPE),
    special("results/run/a.pt", tarfile.FIFOTYPE),
    special("results/run/a.pt", tarfile.CHRTYPE),
])
def test_non_regular_members_are_rejected(repo, tmp_path, member):
    archive = make_tar(tmp_path / "special.tar.gz", [member, ("results/run/b.csv", CONTENT["results/run/b.csv"])])
    register(repo, archive, CONTENT)
    with pytest.raises(A.BundleError, match="not a regular file"):
        A.fetch("demo", archive, repo)
    assert_nothing_placed(repo)


def test_duplicate_members_are_rejected(repo, tmp_path):
    archive = make_tar(tmp_path / "dup.tar.gz", [*CONTENT.items(), ("results/run/a.pt", CONTENT["results/run/a.pt"])])
    register(repo, archive, CONTENT)
    with pytest.raises(A.BundleError, match="duplicate archive member"):
        A.fetch("demo", archive, repo)
    assert_nothing_placed(repo)


def test_unexpected_and_missing_members_are_rejected(repo, tmp_path):
    extra = make_tar(tmp_path / "extra.tar.gz", [*CONTENT.items(), ("results/other.npz", OTHER["results/other.npz"])])
    register(repo, extra, CONTENT)  # other.npz is in the manifest but not in this bundle's member list
    with pytest.raises(A.BundleError, match="unexpected archive member 'results/other.npz'"):
        A.fetch("demo", extra, repo)
    short = make_tar(tmp_path / "short.tar.gz", [("results/run/a.pt", CONTENT["results/run/a.pt"])])
    register(repo, short, CONTENT)
    with pytest.raises(A.BundleError, match="lacks 1 expected member"):
        A.fetch("demo", short, repo)
    assert_nothing_placed(repo)


def test_existing_file_with_different_content_is_never_overwritten(repo, bundle):
    target = repo / "results/run/b.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"my local edits")
    with pytest.raises(A.BundleError, match="refusing to overwrite 1 existing path"):
        A.fetch("demo", bundle, repo)
    assert target.read_bytes() == b"my local edits"
    assert not (repo / "results/run/a.pt").exists()  # the collision aborts before anything is placed
    assert not any(p.name.startswith(".artifact-staging-") for p in repo.iterdir())


def test_symlinked_parent_directory_cannot_redirect_writes(repo, bundle, tmp_path):
    (repo / "results").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(A.BundleError, match="symbolic link"):
        A.fetch("demo", bundle, repo)
    assert tree(tmp_path / "outside") == set()


def test_symlinked_destination_file_is_rejected(repo, bundle, tmp_path):
    (repo / "results/run").mkdir(parents=True)
    victim = tmp_path / "outside" / "victim.txt"
    victim.write_bytes(b"do not touch")
    (repo / "results/run/a.pt").symlink_to(victim)
    with pytest.raises(A.BundleError, match="symbolic link"):
        A.fetch("demo", bundle, repo)
    assert victim.read_bytes() == b"do not touch"


def test_file_appearing_during_fetch_is_not_overwritten(repo, bundle, monkeypatch):
    real_make_parents = A._make_parents

    def racing_make_parents(root, dest):  # another process creates the file between the checks and placement
        real_make_parents(root, dest)
        if dest.name == "a.pt":
            dest.write_bytes(b"concurrent writer")

    monkeypatch.setattr(A, "_make_parents", racing_make_parents)
    with pytest.raises(A.BundleError, match="appeared during the fetch"):
        A.fetch("demo", bundle, repo)
    assert (repo / "results/run/a.pt").read_bytes() == b"concurrent writer"


def test_place_never_replaces_an_existing_file(tmp_path):
    staged, dest = tmp_path / "staged", tmp_path / "dest"
    staged.write_bytes(b"new")
    dest.write_bytes(b"old")
    assert A._place(staged, dest) is False and dest.read_bytes() == b"old"
    os.unlink(dest)
    assert A._place(staged, dest) is True and dest.read_bytes() == b"new"
