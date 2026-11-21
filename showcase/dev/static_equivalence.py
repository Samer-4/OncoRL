#!/usr/bin/env python
"""Check the static build's JavaScript race against the Python reference app (developer tool; not deployed).

    showcase/.venv/bin/python showcase/dev/static_equivalence.py [--static showcase/static_space]

For every case below, the reference app's render() and the static build's race.js (run under Node) must agree:
- banner, patient strip and all three card texts: identical strings;
- all three Plotly figures: same structure, with numbers within 1e-12 relative (only log10 may differ in the last bit).

Cases: every one of the 480 scenarios on days 0, 86 and 189; full playback sequences; and random scrubbing, including
jumps and an unknown previous frame. Also checks that the build's data and reference-app files are the approved bytes.
Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SHOWCASE = Path(__file__).resolve().parents[1]
REF = SHOWCASE / "huggingface_space"
sys.path.insert(0, str(REF))
import app  # noqa: E402

CHUNK = 250


def cases() -> list[dict]:
    pats = [p["id"] for p in app.DATA["patients"]]
    ancs = list(app.ANC_LABEL)
    seeds = [str(s) for s in app.DATA["seeds"]]
    scen = [(p, a, n, s) for p in pats for a in ancs for n in ("clean", "medium") for s in seeds]
    out = []
    for p, a, n, s in scen:  # every scenario on the key days (prev = the previous Normal-speed frame)
        for day, prev in ((0, -1.0), (86, 83.0), (189, 186.0)):
            out.append({"patient": p, "anc": a, "noise": n, "seed": s, "day": day, "prev": prev})
    rng = random.Random(20261116)
    for (p, a, n, s), step in [(x, 3) for x in rng.sample(scen, 24)] + [(x, 1) for x in rng.sample(scen, 6)]:
        prev = -1.0  # full playback from day 0, as the reference app's timer would render it
        for day in range(0, 190, step):
            out.append({"patient": p, "anc": a, "noise": n, "seed": s, "day": day, "prev": prev})
            prev = float(day)
        if prev != 189.0:
            out.append({"patient": p, "anc": a, "noise": n, "seed": s, "day": 189, "prev": prev})
    for _ in range(400):  # scrubbing: jumps, revisits and an unknown previous frame
        p, a, n, s = rng.choice(scen)
        day = rng.randint(0, 189)
        prev = rng.choice([None, -1.0, float(rng.randint(0, 189)), float(max(0, day - rng.randint(1, 20)))])
        out.append({"patient": p, "anc": a, "noise": n, "seed": s, "day": day, "prev": prev})
    return out


def diff(a, b, path="$") -> str | None:
    """First difference between two JSON values (numbers within 1e-12 relative), or None."""
    if isinstance(a, bool) or isinstance(b, bool):
        return None if (isinstance(a, bool) and isinstance(b, bool) and a == b) else f"{path}: {a!r} != {b!r}"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return None if math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) else f"{path}: {a!r} != {b!r}"
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})"[:300]
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys differ {sorted(set(a) ^ set(b))}"
        for k in a:
            d = diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {str(a)[:160]!r} != {str(b)[:160]!r}"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", default=str(SHOWCASE / "static_space"))
    a = ap.parse_args()
    static = Path(a.static)
    bad = []
    for name in ("app.py", "population.py", "assets/style.css", "data/demo_data.json.gz", "data/provenance.json"):
        if sha(static / name) != sha(REF / name):
            bad.append(f"{name} differs from the reference app")
    cs = cases()
    n_checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(0, len(cs), CHUNK):
            chunk = cs[i:i + CHUNK]
            cpath, opath = Path(tmp) / "cases.json", Path(tmp) / "out.jsonl"
            cpath.write_text(json.dumps(chunk))
            subprocess.run(["node", str(SHOWCASE / "dev" / "static_render.js"), str(static), str(cpath), str(opath)],
                           check=True)
            with opath.open() as fh:
                for c, line in zip(chunk, fh):
                    js = json.loads(line)
                    ref = app.render(c["patient"], c["anc"], c["noise"], c["seed"], c["day"], c["prev"])
                    pairs = [("banner", ref[0], js["banner"]), ("patient", ref[1], js["patient"]), ("day", ref[-1], js["day"])]
                    for k, p in enumerate(app.POLICIES):
                        pairs.append((f"card[{p}]", ref[2 + 2 * k], js["cards"][k]))
                        pairs.append((f"figure[{p}]", json.loads(ref[3 + 2 * k].plot), js["figures"][k]))
                    for what, x, y in pairs:
                        d = diff(x, y)
                        if d:
                            bad.append(f"{c}: {what}: {d}")
                    n_checked += 1
    n_scen = len({(c["patient"], c["anc"], c["noise"], c["seed"]) for c in cs})
    print(f"cases checked: {n_checked} ({n_scen} scenarios; {n_checked * 3} cards and {n_checked * 3} figures, "
          f"plus banner and patient strip each)")
    if bad:
        print(f"MISMATCHES: {len(bad)}")
        for b in bad[:12]:
            print("  " + b)
        sys.exit(1)
    print("STATIC EQUIVALENCE PASSED: race.js reproduces the reference app exactly")


if __name__ == "__main__":
    main()
