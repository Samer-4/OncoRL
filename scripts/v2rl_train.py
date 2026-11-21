#!/usr/bin/env python
"""Train TD3 or MATD3 on the OncoRL v2 dosing environment (research only; not a clinical tool).

    python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0
    python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0 \
        --set agent.type=matd3 --set agent.combiner=hard_min --set noise.level=medium
    python scripts/v2rl_train.py ... --resume          # continue from <run_dir>/last.pt

The run directory is <output_dir>/<run name>/seed_<seed>. The run name defaults to
<agent>[-<combiner>][-exec][-hist]_<noise>_k<kappa> (matd3_seq: matd3_seq-adj<R>_<noise>_k<kappa>).
Set OMP_NUM_THREADS=1 when running several trainings in parallel.

Provenance (added 2026-11-20). Each run directory also receives run_metadata.json (schema oncorl.run-metadata/1).
It records the git commit and dirty state, environment and package versions, the SHA-256 of the configuration file
and of the training source files, the effective configuration hash, the command, and the SHA-256 of every output
file. It is collected before training starts and is purely additive: it uses no random numbers and does not change
any other output. If it cannot be collected completely, no training starts. --no-provenance trains without it,
exactly as before.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from oncorl.provenance import ProvenanceError, collect, display_path, sha256_file, torch_runtime, write_json
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.train import train

ROOT = Path(__file__).resolve().parents[1]
RUN_METADATA = "run_metadata.json"
RUN_METADATA_SCHEMA = "oncorl.run-metadata/1"
OUTPUT_FILES = ("config.yaml", "best.pt", "last.pt", "last_buffer.npz", "last_buffer_raw.npz", "trainer_state.json",
                "episodes.csv", "updates.csv", "selection.csv", "train_summary.json")


def provenance_files() -> list[Path]:
    """Source files whose hashes identify the training code: this script, seeding, and the v2rl, pmx and agents
    packages."""
    files = [Path(__file__).resolve(), ROOT / "src" / "oncorl" / "seeding.py"]
    for pkg in ("v2rl", "pmx", "agents"):
        files += sorted((ROOT / "src" / "oncorl" / pkg).glob("*.py"))
    return files


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_run_metadata(run_dir: Path, session: dict, resume: bool) -> Path:
    """Add this invocation's session, including the SHA-256 of every output file, to run_metadata.json. A resumed run
    appends to the existing record; a fresh run (whose outputs train() has just rewritten) starts a new record."""
    path = run_dir / RUN_METADATA
    doc = {"schema": RUN_METADATA_SCHEMA, "sessions": []}
    if resume and path.exists():
        doc = json.loads(path.read_text())
        if doc.get("schema") != RUN_METADATA_SCHEMA:
            raise ProvenanceError(f"{path.name} has an unknown schema {doc.get('schema')!r}; refusing to append")
    outputs = {}
    for name in OUTPUT_FILES:
        if (run_dir / name).is_file():
            digest, size = sha256_file(run_dir / name)
            outputs[name] = {"sha256": digest, "bytes": size}
    session.update(finished_utc=_now(), torch_runtime_after=torch_runtime(), outputs=outputs)
    doc["sessions"].append(session)
    return write_json(doc, path)


def run_name(exp) -> str:
    a = exp.agent.type + (f"-{exp.agent.combiner}" if exp.agent.type == "matd3" else "")
    if exp.agent.type == "matd3_seq":
        a += f"-adj{exp.agent.seq_adjust_mg:g}"
    if exp.agent.type == "matd3_seq_bounded":
        a = f"matd3_seqb-adj{exp.agent.seq_adjust_mg:g}"
    if exp.agent.type == "matd3" and exp.agent.critic_input == "executed":
        a += "-exec"
    if exp.agent.n_step != 1:
        a += f"-n{exp.agent.n_step}"
    if exp.agent.observation != "base":
        a += "-hist" if exp.agent.observation == "history_v1" else f"-{exp.agent.observation}"
    k = f"k{exp.reward.kappa_days:g}" if exp.reward.mode == "lagrangian" else f"lam{exp.reward.lam:g}"
    return f"{a}_{exp.noise.level}_{k}"


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: every seed in the config, sequentially")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-provenance", action="store_true",
                    help="do not write run_metadata.json (otherwise provenance is required, and no training starts "
                         "if it cannot be collected)")
    args = ap.parse_args()
    exp = load_experiment(args.config, parse_sets(args.set))
    name = args.run_name or run_name(exp)
    seeds = [args.seed] if args.seed is not None else exp.seeds
    prov = None
    if not args.no_provenance:  # collected before any training; uses no random numbers
        try:
            prov = collect([args.config, *provenance_files()], exp.to_dict(), root=ROOT,
                           extra={"command": " ".join(sys.argv), "overrides": args.set, "run_name": name})
        except ProvenanceError as exc:
            raise SystemExit(f"error: {exc}\nNo training was started. Fix the problem above, or rerun with "
                             "--no-provenance to train without run_metadata.json.") from exc
    for s in seeds:
        run_dir = Path(exp.output_dir) / name / f"seed_{s}"
        print(f"training {name} seed {s} -> {run_dir}", flush=True)
        started = _now()
        res = train(exp, s, run_dir, resume=args.resume, log=lambda m: print(m, flush=True))
        (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps(res, default=str), flush=True)
        if prov is not None:
            session = {"seed": s, "resume": bool(args.resume), "started_utc": started,
                       "run_dir": display_path(run_dir, ROOT), "provenance": prov}
            try:
                path = write_run_metadata(run_dir, session, args.resume)
            except (ProvenanceError, OSError, ValueError) as exc:
                raise SystemExit(f"error: seed {s} finished and its outputs are in {run_dir}, but {RUN_METADATA} "
                                 f"could not be written: {exc}") from exc
            print(f"provenance -> {path}", flush=True)


if __name__ == "__main__":
    main()
