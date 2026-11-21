"""Command line for the canonical statistics (research only; simulated patients; no clinical claims).

    python -m oncorl.v2rl.stats designs [NAME]
    python -m oncorl.v2rl.stats contrasts --episodes EPISODES.csv (--design NAME | --design-file FILE) --out DIR
        [--source S] [--noise N] [--checkpoint best|last] [--n-boot 2000] [--seed 20261115]
        [--calling-rule historical_both_intervals|direction_consistent] [--allow-missing-arms]
        [--float-format FMT] [--no-provenance]
    python -m oncorl.v2rl.stats paired --episodes EPISODES.csv --out DIR [--n-boot 2000] [--float-format FMT]
        [--no-provenance]

``contrasts`` computes the CURRENT method (polyline frontier, hierarchical bootstrap, seed-level t, both-intervals
rule) for one study design on one source and noise level. It writes contrasts.csv, arms.csv, per_seed.csv and
stats_metadata.json. The design is explicit: a built-in name (``designs`` lists them) or a JSON/YAML file with the
fields of ``StudyDesign``. ``paired`` writes paired_comparisons.csv, the patient-cluster bootstrap of seed-averaged
policy groups, with policy aliases normalised.

Outputs go only to ``--out``. Existing files are never overwritten, and directories inside the repository's
``results/`` tree are refused, so registered research results cannot be replaced. Exit codes: 0 success; 1 output
refused; 2 invalid input, design or provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .calling import CALLING_RULES, DEFAULT_CALLING_RULE
from .cluster import POLICY_ALIASES, AliasConflictError, paired_comparisons
from .design import DEFAULT_SEED, DESIGNS, DesignError, StudyDesign, get_design
from .intervals import bootstrap
from .panel import Panel, PanelError, StatsWarning
from .tables import arm_table, contrast_table, per_seed_table

ROOT = Path(__file__).resolve().parents[4]
SCHEMA = "oncorl.v2rl.stats-run/1"
METHOD = ("CURRENT: polyline matched-toxicity frontier through the tuned titration rules; hierarchical percentile "
          "bootstrap (patients clustered, seeds paired within family) and seed-level t intervals; calls follow "
          "the calling rule recorded in 'calling_rule'")
RULE_TEXT = {"historical_both_intervals": "a difference is called only if both 95% intervals exclude zero; the "
                                          "direction is the sign of the point estimate (historical rule)",
             "direction_consistent": "a difference is called only if both 95% intervals exclude zero on the same "
                                     "side and the point estimate agrees; opposing directions are inconclusive"}


class OutputRefused(RuntimeError):
    """The output location is protected or already holds an output file."""


class ProvenanceFailure(RuntimeError):
    """Provenance could not be collected completely (nothing is computed)."""


def _check_out(out: Path, names: list[str]) -> Path:
    out = out.resolve()
    protected = (ROOT / "results").resolve()
    if out == protected or protected in out.parents:
        raise OutputRefused(f"refusing to write inside the repository's results/ tree ({out}); use a scratch "
                            "directory")
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise OutputRefused(f"refusing to overwrite existing output file(s) in {out}: {existing}")
    return out


def _write_text(path: Path, text: str) -> None:
    with open(path, "x") as f:  # exclusive create: never overwrites
        f.write(text)


def _read_episodes(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"episodes table {path!r} does not exist")
    return pd.read_csv(p, low_memory=False)


def _filter(ep: pd.DataFrame, col: str, value: str | None) -> pd.DataFrame:
    if value is None:
        return ep
    if col not in ep.columns:
        raise PanelError(f"--{col} given, but the episodes table has no {col!r} column")
    out = ep[ep[col].astype(str) == value]
    if out.empty:
        raise PanelError(f"no rows with {col} == {value!r} (available: {sorted(map(str, ep[col].unique()))})")
    return out


def _provenance(args, files: list[str], config: dict) -> dict | None:
    if args.no_provenance:
        return None
    from oncorl.provenance import ProvenanceError, collect

    try:
        return collect(files, config, root=ROOT, extra={"command": " ".join(["python -m oncorl.v2rl.stats",
                                                                              *sys.argv[1:]])})
    except ProvenanceError as exc:
        raise ProvenanceFailure(f"{exc}. Nothing was computed. Rerun with --no-provenance to skip it.") from exc


def _finish(out: Path, written: dict[str, str], meta: dict, float_format: str | None) -> None:
    from oncorl.provenance import display_path, sha256_file, write_json

    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, text in written.items():
        _write_text(out / name, text)
        digest, size = sha256_file(out / name)
        outputs[name] = {"sha256": digest, "bytes": size}
    meta.update(outputs=outputs, float_format=float_format, created_utc=datetime.now(timezone.utc).isoformat(
        timespec="seconds"))
    if (out / "stats_metadata.json").exists():
        raise OutputRefused(f"{out / 'stats_metadata.json'} appeared during the run; not overwritten")
    write_json(meta, out / "stats_metadata.json")
    print(f"wrote {', '.join([*written, 'stats_metadata.json'])} to {display_path(out, ROOT)}")


def _input_record(path: str) -> dict:
    from oncorl.provenance import display_path, sha256_file

    digest, size = sha256_file(path)
    return {"file": display_path(path, ROOT), "sha256": digest, "bytes": size}


def cmd_designs(args) -> int:
    if args.name:
        print(json.dumps(get_design(args.name).to_dict(), indent=2, ensure_ascii=False))
    else:
        for name, d in DESIGNS.items():
            alias = f" (same as {d.name})" if d.name != name else ""
            print(f"{name}{alias}: arms {dict(d.arms)}; contrasts {[f'{x}-{y}' for x, y in d.contrasts]}")
    return 0


def cmd_contrasts(args) -> int:
    design = get_design(args.design) if args.design else StudyDesign.from_file(args.design_file)
    if args.checkpoint == "last":
        design = design.with_group_suffix("@last")
    names = ["contrasts.csv", "arms.csv", "per_seed.csv", "stats_metadata.json"]
    out = _check_out(Path(args.out), names)
    files = [args.episodes] + ([args.design_file] if args.design_file else [])
    prov = _provenance(args, files, design.to_dict())
    ep = _filter(_filter(_read_episodes(args.episodes), "source", args.source), "noise", args.noise)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StatsWarning)
        p = Panel(ep, design)
        if p.missing_arms and not args.allow_missing_arms:
            raise PanelError(f"arm(s) {p.missing_arms} have no rows in the selected episodes (pass "
                             "--allow-missing-arms to skip them and their contrasts)")
        boot = bootstrap(p, args.n_boot, args.seed)
        ct = contrast_table(p, args.n_boot, args.seed, boot=boot, calling_rule=args.calling_rule)
        at = arm_table(p, args.n_boot, args.seed, boot=boot)
        ps = per_seed_table(p)
    notes = [f"{w.category.__name__}: {w.message}" for w in caught if issubclass(w.category, StatsWarning)]
    for n in notes:
        print(f"warning: {n}", file=sys.stderr)
    unsupported = [r.arm for r in at.itertuples() if not r.supported]
    if unsupported:
        print(f"note: arm(s) {unsupported} lie outside the frontier's DSN range; their adj is extrapolated and is not "
              "interpreted", file=sys.stderr)
    ff = args.float_format
    written = {"contrasts.csv": ct.to_csv(index=False, float_format=ff),
               "arms.csv": at.to_csv(index=False, float_format=ff),
               "per_seed.csv": ps.to_csv(index=False, float_format=ff)}
    meta = {"schema": SCHEMA, "command": "contrasts", "method": METHOD, "design": design.to_dict(),
            "filters": {"source": args.source, "noise": args.noise, "checkpoint": args.checkpoint},
            "calling_rule": args.calling_rule, "calling_rule_definition": RULE_TEXT[args.calling_rule],
            "n_boot": args.n_boot, "seed": args.seed, "input": _input_record(args.episodes),
            "panel": {"patients": len(p.groups), "rows": len(p.index), "arms_present": list(p.arms),
                      "seeds": {L: [str(s) for s in v] for L, v in p.seeds.items()}, "missing_arms": p.missing_arms,
                      "unsupported_arms": unsupported},
            "warnings": notes, "provenance": prov}
    _finish(out, written, meta, ff)
    print(ct[["contrast", "metric", "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called"]].to_string(index=False))
    return 0


def cmd_paired(args) -> int:
    names = ["paired_comparisons.csv", "stats_metadata.json"]
    out = _check_out(Path(args.out), names)
    prov = _provenance(args, [args.episodes], {"n_boot": args.n_boot})
    ep = _read_episodes(args.episodes)
    missing = [c for c in ("policy_group", "kind", "patient_id", "anc_set", "noise", "tumour_control", "dsn_days",
                           "cum_dose") if c not in ep.columns]
    if missing:
        raise PanelError(f"episodes table lacks required column(s) {missing}")
    pc = paired_comparisons(ep, args.n_boot)
    renamed = sorted(a for a in POLICY_ALIASES if a in set(ep.policy_group))
    meta = {"schema": SCHEMA, "command": "paired", "method": "patient-cluster percentile bootstrap of paired "
            "differences between seed-averaged policy groups (canonical port of oncorl.v2rl.analysis)",
            "n_boot": args.n_boot, "seed": 0, "input": _input_record(args.episodes),
            "policy_aliases_applied": {a: POLICY_ALIASES[a] for a in renamed}, "provenance": prov}
    _finish(out, {"paired_comparisons.csv": pc.to_csv(index=False, float_format=args.float_format)}, meta,
            args.float_format)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.v2rl.stats", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("designs", help="list the built-in study designs, or print one as JSON")
    d.add_argument("name", nargs="?")
    c = sub.add_parser("contrasts", help="contrast, arm and per-seed tables for one study design")
    c.add_argument("--episodes", required=True, help="evaluation episodes table (CSV, optionally .gz)")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--design", choices=sorted(DESIGNS), help="built-in design")
    g.add_argument("--design-file", help="JSON or YAML file with the fields of StudyDesign")
    c.add_argument("--out", required=True, help="output directory (scratch; never inside results/)")
    c.add_argument("--source", help="keep rows with this source (e.g. report, confirm, audit)")
    c.add_argument("--noise", help="keep rows with this noise level (e.g. clean, medium)")
    c.add_argument("--checkpoint", choices=("best", "last"), default="best",
                   help="'last' appends @last to every arm group")
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=DEFAULT_SEED)
    c.add_argument("--calling-rule", choices=sorted(CALLING_RULES), default=DEFAULT_CALLING_RULE,
                   help="how a contrast is called (default: the historical both-intervals rule)")
    c.add_argument("--allow-missing-arms", action="store_true")
    c.add_argument("--float-format", default=None, help="e.g. %%.5g as in the historical reports (default: full)")
    c.add_argument("--no-provenance", action="store_true")
    pz = sub.add_parser("paired", help="paired comparisons between policy groups (patient-cluster bootstrap)")
    pz.add_argument("--episodes", required=True)
    pz.add_argument("--out", required=True)
    pz.add_argument("--n-boot", type=int, default=2000)
    pz.add_argument("--float-format", default=None)
    pz.add_argument("--no-provenance", action="store_true")
    args = ap.parse_args(argv)
    try:
        return {"designs": cmd_designs, "contrasts": cmd_contrasts, "paired": cmd_paired}[args.cmd](args)
    except OutputRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (DesignError, PanelError, AliasConflictError, ProvenanceFailure, FileNotFoundError, ValueError,
            KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
