"""Command line for canonical evaluation (research only; simulated patients; not a dosing tool).

    python -m oncorl.v2rl.evaluation run --config CFG --out DIR
        (--plan PLAN.yaml | [--agents RUN_DIR ...] [--tuned-rules FILE] [--reference-rules] [--rule NAME=JSON ...])
        [--sources report confirm] [--noise clean medium] [--last-checkpoint-sources report | --no-last-checkpoint]
        [--no-observations] [--limit N] [--workers N] [--no-provenance]
    python -m oncorl.v2rl.evaluation plan  ... --write PLAN.json        # print a plan summary and save the plan
    python -m oncorl.v2rl.evaluation validate --eval DIR
    python -m oncorl.v2rl.evaluation merge --parts DIR DIR ... --out DIR
    python -m oncorl.v2rl.evaluation verify --eval DIR --saved DIR_OR_EPISODES_CSV [--report FILE]

``run`` evaluates learned agents (best.pt and, by default on report patients, last.pt) and rule policies on the plan's
patient sets and noise levels, with common random numbers. Agents are optional, so a rule-only evaluation needs no
placeholder run directory (the historical ``v2rl_coordinated.py evaluate`` required ``--runs`` even for rules). It
writes episodes.csv, visits.csv.gz, obs_index.csv.gz and obs_<group>.npz (when observations are kept), and
evaluation_metadata.json.

Outputs go only to the explicit ``--out``. Existing files are never overwritten, and directories inside the
repository's ``results/`` tree are refused. Exit codes: 0 success; 1 output refused or verification mismatch;
2 invalid plan, input or provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .io import (
    ROOT,
    EvaluationIOError,
    check_output_dir,
    merge_evaluations,
    output_names,
    read_evaluation,
    validate_tables,
    verify_against,
    write_evaluation,
)
from .plan import (
    HISTORICAL_SOURCES,
    EvaluationPlan,
    PlanError,
    PolicySpec,
    check_checkpoints,
    plan_summary,
    reference_rules,
    tuned_rules,
)
from .runner import run_plan

SCHEMA = "oncorl.v2rl.evaluation-run/1"


class ProvenanceFailure(RuntimeError):
    """Provenance could not be collected completely (nothing is evaluated)."""


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plan_from_args(a) -> EvaluationPlan:
    if a.plan:
        if a.agents or a.tuned_rules or a.reference_rules or a.rule:
            raise PlanError("--plan cannot be combined with --agents, --tuned-rules, --reference-rules or --rule")
        plan = EvaluationPlan.from_file(a.plan)
        if a.config and Path(a.config).resolve() != Path(plan.config).resolve():
            raise PlanError(f"--config {a.config} differs from the plan's config {plan.config}")
        return plan
    if not a.config:
        raise PlanError("--config is required (the experiment config whose environment, noise and cohorts are used)")
    policies = [PolicySpec.agent(r, "best") for r in a.agents]
    if a.tuned_rules:
        policies += tuned_rules(a.tuned_rules)
    if a.reference_rules:
        policies += reference_rules()
    for item in a.rule:
        name, sep, params = item.partition("=")
        if not sep:
            raise PlanError(f"--rule expects NAME=JSON, got {item!r}")
        try:
            policies.append(PolicySpec.rule(name, json.loads(params)))
        except ValueError as exc:
            raise PlanError(f"--rule {name}: {exc}") from exc
    if a.no_last_checkpoint:
        last = ()
    elif a.last_checkpoint_sources is None:  # default: last.pt on report patients, when they are evaluated
        last = tuple(s for s in ("report",) if s in a.sources)
    else:
        last = tuple(a.last_checkpoint_sources)
    keep = () if a.no_observations else tuple(s for s in ("report",) if s in a.sources)
    return EvaluationPlan(config=a.config, policies=tuple(policies), sources=tuple(a.sources),
                          noise_levels=tuple(a.noise), last_checkpoint_sources=last, keep_observation_sources=keep,
                          limit=a.limit)


def _provenance(a, plan: EvaluationPlan, files: list[str]) -> dict | None:
    if a.no_provenance:
        return None
    from oncorl.provenance import ProvenanceError, collect

    try:
        return collect(files, plan.to_dict(), root=ROOT,
                       extra={"command": " ".join(["python -m oncorl.v2rl.evaluation", *sys.argv[1:]])})
    except ProvenanceError as exc:
        raise ProvenanceFailure(f"{exc}. Nothing was evaluated. Rerun with --no-provenance to skip it.") from exc


def _portable(path: str) -> str:
    """Repository-relative path, or the absolute path with the home directory masked (no user names recorded)."""
    from oncorl.provenance import mask_home

    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return mask_home(str(p))


def _portable_plan(plan: EvaluationPlan) -> dict:
    d = plan.to_dict()
    d["config"] = _portable(d["config"])
    for pol in d["policies"]:
        if pol.get("kind") == "agent":
            pol["run"] = _portable(pol["run"])
    return d


def cmd_plan(a) -> int:
    plan = _plan_from_args(a)
    print(json.dumps(plan_summary(plan), indent=2))
    if a.write:
        out = Path(a.write)
        if out.exists():
            raise EvaluationIOError(f"refusing to overwrite {out}")
        out.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
        print(f"plan written to {out}")
    return 0


def cmd_run(a) -> int:
    from oncorl.provenance import display_path, sha256_file, write_json

    plan = _plan_from_args(a)
    exp = plan.load_experiment()
    summary = plan_summary(plan, exp)
    names = ["episodes.csv", "visits.csv.gz", "obs_index.csv.gz", "evaluation_metadata.json"]
    out = check_output_dir(a.out, names)
    checkpoints = check_checkpoints(plan)  # before anything runs: missing or unreadable checkpoints fail here
    files = [plan.config, *([a.plan] if a.plan else []), *([a.tuned_rules] if a.tuned_rules else [])]
    prov = _provenance(a, plan, files)
    print(f"{summary['tasks']} episodes ({summary['episodes_per_source']} per source and noise level, "
          f"{summary['policies']} policies)", flush=True)
    t0 = datetime.now(timezone.utc)
    result = run_plan(plan, workers=a.workers)
    check_output_dir(out, output_names(result))
    validate_tables(result)  # the fresh tables must satisfy the schema before they are written
    written = write_evaluation(result, out)
    meta = {"schema": SCHEMA, "plan": _portable_plan(plan), "summary": summary,
            "config": {"file": display_path(plan.config, ROOT), "sha256": _sha(plan.config)},
            "checkpoints": {_portable(k): v for k, v in checkpoints.items()},
            "rows": {"episodes": len(result.episodes), "visits": len(result.visits)},
            "outputs": {p.name: dict(zip(("sha256", "bytes"), sha256_file(p))) for p in written},
            "float_format": "%.6g", "started_utc": t0.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "provenance": prov}
    write_json(meta, out / "evaluation_metadata.json")
    print(f"wrote {', '.join(p.name for p in written)} and evaluation_metadata.json to {display_path(out, ROOT)}")
    return 0


def cmd_validate(a) -> int:
    t = read_evaluation(a.eval)
    print(f"valid: {len(t.episodes)} episodes, {0 if t.visits is None else len(t.visits)} visits, "
          f"{len(t.observations)} observation store(s)")
    return 0


def cmd_merge(a) -> int:
    res = merge_evaluations(a.parts, a.out)
    print(json.dumps(res, indent=2))
    return 0


def cmd_verify(a) -> int:
    import pandas as pd

    new = read_evaluation(a.eval, require_visits=False).episodes
    saved_path = Path(a.saved)
    saved = (read_evaluation(saved_path, require_visits=False, validate=False).episodes if saved_path.is_dir()
             else pd.read_csv(saved_path, low_memory=False))
    rep = verify_against(new, saved)
    text = json.dumps(rep, indent=2)
    if a.report:
        if Path(a.report).exists():
            raise EvaluationIOError(f"refusing to overwrite {a.report}")
        Path(a.report).write_text(text + "\n")
    print(text)
    ok = rep["all_within_tolerance"] and rep["matched_rows"] > 0
    print("verify: OK" if ok else "verify: MISMATCH")
    return 0 if ok else 1


def _plan_args(p) -> None:
    p.add_argument("--config", help="experiment config (environment, reward, noise master seed, cohorts)")
    p.add_argument("--plan", help="JSON or YAML plan file (EvaluationPlan fields)")
    p.add_argument("--agents", nargs="*", default=[], help="run directories .../<group>/seed_<k>")
    p.add_argument("--tuned-rules", help="tuned_baselines.json (read only, never re-tuned)")
    p.add_argument("--reference-rules", action="store_true",
                   help="no_treatment, fixed_100, two_draw_reduction, nadir_guided")
    p.add_argument("--rule", action="append", default=[], metavar="NAME=JSON",
                   help='e.g. fixed_75={"kind": "fixed", "dose": 75}')
    p.add_argument("--sources", nargs="+", default=["report", "confirm"], choices=HISTORICAL_SOURCES)
    p.add_argument("--noise", nargs="+", default=["clean", "medium"])
    p.add_argument("--last-checkpoint-sources", nargs="*", default=None,
                   help="sources on which last.pt is also evaluated (default: report, if evaluated)")
    p.add_argument("--no-last-checkpoint", action="store_true")
    p.add_argument("--no-observations", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="smoke test only: first N episodes per source")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.v2rl.evaluation", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate the plan's policies and write the tables")
    _plan_args(r)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--no-provenance", action="store_true")
    pl = sub.add_parser("plan", help="summarise a plan (and optionally save it) without running it")
    _plan_args(pl)
    pl.add_argument("--write", help="save the plan as JSON (never overwrites)")
    v = sub.add_parser("validate", help="check an evaluation directory's files and consistency")
    v.add_argument("--eval", required=True)
    m = sub.add_parser("merge", help="concatenate evaluation parts (rejects duplicates and schema mismatches)")
    m.add_argument("--parts", nargs="+", required=True)
    m.add_argument("--out", required=True)
    vf = sub.add_parser("verify", help="compare recomputed episodes with saved ones")
    vf.add_argument("--eval", required=True)
    vf.add_argument("--saved", required=True, help="saved evaluation directory or episodes.csv")
    vf.add_argument("--report", help="write the JSON report here (never overwrites)")
    a = ap.parse_args(argv)
    try:
        return {"run": cmd_run, "plan": cmd_plan, "validate": cmd_validate, "merge": cmd_merge,
                "verify": cmd_verify}[a.cmd](a)
    except EvaluationIOError as exc:
        msg = str(exc)
        print(f"error: {msg}", file=sys.stderr)
        return 1 if msg.startswith("refusing") else 2
    except (PlanError, ProvenanceFailure, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
