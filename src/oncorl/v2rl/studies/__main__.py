"""Command line for the study registry. It reads and validates; it never trains, evaluates, draws patients or writes.

    python -m oncorl.v2rl.studies list [DIR] [--json]
    python -m oncorl.v2rl.studies validate PATH [--no-artifact-check] [--json]
    python -m oncorl.v2rl.studies describe PATH [--no-artifact-check] [--json]
    python -m oncorl.v2rl.studies plan PATH [--no-artifact-check]          # dry run: the resolved plan, not executed
    python -m oncorl.v2rl.studies --plugin my_package.agents validate PATH  # agents registered by a module

Exit status: 0 success (list: no unreadable or duplicate study; validate and plan: no error), 1 invalid, 2 usage
error (for example a plugin that cannot be imported).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from oncorl.artifacts import DEFAULT_ROOT
from oncorl.v2rl.studies.registry import duplicate_ids, list_studies
from oncorl.v2rl.studies.validate import StudyReport, validate_study_file

_STATUS_NOTE = {"draft": "a study under development",
                "example": "illustrative, over existing materials; it claims no new result",
                "template": "illustrative skeleton; never executable as written"}


def _summary_line(r: StudyReport) -> str:
    n = {lvl: len(r.by_level(lvl)) for lvl in ("error", "warning", "pending", "note")}
    verdict = "VALID" if r.ok else "INVALID"
    return (f"{verdict}: {n['error']} error(s), {n['warning']} warning(s), {n['pending']} pending, {n['note']} "
            f"note(s); executable: {'yes' if r.executable else 'no'}")


def _findings(r: StudyReport) -> list[str]:
    order = {"error": 0, "pending": 1, "warning": 2, "note": 3}
    return [f"  {f}" for f in sorted(r.findings, key=lambda f: order[f.level])]


def _describe(r: StudyReport) -> str:
    s = r.study
    res = r.resolved
    lines = [f"study: {s.id} - {s.title}", f"status: {s.status} ({_STATUS_NOTE[s.status]})", f"schema: {s.schema}",
             f"fingerprint: {r.fingerprint}", f"description: {' '.join(s.description.split())}"]
    if s.hypothesis:
        lines.append(f"hypothesis: {' '.join(s.hypothesis.split())}")
    env = res.get("environment")
    hashes = (f" (sha256 {env['sha256'][:12]}..., effective config {env['effective_config_sha256'][:12]}...)"
              if env else "")
    lines.append(f"environment: {s.environment_config}{hashes}")
    lines.append("cohorts:")
    for c in res.get("cohorts", []):
        pts = f"patients {c['patients'][0]}-{c['patients'][1] - 1}" if "patients" in c else "all patients"
        lines.append(f"  - {c['role']}: {c['cohort']} (index {c['index']}), {pts}; ledger: {c['purpose']}")
    lines.append("arms:")
    for a in s.arms:
        info = res.get("arms", {}).get(a.id, {})
        if a.kind == "agent":
            agent = info.get("agent_id") or f"{a.agent} (not registered)"
            alias = f" (written {a.agent!r})" if info.get("agent_id") and a.agent != info.get("agent_id") else ""
            ck = (f"{a.checkpoints.runs}/seed_<k>/{a.checkpoints.file_name()}" if a.checkpoints else "none yet")
            lines.append(f"  - {a.id} [agent] {agent}{alias} -> {info.get('implementation') or 'unknown'}; group "
                         f"{a.group}; layout {a.observation_layout}; seeds {list(a.seeds)}; checkpoints {ck}; "
                         f"canonical evaluation: {'yes' if info.get('canonical_evaluation') else 'no'}")
        else:
            lines.append(f"  - {a.id} [rule] {a.rule}; parameters {json.dumps(info.get('parameters'))}")
    ev = res.get("evaluation", {})
    if ev.get("protocol") == "canonical" and "plan" in ev:
        lines.append(f"evaluation: canonical EvaluationPlan; sources {ev['plan']['sources']}; noise "
                     f"{ev['plan']['noise_levels']}; {ev['agent_policies']} agent policies and {len(ev['rules'])} "
                     f"rules; episodes per source {ev['episodes_per_source']} (from the patient-set definitions); "
                     f"{ev['tasks']} episode tasks; last-checkpoint sources {ev['last_checkpoint_sources']}")
    else:
        lines.append(f"evaluation: {s.evaluation.protocol}; sources {list(s.evaluation.sources)}; noise "
                     f"{list(s.evaluation.noise_levels)}")
    st = res.get("statistics")
    if st:
        d = st["design"]
        lines.append(f"statistics: design {d['name']} (arms {d['arms']}; contrasts {[tuple(c) for c in d['contrasts']]}"
                     f"; comparator {d['rule']}); calling rule {st['calling_rule']}")
    lines.append(f"outputs: {s.outputs.dir}; provenance {list(s.outputs.provenance)}")
    lines.append("fingerprinted inputs:")
    for path, digest in sorted(r.inputs.items()):
        lines.append(f"  - {path}: {digest if digest else 'MISSING'}")
    lines.append(f"validation: {_summary_line(r)}")
    return "\n".join(lines + _findings(r))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.v2rl.studies",
                                 description="List, validate and describe OncoRL v2 study files (reads only).")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="repository root (study paths are relative to it)")
    ap.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                    help="import MODULE first (a module that registers agents); repeatable")
    sub = ap.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="list the study files of a directory (default configs/studies)")
    p_list.add_argument("directory", nargs="?", type=Path)
    p_list.add_argument("--json", action="store_true")
    for name, text in (("validate", "validate a study file"), ("describe", "describe a study file"),
                       ("plan", "show the resolved study plan without running anything")):
        p = sub.add_parser(name, help=text)
        p.add_argument("path", type=Path)
        p.add_argument("--no-artifact-check", action="store_true",
                       help="do not read checkpoints (absent ones are reported as unverified notes)")
        if name != "plan":
            p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    for module in args.plugin:
        try:
            importlib.import_module(module)
        except Exception as exc:  # a plugin that cannot be imported is a usage error
            print(f"error: cannot import plugin {module!r}: {exc!r}", file=sys.stderr)
            return 2

    if args.command == "list":
        items = list_studies(args.directory, root=args.root)
        dups = duplicate_ids(items)
        if args.json:
            print(json.dumps({"studies": [i.to_dict() for i in items], "duplicates": dups}, indent=2))
        else:
            rows = [("ID", "STATUS", "FILE", "TITLE")] + [(i.id or "-", i.status or "-", Path(i.path).name,
                                                           i.title or f"UNREADABLE: {i.error}") for i in items]
            widths = [max(len(r[c]) for r in rows) for c in range(3)]
            print("\n".join("  ".join([*(v.ljust(w) for v, w in zip(r[:3], widths)), r[3]]) for r in rows))
            for sid, paths in dups.items():
                print(f"DUPLICATE study id {sid!r}: {[Path(p).name for p in paths]}")
        return 1 if dups or any(i.error for i in items) else 0

    report = validate_study_file(args.path, root=args.root, check_artifacts=not args.no_artifact_check)
    if args.command == "validate":
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, default=str))
        else:
            name = report.study.id if report.study else args.path.name
            print("\n".join([f"{name}: {_summary_line(report)}", f"fingerprint: {report.fingerprint}",
                             *_findings(report)]))
        return 0 if report.ok else 1
    if report.study is None:
        print("\n".join([f"{args.path.name}: {_summary_line(report)}", *_findings(report)]))
        return 1
    if args.command == "describe":
        print(json.dumps(report.to_dict(), indent=2, default=str) if args.json else _describe(report))
        return 0
    # plan (dry run)
    ev = report.resolved.get("evaluation", {})
    lines = [f"DRY RUN for study {report.study.id} ({report.study.status}): nothing is trained, evaluated or written.",
             f"fingerprint: {report.fingerprint}", f"validation: {_summary_line(report)}"]
    pending = report.by_level("pending")
    if pending:
        lines.append("pending before the study can be executed:")
        lines += [f"  - {f.where}: {f.message}" for f in pending]
    if "plan" in ev:
        missing = ev["arms_not_in_plan"]
        scope = f"; agent arms NOT in it: {missing}" if missing else ""
        lines.append(f"canonical evaluation plan ({ev['tasks']} episode tasks; episodes per source "
                     f"{ev['episodes_per_source']}{scope}):")
        lines.append(json.dumps(ev["plan"], indent=2))
        if report.executable:
            lines.append(f"to execute it, save the plan above as a JSON file and run: python -m oncorl.v2rl.evaluation "
                         f"run --plan <file> --out {report.study.outputs.dir}/evaluation")
        else:
            lines.append("the study is not executable as written; resolve the errors and pending items first")
    print("\n".join(lines + ([] if report.ok else ["errors:", *_findings(report)])))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
