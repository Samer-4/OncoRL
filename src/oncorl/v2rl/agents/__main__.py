"""Command line: list and describe registered agents (reads metadata only; builds, loads and trains nothing).

    python -m oncorl.v2rl.agents list [--json]
    python -m oncorl.v2rl.agents describe AGENT_ID [--json]
    python -m oncorl.v2rl.agents --plugin my_package.agents list     # import a module that registers more agents

Exit status: 0 on success, 2 for an unknown agent or a plugin that cannot be imported.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from oncorl.v2rl.agents.registry import EVALUATION_INTERFACES, AgentRegistryError, describe_agent, list_agents

_LABELS = (("agent_id", "id"), ("implementation", "implementation"), ("family", "family"), ("variant", "variant"),
           ("historical", "historical"), ("summary", "summary"), ("config_schema", "configuration"),
           ("config_requirements", "requirements"), ("observation_layouts", "observation layouts"),
           ("studied_layouts", "layouts used in research runs"), ("action_components", "action components"),
           ("action_space", "action space"), ("dose_mapping", "dose mapping"),
           ("doses_per_decision", "doses per decision"), ("checkpoint_format", "checkpoint format"),
           ("checkpoint_details", "checkpoint details"), ("checkpoint_loader", "checkpoint loader"),
           ("evaluation_interfaces", "evaluation interfaces"), ("training", "training entry point"),
           ("aliases", "aliases"), ("limitations", "known limitations"), ("references", "references"))


def _describe_text(info) -> str:
    d = info.to_dict()
    lines = []
    for key, label in _LABELS:
        value = d[key]
        if isinstance(value, list):
            if not value:
                lines.append(f"{label}: (none)")
                continue
            lines.append(f"{label}:")
            for v in value:
                known = key == "evaluation_interfaces" and v in EVALUATION_INTERFACES
                note = f"  ({EVALUATION_INTERFACES[v]})" if known else ""
                lines.append(f"  - {v}{note}")
        else:
            lines.append(f"{label}: {'(none)' if value in ('', None) else value}")
    return "\n".join(lines)


def _list_text(infos) -> str:
    rows = [("ID", "FAMILY", "VARIANT", "IMPLEMENTATION", "SOURCE")]
    rows += [(i.agent_id, i.family, i.variant, i.implementation, "historical" if i.historical else "registered")
             for i in infos]
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncorl.v2rl.agents",
                                 description="List and describe registered OncoRL v2 agents (metadata only).")
    ap.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                    help="import MODULE first (a module that calls register_agent); repeatable")
    sub = ap.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="list the registered agents")
    p_list.add_argument("--json", action="store_true", help="print JSON")
    p_desc = sub.add_parser("describe", help="describe one agent (identifier or alias)")
    p_desc.add_argument("agent_id")
    p_desc.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)
    for module in args.plugin:
        try:
            importlib.import_module(module)
        except Exception as exc:  # a plugin that cannot be imported is a usage error, not a crash
            print(f"error: cannot import plugin {module!r}: {exc!r}", file=sys.stderr)
            return 2
    try:
        if args.command == "list":
            infos = list_agents()
            print(json.dumps([i.to_dict() for i in infos], indent=2) if args.json else _list_text(infos))
        else:
            info = describe_agent(args.agent_id)
            print(json.dumps(info.to_dict(), indent=2) if args.json else _describe_text(info))
    except AgentRegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
