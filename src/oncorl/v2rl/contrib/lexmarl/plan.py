"""Which checkpoints and policy variants each arm is evaluated with (spec §7, §9, §10).

Group names: ``<group>`` = the arm's primary checkpoint (patient-level rule for new arms), ``<group>@hist`` = the
historical rule (only where it picks a different checkpoint; otherwise the rows are shared at report time),
``<group>@last`` = last.pt, ``<group>~<variant>`` = a specialist counterfactual. For K4 the primary checkpoint is
the historical rule and the patient-level rule is the secondary (``td3_k4`` holds PLS rows, ``td3_k4@hist`` the
original rule, both evaluated on every source).
"""

from __future__ import annotations

import json
from pathlib import Path


def _choices(runs: str | Path) -> list[tuple[int, Path, dict]]:
    out = []
    for d in sorted(Path(runs).glob("seed_*")):
        f = d / "selection_choice.json"
        if f.exists():
            out.append((int(d.name.split("_")[1]), d, json.loads(f.read_text())))
    return out


def arm_specs(runs: str | Path, group: str, kind: str, primary: str = "pls") -> tuple[list, list, list]:
    """(primary specs, last.pt specs, secondary-rule specs). The secondary-rule list holds only checkpoints that
    differ from the primary one, except for K4 (``primary='historical'``) where both rules are always evaluated."""
    main, last, hist = [], [], []
    for s, d, ch in _choices(runs):
        ep_p, ep_h = ch["pls_episode"], ch["historical_episode"]
        main.append({"kind": kind, "run": str(d), "ckpt": f"ep_{ep_p:04d}", "name": f"{group}/seed_{s}",
                     "group": group, "seed": s})
        last.append({"kind": kind, "run": str(d), "ckpt": "last", "name": f"{group}/seed_{s}@last",
                     "group": f"{group}@last", "seed": s})
        if primary == "historical" or ep_h != ep_p:
            hist.append({"kind": kind, "run": str(d), "ckpt": f"ep_{ep_h:04d}", "name": f"{group}/seed_{s}@hist",
                         "group": f"{group}@hist", "seed": s})
    return main, last, hist


COUNTERFACTUALS = {
    "lmatd3": {"o_ceiling": ({"o_mode": "ceiling"}, ["clean", "medium"]),
               "x_100": ({"x_mode": "fixed100"}, ["clean", "medium"]),
               "x_rule": ({"x_mode": "rule"}, ["clean", "medium"]),
               "x_grid": ({"x_mode": "grid"}, ["clean"])},
    "sdc": {"o_ceiling": ({"o_mode": "ceiling"}, ["clean", "medium"])},
}


def counterfactual_specs(runs: str | Path, group: str, arm: str) -> dict[str, tuple[list, list]]:
    out = {}
    for variant, (mode, noises) in COUNTERFACTUALS[arm].items():
        specs = []
        for s, d, ch in _choices(runs):
            specs.append({"kind": "lexmarl", "run": str(d), "ckpt": f"ep_{ch['pls_episode']:04d}",
                          "name": f"{group}~{variant}/seed_{s}", "group": f"{group}~{variant}", "seed": s, **mode})
        out[variant] = (specs, noises)
    return out
