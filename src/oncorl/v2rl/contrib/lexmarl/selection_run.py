"""Apply both checkpoint-selection rules to finished runs (spec §7).

* ``lexmarl`` runs: the selection metrics logged at each selection point (``selection.csv``).
* ``k4`` runs (frozen trainer): every snapshot is evaluated on the selection episodes with the evaluation adapter.
  The frozen trainer's own logged selection TC and DSN must be reproduced exactly (determinism check, recorded).
* ``anc_first_log``: the historical ANC-first runs' logs (no retraining). Their logs lack forced holds, so the
  requested-hold share is approximated by requested / (doses + requested), an upper bound; recorded as such.

The tuned κ10 rule is evaluated once per selection condition for the trivial-safety exclusion (cached).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .evaluate import rule_params, run_tasks
from .selection import BUDGET_DAYS, selection_metrics, write_choice

STUDY = Path("results/studies/lexmarl_k10")
LEVELS = ("clean", "low", "medium", "high")
N_SEL = 100


def _sel_tasks(config: str, spec: dict, cond: str) -> list[tuple]:
    return [(config, spec, ("selection", cond, LEVELS), "clean", i) for i in range(N_SEL)]


def rule_selection(config: str, cond: str, workers: int) -> dict:
    path = STUDY / "selection" / f"rule_k10_selection_{cond}.json"
    if path.exists():
        return json.loads(path.read_text())
    spec = {"kind": "rule", "params": rule_params(), "name": "tuned_titrate_k10", "group": "tuned_titrate_k10"}
    ep, _ = run_tasks(_sel_tasks(config, spec, cond), workers)
    out = {"condition": cond, **selection_metrics(ep, BUDGET_DAYS), "episodes": len(ep)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def k4_table(seed_dir: Path, config: str, workers: int) -> tuple[pd.DataFrame, dict]:
    snaps = sorted((seed_dir / "snapshots").glob("ep_*.pt"))
    tasks = []
    for s in snaps:
        spec = {"kind": "historical", "run": str(seed_dir), "ckpt": s.stem, "name": s.stem, "group": "k4_selection"}
        tasks += _sel_tasks(config, spec, "clean")
    ep, _ = run_tasks(tasks, workers)
    rows = []
    for s in snaps:
        e = ep[ep.policy == s.stem]
        rows.append({"episode": int(s.stem.split("_")[1]), **selection_metrics(e, BUDGET_DAYS)})
    tab = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    logged = pd.read_csv(seed_dir / "selection.csv")
    m = tab.merge(logged[["episode", "sel_tumour_control", "sel_dsn"]], on="episode", suffixes=("", "_logged"))
    check = {"k4_selection_reproduced_rows": int(len(m)),
             "k4_selection_max_abs_diff_tc": float((m.sel_tumour_control - m.sel_tumour_control_logged).abs().max()),
             "k4_selection_max_abs_diff_dsn": float((m.sel_dsn - m.sel_dsn_logged).abs().max())}
    tab.to_csv(seed_dir / "selection_patient_metrics.csv", index=False)
    return tab, check


def anc_first_table(seed_dir: Path) -> pd.DataFrame:
    t = pd.read_csv(seed_dir / "selection.csv")
    t["sel_req_hold_share"] = t.sel_requested_holds / (t.sel_n_doses + t.sel_requested_holds)
    return t


def select_runs(runs: str, kind: str, train_noise: str, workers: int, config: str) -> pd.DataFrame:
    runs = Path(runs)
    rule = rule_selection(config, train_noise, workers)
    kappa = 4.0 if kind == "k4" else 10.0
    out = []
    for d in sorted(runs.glob("seed_*")):
        if not (d / "selection.csv").exists():
            continue
        extra: dict = {"kind": kind, "train_noise": train_noise}
        if kind == "k4":
            tab, check = k4_table(d, config, workers)
            extra.update(check)
        elif kind == "anc_first_log":
            tab = anc_first_table(d)
            extra["note"] = "requested-hold share approximated by requested / (doses + requested) (upper bound)"
            extra["available_checkpoints"] = {"best": int(json.loads((d / "train_summary.json").read_text())
                                                          ["best_episode"]), "last": 2999}
        else:
            tab = pd.read_csv(d / "selection.csv")
        if kind == "anc_first_log":  # never write into the historical run directory
            from .selection import historical_choice, pls_choice

            ep_pls, t, reason = pls_choice(tab, rule["sel_cum_dose"])
            ch = {"pls_episode": ep_pls, "pls_reason": reason, "historical_episode": historical_choice(tab, kappa),
                  **extra}
            av = extra["available_checkpoints"]
            ch["pls_checkpoint_available"] = ep_pls in (av["best"], av["last"])
        else:
            ch = write_choice(d, tab, rule["sel_cum_dose"], kappa, extra)
        out.append({"run": d.name, **{k: v for k, v in ch.items() if not isinstance(v, dict)}})
    summ = pd.DataFrame(out)
    if kind == "anc_first_log":
        dest = STUDY / "selection" / f"anc_first_{runs.name}_pls.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        summ.to_csv(dest, index=False)
    else:
        summ.to_csv(runs / "selection_summary.csv", index=False)
    print(summ.to_string(index=False))
    return summ

