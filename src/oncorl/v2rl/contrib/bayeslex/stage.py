"""Checkpoint selection and the test-cohort freeze of the Bayesian lexicographic study (spec §6, §7, §12).

* :func:`select_all` writes ``selection_choice.json`` for every finished run (patient-level and historical
  checkpoints; the arm registry picks the family's native rule) and checks that the historical choice is the
  trainer's ``best.pt``.
* :func:`register_test` writes the freeze manifest once: cohort hash, every checkpoint hash, the frontier rule lists,
  the configurations and the code hashes. The test cohort cannot be built before it exists.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from oncorl.v2rl import cohorts as C
from oncorl.v2rl.contrib.lexmarl.selection import write_choice

from . import arms as AR
from . import frontier as FR
from . import patients as P


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select_run(run: Path, family: str) -> dict:
    tab = pd.read_csv(run / "selection.csv")
    ch = write_choice(run, tab, AR.RULE_CUM_DOSE_SELECTION, 10.0,
                      extra={"kind": "bayeslex", "family": family, "native_rule": AR.native_rule(family)})
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)["extra"]["episode"]
    if int(best) != int(ch["historical_episode"]):
        raise RuntimeError(f"{run}: historical choice {ch['historical_episode']} != best.pt episode {best}")
    return ch


def select_all(log=print) -> pd.DataFrame:
    rows = []
    for lab, (group, family) in AR.NEW.items():
        for s in AR.SEEDS:
            run = AR.RUNS / group / f"seed_{s}"
            if not (run / "train_summary.json").exists():
                log(f"{lab} seed {s}: training not finished; no checkpoint chosen")
                continue
            ch = select_run(run, family)
            rows.append({"arm": lab, "seed": s, **{k: ch[k] for k in ("pls_episode", "pls_reason",
                                                                     "historical_episode")},
                         "native": AR.native_rule(family)})
    df = pd.DataFrame(rows)
    (AR.STUDY / "selection").mkdir(parents=True, exist_ok=True)
    df.to_csv(AR.STUDY / "selection" / "checkpoint_choices.csv", index=False)
    return df


def _ckpt_path(sp: dict) -> Path:
    if sp["kind"] == "bayeslex":
        return Path(sp["run"]) / sp["ckpt"]
    ck = sp["ckpt"]
    return Path(sp["run"]) / (f"{ck}.pt" if ck in ("best", "last") else f"snapshots/{ck}.pt")


def register_test(arms=("TD3n", "LXn", "BTD3", "BLX", "TD3c", "TD3n_alt", "BTD3_alt", "BLX_alt")) -> dict:
    if P.FREEZE.exists():
        raise FileExistsError(f"{P.FREEZE} exists: the test protocol is frozen once")
    dirty = subprocess.run(["git", "status", "--porcelain", "src/oncorl/v2rl/contrib/bayeslex", "configs/bayeslex"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise RuntimeError("commit the study code before freezing (src/oncorl/v2rl/contrib/bayeslex is dirty)")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    specs = {}
    for a in arms:
        for sp in AR.specs(a):
            specs[f"{sp['arm']}/seed_{sp.get('seed', -1)}"] = {**sp, "checkpoint_sha256": _sha(_ckpt_path(sp))}
    fronts = {lv: {"frontier": FR.frontier_rules(lv), "viol_rules": FR.viol_rules(lv)} for lv in FR.LEVELS
              if (FR.OUT / f"frontier_{lv}.json").exists()}
    files = [*sorted(Path("src/oncorl/v2rl/contrib/bayeslex").glob("*.py")),
             *sorted(Path("src/oncorl/v2rl/stats").glob("*.py")),
             *sorted(Path("configs/bayeslex").glob("*.yaml")), *sorted(FR.OUT.glob("frontier_*.json")),
             *sorted(FR.OUT.glob("selected_*.csv")), AR.STUDY / "selection" / "checkpoint_choices.csv"]
    vc = P.test_draws()
    reg = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit,
           "cohort": {"index": P.TEST_INDEX, "name": P.TEST_NAME, "master_seed": C.LEDGER_MASTER_SEED,
                      "patients_drawn": P.TEST_N, "patients_included": len(vc.patients),
                      "excluded": [dict(e) for e in vc.excluded],
                      "sha256_patient_deviates": C.cohort_hash(vc.patients)},
           "noise": {"primary": "medium", "secondary": ["clean", "high", "low"]},
           "confirmatory_family": [f"{x}-{y}" for x, y in AR.CONFIRMATORY],
           "metric": "adj vs the dense rule frontier (spec §8)",
           "decision": "Bonferroni m=4; both intervals; TOST +-0.05; toxicity margins +1.0 day / +0.05",
           "arms": specs, "frontiers": fronts, "sha256": {str(p): _sha(p) for p in files if Path(p).exists()}}
    P.FREEZE.parent.mkdir(parents=True, exist_ok=True)
    P.FREEZE.write_text(json.dumps(reg, indent=2, default=str))
    return reg
