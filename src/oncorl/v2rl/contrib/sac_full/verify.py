"""Arm A reuse verification (spec §2): the reused LXn runs are exactly the S0 Stage 3 experiment.

Checks: (1) configuration equivalence — the S0 Stage 3 screening configuration's lexmarl configuration differs from
the saved LXn configuration only in the group name and in schedule overrides equal to the base defaults, and the
effective experiments are equal; (2) completion — five seeds, 3000 episodes, a checkpoint selection each;
(3) artifact integrity — every LXn artifact in ``lexmarl_k10/ARTIFACTS.sha256`` (runs, evaluation, probe) matches;
(4) selection inputs — the tuned κ10 rule on the mixture selection set gives identical metrics in both studies;
(5) bit-identical reproduction — a fresh S0 Stage 3 run of seed 0 reproduces LXn's first 250 episodes, its first
selection evaluation and its episode-249 snapshot weights.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from .plan import ARM_A, LEXMARL, STUDY

REPRO_EPISODES = 250


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_equivalence() -> dict:
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.contrib.screening.config import load_config

    new = load_config(ARM_A["config"]).lexmarl_config().to_dict()
    old = yaml.safe_load((ARM_A["runs"] / "seed_0" / "lexmarl_config.yaml").read_text())
    differing = sorted(k for k in set(new) | set(old) if new.get(k) != old.get(k))
    e_new = dataclasses.asdict(load_experiment(new["base_config"], new["base_overrides"]))
    e_old = dataclasses.asdict(load_experiment(old["base_config"], old["base_overrides"]))
    return {"differing_fields": differing, "effective_experiment_identical": e_new == e_old,
            "allowed": set(differing) <= {"group", "base_overrides"} and e_new == e_old}


def completion() -> dict:
    out = {}
    for d in sorted(ARM_A["runs"].glob("seed_*")):
        ts = json.loads((d / "train_summary.json").read_text())
        out[d.name] = {"episodes": int(ts["episode"]), "selection": (d / "selection_choice.json").exists()}
    return {"seeds": out, "ok": len(out) == 5 and all(v["episodes"] == 3000 and v["selection"] for v in out.values())}


def artifact_integrity() -> dict:
    prefixes = (f"{ARM_A['runs']}/", f"{ARM_A['eval']}/", f"{ARM_A['probe']}/")
    n, bad = 0, []
    for line in (LEXMARL / "ARTIFACTS.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        path = path.strip()
        if not path.startswith(prefixes):
            continue
        n += 1
        if not Path(path).exists() or _sha256(Path(path)) != digest:
            bad.append(path)
    return {"checked": n, "mismatched": bad, "ok": n > 0 and not bad}


def selection_inputs() -> dict:
    from oncorl.v2rl.contrib.screening.stages import rule_selection

    new = rule_selection(STUDY)
    old = json.loads((LEXMARL / "selection" / "rule_k10_selection_mixture.json").read_text())
    keys = [k for k in old if k.startswith("sel_")]
    return {"identical": all(new.get(k) == old[k] for k in keys), "keys": keys}


def reproduction(out: Path) -> dict:
    from oncorl.v2rl.contrib.screening.config import load_config
    from oncorl.v2rl.contrib.screening.train import train

    rd = out / "seed_0"
    if not (rd / "snapshots" / f"ep_{REPRO_EPISODES - 1:04d}.pt").exists():
        train(load_config(ARM_A["config"]), 0, rd, resume=(rd / "trainer_state.json").exists(),
              stop_after_episodes=REPRO_EPISODES, log=lambda m: print(m, flush=True))
    old = ARM_A["runs"] / "seed_0"
    drop = ["elapsed_s"]
    e_new = pd.read_csv(rd / "episodes.csv").drop(columns=drop, errors="ignore")
    e_old = pd.read_csv(old / "episodes.csv").drop(columns=drop, errors="ignore")
    e_old = e_old[e_old.episode < REPRO_EPISODES].reset_index(drop=True)
    eps_ok = list(e_new.columns) == list(e_old.columns) and e_new.equals(e_old)
    s_new = pd.read_csv(rd / "selection.csv")
    s_old = pd.read_csv(old / "selection.csv")
    s_old = s_old[s_old.episode == REPRO_EPISODES - 1].reset_index(drop=True)
    sel_ok = s_new.reset_index(drop=True).equals(s_old)
    name = f"ep_{REPRO_EPISODES - 1:04d}.pt"
    a = torch.load(rd / "snapshots" / name, map_location="cpu", weights_only=False)
    b = torch.load(old / "snapshots" / name, map_location="cpu", weights_only=False)
    w_ok, n_tensors = True, 0
    for k, v in b.items():  # every network and target-network tensor, plus the generator states
        if isinstance(v, torch.Tensor):
            n_tensors += 1
            w_ok &= isinstance(a.get(k), torch.Tensor) and torch.equal(a[k], v)
        elif isinstance(v, dict) and not k.endswith("_opt") and k not in ("arm_config", "extra"):
            for kk, t in v.items():
                if isinstance(t, torch.Tensor):
                    n_tensors += 1
                    w_ok &= isinstance(a.get(k, {}).get(kk), torch.Tensor) and torch.equal(a[k][kk], t)
    return {"episodes": REPRO_EPISODES, "episodes_0_249_identical": bool(eps_ok),
            "selection_ep249_identical": bool(sel_ok), "snapshot_ep249_weights_identical": bool(w_ok and n_tensors),
            "tensors_compared": n_tensors}


def verify(out_dir: Path = STUDY / "verification") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"config": config_equivalence(), "completion": completion(), "artifacts": artifact_integrity(),
           "selection_inputs": selection_inputs(), "reproduction": reproduction(out_dir / "s0_reproduction")}
    r = res["reproduction"]
    res["reuse_justified"] = bool(res["config"]["allowed"] and res["completion"]["ok"] and res["artifacts"]["ok"] and
                                  res["selection_inputs"]["identical"] and r["episodes_0_249_identical"] and
                                  r["selection_ep249_identical"] and r["snapshot_ep249_weights_identical"])
    (out_dir / "arm_a_reuse.json").write_text(json.dumps(res, indent=2))
    return res
