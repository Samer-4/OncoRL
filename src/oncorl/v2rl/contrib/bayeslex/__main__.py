"""Command line of the Bayesian-informed lexicographic TD3 study (research only; simulated patients).

    python -m oncorl.v2rl.contrib.bayeslex train --config configs/bayeslex/blx.yaml --seed 0 [--resume]
    python -m oncorl.v2rl.contrib.bayeslex select --arm blx              # checkpoint choice (after training)
    python -m oncorl.v2rl.contrib.bayeslex frontier-tune                 # dense rule frontier (training patients)
    python -m oncorl.v2rl.contrib.bayeslex evaluate --arms LXn,BLX --set dev --noise medium
    python -m oncorl.v2rl.contrib.bayeslex test-register                 # freeze manifest (once)
    python -m oncorl.v2rl.contrib.bayeslex analyze
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
STUDY = Path("results/studies/bayes_lex")


def _provenance(files, config, extra) -> dict:
    from oncorl.provenance import collect

    return collect(files=[f for f in files if Path(f).exists()], config=config, root=ROOT, strict=False, extra=extra)


def cmd_train(a) -> int:
    from oncorl.provenance import write_json

    from .train import load_run_config, train

    rc = load_run_config(a.config)
    run_dir = Path(a.out or STUDY / "runs" / rc.group) / f"seed_{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = asdict(rc)
    cfg["noise_levels"] = list(cfg["noise_levels"])
    write_json(_provenance([a.config, rc.lexmarl_config, rc.base_config], cfg,
                           {"command": "train", "arm": rc.arm, "bayes": rc.bayes, "seed": a.seed, "resume": a.resume}),
               run_dir / ("run_metadata_resume.json" if (run_dir / "trainer_state.json").exists()
                          else "run_metadata.json"))
    res = train(rc, a.seed, run_dir, resume=a.resume, log=lambda m: print(m, flush=True))
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m oncorl.v2rl.contrib.bayeslex")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    t.set_defaults(fn=cmd_train)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
