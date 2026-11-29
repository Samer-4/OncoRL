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


def cmd_frontier(a) -> int:
    from . import frontier as FR

    for level in a.levels.split(","):
        FR.build(level, a.workers, log=lambda m: print(m, flush=True))
    return 0


def _arm_list(names: str, noise: str) -> list[str]:
    from oncorl.v2rl.contrib.extbench import rules as XR

    from . import frontier as FR

    out = []
    for a in names.split(","):
        if a == "frontier":  # every rule the analyses need at this noise level
            out += FR.frontier_rules(noise) + FR.viol_rules(noise) + XR.frontier_groups() + ["FIXED100"]
        else:
            out.append(a)
    return list(dict.fromkeys(out))


def cmd_evaluate(a) -> int:
    from . import arms as AR
    from . import evaluate as E

    for noise in a.noise.split(","):
        for arm in _arm_list(a.arms, noise):
            seeds = AR.SEEDS if a.seeds is None else tuple(int(x) for x in a.seeds.split(","))
            for sp in AR.specs(arm, seeds):
                E.evaluate_shard(sp, a.set, noise, E.OUT, a.workers, a.n_patients, log=lambda m: print(m, flush=True))
            print(f"{arm} {a.set}/{noise} done", flush=True)
    return 0


def cmd_select(a) -> int:
    from . import stage as S

    print(S.select_all().to_string())
    return 0


def cmd_register(a) -> int:
    from . import stage as S

    reg = S.register_test()
    print(json.dumps({k: reg[k] for k in ("created", "commit", "cohort")}, indent=2))
    return 0


def cmd_analyze(a) -> int:
    from . import analysis as A

    res = A.run(log=lambda m: print(m, flush=True))
    A.figures(res)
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
    f = sub.add_parser("frontier-tune")
    f.add_argument("--levels", default="medium,clean,high,low")
    f.add_argument("--workers", type=int, default=2)
    f.set_defaults(fn=cmd_frontier)
    e = sub.add_parser("evaluate")
    e.add_argument("--arms", required=True)
    e.add_argument("--set", required=True)
    e.add_argument("--noise", default="medium")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--n-patients", type=int, default=None)
    e.add_argument("--seeds", default=None, help="comma-separated seed subset (learned arms)")
    e.set_defaults(fn=cmd_evaluate)
    sub.add_parser("select").set_defaults(fn=cmd_select)
    sub.add_parser("test-register").set_defaults(fn=cmd_register)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
