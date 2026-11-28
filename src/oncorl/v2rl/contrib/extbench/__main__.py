"""Command line of the external literature benchmark (research only; simulated patients).

    python -m oncorl.v2rl.contrib.extbench mcts-offline --objective grade|tc [--mu 0.1] [--episodes 100000]
    python -m oncorl.v2rl.contrib.extbench oc-library [--workers 6]
    python -m oncorl.v2rl.contrib.extbench rtd3-train --config configs/extbench/rtd3.yaml --seed 0 --out DIR
    python -m oncorl.v2rl.contrib.extbench evaluate --plan configs/extbench/<plan>.yaml --stage <stage> [--workers 6]

See scripts/external_benchmark.sh for the full workflow.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="extbench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mcts-offline")
    m.add_argument("--objective", choices=("grade", "tc"), required=True)
    m.add_argument("--mu", type=float, default=0.1)
    m.add_argument("--episodes", type=int, default=100000)
    m.add_argument("--seed", type=int, default=0)
    o = sub.add_parser("oc-library")
    o.add_argument("--workers", type=int, default=6)
    o.add_argument("--start", type=int, default=200)
    o.add_argument("--n-patients", type=int, default=250)
    r = sub.add_parser("rtd3-train")
    r.add_argument("--config", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--set", action="append", default=[], help="override key=value (JSON value)")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--arms", required=True, help="comma-separated arm labels (see arms.py); 'frontier' = TN rules")
    ev.add_argument("--set", required=True, choices=("tune", "selection", "dev", "validation", "heldout"))
    ev.add_argument("--noise", default="medium")
    ev.add_argument("--n-patients", type=int, default=None)
    ev.add_argument("--out", default="results/studies/external_benchmark/eval")
    ev.add_argument("--workers", type=int, default=6)
    ev.add_argument("--over", action="append", default=[], help="arm parameter override key=value (JSON value)")
    ev.add_argument("--suffix", default="", help="label suffix for screening variants (e.g. _n100)")
    tb = sub.add_parser("trackb-train")
    tb.add_argument("--reward-input", type=int, choices=(0, 1), required=True)
    tb.add_argument("--seed", type=int, required=True)
    tb.add_argument("--total-steps", type=int, default=200000)
    te = sub.add_parser("trackb-eval")
    te.add_argument("--ckpt", default="best")
    sub.add_parser("stage2-select")
    sub.add_parser("rtd3-select")
    sub.add_parser("heldout-register")
    sub.add_parser("heldout-addendum")
    sub.add_parser("analyze")
    a = ap.parse_args(argv)

    if a.cmd == "mcts-offline":
        from . import mcts as M

        p = M.table_path(a.objective, a.mu, a.episodes)
        if p.exists():
            _log(f"{p} exists; nothing to do")
            return 0
        t = M.OfflineTable(M.Objective(a.objective, a.mu, 10.0))
        t0 = time.time()
        t.train(a.episodes, seed=a.seed, log=_log)
        t.save(p)
        meta = {"objective": a.objective, "mu": a.mu, "episodes": a.episodes, "seed": a.seed, "nodes": len(t.Q),
                "wall_s": time.time() - t0, "simulator_episodes": a.episodes}
        Path(str(p) + ".json").write_text(json.dumps(meta, indent=2))
        _log(f"saved {p} ({meta})")
    elif a.cmd == "oc-library":
        from . import optctrl as O

        t0 = time.time()
        lib = O.build_library(a.start, a.n_patients, 10.0, a.workers)
        _log(f"library: {len(lib)} states from {lib.lib_patient.nunique()} patients ({time.time() - t0:.0f}s)")
    elif a.cmd == "rtd3-train":
        import yaml

        from .rtd3 import RTD3Config, train

        d = yaml.safe_load(Path(a.config).read_text())
        for kv in a.set:
            k, v = kv.split("=", 1)
            d[k] = json.loads(v)
        cfg = RTD3Config.from_dict(d)
        out = train(cfg, a.seed, a.out, resume=True, log=_log)
        _log(json.dumps({k: v for k, v in out.items() if k != "lam"}, default=str))
    elif a.cmd == "evaluate":
        from . import arms as AR
        from .evaluate import evaluate_shard

        names = []
        for x in a.arms.split(","):
            if x == "frontier":
                names += AR.frontier_arms()
            elif x == "pubfrontier":
                names += list(AR.PUBLISHED_FRONTIER)
            elif x == "extfrontier":
                names += list(AR.EXTENSION_RULES)
            else:
                names.append(x)
        over = {kv.split("=", 1)[0]: json.loads(kv.split("=", 1)[1]) for kv in a.over}
        if a.set == "heldout":
            from .stage2 import ADDENDUM, STAGED

            staged = [n for n in names if n.replace("pls", "") in STAGED]
            if staged and not ADDENDUM.exists():
                raise SystemExit(f"held-out evaluation of {staged} needs the freeze addendum (heldout-addendum)")
        for arm in names:
            for spec in AR.specs(arm, **dict(over)):
                if a.suffix:
                    spec = {**spec, "arm": spec["arm"] + a.suffix, "group": spec.get("group", arm) + a.suffix}
                for nz in a.noise.split(","):
                    t0 = time.time()
                    ep = evaluate_shard(spec, a.set, nz, Path(a.out), a.workers, a.n_patients, log=_log)
                    _log(f"{spec['arm']} s{spec.get('seed', -1)} {a.set}/{nz}: n={len(ep)} "
                         f"TC {ep.tumour_control.mean():.3f} DSN {ep.dsn_days.mean():.2f} "
                         f"viol {(ep.dsn_days > 10).mean():.2f} ({time.time() - t0:.0f}s)")
    elif a.cmd == "trackb-train":
        from . import trackb as TB

        c = TB.AhnRTD3Config(reward_input=bool(a.reward_input), total_steps=a.total_steps)
        out = TB.train(c, a.seed, TB.OUT / f"rtd3_ri{a.reward_input}" / f"seed_{a.seed}", log=_log)
        _log(json.dumps({k: v for k, v in out.items() if k != "cfg"}))
    elif a.cmd == "trackb-eval":
        import pandas as pd

        from . import trackb as TB

        rows = []
        for d in sorted(TB.OUT.glob("rtd3_ri*/seed_*")):
            if (d / f"{a.ckpt}.pt").exists():
                rows.append(TB.evaluate(d, ckpt=a.ckpt).assign(variant=d.parent.name, train_seed=d.name))
        if rows:
            df = pd.concat(rows, ignore_index=True)
            df.to_csv(TB.OUT / f"test_episodes_{a.ckpt}.csv", index=False)
            _log(df.groupby(["variant", "train_seed"])[["return", "died", "mean_dose"]].mean().to_string())
    elif a.cmd == "stage2-select":
        from .stage2 import write_choices

        _log(json.dumps(write_choices()))
    elif a.cmd == "rtd3-select":
        from .stage2 import rtd3_pls

        for arm in ("rtd3", "ff"):
            _log(rtd3_pls(arm).to_string(index=False))
    elif a.cmd == "heldout-register":
        from .stage2 import register_heldout

        reg = register_heldout()
        _log(f"frozen: commit {reg['commit']}, cohort hash {reg['cohort']['sha256_patient_deviates'][:16]}, "
             f"{len(reg['arms'])} specs")
    elif a.cmd == "heldout-addendum":
        from .stage2 import register_addendum

        add = register_addendum()
        _log(f"addendum: {len(add['arms'])} specs")
    elif a.cmd == "analyze":
        from .analysis import run

        run(log=_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
