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
    return 0


if __name__ == "__main__":
    sys.exit(main())
