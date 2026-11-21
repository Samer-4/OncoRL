#!/usr/bin/env python
"""Five-seed comparison: structured dose-effect critic vs original learners and the titration rule (research only).

    python scripts/v2rl_structured_report.py --eval results/v2rl/structured_critic/online/eval \
        --out results/v2rl/structured_critic/online/report

Arms: A1 original TD3 n=1 and C1 original coordinated MATD3 n=1 (verified baseline checkpoints, evaluation reused
read-only); A2 TD3 + structured critic and C2 coordinated MATD3 + structured critic (new, seeds 0-4); D the tuned
titrate-κ10 rule. Statistics come from scripts/v2rl_bounded_stats.py, UNCHANGED on disk. The new arms, their seed
families (A1/A2 paired by seed, C1/C2 paired by seed) and the contrast list are set on the imported module in
memory only.
Primary endpoint: matched-toxicity tumour control (adj = tumour control - polyline titration frontier at the same
DSN; only within the frontier's support), validation 100-199, clean, best checkpoint. A difference is called only
if the hierarchical bootstrap AND the seed-level t interval both exclude 0. Interaction: (C2 - C1) - (A2 - A1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_bounded_stats as S  # noqa: E402

ARMS = {"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10", "A2": "td3s_clean_k10",
        "C2": "matd3_seqs-adj20_clean_k10"}
RUNS = {"A1": "results/v2rl/pilot/td3_clean_k10", "C1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10",
        "A2": "results/v2rl/structured_critic/online/td3s_clean_k10",
        "C2": "results/v2rl/structured_critic/online/matd3_seqs-adj20_clean_k10"}
VIEWS = (("report", "clean", "best"), ("report", "medium", "best"), ("report", "clean", "last"),
         ("confirm", "clean", "best"))


def _md(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def configure_stats(arms: dict) -> None:
    S.NAMES.update({"A2": "TD3 + structured critic", "C2": "coordinated MATD3 + structured critic"})
    S.FAMILY.clear()
    S.FAMILY.update({"A1": "A", "A2": "A", "C1": "C", "C2": "C"})
    S.CONTRASTS = (("A2", "A1"), ("C2", "C1"), ("C2", "A2"), ("A2", "D"), ("C2", "D"), ("C1", "A1"), ("A1", "D"),
                   ("C1", "D"))


def panel(ep: pd.DataFrame, source: str, noise: str, ckpt: str, arms: dict) -> S.Panel:
    e = ep[(ep.source == source) & (ep.noise == noise)]
    a = arms if ckpt == "best" else {L: g + "@last" for L, g in arms.items()}
    return S.Panel(pd.concat([e[e.group.isin(S.TITRATE)], e[e.group.isin(a.values())]]), arms=a)


def interaction(p: S.Panel, n_boot: int, seed: int = 20261116) -> dict:
    """(C2 - C1) - (A2 - A1) on adj: hierarchical bootstrap (patients; seeds paired within family) and seed t."""
    rng = np.random.default_rng(seed)
    point = p.metrics()
    f = lambda m: (m["C2:adj"] - m["C1:adj"]) - (m["A2:adj"] - m["A1:adj"])  # noqa: E731
    reps = []
    for _ in range(n_boot):
        rows = p.resample_rows(rng)
        fam, seeds = {}, {}
        for L, (tc, _) in p.arms.items():
            k = tc.shape[1]
            fam.setdefault(S.FAMILY[L], rng.integers(0, k, k))
            seeds[L] = fam[S.FAMILY[L]]
        reps.append(f(p.metrics(rows, seeds)))
    ps = p.per_seed()
    d = {L: ps[L].set_index("seed").adj for L in ("A1", "A2", "C1", "C2")}
    common = sorted(set.intersection(*(set(x.index) for x in d.values())))
    x = np.array([(d["C2"][s] - d["C1"][s]) - (d["A2"][s] - d["A1"][s]) for s in common])
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    lo, hi = float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))
    excl = (lo > 0 or hi < 0) and (x.mean() - h > 0 or x.mean() + h < 0)
    return {"point": float(f(point)), "boot_lo": lo, "boot_hi": hi, "t_point": float(x.mean()), "t_lo": float(x.mean() - h),
            "t_hi": float(x.mean() + h), "t_df": len(x) - 1, "called": ("higher" if f(point) > 0 else "lower") if excl
            else "no detectable difference"}


def training_health() -> pd.DataFrame:
    rows = []
    for L, base in RUNS.items():
        for s in range(5):
            r = ROOT / base / f"seed_{s}"
            if not (r / "episodes.csv").exists():
                rows.append({"arm": L, "seed": s, "status": "missing"})
                continue
            ep, up, sel = (pd.read_csv(r / f) for f in ("episodes.csv", "updates.csv", "selection.csv"))
            u = up[up.episode >= 100].assign(block=lambda x: x.episode // 100)
            col = "act_sat_high_dose" if "act_sat_high_dose" in u else "frac_clip_high"
            blk = u.groupby("block")[col].mean()
            feas = sel.sel_feasible.astype(float) > 0.5
            best = sel.loc[sel.sel_score.idxmax()]
            row = {"arm": L, "seed": s, "status": "ok", "episodes": len(ep), "max_block_ceiling_share": float(blk.max()),
                   "ceiling_collapse": bool(blk.max() >= 0.9), "lambda_max": float(ep.lam.max()),
                   "lambda_final": float(ep.lam.iloc[-1]), "dual_pinned": bool(ep.lam.max() >= 1.0),
                   "n_feasible_selection": int(feas.sum()), "no_feasible_ckpt": bool(not feas.any()),
                   "best_episode": int(best.episode) + 1, "wall_s": float(ep.elapsed_s.iloc[-1])}
            if "cf_env_steps" in ep:
                visits = int((ep.n_doses + ep.forced_holds + ep.requested_holds).sum())  # simulator steps in training
                row.update(cf_states_added=int(ep.cf_added.iloc[-1]), cf_env_steps=int(ep.cf_env_steps.iloc[-1]),
                           training_env_steps=visits, extra_sim_steps_ratio=float(ep.cf_env_steps.iloc[-1] / visits))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="results/v2rl/structured_critic/online/eval")
    ap.add_argument("--out", default="results/v2rl/structured_critic/online/report")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--arms", default=None, help="JSON arm->group override (dry run with stand-in groups only)")
    a = ap.parse_args()
    arms = json.loads(a.arms) if a.arms else ARMS
    configure_stats(arms)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(ROOT / a.eval / "episodes.csv", low_memory=False)
    summary, md = {}, []
    for source, noise, ckpt in VIEWS:
        tag = f"{source} {noise} {ckpt}"
        p = panel(ep, source, noise, ckpt, arms)
        at, ct = S.arm_table(p, a.boot), S.contrast_table(p, a.boot)
        inter = interaction(p, a.boot)
        at.to_csv(out / f"arms_{source}_{noise}_{ckpt}.csv", index=False, float_format="%.5g")
        ct.to_csv(out / f"contrasts_{source}_{noise}_{ckpt}.csv", index=False, float_format="%.5g")
        ps = p.per_seed()
        pd.concat([d.assign(arm=L) for L, d in ps.items()]).to_csv(out / f"per_seed_{source}_{noise}_{ckpt}.csv",
                                                                   index=False, float_format="%.5g")
        summary[tag] = {"arms": at.to_dict("records"), "contrasts": ct.to_dict("records"), "interaction": inter}
        md += [f"### {tag}", "", _md(at[["arm", "tc", "dsn", "adj", "adj_lo", "adj_hi", "supported"]]),
               "", _md(ct[["contrast", "metric", "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called"]]), "", f"interaction (C2-C1)-(A2-A1) adj: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in inter.items()})}", ""]
        print(tag, "| adj:", {r["arm"]: round(r["adj"], 4) for r in at.to_dict("records")}, "| interaction",
              round(inter["point"], 4), inter["called"], flush=True)
    th = training_health()
    th.to_csv(out / "training_health.csv", index=False, float_format="%.5g")
    summary["training_health"] = th.to_dict("records")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
