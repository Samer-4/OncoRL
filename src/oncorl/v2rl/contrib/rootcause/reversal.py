"""Phase 1.3: why the Stage 1 screening advantage of (multi-agent) SAC disappeared at full scale.

* ``config_diff``: Stage 1 versus Stage 3 configurations (only the schedule differs: warm-up 30 vs 100 episodes,
  checkpoint cadence 100 vs 250).
* ``trajectory_identity``: the first 300 episodes of the screening and full-scale runs use the same patients and
  noise levels, and diverge exactly at the end of the shorter warm-up.
* ``mechanisms``: training-log trajectories per 250-episode bin (temperature, entropy, gate feasibility, actor
  gradients, critic TD error, training doses, holds, training DSN and TC) for SAC, MASAC, LXn and MAn.
* ``checkpoint_curve``: every saved checkpoint evaluated on the authorised screening scenario (validation 25-99,
  medium noise; the rows of Stage 1 come from its own evaluation), with matched-toxicity adj against the tuned rules
  on the same episodes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd
import yaml

OUT = Path("results/studies/root_cause/reversal")
RUNS = {"SAC": ("results/studies/sac_full_scale/runs/s1_lex_sac_stage3", "screening"),
        "MASAC": ("results/studies/sac_full_scale/runs/s3_lex_masac_stage3", "screening"),
        "LXn": ("results/studies/lexmarl_k10/runs/lex_noise_k10", "anc_first"),
        "MAn": ("results/studies/lexmarl_k10/runs/lmatd3_noise_k10", "lexmarl")}
STAGE1 = {"SAC": "s1_lex_sac", "MASAC": "s3_lex_masac", "LXn": "s0_lex_td3", "MAn": "s6_lex_matd3"}
COLS = ("alpha", "alpha_x", "alpha_o", "entropy", "entropy_x", "entropy_o", "feasible_frac", "x_infeasible_frac",
        "actor_grad_norm", "x_grad_norm", "o_grad_norm", "dq_da_t", "dq_da_c", "dq_da_x", "qt_td_abs", "qc_td_abs",
        "qx_td_abs", "qt_mean", "qt_target_mean", "act_sat", "act_sat_high", "ceil_sat", "frac_sat", "ceiling_mean",
        "frac_mean", "frac_at_ceiling", "no_freedom_frac", "phat_mae_days")


def config_diff() -> pd.DataFrame:
    rows = []
    for sb in ("s0", "s1", "s3", "s6"):
        a = yaml.safe_load(open(f"configs/screening/stage1/{sb}.yaml"))
        b = yaml.safe_load(open(f"configs/screening/stage3/{sb}.yaml"))
        keys = set(a) | set(b) | {f"base_overrides.{k}" for k in set(a["base_overrides"]) | set(b["base_overrides"])}
        for k in sorted(keys):
            if k == "base_overrides":
                continue
            va = a["base_overrides"].get(k.split(".", 1)[1]) if k.startswith("base_overrides.") else a.get(k)
            vb = b["base_overrides"].get(k.split(".", 1)[1]) if k.startswith("base_overrides.") else b.get(k)
            if va != vb:
                rows.append({"sandbox": sb.upper(), "setting": k, "stage1": va, "stage3": vb})
    return pd.DataFrame(rows)


def mechanisms(bin_size: int = 250) -> pd.DataFrame:
    out = []
    for lab, (d, _) in RUNS.items():
        for s in range(5):
            rd = Path(d) / f"seed_{s}"
            e = pd.read_csv(rd / "episodes.csv")
            u = pd.read_csv(rd / "updates.csv")
            e["bin"], u["bin"] = e.episode // bin_size, u.episode // bin_size
            eb = e.groupby("bin").agg(train_tc=("tumour_control", "mean"), train_dsn=("dsn_days", "mean"),
                                     train_viol=("viol_days", lambda x: float((x > 0).mean())),
                                     mean_request=("mean_request", "mean"),
                                     share_req_ge99=("frac_request_ge99", "mean"),
                                     requested_holds_per_ep=("requested_holds", "mean"),
                                     env_steps=("env_steps", "mean"))
            ub = u.groupby("bin")[[c for c in COLS if c in u]].mean()
            t = eb.join(ub, how="left").reset_index()
            t.insert(0, "seed", s)
            t.insert(0, "arm", lab)
            out.append(t)
    df = pd.concat(out, ignore_index=True)
    df["episode_end"] = (df["bin"] + 1) * bin_size
    return df


def mechanism_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Early (episodes 250-500) versus late (2750-3000) per arm, mean over seeds, with the change."""
    rows = []
    for lab, g in df.groupby("arm"):
        early, late = g[g["bin"] == 1], g[g["bin"] == 11]
        for c in [c for c in df.columns if c not in ("arm", "seed", "bin", "episode_end")]:
            if g[c].notna().any():
                rows.append({"arm": lab, "quantity": c, "early_250_500": float(early[c].mean()),
                             "late_2750_3000": float(late[c].mean()),
                             "change": float(late[c].mean() - early[c].mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ checkpoints
def _eval_task(task):
    import oncorl.v2rl.contrib.screening  # noqa: F401
    from oncorl.v2rl.contrib.screening.evaluate import run_task

    return run_task(task)[0]


def checkpoint_curve(seeds=(0, 1, 2), ckpts=(249, 749, 1249, 1749, 2249, 2749, 2999), workers=5,
                     noise="medium") -> pd.DataFrame:
    from oncorl.v2rl.contrib.screening.evaluate import BASE_CONFIG, tasks_for

    out_f = OUT / f"checkpoint_eval_{noise}.csv"
    if out_f.exists():
        return pd.read_csv(out_f)
    specs = []
    for lab, (d, kind) in RUNS.items():
        if lab == "MAn":
            continue
        for s in seeds:
            for c in ckpts:
                specs.append({"kind": kind, "run": f"{d}/seed_{s}", "ckpt": f"ep_{c:04d}", "name": f"{lab}/s{s}@{c}",
                              "group": f"{lab}@{c}", "seed": s})
    tasks = tasks_for(BASE_CONFIG, specs, ["confirm"], [noise])
    print(f"{len(tasks)} checkpoint episodes", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_eval_task, tasks, chunksize=16)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_f, index=False)
    return df


def adj_table(ep: pd.DataFrame, noise="medium") -> pd.DataFrame:
    """Per arm, checkpoint and seed: TC, DSN and adj (polyline through the tuned titration rules on the same
    episodes). Full-scale checkpoints from ``checkpoint_curve``; Stage 1 checkpoints from its own evaluation."""
    from oncorl.v2rl.stats.frontier import polyline

    comp = pd.read_csv("results/v2rl/structured_critic/online/eval/episodes.csv")
    rules = comp[(comp.source == "confirm") & (comp.noise == noise) & comp.group.str.startswith("tuned_titrate")]
    pts = [(float(g.tumour_control.mean()), float(g.dsn_days.mean())) for _, g in rules.groupby("group")]
    rows = []
    ep = ep.copy()
    ep["arm"], ep["ckpt_ep"] = ep.group.str.split("@").str[0], ep.group.str.split("@").str[1].astype(int) + 1
    ep["stage"] = "full scale"
    st1 = []
    for lab, g1 in STAGE1.items():
        for s in range(3):
            f = Path(f"results/studies/screening_stage1/eval/{g1}/seed_{s}/episodes.csv")
            if f.exists():
                x = pd.read_csv(f)
                x = x[(x.noise == noise) & (x.source == "confirm")].copy()
                x["arm"], x["ckpt_ep"], x["stage"] = lab, x.ckpt.str[3:].astype(int) + 1, "stage 1"
                st1.append(x)
    allx = pd.concat([ep] + st1, ignore_index=True)
    for (stage, lab, c, s), g in allx.groupby(["stage", "arm", "ckpt_ep", "seed"]):
        tc, dsn = float(g.tumour_control.mean()), float(g.dsn_days.mean())
        fr, _ = polyline(dsn, pts)
        rows.append({"stage": stage, "arm": lab, "episodes_trained": int(c), "seed": int(s), "n": len(g), "tc": tc,
                     "dsn": dsn, "adj": tc - fr, "viol_share": float((g.dsn_days > 10).mean()),
                     "cum_dose": float(g.cum_dose.mean())})
    return pd.DataFrame(rows)


def run(out: Path = OUT, evaluate: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res = {"config_diff": config_diff(), "mechanisms": mechanisms()}
    res["mechanism_summary"] = mechanism_summary(res["mechanisms"])
    if evaluate:
        ep = checkpoint_curve()
        res["checkpoint_adj"] = adj_table(ep)
    for k, v in res.items():
        v.to_csv(out / f"{k}.csv", index=False)
    (out / "notes.json").write_text(json.dumps({"stage1_warmup": 30, "stage3_warmup": 100}, indent=1))
    return res


def adj_rich(ep: pd.DataFrame, noise: str = "medium") -> pd.DataFrame:
    """The checkpoint curve re-scored against the richer rule frontier (``rules/``, tuned on training patients)."""
    from oncorl.v2rl.stats.frontier import polyline

    rules = pd.read_csv("results/studies/root_cause/rules/rule_episodes.csv")
    sel = pd.read_csv("results/studies/root_cause/rules/selected_rules.csv")
    rich = set(sel[sel.family == "TN"].group)
    r = rules[(rules.source == "confirm") & (rules.noise == noise) & rules.group.isin(rich)]
    pts = [(float(g.tumour_control.mean()), float(g.dsn_days.mean())) for _, g in r.groupby("group")]
    t = adj_table(ep, noise)
    t["adj_rich"] = [row.tc - polyline(row.dsn, pts)[0] for row in t.itertuples()]
    return t
