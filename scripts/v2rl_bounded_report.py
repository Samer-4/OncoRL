#!/usr/bin/env python
"""Tables and figures for the action-boundary study at kappa = 10 (research only; simulated patients).

    python scripts/v2rl_bounded_report.py --eval results/v2rl/bounded_k10/eval --out results/v2rl/bounded_k10/report

Arms (five seeds each, best.pt unless stated): A1 TD3 n=1 and C1 coordinated MATD3 n=1 (original runs, reused after
verification), B1 bounded coordinated MATD3 n=1 (new), and D the tuned titrate-kappa10 rule (frozen parameters).
Statistics: scripts/v2rl_bounded_stats.py (polyline titration frontier with support flags; hierarchical bootstrap
and seed-level t intervals; a difference is called only if both intervals exclude zero).

Pre-specified training-failure definitions (applied to every seed of every arm; computed from the training logs):
  ceiling collapse   some 100-episode block after warm-up in which >= 90% of training-batch requests sit at the dose
                     ceiling (A1: actor output > 0.98, i.e. >= 99 mg/m2; C1: request clipped at 100 mg/m2, where both
                     actor gradients are exactly zero; B1: request >= 99 mg/m2)
  dual pinned        the Lagrange multiplier reaches >= 1.0 at any point (healthy runs stay below 0.25; cap 5.0)
  no feasible ckpt   no selection evaluation with selection DSN <= kappa
  zero gradient      some 100-episode block in which >= 50% of batch states give an exactly zero actor gradient (C1:
                     clipped requests; B1: logged directly; A1: not logged, reported as n/a)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2rl_bounded_stats as S  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from v2rl_canary import feasible_flags  # noqa: E402

RUNS = {"A1": "results/v2rl/pilot/td3_clean_k10", "C1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10",
        "B1": "results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10"}
DEVIATIONS = {"A1": "results/v2rl/bounded_k10/audit/deviations", "C1": "results/v2rl/bounded_k10/audit/deviations",
              "B1": "results/v2rl/bounded_k10/audit/deviations_b1"}
SEEDS = range(5)
KAPPA, WARMUP, BLOCK = 10.0, 100, 100
# validated categorical slots 1-3 (all-pairs CVD/normal-vision checks pass); rules and references in neutral grey
COLOR = {"A1": "#2a78d6", "C1": "#eb6834", "B1": "#1baf7a", "D": "#52514e"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style() -> None:
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round"})


# ------------------------------------------------------------------------------------------------ tables
def _panel(ep: pd.DataFrame, source: str, noise: str, ckpt: str) -> S.Panel:
    e = ep[(ep.source == source) & (ep.noise == noise)]
    arms = S.ARMS if ckpt == "best" else {L: g + "@last" for L, g in S.ARMS.items()}
    rules = e[e.group.isin(S.TITRATE)]
    agents = e[e.group.isin(arms.values())]
    return S.Panel(pd.concat([rules, agents]), arms=arms)


def training_health() -> pd.DataFrame:
    rows = []
    for L, base in RUNS.items():
        for s in SEEDS:
            r = Path(base) / f"seed_{s}"
            if not (r / "updates.csv").exists():
                continue
            up, ep, sel = (pd.read_csv(r / f) for f in ("updates.csv", "episodes.csv", "selection.csv"))
            u = up[up.episode >= WARMUP]
            blk = u.groupby(u.episode // BLOCK).mean(numeric_only=True)
            if L == "A1":
                ceil, zero = blk["act_sat_high_dose"], None
            elif L == "C1":
                ceil, zero = blk["frac_clip_high"], blk["frac_clip_high"] + blk["frac_clip_low"]
            else:
                ceil = blk["frac_request_ge99"]
                zero = blk[["frac_zero_grad_oncology", "frac_zero_grad_toxicity"]].max(axis=1)
            lam = ep.lam[ep.episode >= WARMUP]
            feas = feasible_flags(sel.sel_feasible)
            best = load_learner(r / "best.pt").checkpoint_extra
            rows.append({"arm": L, "seed": s, "episodes": len(ep), "max_block_ceiling_share": float(ceil.max()),
                         "mean_ceiling_share_last500": float(ceil[ceil.index >= (len(ep) - 500) // BLOCK].mean()),
                         "max_block_zero_grad_share": float(zero.max()) if zero is not None else np.nan,
                         "lambda_max": float(lam.max()), "lambda_final": float(ep.lam.iloc[-1]),
                         "n_selection_evals": len(sel), "n_feasible_selection": int(feas.sum()),
                         "best_episode": int(best.get("episode", -1)), "lambda_at_best": float(best.get("lam_mean",
                                                                                                         np.nan)),
                         "ceiling_collapse": bool(ceil.max() >= 0.9), "dual_pinned": bool(lam.max() >= 1.0),
                         "no_feasible_ckpt": bool(not feas.any()),
                         "zero_gradient": bool(zero.max() >= 0.5) if zero is not None else None})
    return pd.DataFrame(rows)


def behaviour(vis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for L, g in S.ARMS.items():
        v = vis[vis.group == g]
        for pol, vv in v.groupby("policy"):
            given = vv[~vv.held]
            r = {"arm": L, "policy": pol, "visits": len(vv), "mean_dose_given": float(given.dose.mean()),
                 "share_doses_ge99": float((given.dose >= 99).mean()),
                 "share_requests_below_5": float((vv.request < 5).mean()),
                 "forced_holds_per_100_visits": 100 * float((vv.hold_reason == "anc_below_threshold").mean()),
                 "requested_holds_per_100_visits": 100 * float((vv.hold_reason == "below_min_dose").mean())}
            if "seq_d_tox" in vv and vv.seq_d_tox.notna().any():
                tox, adj = vv.seq_d_tox, vv.seq_d_adj
                r["share_tox_proposal_outside_20_80"] = float(((tox < 20) | (tox > 80)).mean())
                if L == "C1":
                    r["share_composition_binding"] = float(((tox + adj) > 100).mean() + ((tox + adj) < 0).mean())
                elif "seq_d_adj_nominal" in vv:
                    r["share_composition_binding"] = float((adj.abs() < vv.seq_d_adj_nominal.abs() - 1e-6).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def critic_slope() -> pd.DataFrame:
    rows = []
    for L, d in DEVIATIONS.items():
        f = Path(d) / "deviation_rows.csv"
        if not f.exists():
            continue
        v = pd.read_csv(f, low_memory=False)
        v = v[(v.arm == L) & (v.valid == True)]  # noqa: E712
        for s, g in v.groupby("seed"):
            p = g.pivot_table(index=["patient_id", "anc_set"], columns="deviation", values=["dQ1", "d_G"])
            r = {"arm": L, "seed": int(s)}
            for up, dn in (("p10", "m10"), ("p20", "m20")):
                ok = p["dQ1"][up].notna() & p["dQ1"][dn].notna()
                sq = np.sign(p["dQ1"][up][ok] - p["dQ1"][dn][ok])
                sg = np.sign(p["d_G"][up][ok] - p["d_G"][dn][ok])
                r.update({f"slope_acc_{up}": float((sq == sg).mean()),
                          f"realised_up_better_{up}": float((sg > 0).mean()),
                          f"critic_up_better_{up}": float((sq > 0).mean()), f"n_{up}": int(ok.sum())})
            r["spearman_within_deviation"] = float(np.nanmean([spearmanr(gg.dQ1, gg.d_G).correlation
                                                               for _, gg in g.groupby("deviation")]))
            r["abs_error_ratio"] = float(g.dQ1.abs().mean() / g.d_G.abs().mean())
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figures
def fig_frontier(p: S.Panel, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pts = sorted([(tc.mean(), ds.mean(), r) for r, (tc, ds) in p.rules.items()], key=lambda x: x[1])
    ax.plot([x[1] for x in pts], [x[0] for x in pts], color=COLOR["D"], lw=1.5, zorder=1,
            label="tuned titration rules (κ = 5, 10, 15, 20)")
    for tc, ds, r in pts:
        ax.scatter(ds, tc, s=28, color=COLOR["D"], edgecolor=SURFACE, linewidth=1.5, zorder=2)
        ax.annotate(r.replace("tuned_titrate_k", "κ"), (ds, tc), textcoords="offset points", xytext=(4, -10),
                    color=INK2, fontsize=8)
    ps = p.per_seed()
    m = p.metrics()
    # the three arm means sit within ~0.6 DSN of each other: fixed offsets keep their labels apart
    offs = {"A1": (8, -4, "left"), "C1": (-8, 5, "right"), "B1": (0, -17, "center")}
    for L in p.arms:
        d = ps[L]
        ax.scatter(d.dsn, d.tc, s=30, color=COLOR[L], alpha=0.45, edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.scatter(m[f"{L}:dsn"], m[f"{L}:tc"], s=90, color=COLOR[L], edgecolor=SURFACE, linewidth=2.0, zorder=4,
                   label=f"{S.NAMES[L]} (seeds, mean)")
        dx, dy, ha = offs.get(L, (7, 4, "left"))
        ax.annotate(L, (m[f"{L}:dsn"], m[f"{L}:tc"]), textcoords="offset points", xytext=(dx, dy), ha=ha,
                    color=INK, fontsize=9, fontweight="bold", zorder=5,
                    path_effects=[pe.withStroke(linewidth=3, foreground=SURFACE)])
    ax.axvline(KAPPA, color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("mean days of severe neutropenia (DSN)")
    ax.set_ylabel("mean tumour control (−log SLD₁₈₉/SLD₀)")
    ax.set_title("Tumour control vs toxicity, validation patients 100–199, clean (simulation)", fontsize=9, loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_frontier.png", dpi=160)
    plt.close(fig)


def fig_training(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for L, base in RUNS.items():
        for s in SEEDS:
            r = Path(base) / f"seed_{s}"
            if not (r / "updates.csv").exists():
                continue
            up, ep = pd.read_csv(r / "updates.csv"), pd.read_csv(r / "episodes.csv")
            u = up[up.episode >= WARMUP]
            col = {"A1": "act_sat_high_dose", "C1": "frac_clip_high", "B1": "frac_request_ge99"}[L]
            blk = u.groupby(u.episode // BLOCK)[col].mean()
            axes[0].plot((blk.index + 0.5) * BLOCK, blk.values, color=COLOR[L], lw=1.2, alpha=0.8,
                         label=S.NAMES[L] if s == 0 else None)
            lam = ep.groupby(ep.episode // BLOCK).lam.mean()
            axes[1].plot((lam.index + 0.5) * BLOCK, lam.values, color=COLOR[L], lw=1.2, alpha=0.8,
                         label=S.NAMES[L] if s == 0 else None)
    axes[0].set_ylabel("share of training-batch requests at the ceiling")
    axes[0].set_title("Requests at the dose ceiling (per 100 episodes, every seed)\nA1: ≥99 mg/m²  C1: clipped at "
                      "100 (zero gradient)  B1: ≥99 mg/m²", fontsize=8, loc="left")
    axes[0].set_ylim(0, 1)
    axes[1].set_ylabel("Lagrange multiplier λ")
    axes[1].set_title("Dual variable (per 100 episodes, every seed)", fontsize=8, loc="left")
    for ax in axes:
        ax.set_xlabel("training episode")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_training.png", dpi=160)
    plt.close(fig)


def fig_contrasts(ct: pd.DataFrame, out: Path, tag: str) -> None:
    c = ct[ct.metric == "adj"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(c) + 1.2))
    y = np.arange(len(c))[::-1]
    ax.axvline(0, color=INK2, lw=1.0)
    ax.hlines(y + 0.12, c.boot_lo, c.boot_hi, color=INK, lw=3.0, label="hierarchical bootstrap 95%")
    ax.hlines(y - 0.12, c.t_lo, c.t_hi, color=INK2, lw=1.4, label="seed-level t 95%")
    ax.scatter(c.point, y, s=40, color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_yticks(y, [f"{r.contrast}  ({r.called})" for r in c.itertuples()], fontsize=8)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)")
    ax.set_title(f"Contrasts, {tag}\n(simulation; a difference is called only if both intervals exclude 0)",
                 fontsize=8, loc="left")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"fig_contrasts_{tag.replace(', ', '_').replace(' ', '_')}.png", dpi=160)
    plt.close(fig)


def fig_seed_adj(p: S.Panel, out: Path) -> None:
    ps = p.per_seed()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, L in enumerate(p.arms):
        d = ps[L]
        ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d.adj, s=40, color=COLOR[L],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.hlines(d.adj.mean(), i - 0.25, i + 0.25, color=INK, lw=2.0, zorder=2)
        for xx, (s, a) in zip(np.linspace(-0.12, 0.12, len(d)), zip(d.seed, d.adj)):
            ax.annotate(str(s), (i + xx, a), textcoords="offset points", xytext=(5, 2), fontsize=6, color=INK2,
                        zorder=4, path_effects=[pe.withStroke(linewidth=2.5, foreground=SURFACE)])
    ax.axhline(0, color=COLOR["D"], lw=1.2)
    # between the last two arm columns: inside the axes and clear of the seed markers (was at x = n - 0.5, clipped)
    ax.annotate("titrate-κ10 rule (adj = 0)", (len(p.arms) - 1.5, 0), textcoords="offset points", xytext=(0, 3),
                ha="center",
                fontsize=7, color=INK2, path_effects=[pe.withStroke(linewidth=2.5, foreground=SURFACE)])
    ax.set_xticks(range(len(p.arms)), [S.NAMES[L].replace("coordinated ", "coord. ") for L in p.arms], fontsize=7)
    ax.set_ylabel("matched-toxicity tumour control (adj)")
    ax.set_title("Every seed, validation 100–199, clean (bar = arm mean; label = seed)", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_seed_adj.png", dpi=160)
    plt.close(fig)


def fig_critic(cs: pd.DataFrame, out: Path) -> None:
    if cs.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    arms = [L for L in ("A1", "C1", "B1") if L in set(cs.arm)]
    for i, L in enumerate(arms):
        d = cs[cs.arm == L]
        jit = np.linspace(-0.05, 0.05, len(d))  # seeds side by side, so near-equal values stay visible
        ax.scatter(i - 0.14 + jit, d.slope_acc_p10, s=36, color=COLOR[L], edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.scatter(i + 0.14 + jit, d.realised_up_better_p10, s=36, color=COLOR[L], marker="D",
                   edgecolor=SURFACE, lw=1.5, alpha=0.6, zorder=3)
    # legend explains the marker SHAPE (not an arm), so its handles are neutral
    ax.scatter([], [], s=36, color=INK2, label="critic picks the better direction (±10 mg)")
    ax.scatter([], [], s=36, color=INK2, marker="D", alpha=0.6, label="share of states where +10 mg is truly better")
    ax.axhline(0.5, color=INK2, lw=1.0)
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.annotate("chance (0.5)", (len(arms) - 0.52, 0.5), textcoords="offset points", xytext=(0, -10), ha="right",
                fontsize=7, color=INK2)
    ax.set_xticks(range(len(arms)), [S.NAMES[L].replace("coordinated ", "coord. ") for L in arms], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of states (per seed)")
    ax.set_title("Critic direction accuracy at the 2nd administered dose\n(validation 100–199, clean; exact simulated "
                 "objective)", fontsize=8, loc="left")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig_critic_direction.png", dpi=160)
    plt.close(fig)


def _md(df: pd.DataFrame, cols: list[str], fmt: str = "{:.3f}") -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="results/v2rl/bounded_k10/eval")
    ap.add_argument("--out", default="results/v2rl/bounded_k10/report")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    ep = pd.read_csv(Path(a.eval) / "episodes.csv", low_memory=False)
    summary: dict = {}
    md = []
    for source, noise, ckpt in (("report", "clean", "best"), ("report", "medium", "best"), ("report", "clean", "last"),
                                ("confirm", "clean", "best")):
        tag = f"{source} {noise} {ckpt}"
        p = _panel(ep, source, noise, ckpt)
        at, ct = S.arm_table(p, a.boot), S.contrast_table(p, a.boot)
        at.to_csv(out / f"arms_{source}_{noise}_{ckpt}.csv", index=False, float_format="%.5g")
        ct.to_csv(out / f"contrasts_{source}_{noise}_{ckpt}.csv", index=False, float_format="%.5g")
        summary[tag] = {"arms": at.to_dict("records"), "contrasts": ct.to_dict("records")}
        md += [f"### {tag}", "", _md(at, ["arm", "tc", "dsn", "adj", "adj_lo", "adj_hi", "supported"]), "",
               _md(ct, ["contrast", "metric", "point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called"]), ""]
        if tag == "report clean best":
            fig_frontier(p, out)
            fig_seed_adj(p, out)
            ps = p.per_seed()
            pd.concat([d.assign(arm=L) for L, d in ps.items()]).to_csv(out / "per_seed.csv", index=False,
                                                                       float_format="%.5g")
        if ckpt == "best" and source == "report":
            fig_contrasts(ct, out, f"{source} {noise}")
    th = training_health()
    th.to_csv(out / "training_health.csv", index=False, float_format="%.5g")
    fails = th.groupby("arm")[["ceiling_collapse", "dual_pinned", "no_feasible_ckpt"]].sum().astype(int)
    fails["zero_gradient"] = th.groupby("arm").zero_gradient.apply(
        lambda z: "n/a" if z.isna().all() else int(z.astype(bool).sum()))
    fails["seeds"] = th.groupby("arm").size()
    fails.to_csv(out / "failure_summary.csv")
    summary["failures"] = fails.reset_index().to_dict("records")
    fig_training(out)
    vis = pd.read_csv(Path(a.eval) / "visits.csv.gz", low_memory=False,
                      usecols=lambda c: c in {"policy", "group", "source", "noise", "ckpt", "dose", "held",
                                              "hold_reason", "request", "seq_d_tox", "seq_d_adj",
                                              "seq_d_adj_nominal"})
    vis = vis[(vis.source == "report") & (vis.noise == "clean") & (vis.ckpt == "best")]
    bh = behaviour(vis)
    bh.to_csv(out / "behaviour.csv", index=False, float_format="%.5g")
    summary["behaviour_mean"] = bh.groupby("arm").mean(numeric_only=True).reset_index().to_dict("records")
    cs = critic_slope()
    cs.to_csv(out / "critic_direction.csv", index=False, float_format="%.5g")
    if not cs.empty:
        summary["critic_direction_mean"] = cs.groupby("arm").mean(numeric_only=True).reset_index().to_dict("records")
    fig_critic(cs, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    fr = fails.reset_index()
    md += ["### training failures (seeds)", "", _md(fr, list(fr.columns), "{}")]
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
