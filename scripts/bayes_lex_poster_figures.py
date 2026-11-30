"""Poster figures of the Bayesian lexicographic study (S22) from existing frozen results (reporting only).

Research simulation; synthetic patients; no clinical claim. Nothing is trained, tuned or re-evaluated. Inputs:

* committed report tables ``results/studies/bayes_lex/report/*.csv`` (arms, contrasts, toxicity, subgroups, frontier
  points) and the per-seed tables written by ``scripts/bayes_lex_per_seed.py``;
* the frozen evaluation rows (``eval/**/episodes.csv``, SHA-256 in ``ARTIFACTS.sha256``) for the per-patient
  exceedance curve only.

Writes SVG, PDF and 300-dpi PNG files to ``results/studies/bayes_lex/report/poster/``.

Usage: ``.venv/bin/python scripts/bayes_lex_poster_figures.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPORT = Path("results/studies/bayes_lex/report")
OUT = REPORT / "poster"

# ------------------------------------------------------------------------------------------------ style
INK, INK2, MUTED, GRID = "#1f1f1e", "#52514e", "#6b6b66", "#e6e5e0"
LEX, TD3, RULEC, FRONT = "#2a78d6", "#eb6834", "#52514e", "#9a9993"
LEX_T, TD3_T, GREY_T, BEL_T = "#e8f1fc", "#fdeee6", "#f3f2ef", "#e6f6f0"
ARMS = {  # family = hue (lexicographic blue, standard TD3 orange, rule grey); Bayesian belief = filled marker
    "BLX": dict(label="Bayesian LexTD3", short="Bayesian\nLexTD3", color=LEX, fill=True, marker="o"),
    "LXn": dict(label="LexTD3 (noise-aware)", short="LexTD3", color=LEX, fill=False, marker="o"),
    "BTD3": dict(label="Bayesian TD3", short="Bayesian\nTD3", color=TD3, fill=True, marker="s"),
    "TD3n": dict(label="TD3 (noise-aware)", short="TD3", color=TD3, fill=False, marker="s"),
    "RULE": dict(label="Optimised titration rule", short="Optimised\nrule", color=RULEC, fill=True, marker="D"),
}
ORDER = ("BLX", "LXn", "BTD3", "TD3n", "RULE")
COHORT = ("Held-out test cohort (ledger 12): 200 virtual patients × 4 neutrophil models · medium observation noise · "
          "5 training seeds per learned arm")
NOISES = ("clean", "low", "medium", "high")

plt.rcParams.update({
    "font.family": "Arial", "font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold",
    "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.9, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "svg.fonttype": "none", "svg.hashsalt": "oncorl-s22", "pdf.fonttype": 42, "legend.frameon": False,
})


def save(fig, name: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, kw in (("svg", {"metadata": {"Date": None}}), ("pdf", {"metadata": {"CreationDate": None}}),
                    ("png", {"dpi": 300})):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12, **kw)
        out.append(p)
    plt.close(fig)
    return out


def mstyle(arm: str, size: float, lw: float = 2.4) -> dict:
    a = ARMS[arm]
    return dict(marker=a["marker"], markersize=size, markeredgecolor=a["color"], markeredgewidth=lw,
                markerfacecolor=a["color"] if a["fill"] else "white", linestyle="none")


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}".replace("-", "−")


def cohort_note(fig, text: str = COHORT, y: float = 1.0) -> None:
    fig.text(0.0, y, text, ha="left", va="bottom", fontsize=13, color=MUTED, transform=fig.transFigure)


# ------------------------------------------------------------------------------------------------ data
def arms(view: str) -> pd.DataFrame:
    return pd.read_csv(REPORT / f"arms_{view}.csv").set_index("arm")


def per_seed(view: str) -> pd.DataFrame:
    p = pd.read_csv(REPORT / "per_seed" / "per_seed_metrics.csv")
    return p[p.view == view]


def contrast(view: str, c: str, metric: str) -> pd.Series:
    t = pd.read_csv(REPORT / f"contrasts_{view}.csv")
    return t[(t.contrast == c) & (t.metric == metric)].iloc[0]


def tox(view: str, c: str, metric: str) -> pd.Series:
    t = pd.read_csv(REPORT / f"toxicity_{view}.csv")
    return t[(t.contrast == c) & (t.metric == metric)].iloc[0]


def episode_rows(view_set: str = "test", noise: str = "medium") -> pd.DataFrame:
    from oncorl.v2rl.contrib.bayeslex import analysis as A
    from oncorl.v2rl.contrib.bayeslex import evaluate as E
    from oncorl.v2rl.contrib.bayeslex import frontier as FR
    ep = E.load_all(E.OUT)
    rows, present, _ = A.view(ep, view_set, noise, FR.frontier_rules(noise))
    rows = rows[rows.group.str.startswith("arm_")].copy()
    rows["arm"] = rows.group.str[4:]
    # the rule is replicated over seed labels in the panel; keep one copy for per-patient distributions
    return pd.concat([rows[rows.arm != "RULE"], rows[(rows.arm == "RULE") & (rows.seed == rows.seed.min())]])


# ------------------------------------------------------------------------------------------------ figure 1
def fig_tradeoff() -> list[Path]:
    a, ps = arms("test_medium"), per_seed("test_medium")
    fr = pd.read_csv(REPORT / "frontier_points_test_medium.csv").sort_values("dsn")
    fig, ax = plt.subplots(figsize=(11, 7.4))

    def draw(axx, big: float, small: float, seeds: bool = True, ci: bool = True):
        axx.plot(fr.dsn, fr.tc, color=FRONT, lw=2.2, marker="o", ms=4.5, zorder=1, solid_capstyle="round")
        for arm in ORDER[::-1]:
            st = ARMS[arm]
            if seeds and arm != "RULE":
                s = ps[ps.arm == arm]
                axx.plot(s.dsn, s.tc, **mstyle(arm, small, 1.4), alpha=0.55, zorder=2)
            r = a.loc[arm]
            if ci and arm != "RULE":
                axx.errorbar(r.dsn, r.tc, xerr=[[r.dsn - r.dsn_lo], [r.dsn_hi - r.dsn]], fmt="none",
                             ecolor=st["color"], elinewidth=2.2, capsize=5, capthick=2.2, zorder=3)
            axx.plot(r.dsn, r.tc, **mstyle(arm, big + (3 if arm == "BLX" else 0), 2.8), zorder=4)

    draw(ax, 15, 8)
    lab = {  # (text x, text y, ha)
        "BLX": (0.6, 0.36, "left"), "LXn": (5.3, 0.115, "left"), "BTD3": (10.2, 0.285, "left"),
        "TD3n": (10.2, 0.192, "left"), "RULE": (3.6, 0.445, "left"),
    }
    for arm, (tx, ty, ha) in lab.items():
        r = a.loc[arm]
        txt = f"{ARMS[arm]['label']}\nadj {fmt(r.adj)}" if arm != "RULE" else \
            f"{ARMS[arm]['label']}\n(comparator on the frontier)"
        ax.annotate(txt, (r.dsn, r.tc), (tx, ty), ha=ha, va="center", fontsize=15,
                    fontweight="bold" if arm == "BLX" else "normal", color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.1, shrinkA=4, shrinkB=9))
    ax.text(12.0, 0.408, "Optimised rule frontier\n(23 titration rules tuned on\ntraining patients)", fontsize=13.5,
            color=INK2, ha="left", va="top")
    ax.set_xlim(0, 16.3)
    ax.set_ylim(-0.18, 0.50)
    ax.set_xlabel("Severe neutropenia: mean days per patient with ANC < 0.5 × 10$^9$/L")
    ax.set_ylabel("Tumour control: −ln(SLD day 189 / SLD baseline)")
    handles = [Line2D([], [], **mstyle("BLX", 11)), Line2D([], [], **mstyle("LXn", 11)),
               Line2D([], [], marker="o", ms=6, mfc=LEX, mec=LEX, alpha=0.55, ls="none"),
               Line2D([], [], color=INK2, lw=2.2, marker="|", ms=10, mew=2.2),
               Line2D([], [], color=FRONT, lw=2.2, marker="o", ms=4.5)]
    ax.legend(handles, ["with Bayesian belief features (filled)", "without (open)", "individual training seeds",
                        "95% CI of severe-neutropenia days", "rule frontier"],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, handletextpad=0.6, columnspacing=1.6,
              fontsize=13)
    # zoom on the low-toxicity region (both lexicographic arms) with the matched-toxicity gaps
    ins = ax.inset_axes([0.60, 0.05, 0.38, 0.40])
    draw(ins, 12, 7)
    for arm in ("BLX", "LXn"):
        r = a.loc[arm]
        f = np.interp(r.dsn, fr.dsn, fr.tc)
        ins.plot([r.dsn, r.dsn], [f, r.tc], color=INK, lw=1.6, ls=(0, (2, 2)), zorder=5)
    ins.set_xlim(2.9, 4.9)
    ins.set_ylim(0.15, 0.31)
    ins.tick_params(labelsize=12)
    ins.set_title("low-toxicity region: dotted = adj (gap to frontier)", fontsize=12.5, fontweight="normal",
                  color=INK2, pad=4)
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
    ax.set_title("Held-out test cohort (ledger 12): 200 virtual patients × 4 neutrophil models\n"
                 "medium observation noise · 5 training seeds per learned arm", loc="left", fontsize=13,
                 fontweight="normal", color=MUTED, pad=14)
    return save(fig, "fig1_tradeoff_test_medium")


# ------------------------------------------------------------------------------------------------ figure 2
def fig_blx_vs_lxn() -> list[Path]:
    a, ps = arms("test_medium"), per_seed("test_medium")
    fig = plt.figure(figsize=(16, 10.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.9], hspace=0.55)
    top = gs[0].subgridspec(1, 4, wspace=0.42)
    bot = gs[1].subgridspec(1, 3, wspace=0.32)
    panels = (("tc", "Tumour control", 1.0, "tc", "contrast"),
              ("adj", "Matched-toxicity TC (adj)", 1.0, "adj", "contrast"),
              ("dsn", "Severe-neutropenia days", 1.0, "dsn", "contrast"),
              ("viol_share", "Over 10-day budget (%)", 100.0, "viol_share", "tox"))
    rng = np.random.default_rng(7)
    jit = rng.uniform(-0.09, 0.09, 5)
    for i, (m, title, k, cm, src) in enumerate(panels):
        ax = fig.add_subplot(top[0, i])
        for x, arm in enumerate(("LXn", "BLX")):
            s = ps[ps.arm == arm].sort_values("seed")
            ax.plot(x + 0.24 + jit, s[m] * k, **mstyle(arm, 8, 1.5), alpha=0.6)
            r = a.loc[arm]
            point = r[m] if m in r else r["viol_share"]
            lo, hi = r[f"{m}_lo"], r[f"{m}_hi"]
            ax.errorbar(x - 0.06, point * k, yerr=[[(point - lo) * k], [(hi - point) * k]], fmt="none",
                        ecolor=ARMS[arm]["color"], elinewidth=2.4, capsize=6, capthick=2.4)
            ax.plot(x - 0.06, point * k, **mstyle(arm, 14 if arm == "BLX" else 13, 2.6))
        ax.set_xticks([0, 1], ["LexTD3", "Bayesian\nLexTD3"])
        ax.get_xticklabels()[1].set_fontweight("bold")
        ax.set_xlim(-0.55, 1.6)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=15, loc="left", pad=30)
        c = contrast("test_medium", "BLX-LXn", cm) if src == "contrast" else tox("test_medium", "BLX-LXn", cm)
        nd = 1 if m == "dsn" else 3
        if m == "viol_share":
            txt = f"Δ {fmt(c.point * 100, 1)} pp  [{fmt(c.boot_lo95 * 100, 1)}, {fmt(c.boot_hi95 * 100, 1)}]"
        else:
            txt = f"Δ {fmt(c.point, nd)}  [{fmt(c.boot_lo95, nd)}, {fmt(c.boot_hi95, nd)}]"
        ax.text(0.0, 1.02, txt, transform=ax.transAxes, fontsize=13.5, color=INK2, ha="left", va="bottom")
        if m == "adj":
            ax.axhline(0, color=MUTED, lw=1.0)
    fig.text(0.0, 0.985, "A  Primary view: test cohort 12, medium noise  (points = 5 training seeds; bar = 95% "
             "hierarchical bootstrap CI; Δ = Bayesian LexTD3 − LexTD3 with 95% bootstrap CI)",
             fontsize=14, color=INK, ha="left", fontweight="bold")
    fig.text(0.0, 0.455, "B  Difference Bayesian LexTD3 − LexTD3 at every observation-noise level  (thick = "
             "bootstrap 95% CI, thin = seed-level t 95% CI)", fontsize=14, color=INK, ha="left", fontweight="bold")
    specs = (("adj", "Δ matched-toxicity TC (adj)", 1.0, "contrast", 0.05, "equivalence margin ±0.05"),
             ("dsn", "Δ severe-neutropenia days", 1.0, "contrast", 1.0, "toxicity margin +1.0 day"),
             ("viol_share", "Δ patients over budget (pp)", 100.0, "tox", 5.0, "toxicity margin +5 pp"))
    for j, (m, title, k, src, margin, mlab) in enumerate(specs):
        ax = fig.add_subplot(bot[0, j])
        for x, nz in enumerate(NOISES):
            view = f"test_{nz}"
            c = contrast(view, "BLX-LXn", m) if src == "contrast" else tox(view, "BLX-LXn", m)
            col = LEX
            ax.plot([x - 0.08, x - 0.08], [c.boot_lo95 * k, c.boot_hi95 * k], color=col, lw=5.5,
                    solid_capstyle="butt", alpha=0.9)
            ax.plot([x + 0.10, x + 0.10], [c.t_lo95 * k, c.t_hi95 * k], color=col, lw=1.8)
            ax.plot(x - 0.08, c.point * k, marker="o", ms=10, mfc=LEX, mec="white", mew=1.6, ls="none", zorder=5)
        ax.axhline(0, color=MUTED, lw=1.0)
        if m == "adj":
            ax.axhspan(-margin, margin, color=GREY_T, zorder=0)
        else:
            ax.axhline(margin, color=INK2, lw=1.4, ls=(0, (4, 3)))
        ax.text(1.0, 1.0, mlab, transform=ax.transAxes, fontsize=12.5, color=INK2, ha="right", va="bottom")
        ax.set_xticks(range(4), ["clean", "low", "medium\n(primary)", "high"])
        ax.get_xticklabels()[2].set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=15, loc="left", pad=22)
    return save(fig, "fig2_blx_vs_lexTD3")


# ------------------------------------------------------------------------------------------------ figure 3
def fig_toxicity() -> list[Path]:
    a, ps = arms("test_medium"), per_seed("test_medium")
    sg = pd.read_csv(REPORT / "subgroups_test_medium.csv")
    sens = sg[sg.subgroup == "sensitive"].set_index("arm")
    rows = episode_rows()
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.2)
    ys = {arm: len(ORDER) - 1 - i for i, arm in enumerate(ORDER)}

    def dotplot(ax, values, lo, hi, seeds, k, xlabel, title, ylabels=True):
        for arm in ORDER:
            y = ys[arm]
            if seeds is not None and arm != "RULE":
                s = seeds[seeds.arm == arm]
                ax.plot(s["v"] * k, np.full(len(s), y + 0.22), **mstyle(arm, 7, 1.3), alpha=0.6)
            if lo is not None and arm != "RULE":
                ax.plot([lo[arm] * k, hi[arm] * k], [y, y], color=ARMS[arm]["color"], lw=2.4)
                for e in (lo[arm], hi[arm]):
                    ax.plot([e * k, e * k], [y - 0.12, y + 0.12], color=ARMS[arm]["color"], lw=2.4)
            ax.plot(values[arm] * k, y, **mstyle(arm, 14 if arm == "BLX" else 12.5, 2.6))
            ax.text(0.985, y, f"{values[arm] * k:.1f}", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=14, color=INK, fontweight="bold" if arm == "BLX" else "normal")
        if ylabels:
            ax.set_yticks([ys[x] for x in ORDER], [ARMS[x]["label"] for x in ORDER])
            ax.get_yticklabels()[0].set_fontweight("bold")
        else:
            ax.set_yticks([ys[x] for x in ORDER], [""] * len(ORDER))
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=15.5, loc="left", pad=10)

    ax = fig.add_subplot(gs[0, 0])
    seeds = ps.assign(v=ps.dsn)[["arm", "v"]]
    dotplot(ax, a.dsn, a.dsn_lo, a.dsn_hi, seeds, 1.0, "mean days with ANC < 0.5 × 10$^9$/L",
            "A  Severe-neutropenia burden (all patients)")
    ax.set_xlim(0, 12.5)
    ax = fig.add_subplot(gs[0, 1])
    seeds = ps.assign(v=ps.viol_share)[["arm", "v"]]
    dotplot(ax, a.viol_share, a.viol_share_lo, a.viol_share_hi, seeds, 100.0, "% of patients with > 10 severe days",
            "B  Toxicity-budget violations (all patients)", ylabels=False)
    ax.set_xlim(0, 46)
    ax = fig.add_subplot(gs[1, 0])
    dotplot(ax, sens.viol_share, sens.viol_share_lo, sens.viol_share_hi, None, 100.0,
            "% of patients with > 10 severe days",
            f"C  Violations, drug-sensitive patients ({int(sens.n_rows.iloc[0])} of 800)")
    ax.set_xlim(0, 80)
    ax = fig.add_subplot(gs[1, 1])
    xs = np.linspace(0, 30, 241)
    for arm in ORDER[::-1]:
        d = np.sort(rows[rows.arm == arm].dsn_days.to_numpy())
        surv = 100.0 * (1.0 - np.searchsorted(d, xs, side="right") / len(d))
        st = ARMS[arm]
        ax.plot(xs, surv, color=st["color"], lw=3.4 if arm == "BLX" else 2.6,
                ls="-" if st["fill"] else (0, (5, 2.5)), label=st["label"], solid_capstyle="round")
    ax.axvline(10, color=INK2, lw=1.3, ls=(0, (2, 2)))
    ax.text(10.5, 60, "per-patient budget\n(10 days)", fontsize=13, color=INK2, va="top")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.set_xlabel("severe-neutropenia days (x)")
    ax.set_ylabel("% of patients with more than x days")
    ax.set_title("D  Per-patient burden distribution", fontsize=15.5, loc="left", pad=10)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper right", handlelength=2.6, fontsize=13)
    fig.text(0.0, 0.955, "Points = 5 training seeds; bar = 95% hierarchical bootstrap CI (patients × seeds). "
             "Drug-sensitive = more than 10 severe days under fixed 100 mg/m² dosing (same patient and model). "
             "D pools seeds.", fontsize=12.5, color=MUTED, ha="left")
    cohort_note(fig, y=0.975)
    return save(fig, "fig3_neutropenia_burden")


# ------------------------------------------------------------------------------------------------ figure 4
def fig_forest() -> list[Path]:
    t = pd.read_csv(REPORT / "contrasts_test_medium.csv")
    t = t[t.metric == "adj"].drop_duplicates("contrast").set_index("contrast")
    rows = [("H1", "BLX-LXn", "Bayesian LexTD3 − LexTD3", True), ("H2", "BLX-BTD3", "Bayesian LexTD3 − Bayesian TD3",
                                                                    True),
            ("H3", "BTD3-TD3n", "Bayesian TD3 − TD3", True), ("H4", "BLX-RULE", "Bayesian LexTD3 − optimised rule",
                                                             True),
            ("", "LXn-RULE", "LexTD3 − optimised rule", False), ("", "BLX-TD3n", "Bayesian LexTD3 − TD3", False)]
    fig, ax = plt.subplots(figsize=(13.5, 6.9))
    ypos = [7.0, 6.0, 5.0, 4.0, 1.9, 0.9]
    ax.axvspan(-0.05, 0.05, color=GREY_T, zorder=0)
    ax.axvline(0, color=MUTED, lw=1.1, zorder=1)
    for (h, c, name, conf), y in zip(rows, ypos):
        r = t.loc[c]
        blo, bhi = (r.boot_lo_adj, r.boot_hi_adj) if conf else (r.boot_lo95, r.boot_hi95)
        tlo, thi = (r.t_lo_adj, r.t_hi_adj) if conf else (r.t_lo95, r.t_hi95)
        col = LEX if c.startswith("BLX") else INK2
        ax.plot([blo, bhi], [y + 0.13, y + 0.13], color=col, lw=6, solid_capstyle="butt", alpha=0.9, zorder=2)
        ax.plot([tlo, thi], [y - 0.15, y - 0.15], color=col, lw=2.0, zorder=2)
        ax.plot(r.point, y + 0.13, marker="o", ms=11, mfc=col, mec="white", mew=1.8, zorder=3)
        lab = f"{h}  {name}" if h else name
        ax.text(-0.30, y, lab, ha="left", va="center", fontsize=15, color=INK,
                fontweight="bold" if c == "BLX-LXn" else "normal")
        dec = r.decision
        ax.text(0.275, y, f"{fmt(r.point)}", ha="left", va="center", fontsize=15, color=INK)
        ax.text(0.335, y, dec, ha="left", va="center", fontsize=15, color=INK,
                fontweight="bold" if dec in ("superior", "equivalent", "inferior") else "normal")
    ax.text(-0.30, 7.85, "Confirmatory family (Bonferroni, m = 4; intervals at 98.75%)", fontsize=14.5,
            fontweight="bold", color=INK, va="center")
    ax.text(-0.30, 2.75, "Secondary (95% intervals, no multiplicity correction)", fontsize=14.5, fontweight="bold",
            color=INK, va="center")
    ax.text(0.275, 7.85, "Δ adj", fontsize=14.5, fontweight="bold", color=INK, va="center")
    ax.text(0.335, 7.85, "pre-registered call", fontsize=14.5, fontweight="bold", color=INK, va="center")
    ax.set_xlim(-0.30, 0.45)
    ax.set_ylim(0.2, 8.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ticks = np.round(np.arange(-0.10, 0.251, 0.05), 2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(v, 2) if abs(v) > 1e-9 else "0" for v in ticks])
    ax.spines["bottom"].set_bounds(-0.10, 0.25)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    for gx in ax.get_xgridlines():
        gx.set_clip_on(True)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)", labelpad=8)
    ax.xaxis.set_label_coords((0.075 + 0.30) / 0.75, -0.075)
    handles = [Line2D([], [], color=INK2, lw=6), Line2D([], [], color=INK2, lw=2.0),
               plt.Rectangle((0, 0), 1, 1, color=GREY_T), Line2D([], [], color=LEX, lw=6)]
    ax.legend(handles, ["hierarchical bootstrap (patients × seeds)", "seed-level t", "equivalence margin ±0.05",
                        "contrast involving Bayesian LexTD3"],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=13.5, handlelength=2.2,
              columnspacing=2.0)
    fig.text(0.0, 1.0, COHORT + "\nCall: superior / inferior only if both intervals exclude 0 on the same side; "
             "equivalent if both equivalence intervals lie within ±0.05.", fontsize=12.5, color=MUTED, ha="left",
             va="bottom")
    return save(fig, "fig4_contrast_forest")


# ------------------------------------------------------------------------------------------------ diagrams
def _box(ax, x, y, w, h, fc, ec, lw=1.8, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=2))


def _arrow(ax, p, q, color=INK2, lw=2.0, style="-|>", rad=0.0, ms=18):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=3,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def _text(ax, x, y, s, size=14, weight="normal", color=INK, ha="left", va="top", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, zorder=4, linespacing=1.35, **kw)


def _canvas(w=17, h=10, xmax=100, ymax=60):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def fig_architecture() -> list[Path]:
    fig, ax = _canvas(17.5, 11.2, 100, 66)
    _text(ax, 0, 65.6, "Bayesian LexTD3: measured observations + particle-filter belief → lexicographic TD3",
          size=19, weight="bold")
    _text(ax, 0, 62.6, "Source: src/oncorl/v2rl/contrib/bayeslex/ (belief.py, policy.py, learners.py) and the "
          "frozen lexicographic learner src/oncorl/v2rl/contrib/anc_first/learner.py", size=12.5, color=MUTED)

    # dose / clinic strip (top) closing the loop
    _box(ax, 8, 55.2, 89, 3.8, "white", RULEC, lw=1.5, r=0.8)
    _text(ax, 52.5, 57.1, "dose sent to the clinic: held if measured ANC < 1.5 × 10$^9$/L or dose < 5 mg/m²; "
          "next visit after 21 days (7 after a hold)", 12.5, color=INK, ha="center", va="center")
    _arrow(ax, (8.5, 55.2), (8.5, 54), color=INK2)

    # patient + measured view
    _box(ax, 0, 35, 17, 19, GREY_T, RULEC)
    _text(ax, 1.2, 52.6, "Virtual patient", 16, "bold")
    _text(ax, 1.2, 49.3, "hidden PK, neutrophil\nand tumour state\n(never observed by\nthe agent)", 13, color=INK2)
    _text(ax, 1.2, 40.6, "mechanistic model:\nsee the environment\nfigure", 12, color=MUTED, style="italic")
    _box(ax, 0, 14, 17, 16.5, "white", RULEC)
    _text(ax, 1.2, 29.1, "Measured-only view", 15.5, "bold")
    _text(ax, 1.2, 25.8, "• ANC lab draws (visit,\n   days 7 and 14)\n• tumour scans (SLD)\n• the clinic's dosing\n"
          "   record", 13, color=INK2)
    _arrow(ax, (8.5, 35), (8.5, 30.5))
    _text(ax, 9.3, 34.2, "noisy,\nmissing", 11.5, color=MUTED)

    # base features
    _box(ax, 22, 41, 27, 13, "white", INK2)
    _text(ax, 23.2, 52.6, "Measured features (27)", 16, "bold")
    _text(ax, 23.2, 49.2, "dosing history (7) · tumour scans (8)\n· ANC labs and nadirs (12)", 13, color=INK2)
    _text(ax, 23.2, 44.4, "unchanged from noise-aware LexTD3", 12.5, color=MUTED, style="italic")

    # belief module
    _box(ax, 22, 3, 27, 35, BEL_T, "#1baf7a", lw=2.2)
    _text(ax, 23.2, 36.6, "Bayesian belief (particle filter)", 16, "bold")
    _text(ax, 23.2, 33.3,
          "• prior: 1,000 particles = 250 training\n   patients × 4 published neutrophil models\n"
          "• reset for every patient; in training the\n   patient's own particles are excluded\n"
          "• causal update at each visit: weights\n   scaled by the likelihood of measured\n"
          "   ANC (σ 0.20) and scans (σ 0.205)\n• resample when ESS < 500", 12.5, color=INK2)
    _text(ax, 23.2, 15.4, "16 belief features", 14, "bold")
    _text(ax, 23.2, 12.8,
          "next-course nadir and severe days if\ndosed at 25 / 50 / 75 / 100 mg/m² (8)\n"
          "uncertainty · sensitivity · P(tolerant) ·\ntumour response · accrued severe days ·\n"
          "budget left · effective sample size (8)", 12.5, color=INK2)
    _arrow(ax, (17, 22), (22, 22))
    _arrow(ax, (17, 26), (22, 46))

    # concat
    ax.add_patch(plt.Circle((54.2, 33), 2.6, fc="white", ec=INK2, lw=2.0, zorder=3))
    _text(ax, 54.2, 33.2, "+", 20, "bold", ha="center", va="center")
    _text(ax, 54.2, 29.6, "43-feature\nobservation", 12.5, color=INK2, ha="center")
    _arrow(ax, (49, 44), (52.4, 34.9))
    _arrow(ax, (49, 33), (51.6, 33))
    _arrow(ax, (56.8, 33), (60, 33))

    # learner
    _box(ax, 60, 3, 40, 51, LEX_T, LEX, lw=2.2)
    _text(ax, 61.4, 52.8, "Lexicographic TD3 learner", 16, "bold")
    _text(ax, 61.4, 50.0, "frozen champion design; actor sees o,\ncritics see (o, a)", 12.5, color=MUTED)
    _box(ax, 81, 36.5, 16.5, 10, "white", LEX)
    _text(ax, 82, 45.4, "Actor π(o)", 14, "bold")
    _text(ax, 82, 42.3, "MLP 256-256, tanh\ndose = ½(u + 1) × 100\nmg/m²", 12.5, color=INK2)
    _box(ax, 62.5, 36.5, 16.5, 10, "white", LEX)
    _text(ax, 63.5, 45.4, "Past-toxicity net $\\hat{P}$(o)", 14, "bold")
    _text(ax, 63.5, 42.3, "MLP 64-64: severe\nweeks accrued so far", 12.5, color=INK2)
    _box(ax, 62.5, 24, 16.5, 10, "white", LEX)
    _text(ax, 63.5, 32.9, "Tumour critics", 14, "bold")
    _text(ax, 63.5, 29.8, "twin Q$_T$(o, a), 256-256\ntarget: min of twins", 12.5, color=INK2)
    _box(ax, 81, 24, 16.5, 10, "white", LEX)
    _text(ax, 82, 32.9, "Toxicity critics", 14, "bold")
    _text(ax, 82, 29.8, "twin Q$_C$(o, a), 256-256\ntarget: max of twins", 12.5, color=INK2)
    _box(ax, 62.5, 9.5, 35, 12, "white", INK2, lw=2.0)
    _text(ax, 63.5, 20.3, "Lexicographic actor update (per state)", 14, "bold")
    _text(ax, 63.5, 17.2, "predicted final severe days  $\\hat{D}$ = $\\hat{P}$(o) + max Q$_C$(o, π(o))\n"
          "if $\\hat{D}$ > B (10 days): lower toxicity, descend Q$_C$\n"
          "otherwise: raise tumour control, ascend Q$_T$", 12.5, color=INK2)
    _arrow(ax, (70.75, 24), (70.75, 21.5))
    _arrow(ax, (89.25, 24), (89.25, 21.5))
    # P-hat enters the gate only (right margin), the gradient updates the actor (left margin)
    ax.plot([62.5, 61.2, 61.2], [41.5, 41.5, 15.5], color=INK2, lw=2.0, zorder=3, solid_capstyle="round")
    _arrow(ax, (61.2, 15.5), (62.5, 15.5))
    ax.plot([97.5, 98.9, 98.9], [15.5, 15.5, 41.5], color=LEX, lw=2.0, zorder=3, solid_capstyle="round")
    _arrow(ax, (98.9, 41.5), (97.5, 41.5), color=LEX)
    _text(ax, 63.5, 7.6, "training: 3,000 episodes × 5 seeds, observation-noise mixture;\n"
          "checkpoint chosen on validation patients 0-24 (PLS rule)", 12, color=MUTED)
    _arrow(ax, (89.25, 46.5), (89.25, 55.2), color=INK2)
    return save(fig, "fig5_architecture_bayesian_lextd3")


def fig_environment() -> list[Path]:
    fig, ax = _canvas(17.5, 10.8, 100, 62)
    _text(ax, 0, 61.6, "Mechanistic virtual patient: docetaxel pharmacokinetics, neutrophils and tumour growth",
          size=19, weight="bold")
    _text(ax, 0, 58.6, "Source: src/oncorl/pmx/ (simulator unmodified) and the visit-based environment "
          "src/oncorl/v2rl/env.py · published models combined for research; not clinically validated",
          size=12.5, color=MUTED)
    # population
    _box(ax, 0, 31, 19, 24, GREY_T, RULEC)
    _text(ax, 1.2, 53.6, "Virtual population", 16, "bold")
    _text(ax, 1.2, 50.3, "patient parameters for\nevery model; log-normal\nrandom effects (published\nvariances):\n"
          "• PK: CL, V1\n• neutrophils: baseline,\n   MTT, slope\n• tumour: growth, drug\n   effect, λ, k$_{KPD}$",
          12.5, color=INK2)
    _box(ax, 0, 12, 19, 15, "white", RULEC)
    _text(ax, 1.2, 25.6, "4 neutrophil models", 15, "bold")
    _text(ax, 1.2, 22.4, "Hansson 2010 · Friberg 2002\nKloft 2006 · Ozawa 2007\n(each patient is simulated\n"
          "under all four)", 12.5, color=INK2)
    # dose
    _box(ax, 23.5, 40.5, 15, 11, "white", LEX, lw=2.2)
    _text(ax, 31, 50.0, "Docetaxel dose", 14.5, "bold", ha="center")
    _text(ax, 31, 47.0, "0-100 mg/m², 1-h\ninfusion, set by the\npolicy at each visit", 12, color=INK2, ha="center")
    # PK
    _box(ax, 42, 42, 21, 9, "white", INK2)
    _text(ax, 52.5, 49.2, "3-compartment PK", 14.5, "bold", ha="center")
    _text(ax, 52.5, 46.2, "Ozawa 2007 · plasma C(t)\nsolved exactly", 12.5, color=INK2, ha="center")
    _arrow(ax, (38.5, 46.5), (42, 46.5))
    # Friberg chain
    _box(ax, 42, 18, 56, 19.5, "#fbf3e6", "#c98500", lw=2.0)
    _text(ax, 57, 36.2, "Myelosuppression (Friberg-type)", 14.5, "bold")
    _text(ax, 57, 33.6, "drug effect E = slope · C(t) on proliferating cells", 12, color=INK2)
    names = ["Prol", "Tr1", "Tr2", "Tr3", "Circ\n(ANC)"]
    xs = [45, 54.5, 64, 73.5, 83]
    for nm, x in zip(names, xs):
        w = 7.4 if nm != names[-1] else 11
        _box(ax, x, 24.5, w, 6.5, "white", "#c98500", lw=1.6, r=0.8)
        _text(ax, x + w / 2, 27.75, nm, 13, "bold", ha="center", va="center")
    for a_, b_ in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a_ + 7.4, 27.75), (b_, 27.75), lw=1.6, ms=14)
    _arrow(ax, (88.5, 24.5), (48.7, 24.5), color="#c98500", rad=-0.13, lw=1.6, ms=14)
    _text(ax, 68.6, 21.2, "feedback (Circ$_0$ / Circ)$^{γ}$", 12, color=INK2, ha="center")
    _arrow(ax, (48.7, 42), (48.7, 31), color=INK2)
    # tumour
    _box(ax, 67, 42, 31, 9, "white", INK2)
    _text(ax, 82.5, 49.2, "Lesion growth inhibition", 14.5, "bold", ha="center")
    _text(ax, 82.5, 46.2, "Krishnan 2021 K-PD: dLD/dt = k$_{grow}$·LD\n− k$_{drug}$·A(t)·e$^{−λτ}$·LD",
          12, color=INK2, ha="center")
    _arrow(ax, (31, 51.5), (82.5, 51), color=INK2, rad=-0.16)
    # neutrophil models feed the myelosuppression model; population parameters feed every model
    _arrow(ax, (19, 20), (42, 22), color=INK2)
    # observation layer (right) and clinic rules (left)
    _box(ax, 50, 2.5, 48, 13.5, "white", RULEC)
    _text(ax, 51.2, 14.8, "Observation layer (dynamics never perturbed)", 14.5, "bold")
    _text(ax, 51.2, 11.8, "ANC labs at each visit and days 7, 14: true × exp(σ$_{ANC}$·ε)\n"
          "scans at baseline, weeks 9, 18, 27: each lesion × exp(σ$_{scan}$·ε)\n"
          "medium noise: σ$_{scan}$ 0.205 (published residual), σ$_{ANC}$ 0.20;\n"
          "10% of interim labs and 5% of scans missing → measured-only view", 12, color=INK2)
    _arrow(ax, (93, 24.5), (93, 16), color=INK2)
    ax.plot([98, 99.3, 99.3], [46.5, 46.5, 9.5], color=INK2, lw=2.0, zorder=3, solid_capstyle="round")
    _arrow(ax, (99.3, 9.5), (98, 9.5))
    _box(ax, 22, 2.5, 24, 13.5, LEX_T, LEX, lw=2.0)
    _text(ax, 23.2, 14.8, "Clinic rules and outcomes", 14.5, "bold")
    _text(ax, 23.2, 11.8, "dose → next visit in 21 days;\nhold → recheck in 7 days\n"
          "mandatory hold if measured\nANC < 1.5 × 10$^9$/L · outcome\non day 189: TC, DSN", 12, color=INK2)
    _arrow(ax, (50, 9.5), (46, 9.5), color=INK2)
    ax.text(0, 0.0, "TC = −ln(SLD day 189 / SLD baseline) · DSN = days with ANC < 0.5 × 10$^9$/L (6-hour "
            "resolution) · per-patient toxicity budget: DSN ≤ 10 days", fontsize=12.5, color=MUTED, ha="left",
            va="bottom")
    return save(fig, "fig6_virtual_patient_environment")


def main() -> int:
    made = []
    for f in (fig_tradeoff, fig_blx_vs_lxn, fig_toxicity, fig_forest, fig_architecture, fig_environment):
        made += f()
        print("wrote", f.__name__)
    for p in made:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
