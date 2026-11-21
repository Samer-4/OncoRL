#!/usr/bin/env python
"""Supplementary tables and figures for the structured-critic comparison (research only; simulated patients).

    python scripts/v2rl_structured_supplement.py --eval results/v2rl/structured_critic/online/eval \
        --out results/v2rl/structured_critic/online/report

Descriptive; reads saved evaluation rows only (no simulation, no training, no new patients).
1. behaviour.csv: per arm and seed (validation 100-199; best.pt and last.pt; clean and medium): mean administered
   dose, share of administered doses >= 99 mg/m^2 (ceiling), share of requests < 5 mg/m^2, ANC-forced and requested
   holds per 100 visits, mean cumulative dose, and individualisation = within-ANC-model Spearman correlation of the
   cumulative dose with susceptibility (averaged over the four ANC models; negative = less drug for more susceptible
   patients).
2. dose_by_window.csv: per 21-day treatment window, administered dose, requested (one-week delays) and forced holds
   per patient, and the share of administered doses >= 99 mg/m^2 (clean, best.pt).
3. subgroups.csv: susceptibility thirds (analysis label only: DSN under fixed 100 mg/m^2 on the same patient x ANC
   model, clean; never a policy input) and ANC models. Arm levels and the paired contrasts A2-A1, C2-C1, C2-A2 with
   the primary analysis' two intervals (scripts/v2rl_bounded_stats.py unchanged; frontier recomputed in the subgroup).
4. secondary_toxicity.csv: prolonged severe neutropenia, ANC nadir, longest severe run, cumulative dose, doses,
   requested holds (each a one-week delay) and visits per patient; levels and contrasts with both intervals.
5. Figures: fig_frontier.png, fig_seed_adj.png, fig_contrasts.png, fig_dose_by_window.png.
   Encoding: hue = algorithm family (validated categorical slots 1-2: TD3 blue, coordinated MATD3 orange); fill and
   line style = critic (hollow / dashed = original, filled / solid = structured); every arm is direct-labelled.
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
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_bounded_stats as S  # noqa: E402
import v2rl_structured_report as R  # noqa: E402

KEY = S.KEY
ORDER = ("A1", "A2", "C1", "C2")
HUE = {"A": "#2a78d6", "C": "#eb6834"}
INK, INK2, GRID, SURFACE, RULE_C = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#52514e"
SHORT = {"A1": "TD3", "A2": "TD3 + structured", "C1": "coord. MATD3", "C2": "coord. MATD3 + structured",
         "D": "titrate-κ10 rule"}
SUB_CONTRASTS = (("A2", "A1"), ("C2", "C1"), ("C2", "A2"))


def _style() -> None:
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round"})


def _fam(L: str) -> str:
    return L[0]


def _structured(L: str) -> bool:
    return L.endswith("2")


def susceptibility(ep: pd.DataFrame, source: str = "report") -> pd.DataFrame:
    f = ep[(ep.source == source) & (ep.noise == "clean") & (ep.group == "fixed_100")].set_index(KEY).dsn_days
    if f.index.duplicated().any():
        raise ValueError("fixed_100 has duplicate patient x ANC model rows")
    return pd.DataFrame({"susc_dsn": f, "third": pd.qcut(f.rank(method="first"), 3, labels=["zero-tox", "mid", "high"])})


def _held(v: pd.DataFrame) -> np.ndarray:
    h = v.held
    return (h.astype(str).str.lower() == "true").to_numpy() if h.dtype != bool else h.to_numpy()


def behaviour(ep: pd.DataFrame, vis: pd.DataFrame, su: pd.DataFrame) -> pd.DataFrame:
    groups = {**R.ARMS, "D": S.RULE}
    rows = []
    for ckpt in ("best", "last"):
        for L, g in groups.items():
            if ckpt == "last" and L == "D":
                continue
            gg = g if ckpt == "best" else f"{g}@last"
            for noise in ("clean", "medium"):
                v = vis[(vis.group == gg) & (vis.source == "report") & (vis.noise == noise)]
                e = ep[(ep.group == gg) & (ep.source == "report") & (ep.noise == noise)].join(su, on=KEY)
                if v.empty or e.empty:
                    raise ValueError(f"no evaluation rows for {L} {ckpt} {noise}")
                for pol, vv in v.groupby("policy"):
                    held = _held(vv)
                    given = vv.dose.to_numpy()[~held]
                    ee = e[e.policy == pol]
                    rho = [stats.spearmanr(x.cum_dose, x.susc_dsn).statistic for _, x in ee.groupby("anc_set")]
                    rows.append({"arm": L, "ckpt": ckpt, "noise": noise, "policy": pol,
                                 "seed": int(ee.seed.iloc[0]), "episodes": len(ee), "visits": len(vv),
                                 "mean_dose_given": float(given.mean()),
                                 "share_doses_ge99": float((given >= 99).mean()),
                                 "share_requests_below_5": float((vv.request < 5).mean()),
                                 "forced_holds_per_100_visits": 100 * float((vv.hold_reason == "anc_below_threshold").mean()),
                                 "requested_holds_per_100_visits": 100 * float((vv.hold_reason == "below_min_dose").mean()),
                                 "mean_cum_dose": float(ee.cum_dose.mean()), "mean_dsn": float(ee.dsn_days.mean()),
                                 "mean_tc": float(ee.tumour_control.mean()),
                                 "individualisation_rho": float(np.mean(rho))})
    return pd.DataFrame(rows)


def dose_by_window(vis: pd.DataFrame) -> pd.DataFrame:
    """Per 21-day treatment window (decision visits fall in days 0-167; a held visit is re-scheduled 7 days later, so visit numbers are not
    comparable courses across schedules): mean administered dose per patient, requested holds (one-week delays) and
    ANC-forced holds per patient, and the share of administered doses >= 99 mg/m^2 (clean, best.pt, seeds pooled)."""
    groups = {**R.ARMS, "D": S.RULE}
    key = ["policy", "patient_id", "anc_set"]
    rows = []
    for L, g in groups.items():
        v = vis[(vis.group == g) & (vis.source == "report") & (vis.noise == "clean")]
        held = _held(v)
        d = v.assign(given=np.where(held, 0.0, v.dose), requested=(v.hold_reason == "below_min_dose").astype(float),
                     forced=(v.hold_reason == "anc_below_threshold").astype(float),
                     ceiling=((~held) & (v.dose >= 99)).astype(float), n_given=(~held).astype(float),
                     window=(v.visit_day // 21).astype(int))
        n_ep = d.groupby(key).ngroups
        d = d[d.window <= 8]
        per = d.groupby(key + ["window"])[["given", "requested", "forced", "ceiling", "n_given"]].sum()
        per = per.unstack("window", fill_value=0.0).stack("window", dropna=False).fillna(0.0)
        if per.index.droplevel("window").nunique() != n_ep:
            raise ValueError(f"{L}: an episode has no visit in days 0-188")
        m = per.groupby("window").sum() / n_ep
        for w, r in m.iterrows():
            rows.append({"arm": L, "window": int(w) + 1, "days": f"{21 * int(w)}-{21 * int(w) + 20}",
                         "dose_per_patient": float(r.given), "requested_holds_per_patient": float(r.requested),
                         "forced_holds_per_patient": float(r.forced), "doses_per_patient": float(r.n_given),
                         "share_given_ge99": float(r.ceiling / r.n_given) if r.n_given > 0 else np.nan})
    return pd.DataFrame(rows)


def subgroups(ep: pd.DataFrame, su: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    e = ep[(ep.source == "report") & (ep.noise == "clean")].join(su, on=KEY)
    saved = S.CONTRASTS
    S.CONTRASTS = SUB_CONTRASTS
    out = []
    try:
        cuts = [("susceptibility", t, e[e.third == t]) for t in ("zero-tox", "mid", "high")]
        cuts += [("anc_model", m, e[e.anc_set == m]) for m in sorted(e.anc_set.unique())]
        for kind, val, ee in cuts:
            p = R.panel(ee, "report", "clean", "best", R.ARMS)
            with np.errstate(invalid="ignore", divide="ignore"):
                at, ct = S.arm_table(p, n_boot), S.contrast_table(p, n_boot)
            n_rows = len(p.index)
            # matched-toxicity adj needs a frontier with DSN spread; e.g. in the zero-toxicity third every titration
            # rule has DSN ~ 0, so adj is undefined there and only tc / dsn / cumulative dose are compared
            rule_dsn = [ds.mean() for _, ds in p.rules.values()]
            degenerate = (max(rule_dsn) - min(rule_dsn)) < 0.5
            if degenerate:
                at[["adj", "adj_lo", "adj_hi"]] = np.nan
                at["supported"] = False
                ct.loc[ct.metric == "adj", ["point", "boot_lo", "boot_hi", "t_lo", "t_hi"]] = np.nan
            groups = {**R.ARMS, "D": S.RULE}
            for r in at.to_dict("records"):
                cum = float(ee[ee.group == groups[r["arm"]]].cum_dose.mean())
                out.append({"kind": kind, "subgroup": val, "rows": n_rows, "row_type": "arm", "label": r["arm"],
                            "metric": "levels", **{k: r[k] for k in ("tc", "dsn", "adj", "adj_lo", "adj_hi",
                                                                      "supported")}, "cum_dose": cum})
            for r in ct.to_dict("records"):
                undefined = not np.isfinite(r["point"])  # degenerate frontier, or an arm's DSN outside its support
                out.append({"kind": kind, "subgroup": val, "rows": n_rows, "row_type": "contrast",
                            "label": r["contrast"], "metric": r["metric"], "point": r["point"],
                            "boot_lo": np.nan if undefined else r["boot_lo"],
                            "boot_hi": np.nan if undefined else r["boot_hi"], "t_lo": r["t_lo"], "t_hi": r["t_hi"],
                            "called": ("undefined (degenerate frontier)" if degenerate else
                                       "undefined (DSN outside the subgroup frontier)") if undefined else r["called"],
                            "rule_dsn_span": max(rule_dsn) - min(rule_dsn)})
    finally:
        S.CONTRASTS = saved
    return pd.DataFrame(out)


SECONDARY = ("prolonged_severe", "anc_nadir", "longest_severe_run_days", "cum_dose", "n_doses", "requested_holds",
             "n_visits")
SEC_PAIRS = (("A2", "A1"), ("C2", "C1"), ("C2", "A2"), ("A2", "D"), ("C2", "D"), ("A1", "D"), ("C1", "D"))


def secondary(ep: pd.DataFrame, n_boot: int, seed: int = 20261116) -> pd.DataFrame:
    """Secondary toxicity and schedule measures (validation 100-199, clean, best.pt): levels and contrasts with the
    primary analysis' two intervals (hierarchical bootstrap: patients, seeds paired within family; seed-level t:
    paired over seeds, or one-sample against the rule). Not covered by the matched-toxicity endpoint, which uses DSN."""
    e = ep[(ep.source == "report") & (ep.noise == "clean")]
    groups = {**R.ARMS, "D": S.RULE}
    idx = e[e.group == S.RULE].set_index(KEY).sort_index().index
    M = {}
    for L, g in groups.items():
        x = e[e.group == g].assign(**{m: lambda d, m=m: d[m].astype(float) for m in SECONDARY})
        if L == "D":
            M[L] = {m: x.set_index(KEY).reindex(idx)[m].to_numpy(float)[:, None] for m in SECONDARY}
        else:
            M[L] = {m: x.pivot_table(index=KEY, columns="seed", values=m).reindex(idx).to_numpy(float)
                    for m in SECONDARY}
        if any(np.isnan(v).any() for v in M[L].values()):
            raise ValueError(f"{L} does not cover every patient x seed")
    pats = idx.get_level_values(0)
    clusters = [np.flatnonzero(pats == q) for q in pd.unique(pats)]
    rng = np.random.default_rng(seed)
    reps = {(x, y, m): [] for x, y in SEC_PAIRS for m in SECONDARY}
    for _ in range(n_boot):
        rows = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        sa, sc = rng.integers(0, 5, 5), rng.integers(0, 5, 5)
        sel = {"A1": sa, "A2": sa, "C1": sc, "C2": sc, "D": np.array([0])}
        lev = {L: {m: M[L][m][rows][:, sel[L]].mean() for m in SECONDARY} for L in M}
        for x, y, m in reps:
            reps[(x, y, m)].append(lev[x][m] - lev[y][m])
    out = []
    for L in M:
        for m in SECONDARY:
            ps = M[L][m].mean(0)
            out.append({"row": L, "metric": m, "point": float(M[L][m].mean()),
                        "per_seed": " ".join(f"{v:.3f}" for v in ps) if L != "D" else ""})
    for x, y, m in reps:
        a = M[x][m].mean(0)
        if y == "D":
            d = a - M[y][m].mean()
        else:
            d = a - M[y][m].mean(0)  # same seed index = paired within the family
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        lo, hi = np.percentile(reps[(x, y, m)], [2.5, 97.5])
        point = float(M[x][m].mean() - M[y][m].mean())
        excl = (lo > 0 or hi < 0) and (d.mean() - h > 0 or d.mean() + h < 0)
        out.append({"row": f"{x}-{y}", "metric": m, "point": point, "boot_lo": lo, "boot_hi": hi,
                    "t_lo": d.mean() - h, "t_hi": d.mean() + h,
                    "called": ("higher" if point > 0 else "lower") if excl else "no detectable difference"})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ figures
def _marker(L: str, size: float, **kw) -> dict:
    c = HUE[_fam(L)]
    return dict(s=size, facecolor=c if _structured(L) else SURFACE, edgecolor=c, linewidth=1.8, **kw)


def fig_frontier(p: S.Panel, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    pts = sorted([(tc.mean(), ds.mean(), r) for r, (tc, ds) in p.rules.items()], key=lambda x: x[1])
    ax.plot([x[1] for x in pts], [x[0] for x in pts], color=RULE_C, lw=1.5, zorder=1,
            label="tuned titration rules (κ = 5, 10, 15, 20)")
    for tc, ds, r in pts:
        ax.scatter(ds, tc, s=30, color=RULE_C, edgecolor=SURFACE, linewidth=1.5, zorder=2)
        ax.annotate(r.replace("tuned_titrate_k", "κ"), (ds, tc), textcoords="offset points", xytext=(4, -11),
                    color=INK2, fontsize=8)
    ps, m = p.per_seed(), p.metrics()
    for L in ORDER:
        if L not in p.arms:
            continue
        d = ps[L]
        ax.scatter(d.dsn, d.tc, alpha=0.55, zorder=3, **_marker(L, 26))
        ax.scatter(m[f"{L}:dsn"], m[f"{L}:tc"], zorder=4, label=f"{L}: {SHORT[L]} (seeds, mean)", **_marker(L, 95))
        dx, dy, ha = {"A1": (9, -12, "left"), "A2": (-9, -12, "right"), "C1": (-9, 6, "right"),
                      "C2": (9, 6, "left")}[L]  # four directions: the arm means can sit close together
        ax.annotate(L, (m[f"{L}:dsn"], m[f"{L}:tc"]), textcoords="offset points", xytext=(dx, dy), ha=ha, color=INK,
                    fontsize=9, fontweight="bold", zorder=5, path_effects=[pe.withStroke(linewidth=3, foreground=SURFACE)])
    ax.axvline(10.0, color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("mean days of severe neutropenia (DSN)")
    ax.set_ylabel("mean tumour control (−log SLD₁₈₉/SLD₀)")
    ax.set_title("Tumour control vs toxicity, validation patients 100–199, clean, best.pt (simulation)\n"
                 "hue = algorithm; hollow = original critic, filled = structured critic", fontsize=8, loc="left")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_frontier.png", dpi=160)
    plt.close(fig)


def fig_seed_adj(p: S.Panel, out: Path) -> None:
    ps = p.per_seed()
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    xs = {L: i for i, L in enumerate(ORDER)}
    jit = lambda s: (int(s) - 2) * 0.06  # noqa: E731  (seed-specific offset keeps tied seeds apart)
    for fam, (a, b) in {"A": ("A1", "A2"), "C": ("C1", "C2")}.items():
        da, db = ps[a].set_index("seed").adj, ps[b].set_index("seed").adj
        for s in da.index.intersection(db.index):  # seeds are paired within an algorithm family
            ax.plot([xs[a] + jit(s), xs[b] + jit(s)], [da[s], db[s]], color=HUE[fam], lw=0.9, alpha=0.45, zorder=1)
    for L in ORDER:
        d = ps[L]
        x = xs[L] + np.array([jit(s) for s in d.seed])
        ax.scatter(x, d.adj, zorder=3, **_marker(L, 40))
        ax.hlines(d.adj.mean(), xs[L] - 0.25, xs[L] + 0.25, color=INK, lw=2.0, zorder=2)
        for xx, s, a in zip(x, d.seed, d.adj):
            ax.annotate(str(s), (xx, a), textcoords="offset points", xytext=(5, -3), fontsize=6, color=INK2,
                        zorder=4, path_effects=[pe.withStroke(linewidth=2.5, foreground=SURFACE)])
    ax.axhline(0, color=RULE_C, lw=1.2)  # named in the title: an in-plot label can collide with seed markers
    ax.set_xticks(range(len(ORDER)), [f"{L}\n{SHORT[L]}" for L in ORDER], fontsize=7)
    ax.set_ylabel("matched-toxicity tumour control (adj)")
    ax.set_title("Every seed, validation 100–199, clean, best.pt (bar = mean; label = seed; grey line =\n"
                 "titrate-κ10 rule, adj = 0; thin lines join the same seed of original and structured)", fontsize=8,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_seed_adj.png", dpi=160)
    plt.close(fig)


def fig_contrasts(ct: pd.DataFrame, inter: dict, out: Path) -> None:
    c = ct[ct.metric == "adj"].reset_index(drop=True)
    c = pd.concat([c, pd.DataFrame([{"contrast": "(C2-C1)-(A2-A1)", "point": inter["point"],
                                     "boot_lo": inter["boot_lo"], "boot_hi": inter["boot_hi"],
                                     "t_lo": inter["t_lo"], "t_hi": inter["t_hi"], "called": inter["called"]}])],
                  ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(c) + 1.3))
    y = np.arange(len(c))[::-1]
    ax.axvline(0, color=INK2, lw=1.0)
    ax.hlines(y + 0.12, c.boot_lo, c.boot_hi, color=INK, lw=3.0, label="hierarchical bootstrap 95%")
    ax.hlines(y - 0.12, c.t_lo, c.t_hi, color=INK2, lw=1.4, label="seed-level t 95%")
    ax.scatter(c.point, y, s=40, color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_yticks(y, [f"{r.contrast}  ({r.called})" for r in c.itertuples()], fontsize=8)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)")
    ax.set_title("Contrasts, validation 100–199, clean, best.pt\n(simulation; a difference is called only if both "
                 "intervals exclude 0)", fontsize=8, loc="left")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig_contrasts.png", dpi=160)
    plt.close(fig)


def fig_dose_by_window(dw: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for L in (*ORDER, "D"):
        d = dw[dw.arm == L]
        c = RULE_C if L == "D" else HUE[_fam(L)]
        ls = "-" if (L == "D" or _structured(L)) else "--"
        mk = "s" if L == "D" else "o"
        fc = c if (L == "D" or _structured(L)) else SURFACE
        for ax, col in zip(axes, ("dose_per_patient", "requested_holds_per_patient")):
            ax.plot(d.window, d[col], ls=ls, color=c, lw=1.6, marker=mk, ms=4.5, mfc=fc, mec=c,
                    label=f"{L}: {SHORT[L]}")
    axes[0].set_ylabel("administered dose per patient, mg/m²")
    axes[1].set_ylabel("requested holds per patient\n(each delays the next visit by 7 days)")
    axes[0].set_title("Dose given in each 21-day window", fontsize=8, loc="left")
    axes[1].set_title("Voluntary one-week delays in each 21-day window", fontsize=8, loc="left")
    last = int(dw.window.max())  # decision visits end before day 168 (eight 21-day windows)
    for ax in axes:
        ax.set_xlabel(f"21-day window (1 = days 0–20, …, {last} = days {21 * (last - 1)}–{21 * last - 1})")
        ax.set_xticks(range(1, last + 1))
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Validation 100–199, clean, best.pt, all seeds pooled (simulation)", fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_dose_by_window.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="results/v2rl/structured_critic/online/eval")
    ap.add_argument("--out", default="results/v2rl/structured_critic/online/report")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--arms", default=None, help="JSON arm->group override (dry run with stand-in groups only)")
    a = ap.parse_args()
    if a.arms:
        R.ARMS.clear()
        R.ARMS.update(json.loads(a.arms))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    R.configure_stats(R.ARMS)
    _style()
    ep = pd.read_csv(ROOT / a.eval / "episodes.csv", low_memory=False)
    vis = pd.read_csv(ROOT / a.eval / "visits.csv.gz", low_memory=False)
    su = susceptibility(ep)
    beh = behaviour(ep, vis, su)
    beh.to_csv(out / "behaviour.csv", index=False, float_format="%.5g")
    cols = ["mean_dose_given", "share_doses_ge99", "share_requests_below_5", "forced_holds_per_100_visits",
            "requested_holds_per_100_visits", "mean_cum_dose", "individualisation_rho"]
    summ = beh.groupby(["ckpt", "noise", "arm"])[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.reset_index().to_csv(out / "behaviour_summary.csv", index=False, float_format="%.5g")
    dw = dose_by_window(vis)
    dw.to_csv(out / "dose_by_window.csv", index=False, float_format="%.5g")
    sg = subgroups(ep, su, a.boot)
    sg.to_csv(out / "subgroups.csv", index=False, float_format="%.5g")
    sec = secondary(ep, 2 * a.boot)
    sec.to_csv(out / "secondary_toxicity.csv", index=False, float_format="%.5g")
    # figures (primary view only)
    p = R.panel(ep, "report", "clean", "best", R.ARMS)
    ct = pd.read_csv(out / "contrasts_report_clean_best.csv")
    inter = json.loads((out / "summary.json").read_text())["report clean best"]["interaction"]
    fig_frontier(p, out)
    fig_seed_adj(p, out)
    fig_contrasts(ct, inter, out)
    fig_dose_by_window(dw, out)
    pd.set_option("display.width", 250)
    print(beh[(beh.ckpt == "best") & (beh.noise == "clean")].groupby("arm")[cols].mean().round(3).to_string())
    print(sg[sg.row_type == "contrast"].query("metric == 'adj'")[["kind", "subgroup", "label", "point", "boot_lo",
                                                                    "boot_hi", "t_lo", "t_hi", "called"]].round(4)
          .to_string(index=False))
    print(sec.round(4).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
