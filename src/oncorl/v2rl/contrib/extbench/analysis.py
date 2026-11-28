"""Statistics, tables and figures of the external benchmark (spec §8-§9). Research only; simulated patients.

Reads every evaluation shard under ``results/studies/external_benchmark/eval`` and writes, per (set, noise):
``report/arms_<set>_<noise>.csv`` (per-arm outcomes with 95 % intervals, secondary and tail metrics),
``report/contrasts_<set>_<noise>.csv`` (confirmatory family with Bonferroni m = 7 and secondary contrasts),
``report/seeds_<set>_<noise>.csv``, ``report/subgroups_<set>_<noise>.csv``; plus ``report/compute.csv`` and the
figures in ``report/figures/``. Arms whose shards are incomplete are left out and listed in
``report/completion.csv``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.stats import Panel

from . import arms as AR
from . import rules as RU
from . import stats as ST
from .evaluate import load_all

STUDY = Path("results/studies/external_benchmark")
EVAL = STUDY / "eval"
REPORT = STUDY / "report"
FIG = REPORT / "figures"
N_BOOT = 2000
SEEDED = ("LXn", "TD3", "RTD3", "FF", "RTD3pls", "FFpls")
ORDER = ("LXn", "TD3", "RTD3", "FF", "MCTS_G", "MCTS_T", "OC_N", "OC_NN", "RULE", "ORACLE")
COLORS = {"LXn": "#2a78d6", "TD3": "#eb6834", "RTD3": "#1baf7a", "FF": "#eda100", "MCTS_G": "#e87ba4",
          "MCTS_T": "#008300", "OC_N": "#6250d6", "OC_NN": "#e34948", "RULE": "#333333", "ORACLE": "#8a8a85"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e5e0"
SECONDARY = [("RTD3", "FF"), ("MCTS_T", "MCTS_G"), ("ORACLE", "LXn"), ("RTD3pls", "RTD3")] + \
            [(x, "RULE") for x in ("TD3", "RTD3", "FF", "MCTS_G", "MCTS_T", "OC_N", "OC_NN", "ORACLE")]


# ------------------------------------------------------------------------------------------------ assembly
def _n_expected(set_name: str) -> int:
    return {"validation": 400, "dev": 300, "heldout": None}.get(set_name)


def _pidx(ids: pd.Series) -> pd.Series:
    return ids.str.rsplit("-", n=1).str[-1].astype(int)


def subset(ep: pd.DataFrame, max_patient: int | None) -> pd.DataFrame:
    return ep if max_patient is None else ep[_pidx(ep.patient_id) < max_patient]


_CUR_FRONTIER: dict = {}
PARTIAL_FRONTIER_VIEWS = {("heldout", "clean")}  # D12: the kappa-20 rule's clean shard was not completed


def frontier_for(ep: pd.DataFrame, set_name: str, noise: str) -> list[str]:
    fr = RU.frontier_groups()
    if (set_name, noise) in PARTIAL_FRONTIER_VIEWS:
        have = set(ep[(ep.set == set_name) & (ep.noise == noise)].arm)
        fr = [g for g in fr if g in have]
    return fr


def view(ep: pd.DataFrame, set_name: str, noise: str, max_patient: int | None = None):
    """(panel rows, present arm labels, completion table) for one set x noise (patients < max_patient if given;
    arms evaluated on exactly that patient subset count as complete)."""
    d = subset(ep[(ep.set == set_name) & (ep.noise == noise)], max_patient).copy()
    fr = frontier_for(ep, set_name, noise)
    comp = RU.comparator_group()
    rules = d[d.arm.isin(fr)].assign(group=lambda x: x.arm, seed=-1)
    present_fr = set(rules.arm)
    if set(fr) - present_fr:
        return None, [], pd.DataFrame([{"set": set_name, "noise": noise, "arm": "frontier", "complete": False}])
    n = len(rules[rules.arm == comp])
    out, present, compl = [rules], [], []
    seeds = list(AR.SEEDS)
    for lab in ORDER + ("RTD3pls", "FFpls"):
        if lab == "RULE":
            x = rules[rules.arm == comp]
        else:
            x = d[d.arm == lab]
        if x.empty:
            continue
        if lab in SEEDED:
            ok = x.groupby("seed").size().reindex(seeds).fillna(0).eq(n).all()
            rows = x.assign(group=f"arm_{lab}")
        else:
            ok = len(x) == n
            rows = ST.replicate_deterministic(x.assign(group=f"arm_{lab}"), seeds)
        compl.append({"set": set_name, "noise": noise, "arm": lab, "complete": bool(ok), "rows": len(x),
                      "expected_per_seed": n})
        if ok:
            out.append(rows)
            present.append(lab)
    return pd.concat(out, ignore_index=True), present, pd.DataFrame(compl)


def _design(present, contrasts, frontier=None, rule=None):
    frontier = frontier if frontier is not None else _CUR_FRONTIER.get("fr")
    fam = {lab: lab.lower() for lab in present}
    cons = [(x, y) for x, y in contrasts if x in present and y in present]
    return ST.design({lab: f"arm_{lab}" for lab in present}, fam, cons or [(present[0], "D")],
                     frontier or RU.frontier_groups(), rule or RU.comparator_group())


def secondary_metrics(ep: pd.DataFrame, set_name: str, noise: str, present, max_patient=None) -> pd.DataFrame:
    d = subset(ep[(ep.set == set_name) & (ep.noise == noise)], max_patient)
    comp = RU.comparator_group()
    rows = []
    for lab in present:
        x = d[d.arm == (comp if lab == "RULE" else lab)]
        visits = x.n_doses + x.forced_holds + x.requested_holds
        rows.append({"arm": lab, "viol_share": float((x.dsn_days > 10).mean()),
                     "mean_excess_days": float((x.dsn_days - 10).clip(lower=0).mean()),
                     "dsn_p90": float(x.dsn_days.quantile(0.9)), "share_dsn_gt20": float((x.dsn_days > 20).mean()),
                     "prolonged_severe": float(x.prolonged_severe.mean()),
                     "anc_nadir_mean": float(x.anc_nadir.mean()), "anc_nadir_p10": float(x.anc_nadir.quantile(0.1)),
                     "final_rel_sld": float(np.exp(-x.tumour_control).mean()),
                     "cum_dose": float(x.cum_dose.mean()), "rdi": float((x.cum_dose / 800.0).mean()),
                     "forced_holds": float(x.forced_holds.mean()), "requested_holds": float(x.requested_holds.mean()),
                     "visits": float(visits.mean()),
                     "decision_ms_mean": float(x.decision_ms_mean.mean()) if "decision_ms_mean" in x else np.nan,
                     "decision_ms_max": float(x.decision_ms_max.max()) if "decision_ms_max" in x else np.nan})
    return pd.DataFrame(rows)


def published_adj(ep, set_name, noise, rows, present, max_patient=None) -> pd.DataFrame:
    """adj against the published titration frontier (secondary), point estimates per arm."""
    d = subset(ep[(ep.set == set_name) & (ep.noise == noise)], max_patient)
    pub = d[d.arm.isin(AR.PUBLISHED_FRONTIER)].assign(group=lambda x: x.arm, seed=-1)
    if set(AR.PUBLISHED_FRONTIER) - set(pub.arm):
        return pd.DataFrame()
    arms_rows = rows[rows.group.str.startswith("arm_")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        de = _design(present, [], list(AR.PUBLISHED_FRONTIER), "tuned_titrate_k10")
        p = Panel(pd.concat([pub, arms_rows]), de)
        m = p.metrics()
    return pd.DataFrame([{"arm": lab, "adj_published": m[f"{lab}:adj"],
                          "supported_published": bool(m[f"{lab}:supported"])} for lab in present])


# ------------------------------------------------------------------------------------------------ subgroups
_KD: dict = {}


def tumour_sensitivity(keys: pd.DataFrame, set_name: str) -> pd.Series:
    """Mean true drug-effect constant over lesions (post hoc label; never used by a policy)."""
    from oncorl.v2rl.config import load_experiment
    from oncorl.v2rl.contrib.rootcause import fastsim as F

    from . import patients as P

    exp = load_experiment("configs/v2rl/pilot.yaml")
    ks = P.keys(exp, set_name, "clean")
    out = {}
    for k in ks:
        kk = (k.draw.patient_id, k.anc_set)
        if kk not in _KD:
            fp = F.fast_patient(k.draw, k.anc_set, exp.env.ozawa_circ0)
            _KD[kk] = float(np.mean(fp.p[F.P_KDRUG:F.P_KDRUG + F.N_LES]))
        out[kk] = _KD[kk]
    return pd.Series([out.get((a, b), np.nan) for a, b in zip(keys.patient_id, keys.anc_set)], index=keys.index)


def subgroups(ep, set_name, noise, present, max_patient=None) -> pd.DataFrame:
    d = subset(ep[(ep.set == set_name) & (ep.noise == noise)], max_patient)
    fx = d[d.arm == "FIXED100"]
    if fx.empty:
        return pd.DataFrame()
    tol = {(r.patient_id, r.anc_set): r.dsn_days <= 10 for r in fx.itertuples()}
    keys = fx[["patient_id", "anc_set"]].copy()
    keys["kd"] = tumour_sensitivity(keys, set_name).to_numpy()
    terc = pd.qcut(keys.kd, 3, labels=["low", "mid", "high"])
    tert = dict(zip(zip(keys.patient_id, keys.anc_set), terc))
    comp = RU.comparator_group()
    rows = []
    for lab in present:
        x = d[d.arm == (comp if lab == "RULE" else lab)].copy()
        k = list(zip(x.patient_id, x.anc_set))
        x["tolerant"] = [tol.get(i) for i in k]
        x["tumour_tertile"] = [tert.get(i) for i in k]
        for col, vals in (("tolerant", (True, False)), ("tumour_tertile", ("low", "mid", "high"))):
            for v in vals:
                g = x[x[col] == v]
                rows.append({"arm": lab, "subgroup": col, "level": str(v), "n_rows": len(g),
                             "tc": g.tumour_control.mean(), "dsn": g.dsn_days.mean(),
                             "viol_share": float((g.dsn_days > 10).mean()), "cum_dose": g.cum_dose.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ compute
def compute_table(ep: pd.DataFrame) -> pd.DataFrame:
    import torch

    rows = []
    runs = {"LXn": [Path(s["run"]) for s in AR.specs("LXn")], "TD3": [Path(s["run"]) for s in AR.specs("TD3")]}
    for arm in ("rtd3", "ff"):
        rd = STUDY / "runs" / arm
        if rd.exists():
            runs[arm.upper()] = sorted(rd.glob("seed_*"))
    for lab, dirs in runs.items():
        for d in dirs:
            f = d / "episodes.csv"
            if not f.exists():
                continue
            e = pd.read_csv(f)
            steps = e.env_steps.sum() if "env_steps" in e else (e.n_doses + e.forced_holds + e.requested_holds).sum()
            sel = pd.read_csv(d / "selection.csv") if (d / "selection.csv").exists() else pd.DataFrame()
            params = np.nan
            ck = d / "last.pt"
            if ck.exists():
                st = torch.load(ck, map_location="cpu", weights_only=False)
                keys = [k for k in ("actor", "critic", "actors", "critic1", "critic2", "qt1", "qt2", "qx1", "qx2",
                                    "phat") if k in st]
                params = int(sum(v.numel() for k in keys for v in st[k].values() if hasattr(v, "numel")))
            rows.append({"arm": lab, "seed": d.name, "episodes": len(e), "transitions": int(steps),
                         "gradient_updates": int(e.updates.iloc[-1]), "train_wall_s": float(e.elapsed_s.iloc[-1]),
                         "selection_points": len(sel), "selection_episodes": 100 * len(sel),
                         "trainable_parameters_trained_nets": params})
    tr = pd.DataFrame(rows)
    plan = ep.groupby("arm").agg(decision_ms_mean=("decision_ms_mean", "mean"),
                                 decision_ms_max=("decision_ms_max", "max"),
                                 episode_wall_s=("episode_wall_s", "mean")).reset_index()
    return tr, plan


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def add_claims(ct: pd.DataFrame, at: pd.DataFrame, col: str = "supported") -> pd.DataFrame:
    """Pre-registered rule (spec §8): no claim from extrapolation. claim = decision when both arms' mean DSN lies
    inside the frontier's DSN range, otherwise 'withheld (outside common toxicity support)'."""
    if ct.empty or col not in at:
        return ct
    sup = dict(zip(at.arm, at[col].astype(bool)))
    ct = ct.copy()
    ok = ct.x.map(sup).fillna(False) & ct.y.map(sup).fillna(False)
    ct["both_supported"] = ok
    if "decision" in ct:
        ct["claim"] = np.where(ct.metric != "adj", "", np.where(ok, ct.decision.fillna(""),
                                                             "withheld (outside common toxicity support)"))
    return ct


def fig_forest(ct: pd.DataFrame, tag: str, suffix: str = "", note: str = "") -> None:
    import matplotlib.pyplot as plt

    c = ct[(ct.metric == "adj") & (ct.x == "LXn") & ct.y.isin(AR.CONFIRMATORY)].copy()
    if c.empty:
        return
    c = c.set_index("y").reindex([y for y in AR.CONFIRMATORY if y in set(c.y)]).reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 0.45 * len(c) + 1.2))
    y = np.arange(len(c))[::-1]
    ax.axvspan(-ST.MARGIN, ST.MARGIN, color="#f2f1ec", zorder=0)
    ax.axvline(0, color=MUTED, lw=1)
    lo = np.minimum(c.boot_lo_adj, c.t_lo_adj)
    hi = np.maximum(c.boot_hi_adj, c.t_hi_adj)
    ax.hlines(y, lo, hi, color=COLORS["LXn"], lw=2)
    ax.hlines(y, c.boot_lo95, c.boot_hi95, color=COLORS["LXn"], lw=5, alpha=0.35)
    ax.plot(c.point, y, "o", color=COLORS["LXn"], ms=6, mec="white", mew=1.2)
    for yi, (_, r) in zip(y, c.iterrows()):
        lab = r.claim if "claim" in c and isinstance(r.claim, str) and r.claim else r.decision
        lab = "withheld (extrapolated)" if lab.startswith("withheld") else lab
        ax.text(1.02, yi, lab, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [f"LXn − {v}" for v in c.y], fontsize=8)
    ax.set_xlabel("difference in matched-toxicity tumour control (adj)" + (f" — {note}" if note else ""),
                  fontsize=8, color=INK)
    ax.set_title(f"LXn minus competitor, {tag}{suffix}\nthin: Bonferroni-adjusted (m = 7, both intervals), "
                 "thick: 95 % bootstrap", fontsize=8, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    fig.savefig(FIG / f"forest_{tag}{suffix}.png", dpi=200)
    plt.close(fig)


def fig_tradeoff(ep, rows_panel, present, set_name, noise, tag, max_patient=None) -> None:
    import matplotlib.pyplot as plt

    d = subset(ep[(ep.set == set_name) & (ep.noise == noise)], max_patient)
    fr = d[d.arm.isin(RU.frontier_groups())].groupby("arm")[["dsn_days", "tumour_control"]].mean()
    fr = fr.sort_values("dsn_days")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(fr.dsn_days, fr.tumour_control, "-", color=COLORS["RULE"], lw=1.2, label="TN rule frontier (κ 4–20)")
    ax.plot(fr.dsn_days, fr.tumour_control, "o", color=COLORS["RULE"], ms=3)
    xr = d[d.arm.isin(AR.EXTENSION_RULES)].groupby("arm")[["dsn_days", "tumour_control"]].mean()
    if len(xr) == len(AR.EXTENSION_RULES):
        pts = pd.concat([xr, fr.iloc[:1]]).sort_values("dsn_days")
        ax.plot(pts.dsn_days, pts.tumour_control, "--", color=MUTED, lw=1.0,
                label="post hoc extension (κ 3, 3.5; training patients)")
        ax.plot(xr.dsn_days, xr.tumour_control, "o", mfc="white", mec=MUTED, ms=4)
    for lab in present:
        if lab == "RULE":
            continue
        x = rows_panel[rows_panel.group == f"arm_{lab}"]
        ps = x.groupby("seed")[["dsn_days", "tumour_control"]].mean()
        if lab in SEEDED:
            ax.plot(ps.dsn_days, ps.tumour_control, "o", color=COLORS.get(lab, MUTED), ms=4, alpha=0.45, mew=0)
        m = ps.mean()
        mk = "D" if lab == "ORACLE" else "o"
        ax.plot(m.dsn_days, m.tumour_control, mk, color=COLORS.get(lab, MUTED), ms=8, mec="white", mew=1.2,
                label=AR.NAMES.get(lab, lab))
    ax.axvline(10, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("mean days of severe neutropenia (DSN)", fontsize=8, color=INK)
    ax.set_ylabel("mean tumour control (TC)", fontsize=8, color=INK)
    ax.set_title(f"Tumour control versus toxicity ({tag}); small dots = training seeds", fontsize=8.5, color=INK,
                 loc="left")
    _style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / f"tradeoff_{tag}.png", dpi=200)
    plt.close(fig)


def fig_bars(sec: pd.DataFrame, col: str, label: str, tag: str) -> None:
    import matplotlib.pyplot as plt

    s = sec.set_index("arm").reindex([a for a in ORDER if a in set(sec.arm)])
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(range(len(s)), s[col], color=[COLORS.get(a, MUTED) for a in s.index], width=0.6)
    for i, v in enumerate(s[col]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(s)), s.index, fontsize=7.5)
    ax.set_ylabel(label, fontsize=8, color=INK)
    ax.set_title(f"{label} ({tag})", fontsize=8.5, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{col}_{tag}.png", dpi=200)
    plt.close(fig)


def fig_seeds(seeds: pd.DataFrame, tag: str) -> None:
    import matplotlib.pyplot as plt

    s = seeds[seeds.arm.isin(SEEDED)]
    if s.empty:
        return
    arms = [a for a in ORDER if a in set(s.arm)]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, a in enumerate(arms):
        v = s[s.arm == a].adj
        ax.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=COLORS[a], ms=6, mec="white")
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(arms)), arms, fontsize=8)
    ax.set_ylabel("adj per training seed", fontsize=8, color=INK)
    ax.set_title(f"Training-seed variability ({tag}); bar = mean", fontsize=8.5, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"seeds_{tag}.png", dpi=200)
    plt.close(fig)


def fig_noise(arm_tabs: dict, set_name: str) -> None:
    import matplotlib.pyplot as plt

    levels = [lv for lv in ("clean", "low", "medium", "high") if (set_name, lv) in arm_tabs]
    if len(levels) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for a in ORDER:
        ys = [arm_tabs[(set_name, lv)].set_index("arm").adj.get(a, np.nan) for lv in levels]
        if np.isfinite(ys).sum() < 2:
            continue
        ax.plot(range(len(levels)), ys, "-o", color=COLORS.get(a, MUTED), lw=2, ms=5, label=a)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(levels)), levels, fontsize=8)
    ax.set_xlabel("observation noise level", fontsize=8, color=INK)
    ax.set_ylabel("adj (TN frontier of the same level)", fontsize=8, color=INK)
    ax.set_title(f"Robustness to observation noise ({set_name})", fontsize=8.5, color=INK, loc="left")
    _style(ax)
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"noise_{set_name}.png", dpi=200)
    plt.close(fig)


def fig_subgroups(sg: pd.DataFrame, tag: str) -> None:
    import matplotlib.pyplot as plt

    if sg.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=False)
    for ax, (col, levels, title) in zip(axes, (("tolerant", ("True", "False"), "tolerant vs sensitive"),
                                               ("tumour_tertile", ("low", "mid", "high"), "tumour sensitivity"))):
        g = sg[sg.subgroup == col]
        arms = [a for a in ORDER if a in set(g.arm)]
        w = 0.8 / max(1, len(arms))
        for i, a in enumerate(arms):
            v = g[g.arm == a].set_index("level").reindex(list(levels)).tc
            ax.bar(np.arange(len(levels)) + (i - len(arms) / 2) * w + w / 2, v, width=w * 0.92,
                   color=COLORS.get(a, MUTED), label=a)
        ax.set_xticks(range(len(levels)), [{"True": "tolerant", "False": "sensitive"}.get(lv, lv) for lv in levels],
                      fontsize=8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_ylabel("mean TC", fontsize=8, color=INK)
        _style(ax)
    axes[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle(f"Subgroups ({tag})", fontsize=9, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"subgroups_{tag}.png", dpi=200)
    plt.close(fig)


def fig_compute(at: pd.DataFrame, sec: pd.DataFrame, tag: str) -> None:
    import matplotlib.pyplot as plt

    m = at if "decision_ms_mean" in at else at.merge(sec[["arm", "decision_ms_mean"]], on="arm")
    m = m[np.isfinite(m.decision_ms_mean) & (m.decision_ms_mean > 0)]
    if m.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for r in m.itertuples():
        ax.plot(r.decision_ms_mean, r.adj, "D" if r.arm == "ORACLE" else "o", color=COLORS.get(r.arm, MUTED), ms=8,
                mec="white")
        ax.annotate(r.arm, (r.decision_ms_mean, r.adj), xytext=(5, 3), textcoords="offset points", fontsize=7,
                    color=INK)
    ax.set_xscale("log")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("decision latency per visit (ms, log scale)", fontsize=8, color=INK)
    ax.set_ylabel("adj", fontsize=8, color=INK)
    ax.set_title(f"Performance versus decision-time compute ({tag})", fontsize=8.5, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"compute_{tag}.png", dpi=200)
    plt.close(fig)


def fig_trajectories(set_name: str, noise: str, tag: str, n_pat: int = 3) -> None:
    import matplotlib.pyplot as plt

    arms = [a for a in ("LXn", "RTD3", "MCTS_T", "OC_NN", "ORACLE") if (EVAL / a / f"{set_name}_{noise}").exists()]
    comp = RU.comparator_group()
    vis = {}
    for a in arms + [comp]:
        d = EVAL / a / f"{set_name}_{noise}"
        s = sorted(d.glob("seed_*"))
        if not s or not (s[0] / "visits.csv.gz").exists():
            continue
        vis[a] = pd.read_csv(s[0] / "visits.csv.gz")
    if comp not in vis or len(vis) < 2:
        return
    pats = list(dict.fromkeys(vis[comp].patient_id))[:n_pat]
    fig, axes = plt.subplots(2, n_pat, figsize=(3.0 * n_pat, 4.6), sharex=True)
    for j, p in enumerate(pats):
        for a, v in vis.items():
            x = v[(v.patient_id == p) & (v.anc_set == v.anc_set.iloc[0])]
            lab = "RULE" if a == comp else a
            axes[0, j].step(x.visit_day, x.dose, where="post", color=COLORS.get(lab, MUTED), lw=1.6, label=lab)
            axes[1, j].plot(x.visit_day, x.anc_visit_true, "-o", color=COLORS.get(lab, MUTED), lw=1.2, ms=3)
        axes[0, j].set_title(p, fontsize=8, color=INK, loc="left")
        axes[1, j].axhline(1.5, color=MUTED, lw=0.8, ls=":")
        axes[1, j].set_xlabel("day", fontsize=8)
        for ax in axes[:, j]:
            _style(ax)
    axes[0, 0].set_ylabel("dose (mg/m²)", fontsize=8)
    axes[1, 0].set_ylabel("true pre-visit ANC", fontsize=8)
    axes[0, -1].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Representative treatment trajectories ({tag}; first ANC model, seed 0)", fontsize=9, x=0.02,
                 ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"trajectories_{tag}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ driver
def run(log=print, sets=("validation", "heldout"), noises=("medium", "clean", "low", "high")) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    REPORT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ep = load_all(EVAL)
    if ep.empty:
        log("no evaluations")
        return {}
    arm_tabs, compl_all, out = {}, [], {}
    views = [(s, nz, None) for s in sets for nz in noises] + [("heldout", nz, 100) for nz in ("medium", "clean")]
    for s, nz, mp in views:
        _CUR_FRONTIER["fr"] = frontier_for(ep, s, nz)
        rows, present, compl = view(ep, s, nz, mp)
        compl_all.append(compl.assign(max_patient=mp, frontier_rules=len(_CUR_FRONTIER["fr"])))
        if rows is None or len(present) < 1:
            continue
        tag = f"{s}{'' if mp is None else mp}_{nz}"
        cons = [("LXn", y) for y in AR.CONFIRMATORY] + SECONDARY
        de = _design(present, cons)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = Panel(rows, de)
            at = ST.arm_report(p, N_BOOT)
            conf = [(x, y) for x, y in de.contrasts if x == "LXn" and y in AR.CONFIRMATORY]
            sec_c = [(x, y) for x, y in de.contrasts if (x, y) not in conf]
            ct = pd.concat([ST.contrast_report(p, conf, N_BOOT, family_size=len(AR.CONFIRMATORY))
                            .assign(family="confirmatory") if conf else pd.DataFrame(),
                            ST.contrast_report(p, sec_c, N_BOOT, family_size=1).assign(family="secondary")
                            if sec_c else pd.DataFrame()], ignore_index=True)
            ps = p.per_seed()
        seeds = pd.concat([v.assign(arm=k) for k, v in ps.items()], ignore_index=True)
        sec = secondary_metrics(ep, s, nz, present, mp)
        pub = published_adj(ep, s, nz, rows, present, mp)
        at = at.merge(sec, on="arm", how="left")
        if not pub.empty:
            at = at.merge(pub, on="arm", how="left")
        fr = subset(ep[(ep.set == s) & (ep.noise == nz) & ep.arm.isin(_CUR_FRONTIER["fr"])], mp)
        fr_d = fr.groupby("arm").dsn_days.mean()
        at["frontier_dsn_min"], at["frontier_dsn_max"] = float(fr_d.min()), float(fr_d.max())
        # POST HOC sensitivity: frontier extended below LXn's operating point (deviation D-ext)
        dv = subset(ep[(ep.set == s) & (ep.noise == nz)], mp)
        xr = dv[dv.arm.isin(AR.EXTENSION_RULES)].assign(group=lambda x: x.arm, seed=-1)
        n_ref = int((rows.group == RU.comparator_group()).sum())
        if set(AR.EXTENSION_RULES) <= set(xr.arm) and all((xr.arm == r).sum() == n_ref for r in AR.EXTENSION_RULES):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                de2 = _design(present, cons, list(_CUR_FRONTIER["fr"]) + list(AR.EXTENSION_RULES))
                p2 = Panel(pd.concat([rows, xr], ignore_index=True), de2)
                at2 = ST.arm_report(p2, N_BOOT)[["arm", "adj", "adj_lo", "adj_hi", "supported"]]
                ct2 = ST.contrast_report(p2, conf, N_BOOT, family_size=len(AR.CONFIRMATORY)) if conf \
                    else pd.DataFrame()
            at = at.merge(at2.rename(columns={"adj": "adj_ext", "adj_lo": "adj_ext_lo", "adj_hi": "adj_ext_hi",
                                              "supported": "supported_ext"}), on="arm", how="left")
            ct2 = add_claims(ct2, at2, "supported")
            ct2.to_csv(REPORT / f"contrasts_ext_{tag}.csv", index=False)
            fig_forest(ct2, tag, "_extended", "post hoc extended frontier")
        at.insert(0, "name", at.arm.map(AR.NAMES))
        at.to_csv(REPORT / f"arms_{tag}.csv", index=False)
        ct = add_claims(ct, at)
        ct.to_csv(REPORT / f"contrasts_{tag}.csv", index=False)
        seeds.to_csv(REPORT / f"seeds_{tag}.csv", index=False)
        sg = subgroups(ep, s, nz, present, mp)
        if not sg.empty:
            sg.to_csv(REPORT / f"subgroups_{tag}.csv", index=False)
        if mp is None:
            arm_tabs[(s, nz)] = at
        out[tag] = {"arms": at, "contrasts": ct}
        fig_forest(ct, tag)
        fig_tradeoff(ep, rows, present, s, nz, tag, mp)
        fig_bars(sec, "viol_share", "share of patients with DSN > 10 days", tag)
        fig_seeds(seeds, tag)
        fig_subgroups(sg, tag)
        fig_compute(at, sec, tag)
        if nz == "medium" and mp is None:
            fig_trajectories(s, nz, tag)
        log(f"{tag}: {len(present)} arms; " + ", ".join(f"{r.arm} adj {r.adj:+.3f}" for r in at.itertuples()))
    for s in sets:
        fig_noise(arm_tabs, s)
    pd.concat(compl_all, ignore_index=True).to_csv(REPORT / "completion.csv", index=False)
    tr, plan = compute_table(ep)
    tr.to_csv(REPORT / "compute_training.csv", index=False)
    plan.to_csv(REPORT / "compute_decision.csv", index=False)
    meta = {}
    for f in sorted((STUDY / "mcts").glob("*.pkl.json")):
        meta[f.name] = json.loads(f.read_text())
    (REPORT / "compute_construction.json").write_text(json.dumps(meta, indent=2))
    return out


# ------------------------------------------------------------------------------------------------ reuse
def import_validation(out: Path = EVAL) -> pd.DataFrame:
    """Write validation (100-199) shards for LXn, TD3, the TN frontier, the published frontier and FIXED100 from
    the stored historical evaluations (identical episode keys, noise streams and checkpoints; the harness reproduces
    stored LXn rows to CSV rounding and the TN rules to 1e-16, tests/test_extbench.py). Spec §10 allows reuse after
    a bit-identity spot check; see :func:`spot_check_td3` for TD3."""
    from oncorl.v2rl.contrib.sac_full import report as SR

    comp = pd.read_csv(SR.COMP / "episodes.csv")
    lx = pd.read_csv("results/studies/lexmarl_k10/eval_parts/lex_noise/episodes.csv")
    tn = pd.read_csv("results/studies/root_cause/rules/rule_episodes.csv")
    sources = [("LXn", lx[lx.group == "lex_noise_k10"]), ("TD3", comp[comp.group == "td3_clean_k10"]),
               ("FIXED100", comp[comp.group == "fixed_100"])]
    sources += [(g, comp[comp.group == g]) for g in AR.PUBLISHED_FRONTIER]
    sources += [(g, tn[tn.group == g]) for g in RU.frontier_groups()]
    rows = []
    for arm, d in sources:
        d = d[d.source == "report"]
        for nz in ("medium", "clean"):
            x = d[d.noise == nz]
            for seed, g in x.groupby("seed"):
                s = int(seed) if arm in ("LXn", "TD3") else -1
                dd = out / arm / f"validation_{nz}" / f"seed_{s}"
                if (dd / "episodes.csv").exists():
                    continue
                dd.mkdir(parents=True, exist_ok=True)
                g = g.copy()
                g["arm"], g["seed"], g["set"], g["source"] = arm, s, "validation", "validation"
                g["episode_index"] = range(len(g))
                g["decision_ms_mean"] = np.nan
                g["decision_ms_max"] = np.nan
                g["imported_from"] = "stored historical evaluation (report source)"
                g.to_csv(dd / "episodes.csv", index=False)
                rows.append({"arm": arm, "noise": nz, "seed": s, "n": len(g)})
    return pd.DataFrame(rows)


def spot_check_td3(n: int = 8) -> dict:
    """Re-simulate n stored TD3 validation episodes with the harness and compare (bit-identity spot check)."""
    from oncorl.v2rl.contrib.sac_full import report as SR

    from .evaluate import run_task

    comp = pd.read_csv(SR.COMP / "episodes.csv")
    s = comp[(comp.group == "td3_clean_k10") & (comp.seed == 2) & (comp.source == "report") & (comp.noise == "medium")]
    sp = AR.specs("TD3")[2]
    new = pd.DataFrame([run_task((sp, "validation", "medium", i, None))[0] for i in range(n)])
    m = new.merge(s, on=["patient_id", "anc_set"], suffixes=("", "_s"))
    return {"n": len(m), "max_abs_dtc": float((m.tumour_control - m.tumour_control_s).abs().max()),
            "max_abs_ddsn": float((m.dsn_days - m.dsn_days_s).abs().max())}
