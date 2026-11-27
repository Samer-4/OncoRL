"""Stage 1 screening report (spec §9–§10): views per checkpoint, learning curves, the pre-specified classification,
patient-level and specialist diagnostics, interventions, critic probe, value diagnostics, compute and resources.

Screening set: validation 25–99 × 4 ANC models (``source == "confirm"``), clean and medium noise. Frontier: the tuned
κ5–κ20 titration rules on the same patients and noise (stored comparator rows), with the dense and hindsight frontiers
(ANC-first titration grid) as sensitivity. With three seeds nothing here claims superiority; intervals are descriptive.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.contrib.anc_first.report import intermediate_kappa_rules, upper_hull
from oncorl.v2rl.contrib.lexmarl.report import equivalence, sensitivity_groups, visit_metrics
from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table, per_seed_table

COMP = Path("results/v2rl/structured_critic/online/eval")
GRID = Path("results/studies/anc_first_k10/rules_grid/episodes.csv")
FRONTIER = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
RULES = FRONTIER + ("fixed_100",)
SRC = "confirm"
SANDBOXES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
MULTI = ("S3", "S4", "S5", "S6")
CKPTS = ("ep_0099", "ep_0199", "ep_0299")
EPISODE_OF = {"ep_0099": 100, "ep_0199": 200, "ep_0299": 300}
NAMES = {"S0": "LX TD3 (noise-trained, ref.)", "S1": "lex SAC", "S2": "lex PPO", "S3": "lex MASAC",
         "S4": "lex MAPPO", "S5": "lex MADDPG", "S6": "lex MATD3 (noise-trained, ref.)", "D": "titrate κ10 rule"}
CONTRASTS = [("S1", "S0"), ("S2", "S0"), ("S3", "S0"), ("S4", "S0"), ("S5", "S0"), ("S6", "S0"), ("S3", "S1"),
             ("S4", "S2"), ("S5", "S6"), ("S3", "S6")] + [(s, "D") for s in SANDBOXES]
COLORS = {"S0": "#eda100", "S1": "#2a78d6", "S2": "#1baf7a", "S3": "#6250d6", "S4": "#e87ba4", "S5": "#e34948",
          "S6": "#7a7a7a", "D": "#333333"}
INK, MUTED, GRIDC = "#222222", "#6b6b6b", "#e4e4e0"
N_BOOT = 2000
MARGIN = 0.03
HOLD_MAX = 0.25
BUDGET = 10.0


def groups(study: Path) -> dict[str, str]:
    from .config import load_config

    return {s: load_config(f"configs/screening/stage1/{s.lower()}.yaml").group for s in SANDBOXES}


def pls_episode(study: Path, group: str, seed: int) -> int:
    f = study / "runs" / group / f"seed_{seed}" / "selection_choice.json"
    return int(json.loads(f.read_text())["pls_episode"])


# ------------------------------------------------------------------------------------------------ loading
def load(study: Path, visits: bool = True):
    ep = pd.read_csv(COMP / "episodes.csv")
    ep = ep[ep.group.isin(RULES) & (ep.source == SRC)]
    eps, viss = [ep], []
    if visits:
        v = pd.read_csv(COMP / "visits.csv.gz", low_memory=False)
        viss.append(v[v.group.isin(RULES) & (v.source == SRC)])
    for part in sorted((study / "eval").glob("*/seed_*")) + sorted((study / "counterfactual").glob("*/seed_*")):
        if (part / "episodes.csv").exists():
            eps.append(pd.read_csv(part / "episodes.csv"))
            if visits:
                viss.append(pd.read_csv(part / "visits.csv.gz", low_memory=False))
    ep = pd.concat(eps, ignore_index=True)
    vis = None
    if visits:
        vis = pd.concat(viss, ignore_index=True)
        vis["held"] = vis["held"].astype(str) == "True"
    return ep, vis


def view_rows(ep: pd.DataFrame, study: Path, view: str, noise: str, extra: dict | None = None):
    """Rows of one view; ``view`` is a checkpoint name or ``pls`` (each seed's patient-level-rule checkpoint).
    Arm groups are renamed ``arm_<sandbox>``; ``extra`` adds labels mapped to group prefixes (interventions)."""
    g = groups(study)
    d = ep[(ep.source == SRC) & (ep.noise == noise)]
    rules = d[d.group.isin(RULES)]
    n_keys = len(rules[rules.group == "tuned_titrate_k10"])
    out, present = [rules], []
    for s in SANDBOXES:
        if view == "pls":
            parts = []
            for seed in (0, 1, 2):
                f = study / "runs" / g[s] / f"seed_{seed}" / "selection_choice.json"
                if f.exists():
                    ck = f"ep_{pls_episode(study, g[s], seed):04d}"
                    parts.append(d[(d.group == f"{g[s]}@{ck}") & (d.seed == seed)])
            rows = pd.concat(parts) if parts else d.iloc[:0]
        else:
            rows = d[d.group == f"{g[s]}@{view}"]
        cnt = rows.groupby("seed").size()
        if len(cnt) >= 2 and (cnt == n_keys).all():
            out.append(rows.assign(group=f"arm_{s}", label=s))
            present.append(s)
    for lab, grp in (extra or {}).items():
        rows = d[d.group == grp]
        cnt = rows.groupby("seed").size()
        if len(cnt) >= 2 and (cnt == n_keys).all():
            out.append(rows.assign(group=f"arm_{lab}", label=lab))
            present.append(lab)
    return pd.concat(out, ignore_index=True), present


def design(present: list[str], contrasts=None, name="screening_view") -> StudyDesign:
    cons = [(x, y) for x, y in (contrasts or CONTRASTS) if x in present and (y == "D" or y in present)]
    return StudyDesign(name=name, arms={s: f"arm_{s}" for s in present}, families={s: s for s in present},
                       contrasts=cons, names={k: v for k, v in NAMES.items() if k in present or k == "D"})


def stats(rows: pd.DataFrame, de: StudyDesign, tag: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = Panel(rows[rows.group != "fixed_100"], de)
        boot = bootstrap(p, N_BOOT)
        ct = contrast_table(p, N_BOOT, boot=boot)
        at = arm_table(p, N_BOOT, boot=boot)
        ps = per_seed_table(p)
    ct["verdict"] = ct.apply(equivalence, axis=1)
    for t in (ct, at, ps):
        t.insert(0, "view", tag)
    return ct, at, ps


# ------------------------------------------------------------------------------------------------ patient level
PM = ["tumour_control", "dsn_days", "viol", "excess", "prolonged_severe", "nadir_lt02", "cum_dose", "mean_abs_dchange",
      "req_hold_share", "forced_holds", "premature_stop", "n_doses"]


def patient_frame(rows: pd.DataFrame, vis: pd.DataFrame, ep_all: pd.DataFrame) -> pd.DataFrame:
    vm = visit_metrics(vis[vis.policy.isin(set(rows.policy)) & (vis.source == SRC) & vis.noise.isin(set(rows.noise))])
    v = rows.merge(vm, on=["policy", "source", "noise", "patient_id", "anc_set"], how="left")
    v = v.merge(sensitivity_groups(ep_all), on=["source", "noise", "patient_id", "anc_set"], how="left")
    v["viol"] = (v.dsn_days > BUDGET).astype(float)
    v["excess"] = (v.dsn_days - BUDGET).clip(lower=0)
    v["nadir_lt02"] = (v.anc_nadir < 0.2).astype(float)
    v["req_hold_share"] = v.requested_holds / (v.n_doses + v.forced_holds + v.requested_holds)
    return v


def patient_summary(v: pd.DataFrame) -> pd.DataFrame:
    lab = v[v.label.notna()]
    per_seed = lab.groupby(["label", "seed"])[PM].mean().reset_index()
    agg = per_seed.groupby("label")[PM].mean()
    grp = lab.groupby(["label", "sensitivity"], observed=True)[["cum_dose", "dsn_days", "tumour_control"]].mean() \
        .unstack("sensitivity")
    grp.columns = [f"{a}_{b}" for a, b in grp.columns]
    agg = agg.join(grp)
    r = v[v.group == "tuned_titrate_k10"]
    if len(r):
        row = r[PM].mean()
        for sname, gg in r.groupby("sensitivity", observed=True):
            for col in ("cum_dose", "dsn_days", "tumour_control"):
                row[f"{col}_{sname}"] = gg[col].mean()
        agg.loc["D"] = row
    return agg, per_seed


def specialist_table(vis: pd.DataFrame, rows: pd.DataFrame, tag: str) -> pd.DataFrame:
    out = []
    for lab in [s for s in MULTI if s in set(rows.label)]:
        r = rows[rows.label == lab]
        x = vis[vis.policy.isin(set(r.policy)) & (vis.source == SRC) & vis.noise.isin(set(r.noise))]
        if lab == "S6":
            ceil, req, frac = x.mx_ceiling, x.mx_request, x.mx_frac
            exec_inf = x.mx_exec_infeasible
        else:
            ceil, req, frac = x.sc_ceiling, x.sc_request, x.sc_frac
            exec_inf = x["sc_exec_infeasible"] if "sc_exec_infeasible" in x and x.sc_exec_infeasible.notna().any() \
                else x.get("sc_state_infeasible")
        for pol, idx in x.groupby("policy").groups.items():
            dosed = x.loc[idx][x.loc[idx].dose > 0]
            out.append({"view": tag, "label": lab, "seed": int(r[r.policy == pol].seed.iloc[0]),
                        "mean_ceiling": float(ceil.loc[idx].mean()), "mean_frac": float(frac.loc[idx].mean()),
                        "x_hold_share": float((ceil.loc[idx] < 5).mean()),
                        "o_hold_share": float(((req.loc[idx] < 5) & (ceil.loc[idx] >= 5)).mean()),
                        "dose_at_ceiling_share": float((frac.loc[dosed.index] > 0.98).mean()) if len(dosed) else np.nan,
                        "o_material_below_ceiling": float(((ceil.loc[idx] - req.loc[idx]) > 5).mean()),
                        "infeasible_share": float(exec_inf.loc[idx].mean()) if exec_inf is not None else np.nan,
                        "voluntary_hold_share": float((x.loc[idx].hold_reason == "below_min_dose").mean())})
    return pd.DataFrame(out)


def value_diagnostics(vis: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """PPO/MAPPO: explained variance and bias of V_T, V_C against realised returns-to-go on screening episodes."""
    out = []
    for lab in [s for s in ("S2", "S4") if s in set(rows.label)]:
        r = rows[rows.label == lab]
        x = vis[vis.policy.isin(set(r.policy)) & (vis.source == SRC) & vis.noise.isin(set(r.noise))].sort_values(
            ["policy", "noise", "patient_id", "anc_set", "visit"])
        key = ["policy", "noise", "patient_id", "anc_set"]
        rtg_t = x.iloc[::-1].groupby(key, sort=False).tumour_r.cumsum().iloc[::-1]
        rtg_c = x.iloc[::-1].groupby(key, sort=False).cost.cumsum().iloc[::-1]
        for noise in sorted(set(x.noise)):
            m = x.noise == noise
            for name, v, y in (("V_T", x.sc_vt, rtg_t), ("V_C", x.sc_vc, rtg_c)):
                vv, yy = v[m], y[m]
                out.append({"label": lab, "noise": noise, "value": name, "explained_var":
                            float(1 - np.var(yy - vv) / (np.var(yy) + 1e-12)), "bias": float((vv - yy).mean()),
                            "corr": float(np.corrcoef(vv, yy)[0, 1])})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ training, compute
def training_table(study: Path, launcher: dict) -> pd.DataFrame:
    g = groups(study)
    paused = {}
    for camp in launcher.get("campaigns", []):
        for j in camp["jobs"]:
            if j["name"].startswith("train/") and j.get("wall_s"):
                paused[j["name"]] = (j["wall_s"], j.get("paused_s", 0.0))
    rows = []
    for s in SANDBOXES:
        for seed in (0, 1, 2):
            rd = study / "runs" / g[s] / f"seed_{seed}"
            if not (rd / "train_summary.json").exists():
                continue
            ts = json.loads((rd / "train_summary.json").read_text())
            e = pd.read_csv(rd / "episodes.csv")
            u = pd.read_csv(rd / "updates.csv") if (rd / "updates.csv").exists() else pd.DataFrame()
            late = u[u.episode >= u.episode.quantile(0.8)] if len(u) else u
            tail = e[e.episode >= e.episode.max() - 49]
            wall, pz = paused.get(f"train/{s}/seed_{seed}", (ts.get("wall_s"), 0.0))
            rec = {"label": s, "seed": seed, "episodes": int(e.episode.max() + 1),
                   "transitions": int(e.env_steps.sum()),
                   "patient_days": int(189 * (e.episode.max() + 1)),
                   # screening trainer logs critic/actor updates; the lexmarl trainer (S0, S6) logs the learner's
                   # cumulative critic updates as "updates" with one actor update per policy delay (2)
                   "critic_updates": int(e["critic_updates"].iloc[-1]) if "critic_updates" in e else
                   int(e["updates"].iloc[-1]),
                   "actor_updates": int(e["actor_updates"].iloc[-1]) if "actor_updates" in e else
                   int(e["updates"].iloc[-1]) // 2,
                   "wall_min": (wall or 0) / 60.0, "paused_min": pz / 60.0,
                   "max_dose_share": float(tail.frac_request_ge99.mean()),
                   "train_req_hold_share": float((tail.requested_holds / tail.env_steps).mean()),
                   "nonfinite": bool(not np.isfinite(e.select_dtypes("number").values).all())}
            for col in ("act_sat_low", "act_sat_high", "act_sat", "ceil_sat_high", "ceil_sat_low", "ceil_sat",
                        "frac_sat_high", "frac_sat", "c_preact_beyond", "f_preact_beyond", "actor_grad_norm",
                        "x_grad_norm", "o_grad_norm", "alpha", "alpha_x", "alpha_o", "clipfrac", "clipfrac_x",
                        "clipfrac_o", "approx_kl", "gate_infeasible_frac", "x_infeasible_frac", "feasible_frac",
                        "vt_explained_var", "vc_explained_var", "entropy", "log_std"):
                if col in late:
                    rec[f"late_{col}"] = float(late[col].mean())
            for col in ("actor_grad_norm", "x_grad_norm", "o_grad_norm"):
                if col in late:
                    rec[f"zero_grad_share_{col}"] = float((late[col].dropna() < 1e-7).mean())
            rows.append(rec)
    return pd.DataFrame(rows)


def flags_for(tr: pd.DataFrame, spec: pd.DataFrame, pm_seed: pd.DataFrame) -> pd.DataFrame:
    out = []
    sp = spec.set_index(["label", "seed"]) if len(spec) else pd.DataFrame()
    pm = pm_seed.set_index(["label", "seed"])
    for _, r in tr.iterrows():
        k, f = (r.label, r.seed), []
        if r.nonfinite:
            f.append("non-finite")
        if r.max_dose_share >= 0.9:
            f.append("maximum-dose collapse")
        if k in pm.index and (pm.loc[k].cum_dose < 100 or pm.loc[k].req_hold_share >= 0.5):
            f.append("zero-dose collapse")
        if k in sp.index and (sp.loc[k].x_hold_share > HOLD_MAX or sp.loc[k].mean_ceiling < 30):
            f.append("toxicity-specialist collapse")
        for col in ("zero_grad_share_actor_grad_norm", "zero_grad_share_x_grad_norm", "zero_grad_share_o_grad_norm"):
            if col in r and r[col] == r[col] and r[col] > 0.25:
                f.append("vanishing gradient")
        out.append({"label": r.label, "seed": r.seed, "flags": "; ".join(dict.fromkeys(f))})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ classification
def classify(ps_med: dict[str, pd.DataFrame], at_pls_med: pd.DataFrame, pm_med: pd.DataFrame, flags: pd.DataFrame,
             spec: pd.DataFrame, invalid: dict[str, str]) -> pd.DataFrame:
    """Pre-specified rules of spec §10, applied mechanically."""
    a = at_pls_med.set_index("arm")
    ref = float(a.loc["S0", "adj"]) if "S0" in a.index else float("nan")
    ref_seeds = ps_med["pls"]
    ref_mean = float(ref_seeds[ref_seeds.arm == "S0"].adj.mean()) if (ref_seeds.arm == "S0").any() else ref
    rule = pm_med.loc["D"] if "D" in pm_med.index else None
    rows = []
    for s in SANDBOXES:
        rec = {"sandbox": s, "name": NAMES[s]}
        if s in invalid:
            rows.append({**rec, "class": "INVALID", "reason": invalid[s]})
            continue
        if s not in a.index:
            rows.append({**rec, "class": "INVALID", "reason": "missing evaluation"})
            continue
        adj = float(a.loc[s, "adj"])
        p = ps_med["pls"]
        seeds = p[p.arm == s].set_index("seed").adj
        p1, p3 = ps_med["ep_0099"], ps_med["ep_0299"]
        d1 = p1[p1.arm == s].set_index("seed").adj
        d3 = p3[p3.arm == s].set_index("seed").adj
        trend = (d3 - d1).dropna()
        improving = bool((trend > 0).sum() >= 2)
        viol = float(pm_med.loc[s, "viol"]) if s in pm_med.index else float("nan")
        holds = float(pm_med.loc[s, "req_hold_share"]) if s in pm_med.index else float("nan")
        fl = flags[flags.label == s]
        bad = {"zero-dose collapse", "maximum-dose collapse", "toxicity-specialist collapse", "non-finite"}
        n_bad = sum(any(x.strip() in bad for x in str(f).split(";")) for f in fl["flags"])
        constraint = bool(rule is not None and viol <= float(rule["viol"]) + 1e-12 and holds <= HOLD_MAX
                          and n_bad < 2)
        cond_a = s == "S0" or adj >= ref - MARGIN
        cond_b = improving and adj > 0
        if constraint and (cond_a or cond_b):
            cls, why = "PROMISING", ("within margin of S0" if cond_a else "improving and above the rule frontier")
        elif (adj < ref - 2 * MARGIN) and bool((seeds < ref_mean).all()) and not improving:
            cls, why = "UNPROMISING", "more than 0.06 below S0, every seed below S0's mean, not improving"
        else:
            reasons = []
            if not constraint:
                reasons.append("constraint satisfaction not met")
            if not (cond_a or cond_b):
                reasons.append("below the S0 margin without an improving trend above the frontier")
            cls, why = "INCONCLUSIVE", "; ".join(reasons) or "criteria not decisive"
        rows.append({**rec, "class": cls, "reason": why, "adj_medium_pls": adj, "adj_minus_S0": adj - ref,
                     "seed_adj": ";".join(f"{v:+.3f}" for v in seeds.values), "trend_100_to_300": float(trend.mean())
                     if len(trend) else float("nan"), "seeds_improving": int((trend > 0).sum()), "viol_share": viol,
                     "rule_viol_share": float(rule["viol"]) if rule is not None else float("nan"),
                     "req_hold_share": holds, "seeds_with_collapse_flags": n_bad,
                     "constraint_satisfaction": constraint})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_learning_curves(curves: pd.DataFrame, sel: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (noise, title) in zip(axes[:2], (("medium", "screening adj, medium noise"),
                                             ("clean", "screening adj, clean"))):
        _style(ax)
        for s in SANDBOXES:
            c = curves[(curves.label == s) & (curves.noise == noise)].sort_values("episode")
            if c.empty:
                continue
            ax.plot(c.episode, c.adj_mean, color=COLORS[s], lw=1.6, marker="o", ms=3, label=s)
            ax.fill_between(c.episode, c.adj_min, c.adj_max, color=COLORS[s], alpha=0.10, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("training episode", fontsize=8, color=INK)
        ax.set_xticks([100, 200, 300])
    _style(axes[2])
    for s in SANDBOXES:
        c = sel[sel.label == s].groupby("episode").sel_tumour_control.mean()
        if len(c):
            axes[2].plot(c.index + 1, c.values, color=COLORS[s], lw=1.6, marker="o", ms=3, label=s)
    axes[2].set_title("selection-set TC (mixture noise)", fontsize=9, color=INK, loc="left")
    axes[2].set_xlabel("training episode", fontsize=8, color=INK)
    axes[2].set_xticks([100, 200, 300])
    axes[0].set_ylabel("adj (mean; band = seed range)", fontsize=8, color=INK)
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle("Stage 1 learning curves (validation 25–99; 3 seeds)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_tradeoff(at: pd.DataFrame, rows: pd.DataFrame, ps: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    _style(ax)
    rl = rows[rows.group.isin(FRONTIER)].groupby("group")[["dsn_days", "tumour_control"]].mean().sort_values("dsn_days")
    ax.plot(rl.dsn_days, rl.tumour_control, color=COLORS["D"], lw=1.2, ls="--", marker="s", ms=4,
            label="tuned titration frontier")
    for g_, r in rl.iterrows():
        ax.annotate(g_.replace("tuned_titrate_k", "κ"), (r.dsn_days, r.tumour_control), fontsize=7, color=MUTED,
                    xytext=(3, -9), textcoords="offset points")
    for _, r in at.iterrows():
        if r.arm not in COLORS or r.arm == "D":
            continue
        s = ps[ps.arm == r.arm]
        ax.scatter(s.dsn, s.tc, s=12, color=COLORS[r.arm], alpha=0.35, linewidths=0)
        ax.errorbar(r.dsn, r.tc, xerr=[[r.dsn - r.dsn_lo], [r.dsn_hi - r.dsn]], fmt="o", ms=6, color=COLORS[r.arm],
                    mec="white", mew=1.0, elinewidth=1, capsize=0, label=f"{r.arm} {NAMES[r.arm]}")
    ax.set_xlabel("mean days of severe neutropenia", fontsize=9, color=INK)
    ax.set_ylabel("mean tumour control", fontsize=9, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_resources(res: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    if res.empty:
        return
    t = (res.t - res.t.min()) / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.4), sharex=True)
    for ax in axes:
        _style(ax)
    axes[0].plot(t, res.free_level, color="#2a78d6", lw=1.2)
    axes[0].axhline(20, color=MUTED, lw=0.8, ls="--")
    axes[0].axhline(10, color="#e34948", lw=0.8, ls="--")
    axes[0].set_ylabel("free memory %", fontsize=8)
    axes[1].plot(t, res.swap_used_mb / 1024.0, color="#6250d6", lw=1.2)
    axes[1].set_ylabel("swap used (GB)", fontsize=8)
    axes[2].step(t, res.active, color="#1baf7a", lw=1.2, where="post", label="active")
    axes[2].step(t, res.paused, color="#e34948", lw=1.2, where="post", label="paused")
    axes[2].set_ylabel("jobs", fontsize=8)
    axes[2].set_xlabel("minutes since campaign start", fontsize=8)
    axes[2].legend(fontsize=7, frameon=False)
    fig.suptitle("Resource log (launcher, every 30 s)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main(a) -> int:
    study, out = Path(a.study), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep, vis = load(study)
    g = groups(study)
    cts, ats, pss, store = [], [], [], {}
    for view in CKPTS + ("pls",):
        for noise in ("clean", "medium"):
            rows, present = view_rows(ep, study, view, noise)
            if not present:
                continue
            tag = f"{view}/{noise}"
            ct, at, ps = stats(rows, design(present), tag)
            cts.append(ct), ats.append(at), pss.append(ps)
            store[tag] = (rows, present, ct, at, ps)
            print(f"view {tag}: {present}", flush=True)
    ct_all, at_all, ps_all = (pd.concat(x, ignore_index=True) for x in (cts, ats, pss))
    ct_all.to_csv(out / "contrasts.csv", index=False)
    at_all.to_csv(out / "arms.csv", index=False)
    ps_all.to_csv(out / "per_seed.csv", index=False)

    # learning curves (screening adj at each checkpoint) and selection-set curves
    curves = []
    for view in CKPTS:
        for noise in ("clean", "medium"):
            tag = f"{view}/{noise}"
            if tag not in store:
                continue
            ps = store[tag][4]
            for s, gg in ps.groupby("arm"):
                curves.append({"label": s, "noise": noise, "episode": EPISODE_OF[view], "adj_mean": gg.adj.mean(),
                               "adj_min": gg.adj.min(), "adj_max": gg.adj.max(), "tc_mean": gg.tc.mean(),
                               "dsn_mean": gg.dsn.mean(), "adj_sd": gg.adj.std(ddof=1)})
    curves = pd.DataFrame(curves)
    curves.to_csv(out / "learning_curves.csv", index=False)
    sel = []
    for s in SANDBOXES:
        for seed in (0, 1, 2):
            f = study / "runs" / g[s] / f"seed_{seed}" / "selection.csv"
            if f.exists():
                sel.append(pd.read_csv(f).assign(label=s, seed=seed))
    sel = pd.concat(sel, ignore_index=True) if sel else pd.DataFrame()
    sel.to_csv(out / "selection_curves.csv", index=False)

    # patient level and specialists (primary checkpoints)
    pm_tabs, pm_seed_tabs, sp_tabs, vd_tabs = [], [], [], []
    for noise in ("clean", "medium"):
        tag = f"pls/{noise}"
        if tag not in store:
            continue
        rows = store[tag][0]
        v = patient_frame(rows, vis, ep)
        agg, per_seed = patient_summary(v)
        pm_tabs.append(agg.assign(view=tag))
        pm_seed_tabs.append(per_seed.assign(view=tag))
        sp_tabs.append(specialist_table(vis, rows[rows.label.notna()], tag))
        vd_tabs.append(value_diagnostics(vis, rows[rows.label.notna()]))
    pm = pd.concat(pm_tabs)
    pm.to_csv(out / "patient_level.csv")
    pm_seed = pd.concat(pm_seed_tabs, ignore_index=True)
    pm_seed.to_csv(out / "patient_level_per_seed.csv", index=False)
    spec = pd.concat(sp_tabs, ignore_index=True) if sp_tabs else pd.DataFrame()
    spec.to_csv(out / "specialist_diagnostics.csv", index=False)
    vd = pd.concat(vd_tabs, ignore_index=True) if vd_tabs else pd.DataFrame()
    vd.to_csv(out / "value_diagnostics.csv", index=False)

    # interventions (clean, primary checkpoint)
    cf_rows = []
    for s in MULTI:
        extra = {f"{s}Oc": f"{g[s]}~o_ceiling", f"{s}X100": f"{g[s]}~x_100"}
        rows, present = view_rows(ep, study, "pls", "clean", extra=extra)
        labs = [x for x in present if x in (s, f"{s}Oc", f"{s}X100")]
        if s not in labs or len(labs) < 2:
            continue
        sub = rows[rows.label.isin(labs) | rows.group.isin(RULES)]
        de = StudyDesign(name="screening_cf", arms={x: f"arm_{x}" for x in labs}, families={x: s for x in labs},
                         contrasts=[(s, x) for x in labs if x != s] + [(x, "D") for x in labs])
        ct, at, _ = stats(sub, de, "pls/clean")
        vv = patient_frame(sub, vis, ep)
        vv["tumour_control"] = vv.viol
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = contrast_table(Panel(vv[vv.group != "fixed_100"], de), N_BOOT)
        cv = cv[cv.metric == "tc"].assign(metric="viol_share", view="pls/clean")
        cv["verdict"] = cv.apply(equivalence, axis=1)
        cf_rows.append(pd.concat([ct[ct.metric.isin(["adj", "tc", "dsn"])], cv]).assign(sandbox=s))
        at.assign(counterfactual_of=s).to_csv(out / f"counterfactual_arms_{s}.csv", index=False)
    cf = pd.concat(cf_rows, ignore_index=True) if cf_rows else pd.DataFrame()
    cf.to_csv(out / "counterfactual_contrasts.csv", index=False)

    # frontier sensitivity (primary checkpoints)
    fs = []
    if GRID.exists():
        grid = pd.read_csv(GRID)
        picks = intermediate_kappa_rules()
        dense = list(dict.fromkeys(f"grid_{n}" for n in picks.values()))
        for noise in ("clean", "medium"):
            tag = f"pls/{noise}"
            if tag not in store:
                continue
            rows, present = store[tag][0], store[tag][1]
            gv = grid[(grid.source == SRC) & (grid.noise == noise)]
            means = gv.groupby("group")[["dsn_days", "tumour_control"]].mean()
            hull = upper_hull([(gg, r.dsn_days, r.tumour_control) for gg, r in means.iterrows()])
            ref10 = f"grid_{picks[10.0]}"
            for name, fr, ref in (("dense_tuned", dense, ref10),
                                  ("hindsight_envelope", hull, min(hull, key=lambda x: abs(
                                      means.loc[x].dsn_days - means.loc[ref10].dsn_days)))):
                de = StudyDesign(**{**design(present).to_dict(), "frontier_rules": tuple(fr), "rule": ref,
                                    "name": f"screening_{name}"})
                x = pd.concat([rows[~rows.group.isin(RULES)], gv[gv.group.isin(fr)]], ignore_index=True)
                c, _, _ = stats(x, de, tag)
                fs.append(c[c.metric == "adj"].assign(frontier=name))
    fs = pd.concat(fs, ignore_index=True) if fs else pd.DataFrame()
    fs.to_csv(out / "frontier_sensitivity.csv", index=False)

    # probe
    probe_rows = []
    from oncorl.v2rl.contrib.anc_first.probe import paired_difference

    pairs_all = []
    for s in ("S0", "S1", "S3", "S5", "S6"):
        f = study / "probe" / s / "probe_summary.csv"
        if f.exists():
            probe_rows.append(pd.read_csv(f).assign(sandbox=s))
            pairs_all.append(pd.read_csv(study / "probe" / s / "probe_pairs.csv"))
    probe = pd.concat(probe_rows, ignore_index=True) if probe_rows else pd.DataFrame()
    probe.to_csv(out / "probe_summary.csv", index=False)
    diffs = []
    if pairs_all:
        pairs = pd.concat(pairs_all, ignore_index=True)
        tum, tox = ("dQ_t", "dG_tumour", "tumour"), ("dQ_x", "dG_cost", "toxicity")
        for s in ("S1", "S3", "S5", "S6"):
            if (pairs.arm == s).any() and (pairs.arm == "S0").any():
                diffs.append(paired_difference(pairs, (s, *tum), ("S0", *tum)))
                diffs.append(paired_difference(pairs, (s, *tox), ("S0", *tox)))
    pd.DataFrame(diffs).to_csv(out / "probe_differences.csv", index=False)

    # training, compute, resources
    launcher = json.loads((study / "launcher_summary.json").read_text()) if (study / "launcher_summary.json").exists() \
        else {}
    tr = training_table(study, launcher)
    tr.to_csv(out / "training_compute.csv", index=False)
    flags = flags_for(tr, spec[spec.view == "pls/clean"] if len(spec) else spec,
                      pm_seed[pm_seed.view == "pls/clean"])
    flags.to_csv(out / "flags.csv", index=False)
    res = pd.read_csv(study / "resources.csv") if (study / "resources.csv").exists() else pd.DataFrame()
    incidents = [i for c in launcher.get("campaigns", []) for i in c.get("incidents", [])]
    res_summary = {"samples": int(len(res)), "min_free_level": float(res.free_level.min()) if len(res) else None,
                   "max_swap_gb": float(res.swap_used_mb.max() / 1024) if len(res) else None,
                   "pauses": sum(i["event"] == "pause" for i in incidents),
                   "system_sleeps": sum(i["event"] == "system_sleep" for i in incidents),
                   "max_active": int(res.active.max()) if len(res) else None}
    (out / "resources_summary.json").write_text(json.dumps(res_summary, indent=2))

    # classification
    invalid = {}
    gates = study / "gates.json"
    if gates.exists():
        invalid = {k: v for k, v in json.loads(gates.read_text()).get("invalid", {}).items()}
    ps_med = {v: store[f"{v}/medium"][4] for v in CKPTS + ("pls",) if f"{v}/medium" in store}
    at_pls_med = store["pls/medium"][3]
    cls = classify(ps_med, at_pls_med, pm[pm.view == "pls/medium"].drop(columns="view"), flags,
                   spec, invalid)
    cls.to_csv(out / "classification.csv", index=False)

    # figures
    fig_learning_curves(curves, sel, out / "fig_learning_curves.png")
    for noise in ("medium", "clean"):
        tag = f"pls/{noise}"
        if tag in store:
            rows, _, _, at, ps = store[tag]
            fig_tradeoff(at, rows, ps, out / f"fig_tradeoff_pls_{noise}.png",
                         f"Stage 1, primary checkpoints, validation 25–99, {noise} (3 seeds; faint = seeds)")
    fig_resources(res, out / "fig_resources.png")
    (out / "summary.json").write_text(json.dumps({"classification": cls.to_dict(orient="records"),
                                                  "resources": res_summary, "views": {k: v[1] for k, v in
                                                                                      store.items()}},
                                                 indent=2, default=str))
    print(cls.to_string(index=False), flush=True)
    return 0

