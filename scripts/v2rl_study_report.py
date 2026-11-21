#!/usr/bin/env python
"""Tables and figures for the MATD3 follow-up study (research only).

    python scripts/v2rl_study_report.py --study results/v2rl/study_k10 --kappa 10

Reads <study>/episodes.csv (from ``v2rl_study.py evaluate``) and writes to <study>/report/:

* ``arm_summary.csv``: per arm × noise × ANC model (and pooled): mean tumour control and DSN, the seed-level mean
  and SD, a hierarchical-bootstrap 95% CI (resampling seeds and patients), constraint violations, the > 7 d run
  rate and dose;
* ``arm_differences.csv``: arm − TD3 and arm − tuned baselines, hierarchical bootstrap over seeds and patients, per
  ANC model and pooled;
* ``diagnostics.csv``: agent − open-loop projection and agent − history ablations (seed-averaged, paired);
* ``resistance_sensitivity.csv``: agents vs tuned κ-matched baselines at each resistance scale;
* figures: ``frontier_by_anc.png``, ``diagnostics.png``, ``resistance_sensitivity.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ARMS = {
    "td3_clean_k10": "TD3",
    "matd3-hard_min_clean_k10": "MATD3 hard-min",
    "matd3-hard_min_gap_clean_k10": "MATD3 + gap",
    "matd3-hard_min-exec_clean_k10": "MATD3 exec-critic",
    "matd3-hard_min_gap-exec_clean_k10": "MATD3 exec + gap",
}
ANC = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
KEY = ["patient_id", "anc_set"]
COLS = {"TD3": "#1f77b4", "MATD3 hard-min": "#d62728", "MATD3 + gap": "#9467bd", "MATD3 exec-critic": "#2ca02c",
        "MATD3 exec + gap": "#bcbd22"}


def hier_boot(arm_df: pd.DataFrame, col: str, ref: pd.Series | pd.DataFrame | None, n: int, rng
              ) -> tuple[float, float, float]:
    """Mean of ``col`` for an arm (seed-averaged per episode), minus an optional paired reference.

    ``arm_df``: rows (seed, patient_id, anc_set, col). ``ref`` is either a per-episode Series (a deterministic rule
    baseline) or a DataFrame of the same shape as ``arm_df`` (a learned reference arm). The 95% CI resamples
    patients (all of a patient's ANC rows together) and, independently, the seeds of the arm and of a learned
    reference arm, so the seed-to-seed variance of both arms enters the interval."""
    piv = arm_df.pivot_table(index=KEY, columns="seed", values=col)
    rmat = None
    if isinstance(ref, pd.DataFrame):
        rpiv = ref.pivot_table(index=KEY, columns="seed", values=col)
        idx = piv.dropna().index.intersection(rpiv.dropna().index)
        piv, rmat = piv.loc[idx], rpiv.loc[idx].to_numpy()
    elif ref is not None:
        piv = piv.sub(ref.reindex(piv.index), axis=0)
    piv = piv.dropna()
    pats = piv.index.get_level_values(0)
    upats = pats.unique()
    rows_of = [np.where(pats == p)[0] for p in upats]
    mat = piv.to_numpy()
    point = float(mat.mean() - (rmat.mean() if rmat is not None else 0.0))
    est = []
    for _ in range(n):
        s = rng.integers(0, mat.shape[1], mat.shape[1])
        p = rng.integers(0, len(upats), len(upats))
        r = np.concatenate([rows_of[i] for i in p])
        e = mat[np.ix_(r, s)].mean()
        if rmat is not None:
            e -= rmat[np.ix_(r, rng.integers(0, rmat.shape[1], rmat.shape[1]))].mean()
        est.append(e)
    return point, float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default="results/v2rl/study_k10")
    ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    study = Path(a.study)
    out = study / "report"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ep = pd.read_csv(study / "episodes.csv")
    ep["arm"] = ep.group.map(ARMS)
    main_ep = ep[(ep.resistance_scale == 1.0) & (ep.ablate.fillna("") == "") & ~ep.group.str.startswith("openloop")]

    # ---------------------------------------------------------------- arm summary
    rows = []
    for noise in sorted(main_ep.noise.unique()):
        e = main_ep[main_ep.noise == noise]
        for anc in ["all", *ANC]:
            ee = e if anc == "all" else e[e.anc_set == anc]
            for grp, g in ee.groupby("group"):
                arm = ARMS.get(grp)
                r = {"noise": noise, "anc_set": anc, "policy": arm or grp, "learned": bool(arm),
                     "n_seeds": g.seed.nunique() if arm else 1}
                if arm:
                    tc = hier_boot(g, "tumour_control", None, a.boot, rng)
                    ds = hier_boot(g, "dsn_days", None, a.boot, rng)
                    seed_tc = g.groupby("seed").tumour_control.mean()
                    seed_ds = g.groupby("seed").dsn_days.mean()
                    r.update(tumour_control=tc[0], tc_lo=tc[1], tc_hi=tc[2], dsn=ds[0], dsn_lo=ds[1], dsn_hi=ds[2],
                             tc_seed_sd=seed_tc.std(), dsn_seed_sd=seed_ds.std(),
                             seeds_meeting_kappa=int((seed_ds <= a.kappa).sum()))
                else:
                    r.update(tumour_control=g.tumour_control.mean(), dsn=g.dsn_days.mean())
                r.update(mean_dsn_le_kappa=bool(g.dsn_days.mean() <= a.kappa),
                         pct_episodes_dsn_gt_kappa=100 * (g.dsn_days > a.kappa).mean(),
                         pct_prolonged_gt7d=100 * g.prolonged_severe.mean(), cum_dose=g.cum_dose.mean(),
                         forced_holds=g.forced_holds.mean(), pct_progression=100 * g.progression_obs.mean())
                rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "arm_summary.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- arm differences (hierarchical bootstrap)
    refs = ["td3_clean_k10", f"tuned_fixed_k{a.kappa:g}", f"tuned_taper_k{a.kappa:g}", f"tuned_titrate_k{a.kappa:g}"]
    drows = []
    for noise in sorted(main_ep.noise.unique()):
        e = main_ep[main_ep.noise == noise]
        for anc in ["all", *ANC]:
            ee = e if anc == "all" else e[e.anc_set == anc]
            for grp, arm in ARMS.items():
                g = ee[ee.group == grp]
                if g.empty:
                    continue
                for ref in refs:
                    if ref == grp or ee[ee.group == ref].empty:
                        continue
                    r = {"noise": noise, "anc_set": anc, "arm": arm, "vs": ARMS.get(ref, ref)}
                    for col, tag in (("tumour_control", "dtc"), ("dsn_days", "ddsn")):
                        if ref in ARMS:  # learned reference: hierarchical over both arms' seeds
                            rp = ee[ee.group == ref]
                        else:
                            rp = ee[ee.group == ref].set_index(KEY)[col]
                        pt, lo, hi = hier_boot(g, col, rp, a.boot, rng)
                        r.update({tag: pt, f"{tag}_lo": lo, f"{tag}_hi": hi})
                    drows.append(r)
    diff = pd.DataFrame(drows)
    diff.to_csv(out / "arm_differences.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- diagnostics (clean)
    clean = ep[(ep.noise == "clean") & (ep.resistance_scale == 1.0)]
    dg = []
    for grp, arm in ARMS.items():
        base = clean[(clean.group == grp)]
        if base.empty:
            continue
        for variant, label in ((f"openloop[{grp}]", "open-loop projection"), (f"{grp}|no-tox", "no toxicity features"),
                               (f"{grp}|no-onc", "no oncology features"), (f"{grp}|no-patient", "no patient features")):
            v = clean[clean.group == variant]
            if v.empty:
                continue
            r = {"arm": arm, "variant": label}
            for col, tag in (("tumour_control", "dtc"), ("dsn_days", "ddsn")):
                d = base.set_index([*KEY, "seed"])[col] - v.set_index([*KEY, "seed"])[col]
                dd = d.reset_index().rename(columns={col: "d"})
                pt, lo, hi = hier_boot(dd, "d", None, a.boot, rng)
                r.update({f"agent_minus_variant_{tag}": pt, f"{tag}_lo": lo, f"{tag}_hi": hi})
            r["variant_tumour_control"], r["variant_dsn"] = v.tumour_control.mean(), v.dsn_days.mean()
            dg.append(r)
    diag = pd.DataFrame(dg)
    diag.to_csv(out / "diagnostics.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- resistance sensitivity (clean)
    sr = []
    sens = ep[(ep.noise == "clean") & (ep.ablate.fillna("") == "") & ~ep.group.str.startswith("openloop")]
    for rs, e in sens.groupby("resistance_scale"):
        for grp, g in e.groupby("group"):
            if not (grp in ARMS or grp.endswith(f"_k{a.kappa:g}") or grp in ("no_treatment", "fixed_100")):
                continue
            r = {"resistance_scale": rs, "policy": ARMS.get(grp, grp), "tumour_control": g.tumour_control.mean(),
                 "dsn": g.dsn_days.mean()}
            if grp in ARMS:
                for ref in (f"tuned_taper_k{a.kappa:g}", f"tuned_titrate_k{a.kappa:g}", f"tuned_fixed_k{a.kappa:g}"):
                    rp = e[e.group == ref].set_index(KEY)["tumour_control"]
                    if len(rp):
                        pt, lo, hi = hier_boot(g, "tumour_control", rp, a.boot, rng)
                        short = ref.split("_")[1]
                        r.update({f"dtc_vs_{short}": pt, f"dtc_vs_{short}_lo": lo, f"dtc_vs_{short}_hi": hi})
                        rpd = e[e.group == ref].set_index(KEY)["dsn_days"]
                        r[f"ddsn_vs_{short}"] = hier_boot(g, "dsn_days", rpd, 200, rng)[0]
            sr.append(r)
    sens_tab = pd.DataFrame(sr)
    sens_tab.to_csv(out / "resistance_sensitivity.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- DSN-matched tuned frontier
    # A κ-tuned rule usually lands below κ on the reporting patients, so a single-point comparison penalises it. The
    # DSN-matched reference is a randomised mixture of two tuned rules of one family, the adjacent tuned-κ rules
    # whose reporting DSN brackets the arm's DSN: with probability w a patient gets the higher-κ rule. It is an
    # implementable policy whose expected DSN equals the arm's. w is set on the reporting patients (a reporting
    # device that matches toxicity; no rule parameter is re-tuned). Outside the bracketed range: no row.
    fm = []
    for noise in sorted(main_ep.noise.unique()):
        e = main_ep[main_ep.noise == noise]
        for anc in ["all", *ANC]:
            ee = e if anc == "all" else e[e.anc_set == anc]
            for grp, arm in ARMS.items():
                g = ee[ee.group == grp]
                if g.empty:
                    continue
                d_arm = g.dsn_days.mean()
                for fam in ("fixed", "taper", "titrate"):
                    t = ee[ee.group.str.startswith(f"tuned_{fam}_k")]
                    lv = t.groupby("group").dsn_days.mean().sort_values()
                    pair = [(lo, hi) for lo, hi in zip(lv.index[:-1], lv.index[1:]) if lv[lo] <= d_arm <= lv[hi]]
                    if not pair:
                        continue
                    lo, hi = pair[0]
                    w = float((d_arm - lv[lo]) / (lv[hi] - lv[lo]))
                    r = {"noise": noise, "anc_set": anc, "arm": arm, "family": fam, "rule_lo": lo, "rule_hi": hi,
                         "w_hi": w, "arm_dsn": d_arm}
                    for col, tag in (("tumour_control", "dtc"), ("dsn_days", "ddsn")):
                        x_lo = t[t.group == lo].set_index(KEY)[col]
                        x_hi = t[t.group == hi].set_index(KEY)[col]
                        ref = (1 - w) * x_lo + w * x_hi
                        pt, lo_ci, hi_ci = hier_boot(g, col, ref, a.boot, rng)
                        r.update({tag: pt, f"{tag}_lo": lo_ci, f"{tag}_hi": hi_ci})
                    fm.append(r)
    pd.DataFrame(fm).to_csv(out / "dsn_matched_frontier.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- figures
    fr = main_ep[main_ep.noise == "clean"]
    tun = ep[(ep.noise == "clean") & ep.group.str.startswith("tuned_") & (ep.resistance_scale == 1.0)]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6), sharey=False)
    for ax, anc in zip(axes, ["all", *ANC]):
        f = fr if anc == "all" else fr[fr.anc_set == anc]
        t = tun if anc == "all" else tun[tun.anc_set == anc]
        for fam, mk in (("fixed", "s"), ("taper", "D"), ("titrate", "^")):
            pts = t[t.group.str.startswith(f"tuned_{fam}_")].groupby("group")[["dsn_days", "tumour_control"]].mean()
            pts["k"] = [float(i.split("_k")[-1]) for i in pts.index]
            pts = pts.sort_values("k")
            ax.plot(pts.dsn_days, pts.tumour_control, f"-{mk}", color="grey", ms=4, lw=0.8, label=f"tuned {fam}")
        for grp, arm in ARMS.items():
            g = f[f.group == grp]
            if g.empty:
                continue
            ps = g.groupby("seed")[["dsn_days", "tumour_control"]].mean()
            ax.plot(ps.dsn_days, ps.tumour_control, "o", color=COLS[arm], alpha=0.35, ms=4)
            ax.plot(ps.dsn_days.mean(), ps.tumour_control.mean(), "o", color=COLS[arm], ms=9, mec="k", label=arm)
        ax.axvline(a.kappa, ls="--", color="k", lw=0.8)
        ax.set_title(anc)
        ax.set_xlabel("mean days ANC < 0.5 (0–189 d)")
    axes[0].set_ylabel("mean −log(SLD189/SLD0)")
    axes[0].legend(fontsize=6)
    fig.suptitle("Frontier by ANC model (clean; validation 100–199). Large = mean of seeds; small = single seeds; "
                 "grey = rule baselines tuned on training data for κ ∈ {5,10,15,20}")
    fig.tight_layout()
    fig.savefig(out / "frontier_by_anc.png", dpi=130)
    plt.close(fig)

    if not diag.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        lab = [f"{r.arm}: {r.variant}" for _, r in diag.iterrows()]
        y = np.arange(len(diag))
        ax.errorbar(diag.agent_minus_variant_dtc, y, xerr=[diag.agent_minus_variant_dtc - diag.dtc_lo,
                                                            diag.dtc_hi - diag.agent_minus_variant_dtc], fmt="o")
        ax.set_yticks(y)
        ax.set_yticklabels(lab, fontsize=7)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("agent − variant: Δ tumour control (95% CI, seeds × patients)")
        fig.tight_layout()
        fig.savefig(out / "diagnostics.png", dpi=130)
        plt.close(fig)

    if not sens_tab.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for pol, g in sens_tab.groupby("policy"):
            g = g.sort_values("resistance_scale")
            ax.plot(g.resistance_scale, g.tumour_control, "-o", label=pol, color=COLS.get(pol, None))
        ax.set_xscale("log")
        ax.set_xlabel("resistance-rate multiplier (1 = published Krishnan λ)")
        ax.set_ylabel("mean tumour control (clean)")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "resistance_sensitivity.png", dpi=130)
        plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
