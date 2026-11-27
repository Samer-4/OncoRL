"""Phase 2 summaries: oracle, planner and policies on the same development pairs (validation 25-49 x 4 ANC models).

``oracle_vs_policies``: for each stored policy evaluation (rule family, LXn, MAn, SAC, MASAC, original TD3, coordinated
MATD3) and each oracle method/budget, mean TC, DSN, share over the patient budget, prolonged severe neutropenia and
cumulative dose on exactly the oracle's pairs; plus each row's tumour control above the published tuned-titration
frontier on the same pairs (adj).
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from oncorl.v2rl.stats.frontier import polyline

OUT = Path("results/studies/root_cause")
COMP = Path("results/v2rl/structured_critic/online/eval/episodes.csv")
POLICY_GROUPS = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20", "fixed_100",
                 "td3_clean_k10", "matd3_seq-adj20_clean_k10", "lex_noise_k10", "lmatd3_noise_k10",
                 "s1_lex_sac_stage3", "s3_lex_masac_stage3")


def stored_policy_rows(pairs: set, source: str = "confirm") -> pd.DataFrame:
    parts = [pd.read_csv(COMP)]
    parts += [pd.read_csv(f"results/studies/lexmarl_k10/eval_parts/{p}/episodes.csv") for p in ("lex_noise",
                                                                                                "lmatd3_noise")]
    parts += [pd.read_csv(f) for f in glob.glob("results/studies/sac_full_scale/eval/*/seed_*/episodes.csv")]
    e = pd.concat(parts, ignore_index=True)
    e = e[(e.source == source) & e.group.isin(POLICY_GROUPS)]
    return e[[(p, a) in pairs for p, a in zip(e.patient_id, e.anc_set)]]


def _frontier(e: pd.DataFrame, noise: str):
    r = e[(e.noise == noise) & e.group.str.startswith("tuned_titrate")]
    return [(float(g.tumour_control.mean()), float(g.dsn_days.mean())) for _, g in r.groupby("group")]  # (tc, dsn)


def oracle_vs_policies(oracle_csv: Path = OUT / "oracle" / "oracle_confirm_0_100.csv") -> pd.DataFrame:
    o = pd.read_csv(oracle_csv)
    pairs = set(zip(o.patient_id, o.anc_set))
    e = stored_policy_rows(pairs)
    rows = []
    for noise in ("clean", "medium"):
        pts = _frontier(e, noise)
        for g, x in e[e.noise == noise].groupby("group"):
            tc, dsn = float(x.tumour_control.mean()), float(x.dsn_days.mean())
            rows.append({"noise": noise, "policy": g, "kind": "stored evaluation", "tc": tc, "dsn": dsn,
                         "viol_share": float((x.dsn_days > 10).mean()), "prolonged": float(x.prolonged_severe.mean()),
                         "cum_dose": float(x.cum_dose.mean()), "adj_vs_titration": tc - polyline(dsn, pts)[0],
                         "episodes": len(x)})
    pts = _frontier(e, "clean")
    for (b, m), x in o.groupby(["budget", "method"]):
        tc, dsn = float(x.tc.mean()), float(x.dsn.mean())
        rows.append({"noise": "clean (privileged)", "policy": f"oracle {m} B={b:g}", "kind": "full-information oracle",
                     "tc": tc, "dsn": dsn, "viol_share": float((x.dsn > 10).mean()),
                     "prolonged": float(x.prolonged.mean()), "cum_dose": float(x.cum_dose.mean()),
                     "adj_vs_titration": tc - polyline(dsn, pts)[0], "episodes": len(x)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "oracle" / "oracle_vs_policies.csv", index=False)
    return df


def planner_vs_policies(planner_csv: Path) -> pd.DataFrame:
    p = pd.read_csv(planner_csv)
    pairs = set(zip(p.patient_id, p.anc_set))
    e = stored_policy_rows(pairs)
    o = pd.read_csv(OUT / "oracle" / "oracle_confirm_0_100.csv")
    o = o[[(a, b) in pairs for a, b in zip(o.patient_id, o.anc_set)]]
    rows = []
    for noise in ("clean", "medium"):
        pts = _frontier(e, noise)

        def add(name, kind, tc_s, dsn_s, prol, dose, n, noise=noise, pts=pts):
            tc, dsn = float(tc_s.mean()), float(dsn_s.mean())
            rows.append({"noise": noise, "policy": name, "kind": kind, "tc": tc, "dsn": dsn,
                         "viol_share": float((dsn_s > 10).mean()), "prolonged": float(prol.mean()),
                         "cum_dose": float(dose.mean()), "adj_vs_titration": tc - polyline(dsn, pts)[0], "episodes": n})
        for g, x in e[e.noise == noise].groupby("group"):
            add(g, "stored evaluation", x.tumour_control, x.dsn_days, x.prolonged_severe, x.cum_dose, len(x))
        for v, x in p[p.noise == noise].groupby("variant"):
            add(f"planner {v}", "measured planner" if v != "privileged" else "privileged planner", x.tumour_control,
                x.dsn_days, x.prolonged_severe, x.cum_dose, len(x))
        if noise == "clean":
            for m, x in o[o.budget == 10.0].groupby("method"):
                add(f"oracle {m} B=10", "full-information oracle", x.tc, x.dsn, x.prolonged, x.cum_dose, len(x))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "planner" / "planner_vs_policies.csv", index=False)
    return df


def planner_bootstrap(planner_csv: Path, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Patient-pair bootstrap (pairs resampled jointly for every policy and the frontier rules) of adj against the
    published titration frontier and of the difference to LXn, on the planner's pairs."""
    import numpy as np

    p = pd.read_csv(planner_csv)
    pairs = sorted(set(zip(p.patient_id, p.anc_set)))
    e = stored_policy_rows(set(pairs))
    rng = np.random.default_rng(seed)
    out = []
    for noise in ("clean", "medium"):
        tabs = {f"planner {v}": x.groupby(["patient_id", "anc_set"])[["tumour_control", "dsn_days"]].mean()
                for v, x in p[p.noise == noise].groupby("variant")}
        for g in ("lex_noise_k10", "s1_lex_sac_stage3", "s3_lex_masac_stage3", "tuned_titrate_k5", "tuned_titrate_k10",
                  "tuned_titrate_k15", "tuned_titrate_k20"):
            x = e[(e.noise == noise) & (e.group == g)]
            tabs[g] = x.groupby(["patient_id", "anc_set"])[["tumour_control", "dsn_days"]].mean()
        idx = pd.MultiIndex.from_tuples(pairs, names=["patient_id", "anc_set"])
        tabs = {k: v.reindex(idx) for k, v in tabs.items()}
        rules = [k for k in tabs if k.startswith("tuned_titrate")]

        def adj(sample, tabs=tabs, rules=rules):
            pts = [(float(tabs[r].tumour_control.iloc[sample].mean()), float(tabs[r].dsn_days.iloc[sample].mean()))
                   for r in rules]
            return {k: float(v.tumour_control.iloc[sample].mean()) - polyline(float(v.dsn_days.iloc[sample].mean()),
                                                                            pts)[0]
                    for k, v in tabs.items() if not k.startswith("tuned_titrate")}

        point = adj(np.arange(len(pairs)))
        boots = [adj(rng.integers(0, len(pairs), len(pairs))) for _ in range(n_boot)]
        for k in point:
            b = np.array([x[k] for x in boots])
            d = np.array([x[k] - x["lex_noise_k10"] for x in boots])
            out.append({"noise": noise, "policy": k, "adj": point[k], "adj_lo": float(np.percentile(b, 2.5)),
                        "adj_hi": float(np.percentile(b, 97.5)), "minus_LXn": point[k] - point["lex_noise_k10"],
                        "minus_LXn_lo": float(np.percentile(d, 2.5)), "minus_LXn_hi": float(np.percentile(d, 97.5))})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "planner" / "planner_bootstrap.csv", index=False)
    return df
