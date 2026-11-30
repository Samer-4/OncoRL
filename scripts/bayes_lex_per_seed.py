"""Per-seed evaluation summaries of the Bayesian lexicographic study (S22) from the frozen evaluation rows.

Reporting only (research simulation; no clinical claim). Nothing is trained, tuned or re-evaluated: the script reads
the stored evaluation rows (``results/studies/bayes_lex/eval/**/episodes.csv``, SHA-256 in
``results/studies/bayes_lex/ARTIFACTS.sha256``) and the committed report tables, and recomputes per-seed metrics with
the study's own panel code (``bayeslex.analysis.view`` / ``_augment`` / ``panel`` and ``Panel.per_seed``), i.e. the
same per-seed quantities that the seed-level t intervals of the report use.

Outputs (``results/studies/bayes_lex/report/per_seed/``):

* ``per_seed_metrics.csv``  one row per view x arm x seed (cohort, noise, checkpoint, metrics);
* ``per_seed_summary.csv``  one row per view x arm: mean, SD, min, max over seeds, and the existing 95 % hierarchical
  bootstrap intervals copied from the committed ``arms_<view>.csv`` tables (not recomputed);
* ``README.md``             definitions and provenance.

Usage: ``.venv/bin/python scripts/bayes_lex_per_seed.py``
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.v2rl.contrib.bayeslex import analysis as A
from oncorl.v2rl.contrib.bayeslex import arms as AR
from oncorl.v2rl.contrib.bayeslex import evaluate as E
from oncorl.v2rl.contrib.bayeslex import frontier as FR
from oncorl.v2rl.contrib.extbench import rules as XR

REPORT = Path("results/studies/bayes_lex/report")
OUT = REPORT / "per_seed"
VIEWS = (("test", "medium"), ("test", "clean"), ("test", "high"), ("test", "low"), ("validation", "medium"),
         ("validation", "clean"), ("dev", "medium"))
# cohort ledger (docs/research/cohort_ledger.md): index, name, patient range used by the set
COHORT = {"test": (12, "bayes_lex_test", "0-199", "one-shot pre-registered test cohort"),
          "validation": (1, "validation", "100-199", "validation reporting patients"),
          "dev": (1, "validation", "25-99", "validation development patients")}
LABEL = {"BLX": "Bayesian LexTD3", "LXn": "noise-aware LexTD3 (S17 champion)", "BTD3": "Bayesian TD3",
         "TD3n": "noise-aware TD3", "RULE": "optimised titration rule", "TD3c": "clean-trained TD3 (historical)",
         "BLX_alt": "Bayesian LexTD3, other checkpoint rule", "BTD3_alt": "Bayesian TD3, other checkpoint rule",
         "TD3n_alt": "noise-aware TD3, other checkpoint rule"}
ROLE = {"BLX": "primary", "LXn": "primary", "BTD3": "primary", "TD3n": "primary", "RULE": "primary",
        "TD3c": "reference", "BLX_alt": "sensitivity", "BTD3_alt": "sensitivity", "TD3n_alt": "sensitivity"}
METRICS = ("tc", "dsn", "viol_share", "cum_dose", "adj")


def _choices() -> pd.DataFrame:
    c = pd.read_csv(AR.STUDY / "selection" / "checkpoint_choices.csv")
    rows = []
    for r in c.itertuples():
        native = r.native
        other = "historical" if native == "pls" else "pls"
        for lab, rule in ((r.arm, native), (f"{r.arm}_alt", other)):
            rows.append({"arm": lab, "seed": int(r.seed), "selection_rule": rule,
                         "selection_reason": r.pls_reason if rule == "pls" else "historical best.pt rule"})
    return pd.DataFrame(rows)


def per_seed(ep: pd.DataFrame, set_name: str, noise: str) -> pd.DataFrame:
    fr = FR.frontier_rules(noise)
    rows, present, _ = A.view(ep, set_name, noise, fr, order=A.ORDER + A.SENSITIVITY)
    if rows is None:
        return pd.DataFrame()
    fx = ep[(ep.set == set_name) & (ep.noise == noise) & (ep.arm == "FIXED100")]
    rows = A._augment(rows, fx)
    p = A.panel(rows, present, fr)
    ps = p.per_seed()
    d = ep[(ep.set == set_name) & (ep.noise == noise)]
    out = []
    for lab in present:
        g = rows[rows.group == f"arm_{lab}"]
        extra = g.groupby("seed").agg(n_episodes=("tumour_control", "size"), viol_share=("viol", "mean"),
                                      cum_dose=("cum_dose", "mean"),
                                      prolonged_severe=("prolonged_severe", "mean")).reset_index()
        m = ps[lab].merge(extra, on="seed")
        if lab == "RULE":
            m["checkpoint"] = XR.comparator_group()
            m["checkpoint_run"] = "deterministic rule (tuned on training patients 0-199)"
        else:
            ck = d[d.arm == lab].groupby("seed").agg(checkpoint=("ckpt", "first"),
                                                     n_ckpt=("ckpt", "nunique")).reset_index()
            if (ck.n_ckpt != 1).any():
                raise RuntimeError(f"{lab}: more than one checkpoint per seed in {set_name}/{noise}")
            spec = {int(s["seed"]): s.get("run", "") for s in AR.specs(lab)}
            m = m.merge(ck[["seed", "checkpoint"]], on="seed", how="left")
            m["checkpoint_run"] = [spec.get(int(s), "") for s in m.seed]
        idx, name, pts, use = COHORT[set_name]
        m = m.assign(view=f"{set_name}_{noise}", set=set_name, cohort_index=idx, cohort_name=name,
                     patients=pts, anc_models=4, cohort_use=use, noise=noise, arm=lab, arm_label=LABEL[lab],
                     role=ROLE[lab], deterministic=lab == "RULE", primary_view=(set_name, noise) == ("test", "medium"))
        out.append(m)
    df = pd.concat(out, ignore_index=True)
    df = df.merge(_choices(), on=["arm", "seed"], how="left")
    df.loc[df.arm == "RULE", ["selection_rule", "selection_reason"]] = ["n/a", "deterministic rule"]
    df.loc[df.arm == "LXn", ["selection_rule", "selection_reason"]] = ["pls (S17)", "frozen S17 champion selection"]
    df.loc[df.arm == "TD3c", ["selection_rule", "selection_reason"]] = ["historical", "historical best.pt"]
    return df


def _existing_intervals(view: str) -> pd.DataFrame:
    parts = []
    for f in (REPORT / f"arms_{view}.csv", REPORT / f"arms_{view}_sensitivity.csv"):
        if f.exists():
            parts.append(pd.read_csv(f))
    if not parts:
        return pd.DataFrame(columns=["arm"])
    a = pd.concat(parts, ignore_index=True).drop_duplicates("arm", keep="first")
    keep = {"tc": "tc", "dsn": "dsn", "adj": "adj", "viol_share": "viol_share", "cum_dose": "cum_dose"}
    cols = {"arm": "arm"}
    for k in keep:
        for suf in ("", "_lo", "_hi"):
            if f"{k}{suf}" in a:
                cols[f"{k}{suf}"] = f"{k}_pooled" if suf == "" else f"{k}_boot{suf}95"
    if "supported" in a:
        cols["supported"] = "supported_pooled"
    return a[list(cols)].rename(columns=cols)


def summary(ps: pd.DataFrame) -> pd.DataFrame:
    keys = ["view", "set", "cohort_index", "cohort_name", "patients", "noise", "arm", "arm_label", "role",
            "deterministic"]
    out = []
    for k, g in ps.groupby(keys, sort=False):
        r = dict(zip(keys, k))
        r["n_seeds"] = int(g.seed.nunique())
        r["n_episodes_per_seed"] = int(g.n_episodes.iloc[0])
        r["checkpoints"] = ";".join(f"s{int(s)}:{c}" for s, c in zip(g.seed, g.checkpoint))
        r["selection_rule"] = g.selection_rule.iloc[0]
        for m in METRICS:
            x = g[m].to_numpy(float)
            r[f"{m}_mean"] = float(x.mean())
            r[f"{m}_sd"] = float(x.std(ddof=1)) if len(x) > 1 else np.nan
            r[f"{m}_min"], r[f"{m}_max"] = float(x.min()), float(x.max())
        r["seeds_supported"] = int(g.supported.sum())
        out.append(r)
    s = pd.DataFrame(out)
    parts = []
    for v, g in s.groupby("view", sort=False):
        parts.append(g.merge(_existing_intervals(v), on="arm", how="left"))
    return pd.concat(parts, ignore_index=True)


def check(ps: pd.DataFrame, sm: pd.DataFrame) -> list[str]:
    """Per-seed means must reproduce the committed pooled point estimates of TC, DSN, P(DSN>10) and dose (balanced
    panel: mean of seed means = pooled mean). adj is non-linear in DSN, so its seed mean is reported separately."""
    bad = []
    for r in sm.itertuples():
        for m in ("tc", "dsn", "viol_share", "cum_dose"):
            pooled = getattr(r, f"{m}_pooled", np.nan)
            if np.isfinite(pooled) and abs(getattr(r, f"{m}_mean") - pooled) > 1e-9 * max(1.0, abs(pooled)):
                bad.append(f"{r.view} {r.arm} {m}: seed mean {getattr(r, f'{m}_mean')} != committed {pooled}")
    return bad


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ep = E.load_all(E.OUT)
    ps = pd.concat([per_seed(ep, s, n) for s, n in VIEWS], ignore_index=True)
    first = ["view", "set", "cohort_index", "cohort_name", "patients", "anc_models", "cohort_use", "noise",
             "primary_view", "arm", "arm_label", "role", "deterministic", "seed", "checkpoint_run", "checkpoint",
             "selection_rule", "selection_reason", "n_episodes", *METRICS, "prolonged_severe", "supported"]
    ps = ps[first]
    sm = summary(ps)
    bad = check(ps, sm)
    if bad:
        print("\n".join(bad))
        return 1
    ps.to_csv(OUT / "per_seed_metrics.csv", index=False, float_format="%.6g")
    sm.to_csv(OUT / "per_seed_summary.csv", index=False, float_format="%.6g")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = hashlib.sha256((AR.STUDY / "ARTIFACTS.sha256").read_bytes()).hexdigest()
    (OUT / "README.md").write_text(README.format(commit=commit, manifest=manifest, n=len(ps)))
    print(f"wrote {len(ps)} per-seed rows and {len(sm)} summary rows to {OUT}; checks passed")
    return 0


README = """# Per-seed evaluation summaries (S22, Bayesian lexicographic TD3)

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated.

Derived from the frozen evaluation rows only: no training, tuning, checkpoint change or new evaluation. Generated by
`scripts/bayes_lex_per_seed.py` at commit `{commit}` from the rows listed (with SHA-256) in
`results/studies/bayes_lex/ARTIFACTS.sha256` (manifest SHA-256 `{manifest}`). {n} per-seed rows.

## Files

| file | content |
|---|---|
| `per_seed_metrics.csv` | one row per view x arm x training seed |
| `per_seed_summary.csv` | one row per view x arm: mean, SD (ddof = 1), min, max over seeds; committed 95 % CIs |

## Views and cohorts

| view | cohort (ledger index, name) | patients | role |
|---|---|---|---|
| `test_medium` | 12, `bayes_lex_test` | 0-199 x 4 ANC models | **primary** (pre-registered, evaluated once) |
| `test_clean`, `test_high`, `test_low` | 12, `bayes_lex_test` | 0-199 x 4 | secondary noise levels |
| `validation_medium`, `validation_clean` | 1, `validation` | 100-199 x 4 | secondary (LXn was selected here in S17) |
| `dev_medium` | 1, `validation` | 25-99 x 4 | development |

Each learned arm has 5 independent training seeds (0-4); `checkpoint` is the evaluated checkpoint read from the
evaluation rows, `selection_rule` the rule that chose it (`checkpoint_choices.csv`; native rule: PLS for the
lexicographic arms, historical best.pt for the standard TD3 arms; `*_alt` = the other rule, sensitivity only).
`RULE` is the deterministic optimised titration rule `T_s90_d30_u20_th1.5`, replicated over the five seed labels
exactly as in the analysis panel (SD = 0 by construction).

## Metrics

| column | definition |
|---|---|
| `tc` | tumour control probability, mean over the seed's episodes |
| `dsn` | days of severe neutropenia (ANC < 0.5), mean |
| `viol_share` | P(DSN > 10 days), the per-patient toxicity budget violation rate |
| `cum_dose` | cumulative docetaxel dose, mg/m2 |
| `prolonged_severe` | share of episodes with a prolonged severe-neutropenia run |
| `adj` | matched-toxicity tumour control: `tc - F(dsn)`, F = the view's dense rule frontier (`Panel.per_seed`) |
| `supported` | the seed's DSN lies inside the frontier's DSN range (no extrapolation) |

`*_mean` of `tc`, `dsn`, `viol_share` and `cum_dose` equals the committed pooled point estimate (checked when the
file is written). `adj_mean` is the mean of the per-seed `adj` values that the seed-level t intervals use; the
committed pooled estimate `adj_pooled` applies F to the pooled DSN, so the two differ slightly because F is
non-linear. `*_pooled` and `*_boot_lo95` / `*_boot_hi95` are copied unchanged from `report/arms_<view>.csv`
(and `arms_test_medium_sensitivity.csv` for `*_alt`): hierarchical patient x seed bootstrap, 2000 replicates.
Contrast intervals (bootstrap and seed-level t, Bonferroni m = 4) are in `report/contrasts_<view>.csv`.
"""

if __name__ == "__main__":
    sys.exit(main())
