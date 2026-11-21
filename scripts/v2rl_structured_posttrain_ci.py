#!/usr/bin/env python
"""Uncertainty intervals for the post-training critic diagnostic (research only; simulated patients).

    python scripts/v2rl_structured_posttrain_ci.py --dir results/v2rl/structured_critic/online/posttrain

Reads the saved rows of scripts/v2rl_structured_posttrain.py (cohort 9, 24 new patients; no new simulation) and
re-scores every arm's own best.pt critics on its own patient-paired counterfactuals, exactly as that script does
(the pooled point estimates must reproduce critic_quality.csv). Each critic is scored on its own policy's states and
continuation, so the arms' pair sets differ; the patients are the same.
Intervals for the levels and for A2-A1 and C2-C1:
  hierarchical bootstrap 95%: patients resampled jointly for every arm; seeds resampled jointly within an algorithm
    family (A1/A2 and C1/C2 share seed indices, i.e. paired);
  seed-level t 95% (df 4): paired over seeds for the contrasts, one-sample for the levels (patients fixed).
Metrics: balanced accuracy, lower-is-better recall, higher-is-better recall (material pairs |dG| >= 0.005); decision
regret of the critic's argmax over the candidate doses, and that regret minus always-highest's regret; gradient-
direction balanced accuracy (few states for the structured arms: their own doses are often within 5 mg/m^2 of the
100 mg/m^2 maximum, where the central difference does not exist).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_critic_fix as cf  # noqa: E402
import v2rl_offline_critic as oc  # noqa: E402
import v2rl_structured_critic as sc  # noqa: E402
import v2rl_structured_posttrain as pt  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

FAMILY = {"A1": "A", "A2": "A", "C1": "C", "C2": "C"}
CONTRASTS = (("A2", "A1"), ("C2", "C1"))
SEEDS = range(5)


def score(rows: pd.DataFrame) -> pd.DataFrame:
    obs = [f"o{k}" for k in range(27)]
    sv = []
    for label, base in pt.RUNS.items():
        for s in SEEDS:
            run = f"{base}/seed_{s}"
            df = rows[rows.run == run]
            if df.empty:
                raise SystemExit(f"no rows for {run}")
            lr = load_learner(ROOT / run / "best.pt")
            sv.append(oc.critic_outputs(lr.critic1, lr.critic2, oc._Data(df, obs)).assign(arm_label=label))
    return pd.concat(sv, ignore_index=True)


def cells(sv: pd.DataFrame) -> tuple[dict, list]:
    """Per arm: array [seed, patient, k] of sufficient statistics
    k = n_up, n_down, correct_up, correct_down, n_states, regret_critic_sum, regret_excess_sum, and for the
    gradient direction (sign of dQ1/d dose at the own dose vs the +-5 mg/m^2 central difference of G):
    n_up, n_down, correct_up, correct_down."""
    pats = sorted(sv.pidx.unique())
    pm = cf._pair_frame(sv)
    pm = pm[pm.dG.abs() >= oc.MATERIAL]
    reg = cf._regret(sv)
    gs = sc._grad_states(sv)
    out = {}
    for label in pt.RUNS:
        lab_runs = {f"{pt.RUNS[label]}/seed_{s}" for s in SEEDS}
        arm_names = set(sv[sv.run.isin(lab_runs)].arm.unique())
        A = np.zeros((len(SEEDS), len(pats), 11))
        p = pm[pm.arm.isin(arm_names)]
        r = reg[reg.arm.isin(arm_names)]
        gg = gs[gs.arm.isin(arm_names)]
        for si, s in enumerate(SEEDS):
            ps, rs, gss = p[p.seed == s], r[r.seed == s], gg[gg.seed == s]
            for pj, q in enumerate(pats):
                x, y, z = ps[ps.pidx == q], rs[rs.pidx == q], gss[gss.pidx == q]
                up, gup = x.dG > 0, z.cd > 0
                A[si, pj] = [up.sum(), (~up).sum(), ((x.dQ > 0) & up).sum(), ((x.dQ < 0) & ~up).sum(), len(y),
                             y.critic.sum(), (y.critic - y.always_highest).sum(), gup.sum(), (~gup).sum(),
                             ((z.g > 0) & gup).sum(), ((z.g < 0) & ~gup).sum()]
        out[label] = A
    return out, pats


def metrics(T: np.ndarray) -> dict:
    """T = summed sufficient statistics (last axis k)."""
    with np.errstate(divide="ignore", invalid="ignore"):  # a cell set without one class gives NaN (dropped)
        tpr, tnr = T[..., 2] / T[..., 0], T[..., 3] / T[..., 1]
        gtpr, gtnr = T[..., 9] / T[..., 7], T[..., 10] / T[..., 8]
        return {"balanced_acc": 0.5 * (tpr + tnr), "TNR_lower": tnr, "TPR_higher": tpr,
                "regret_critic": T[..., 5] / T[..., 4], "regret_excess_vs_always_highest": T[..., 6] / T[..., 4],
                "grad_balanced": 0.5 * (gtpr + gtnr), "n_grad_states": T[..., 7] + T[..., 8]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/v2rl/structured_critic/online/posttrain")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    d = ROOT / a.dir
    rows = pd.read_csv(d / "posttrain_rows.csv.gz")
    sv = score(rows)
    C, pats = cells(sv)
    # reproduce the saved pooled point estimates
    saved = pd.read_csv(d / "critic_quality.csv").set_index("arm")
    for L, A in C.items():
        m = metrics(A.sum((0, 1)))
        for k, ks in (("balanced_acc", "balanced_acc"), ("TNR_lower", "TNR_lower"), ("TPR_higher", "TPR_higher"),
                      ("regret_critic", "regret_critic"), ("grad_balanced", "grad_balanced"),
                      ("n_grad_states", "n_grad_states")):
            if abs(m[k] - saved.loc[L, ks]) > 5e-4:
                raise SystemExit(f"point estimate {L} {k} {m[k]:.5f} != saved {saved.loc[L, k]:.5f}")
    rng = np.random.default_rng(20261116)
    n_s, n_p = len(SEEDS), len(pats)
    reps = {L: [] for L in C}
    for _ in range(a.boot):
        wp = np.bincount(rng.integers(0, n_p, n_p), minlength=n_p).astype(float)
        ws = {f: np.bincount(rng.integers(0, n_s, n_s), minlength=n_s).astype(float) for f in ("A", "C")}
        for L, A in C.items():
            reps[L].append(metrics(np.einsum("s,p,spk->k", ws[FAMILY[L]], wp, A)))
    keys = list(metrics(C["A1"].sum((0, 1))))
    R = {L: pd.DataFrame(v) for L, v in reps.items()}
    per_seed = {L: pd.DataFrame(metrics(A.sum(1))) for L, A in C.items()}  # patients fixed
    out = []
    for L, A in C.items():
        pt_ = metrics(A.sum((0, 1)))
        for k in keys:
            x = per_seed[L][k].to_numpy()
            x = x[np.isfinite(x)]
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            out.append({"row": L, "metric": k, "point": pt_[k], "boot_lo": np.nanpercentile(R[L][k], 2.5),
                        "boot_hi": np.nanpercentile(R[L][k], 97.5), "t_lo": x.mean() - h, "t_hi": x.mean() + h,
                        "per_seed": " ".join(f"{v:.3f}" for v in x), "called": ""})
    for x_, y_ in CONTRASTS:
        px, py = metrics(C[x_].sum((0, 1))), metrics(C[y_].sum((0, 1)))
        for k in keys:
            bd = R[x_][k] - R[y_][k]
            dd = per_seed[x_][k].to_numpy() - per_seed[y_][k].to_numpy()
            dd = dd[np.isfinite(dd)]
            h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            t_lo, t_hi = dd.mean() - h, dd.mean() + h
            point = px[k] - py[k]
            excl = (lo > 0 or hi < 0) and (t_lo > 0 or t_hi < 0)
            out.append({"row": f"{x_}-{y_}", "metric": k, "point": point, "boot_lo": lo, "boot_hi": hi,
                        "t_lo": t_lo, "t_hi": t_hi, "per_seed": " ".join(f"{v:+.3f}" for v in dd),
                        "called": ("higher" if point > 0 else "lower") if excl else "no detectable difference"})
    res = pd.DataFrame(out)
    res.to_csv(d / "critic_quality_ci.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
