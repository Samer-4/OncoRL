#!/usr/bin/env python
"""Phase 1 root-cause diagnosis of critic dose ranking (research only; simulated patients; EXPLORATORY).

    python scripts/v2rl_critic_diagnosis.py --out results/v2rl/critic_fix/diagnosis

Uses only cached counterfactual data: cohort 4 (48 patients, results/v2rl/offline_critic) and cohort 5 (80
patients, results/v2rl/offline_critic_diff, whose evaluation partition is already consumed). Also uses saved
checkpoints, replay buffers and the saved B/C critics. It never simulates, and never touches the test cohort, the
audit cohort or any future confirmation patients.

Explanations probed:
  A  imbalanced signal: higher-is-better recall (TPR), lower-is-better recall (TNR), balanced accuracy, state-level
     decision regret against always-highest / always-lowest / own-dose rules, gradient direction, ΔQ-vs-ΔG
     calibration
  B  information: class-balanced logistic and MLP classifiers of sign(ΔG), patient-grouped 5-fold CV. Feature
     sets: dose-only, + the agent's own 27 observations (deployable), + hidden simulator parameters (ORACLE,
     diagnosis only; never used by any policy or critic)
  C  value signal: variance of G between states vs within states (the size of action effects), level calibration
     of Q, Q1 vs min(Q1, Q2) vs Q2 ranking, replay action spread around the current policy
  D  support: balanced accuracy by boundary proximity, change size, ANC model, cycle, observed toxicity state and
     local replay coverage
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_offline_critic as oc  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

C4, C5 = "results/v2rl/offline_critic/dataset_rows.csv.gz", "results/v2rl/offline_critic_diff/dataset_rows.csv.gz"
CRIT_DIR = "results/v2rl/offline_critic_diff/critics"
OBS = [f"o{k}" for k in range(27)]


def load_rows() -> pd.DataFrame:
    c4 = pd.read_csv(ROOT / C4).assign(cohort=4)
    c5 = pd.read_csv(ROOT / C5).assign(cohort=5)
    c5["pidx"] = c5.pidx + 1000
    cols = [c for c in c4.columns if c in c5.columns]
    r = pd.concat([c4[cols], c5[cols]], ignore_index=True)
    r["c5_role"] = np.where(r.cohort == 5, (r.pidx - 1000).map(lambda p: ["eval", "eval", "val", "train", "train"]
                                                               [(p % 20) // 4]), "c4")
    return r


def hidden_features(rows: pd.DataFrame) -> pd.DataFrame:
    """ORACLE-only features (diagnosis): the patient's random-effect deviates, its ANC model, and its fixed-100
    susceptibility. Reconstructed from the deterministic draws."""
    out = []
    for p in sorted(rows.pidx.unique()):
        ci, name, i = (4, "offline_critic", p) if p < 1000 else (5, "offline_critic2", p - 1000)
        d = pop.draw_patient(oc.MASTER_SEED, name, ci, int(i))
        out.append({"pidx": p, **{f"z_{k}": v for k, v in sorted(d.z.items())}})
    h = pd.DataFrame(out)
    first = rows.groupby("pidx")[["dsn_fixed100", "tc_fixed100", "anc_set"]].first().reset_index()
    h = h.merge(first, on="pidx")
    for k, a in enumerate(ANC_SETS):
        h[f"anc_{k}"] = (h.anc_set == a).astype(float)
    return h.drop(columns="anc_set")


def critic_values(rows: pd.DataFrame) -> pd.DataFrame:
    """Q1, Q2, dQ1/da for A (existing), and for the saved B and C critics, at every row (batched)."""
    outs = []
    for (arm, seed, run), df in rows.groupby(["arm", "seed", "run"]):
        lr = load_learner(ROOT / run / "best.pt")
        d = oc._Data(df, OBS)
        res = df[["arm", "seed", "pidx", "state_kind", "tag", "dose"]].copy()
        for v in ("A", "B", "C"):
            if v == "A":
                c1, c2 = lr.critic1, lr.critic2
            else:
                import copy

                c1, c2 = copy.deepcopy(lr.critic1), copy.deepcopy(lr.critic2)
                ck = torch.load(ROOT / CRIT_DIR / f"{arm}_seed{seed}_{v}.pt")
                c1.load_state_dict(ck["critic1"])
                c2.load_state_dict(ck["critic2"])
            o = oc.critic_outputs(c1, c2, d)
            res[f"Q1_{v}"], res[f"Q2_{v}"], res[f"g_{v}"] = o.Q1.to_numpy(), o.Q2.to_numpy(), o.dQ1_da.to_numpy()
        outs.append(res)
    return pd.concat(outs).reset_index(drop=True)


def pairs(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    key = ["arm", "seed", "pidx", "state_kind"]
    keep = key + ["dose", "tag", "G", "d0", "course", "anc_set", "cohort", "c5_role", "dsn_fixed100", "cover"] + cols
    m = df[keep].merge(df[keep], on=key, suffixes=("_i", "_j"))
    m = m[m.dose_i < m.dose_j - 1e-9].copy()
    m["dG"] = m.G_j - m.G_i
    m["gap"] = m.dose_j - m.dose_i
    return m


def recall_table(p: pd.DataFrame, qcols: list[str], material: float = oc.MATERIAL) -> pd.DataFrame:
    p = p[p.dG.abs() >= material]
    up = p.dG > 0
    rows = []
    for q in qcols:
        dq = p[f"{q}_j"] - p[f"{q}_i"]
        tpr, tnr = float((dq[up] > 0).mean()), float((dq[~up] < 0).mean())
        rows.append({"critic": q, "n_pairs": len(p), "share_higher_better": float(up.mean()), "TPR_higher": tpr,
                     "TNR_lower": tnr, "balanced_acc": (tpr + tnr) / 2, "raw_acc": float(((dq > 0) == up).mean()),
                     "says_higher": float((dq > 0).mean()),
                     "pair_regret": float((p.dG.abs() * ((dq > 0) != up)).mean())})
    return pd.DataFrame(rows)


def state_regret(df: pd.DataFrame, qcols: list[str]) -> pd.DataFrame:
    key = ["arm", "seed", "pidx", "state_kind"]
    g = df.groupby(key)
    best = g.G.transform("max")
    out = {"own dose": df[df.tag == "own"].assign(r=lambda x: best[x.index] - x.G).r.mean(),
           "always highest": (best - df.G)[df.dose == g.dose.transform("max")].mean(),
           "always lowest": (best - df.G)[df.dose == g.dose.transform("min")].mean(),
           "uniform random": (best - df.G).mean()}
    for q in qcols:
        pick = df[f"Q1_{q}"] == g[f"Q1_{q}"].transform("max")
        out[f"critic {q} argmax"] = (best - df.G)[pick].mean()
    return pd.DataFrame([{"rule": k, "mean_regret": float(v)} for k, v in out.items()])


# ---------------------------------------------------------------- B: information
def _fit(X, y, w, hidden: int, epochs: int = 300, seed: int = 0):
    torch.manual_seed(seed)
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                  torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        net = torch.nn.Linear(X.shape[1], 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss(weight=w)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(net(X)[:, 0], y)
        loss.backward()
        opt.step()
    return net


def info_cv(p: pd.DataFrame, feats: dict[str, list[str]], folds: int = 5) -> pd.DataFrame:
    """Patient-grouped CV balanced accuracy and AUC of sign(ΔG) from each feature set (class-balanced)."""
    p = p[p.dG.abs() >= oc.MATERIAL].reset_index(drop=True)
    y = (p.dG > 0).to_numpy(np.float32)
    pats = np.array(sorted(p.pidx.unique()))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(rng.permutation(pats), np.arange(len(pats)) % folds))
    fid = p.pidx.map(fold_of).to_numpy()
    rows = []
    for name, cols in feats.items():
        X_all = p[cols].to_numpy(np.float32)
        for model, hidden in (("logistic", 0), ("mlp", 64)):
            score = np.zeros(len(p), np.float32)
            for f in range(folds):
                tr, te = fid != f, fid == f
                mu, sd = X_all[tr].mean(0), X_all[tr].std(0) + 1e-6
                Xt = torch.tensor((X_all[tr] - mu) / sd)
                yt = torch.tensor(y[tr])
                w = torch.where(yt > 0, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))
                net = _fit(Xt, yt, w, hidden)
                with torch.no_grad():
                    score[te] = net(torch.tensor((X_all[te] - mu) / sd))[:, 0].numpy()
            pred = score > 0
            tpr, tnr = float(pred[y == 1].mean()), float((~pred)[y == 0].mean())
            order = np.argsort(score)
            ranks = np.empty(len(score))
            ranks[order] = np.arange(1, len(score) + 1)
            n1, n0 = (y == 1).sum(), (y == 0).sum()
            auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
            rows.append({"features": name, "model": model, "n_features": len(cols), "n_pairs": len(p),
                         "TPR_higher": tpr, "TNR_lower": tnr, "balanced_acc": (tpr + tnr) / 2, "auc": auc})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C/D helpers
def replay_support(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Per run: spread of replay actions around the current deterministic policy, and local coverage of each
    counterfactual dose (share of replay transitions at the same decision index within 5 mg)."""
    spread, cover = [], pd.Series(np.nan, index=rows.index)
    for (arm, seed, run), df in rows.groupby(["arm", "seed", "run"]):
        lr = load_learner(ROOT / run / "best.pt")
        z = np.load(ROOT / run / "last_buffer.npz")
        n = int(z["size"])
        obs, acts = z["obs"][:n], z["actions"][:n]
        with torch.no_grad():
            pi = lr.actions(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        d_rep, d_pi = np.ravel(lr.to_dose(acts)), np.ravel(lr.to_dose(pi))
        diff = d_rep - d_pi
        spread.append({"arm": arm, "seed": seed, "sd_mg": float(diff.std()), "within5": float((np.abs(diff) <= 5).mean()),
                       "within10": float((np.abs(diff) <= 10).mean()), "within20": float((np.abs(diff) <= 20).mean())})
        idx = np.round(obs[:, 1] * 8).astype(int)
        for k, g in df.groupby(np.round(df.o1 * 8).astype(int)):
            same = d_rep[idx == k]
            cover.loc[g.index] = [(np.abs(same - x) <= 5.0).mean() if len(same) else np.nan for x in g.dose]
    return pd.DataFrame(spread), cover


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v2rl/critic_fix/diagnosis")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0, timing = time.time(), {}
    torch.set_num_threads(4)
    rows = load_rows()
    qv = critic_values(rows)
    rows = rows.merge(qv, on=["arm", "seed", "pidx", "state_kind", "tag", "dose"], validate="one_to_one")
    rows["Q1_min"] = np.minimum(rows.Q1_A, rows.Q2_A)
    rows = rows.rename(columns={"Q1_A": "Q1_A", "Q2_A": "Q2_Atwin"})
    spread, cover = replay_support(rows)
    rows["cover"] = cover
    timing["critic_values_and_support_s"] = time.time() - t0
    qcols = ["Q1_A", "Q2_Atwin", "Q1_min", "Q1_B", "Q1_C"]
    pp = pairs(rows, qcols)
    # ---------------- A: imbalance / recalls / regret / gradients
    rec = recall_table(pp, qcols).assign(subset="all cached patients")
    rec5 = recall_table(pp[pp.c5_role_i == "eval"], qcols).assign(subset="cohort-5 eval (consumed)")
    reg = pd.concat([state_regret(rows.rename(columns={"Q1_A": "Q1_A"}), ["A", "B", "C"]).assign(
        subset="all cached patients"),
        state_regret(rows[rows.c5_role == "eval"], ["A", "B", "C"]).assign(subset="cohort-5 eval (consumed)")])
    own = rows[rows.tag == "own"].set_index(["arm", "seed", "pidx", "state_kind"])
    loc = rows.pivot_table(index=["arm", "seed", "pidx", "state_kind"], columns="tag", values="G")
    ok = loc.m5.notna() & loc.p5.notna()
    cd = (loc.p5 - loc.m5)[ok]
    cd = cd[cd.abs() >= oc.MATERIAL]
    grad = []
    for v in ("A", "B", "C"):
        g = own.loc[cd.index, f"g_{v}"]
        up = cd > 0
        tpr, tnr = float((g[up] > 0).mean()), float((g[~up] < 0).mean())
        grad.append({"critic": v, "n_states": len(cd), "share_up_better": float(up.mean()), "TPR_up": tpr,
                     "TNR_down": tnr, "balanced_acc": (tpr + tnr) / 2})
    grad = pd.DataFrame(grad)
    # ---------------- C: value signal
    key = ["arm", "seed", "pidx", "state_kind"]
    sm = rows.groupby(key).G.transform("mean")
    var = {"sd_between_states": float(rows.groupby(key).G.mean().std()), "sd_within_state": float((rows.G - sm).std()),
           "sd_dG_material_pairs": float(pp[pp.dG.abs() >= oc.MATERIAL].dG.std()),
           "median_abs_dG_10mg_vs_own": float(pp[(pp.gap.between(9.5, 10.5)) & ((pp.tag_i == "own") |
                                                                                 (pp.tag_j == "own"))].dG.abs().median())}
    lev = []
    for v in ("A", "B", "C"):
        o = rows[rows.tag == "own"]
        q = o[f"Q1_{v}"]
        lev.append({"critic": v, "pearson_Q_G_levels": float(np.corrcoef(q, o.G)[0, 1]),
                    "rmse": float(np.sqrt(((q - o.G) ** 2).mean())), "bias": float((q - o.G).mean()),
                    "sd_Q_levels": float(q.std()), "sd_G_levels": float(o.G.std())})
    lev = pd.DataFrame(lev)
    # within-state slope of Q against dose vs true within-state slope (action-effect magnitude the critic encodes)
    def _slopes(df, col):
        return df.groupby(key).apply(lambda s: np.polyfit(s.dose, s[col], 1)[0] if s.dose.nunique() > 2 else np.nan)
    sl = pd.DataFrame({"true": _slopes(rows, "G"), "A": _slopes(rows, "Q1_A"), "C": _slopes(rows, "Q1_C")}).dropna()
    slopes = {"corr_true_vs_A_within_state_slope": float(sl.true.corr(sl.A)),
              "corr_true_vs_C_within_state_slope": float(sl.true.corr(sl.C)),
              "sd_true_slope_per_10mg": float(10 * sl.true.std()), "sd_A_slope_per_10mg": float(10 * sl.A.std()),
              "mean_true_slope_per_10mg": float(10 * sl.true.mean()), "mean_A_slope_per_10mg": float(10 * sl.A.mean()),
              "share_states_true_slope_positive": float((sl.true > 0).mean())}
    timing["A_and_C_s"] = time.time() - t0
    # ---------------- B: information (patient-grouped CV)
    hid = hidden_features(rows)
    zc = [c for c in hid.columns if c.startswith("z_")]
    pinfo = pairs(rows.merge(hid, on="pidx", how="left", suffixes=("", "_h")),
                  OBS + zc + ["anc_0", "anc_1", "anc_2", "anc_3", "tc_fixed100"])
    for k in ("dose_i", "dose_j", "d0_i", "course_i", "gap"):
        pinfo[k] = pinfo[k].astype(float)
    pinfo["algo"] = (pinfo.arm == "C1").astype(float)
    dose_only = ["dose_i", "dose_j", "d0_i", "gap", "algo"]
    observable = dose_only + [f"{c}_i" for c in OBS]
    oracle = observable + [f"{c}_i" for c in zc] + [f"anc_{k}_i" for k in range(4)] + ["dsn_fixed100_i",
                                                                                         "tc_fixed100_i"]
    info = info_cv(pinfo, {"dose only": dose_only, "dose + observations (deployable)": observable,
                           "dose + observations + hidden parameters (ORACLE)": oracle})
    timing["B_s"] = time.time() - t0
    # ---------------- D: subgroups (balanced accuracy of A and C)
    m = pp[pp.dG.abs() >= oc.MATERIAL].copy()
    m["boundary"] = np.where(m.d0_i >= 90, "d0 >= 90", np.where(m.d0_i <= 20, "d0 <= 20", "20 < d0 < 90"))
    m["change"] = pd.cut(m.gap, [0, 5.5, 10.5, 20.5, 100], labels=["5", "10", "15-20", ">20"]).astype(str)
    m["timing"] = np.where(m.state_kind == "course2", "course 2", np.where(m.course_i <= 4, "courses 3-4", "course 5+"))
    st = rows[rows.tag == "own"][key + ["o18"]].rename(columns={"o18": "anc_min_course"})
    m = m.merge(st, on=key, how="left")
    m["tox_state"] = pd.qcut(m.anc_min_course.rank(method="first"), 3, labels=["low ANC nadir", "mid", "high ANC nadir"]
                             ).astype(str)
    m["coverage"] = pd.qcut(m.cover_j.rank(method="first"), 4, labels=["lowest", "low", "high", "highest"]).astype(str)
    sub = []
    for col in ("boundary", "change", "anc_set_i", "timing", "tox_state", "coverage"):
        for lev_, g in m.groupby(col):
            up = g.dG > 0
            for v in ("A", "C"):
                dq = g[f"Q1_{v}_j"] - g[f"Q1_{v}_i"]
                tpr, tnr = float((dq[up] > 0).mean()), float((dq[~up] < 0).mean()) if (~up).any() else np.nan
                sub.append({"by": col, "level": lev_, "critic": v, "n_pairs": len(g), "share_higher_better": float(up.mean()),
                            "TPR_higher": tpr, "TNR_lower": tnr, "balanced_acc": (tpr + tnr) / 2})
    sub = pd.DataFrame(sub)
    timing["total_s"] = time.time() - t0
    for nm, df in (("recalls", pd.concat([rec, rec5])), ("regret", reg), ("gradient", grad), ("levels", lev),
                   ("information", info), ("subgroups", sub), ("replay_spread", spread)):
        df.to_csv(out / f"{nm}.csv", index=False, float_format="%.5g")
    (out / "summary.json").write_text(json.dumps({"variance": var, "slopes": slopes, "timing": timing,
                                                  "n_rows": len(rows), "n_patients": int(rows.pidx.nunique())},
                                                 indent=2))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for nm, df in (("RECALLS", pd.concat([rec, rec5])), ("REGRET", reg), ("GRADIENT", grad), ("LEVELS", lev),
                   ("INFORMATION", info), ("REPLAY SPREAD", spread.describe().loc[["mean", "min", "max"]])):
        print(f"== {nm}\n{df.round(3).to_string(index=False if nm != 'REPLAY SPREAD' else True)}")
    print("== VARIANCE", json.dumps({k: round(v, 4) for k, v in var.items()}))
    print("== SLOPES", json.dumps({k: round(v, 4) for k, v in slopes.items()}))
    piv = sub.pivot_table(index=["by", "level"], columns="critic", values=["balanced_acc", "TNR_lower"]).round(3)
    piv["n"] = sub[sub.critic == "A"].set_index(["by", "level"]).n_pairs
    piv["share_up"] = sub[sub.critic == "A"].set_index(["by", "level"]).share_higher_better.round(3)
    print("== SUBGROUPS\n", piv.to_string())
    print("== TIMING", json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == "__main__":
    main()
