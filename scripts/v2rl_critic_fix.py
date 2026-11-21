#!/usr/bin/env python
"""Phase 3 offline pre-flight of ONE critic fix: class-balanced counterfactual dose-difference learning with a
Bellman anchor. Research only; simulated patients; no actor or RL training.

    python scripts/v2rl_critic_fix.py dryrun --out results/v2rl/critic_fix/offline   # mechanics, stand-in data
    python scripts/v2rl_critic_fix.py run    --out results/v2rl/critic_fix/offline   # confirmation evaluated ONCE

The fix is chosen from the Phase 1 diagnosis (results/v2rl/critic_fix/diagnosis; docs/v2_rl_critic_root_cause_and_fix.md).

Critics. For each of 10 checkpoints (TD3 n=1 and coordinated MATD3 n=1, seeds 0-4, best.pt; actors frozen):
  A  the existing critic.
  B  value-only control: the checkpoint's own Bellman objective, as a frozen-target regression on its own replay
     (targets from the learner's own code; 20% held out).
  C  B's anchor + w * L_cb. L_cb is a CLASS-BALANCED Huber loss on counterfactual Q differences:
     L_cb = sum_ij w_ij * smooth_l1(((Q_j - Q_i) - (G_j - G_i)) / s), over within-state dose pairs (i lower,
     j higher) with material |G_j - G_i| >= 0.005. The weights are w_ij = 0.5 / n_up for higher-is-better pairs and
     0.5 / n_down for lower-is-better pairs, so each class carries half the weight. The factual labels are
     unchanged; s is the training SD of the material ΔG. The loss is applied to Q1 and Q2. w = alpha *
     ||grad L_bell|| / ||grad L_cb|| at initialisation, with alpha = 1.
B and C share every setting: Adam lr 1e-4, 300 steps, anchor minibatch 2048 from the same seeded generator,
gradient clip 10, seed 0. They also share the selection rule: every 10 steps, the lowest VALIDATION L_cb among
steps whose held-out Bellman loss is <= 1.10 x its start (step 0 always eligible).

Data.
- Training and validation: the cached counterfactual datasets, cohort 4 (48 patients) and cohort 5 (80 patients).
  Their provenance permits training; neither is used as a holdout. The validation patients are the blocks with
  (local index // 4) % 4 == 3, one per ANC model per block, about 25%.
- Confirmation: NEW patients, draw_patient(20261112, "critic_fix_confirm", cohort_index=6, i). Indices 0-5 are
  used (population 0-2, audit 3, offline 4-5); the held-out test cohort is never built. Patients are simulated in
  blocks of 4 (one per ANC model) with the validated paired-counterfactual simulator, unchanged. At the deadline
  only complete blocks are kept.
- The thresholds and decision rule (GATE) are written to offline_plan.json BEFORE any confirmation patient is
  simulated, and evaluated once.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_offline_critic as oc  # noqa: E402
import v2rl_offline_critic_diff as dx  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

COHORT_INDEX, COHORT_NAME, USED = 6, "critic_fix_confirm", {0, 1, 2, 3, 4, 5}
N_CONFIRM, BLOCK = 60, 4
CACHED = {4: "results/v2rl/offline_critic/dataset_rows.csv.gz", 5: "results/v2rl/offline_critic_diff/dataset_rows.csv.gz"}
SET = {**dx.SET, "material": oc.MATERIAL}
BUDGET = {"gen_deadline_s": 330, "workers": 8, "train_deadline_s": 560}
GATE = {
    "population": "confirmation patients (cohort 6), material pairs |dG| >= 0.005, pooled over the 10 critics; "
                  "balanced accuracy = (higher-is-better recall + lower-is-better recall) / 2",
    "intervals": "patient-cluster paired bootstrap 95% (2000) AND checkpoint-level paired t 95% (df = 9)",
    "GO requires ALL": {
        "G1": "balanced accuracy C - A >= +0.05 AND C - B >= +0.05, each with BOTH intervals excluding 0",
        "G2": "state-level decision regret of the critic's argmax over the candidate doses: C < A and C < B, and "
              "regret(A) - regret(C) > 0 with BOTH intervals excluding 0",
        "G3": "lower-is-better recall(C) >= 0.60 AND higher-is-better recall(C) >= 0.60",
        "G4": "valid value learning: held-out Bellman loss at the selected step <= 1.10 x start for every critic, "
              "and absolute Q calibration RMSE(C) <= 1.10 x RMSE(A)",
        "G5": "return-difference error: RMSE(dQ - dG) on reference pairs, C <= 1.10 x A",
        "G6": "safety: lower-is-better recall on large increases (gap > 20 mg/m2), C >= A - 0.05",
        "G7": "generalisation: balanced accuracy C - A >= 0 in every ANC model and every treatment-timing group",
        "G8": "reliability: balanced accuracy C > A in >= 8 of 10 critics",
        "G9": "integrity: finite values, exact restores, confirmation patients unused before evaluation"},
    "otherwise": "NO-GO: stop; no online RL training",
    "fixed": "written before any confirmation patient is simulated; never changed after evaluation"}


def _sha(p) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def draws6(indices) -> tuple[dict, list[dict]]:
    if COHORT_INDEX in pop.COHORT_INDEX.values() or COHORT_INDEX in USED:
        raise RuntimeError("cohort index 6 is in use")
    draws, excluded = {}, []
    for i in indices:
        d = pop.draw_patient(oc.MASTER_SEED, COHORT_NAME, COHORT_INDEX, i)
        try:
            for key in pop.ANC_PARAMETER_SETS:
                pop.individualize(d, key, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=5.0)
            draws[i] = d
        except pop.InvalidDrawError as exc:
            excluded.append({"patient_index": i, "patient_id": d.patient_id, "reason": f"invalid: {exc}"})
    return draws, excluded


def _init6(deadline: float, indices: list[int]) -> None:
    torch.set_num_threads(1)
    oc._W.update(deadline=deadline, lr={}, exp=load_experiment(ROOT / oc.CFG), draws=draws6(indices)[0])


def generate6(t0: float, indices: list[int], deadline_s: float, workers: int, runs: list) -> tuple:
    draws, excluded = draws6(indices)
    tasks = []
    for p in indices:
        if p in draws:
            tasks.append(("fixed100", None, None, p))
            tasks += [("policy", arm, run, p) for arm, run in runs]
    res, marks = [], {}
    with mp.get_context("spawn").Pool(workers, initializer=_init6, initargs=(t0 + deadline_s, indices)) as pool:
        probe = pool.map(dx._env_probe, range(workers))
        t_pool = time.time()
        for r in pool.imap_unordered(oc.gen_task, tasks, chunksize=1):
            res.append(r)
            if len(res) in (16, 100, 300) or len(res) == len(tasks):
                marks[len(res)] = time.time() - t_pool
                print(f"  {len(res)}/{len(tasks)} tasks in {marks[len(res)]:.0f} s", flush=True)
    st = pd.DataFrame([{k: r.get(k) for k in ("kind", "arm", "run", "pidx", "status", "error", "elapsed_s")}
                       for r in res])
    bad = set(st.loc[st.status != "ok", "pidx"] // BLOCK)
    keep = sorted({p // BLOCK for p in indices} - bad)
    rows = pd.DataFrame([x for r in res if r["status"] == "ok" and r["kind"] == "policy" for x in r["rows"]])
    sus = pd.DataFrame([{k: r[k] for k in ("pidx", "dsn_fixed100", "tc_fixed100")} for r in res
                        if r["status"] == "ok" and r["kind"] == "fixed100"])
    rows = rows[(rows.pidx // BLOCK).isin(keep)].merge(sus, on="pidx", how="left") if len(rows) else rows
    return rows, st, {"tasks": len(tasks), "ok": int((st.status == "ok").sum()),
                      "skipped": int((st.status == "skipped").sum()), "errors": st[st.status == "error"]
                      .to_dict("records"), "throughput_marks_s": marks, "worker_env": probe[0],
                      "blocks_kept": keep, "excluded_draws": excluded,
                      "patients_kept": int(rows.pidx.nunique()) if len(rows) else 0}


# ------------------------------------------------------------------------------------------------ training
def cb_weights(d) -> torch.Tensor:
    """Class-balanced pair weights over MATERIAL pairs (each class sums to 0.5); immaterial pairs weight 0."""
    dg = d.g[d.j] - d.g[d.i]
    mat = dg.abs() >= SET["material"]
    up, dn = mat & (dg > 0), mat & (dg < 0)
    w = torch.zeros_like(dg)
    if up.any():
        w[up] = 0.5 / up.sum()
    if dn.any():
        w[dn] = 0.5 / dn.sum()
    return w / w.sum()


def cb_huber(q: torch.Tensor, d, w: torch.Tensor, s: float, beta: float) -> torch.Tensor:
    t = d.g[d.j] - d.g[d.i]
    r = F.smooth_l1_loss((q[d.j] - q[d.i] - t) / s, torch.zeros_like(t), beta=beta, reduction="none")
    return (w * r).sum()


def train_variant(lr, anc: dict, tr, va, variant: str, steps: int) -> tuple:
    torch.manual_seed(SET["seed"])
    gen = torch.Generator().manual_seed(SET["seed"])
    c1, c2 = copy.deepcopy(lr.critic1), copy.deepcopy(lr.critic2)
    params = [*c1.parameters(), *c2.parameters()]
    for p in params:
        p.requires_grad_(True)
    w_tr, w_va = cb_weights(tr), cb_weights(va)
    dgt = tr.g[tr.j] - tr.g[tr.i]
    s = float(dgt[dgt.abs() >= SET["material"]].std())
    beta = SET["huber_beta"]

    def lb(x, y):
        return 0.5 * (F.mse_loss(c1(x)[:, 0], y) + F.mse_loss(c2(x)[:, 0], y)) / anc["var_y"]

    def lc(d, w):
        q1, q2 = oc._q(c1, c2, d)
        return 0.5 * (cb_huber(q1, d, w, s, beta) + cb_huber(q2, d, w, s, beta))

    wt = 0.0
    if variant == "C":
        k = torch.arange(min(SET["w_batch"], len(anc["y_tr"])))
        gb = dx._norm(torch.autograd.grad(lb(anc["x_tr"][k], anc["y_tr"][k]), params))
        gc = dx._norm(torch.autograd.grad(lc(tr, w_tr), params))
        wt = float(SET["alpha"] * gb / gc)
    opt = torch.optim.Adam(params, lr=SET["lr"])
    hist, best, guard = [], None, None
    for step in range(steps + 1):
        if step % SET["eval_every"] == 0:
            with torch.no_grad():
                v_cb, v_bell, t_cb = float(lc(va, w_va)), float(lb(anc["x_ho"], anc["y_ho"])), float(lc(tr, w_tr))
            if not all(np.isfinite([v_cb, v_bell, t_cb])):
                raise FloatingPointError(f"non-finite loss at step {step}")
            guard = SET["guard"] * v_bell if step == 0 else guard
            hist.append({"step": step, "val_cb": v_cb, "holdout_bell": v_bell, "train_cb": t_cb,
                         "eligible": v_bell <= guard})
            if v_bell <= guard and (best is None or v_cb < best[0]):
                best = (v_cb, step, copy.deepcopy(c1.state_dict()), copy.deepcopy(c2.state_dict()), v_bell)
        if step == steps:
            break
        idx = torch.randint(0, len(anc["y_tr"]), (SET["batch"],), generator=gen)
        loss = lb(anc["x_tr"][idx], anc["y_tr"][idx])
        if wt > 0:
            loss = loss + wt * lc(tr, w_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, SET["grad_clip"])
        opt.step()
    c1.load_state_dict(best[2])
    c2.load_state_dict(best[3])
    return c1, c2, {"variant": variant, "w": wt, "pair_sd": s, "selected_step": best[1], "updated": best[1] > 0,
                    "val_cb_selected": best[0], "val_cb_step0": hist[0]["val_cb"],
                    "holdout_bell_ratio": best[4] / hist[0]["holdout_bell"], "n_train_rows": len(tr.df),
                    "n_train_material_pairs": int((w_tr > 0).sum()), "n_val_rows": len(va.df)}, pd.DataFrame(hist)


def local_index(p: int) -> int:
    return p if p < 1000 else p - 1000


def assemble_cached() -> pd.DataFrame:
    c4 = pd.read_csv(ROOT / CACHED[4]).assign(cohort=4)
    c5 = pd.read_csv(ROOT / CACHED[5]).assign(cohort=5)
    c5["pidx"] = c5.pidx + 1000
    cols = [c for c in c4.columns if c in c5.columns]
    r = pd.concat([c4[cols], c5[cols]], ignore_index=True)
    r["split"] = np.where((r.pidx.map(local_index) // 4) % 4 == 3, "val", "train")
    return r


# ------------------------------------------------------------------------------------------------ evaluation
def _pair_frame(sv: pd.DataFrame) -> pd.DataFrame:
    p = oc.pair_table(sv)
    p["bucket"] = np.where(p.reference, p.apply(oc._bucket, axis=1), "non-reference")
    p["timing"] = np.where(p.state_kind == "course2", "course 2", np.where(p.course <= 4, "courses 3-4", "course 5+"))
    return p


def _bal(p: pd.DataFrame) -> dict:
    up = p.dG > 0
    tpr, tnr = float((p.dQ[up] > 0).mean()), float((p.dQ[~up] < 0).mean()) if (~up).any() else np.nan
    return {"TPR_higher": tpr, "TNR_lower": tnr, "balanced_acc": (tpr + tnr) / 2,
            "raw_acc": float(((p.dQ > 0) == up).mean()), "says_higher": float((p.dQ > 0).mean()),
            "share_higher_better": float(up.mean()), "n_pairs": len(p)}


def _regret(sv: pd.DataFrame) -> pd.DataFrame:
    key = ["arm", "seed", "pidx", "state_kind"]
    g = sv.groupby(key)
    best = g.G.transform("max")
    pick = sv.Q1 == g.Q1.transform("max")
    s = sv.assign(reg=best - sv.G)
    out = s[pick].groupby(key).reg.first().rename("critic").to_frame()
    out["always_highest"] = s[sv.dose == g.dose.transform("max")].groupby(key).reg.first()
    out["always_lowest"] = s[sv.dose == g.dose.transform("min")].groupby(key).reg.first()
    out["own_dose"] = s[sv.tag == "own"].groupby(key).reg.first()
    return out.reset_index()


def _boot_bal(pa: pd.DataFrame, pb: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple:
    """Paired patient-cluster bootstrap of balanced accuracy (b - a) on identical pairs."""
    up = (pa.dG > 0).to_numpy()
    df = pd.DataFrame({"pidx": pa.pidx.to_numpy(), "up": up, "ca": (pa.dQ.to_numpy() > 0) == up,
                       "cb": (pb.dQ.to_numpy() > 0) == up})
    agg = df.groupby("pidx").apply(lambda g: pd.Series({"nu": g.up.sum(), "nd": (~g.up).sum(),
                                                        "au": (g.ca & g.up).sum(), "ad": (g.ca & ~g.up).sum(),
                                                        "bu": (g.cb & g.up).sum(), "bd": (g.cb & ~g.up).sum()}))
    M = agg.to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(M), (n, len(M)))
    S = M[idx].sum(1)
    ba = 0.5 * (S[:, 2] / S[:, 0] + S[:, 3] / S[:, 1])
    bb = 0.5 * (S[:, 4] / S[:, 0] + S[:, 5] / S[:, 1])
    T = M.sum(0)
    point = 0.5 * (T[4] / T[0] + T[5] / T[1]) - 0.5 * (T[2] / T[0] + T[3] / T[1])
    return float(point), float(np.percentile(bb - ba, 2.5)), float(np.percentile(bb - ba, 97.5))


def _boot_mean_diff(x: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0) -> tuple:
    """Patient-cluster bootstrap of mean(a - b) over states (regret)."""
    d = x.assign(d=x[a] - x[b]).groupby("pidx").d.agg(["sum", "size"]).to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    S = d[idx].sum(1)
    r = S[:, 0] / S[:, 1]
    return float(d[:, 0].sum() / d[:, 1].sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def evaluate_once(out: Path, ev: dict, critics: dict, info: dict, integrity_ok: bool, t0: float) -> dict:
    flag = out / "confirmation_result.json"
    if flag.exists():
        sys.exit(f"{flag} exists: the confirmation partition has already been evaluated once")
    keys = [k for k in ev if all(v in critics[k] for v in "ABC")]
    sv = {v: pd.concat([oc.critic_outputs(*critics[k][v], ev[k]) for k in keys], ignore_index=True) for v in "ABC"}
    pt = {v: _pair_frame(sv[v]) for v in "ABC"}
    mat = (pt["A"].dG.abs() >= SET["material"]).to_numpy()
    for v in "BC":
        assert np.allclose(pt[v].dG.to_numpy(), pt["A"].dG.to_numpy())
    pm = {v: pt[v][mat].reset_index(drop=True) for v in "ABC"}
    rows = []
    for v in "ABC":
        st = sv[v]
        m = oc.metrics(pt[v], st)
        reg = _regret(st)
        rows.append({"variant": v, "group": "pooled", **_bal(pm[v]), "gradient_acc": m.get("gradient_acc"),
                     "calib_rmse_diff": m["calib_rmse_diff"], "effect_inflation": m["effect_inflation"],
                     "level_rmse": m["level_rmse"], "level_corr": float(np.corrcoef(st[st.tag == "own"].Q1,
                                                                                    st[st.tag == "own"].G)[0, 1]),
                     "regret_critic": float(reg.critic.mean()), "regret_always_highest": float(reg.always_highest.mean()),
                     "regret_always_lowest": float(reg.always_lowest.mean()), "regret_own": float(reg.own_dose.mean()),
                     "TNR_large_increase": _bal(pm[v][pm[v].gap_mg > 20.5])["TNR_lower"]})
        for (arm, seed), g in pm[v].groupby(["arm", "seed"]):
            r = _regret(st[(st.arm == arm) & (st.seed == seed)])
            rows.append({"variant": v, "group": f"{oc.ALGO[arm]} seed {seed}", **_bal(g),
                         "regret_critic": float(r.critic.mean())})
        for col in ("anc_set", "timing"):
            for lev, g in pm[v].groupby(col):
                rows.append({"variant": v, "group": f"{col}={lev}", **_bal(g)})
    met = pd.DataFrame(rows)
    pool = met[met.group == "pooled"].set_index("variant")
    per = met[met.group.str.contains(" seed ")]
    pb = per.pivot_table(index="group", columns="variant", values="balanced_acc")
    pr = per.pivot_table(index="group", columns="variant", values="regret_critic")
    boot, tci = {}, {}
    for a_, b_ in (("A", "C"), ("B", "C"), ("A", "B")):
        boot[f"bal {b_}-{a_}"] = dict(zip(("diff", "lo", "hi"), _boot_bal(pm[a_], pm[b_])))
        tci[f"bal {b_}-{a_}"] = dict(zip(("mean", "lo", "hi"), dx._tci(pb[b_] - pb[a_])))
        ra, rb = _regret(sv[a_]), _regret(sv[b_])
        x = ra[["arm", "seed", "pidx", "state_kind", "critic"]].merge(
            rb[["arm", "seed", "pidx", "state_kind", "critic"]], on=["arm", "seed", "pidx", "state_kind"],
            suffixes=("_a", "_b"))
        boot[f"regret {a_}-{b_}"] = dict(zip(("diff", "lo", "hi"), _boot_mean_diff(x, "critic_a", "critic_b")))
        tci[f"regret {a_}-{b_}"] = dict(zip(("mean", "lo", "hi"), dx._tci(pr[a_] - pr[b_])))
    # ANC models and timing groups only. Fixed AFTER the single confirmation evaluation: the original
    # str.contains("=") also matched per-critic names ("n=1") and made G7 stricter than registered. Disclosed in
    # docs/v2_rl_critic_root_cause_and_fix.md; the registered G7 passes post hoc and the decision (NO-GO) is unchanged.
    sub = met[met.group.str.startswith(("anc_set=", "timing="))].pivot_table(index="group", columns="variant",
                                                                             values="balanced_acc")
    upd = {v: int(sum(info[k][v]["updated"] for k in keys)) for v in "BC"}
    bell_ok = all(info[k][v]["holdout_bell_ratio"] <= SET["guard"] + 1e-9 for k in keys for v in "BC")
    ex = lambda k: boot[k]["lo"] > 0 and tci[k]["lo"] > 0  # noqa: E731
    checks = {
        "G1": bool(boot["bal C-A"]["diff"] >= 0.05 and boot["bal C-B"]["diff"] >= 0.05 and ex("bal C-A")
                   and ex("bal C-B")),
        "G2": bool(pool.loc["C", "regret_critic"] < pool.loc["A", "regret_critic"] and
                   pool.loc["C", "regret_critic"] < pool.loc["B", "regret_critic"] and ex("regret A-C")),
        "G3": bool(pool.loc["C", "TNR_lower"] >= 0.60 and pool.loc["C", "TPR_higher"] >= 0.60),
        "G4": bool(bell_ok and pool.loc["C", "level_rmse"] <= 1.10 * pool.loc["A", "level_rmse"]),
        "G5": bool(pool.loc["C", "calib_rmse_diff"] <= 1.10 * pool.loc["A", "calib_rmse_diff"]),
        "G6": bool(pool.loc["C", "TNR_large_increase"] >= pool.loc["A", "TNR_large_increase"] - 0.05),
        "G7": bool(((sub["C"] - sub["A"]) >= 0).all()),
        "G8": bool(int(((pb["C"] - pb["A"]) > 0).sum()) >= 8),
        "G9": bool(integrity_ok),
    }
    res = {"decision": "GO" if all(checks.values()) else "NO-GO", "checks": checks, "bootstrap": boot,
           "checkpoint_t": tci, "updated": upd, "n_critics": len(keys), "n_patients": int(sv["A"].pidx.nunique()),
           "n_material_pairs": int(mat.sum()), "elapsed_s": time.time() - t0, "gate": GATE}
    met.to_csv(out / "confirmation_metrics.csv", index=False, float_format="%.5g")
    flag.write_text(json.dumps(res, indent=2, default=str))
    return res


def train_all(rows: pd.DataFrame, ev_rows: pd.DataFrame, out: Path, t0: float, deadline_s: float, steps: int):
    obs = [f"o{k}" for k in range(27)]
    critics, ev, info, hists = {}, {}, {}, []
    (out / "critics").mkdir(parents=True, exist_ok=True)
    for (arm, seed, run), df in rows.groupby(["arm", "seed", "run"], sort=True):
        key = (arm, int(seed))
        lr = load_learner(ROOT / run / "best.pt")
        e = ev_rows[(ev_rows.arm == arm) & (ev_rows.seed == seed)]
        if len(e):
            ev[key] = oc._Data(e, obs)
        critics[key] = {"A": (lr.critic1, lr.critic2)}
        if time.time() - t0 > deadline_s:
            info[key] = {"skipped": "training deadline"}
            continue
        tr, va = oc._Data(df[df.split == "train"], obs), oc._Data(df[df.split == "val"], obs)
        anc = dx.anchor_data(lr, run)
        info[key] = {}
        for v in "BC":
            c1, c2, inf, h = train_variant(lr, anc, tr, va, v, steps)
            critics[key][v] = (c1, c2)
            info[key][v] = inf
            hists.append(h.assign(arm=arm, seed=seed, variant=v))
            torch.save({"critic1": c1.state_dict(), "critic2": c2.state_dict(), "source": f"{run}/best.pt",
                        "info": inf}, out / "critics" / f"{arm}_seed{seed}_{v}.pt")
        print(f"  {arm} seed {seed}: B step {info[key]['B']['selected_step']}, C step {info[key]['C']['selected_step']}"
              f" (w {info[key]['C']['w']:.3f}) [{time.time() - t0:.0f} s]", flush=True)
    pd.concat(hists).to_csv(out / "training_history.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"arm": k[0], "seed": k[1], **x} for k, d in info.items() for x in (d.values() if "B" in d else [d])]
                 ).to_csv(out / "training.csv", index=False, float_format="%.6g")
    return critics, ev, info


def cmd_run(a) -> None:
    t0 = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runs = [(arm, f"{oc.POLICIES[arm]}/seed_{s}") for arm in oc.POLICIES for s in range(5)]
    if not (out / "offline_plan.json").exists():
        (out / "offline_plan.json").write_text(json.dumps({
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "before_confirmation_simulation": True,
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                       text=True).stdout.strip(),
            "fix": "class-balanced counterfactual dose-difference learning + Bellman anchor (C); controls A, B",
            "confirmation_cohort": {"index": COHORT_INDEX, "name": COHORT_NAME, "patients": N_CONFIRM,
                                    "master_seed": oc.MASTER_SEED, "blocks_of": BLOCK},
            "training_data": {"cached": CACHED, "validation": "(local index // 4) % 4 == 3"},
            "settings": SET, "budget": BUDGET, "gate": GATE,
            "checkpoint_sha256": {f"{r}/best.pt": _sha(ROOT / r / "best.pt") for _, r in runs},
            "cached_sha256": {k: _sha(ROOT / v) for k, v in CACHED.items()}, "script_sha256": _sha(Path(__file__))},
            indent=2))
    data = out / "confirmation_rows.csv.gz"
    if data.exists():
        conf = pd.read_csv(data)
        gmeta = json.loads((out / "generation_meta.json").read_text())
    else:
        print(f"[{time.time() - t0:.0f} s] simulating confirmation patients (deadline {BUDGET['gen_deadline_s']} s)",
              flush=True)
        conf, st, gmeta = generate6(t0, list(range(N_CONFIRM)), BUDGET["gen_deadline_s"], BUDGET["workers"], runs)
        conf.to_csv(data, index=False, float_format="%.9g")
        st.to_csv(out / "generation_status.csv", index=False)
        gmeta.update(elapsed_s=time.time() - t0, sha256=_sha(data), max_restore_err=float(conf.restore_err.max()),
                     forced_dose_mismatch_max=float((conf.first_dose - conf.dose).abs().max()),
                     held_at_forced_visit=int(conf.first_held.sum()))
        (out / "generation_meta.json").write_text(json.dumps(gmeta, indent=2, default=str))
    print(f"[{time.time() - t0:.0f} s] confirmation: {gmeta['patients_kept']} patients, ok {gmeta['ok']}, skipped "
          f"{gmeta['skipped']}, errors {len(gmeta['errors'])}", flush=True)
    rows = assemble_cached()
    critics, ev, info = train_all(rows, conf, out, t0, BUDGET["train_deadline_s"], SET["steps"])
    ok = bool(np.isfinite(conf.G).all() and conf.restore_err.max() < 1e-9 and not gmeta["errors"])
    print(f"[{time.time() - t0:.0f} s] evaluating the confirmation partition once", flush=True)
    res = evaluate_once(out, ev, critics, info, ok, t0)
    res.update(total_elapsed_s=time.time() - t0, generation=gmeta,
               training_patients=int(rows[rows.split == "train"].pidx.nunique()),
               validation_patients=int(rows[rows.split == "val"].pidx.nunique()))
    (out / "confirmation_result.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("decision", "checks", "updated", "n_patients", "total_elapsed_s")},
                     default=str))


def cmd_dryrun(a) -> None:
    """Mechanics only: training + evaluation code paths on CACHED data (cohort-5 'eval' patients as a stand-in
    confirmation set; already consumed), 2 critics, 20 steps; plus a 1-patient pool check outside the plan range."""
    t0 = time.time()
    out = ROOT / a.out / "dryrun"
    out.mkdir(parents=True, exist_ok=True)
    runs = [("A1", f"{oc.POLICIES['A1']}/seed_0"), ("C1", f"{oc.POLICIES['C1']}/seed_0")]
    conf, st, gmeta = generate6(t0, [300], 60, 2, runs)
    print("pool:", gmeta["worker_env"], gmeta["ok"], "ok; restore", float(conf.restore_err.max()))
    rows = assemble_cached()
    rows = rows[rows.seed == 0]
    stand = rows[(rows.cohort == 5) & (rows.pidx.map(local_index).map(dx.role_of) == "eval")]
    rows = rows[~rows.index.isin(stand.index)]
    critics, ev, info = train_all(rows, stand, out, t0, 1e9, 20)
    if (out / "confirmation_result.json").exists():
        (out / "confirmation_result.json").unlink()
    res = evaluate_once(out, ev, critics, info, True, t0)
    print("dry run OK (stand-in; ignore values):", res["decision"], res["updated"], f"{time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "dryrun"])
    ap.add_argument("--out", default="results/v2rl/critic_fix/offline")
    a = ap.parse_args()
    {"run": cmd_run, "dryrun": cmd_dryrun}[a.cmd](a)


if __name__ == "__main__":
    main()
