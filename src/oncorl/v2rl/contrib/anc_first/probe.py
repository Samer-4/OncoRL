"""Critic dose-direction probe (evaluation-time simulation; method of audit F1, docs/v2_rl_engineering_audit.md).

States: the second administered dose of each arm's deterministic policy, validation patients 100-149 x 4 ANC models
(the first 200 keys of the reporting set), clean observations, best.pt, every seed. From a deep copy of the simulator
state before that decision, the dose is replaced by d0 + delta (delta in -20, -10, +10, +20 mg/m², bounded to
[5, 100]) and the arm's own policy continues to the end with identical noise (``oncorl.v2rl.counterfactual``). The
realised changes of the return components are compared with the critics' predicted changes at the same state:

* ANC-first arms: the tumour critic Q_T1 against the realised tumour return; the toxicity critic Q_X1 against the
  realised cost (lex, sep) or patient-level violation (pcc);
* historical arms: the combined critic Q1 against the realised change of their own objective tumour − λ_ckpt·cost.

Direction accuracy compares sign(Q(d0 + δ) − Q(d0 − δ)) with the sign of the realised difference, for δ = 10 and 20,
over material pairs (|ΔG| >= 0.005 for tumour or objective, >= 0.25 day for toxicity). Balanced accuracy averages the
recall of the two realised directions. Nothing here touches training or the test cohort.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.counterfactual import continue_from
from oncorl.v2rl.env import DT_DAYS, DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set

BASE = "configs/v2rl/pilot.yaml"
DELTAS = (-20.0, -10.0, 10.0, 20.0)
N_STATES = 200  # validation patients 100-149 x 4 ANC models
MATERIAL = {"tumour": 0.005, "objective": 0.005, "toxicity": 0.25 / 7.0}


def probe_arms(study: str) -> list[tuple[str, str, str]]:
    return [("A1", "historical", "results/v2rl/pilot/td3_clean_k10"),
            ("A2", "historical", "results/v2rl/structured_critic/online/td3s_clean_k10"),
            ("C1", "historical", "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10"),
            ("LX", "anc_first", f"{study}/runs/lex_k10"), ("PC", "anc_first", f"{study}/runs/pcc_k10"),
            ("SC", "anc_first", f"{study}/runs/sep_k10"), ("SH", "anc_first", f"{study}/runs/shield_k10")]


_LR: dict = {}


def _load(kind: str, run: str):
    if (kind, run) not in _LR:
        if kind == "anc_first":
            from .learner import AncFirstLearner

            _LR[(kind, run)] = AncFirstLearner.load(Path(run) / "best.pt")
        else:
            from oncorl.v2rl.learners import load_learner

            _LR[(kind, run)] = load_learner(Path(run) / "best.pt")
    return _LR[(kind, run)]


_LAM: dict = {}


def _lam(run: str) -> float:
    """λ of a historical checkpoint at selection time (``extra['lam_mean']`` of best.pt)."""
    if run not in _LAM:
        st = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
        _LAM[run] = float(st.get("extra", {}).get("lam_mean", np.nan))
    return _LAM[run]


def _critics(kind: str, lr, obs, dose: float) -> dict[str, float]:
    if kind == "anc_first":
        a = torch.tensor([[2.0 * dose / lr.max_dose - 1.0]])
        x = torch.cat([torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1)), a], -1)
        with torch.no_grad():
            out = {"q_t": float(lr.qt1(x))}
            if lr.has_x:
                out["q_x"] = float(lr.qx1(x))
        return out
    from oncorl.v2rl.diagnostics.critic_probe import critic_values

    return {"q_obj": critic_values(lr, obs, dose)[0]}


def run_state(task: tuple) -> list[dict]:
    label, kind, run, seed, idx = task
    from oncorl.v2rl.policies import AgentPolicy

    from .policy import AncFirstPolicy

    exp = load_experiment(BASE)
    key = historical_patient_set("report", exp).keys(exp, "clean")[idx]
    lr = _load(kind, run)
    pol = AncFirstPolicy(lr, label, record=False) if kind == "anc_first" else AgentPolicy(lr, label)
    layout = "base" if kind == "anc_first" else lr.layout.name
    env = DosingEnv(exp.env, exp.reward)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    pol.reset()
    admin, done, snap = 0, False, None
    while not done:
        before = copy.deepcopy(env)
        obs = env.observation(layout)
        onc, cap, _ = pol.act(env)
        _, _, done, info = env.step(onc, cap)
        if info["dose"] > 0:
            admin += 1
            if admin == 2:
                snap = (before, obs, float(info["request"]))
                break
    if snap is None:
        return []
    env0, obs, d0 = snap
    past_days = float(np.sum(np.asarray(env0.anc_true_series) < exp.reward.severe_anc) * DT_DAYS)
    lam = _lam(run) if kind != "anc_first" else np.nan
    rows = []
    for tag, dose in [("own", d0)] + [(f"{d:+g}", float(np.clip(d0 + d, 5.0, 100.0))) for d in DELTAS]:
        r = continue_from(copy.deepcopy(env0), pol, dose)
        rows.append({"arm": label, "seed": seed, "idx": idx, "patient_id": key.draw.patient_id,
                     "anc_set": key.anc_set, "d0": d0, "deviation": tag, "dose": dose, "G_tumour": r["G_tumour"],
                     "G_cost": r["G_cost"], "first_held": r["first_held"], "past_days": past_days, "lam": lam,
                     **_critics(kind, lr, obs, dose)})
    return rows


def pair_table(rows: pd.DataFrame, budget_days: float = 10.0) -> pd.DataFrame:
    """One row per (state, delta in 10, 20): realised and predicted differences between d0 + delta and d0 - delta."""
    out = []
    for (arm, seed, idx), g in rows.groupby(["arm", "seed", "idx"]):
        g = g.set_index("deviation")
        for d in (10, 20):
            if f"+{d}" not in g.index or f"-{d}" not in g.index:
                continue
            hi, lo = g.loc[f"+{d}"], g.loc[f"-{d}"]
            if abs(hi.dose - lo.dose) < 0.5:
                continue  # both deviations bounded to the same dose
            rec = {"arm": arm, "seed": seed, "idx": idx, "patient_id": hi.patient_id, "anc_set": hi.anc_set,
                   "delta": d, "dG_tumour": hi.G_tumour - lo.G_tumour, "dG_cost": hi.G_cost - lo.G_cost}
            v_hi = max(0.0, hi.past_days + 7 * hi.G_cost - budget_days) / 7
            v_lo = max(0.0, lo.past_days + 7 * lo.G_cost - budget_days) / 7
            rec["dG_viol"] = v_hi - v_lo
            if "q_t" in g and pd.notna(hi.get("q_t")):
                rec["dQ_t"] = hi.q_t - lo.q_t
            if "q_x" in g and pd.notna(hi.get("q_x")):
                rec["dQ_x"] = hi.q_x - lo.q_x
            if "q_obj" in g and pd.notna(hi.get("q_obj")):
                rec["dQ_obj"] = hi.q_obj - lo.q_obj
                rec["dG_obj"] = rec["dG_tumour"] - hi.lam * rec["dG_cost"]
            out.append(rec)
    return pd.DataFrame(out)


def accuracy(dq: pd.Series, dg: pd.Series, material: float) -> dict[str, float]:
    m = dg.abs() >= material
    q, g = dq[m], dg[m]
    if len(g) == 0:
        return {"n": 0, "acc": np.nan, "balanced": np.nan, "share_up": np.nan, "critic_says_up": np.nan}
    ok = np.sign(q) == np.sign(g)
    rec = [ok[g > 0].mean() if (g > 0).any() else np.nan, ok[g < 0].mean() if (g < 0).any() else np.nan]
    return {"n": int(m.sum()), "acc": float(ok.mean()), "balanced": float(np.nanmean(rec)),
            "share_up": float((g > 0).mean()), "critic_says_up": float((q > 0).mean())}


CRITICS = (("tumour critic vs tumour return", "dQ_t", "dG_tumour", "tumour"),
           ("toxicity critic vs cost", "dQ_x", "dG_cost", "toxicity"),
           ("toxicity critic vs violation", "dQ_x", "dG_viol", "toxicity"),
           ("combined critic vs own objective", "dQ_obj", "dG_obj", "objective"),
           ("combined critic vs tumour return", "dQ_obj", "dG_tumour", "tumour"))


def summarise(pairs: pd.DataFrame, n_boot: int = 2000, seed: int = 20261124) -> pd.DataFrame:
    rows = []
    for arm, g in pairs.groupby("arm"):
        for name, q, gcol, mat in CRITICS:
            if q not in g or g[q].isna().all():
                continue
            if name == "toxicity critic vs violation" and arm != "PC":
                continue
            if name == "toxicity critic vs cost" and arm == "PC":
                continue
            r = accuracy(g[q], g[gcol], MATERIAL[mat])
            per_seed = [accuracy(s[q], s[gcol], MATERIAL[mat])["balanced"] for _, s in g.groupby("seed")]
            rows.append({"arm": arm, "critic": name, **r, "balanced_seed_min": np.nanmin(per_seed),
                         "balanced_seed_max": np.nanmax(per_seed)})
    return pd.DataFrame(rows)


def paired_difference(pairs: pd.DataFrame, a: tuple[str, str, str, str], b: tuple[str, str, str, str],
                      n_boot: int = 2000, seed: int = 20261124) -> dict[str, float]:
    """Balanced-accuracy difference a − b with a patient-cluster bootstrap (patients resampled jointly)."""
    (arm_a, qa, ga, ma), (arm_b, qb, gb, mb) = a, b
    A, B = pairs[pairs.arm == arm_a], pairs[pairs.arm == arm_b]
    pts = sorted(set(A.patient_id) & set(B.patient_id))
    ia, ib = {p: A[A.patient_id == p] for p in pts}, {p: B[B.patient_id == p] for p in pts}
    point = accuracy(A[qa], A[ga], MATERIAL[ma])["balanced"] - accuracy(B[qb], B[gb], MATERIAL[mb])["balanced"]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(pts), len(pts))
        sa = pd.concat([ia[pts[i]] for i in pick])
        sb = pd.concat([ib[pts[i]] for i in pick])
        boots.append(accuracy(sa[qa], sa[ga], MATERIAL[ma])["balanced"] -
                     accuracy(sb[qb], sb[gb], MATERIAL[mb])["balanced"])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"a": f"{arm_a}:{qa}~{ga}", "b": f"{arm_b}:{qb}~{gb}", "point": point, "lo": lo, "hi": hi}


def main(a) -> int:
    out = Path(a.out)
    if (out / "probe_rows.csv").exists():
        print(f"{out} already holds a probe", flush=True)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for label, kind, run in probe_arms(a.study):
        for d in sorted(Path(run).glob("seed_*")):
            if (d / "best.pt").exists():
                tasks += [(label, kind, str(d), int(d.name.split("_")[1]), i) for i in range(N_STATES)]
    print(f"{len(tasks)} probe states", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run_state, tasks, chunksize=4)
    rows = pd.DataFrame([r for rs in res for r in rs])
    rows.to_csv(out / "probe_rows.csv", index=False)
    pairs = pair_table(rows)
    pairs.to_csv(out / "probe_pairs.csv", index=False)
    summ = summarise(pairs)
    summ.to_csv(out / "probe_summary.csv", index=False)
    diffs = [paired_difference(pairs, (x, "dQ_t", "dG_tumour", "tumour"), ("A1", "dQ_obj", "dG_obj", "objective"))
             for x in ("SC", "PC", "LX", "SH")]
    diffs += [paired_difference(pairs, (x, "dQ_t", "dG_tumour", "tumour"), ("A1", "dQ_obj", "dG_tumour", "tumour"))
              for x in ("SC", "PC", "LX", "SH")]
    pd.DataFrame(diffs).to_csv(out / "probe_differences.csv", index=False)
    (out / "probe_meta.json").write_text(json.dumps({"states_per_seed": N_STATES, "deltas": DELTAS,
                                                     "material": MATERIAL, "tasks": len(tasks),
                                                     "continuations": int(len(rows))}, indent=2))
    print(summ.to_string(index=False))
    return 0
