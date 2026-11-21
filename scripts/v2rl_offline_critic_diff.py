#!/usr/bin/env python
"""Final offline critic experiment: does supervising counterfactual dose DIFFERENCES make the critic rank doses
reliably? Research only; simulated patients; no actor or RL training.

    python scripts/v2rl_offline_critic_diff.py dryrun --out results/v2rl/offline_critic_diff   # mechanics only
    python scripts/v2rl_offline_critic_diff.py run    --out results/v2rl/offline_critic_diff   # evaluates ONCE

Every simulator worker runs with OMP/MKL/OpenBLAS/vecLib/numexpr = 1 thread. They are set below before numpy is
imported, and are inherited by the spawned workers.

Critics. 10 checkpoints: TD3 n=1 and coordinated MATD3 n=1, seeds 0-4, best.pt. Actors are frozen and never
written. For each checkpoint:
  A  the existing critic, unchanged.
  B  value-only control: the checkpoint's OWN Bellman objective on its OWN replay buffer, as a frozen-target
     regression. y = r + d (1 - done) min(Q1', Q2')(o', smoothed target action), with r = tumour - lambda_ckpt *
     cost, computed with the learner's own target code and its smoothing noise seeded at 0. 20% of the transitions
     are held out.
  C  B's Bellman anchor + w * L_diff. L_diff is a Huber loss on counterfactual Q DIFFERENCES between every pair
     of doses at the same state: smooth_l1(((Q_j - Q_i) - (G_j - G_i)) / s, beta 1), with s = the training-pair
     SD of G_j - G_i, applied to Q1 and Q2. w = alpha * ||grad L_bell|| / ||grad L_diff|| at initialisation,
     with alpha = 1.
B and C share every setting: Adam lr 1e-4, 300 steps, anchor minibatch 2048 from the same seeded generator,
full-batch L_diff, gradient clip 10, torch seed 0. They also share one selection rule: every 10 steps, the step
with the lowest VALIDATION-partition L_diff, among steps whose held-out Bellman loss is <= 1.10 x its step-0
value. Step 0 (= the existing critic) is always eligible. A critic counts as "updated" if a step > 0 is selected.

Patients.
- New: population.draw_patient(20261112, "offline_critic2", cohort_index=5, i), validated as before. Index 5 is
  unused by the population module (train 0, validation 1, held-out test 2), the consumed audit cohort (3) and the
  first offline benchmark (4). The test cohort is never built.
- Super-blocks of 20 consecutive patients, each block of 4 holding one patient per ANC model: blocks 0-1 'eval'
  (final evaluation, used once), block 2 'val' (selection), blocks 3-4 'train'.
- The cached 48-patient benchmark (cohort 4, including its 24 previously evaluated patients) is used for TRAINING
  ONLY, never as a holdout.
- Truncation (predetermined): super-blocks are simulated in order. At the generation deadline, unstarted tasks are
  skipped and only complete super-blocks are kept.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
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
import v2rl_offline_critic as oc  # noqa: E402  (validated simulator path, pair metrics, bootstrap)
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

COHORT_INDEX, COHORT_NAME, USED_INDICES = 5, "offline_critic2", {0, 1, 2, 3, 4}
N_PATIENTS, SUPER = 120, 20
CACHED = "results/v2rl/offline_critic/dataset_rows.csv.gz"
SET = {"lr": 1e-4, "steps": 300, "batch": 2048, "w_batch": 8192, "eval_every": 10, "grad_clip": 10.0, "seed": 0,
       "alpha": 1.0, "huber_beta": 1.0, "guard": 1.10, "holdout": "replay index % 5 == 4"}
BUDGET = {"gen_deadline_s": 420, "train_deadline_s": 640, "limit_s": 700, "workers": 8}
CRITERIA = {
    "primary": "pairwise ranking accuracy of Q1 on material pairs (|dG| >= 0.005), final-evaluation patients, "
               "pooled over the 10 critics",
    "intervals": "patient-cluster paired bootstrap 95% (2000) AND checkpoint-level paired t 95% (df = critics - 1)",
    "GO (all)": {
        "S1": "C - A >= +5 points and BOTH intervals exclude 0",
        "S2": "C - B > 0 and BOTH intervals exclude 0 (C beats the value-only control)",
        "S3": "local gradient-direction accuracy: C - A >= -2 points",
        "S4": "calibration: C's difference RMSE and level RMSE each <= 1.10 x A's",
        "S5": "C - A >= -3 points in every ANC model and every dose-change bucket",
        "S6": "C updated (step > 0 selected) in >= 8 of 10 critics AND C > A in >= 8 of 10 critics",
        "S7": "integrity: finite values, exact restores, final patients unused before evaluation"},
    "NO-GO": "C - A < +2 points, or C - B <= 0",
    "INCONCLUSIVE": "anything else",
    "fixed": "written before any new patient is simulated; never changed after the final evaluation"}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def role_of(pidx: int) -> str:
    b = (pidx % SUPER) // 4
    return "eval" if b in (0, 1) else ("val" if b == 2 else "train")


def draws5(indices) -> tuple[dict, list[dict]]:
    if COHORT_INDEX in pop.COHORT_INDEX.values() or COHORT_INDEX in USED_INDICES:
        raise RuntimeError("cohort index 5 is in use")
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


def _init5(deadline: float, indices: list[int]) -> None:
    torch.set_num_threads(1)
    oc._W.update(deadline=deadline, lr={}, exp=load_experiment(ROOT / oc.CFG), draws=draws5(indices)[0])


def _env_probe(_):
    import numpy  # noqa: F401

    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                           "VECLIB_MAXIMUM_THREADS")} | {"torch_threads": torch.get_num_threads()}


def generate(out: Path, t0: float, indices: list[int], deadline_s: float, workers: int, runs: list) -> tuple:
    draws, excluded = draws5(indices)
    tasks = []
    for p in indices:
        if p in draws:
            tasks.append(("fixed100", None, None, p))
            tasks += [("policy", arm, run, p) for arm, run in runs]
    res, marks = [], {}
    with mp.get_context("spawn").Pool(workers, initializer=_init5, initargs=(t0 + deadline_s, indices)) as pool:
        probe = pool.map(_env_probe, range(workers))
        t_pool = time.time()
        for r in pool.imap_unordered(oc.gen_task, tasks, chunksize=1):
            res.append(r)
            if len(res) in (16, 100, 400) or len(res) == len(tasks):
                marks[len(res)] = time.time() - t_pool
                print(f"  {len(res)}/{len(tasks)} tasks in {marks[len(res)]:.0f} s "
                      f"({len(res) / marks[len(res)]:.2f} tasks/s)", flush=True)
    st = pd.DataFrame([{k: r.get(k) for k in ("kind", "arm", "run", "pidx", "status", "error", "elapsed_s")}
                       for r in res])
    bad = set(st.loc[st.status != "ok", "pidx"] // SUPER)
    keep = sorted({p // SUPER for p in indices} - bad)
    rows = pd.DataFrame([x for r in res if r["status"] == "ok" and r["kind"] == "policy" for x in r["rows"]])
    sus = pd.DataFrame([{k: r[k] for k in ("pidx", "dsn_fixed100", "tc_fixed100")} for r in res
                        if r["status"] == "ok" and r["kind"] == "fixed100"])
    rows = rows[(rows.pidx // SUPER).isin(keep)].merge(sus, on="pidx", how="left") if len(rows) else rows
    meta = {"tasks": len(tasks), "ok": int((st.status == "ok").sum()), "skipped": int((st.status == "skipped").sum()),
            "errors": st[st.status == "error"].to_dict("records"), "throughput_marks_s": marks,
            "worker_env": probe, "superblocks_kept": keep, "excluded_draws": excluded,
            "patients_kept": int(rows.pidx.nunique()) if len(rows) else 0}
    return rows, st, meta


def bellman_targets(lr, T: dict, lam: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(critic input x, TD target y), exactly as the learner's own update() forms them: target actors with TD3
    smoothing noise (generator seeded), clipped double-Q over the target critics, r = tumour - lambda * cost."""
    lr.torch_gen.manual_seed(seed)
    with torch.no_grad():
        na = lr._smoothed_target_actions(T["next_obs"])
        xn = lr.critic_input(T["next_obs"], na)
        tq = torch.min(lr.critic1_t(xn), lr.critic2_t(xn))
        y = (T["tumour"] - lam * T["cost"]) + T["discount"] * (1.0 - T["done"]) * tq
        x = lr.critic_input(T["obs"], T["actions"])
    return x, y


def pair_huber(q: torch.Tensor, d, s: float, beta: float) -> torch.Tensor:
    """Huber loss on paired-dose differences: smooth_l1(((Q_j - Q_i) - (G_j - G_i)) / s). Zero iff every within-state
    Q difference equals the counterfactual return difference; bounded gradient for large residuals."""
    t = d.g[d.j] - d.g[d.i]
    return F.smooth_l1_loss((q[d.j] - q[d.i] - t) / s, torch.zeros_like(t), beta=beta)


def anchor_data(lr, run: str) -> dict:
    """The checkpoint's own Bellman targets on its own replay buffer (learner code; frozen target networks)."""
    z = np.load(ROOT / run / "last_buffer.npz")
    n = int(z["size"])
    T = {k: torch.as_tensor(np.asarray(z[k][:n], np.float32)) for k in ("obs", "actions", "tumour", "cost",
                                                                        "discount", "done", "next_obs")}
    x, y = bellman_targets(lr, T, float(lr.checkpoint_extra["lam_mean"]), SET["seed"])
    ho = torch.arange(n) % 5 == 4
    return {"x_tr": x[~ho], "y_tr": y[~ho, 0], "x_ho": x[ho], "y_ho": y[ho, 0], "var_y": float(y[~ho].var()),
            "n": n}


def _norm(gs) -> torch.Tensor:
    return torch.sqrt(sum((g ** 2).sum() for g in gs))


def train_variant(lr, anc: dict, tr, va, variant: str, steps: int) -> tuple:
    torch.manual_seed(SET["seed"])
    gen = torch.Generator().manual_seed(SET["seed"])
    c1, c2 = copy.deepcopy(lr.critic1), copy.deepcopy(lr.critic2)
    params = [*c1.parameters(), *c2.parameters()]
    for p in params:
        p.requires_grad_(True)
    s = float((tr.g[tr.j] - tr.g[tr.i]).std())
    beta = SET["huber_beta"]

    def lb(x, y):
        return 0.5 * (F.mse_loss(c1(x)[:, 0], y) + F.mse_loss(c2(x)[:, 0], y)) / anc["var_y"]

    def ld(d):
        q1, q2 = oc._q(c1, c2, d)
        return 0.5 * (pair_huber(q1, d, s, beta) + pair_huber(q2, d, s, beta))

    w = 0.0
    if variant == "C":
        k = torch.arange(min(SET["w_batch"], len(anc["y_tr"])))
        gb = _norm(torch.autograd.grad(lb(anc["x_tr"][k], anc["y_tr"][k]), params))
        gd = _norm(torch.autograd.grad(ld(tr), params))
        w = float(SET["alpha"] * gb / gd)
    opt = torch.optim.Adam(params, lr=SET["lr"])
    hist, best, guard = [], None, None
    for step in range(steps + 1):
        if step % SET["eval_every"] == 0:
            with torch.no_grad():
                v_diff, v_bell, t_diff = float(ld(va)), float(lb(anc["x_ho"], anc["y_ho"])), float(ld(tr))
            if not all(np.isfinite([v_diff, v_bell, t_diff])):
                raise FloatingPointError(f"non-finite loss at step {step}")
            guard = SET["guard"] * v_bell if step == 0 else guard
            hist.append({"step": step, "val_diff": v_diff, "holdout_bell": v_bell, "train_diff": t_diff,
                         "eligible": v_bell <= guard})
            if v_bell <= guard and (best is None or v_diff < best[0]):
                best = (v_diff, step, copy.deepcopy(c1.state_dict()), copy.deepcopy(c2.state_dict()))
        if step == steps:
            break
        idx = torch.randint(0, len(anc["y_tr"]), (SET["batch"],), generator=gen)
        loss = lb(anc["x_tr"][idx], anc["y_tr"][idx])
        if w > 0:
            loss = loss + w * ld(tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, SET["grad_clip"])
        opt.step()
    c1.load_state_dict(best[2])
    c2.load_state_dict(best[3])
    return c1, c2, {"variant": variant, "w": w, "pair_sd": s, "selected_step": best[1], "updated": best[1] > 0,
                    "val_diff_selected": best[0], "val_diff_step0": hist[0]["val_diff"],
                    "holdout_bell_step0": hist[0]["holdout_bell"], "n_train_rows": len(tr.df),
                    "n_train_pairs": len(tr.i), "n_val_rows": len(va.df), "n_replay": anc["n"]}, pd.DataFrame(hist)


def _tci(x: np.ndarray) -> tuple[float, float, float]:
    from scipy import stats

    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def evaluate_once(out: Path, ev_sets: dict, critics: dict, meta: dict, t_start: float) -> dict:
    """The ONLY pass over the final-evaluation partition. Refuses to run twice."""
    flag = out / "final_eval.json"
    if flag.exists():
        sys.exit(f"{flag} exists: the final partition has already been evaluated once")
    sv = {v: [] for v in "ABC"}
    for key, d in ev_sets.items():
        for v in "ABC":
            if v in critics[key]:
                c1, c2 = critics[key][v]
                sv[v].append(oc.critic_outputs(c1, c2, d))
    keys = [k for k in ev_sets if all(v in critics[k] for v in "ABC")]
    sv = {v: pd.concat(x, ignore_index=True) for v, x in sv.items()}
    sv = {v: x[x.set_index(["arm", "seed"]).index.isin(keys)].reset_index(drop=True) for v, x in sv.items()}
    pt = {v: oc.pair_table(x) for v, x in sv.items()}
    for v in pt:
        pt[v]["bucket"] = np.where(pt[v].reference, pt[v].apply(oc._bucket, axis=1), "non-reference")
    mat = (pt["A"].dG.abs() >= oc.MATERIAL).to_numpy()
    for v in "BC":
        assert np.allclose(pt[v].dG.to_numpy(), pt["A"].dG.to_numpy())
    rows = []
    for v in "ABC":
        for grp, sel in [("pooled", None)] + [(oc.ALGO[x], x) for x in oc.POLICIES] + [(f"{oc.ALGO[a]} seed {s}", (a, s))
                                                                                     for a, s in keys]:
            s_, p_ = sv[v], pt[v]
            if isinstance(sel, str):
                s_, p_ = s_[s_.arm == sel], p_[p_.arm == sel]
            elif isinstance(sel, tuple):
                s_, p_ = s_[(s_.arm == sel[0]) & (s_.seed == sel[1])], p_[(p_.arm == sel[0]) & (p_.seed == sel[1])]
            rows.append({"variant": v, "group": grp, **oc.metrics(p_, s_)})
    met = pd.DataFrame(rows)
    boots = {}
    for a_, b_ in (("A", "C"), ("A", "B"), ("B", "C")):
        pe, pc = pt[a_][mat], pt[b_][mat]
        d, lo, hi = oc.boot_diff(pe, pc)
        boots[f"{b_}-{a_}"] = {"diff": d, "lo": lo, "hi": hi}
    for v in "ABC":
        boots[f"acc_{v}"] = dict(zip(("lo", "hi"), oc.boot_acc(pt[v][mat])))
    per = met[met.group.str.contains(" seed ")].pivot_table(index="group", columns="variant",
                                                            values="pairwise_acc_material")
    tci = {f"{b_}-{a_}": dict(zip(("mean", "lo", "hi"), _tci(per[b_] - per[a_])))
           for a_, b_ in (("A", "C"), ("A", "B"), ("B", "C"))}
    sub = []
    for v in "ABC":
        p_ = pt[v][mat]
        for col in ("anc_set", "bucket"):
            for lev, g in p_.groupby(col):
                sub.append({"variant": v, "by": col, "level": lev, "n_pairs": len(g),
                            "acc": float((np.sign(g.dQ) == np.sign(g.dG)).mean())})
    sub = pd.DataFrame(sub)
    sp = sub.pivot_table(index=["by", "level"], columns="variant", values="acc")
    m = met[met.group == "pooled"].set_index("variant")
    upd = {v: int(sum(meta["training"][k][v]["updated"] for k in keys)) for v in "BC"}
    checks = {
        "S1": bool(boots["C-A"]["diff"] >= 0.05 and boots["C-A"]["lo"] > 0 and tci["C-A"]["lo"] > 0),
        "S2": bool(boots["C-B"]["diff"] > 0 and boots["C-B"]["lo"] > 0 and tci["C-B"]["lo"] > 0),
        "S3": bool(m.loc["C", "gradient_acc"] - m.loc["A", "gradient_acc"] >= -0.02),
        "S4": bool(m.loc["C", "calib_rmse_diff"] <= 1.10 * m.loc["A", "calib_rmse_diff"] and
                   m.loc["C", "level_rmse"] <= 1.10 * m.loc["A", "level_rmse"]),
        "S5": bool(((sp["C"] - sp["A"]) >= -0.03).all()),
        "S6": bool(upd["C"] >= 8 and int(((per["C"] - per["A"]) > 0).sum()) >= 8),
        "S7": bool(meta["integrity_ok"]),
    }
    if all(checks.values()):
        rec = "GO"
    elif boots["C-A"]["diff"] < 0.02 or boots["C-B"]["diff"] <= 0:
        rec = "NO-GO"
    else:
        rec = "INCONCLUSIVE"
    res = {"recommendation": rec, "checks": checks, "bootstrap": boots, "checkpoint_t": tci, "updated": upd,
           "n_critics": len(keys), "n_eval_patients": int(sv["A"].pidx.nunique()),
           "n_material_pairs": int(mat.sum()), "elapsed_s_at_evaluation": time.time() - t_start,
           "per_critic": per.reset_index().to_dict("records"), "criteria": CRITERIA}
    met.to_csv(out / "final_metrics.csv", index=False, float_format="%.5g")
    sub.to_csv(out / "final_subgroups.csv", index=False, float_format="%.5g")
    flag.write_text(json.dumps(res, indent=2, default=str))
    return res


def train_all(rows: pd.DataFrame, out: Path, t_start: float, train_deadline_s: float, steps: int) -> tuple:
    obs_cols = [c for c in rows.columns if c.startswith("o") and c[1:].isdigit()]
    critics, ev_sets, info, hists = {}, {}, {}, []
    (out / "critics").mkdir(parents=True, exist_ok=True)
    for (arm, seed, run), df in rows.groupby(["arm", "seed", "run"], sort=True):
        key = (arm, int(seed))
        lr = load_learner(ROOT / run / "best.pt")
        assert len(obs_cols) == lr.obs_dim
        ev_sets[key] = oc._Data(df[df.split == "eval"], obs_cols)
        critics[key] = {"A": (lr.critic1, lr.critic2)}
        if time.time() - t_start > train_deadline_s:
            info[key] = {"skipped": "training deadline reached"}
            continue
        tr, va = oc._Data(df[df.split == "train"], obs_cols), oc._Data(df[df.split == "val"], obs_cols)
        anc = anchor_data(lr, run)
        info[key] = {}
        for v in "BC":
            c1, c2, inf, h = train_variant(lr, anc, tr, va, v, steps)
            critics[key][v] = (c1, c2)
            info[key][v] = inf
            hists.append(h.assign(arm=arm, seed=seed, variant=v))
            torch.save({"critic1": c1.state_dict(), "critic2": c2.state_dict(), "source": f"{run}/best.pt",
                        "info": inf}, out / "critics" / f"{arm}_seed{seed}_{v}.pt")
        print(f"  trained {arm} seed {seed}: B step {info[key]['B']['selected_step']}, "
              f"C step {info[key]['C']['selected_step']} (w {info[key]['C']['w']:.3f}) "
              f"[{time.time() - t_start:.0f} s]", flush=True)
    if hists:
        pd.concat(hists).to_csv(out / "training_history.csv", index=False, float_format="%.6g")
    flat = [{"arm": k[0], "seed": k[1], **x} for k, d in info.items() for x in (d.values() if "B" in d else [d])]
    pd.DataFrame(flat).to_csv(out / "training.csv", index=False, float_format="%.6g")
    return critics, ev_sets, info


def _assemble(rows5: pd.DataFrame) -> pd.DataFrame:
    c4 = pd.read_csv(ROOT / CACHED).assign(cohort=4, split="train")
    r5 = rows5.copy()
    r5["split"] = r5.pidx.map(role_of)
    r5["cohort"] = 5
    r5["pidx"] = r5.pidx + 1000
    cols = [c for c in c4.columns if c in r5.columns]
    return pd.concat([c4[cols], r5[cols]], ignore_index=True)


def cmd_run(a) -> None:
    t_start = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runs = [(arm, f"{oc.POLICIES[arm]}/seed_{s}") for arm in oc.POLICIES for s in range(5)]
    if not (out / "plan.json").exists():
        plan = {"written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "before_new_simulation": True,
                "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                           text=True).stdout.strip(),
                "cohort": {"index": COHORT_INDEX, "name": COHORT_NAME, "master_seed": oc.MASTER_SEED,
                           "patients": N_PATIENTS, "used_indices": sorted(USED_INDICES)},
                "partitions": "per 20-patient super-block: blocks 0-1 eval, 2 val, 3-4 train; cached cohort-4 "
                              "(48 patients) train only", "settings": SET, "budget": BUDGET, "criteria": CRITERIA,
                "checkpoint_sha256": {f"{r}/best.pt": _sha(ROOT / r / "best.pt") for _, r in runs},
                "cached_dataset_sha256": _sha(ROOT / CACHED), "script_sha256": _sha(Path(__file__)),
                "base_script_sha256": _sha(ROOT / "scripts/v2rl_offline_critic.py")}
        (out / "plan.json").write_text(json.dumps(plan, indent=2))
    data = out / "dataset_rows.csv.gz"
    if data.exists():  # cached: never regenerated
        rows5 = pd.read_csv(data)
        gmeta = json.loads((out / "generation_meta.json").read_text())
        print(f"reusing cached dataset ({gmeta['patients_kept']} patients)")
    else:
        print(f"[{time.time() - t_start:.0f} s] generating (deadline {BUDGET['gen_deadline_s']} s)", flush=True)
        rows5, st, gmeta = generate(out, t_start, list(range(N_PATIENTS)), BUDGET["gen_deadline_s"],
                                    BUDGET["workers"], runs)
        rows5.to_csv(data, index=False, float_format="%.9g")
        st.to_csv(out / "generation_status.csv", index=False)
        gmeta.update(elapsed_s=time.time() - t_start, dataset_sha256=_sha(data),
                     max_restore_err=float(rows5.restore_err.max()),
                     forced_dose_mismatch_max=float((rows5.first_dose - rows5.dose).abs().max()),
                     held_at_forced_visit=int(rows5.first_held.sum()))
        (out / "generation_meta.json").write_text(json.dumps(gmeta, indent=2, default=str))
    print(f"[{time.time() - t_start:.0f} s] dataset: {json.dumps({k: gmeta[k] for k in ('patients_kept', 'ok', 'skipped', 'superblocks_kept')}, default=str)}"
          f" errors {len(gmeta['errors'])}", flush=True)
    rows = _assemble(rows5)
    counts = rows.groupby(["cohort", "split"]).pidx.nunique().to_dict()
    torch.set_num_threads(8)
    critics, ev_sets, info = train_all(rows, out, t_start, BUDGET["train_deadline_s"], SET["steps"])
    meta = {"training": info, "integrity_ok": bool(np.isfinite(rows.G).all() and rows.restore_err.max() < 1e-9
                                                   and not gmeta["errors"]),
            "patients_by_partition": {f"cohort{c}_{s}": n for (c, s), n in counts.items()}}
    print(f"[{time.time() - t_start:.0f} s] evaluating the final partition once", flush=True)
    res = evaluate_once(out, ev_sets, critics, meta, t_start)
    res.update(patients_by_partition=meta["patients_by_partition"], total_elapsed_s=time.time() - t_start,
               generation=gmeta)
    (out / "final_eval.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("recommendation", "checks", "updated", "n_eval_patients",
                                          "total_elapsed_s")}, default=str))


def cmd_dryrun(a) -> None:
    """Mechanics only, BEFORE the real run: (1) the worker pool with thread limits on two cohort-5 patients OUTSIDE
    the planned range (200-201); (2) training + evaluation code paths on the cached cohort-4 data only (old dev =
    train, old eval split into val / stand-in eval), 2 critics, 20 steps. Writes to <out>/dryrun; nothing is reused."""
    t0 = time.time()
    out = ROOT / a.out / "dryrun"
    out.mkdir(parents=True, exist_ok=True)
    runs = [("A1", f"{oc.POLICIES['A1']}/seed_0"), ("C1", f"{oc.POLICIES['C1']}/seed_0")]
    rows5, st, gmeta = generate(out, t0, [200, 201], 60, 4, runs)
    print("worker env:", gmeta["worker_env"][0], "| tasks ok:", gmeta["ok"], "| per-task s:",
          st.elapsed_s.round(2).tolist(), "| restore max:", float(rows5.restore_err.max()))
    c4 = pd.read_csv(ROOT / CACHED)
    c4 = c4[(c4.seed == 0)].copy()
    c4["split"] = np.where(c4.split == "dev", "train", np.where(c4.pidx % 2 == 0, "val", "eval"))
    torch.set_num_threads(8)
    critics, ev_sets, info = train_all(c4, out, t0, 1e9, 20)
    if (out / "final_eval.json").exists():
        (out / "final_eval.json").unlink()  # dry-run stand-in only
    res = evaluate_once(out, ev_sets, critics, {"training": info, "integrity_ok": True}, t0)
    print("dry run OK:", res["recommendation"], res["updated"], f"{time.time() - t0:.0f} s (stand-in data; ignore)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "dryrun"])
    ap.add_argument("--out", default="results/v2rl/offline_critic_diff")
    a = ap.parse_args()
    {"run": cmd_run, "dryrun": cmd_dryrun}[a.cmd](a)


if __name__ == "__main__":
    main()
