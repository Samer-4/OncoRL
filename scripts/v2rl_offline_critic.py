#!/usr/bin/env python
"""Offline critic action-ranking benchmark and ONE pairwise-ranking critic pilot (research only; simulated patients).

    python scripts/v2rl_offline_critic.py generate --out results/v2rl/offline_critic --seeds 0 1 --patients 120 \
        --workers 8 --budget-s 360
    python scripts/v2rl_offline_critic.py analyse --out results/v2rl/offline_critic

No RL agent is trained. Actors and checkpoints are only read; candidate critics are separate files.

Patients. New synthetic patients ``oncorl.pmx.population.draw_patient(master_seed=20261112, cohort="offline_critic",
cohort_index=4, patient_index=i)``, validated like ``population.build_cohort`` (every ANC parameter set must
individualise; invalid draws are excluded and never resampled). Index 4 is used neither by the population module
(train 0, validation 1, held-out test 2) nor by the consumed audit cohort (3), so every patient and noise stream is
disjoint from all of them. The held-out test cohort is never built. Patient i is simulated under ANC model
ANC_SETS[i % 4] with clean observations (the training setting).

Split, fixed BEFORE anything is simulated or trained. Patients form blocks of 8 consecutive indices. In each block,
the first 4 (one per ANC model) are 'dev' and the last 4 are 'eval'. Within dev, every 4th block is 'inner_val'
(early stopping); the rest is 'inner_train'. Eval patients are never used for any choice.

Counterfactuals. For each frozen policy (best.pt; its own critic is the one under test) and patient, the
deterministic policy is rolled out once with a full environment snapshot (``copy.deepcopy``: simulator state and
every random stream) before each decision. Decision states: the 2nd administered dose (course 2) and one later
administered dose, chosen by a fixed per-patient uniform draw. For each candidate dose the snapshot is copied, that
dose is requested at that visit (holds apply exactly as in training), and the SAME frozen policy continues to the
end of treatment. Candidate doses: the policy's own dose d0 (re-run from the snapshot: restore check), d0 ± 5,
± 10, ± 20 and 100 mg/m², bounded to [5, 100], with duplicates within 0.5 mg removed.

Target. The exact critic training objective from that visit on, for the continuation policy actually used:
G = Σ_t (Π_{k<t} d_k)(tumour_t − λ_ckpt · cost_t), where d_k is the per-transition discount (γ_per_cycle = 1, so
d_k = 1) and λ_ckpt is the checkpoint's multiplier (frozen). The episode ends at the treatment horizon (no
bootstrap). Known mismatch: the critic was trained toward a target policy with smoothing noise and a clipped
double-Q minimum, under a λ that drifted during training; the benchmark continuation is the deployed deterministic
actor at λ_ckpt.

Truncation rule (predetermined). Tasks run block by block. If the generation budget is reached, unstarted tasks are
skipped and only complete blocks are kept, which preserves the dev/eval split and the ANC balance. Dropped blocks are
recorded.

Pilot (``analyse``). Per checkpoint, the existing twin critics are fine-tuned on inner_train with both actors frozen:
L_total = L_value + w · L_pairwise. Here w = α · ||∇L_value|| / ||∇L_pairwise||, evaluated once at initialisation on
inner_train, with α = 1. A value-only control (α = 0) uses the identical procedure.

* L_value = mean[(Q1 − G)² + (Q2 − G)²] / (2 Var_train(G)): Monte-Carlo action-value regression on the policy's own
  counterfactual returns.
* L_pairwise is a soft-label RankNet loss over every within-state dose pair, applied to Q1 and Q2:
  BCEWithLogits((Q_i − Q_j)/τ, σ((G_i − G_j)/τ)). τ is the inner_train median |G_i − G_j|. The loss is minimal at
  Q_i − Q_j = G_i − G_j, so it does not inflate margins, and tiny ΔG give targets near 0.5. It is numerically stable
  for any logit.

Optimiser: Adam, lr 1e-4, full batch, at most 400 steps, gradient norm clipped at 10. The step with the lowest
inner_val L_total is kept. Seed 0.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS, load_experiment  # noqa: E402
from oncorl.v2rl.data import EpisodeKey  # noqa: E402
from oncorl.v2rl.env import DosingEnv  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy, FixedDose  # noqa: E402

MASTER_SEED, COHORT_NAME, COHORT_INDEX, AUDIT_COHORT_INDEX = 20261112, "offline_critic", 4, 3
CFG = "configs/v2rl/pilot.yaml"  # environment / reward / noise settings shared by every kappa = 10 arm
STATE_SEED = 20261115
DELTAS = (("m20", -20.0), ("m10", -10.0), ("m5", -5.0), ("p5", 5.0), ("p10", 10.0), ("p20", 20.0), ("to100", None))
MATERIAL = 0.005  # |ΔG| below which a sign is not treated as reliable ground truth (as in audit F1)
POLICIES = {"A1": "results/v2rl/pilot/td3_clean_k10", "C1": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10"}
ALGO = {"A1": "TD3 n=1", "C1": "coordinated MATD3 n=1"}
TRAIN = {"alpha": 1.0, "lr": 1e-4, "max_steps": 400, "eval_every": 10, "grad_clip": 10.0, "torch_seed": 0}
GO_RULE = {
    "primary_metric": "held-out (eval split) pairwise ranking accuracy of Q1 on material pairs (|ΔG| >= 0.005), "
                      "pooled over all evaluated checkpoints",
    "GO": ["G1 improvement >= 5 points and its 95% patient-cluster bootstrap CI excludes 0",
           "G2 improvement point estimate > 0 for both TD3 and coordinated MATD3",
           "G3 local gradient-direction accuracy falls by no more than 2 points (pooled)",
           "G4 difference-calibration RMSE (dQ vs dG, reference pairs) rises by no more than 10% (pooled)",
           "G5 improvement point estimate >= 0 in every ANC model and every dose-change bucket (pooled)",
           "G6 no leakage, no non-finite values, restore checks exact"],
    "NO-GO": "improvement point estimate < 2 points, or its CI lies entirely at or below 0",
    "INCONCLUSIVE": "anything else",
    "note": "a better offline critic is not evidence of a better RL policy; nothing is integrated online"}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_of(pidx: int) -> str:
    return "eval" if pidx % 8 >= 4 else "dev"


def inner_of(pidx: int) -> str:
    if split_of(pidx) != "dev":
        return "eval"
    return "inner_val" if (pidx // 8) % 4 == 3 else "inner_train"


def cohort_draws(n: int) -> tuple[list, list[dict]]:
    """The new development cohort (index 4): validated like population.build_cohort; never resampled."""
    if COHORT_INDEX in pop.COHORT_INDEX.values() or COHORT_INDEX == AUDIT_COHORT_INDEX:
        raise RuntimeError("cohort index 4 is in use; the offline-critic cohort must move")
    draws, excluded = [], []
    for i in range(n):
        d = pop.draw_patient(MASTER_SEED, COHORT_NAME, COHORT_INDEX, i)
        try:
            for key in pop.ANC_PARAMETER_SETS:
                pop.individualize(d, key, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=5.0)
            draws.append(d)
        except pop.InvalidDrawError as exc:
            draws.append(None)
            excluded.append({"patient_index": i, "patient_id": d.patient_id, "reason": f"invalid: {exc}"})
    return draws, excluded


def candidate_doses(d0: float) -> list[tuple[str, float]]:
    """(tag, dose): the policy's own dose first, then the alternatives, bounded to [5, 100], deduplicated."""
    out = [("own", float(d0))]
    for tag, delta in DELTAS:
        dose = 100.0 if delta is None else float(np.clip(d0 + delta, 5.0, 100.0))
        if all(abs(dose - x) >= 0.5 for _, x in out):
            out.append((tag, dose))
    return out


def continue_from(env: DosingEnv, policy, lam: float, first_dose: float | None, max_steps: int = 200) -> dict:
    """Continue from ``env``'s current state: request ``first_dose`` now (None = the policy's own action), then the
    frozen policy acts to the end. Returns the exact training objective from this visit on and its parts."""
    g, disc, tum, cost, k, done, first = 0.0, 1.0, 0.0, 0.0, 0, False, None
    while not done:
        if k == 0 and first_dose is not None:
            onc, cap = first_dose, None
        else:
            onc, cap, _ = policy.act(env)
        _, comps, done, info = env.step(onc, cap)
        g += disc * (comps["tumour"] - lam * comps["cost"])
        tum += disc * comps["tumour"]
        cost += disc * comps["cost"]
        disc *= comps["discount"]
        first = info if k == 0 else first
        k += 1
        if k > max_steps:
            raise RuntimeError("episode did not terminate")
    return {"G": g, "G_tumour": tum, "G_cost": cost, "n_steps": k, "first_dose": float(first["dose"]),
            "first_held": bool(first["held"])}


# ------------------------------------------------------------------------------------------------ generation
_W: dict = {}


def _init(deadline: float, n_patients: int) -> None:
    torch.set_num_threads(1)
    _W.update(deadline=deadline, n=n_patients, lr={}, exp=load_experiment(ROOT / CFG),
              draws=cohort_draws(n_patients)[0])


def _learner(run: str):
    if run not in _W["lr"]:
        _W["lr"][run] = load_learner(ROOT / run / "best.pt")
    return _W["lr"][run]


def gen_task(task) -> dict:
    kind, arm, run, pidx = task
    head = {"kind": kind, "arm": arm, "run": run, "pidx": pidx}
    if time.time() > _W["deadline"]:
        return {**head, "status": "skipped"}
    try:
        t0 = time.time()
        exp, d = _W["exp"], _W["draws"][pidx]
        key = EpisodeKey(d, ANC_SETS[pidx % 4], "clean", 0)
        env = DosingEnv(exp.env, exp.reward)
        if kind == "fixed100":
            env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
            pol = FixedDose(100.0)
            pol.reset()
            r = continue_from(env, pol, 0.0, None)
            o = env.outcome(exp.reward.kappa_days)
            return {**head, "status": "ok", "dsn_fixed100": o["dsn_days"], "tc_fixed100": o["tumour_control"],
                    "patient_id": o["patient_id"], "anc_set": key.anc_set, "n_steps": r["n_steps"],
                    "elapsed_s": time.time() - t0}
        lr = _learner(run)
        lam = float(lr.checkpoint_extra["lam_mean"])
        pol = AgentPolicy(lr, arm)
        env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        pol.reset()
        snaps, steps, done = [], [], False
        while not done:
            snaps.append(copy.deepcopy(env))
            obs = np.asarray(env.observation(lr.layout.name), np.float64)
            onc, cap, _ = pol.act(env)
            _, comps, done, info = env.step(onc, cap)
            steps.append({"obs": obs, "dose": float(info["dose"]), "held": bool(info["held"]),
                          "visit_day": float(info["visit_day"]), "r": comps["tumour"] - lam * comps["cost"],
                          "disc": comps["discount"]})
        rtg, acc = [0.0] * len(steps), 0.0
        for t in range(len(steps) - 1, -1, -1):  # reward-to-go of the base trajectory, exact discounting
            acc = steps[t]["r"] + steps[t]["disc"] * acc
            rtg[t] = acc
        admin = [t for t, s in enumerate(steps) if s["dose"] > 0 and not s["held"]]
        states = [("course2", admin[1])] if len(admin) >= 2 else []
        later = admin[2:]
        if later:
            u = np.random.default_rng([STATE_SEED, pidx]).random()
            states.append(("later", later[int(u * len(later))]))
        rows = []
        for skind, v in states:
            d0 = steps[v]["dose"]
            course = admin.index(v) + 1
            for tag, dose in candidate_doses(d0):
                r = continue_from(copy.deepcopy(snaps[v]), pol, lam, None if tag == "own" else dose)
                rows.append({"arm": arm, "run": run, "seed": int(run.split("_")[-1]), "pidx": pidx,
                             "patient_id": d.patient_id, "anc_set": key.anc_set, "split": split_of(pidx),
                             "inner": inner_of(pidx), "state_kind": skind, "visit": v, "course": course,
                             "visit_day": steps[v]["visit_day"], "lam_ckpt": lam, "d0": d0, "tag": tag,
                             "dose": dose, "step_mg": dose - d0, **r,
                             "restore_err": abs(r["G"] - rtg[v]) if tag == "own" else np.nan,
                             **{f"o{j}": float(x) for j, x in enumerate(steps[v]["obs"])}})
        return {**head, "status": "ok", "rows": rows, "n_admin": len(admin), "n_visits": len(steps),
                "elapsed_s": time.time() - t0}
    except Exception as exc:  # reported, never silently dropped
        return {**head, "status": "error", "error": repr(exc)}


def cmd_generate(a) -> None:
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset_rows.csv.gz").exists():
        sys.exit(f"{out}/dataset_rows.csv.gz exists: the cached dataset is reused, never regenerated")
    t_start = time.time()
    draws, excluded = cohort_draws(a.patients)
    runs = [(arm, f"{POLICIES[arm]}/seed_{s}") for arm in POLICIES for s in a.seeds]
    plan = {"written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "before_any_simulation": True,
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                       text=True).stdout.strip(),
            "cohort": {"generator": "oncorl.pmx.population.draw_patient", "master_seed": MASTER_SEED,
                       "cohort_name": COHORT_NAME, "cohort_index": COHORT_INDEX, "patients_drawn": a.patients,
                       "population_module_indices": pop.COHORT_INDEX, "audit_cohort_index": AUDIT_COHORT_INDEX,
                       "excluded": excluded, "test_cohort": "never built"},
            "anc_assignment": "ANC_SETS[i % 4]", "noise": "clean",
            "split": "i % 8 < 4 -> dev, else eval; dev with (i // 8) % 4 == 3 -> inner_val",
            "policies": [f"{r}/best.pt" for _, r in runs],
            "checkpoint_sha256": {f"{r}/best.pt": _sha(ROOT / r / "best.pt") for _, r in runs},
            "states": "2nd administered dose; one later administered dose (uniform, rng([20261115, i]))",
            "doses": "own d0; d0 +-5, +-10, +-20; 100; bounded [5, 100]; dedup 0.5 mg",
            "target": "G = sum_t prod_{k<t} d_k (tumour_t - lambda_ckpt cost_t); frozen continuation policy",
            "material_threshold": MATERIAL, "truncation": "deadline -> skip unstarted tasks; keep complete "
            "8-patient blocks only", "budget_s": a.budget_s, "workers": a.workers, "train": TRAIN,
            "go_rule": GO_RULE, "script_sha256": _sha(Path(__file__))}
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    tasks = []
    for pidx in range(a.patients):
        if draws[pidx] is None:
            continue
        tasks.append(("fixed100", None, None, pidx))
        tasks += [("policy", arm, run, pidx) for arm, run in runs]
    deadline = t_start + a.budget_s
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(deadline, a.patients)) as pool:
        res = list(pool.imap_unordered(gen_task, tasks, chunksize=1))
    status = pd.DataFrame([{k: r.get(k) for k in ("kind", "arm", "run", "pidx", "status", "error",
                                                    "elapsed_s")} for r in res])
    blocks = sorted({p // 8 for p in range(a.patients)})
    bad = set(status.loc[status.status != "ok", "pidx"] // 8)
    keep = [b for b in blocks if b not in bad]
    rows = pd.DataFrame([x for r in res if r["status"] == "ok" and r["kind"] == "policy" for x in r["rows"]])
    sus = pd.DataFrame([{k: r[k] for k in ("pidx", "patient_id", "anc_set", "dsn_fixed100", "tc_fixed100")}
                        for r in res if r["status"] == "ok" and r["kind"] == "fixed100"])
    rows = rows[(rows.pidx // 8).isin(keep)].merge(sus[["pidx", "dsn_fixed100", "tc_fixed100"]], on="pidx",
                                                   how="left")
    rows.sort_values(["arm", "seed", "pidx", "state_kind", "dose"]).to_csv(out / "dataset_rows.csv.gz",
                                                                           index=False, float_format="%.9g")
    status.to_csv(out / "generation_status.csv", index=False)
    meta = {"elapsed_s": time.time() - t_start, "tasks": len(tasks), "ok": int((status.status == "ok").sum()),
            "skipped": int((status.status == "skipped").sum()), "errors": status[status.status == "error"]
            .to_dict("records"), "blocks_kept": keep, "blocks_dropped": sorted(set(blocks) - set(keep)),
            "patients_kept": int(rows.pidx.nunique()), "states": int(rows.groupby(["arm", "seed", "pidx",
                                                                                  "state_kind"]).ngroups),
            "rows": len(rows), "max_restore_err": float(rows.restore_err.max()),
            "forced_dose_mismatch_max": float((rows.first_dose - rows.dose).abs().max()),
            "held_at_forced_visit": int(rows.first_held.sum()),
            "dataset_sha256": _sha(out / "dataset_rows.csv.gz")}
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "errors"}, default=str), "| errors:", len(meta["errors"]))


# ------------------------------------------------------------------------------------------------ analysis
def pairwise_loss(dq: torch.Tensor, dg: torch.Tensor, tau: float) -> torch.Tensor:
    """Soft-label RankNet: BCEWithLogits(ΔQ/τ, σ(ΔG/τ)) minus the target entropy (so 0 at ΔQ = ΔG). Stable for
    any logit (log-sum-exp form inside binary_cross_entropy_with_logits)."""
    p = torch.sigmoid(dg / tau)
    ent = F.binary_cross_entropy(p, p, reduction="mean")
    return F.binary_cross_entropy_with_logits(dq / tau, p, reduction="mean") - ent


class _Data:
    """Tensors for one checkpoint's rows plus within-state pair indices (i < j by dose)."""

    def __init__(self, df: pd.DataFrame, obs_cols: list[str]):
        self.df = df.reset_index(drop=True)
        self.obs = torch.tensor(self.df[obs_cols].to_numpy(np.float32))
        self.a = torch.tensor((self.df.dose.to_numpy(np.float32) / 50.0 - 1.0)[:, None])
        self.g = torch.tensor(self.df.G.to_numpy(np.float32))
        sid = self.df.groupby(["pidx", "state_kind"]).ngroup().to_numpy()
        ii, jj = [], []
        for s in np.unique(sid):
            idx = np.where(sid == s)[0]
            idx = idx[np.argsort(self.df.dose.to_numpy()[idx])]
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    ii.append(idx[x])
                    jj.append(idx[y])
        self.i, self.j = torch.tensor(ii, dtype=torch.long), torch.tensor(jj, dtype=torch.long)


def _q(c1, c2, d: _Data):
    x = torch.cat([d.obs, d.a], -1)
    return c1(x)[:, 0], c2(x)[:, 0]


def _losses(c1, c2, d: _Data, var_g: float, tau: float):
    q1, q2 = _q(c1, c2, d)
    lv = (((q1 - d.g) ** 2).mean() + ((q2 - d.g) ** 2).mean()) / (2.0 * var_g)
    dg = d.g[d.j] - d.g[d.i]
    lp = 0.5 * (pairwise_loss(q1[d.j] - q1[d.i], dg, tau) + pairwise_loss(q2[d.j] - q2[d.i], dg, tau))
    return lv, lp


def train_critic(lr, tr: _Data, va: _Data, alpha: float) -> tuple:
    torch.manual_seed(TRAIN["torch_seed"])
    c1, c2 = copy.deepcopy(lr.critic1), copy.deepcopy(lr.critic2)
    params = list(c1.parameters()) + list(c2.parameters())
    var_g = float(tr.g.var())
    dg = (tr.g[tr.j] - tr.g[tr.i]).abs()
    tau = float(dg[dg > 1e-9].median())
    lv, lp = _losses(c1, c2, tr, var_g, tau)
    gv = torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(lv, params, retain_graph=True)))
    gp = torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(lp, params)))
    w = float(alpha * gv / gp) if alpha > 0 else 0.0
    opt = torch.optim.Adam(params, lr=TRAIN["lr"])
    best = (float("inf"), 0, copy.deepcopy(c1.state_dict()), copy.deepcopy(c2.state_dict()))
    hist = []
    for step in range(TRAIN["max_steps"] + 1):
        if step % TRAIN["eval_every"] == 0:
            with torch.no_grad():
                v_lv, v_lp = _losses(c1, c2, va, var_g, tau)
                t_lv, t_lp = _losses(c1, c2, tr, var_g, tau)
            v_tot = float(v_lv + w * v_lp)
            hist.append({"step": step, "train_value": float(t_lv), "train_pair": float(t_lp),
                         "val_value": float(v_lv), "val_pair": float(v_lp), "val_total": v_tot})
            if not np.isfinite(v_tot):
                raise FloatingPointError("non-finite inner-val loss")
            if v_tot < best[0]:
                best = (v_tot, step, copy.deepcopy(c1.state_dict()), copy.deepcopy(c2.state_dict()))
        if step == TRAIN["max_steps"]:
            break
        lv, lp = _losses(c1, c2, tr, var_g, tau)
        loss = lv + w * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, TRAIN["grad_clip"])
        opt.step()
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("non-finite critic parameters")
    c1.load_state_dict(best[2])
    c2.load_state_dict(best[3])
    info = {"alpha": alpha, "w_pair": w, "grad_norm_value_init": float(gv), "grad_norm_pair_init": float(gp),
            "var_g": var_g, "tau": tau, "best_step": best[1], "best_val_total": best[0],
            "n_train_rows": len(tr.df), "n_train_pairs": len(tr.i), "n_val_rows": len(va.df)}
    return c1, c2, info, pd.DataFrame(hist)


def critic_outputs(c1, c2, d: _Data) -> pd.DataFrame:
    """Q1, Q2 at every (state, dose) and dQ1/da at the policy's own dose (a = dose/50 - 1)."""
    with torch.no_grad():
        q1, q2 = _q(c1, c2, d)
    a = d.a.clone().requires_grad_(True)
    grad = torch.autograd.grad(c1(torch.cat([d.obs, a], -1)).sum(), a)[0][:, 0]
    return d.df.assign(Q1=q1.numpy().astype(float), Q2=q2.numpy().astype(float), dQ1_da=grad.numpy().astype(float))


def pair_table(df: pd.DataFrame, qcol: str = "Q1") -> pd.DataFrame:
    """Every within-state pair (lower dose i, higher dose j): is the higher dose better, truly and per critic?"""
    key = ["arm", "seed", "pidx", "state_kind"]
    m = df.merge(df, on=key, suffixes=("_i", "_j"))
    m = m[m.dose_i < m.dose_j - 1e-9]
    out = m[key + ["anc_set_i", "split_i", "course_i", "d0_i", "tag_i", "tag_j", "dose_i", "dose_j",
                   "dsn_fixed100_i"]].rename(columns=lambda c: c[:-2] if c.endswith("_i") and c not in
                                             ("dose_i", "tag_i") else c)
    out["dG"] = (m.G_j - m.G_i).to_numpy()
    out["dQ"] = (m[f"{qcol}_j"] - m[f"{qcol}_i"]).to_numpy()
    out["gap_mg"] = out.dose_j - out.dose_i
    out["reference"] = (m.tag_i == "own").to_numpy() | (m.tag_j == "own").to_numpy()
    return out


def _bucket(row) -> str:
    """Reference pairs: the size of the change from the policy's own dose."""
    step = row.dose_j - row.dose_i if row.tag_i == "own" else row.dose_i - row.dose_j  # signed change from d0
    if abs(step) <= 5.5:
        return "small (±5)"
    if abs(step) <= 20.5:
        return "medium (±10–20)"
    return "large increase (to 100)" if step > 0 else "large decrease"


def metrics(pairs: pd.DataFrame, states: pd.DataFrame) -> dict:
    """Ranking, gradient and calibration metrics (pairs and states from the same rows)."""
    p = pairs[pairs.dG.abs() > 1e-9]
    mat = p[p.dG.abs() >= MATERIAL]
    ref = pairs[pairs.reference]
    lv = states[states.tag == "own"]
    loc = states.pivot_table(index=["arm", "seed", "pidx", "state_kind"], columns="tag", values="G")
    own = lv.set_index(["arm", "seed", "pidx", "state_kind"])
    ok = loc.get("m5").notna() & loc.get("p5").notna() if {"m5", "p5"} <= set(loc.columns) else None
    out = {"n_states": int(len(lv)), "n_pairs": int(len(p)), "n_material_pairs": int(len(mat)),
           "pairwise_acc_all": float((np.sign(p.dQ) == np.sign(p.dG)).mean()),
           "pairwise_acc_material": float((np.sign(mat.dQ) == np.sign(mat.dG)).mean()) if len(mat) else np.nan,
           "share_higher_dose_truly_better_material": float((mat.dG > 0).mean()) if len(mat) else np.nan,
           "critic_prefers_higher_dose_material": float((mat.dQ > 0).mean()) if len(mat) else np.nan}
    if ok is not None and ok.any():
        cd = (loc.p5 - loc.m5)[ok]
        g = own.loc[cd.index, "dQ1_da"]
        out.update(n_gradient_states=int(len(cd)),
                   gradient_acc=float((np.sign(g) == np.sign(cd))[cd.abs() > 1e-9].mean()),
                   gradient_acc_material=float((np.sign(g) == np.sign(cd))[cd.abs() >= MATERIAL].mean()),
                   n_gradient_material=int((cd.abs() >= MATERIAL).sum()),
                   share_up_truly_better_local=float((cd > 0).mean()))
    rd = ref.dQ.to_numpy() * np.where(ref.tag_i == "own", 1.0, -1.0)  # change from d0, sign aligned to step
    rg = ref.dG.to_numpy() * np.where(ref.tag_i == "own", 1.0, -1.0)
    slope = float(np.polyfit(rd, rg, 1)[0]) if len(rd) > 2 and np.std(rd) > 0 else np.nan
    out.update(calib_rmse_diff=float(np.sqrt(np.mean((rd - rg) ** 2))), calib_mae_diff=float(np.mean(np.abs(rd - rg))),
               effect_inflation=float(np.mean(np.abs(rd)) / np.mean(np.abs(rg))), calib_slope_dG_on_dQ=slope,
               calib_corr=float(np.corrcoef(rd, rg)[0, 1]) if np.std(rd) > 0 else np.nan,
               level_bias=float((lv.Q1 - lv.G).mean()), level_rmse=float(np.sqrt(((lv.Q1 - lv.G) ** 2).mean())),
               sd_dG_reference=float(np.std(rg)))
    return out


def boot_diff(pe: pd.DataFrame, pc: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired patient-cluster bootstrap of the accuracy difference (candidate - existing) on the same pairs."""
    x = pe.assign(ce=(np.sign(pe.dQ) == np.sign(pe.dG)).astype(float),
                  cc=(np.sign(pc.dQ.to_numpy()) == np.sign(pe.dG.to_numpy())).astype(float))
    agg = x.groupby("pidx").agg(ce=("ce", "sum"), cc=("cc", "sum"), n=("ce", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), (n, len(agg)))
    ce, cc, nn = agg.ce.to_numpy()[idx].sum(1), agg.cc.to_numpy()[idx].sum(1), agg.n.to_numpy()[idx].sum(1)
    d = (cc - ce) / nn
    return float((agg.cc.sum() - agg.ce.sum()) / agg.n.sum()), float(np.percentile(d, 2.5)), float(
        np.percentile(d, 97.5))


def boot_acc(pe: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = pe.assign(c=(np.sign(pe.dQ) == np.sign(pe.dG)).astype(float)).groupby("pidx").agg(c=("c", "sum"),
                                                                                         n=("c", "size"))
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    a = x.c.to_numpy()[idx].sum(1) / x.n.to_numpy()[idx].sum(1)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def cmd_analyse(a) -> None:
    t0 = time.time()
    out = ROOT / a.out
    an = out / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    (an / "candidates").mkdir(exist_ok=True)
    torch.set_num_threads(4)
    rows = pd.read_csv(out / "dataset_rows.csv.gz")
    obs_cols = [c for c in rows.columns if c.startswith("o") and c[1:].isdigit()]
    pat = rows.groupby("pidx").dsn_fixed100.first()  # thirds over PATIENTS (hidden; diagnostic grouping only)
    rows["sus_tertile"] = rows.pidx.map(pd.qcut(pat.rank(method="first"), 3, labels=["low", "mid", "high"])
                                        ).astype(str)
    variants, infos, hists = {"existing": [], "control (α=0)": [], "candidate (α=1)": []}, [], []
    for (arm, seed, run), df in rows.groupby(["arm", "seed", "run"]):
        lr = load_learner(ROOT / run / "best.pt")
        assert len(obs_cols) == len(lr.layout.features) == lr.obs_dim, "observation layout mismatch"
        d_all = _Data(df, obs_cols)
        tr, va = (_Data(df[df.inner == k], obs_cols) for k in ("inner_train", "inner_val"))
        variants["existing"].append(critic_outputs(lr.critic1, lr.critic2, d_all))
        for name, alpha in (("control (α=0)", 0.0), ("candidate (α=1)", TRAIN["alpha"])):
            c1, c2, info, hist = train_critic(lr, tr, va, alpha)
            infos.append({"arm": arm, "seed": seed, "variant": name, **info})
            hists.append(hist.assign(arm=arm, seed=seed, variant=name))
            variants[name].append(critic_outputs(c1, c2, d_all))
            torch.save({"critic1": c1.state_dict(), "critic2": c2.state_dict(), "source": f"{run}/best.pt",
                        "info": info}, an / "candidates" / f"{arm}_seed{seed}_{'alpha1' if alpha else 'alpha0'}.pt")
    sv = {k: pd.concat(v, ignore_index=True) for k, v in variants.items()}
    pt = {k: pair_table(v) for k, v in sv.items()}
    for k in pt:
        pt[k]["bucket"] = np.where(pt[k].reference, pt[k].apply(_bucket, axis=1), "non-reference")
    res = []
    for k in sv:
        for split in ("dev", "eval"):
            for grp, sel in [("pooled", slice(None))] + [(ALGO[x], x) for x in POLICIES]:
                s = sv[k][(sv[k].split == split)]
                p = pt[k][(pt[k].split == split)]
                if grp != "pooled":
                    s, p = s[s.arm == sel], p[p.arm == sel]
                res.append({"variant": k, "split": split, "group": grp, **metrics(p, s)})
        for (arm, seed), s in sv[k][sv[k].split == "eval"].groupby(["arm", "seed"]):
            p = pt[k][(pt[k].split == "eval") & (pt[k].arm == arm) & (pt[k].seed == seed)]
            res.append({"variant": k, "split": "eval", "group": f"{ALGO[arm]} seed {seed}", **metrics(p, s)})
    res = pd.DataFrame(res)
    res.to_csv(an / "metrics.csv", index=False, float_format="%.5g")
    # subgroups (eval, material pairs): ANC model, susceptibility thirds, state timing, dose-change bucket
    sub = []
    for k in pt:
        p = pt[k][(pt[k].split == "eval") & (pt[k].dG.abs() >= MATERIAL)]
        p = p.merge(sv[k][["pidx", "sus_tertile"]].drop_duplicates(), on="pidx", how="left")
        p["timing"] = np.where(p.state_kind == "course2", "course 2",
                               np.where(p.course <= 4, "courses 3-4", "course 5+"))
        for col in ("anc_set", "sus_tertile", "timing", "bucket"):
            for lev, g in p.groupby(col):
                for grp, gg in [("pooled", g)] + [(ALGO[x], g[g.arm == x]) for x in POLICIES]:
                    if len(gg):
                        sub.append({"variant": k, "by": col, "level": lev, "group": grp, "n_pairs": len(gg),
                                    "acc": float((np.sign(gg.dQ) == np.sign(gg.dG)).mean()),
                                    "share_higher_truly_better": float((gg.dG > 0).mean())})
    sub = pd.DataFrame(sub)
    sub.to_csv(an / "subgroups.csv", index=False, float_format="%.5g")
    # paired bootstrap: candidate (and control) vs existing on identical held-out material pairs
    boot = []
    for k in ("control (α=0)", "candidate (α=1)"):
        for grp, sel in [("pooled", None)] + [(ALGO[x], x) for x in POLICIES]:
            m = (pt["existing"].split == "eval") & (pt["existing"].dG.abs() >= MATERIAL)
            if sel:
                m &= pt["existing"].arm == sel
            pe, pc = pt["existing"][m], pt[k][m.to_numpy()]
            assert np.allclose(pe.dG.to_numpy(), pc.dG.to_numpy())
            d, lo, hi = boot_diff(pe, pc)
            boot.append({"variant": k, "group": grp, "diff": d, "lo": lo, "hi": hi, "n_pairs": int(m.sum()),
                         "n_patients": int(pe.pidx.nunique()), "acc_existing_ci": boot_acc(pe),
                         "acc_variant_ci": boot_acc(pc)})
    boot = pd.DataFrame(boot)
    boot.to_csv(an / "bootstrap.csv", index=False, float_format="%.5g")
    pd.DataFrame(infos).to_csv(an / "training.csv", index=False, float_format="%.6g")
    pd.concat(hists).to_csv(an / "training_history.csv", index=False, float_format="%.6g")
    decision = go_decision(res, sub, boot, rows)
    summary = {"elapsed_s": time.time() - t0, "decision": decision, "train": TRAIN, "go_rule": GO_RULE,
               "training": infos}
    (an / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _figure(sv, pt, an)
    print(json.dumps({"elapsed_s": round(time.time() - t0, 1), "decision": decision["recommendation"]}))


def go_decision(res: pd.DataFrame, sub: pd.DataFrame, boot: pd.DataFrame, rows: pd.DataFrame) -> dict:
    def r(v, g, col):
        return float(res[(res.variant == v) & (res.split == "eval") & (res.group == g)][col].iloc[0])

    cand, ex = "candidate (α=1)", "existing"
    b = boot[(boot.variant == cand) & (boot.group == "pooled")].iloc[0]
    by_algo = {ALGO[x]: r(cand, ALGO[x], "pairwise_acc_material") - r(ex, ALGO[x], "pairwise_acc_material")
               for x in POLICIES}
    sc, se = sub[(sub.variant == cand) & (sub.group == "pooled")], sub[(sub.variant == ex) & (sub.group == "pooled")]
    mg = sc.merge(se, on=["by", "level"], suffixes=("_c", "_e"))
    mg = mg[mg.by.isin(["anc_set", "bucket"])]
    checks = {
        "G1": bool(b["diff"] >= 0.05 and b["lo"] > 0),
        "G2": bool(all(v > 0 for v in by_algo.values())),
        "G3": bool(r(cand, "pooled", "gradient_acc") >= r(ex, "pooled", "gradient_acc") - 0.02),
        "G4": bool(r(cand, "pooled", "calib_rmse_diff") <= 1.10 * r(ex, "pooled", "calib_rmse_diff")),
        "G5": bool(((mg.acc_c - mg.acc_e) >= 0).all()),
        "G6": bool(np.isfinite(rows.G).all() and rows.restore_err.max() < 1e-9),
    }
    if all(checks.values()):
        rec = "A. GO"
    elif b["diff"] < 0.02 or b["hi"] <= 0:
        rec = "B. NO-GO"
    else:
        rec = "C. INCONCLUSIVE"
    return {"recommendation": rec, "checks": checks, "pooled_improvement": b.to_dict(),
            "improvement_by_algorithm": by_algo,
            "subgroup_changes": (mg.assign(change=mg.acc_c - mg.acc_e)[["by", "level", "change"]]
                                 .to_dict("records"))}


def _figure(sv, pt, an: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surf = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    col = {"existing": "#52514e", "control (α=0)": "#2a78d6", "candidate (α=1)": "#eb6834"}
    plt.rcParams.update({"figure.facecolor": surf, "axes.facecolor": surf, "axes.edgecolor": grid,
                         "axes.grid": True, "grid.color": grid, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 8, "legend.frameon": False, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for k, p in pt.items():
        e = p[(p.split == "eval") & p.reference]
        x = e.dQ * np.where(e.tag_i == "own", 1.0, -1.0)
        y = e.dG * np.where(e.tag_i == "own", 1.0, -1.0)
        if k != "control (α=0)":
            axes[0].scatter(x, y, s=6, alpha=0.35, color=col[k], label=k, edgecolor="none")
    lim = np.nanpercentile(np.abs(np.concatenate([pt["existing"].dG, pt["existing"].dQ])), 99)
    axes[0].plot([-lim, lim], [-lim, lim], color=ink2, lw=1.0)
    axes[0].axhline(0, color=grid, lw=0.8)
    axes[0].axvline(0, color=grid, lw=0.8)
    axes[0].set_xlim(-lim, lim)
    axes[0].set_ylim(-lim, lim)
    axes[0].set_xlabel("critic's predicted change ΔQ1 (dose change from the policy's own)")
    axes[0].set_ylabel("realised change ΔG (exact objective)")
    axes[0].set_title("Calibration, held-out patients (diagonal = perfect)", fontsize=8, loc="left")
    axes[0].legend(fontsize=7, loc="upper left")
    order = ["small (±5)", "medium (±10–20)", "large increase (to 100)", "all material pairs"]
    for n_k, (k, p) in enumerate(pt.items()):
        e = p[(p.split == "eval") & (p.dG.abs() >= MATERIAL)]
        acc = [float((np.sign(g.dQ) == np.sign(g.dG)).mean()) if len(g) else np.nan
               for g in [e[e.bucket == b] for b in order[:3]] + [e]]
        axes[1].scatter(np.arange(4) + (n_k - 1) * 0.18, acc, s=36, color=col[k], label=k, zorder=3,
                        edgecolor=surf)
    axes[1].axhline(0.5, color=ink2, lw=1.0)
    axes[1].set_xticks(range(4), order, fontsize=7)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("pairwise ranking accuracy (material pairs)")
    axes[1].set_title("Ranking accuracy, held-out patients (chance = 0.5)", fontsize=8, loc="left")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(an / "fig_offline_critic.png", dpi=160)
    plt.close(fig)


def cmd_posthoc(a) -> None:
    """POST HOC (added after the pre-registered analysis had been seen; labelled so in every output):
    (1) checkpoint-level paired t intervals of the held-out change (the project's standing rule calls a difference
    only if BOTH the patient bootstrap and the seed/checkpoint-level interval exclude zero; the plan omitted the
    latter); (2) held-out ranking accuracy at stricter |ΔG| thresholds. No training; saved critics only."""
    from scipy import stats

    t0 = time.time()
    out = ROOT / a.out
    an = out / "analysis"
    m = pd.read_csv(an / "metrics.csv")
    ps = m[(m.split == "eval") & m.group.str.contains(" seed ")]
    res = []
    for metric in ("pairwise_acc_material", "pairwise_acc_all", "gradient_acc", "calib_rmse_diff", "level_rmse"):
        e = ps[ps.variant == "existing"].set_index("group")[metric]
        c = ps[ps.variant == "candidate (α=1)"].set_index("group")[metric].loc[e.index]
        d = c - e
        for grp, pre in (("pooled", ""), ("TD3 n=1", "TD3"), ("coordinated MATD3 n=1", "coordinated")):
            x = d[[i for i in d.index if i.startswith(pre)]].to_numpy()
            se = x.std(ddof=1) / np.sqrt(len(x))
            q = stats.t.ppf(0.975, len(x) - 1)
            res.append({"metric": metric, "group": grp, "n_checkpoints": len(x), "mean_change": x.mean(),
                        "t_lo": x.mean() - q * se, "t_hi": x.mean() + q * se,
                        "n_unchanged": int((np.abs(x) < 1e-12).sum()), "posthoc": True})
    pd.DataFrame(res).to_csv(an / "posthoc_checkpoint_level.csv", index=False, float_format="%.5g")
    rows = pd.read_csv(out / "dataset_rows.csv.gz")
    obs_cols = [c for c in rows.columns if c.startswith("o") and c[1:].isdigit()]
    thr = []
    for (arm, seed, run), df in rows[rows.split == "eval"].groupby(["arm", "seed", "run"]):
        lr = load_learner(ROOT / run / "best.pt")
        d = _Data(df, obs_cols)
        c1, c2 = copy.deepcopy(lr.critic1), copy.deepcopy(lr.critic2)
        ck = torch.load(an / "candidates" / f"{arm}_seed{seed}_alpha1.pt")
        c1.load_state_dict(ck["critic1"])
        c2.load_state_dict(ck["critic2"])
        for name, (q1, q2) in (("existing", (lr.critic1, lr.critic2)), ("candidate (α=1)", (c1, c2))):
            p = pair_table(critic_outputs(q1, q2, d))
            for th in (1e-9, MATERIAL, 0.02, 0.05):
                g = p[p.dG.abs() >= th]
                thr.append({"variant": name, "arm": arm, "seed": seed, "threshold": th, "n_pairs": len(g),
                            "n_correct": int((np.sign(g.dQ) == np.sign(g.dG)).sum())})
    thr = pd.DataFrame(thr).groupby(["variant", "threshold"]).agg(n_pairs=("n_pairs", "sum"),
                                                                  n_correct=("n_correct", "sum")).reset_index()
    thr["acc"] = thr.n_correct / thr.n_pairs
    thr["posthoc"] = True
    thr.to_csv(an / "posthoc_thresholds.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(res).round(4).to_string(index=False))
    print(thr.round(4).to_string(index=False))
    print(f"posthoc {time.time() - t0:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default="results/v2rl/offline_critic")
    g.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    g.add_argument("--patients", type=int, default=120)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--budget-s", type=float, default=360.0)
    an = sub.add_parser("analyse")
    an.add_argument("--out", default="results/v2rl/offline_critic")
    ph = sub.add_parser("posthoc")
    ph.add_argument("--out", default="results/v2rl/offline_critic")
    a = ap.parse_args()
    {"generate": cmd_generate, "analyse": cmd_analyse, "posthoc": cmd_posthoc}[a.cmd](a)


if __name__ == "__main__":
    main()
