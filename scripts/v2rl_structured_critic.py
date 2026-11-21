#!/usr/bin/env python
"""Offline gate for ONE approved design: a structured, patient-conditioned dose-effect critic. Research only;
simulated patients; actors frozen; no RL training in this script.

    python scripts/v2rl_structured_critic.py dryrun --out results/v2rl/structured_critic   # mechanics only
    python scripts/v2rl_structured_critic.py run    --out results/v2rl/structured_critic   # confirmation ONCE

Architecture (per twin; the original critic network is reused, unchanged, as the value part):
    Q(s, a) = V(s) + g(s, a) - g(s, a_ref(s))
    V(s)    = Qbase(s, a_ref(s))         the checkpoint's critic network evaluated at the reference dose
    g(s, a) = u(s) a + v(s) a^2          (u, v) = W phi(s) + b, a linear map of the standardised observations
                                         (2 x 28 = 56 parameters, zero-initialised, L2-regularised, no sign
                                         constraint)
    a_ref   = last administered dose (observation `last_dose_frac`) if `has_dosed`, else 75 mg/m^2
              (normalised a = dose/50 - 1)
Within a state, Q differences come from g alone (V cancels exactly), and dQ/da = u(s) + 2 v(s) a. The critic
input is the original (observation, action) vector, so the TD3 / sequential-MATD3 interfaces are unchanged.

Arms (each of 10 checkpoints: TD3 n=1 and coordinated MATD3 n=1, seeds 0-4, best.pt):
  A  the existing critic.
  B  structured critic, Bellman only: the checkpoint's own Bellman objective, as a frozen-target regression on its
     own replay (learner target code; 20% held out).
  S  structured critic, Bellman + L_cb: the class-balanced Huber loss on patient-paired counterfactual return
     differences (from scripts/v2rl_critic_fix.py, unchanged), applied to both twins.
  L  comparator: per-checkpoint class-balanced logistic regression on EXACTLY the critic's permitted inputs
     (the 27 observations and the two doses), with the same training patients and the same patient-disjoint
     evaluation.
B and S share every setting: Adam (base lr 1e-4, head lr 1e-2), 400 steps, anchor minibatch 2048 from the same
seeded generator, head L2 1e-3, gradient clip 10, w(L_cb) = 1, seed 0. They also share the selection rule:
every 10 steps, the lowest DEVELOPMENT-cohort L_cb among steps whose held-out Bellman loss is <= 1.10 x the
minimum held-out Bellman loss B reaches. (The existing critic is not the reference: it was trained online on
these replay transitions, so its held-out loss is partly in-sample.) If no step is eligible, the lowest held-out
Bellman step is used and flagged.

Data.
- Training: cached counterfactual data, cohorts 4, 5 and 6 (188 patients). Their provenance permits training;
  none is used for selection or evaluation.
- Development: cohort 7 (32 new patients), used for selection only.
- Confirmation: cohort 8 (60 new patients), evaluated once against GATE, which is written before either new
  cohort is simulated. Indices 0-6 are used (population 0-2, audit 3, offline 4-6); the test cohort is never built.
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_critic_diagnosis as dg  # noqa: E402
import v2rl_critic_fix as cf  # noqa: E402
import v2rl_offline_critic as oc  # noqa: E402
import v2rl_offline_critic_diff as dx  # noqa: E402
from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.learners import load_learner  # noqa: E402

DEV, CONF = (7, "structured_dev", 32), (8, "structured_confirm", 60)  # (cohort index, name, patients)
USED = {0, 1, 2, 3, 4, 5, 6}
CONF_OFFSET = 100  # combined simulation id of confirmation patient i = 100 + i (ANC model = id % 4)
CACHED = {4: "results/v2rl/offline_critic/dataset_rows.csv.gz", 5: "results/v2rl/offline_critic_diff/dataset_rows.csv.gz",
          6: "results/v2rl/critic_fix/offline/confirmation_rows.csv.gz"}
I_LAST, I_HAS = 3, 5  # observation positions of last_dose_frac and has_dosed (asserted against the layout)
SET = {"lr_base": 1e-4, "lr_head": 1e-2, "steps": 400, "batch": 2048, "eval_every": 10, "grad_clip": 10.0,
       "head_l2": 1e-3, "w_cb": 1.0, "seed": 0, "guard": 1.10, "material": oc.MATERIAL, "huber_beta": 1.0,
       "ref_default_mg": 75.0}
BUDGET = {"gen_deadline_s": 480, "workers": 8, "train_deadline_s": 700}
GATE = {
    "population": "confirmation cohort 8, material pairs |dG| >= 0.005, pooled over the 10 critics; balanced "
                  "accuracy = (higher-is-better recall + lower-is-better recall) / 2",
    "intervals": "patient-cluster paired bootstrap 95% (2000) AND checkpoint-level paired t 95% (df 9)",
    "GO requires ALL": {
        "T1": "balanced accuracy S >= 0.65; S - A >= +0.08 and S - B >= +0.03, each with BOTH intervals excluding 0",
        "T2": "lower-is-better recall S >= 0.60, higher-is-better recall S >= 0.60, and lower-is-better recall on "
              "increases > 20 mg/m2 >= 0.60",
        "T3": "no memorisation: balanced accuracy S on its training patients minus on confirmation <= 0.10",
        "T4": "comparator: balanced accuracy S >= L - 0.05",
        "T5": "gradient direction (sign of dQ1/d dose vs the +-5 mg/m2 central difference): balanced >= 0.60 and "
              "S - A > 0 with the patient bootstrap CI excluding 0",
        "T6": "calibrated dose effects: RMSE(dQ - dG) S <= A, and size inflation S in [0.5, 2.0]",
        "T7": "patient-specific: correlation of S's within-state dose slope with the true slope >= 0.30",
        "T8": "decision regret of the argmax over candidate doses: S < A with BOTH intervals excluding 0 "
              "(always-highest reported, not gating)",
        "T9": "valid value learning: for every critic, S's selected step has held-out Bellman loss <= 1.10 x the "
              "minimum reached by B (same architecture, Bellman only; both out-of-sample on the same held-out "
              "replay); absolute Q RMSE against the true counterfactual returns, S <= 1.10 x A",
        "T10": "generalisation: balanced accuracy S - A >= 0 in every ANC model and timing group; S > A in >= 8 of "
               "10 critics",
        "T11": "integrity: finite values, exact restores, inputs = the layout's observations only, confirmation "
               "unused before evaluation"},
    "otherwise": "NO-GO: stop; no online RL training",
    "fixed": "written before cohorts 7 and 8 are simulated; never changed after evaluation"}


# ------------------------------------------------------------------------------------------------ architecture
def ref_action(obs: torch.Tensor) -> torch.Tensor:
    """Observation-derived feasible reference dose (normalised): the last administered dose, else 75 mg/m^2."""
    has = obs[:, I_HAS:I_HAS + 1] > 0.5
    return torch.where(has, 2.0 * obs[:, I_LAST:I_LAST + 1] - 1.0,
                       torch.full_like(obs[:, :1], SET["ref_default_mg"] / 50.0 - 1.0))


class DoseEffectHead(nn.Module):
    """g(s, a) = u(s) a + v(s) a^2 with (u, v) linear in standardised observations; zero-initialised."""

    def __init__(self, obs_dim: int, mu: np.ndarray, sd: np.ndarray):
        super().__init__()
        self.lin = nn.Linear(obs_dim, 2)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))

    def coef(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        uv = self.lin((obs - self.mu) / self.sd)
        return uv[:, :1], uv[:, 1:2]

    def forward(self, obs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        u, v = self.coef(obs)
        return u * a + v * a * a


class StructuredCritic(nn.Module):
    """Q(s, a) = Qbase(s, a_ref) + g(s, a) - g(s, a_ref); the input is the original cat(observation, action)."""

    def __init__(self, base: nn.Module, head: DoseEffectHead):
        super().__init__()
        self.base, self.head = base, head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        obs, a = x[:, :-1], x[:, -1:]
        ar = ref_action(obs)
        return self.base(torch.cat([obs, ar], -1)) + self.head(obs, a) - self.head(obs, ar)


def make_structured(lr, mu, sd) -> tuple[StructuredCritic, StructuredCritic]:
    assert lr.layout.features[I_LAST] == "last_dose_frac" and lr.layout.features[I_HAS] == "has_dosed"
    return tuple(StructuredCritic(copy.deepcopy(c), DoseEffectHead(lr.obs_dim, mu, sd)) for c in (lr.critic1, lr.critic2))


# ------------------------------------------------------------------------------------------------ generation
def _init_cohorts(deadline: float, spec: list) -> None:
    torch.set_num_threads(1)
    draws = {}
    for pid, ci, name, i in spec:
        d = pop.draw_patient(oc.MASTER_SEED, name, ci, i)
        for key in pop.ANC_PARAMETER_SETS:
            pop.individualize(d, key, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=5.0)
        draws[pid] = d
    oc._W.update(deadline=deadline, lr={}, exp=load_experiment(ROOT / oc.CFG), draws=draws)


def cohort_spec(cohorts) -> tuple[list, list]:
    spec, excluded = [], []
    for (ci, name, n), off in cohorts:
        if ci in pop.COHORT_INDEX.values() or ci in USED:
            raise RuntimeError(f"cohort index {ci} is in use")
        for i in range(n):
            d = pop.draw_patient(oc.MASTER_SEED, name, ci, i)
            try:
                for key in pop.ANC_PARAMETER_SETS:
                    pop.individualize(d, key, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=5.0)
                spec.append((off + i, ci, name, i))
            except pop.InvalidDrawError as exc:
                excluded.append({"cohort": ci, "patient_index": i, "reason": f"invalid: {exc}"})
    return spec, excluded


def generate(t0: float, cohorts, deadline_s: float, workers: int, runs: list) -> tuple:
    spec, excluded = cohort_spec(cohorts)
    tasks = []
    for pid, *_ in spec:  # dev first, then confirmation; blocks of 4 in order
        tasks.append(("fixed100", None, None, pid))
        tasks += [("policy", arm, run, pid) for arm, run in runs]
    res, marks = [], {}
    with mp.get_context("spawn").Pool(workers, initializer=_init_cohorts, initargs=(t0 + deadline_s, spec)) as pool:
        probe = pool.map(dx._env_probe, range(workers))
        tp = time.time()
        for r in pool.imap_unordered(oc.gen_task, tasks, chunksize=1):
            res.append(r)
            if len(res) in (16, 200, 600) or len(res) == len(tasks):
                marks[len(res)] = time.time() - tp
                print(f"  {len(res)}/{len(tasks)} tasks in {marks[len(res)]:.0f} s", flush=True)
    st = pd.DataFrame([{k: r.get(k) for k in ("kind", "arm", "run", "pidx", "status", "error", "elapsed_s")}
                       for r in res])
    bad = set(st.loc[st.status != "ok", "pidx"] // 4)
    keep = sorted({p // 4 for p, *_ in spec} - bad)
    rows = pd.DataFrame([x for r in res if r["status"] == "ok" and r["kind"] == "policy" for x in r["rows"]])
    sus = pd.DataFrame([{k: r[k] for k in ("pidx", "dsn_fixed100", "tc_fixed100")} for r in res
                        if r["status"] == "ok" and r["kind"] == "fixed100"])
    rows = rows[(rows.pidx // 4).isin(keep)].merge(sus, on="pidx", how="left") if len(rows) else rows
    cmap = {pid: (ci, i) for pid, ci, _, i in spec}
    rows["cohort"] = rows.pidx.map(lambda p: cmap[p][0])
    rows["pidx"] = rows.pidx.map(lambda p: 1000 * (cmap[p][0] - 4) + cmap[p][1])  # unique id: 3000+i, 4000+i
    return rows, st, {"tasks": len(tasks), "ok": int((st.status == "ok").sum()),
                      "skipped": int((st.status == "skipped").sum()),
                      "errors": st[st.status == "error"].to_dict("records"), "throughput_marks_s": marks,
                      "worker_env": probe[0], "blocks_kept": keep, "excluded_draws": excluded,
                      "patients_kept": {int(c): int(n) for c, n in rows.groupby("cohort").pidx.nunique().items()}}


def assemble_training() -> pd.DataFrame:
    frames = []
    for c, path in CACHED.items():
        r = pd.read_csv(ROOT / path).assign(cohort=c)
        r["pidx"] = r.pidx + 1000 * (c - 4)
        frames.append(r)
    cols = [c for c in frames[0].columns if all(c in f.columns for f in frames)]
    return pd.concat([f[cols] for f in frames], ignore_index=True)


# ------------------------------------------------------------------------------------------------ training
def select(hist: pd.DataFrame, snaps: dict, guard: float) -> tuple:
    """Lowest dev L_cb among steps with held-out Bellman <= guard; else the lowest held-out Bellman step (flagged)."""
    el = hist[hist.holdout_bell <= guard]
    met = len(el) > 0
    row = el.loc[el.dev_cb.idxmin()] if met else hist.loc[hist.holdout_bell.idxmin()]
    st = int(row.step)
    return st, met, float(row.dev_cb), float(row.holdout_bell), snaps[st]


def train_variant(lr, anc: dict, tr, dv, variant: str, steps: int, mu, sd) -> tuple:
    """Full trajectory; snapshots at every evaluation step (selection happens afterwards with the B-relative guard)."""
    torch.manual_seed(SET["seed"])
    gen = torch.Generator().manual_seed(SET["seed"])
    q1, q2 = make_structured(lr, mu, sd)
    base_p = [*q1.base.parameters(), *q2.base.parameters()]
    head_p = [*q1.head.parameters(), *q2.head.parameters()]
    for p in base_p + head_p:
        p.requires_grad_(True)
    opt = torch.optim.Adam([{"params": base_p, "lr": SET["lr_base"]}, {"params": head_p, "lr": SET["lr_head"]}])
    w_tr, w_dv = cf.cb_weights(tr), cf.cb_weights(dv)
    dgt = tr.g[tr.j] - tr.g[tr.i]
    s = float(dgt[dgt.abs() >= SET["material"]].std())

    def lb(x, y):
        return 0.5 * (F.mse_loss(q1(x)[:, 0], y) + F.mse_loss(q2(x)[:, 0], y)) / anc["var_y"]

    def lc(d, w):
        a1, a2 = oc._q(q1, q2, d)
        return 0.5 * (cf.cb_huber(a1, d, w, s, SET["huber_beta"]) + cf.cb_huber(a2, d, w, s, SET["huber_beta"]))

    def l2():
        return SET["head_l2"] * (q1.head.lin.weight.pow(2).sum() + q2.head.lin.weight.pow(2).sum())

    hist, snaps = [], {}
    for step in range(steps + 1):
        if step % SET["eval_every"] == 0:
            with torch.no_grad():
                v_cb, v_bell, t_cb = float(lc(dv, w_dv)), float(lb(anc["x_ho"], anc["y_ho"])), float(lc(tr, w_tr))
            if not all(np.isfinite([v_cb, v_bell, t_cb])):
                raise FloatingPointError(f"non-finite loss at step {step}")
            hist.append({"step": step, "dev_cb": v_cb, "holdout_bell": v_bell, "train_cb": t_cb})
            snaps[step] = (copy.deepcopy(q1.state_dict()), copy.deepcopy(q2.state_dict()))
        if step == steps:
            break
        idx = torch.randint(0, len(anc["y_tr"]), (SET["batch"],), generator=gen)
        loss = lb(anc["x_tr"][idx], anc["y_tr"][idx]) + l2()
        if variant == "S":
            loss = loss + SET["w_cb"] * lc(tr, w_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_p + head_p, SET["grad_clip"])
        opt.step()
    return (q1, q2), snaps, pd.DataFrame(hist), {"variant": variant, "pair_sd": s, "n_train_rows": len(tr.df),
                                                 "n_dev_rows": len(dv.df)}


def logistic_comparator(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    """Class-balanced logistic on EXACTLY the critic's permitted inputs: 27 observations + the two doses."""
    feats = ["dose_i", "dose_j"] + [f"o{k}_i" for k in range(27)]
    trm = tr[tr.dG.abs() >= SET["material"]]
    X, Xt = trm[feats].to_numpy(np.float32), te[feats].to_numpy(np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    y = torch.tensor((trm.dG > 0).to_numpy(np.float32))
    w = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    net = dg._fit(torch.tensor((X - mu) / sd), y, w, 0)
    with torch.no_grad():
        return net(torch.tensor((Xt - mu) / sd))[:, 0].numpy()


def _pairs_obs(df: pd.DataFrame) -> pd.DataFrame:
    p = dg.pairs(df.assign(cover=0.0, c5_role="x"), [f"o{k}" for k in range(27)])
    for c in ("dose_i", "dose_j"):
        p[c] = p[c].astype(float)
    return p


# ------------------------------------------------------------------------------------------------ evaluation
def _grad_states(sv: pd.DataFrame) -> pd.DataFrame:
    key = ["arm", "seed", "pidx", "state_kind"]
    loc = sv.pivot_table(index=key, columns="tag", values="G")
    own = sv[sv.tag == "own"].set_index(key)
    ok = loc.m5.notna() & loc.p5.notna()
    cd = (loc.p5 - loc.m5)[ok]
    cd = cd[cd.abs() >= SET["material"]]
    return pd.DataFrame({"cd": cd, "g": own.loc[cd.index, "dQ1_da"]}).reset_index()


def _grad_bal(gs: pd.DataFrame) -> dict:
    up = gs.cd > 0
    tpr, tnr = float((gs.g[up] > 0).mean()), float((gs.g[~up] < 0).mean())
    return {"grad_TPR_up": tpr, "grad_TNR_down": tnr, "grad_balanced": (tpr + tnr) / 2, "n_grad_states": len(gs)}


def _boot_grad(ga: pd.DataFrame, gb: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple:
    up = (ga.cd > 0).to_numpy()
    df = pd.DataFrame({"pidx": ga.pidx.to_numpy(), "up": up, "ca": (ga.g.to_numpy() > 0) == up,
                       "cb": (gb.g.to_numpy() > 0) == up})
    agg = df.groupby("pidx").apply(lambda g: pd.Series({"nu": g.up.sum(), "nd": (~g.up).sum(), "au": (g.ca & g.up).sum(),
                                                        "ad": (g.ca & ~g.up).sum(), "bu": (g.cb & g.up).sum(),
                                                        "bd": (g.cb & ~g.up).sum()})).to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(agg), (n, len(agg)))
    S = agg[idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):  # a replicate with no state of one class is dropped
        d = 0.5 * (S[:, 4] / S[:, 0] + S[:, 5] / S[:, 1]) - 0.5 * (S[:, 2] / S[:, 0] + S[:, 3] / S[:, 1])
    T = agg.sum(0)
    return (float(0.5 * (T[4] / T[0] + T[5] / T[1]) - 0.5 * (T[2] / T[0] + T[3] / T[1])),
            float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)))


def _slope_corr(sv: pd.DataFrame) -> float:
    key = ["arm", "seed", "pidx", "state_kind"]
    sl = sv.groupby(key).apply(lambda s: pd.Series({"t": np.polyfit(s.dose, s.G, 1)[0], "q": np.polyfit(s.dose, s.Q1, 1)[0]})
                               if s.dose.nunique() > 2 else pd.Series({"t": np.nan, "q": np.nan})).dropna()
    return float(sl.t.corr(sl.q))


def evaluate_once(out: Path, ev: dict, critics: dict, comp: dict, info: dict, train_bal: dict, integrity: bool,
                  t0: float) -> dict:
    flag = out / "confirmation_result.json"
    if flag.exists():
        sys.exit(f"{flag} exists: the confirmation cohort has already been evaluated once")
    keys = [k for k in ev if all(v in critics[k] for v in "ABS")]
    sv = {v: pd.concat([oc.critic_outputs(*critics[k][v], ev[k]) for k in keys], ignore_index=True) for v in "ABS"}
    pt = {v: cf._pair_frame(sv[v]) for v in "ABS"}
    mat = (pt["A"].dG.abs() >= SET["material"]).to_numpy()
    for v in "BS":
        assert np.allclose(pt[v].dG.to_numpy(), pt["A"].dG.to_numpy())
    pm = {v: pt[v][mat].reset_index(drop=True) for v in "ABS"}
    # comparator L on the identical material pairs (scores aligned by pair keys)
    lp = pm["A"][["arm", "seed", "pidx", "state_kind", "dose_i", "dose_j", "dG", "timing", "anc_set", "gap_mg"]].copy()
    lp = lp.merge(pd.concat(comp.values(), ignore_index=True), on=["arm", "seed", "pidx", "state_kind", "dose_i",
                                                                    "dose_j"], how="left", validate="one_to_one")
    assert lp.score.notna().all()
    pm["L"] = lp.assign(dQ=lp.score)
    gs = {v: _grad_states(sv[v]) for v in "ABS"}
    rows = []
    for v in "ABSL":
        r = {"variant": v, "group": "pooled", **cf._bal(pm[v]),
             "TNR_large_increase": cf._bal(pm[v][pm[v].gap_mg > 20.5])["TNR_lower"]}
        if v != "L":
            m = oc.metrics(pt[v], sv[v])
            reg = cf._regret(sv[v])
            r.update(**_grad_bal(gs[v]), calib_rmse_diff=m["calib_rmse_diff"], effect_inflation=m["effect_inflation"],
                     calib_corr=m["calib_corr"], level_rmse=m["level_rmse"], slope_corr=_slope_corr(sv[v]),
                     regret_critic=float(reg.critic.mean()), regret_always_highest=float(reg.always_highest.mean()),
                     regret_always_lowest=float(reg.always_lowest.mean()), regret_own=float(reg.own_dose.mean()))
        rows.append(r)
        for (arm, seed), g in pm[v].groupby(["arm", "seed"]):
            rr = {"variant": v, "group": f"{oc.ALGO[arm]} seed {seed}", **cf._bal(g)}
            if v != "L":
                rr["regret_critic"] = float(cf._regret(sv[v][(sv[v].arm == arm) & (sv[v].seed == seed)]).critic.mean())
            rows.append(rr)
        for col in ("anc_set", "timing"):
            for lev, g in pm[v].groupby(col):
                rows.append({"variant": v, "group": f"{col}={lev}", **cf._bal(g)})
    met = pd.DataFrame(rows)
    pool = met[met.group == "pooled"].set_index("variant")
    per = met[met.group.str.contains(" seed ")]
    pb = per.pivot_table(index="group", columns="variant", values="balanced_acc")
    pr = per.pivot_table(index="group", columns="variant", values="regret_critic")
    boot, tci = {}, {}
    for a_, b_ in (("A", "S"), ("B", "S"), ("L", "S"), ("A", "B")):
        boot[f"bal {b_}-{a_}"] = dict(zip(("diff", "lo", "hi"), cf._boot_bal(pm[a_], pm[b_])))
        tci[f"bal {b_}-{a_}"] = dict(zip(("mean", "lo", "hi"), dx._tci(pb[b_] - pb[a_])))
    for a_, b_ in (("A", "S"), ("B", "S")):
        ra, rb = cf._regret(sv[a_]), cf._regret(sv[b_])
        x = ra[["arm", "seed", "pidx", "state_kind", "critic"]].merge(rb[["arm", "seed", "pidx", "state_kind", "critic"]],
                                                                      on=["arm", "seed", "pidx", "state_kind"],
                                                                      suffixes=("_a", "_b"))
        boot[f"regret {a_}-{b_}"] = dict(zip(("diff", "lo", "hi"), cf._boot_mean_diff(x, "critic_a", "critic_b")))
        tci[f"regret {a_}-{b_}"] = dict(zip(("mean", "lo", "hi"), dx._tci(pr[a_] - pr[b_])))
    boot["grad S-A"] = dict(zip(("diff", "lo", "hi"), _boot_grad(gs["A"], gs["S"])))
    sub = met[met.group.str.startswith(("anc_set=", "timing="))].pivot_table(index="group", columns="variant",
                                                                             values="balanced_acc")
    ex = lambda k: boot[k]["lo"] > 0 and tci[k]["lo"] > 0  # noqa: E731
    bell_ok = all(info[k]["S"]["guard_met"] and info[k]["S"]["holdout_bell_ratio_vs_B"] <= SET["guard"] + 1e-9
                  for k in keys)
    checks = {
        "T1": bool(pool.loc["S", "balanced_acc"] >= 0.65 and boot["bal S-A"]["diff"] >= 0.08 and
                   boot["bal S-B"]["diff"] >= 0.03 and ex("bal S-A") and ex("bal S-B")),
        "T2": bool(pool.loc["S", "TNR_lower"] >= 0.60 and pool.loc["S", "TPR_higher"] >= 0.60 and
                   pool.loc["S", "TNR_large_increase"] >= 0.60),
        "T3": bool(train_bal["S"] - pool.loc["S", "balanced_acc"] <= 0.10),
        "T4": bool(pool.loc["S", "balanced_acc"] >= pool.loc["L", "balanced_acc"] - 0.05),
        "T5": bool(pool.loc["S", "grad_balanced"] >= 0.60 and boot["grad S-A"]["diff"] > 0 and boot["grad S-A"]["lo"] > 0),
        "T6": bool(pool.loc["S", "calib_rmse_diff"] <= pool.loc["A", "calib_rmse_diff"] and
                   0.5 <= pool.loc["S", "effect_inflation"] <= 2.0),
        "T7": bool(pool.loc["S", "slope_corr"] >= 0.30),
        "T8": bool(pool.loc["S", "regret_critic"] < pool.loc["A", "regret_critic"] and ex("regret A-S")),
        "T9": bool(bell_ok and pool.loc["S", "level_rmse"] <= 1.10 * pool.loc["A", "level_rmse"]),
        "T10": bool(((sub["S"] - sub["A"]) >= 0).all() and int(((pb["S"] - pb["A"]) > 0).sum()) >= 8),
        "T11": bool(integrity),
    }
    res = {"decision": "GO" if all(checks.values()) else "NO-GO", "checks": checks, "bootstrap": boot,
           "checkpoint_t": tci, "train_patients_balanced_acc": train_bal, "n_critics": len(keys),
           "n_patients": int(sv["A"].pidx.nunique()), "n_material_pairs": int(mat.sum()),
           "guard_met": {v: int(sum(info[k][v]["guard_met"] for k in keys)) for v in "BS"},
           "updated": {v: int(sum(info[k][v]["selected_step"] > 0 for k in keys)) for v in "BS"},
           "elapsed_s": time.time() - t0, "gate": GATE}
    met.to_csv(out / "confirmation_metrics.csv", index=False, float_format="%.5g")
    flag.write_text(json.dumps(res, indent=2, default=str))
    return res


def train_all(train_rows, dev_rows, ev_rows, out: Path, t0: float, steps: int, deadline_s: float):
    obs = [f"o{k}" for k in range(27)]
    critics, ev, comp, info, hists, tb = {}, {}, {}, {}, [], {"S": [], "A": []}
    (out / "critics").mkdir(parents=True, exist_ok=True)
    for (arm, seed, run), df in train_rows.groupby(["arm", "seed", "run"], sort=True):
        key = (arm, int(seed))
        lr = load_learner(ROOT / run / "best.pt")
        assert len(obs) == lr.obs_dim == len(lr.layout.features)
        e = ev_rows[(ev_rows.arm == arm) & (ev_rows.seed == seed)]
        ev[key] = oc._Data(e, obs)
        critics[key] = {"A": (lr.critic1, lr.critic2)}
        if time.time() - t0 > deadline_s:
            info[key] = {"skipped": "training deadline"}
            continue
        anc = dx.anchor_data(lr, run)
        with torch.no_grad():
            bell_A = float(0.5 * (F.mse_loss(lr.critic1(anc["x_ho"])[:, 0], anc["y_ho"]) +
                                  F.mse_loss(lr.critic2(anc["x_ho"])[:, 0], anc["y_ho"])) / anc["var_y"])
        z = np.load(ROOT / run / "last_buffer.npz")
        ob = z["obs"][:int(z["size"])]
        mu, sd = ob.mean(0), ob.std(0) + 1e-6  # replay (training-distribution) statistics only
        tr = oc._Data(df, obs)
        dv = oc._Data(dev_rows[(dev_rows.arm == arm) & (dev_rows.seed == seed)], obs)
        info[key] = {}
        runs_ = {v: train_variant(lr, anc, tr, dv, v, steps, mu, sd) for v in "BS"}
        bell_ref = float(runs_["B"][2].holdout_bell.min())  # same architecture, Bellman only, out-of-sample
        for v in "BS":
            (q1, q2), snaps, h, inf = runs_[v]
            st_, met_, dcb, hb, sd_ = select(h, snaps, SET["guard"] * bell_ref)
            q1.load_state_dict(sd_[0])
            q2.load_state_dict(sd_[1])
            inf.update(selected_step=st_, guard_met=met_, dev_cb=dcb, holdout_bell=hb, holdout_bell_ref_B=bell_ref,
                       holdout_bell_ratio_vs_B=hb / bell_ref, holdout_bell_A_partly_insample=bell_A,
                       head_weight_norm=float(q1.head.lin.weight.norm()))
            critics[key][v] = (q1, q2)
            info[key][v] = inf
            hists.append(h.assign(arm=arm, seed=seed, variant=v))
            torch.save({"critic1": q1.state_dict(), "critic2": q2.state_dict(), "source": f"{run}/best.pt",
                        "info": inf}, out / "critics" / f"{arm}_seed{seed}_{v}.pt")
        # memorisation check input: S and A on S's own training patients
        st = pd.concat([oc.critic_outputs(*critics[key]["S"], tr).assign(variant="S"),
                        oc.critic_outputs(lr.critic1, lr.critic2, tr).assign(variant="A")])
        for v in ("S", "A"):
            p = cf._pair_frame(st[st.variant == v].drop(columns="variant"))
            tb[v].append(p[p.dG.abs() >= SET["material"]])
        # comparator L: trained on the same training patients, scored on this checkpoint's confirmation pairs
        pe = _pairs_obs(e)
        comp[key] = pe[["arm", "seed", "pidx", "state_kind", "dose_i", "dose_j"]].assign(
            score=logistic_comparator(_pairs_obs(df), pe))
        print(f"  {arm} seed {seed}: B step {info[key]['B']['selected_step']}, S step {info[key]['S']['selected_step']} "
              f"(guard {info[key]['S']['guard_met']}, bell x{info[key]['S']['holdout_bell_ratio_vs_B']:.3f} of B min; "
              f"|W_g| {info[key]['S']['head_weight_norm']:.3f}) [{time.time() - t0:.0f} s]", flush=True)
    pd.concat(hists).to_csv(out / "training_history.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"arm": k[0], "seed": k[1], **x} for k, d in info.items() for x in (d.values() if "B" in d else [d])]
                 ).to_csv(out / "training.csv", index=False, float_format="%.6g")
    train_bal = {v: cf._bal(pd.concat(tb[v]))["balanced_acc"] for v in tb}
    return critics, ev, comp, info, train_bal


def cmd_run(a) -> None:
    t0 = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runs = [(arm, f"{oc.POLICIES[arm]}/seed_{s}") for arm in oc.POLICIES for s in range(5)]
    if not (out / "structured_plan.json").exists():
        (out / "structured_plan.json").write_text(json.dumps({
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "before_new_cohorts_simulated": True,
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                       text=True).stdout.strip(),
            "design": "Q = Qbase(s, a_ref) + g(s,a) - g(s,a_ref); g = u(s) a + v(s) a^2, (u,v) linear in standardised obs",
            "cohorts": {"development": DEV, "confirmation": CONF, "training_cached": CACHED},
            "settings": SET, "budget": BUDGET, "gate": GATE,
            "checkpoint_sha256": {f"{r}/best.pt": cf._sha(ROOT / r / "best.pt") for _, r in runs},
            "cached_sha256": {k: cf._sha(ROOT / v) for k, v in CACHED.items()},
            "script_sha256": cf._sha(Path(__file__))}, indent=2))
    data = out / "new_cohort_rows.csv.gz"
    if data.exists():
        new = pd.read_csv(data)
        gmeta = json.loads((out / "generation_meta.json").read_text())
    else:
        print(f"[{time.time() - t0:.0f} s] simulating cohorts 7 (dev) and 8 (confirmation)", flush=True)
        new, st, gmeta = generate(t0, [(DEV, 0), (CONF, CONF_OFFSET)], BUDGET["gen_deadline_s"], BUDGET["workers"], runs)
        new.to_csv(data, index=False, float_format="%.9g")
        st.to_csv(out / "generation_status.csv", index=False)
        gmeta.update(elapsed_s=time.time() - t0, sha256=cf._sha(data), max_restore_err=float(new.restore_err.max()),
                     forced_dose_mismatch_max=float((new.first_dose - new.dose).abs().max()),
                     held_at_forced_visit=int(new.first_held.sum()))
        (out / "generation_meta.json").write_text(json.dumps(gmeta, indent=2, default=str))
    print(f"[{time.time() - t0:.0f} s] new cohorts: {gmeta['patients_kept']} | ok {gmeta['ok']} skipped "
          f"{gmeta['skipped']} errors {len(gmeta['errors'])}", flush=True)
    train_rows = assemble_training()
    dev_rows, ev_rows = new[new.cohort == DEV[0]], new[new.cohort == CONF[0]]
    critics, ev, comp, info, train_bal = train_all(train_rows, dev_rows, ev_rows, out, t0, SET["steps"],
                                                   BUDGET["train_deadline_s"])
    ok = bool(np.isfinite(new.G).all() and new.restore_err.max() < 1e-9 and not gmeta["errors"])
    print(f"[{time.time() - t0:.0f} s] evaluating the confirmation cohort once", flush=True)
    res = evaluate_once(out, ev, critics, comp, info, train_bal, ok, t0)
    res.update(total_elapsed_s=time.time() - t0, generation=gmeta,
               training_patients=int(train_rows.pidx.nunique()), dev_patients=int(dev_rows.pidx.nunique()))
    (out / "confirmation_result.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("decision", "checks", "updated", "guard_met", "n_patients",
                                          "total_elapsed_s")}, default=str))


def cmd_dryrun(a) -> None:
    """Mechanics only, on CACHED data (cohort 6 split into stand-in dev / stand-in confirmation; consumed
    already), 2 critics, 20 steps; plus a pool check on cohort-7 patient 900, outside every planned partition."""
    t0 = time.time()
    out = ROOT / a.out / "dryrun"
    out.mkdir(parents=True, exist_ok=True)
    runs = [("A1", f"{oc.POLICIES['A1']}/seed_0"), ("C1", f"{oc.POLICIES['C1']}/seed_0")]
    spec_fn = cohort_spec
    globals()["cohort_spec"] = lambda cohorts: ([(900, 7, "structured_dev", 900)], [])
    try:
        new, st, gmeta = generate(t0, [], 60, 2, runs)
    finally:
        globals()["cohort_spec"] = spec_fn
    print("pool:", gmeta["worker_env"], gmeta["ok"], "ok; restore", float(new.restore_err.max()))
    tr = assemble_training()
    tr = tr[tr.seed == 0]
    c6 = tr[tr.cohort == 6]
    dev_rows, ev_rows = c6[c6.pidx % 2 == 0], c6[c6.pidx % 2 == 1]
    tr = tr[tr.cohort != 6]
    critics, ev, comp, info, train_bal = train_all(tr, dev_rows, ev_rows, out, t0, 20, 1e9)
    if (out / "confirmation_result.json").exists():
        (out / "confirmation_result.json").unlink()
    res = evaluate_once(out, ev, critics, comp, info, train_bal, True, t0)
    print("dry run OK (stand-in; ignore values):", res["decision"], f"{time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "dryrun"])
    ap.add_argument("--out", default="results/v2rl/structured_critic")
    a = ap.parse_args()
    {"run": cmd_run, "dryrun": cmd_dryrun}[a.cmd](a)


if __name__ == "__main__":
    main()
