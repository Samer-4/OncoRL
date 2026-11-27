"""Phase 2.3: dose-effect identifiability (diagnostic; research only).

Counterfactual dataset. For each patient x ANC model and a random open-loop behaviour schedule (requests ~ U(40, 100),
10% holds), snapshots are taken at visits 1-5. At each snapshot four candidate doses d in {30, 50, 70, 90} mg/m2
replace the behaviour request, and the rest of the schedule is kept (fixed continuation; forced holds on the true
visit ANC). Recorded per candidate: total tumour control and DSN at day 189, and the immediate (next 21 days) severe
days and log-SLD change. Features at the snapshot:

* measured: the 27-feature observation the RL policies receive (``DosingEnv``, the episode's noise);
* privileged: the patient's parameters and true internal state (diagnostic only);
* dose-only: no state information.

Questions answered (``run``): (1) how large and how consistent are dose effects; (2) are they predictable from the
measured observation (training-cohort patients -> development patients, patient-disjoint); (3) how large is the
action-dependent part of the returns relative to between-state variation (what a TD critic must resolve); (4) how do
the trained RL critics' dose differences compare on the same development snapshots.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.evaluation.plan import historical_patient_set

from . import fastsim as F

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/identify")
CANDS = (30.0, 50.0, 70.0, 90.0)
PAIRS = ((90.0, 50.0), (70.0, 30.0), (50.0, 30.0), (70.0, 50.0), (90.0, 70.0))
SNAP_VISITS = (1, 2, 3, 4, 5)


def _priv(fp, S) -> list[float]:
    p = fp.p
    z = S[F.ANC0:F.ANC0 + 6]
    return ([math.log(p[F.P_CIRC0]), math.log(p[F.P_KTR0]), math.log(p[F.P_SLOPE0]), p[F.P_GAMMA],
             math.log(p[F.P_KCIRC]), p[F.P_HASDEX], p[F.P_HASIOV], math.log(p[F.P_LAM]), math.log(p[F.P_KKPD])] +
            [p[F.P_KGROW + j] * 1e4 for j in range(3)] + [p[F.P_KDRUG + j] * 1e5 for j in range(3)] +
            [math.log(max(v, 1e-6)) for v in z[:5]] + [z[5], S[F.T] / 24.0 / 189.0,
                                                        math.log(S[F.LD0:F.LD0 + 3].sum() /
                                                                 p[F.P_LD0:F.P_LD0 + 3].sum()),
                                                        S[F.KPD] / 100.0, S[F.SEVERE] * 0.25 / 10.0])


def _snapshots(task) -> list[dict]:
    """One patient x ANC model, ``n_plans`` behaviour schedules."""
    role, idx, noise, n_plans, seed = task
    from oncorl.v2rl.env import DosingEnv

    exp = load_experiment(BASE)
    if role == "train":
        key = train_keys(exp, 300 + idx // 4, 1, noise, replicate=0)[idx % 4]
    else:
        key = historical_patient_set("confirm", exp).keys(exp, noise)[idx]
    nz = key.noise(exp.noise.master_seed)
    fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
    s = exp.env
    env_c = (s.horizon_days, s.evaluation_day, s.cycle_days, s.hold_days, s.max_dose, s.min_administered_dose,
             s.anc_hold_threshold)
    rng = np.random.default_rng([seed, idx, 0 if noise == "clean" else 1])
    env = DosingEnv(exp.env, exp.reward)
    rows = []
    for pl in range(n_plans):
        plan = np.where(rng.random(F.MAX_VISITS) < 0.1, 0.0, rng.uniform(40, 100, F.MAX_VISITS))
        env.reset(key.draw, key.anc_set, nz)
        S = F.init_state(fp.p)
        done, k = False, 0
        while not done:
            obs = env.observation("base")
            vd = env.t
            meas_visit = env.course.draws[-1].value
            if k in SNAP_VISITS and meas_visit >= s.anc_hold_threshold:
                base = {"role": role, "idx": idx, "noise": noise, "plan": pl, "visit": k, "day": vd,
                        "patient_id": key.draw.patient_id, "anc_set": key.anc_set,
                        "obs": obs.tolist(), "priv": _priv(fp, S), "behaviour": float(plan[k])}
                for d in CANDS:
                    # immediate: next 21 days
                    S1 = S.copy()
                    F.administer(S1, fp.p, d)
                    sev0, y0 = S1[F.SEVERE], math.log(S1[F.LD0:F.LD0 + 3].sum())
                    F.advance_days(S1, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, vd + 21.0)
                    req = np.r_[d, plan[k + 1:], np.zeros(k + 1)][:F.MAX_VISITS]
                    tc, dsn = F.run_from_state(S, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, req, len(req),
                                               *env_c)
                    rows.append({**base, "dose": d, "tc": tc, "dsn": dsn,
                                 "imm_severe": (S1[F.SEVERE] - sev0) * 0.25,
                                 "imm_dlogsld": math.log(S1[F.LD0:F.LD0 + 3].sum()) - y0})
            _, _, done, info = env.step(float(plan[k]))
            # mirror the executed dose in the privileged state
            if info["dose"] > 0:
                F.administer(S, fp.p, info["dose"])
            end = s.evaluation_day if done else env.t
            F.advance_days(S, fp.p, fp.phi, fp.gam, fp.occ_ktr, fp.occ_slope, end)
            k += 1
    return rows


def build(role: str, n_pairs: int, noise: str, n_plans: int = 2, workers: int = 6) -> pd.DataFrame:
    tasks = [(role, i, noise, n_plans, 7) for i in range(n_pairs)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_snapshots, tasks, chunksize=2)
    return pd.DataFrame([r for rs in res for r in rs])


# ------------------------------------------------------------------------------------------------ analysis
def pair_table(df: pd.DataFrame) -> pd.DataFrame:
    key = ["role", "idx", "noise", "plan", "visit"]
    w = df.pivot_table(index=key, columns="dose", values=["tc", "dsn", "imm_severe", "imm_dlogsld"])
    meta = df.drop_duplicates(key).set_index(key)[["patient_id", "anc_set", "day", "obs", "priv", "behaviour"]]
    rows = []
    for hi, lo in PAIRS:
        t = pd.DataFrame({"d_hi": hi, "d_lo": lo, "dTC": w[("tc", hi)] - w[("tc", lo)],
                          "dDSN": w[("dsn", hi)] - w[("dsn", lo)],
                          "dImmSevere": w[("imm_severe", hi)] - w[("imm_severe", lo)],
                          "dImmLogSLD": w[("imm_dlogsld", hi)] - w[("imm_dlogsld", lo)],
                          "tc_lo": w[("tc", lo)], "dsn_lo": w[("dsn", lo)]})
        rows.append(t.join(meta).reset_index())
    return pd.concat(rows, ignore_index=True)


def variance_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Between-snapshot SD of the outcome level vs within-snapshot SD across the four candidates."""
    key = ["role", "idx", "noise", "plan", "visit"]
    out = []
    for (role, noise), g in df.groupby(["role", "noise"]):
        for y in ("tc", "dsn"):
            m = g.groupby(key)[y]
            out.append({"role": role, "noise": noise, "outcome": y, "between_sd": float(m.mean().std()),
                        "within_sd": float(np.sqrt(m.var(ddof=1).mean())),
                        "ratio_between_over_within": float(m.mean().std() / np.sqrt(m.var(ddof=1).mean()))})
    return pd.DataFrame(out)


def _X(t: pd.DataFrame, which: str) -> np.ndarray:
    dose = np.c_[t.d_lo / 100.0, t.d_hi / 100.0]
    if which == "dose_only":
        return np.c_[dose, t.visit / 8.0]
    feats = np.array(t.obs.tolist() if which == "measured" else t.priv.tolist(), float)
    return np.c_[feats, dose, t.visit / 8.0]


def _fit_mlp(X, y, seed=0, epochs=300, hidden=64, wd=1e-4):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    ym, ys = y.mean(), y.std() + 1e-12
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y - ym) / ys, dtype=torch.float32).unsqueeze(-1)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = torch.nn.functional.mse_loss(net(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

    def predict(Z):
        with torch.no_grad():
            return net(torch.tensor((Z - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy() * ys + ym
    return predict


def _metrics(y, p, material) -> dict:
    m = np.abs(y) >= material
    yy, pp = y[m], p[m]
    up = yy > 0
    acc = float(np.mean((pp > 0) == up)) if m.any() else np.nan
    tpr = float(np.mean(pp[up] > 0)) if up.any() else np.nan
    tnr = float(np.mean(pp[~up] <= 0)) if (~up).any() else np.nan
    bal = np.nanmean([tpr, tnr])
    r2 = 1.0 - float(np.mean((y - p) ** 2) / np.var(y)) if np.var(y) > 0 else np.nan
    return {"n_material": int(m.sum()), "share_up": float(up.mean()) if m.any() else np.nan, "sign_acc": acc,
            "balanced_acc": float(bal), "r2": r2,
            "pearson": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan}


def predictability(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    out = []
    for target, material in (("dTC", 0.005), ("dDSN", 0.25), ("dImmSevere", 0.25)):
        for which in ("dose_only", "measured", "privileged"):
            f = _fit_mlp(_X(train, which), train[target].to_numpy())
            p = f(_X(test, which))
            out.append({"target": target, "features": which, **_metrics(test[target].to_numpy(), p, material)})
        out.append({"target": target, "features": "always 'higher dose increases it'",
                    **_metrics(test[target].to_numpy(), np.ones(len(test)), material)})
    return pd.DataFrame(out)


def critic_comparison(test: pd.DataFrame) -> pd.DataFrame:
    """Trained RL critics' Q(o, d_hi) - Q(o, d_lo) on the development snapshots vs the true differences."""
    import oncorl.v2rl.contrib.screening  # noqa: F401
    from oncorl.v2rl.contrib.screening.evaluate import load_learner

    arms = {"LXn": ("anc_first", "results/studies/lexmarl_k10/runs/lex_noise_k10", ("qt1", "qx1")),
            "SAC": ("screening", "results/studies/sac_full_scale/runs/s1_lex_sac_stage3", ("qt1", "qc1")),
            "MASAC": ("screening", "results/studies/sac_full_scale/runs/s3_lex_masac_stage3", ("qt1", "qc1"))}
    import json

    o = torch.tensor(np.array(test.obs.tolist(), np.float32))
    a_hi = torch.tensor((2 * test.d_hi.to_numpy() / 100.0 - 1)[:, None], dtype=torch.float32)
    a_lo = torch.tensor((2 * test.d_lo.to_numpy() / 100.0 - 1)[:, None], dtype=torch.float32)
    out = []
    for lab, (kind, runs, (qt, qc)) in arms.items():
        for s in range(5):
            rd = f"{runs}/seed_{s}"
            ck = f"ep_{json.loads(open(rd + '/selection_choice.json').read())['pls_episode']:04d}"
            lr = load_learner(kind, rd, ck)
            with torch.no_grad():
                qt_f, qc_f = getattr(lr, qt), getattr(lr, qc)
                dqt = (qt_f(torch.cat([o, a_hi], -1)) - qt_f(torch.cat([o, a_lo], -1))).squeeze(-1)
                dqc = (qc_f(torch.cat([o, a_hi], -1)) - qc_f(torch.cat([o, a_lo], -1))).squeeze(-1)
            out.append({"critic": f"{lab} tumour critic", "seed": s,
                        **_metrics(test.dTC.to_numpy(), dqt.numpy(), 0.005)})
            out.append({"critic": f"{lab} toxicity critic (x7 days)", "seed": s,
                        **_metrics(test.dDSN.to_numpy(), 7.0 * dqc.numpy(), 0.25)})
    return pd.DataFrame(out)


def run(out: Path = OUT, n_train=400, n_test=100, workers=6) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for noise in ("medium", "clean"):
        tr = build("train", n_train, noise, workers=workers)
        te = build("dev", n_test, noise, workers=workers)
        df = pd.concat([tr, te], ignore_index=True)
        df.drop(columns=["obs", "priv"]).to_csv(out / f"candidates_{noise}.csv", index=False)
        pt = pair_table(df)
        ptr, pte = pt[pt.role == "train"], pt[pt.role == "dev"]
        res[f"effects_{noise}"] = pte.groupby(["d_hi", "d_lo"]).agg(
            dTC_mean=("dTC", "mean"), dTC_sd=("dTC", "std"),
            share_dTC_pos=("dTC", lambda x: float((x > 0).mean())),
            share_dTC_material=("dTC", lambda x: float((x.abs() >= 0.005).mean())), dDSN_mean=("dDSN", "mean"),
            share_dDSN_pos=("dDSN", lambda x: float((x > 0).mean())), dImmSevere_mean=("dImmSevere", "mean"),
            dImmLogSLD_mean=("dImmLogSLD", "mean")).reset_index()
        res[f"variance_{noise}"] = variance_decomposition(df)
        res[f"predictability_{noise}"] = predictability(ptr, pte)
        res[f"critics_{noise}"] = critic_comparison(pte)
    for k, v in res.items():
        v.to_csv(out / f"{k}.csv", index=False)
    return res


def critic_dose_shape(out: Path = OUT) -> pd.DataFrame:
    """Shape of each trained tumour critic's dose response at the arm's own visited states (validation 100-199, every
    third pair, medium noise, primary checkpoints): argmax over a 21-point dose grid, share of states with
    Q_T(100) > Q_T(50) and share of increasing grid steps. Under M1 the true tumour value increases with dose."""
    import json

    import oncorl.v2rl.contrib.screening  # noqa: F401
    from oncorl.v2rl.contrib.screening.evaluate import build_policy, load_learner
    from oncorl.v2rl.env import DosingEnv

    exp = load_experiment(BASE)
    ep_f = pd.read_csv("results/v2rl/structured_critic/online/eval/episodes.csv")
    f = ep_f[(ep_f.group == "fixed_100") & (ep_f.source == "report") & (ep_f.noise == "medium")]
    grp = {(r.patient_id, r.anc_set): ("tolerant" if r.dsn_days == 0 else "sensitive" if r.dsn_days > 15
                                       else "intermediate") for r in f.itertuples()}
    keys = historical_patient_set("report", exp).keys(exp, "medium")[::3]
    grid = np.linspace(-1, 1, 21)
    arms = {"LXn": ("anc_first", "results/studies/lexmarl_k10/runs/lex_noise_k10", "qt1"),
            "SAC": ("screening", "results/studies/sac_full_scale/runs/s1_lex_sac_stage3", "qt1"),
            "MASAC": ("screening", "results/studies/sac_full_scale/runs/s3_lex_masac_stage3", "qt1")}
    rows = []
    for lab, (kind, runs, qt) in arms.items():
        for s in range(5):
            rd = f"{runs}/seed_{s}"
            ck = f"ep_{json.load(open(rd + '/selection_choice.json'))['pls_episode']:04d}"
            lr = load_learner(kind, rd, ck)
            pol = build_policy({"kind": kind, "run": rd, "ckpt": ck, "name": lab, "group": lab})
            pol.record = False
            env = DosingEnv(exp.env, exp.reward)
            obs_l, G, R = [], [], []
            for k in keys:
                env.reset(k.draw, k.anc_set, k.noise(exp.noise.master_seed))
                done = False
                while not done:
                    obs_l.append(env.observation("base"))
                    G.append(grp[(k.draw.patient_id, k.anc_set)])
                    d, c, _ = pol.act(env)
                    _, _, done, info = env.step(d, c)
                    R.append(info["request"])
            o = torch.tensor(np.array(obs_l))
            with torch.no_grad():
                q = np.stack([getattr(lr, qt)(torch.cat([o, torch.full((len(o), 1), float(a))], -1)).squeeze(-1).numpy()
                              for a in grid], 1)
            argq = 50 * (1 + grid[q.argmax(1)])
            mono = (np.diff(q, axis=1) >= -1e-6).mean(1)
            slope = q[:, -1] - q[:, 10]
            for g in ("tolerant", "intermediate", "sensitive"):
                m = np.array(G) == g
                rows.append({"arm": lab, "seed": s, "group": g, "states": int(m.sum()),
                             "mean_request": float(np.mean(np.array(R)[m])), "argmaxQT_dose": float(argq[m].mean()),
                             "share_argmax_at_100": float((argq[m] >= 99).mean()),
                             "share_QT100_gt_QT50": float((slope[m] > 0).mean()),
                             "share_monotone_steps": float(mono[m].mean())})
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "critic_dose_shape.csv", index=False)
    return df
