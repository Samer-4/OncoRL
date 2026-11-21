"""OncoRL v2 reward-design study: reference schedules on the TRAINING and VALIDATION cohorts only.

    python scripts/pmx_reward_study.py               # simulate (if raw files are missing) and analyse
    python scripts/pmx_reward_study.py --resimulate  # force re-simulation

Research only. Nothing here is a policy recommendation, and the synthetic patients are not a validated population.

The script uses the committed simulator API (``TreatmentCycleInterface``, ``PharmacometricSimulator``) without
modifying it. There are no agents, no learning and no reward inside the environment. Candidate rewards are
evaluated *offline* from the simulated trajectories.

The held-out TEST cohort is never built or simulated here (asserted at run time), so reward selection cannot use it.

Outputs (``results/pmx_v2/reward_study/``):
    raw/episodes.csv.gz   one row per (cohort, patient, ANC configuration, schedule)
    raw/visits.csv.gz     one row per decision visit (per-step reward-component diagnostics)
    *.csv, reward_study_results.md   summary tables quoted in docs/reward_design_study.md
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from oncorl.pmx import CycleConfig, SimulatorConfig, TreatmentCycleInterface
from oncorl.pmx import population as pop
from oncorl.pmx.parameters import DEFAULT_LESIONS, KRISHNAN_2021, per_hour

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pmx_v2" / "reward_study"
RAW = OUT / "raw"
SETS = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
OZAWA_CIRC0 = 5.0
COHORTS = {"train": 1000, "validation": 200}  # the test cohort is deliberately absent
HORIZON_D = 168.0  # 8 x 21-day cycles (existing CycleConfig default)
FOLLOW_UP_D = 21.0  # untreated follow-up after the horizon; ends at the week-27 AVADO scan (day 189)
DT_D = 0.25  # 6-hour simulator interval in days
G4 = 0.5  # CTCAE grade-4 neutrophil threshold, 1e9/L
G3 = 1.0  # CTCAE grade >=3 threshold, 1e9/L
LEVELS = (100.0, 75.0, 55.0)
HOLD = len(LEVELS)


# ============================================================================================== policies
# Policies see only what the agent would observe: the ANC signal (every 6 h, noise free) through the per-interval
# trajectory, their own dosing history, and the visit clock. None of them use latent patient parameters.
@dataclass
class CourseMemory:
    anc_since_dose: list[float]
    doses_given: int = 0
    level: int = 0
    stopped: bool = False

    def nadir(self) -> float:
        return min(self.anc_since_dose) if self.anc_since_dose else math.inf

    def longest_run_below(self, thr: float) -> float:
        best = run = 0
        for a in self.anc_since_dose:
            run = run + 1 if a < thr else 0
            best = max(best, run)
        return best * DT_D


class Policy:
    name = "base"
    description = ""
    status = ""  # PUBLISHED-derived / PROPOSED / REFERENCE

    def start_level(self) -> int:
        return 0

    def act(self, m: CourseMemory) -> int:
        raise NotImplementedError

    def _adapt_on_new_dose(self, m: CourseMemory) -> None:
        """Called before a dose request when at least one course has been completed."""


class NoTreatment(Policy):
    name, status = "no_treatment", "REFERENCE"
    description = "hold at every visit (7-day visits)"

    def act(self, m):
        return HOLD


class Fixed(Policy):
    status = "REFERENCE"

    def __init__(self, level: int, max_doses: int | None = None):
        self.level, self.max_doses = level, max_doses
        dose = int(LEVELS[level])
        self.name = f"fixed_{dose}" + (f"_x{max_doses}" if max_doses else "")
        self.description = f"request {dose} mg/m2 at every visit" + (
            f", stop after {max_doses} doses" if max_doses else "") + "; label hold rule enforced by the environment"

    def act(self, m):
        if self.max_doses is not None and m.doses_given >= self.max_doses:
            return HOLD
        return self.level


class LabelReduction(Policy):
    name, status = "label_reduction", "PUBLISHED-derived (partial)"
    description = ("start 100; if the previous course had ANC <0.5 for >7 consecutive days, reduce 100->75->55; "
                   "a further trigger at 55 discontinues "
                   "(febrile neutropenia, skin and neuropathy triggers not modelled)")

    def act(self, m):
        if m.stopped:
            return HOLD
        if m.doses_given > 0 and m.anc_since_dose and not getattr(m, "_evaluated", False):
            if m.longest_run_below(G4) > 7.0:
                if m.level == len(LEVELS) - 1:
                    m.stopped = True
                    return HOLD
                m.level += 1
            m._evaluated = True
        return m.level


class NadirGuided(Policy):
    name, status = "nadir_guided", "PROPOSED"
    description = "start 100; reduce one level after any course with nadir <0.5 (floor 55, no re-escalation)"

    def act(self, m):
        if m.doses_given > 0 and not getattr(m, "_evaluated", False):
            if m.nadir() < G4:
                m.level = min(m.level + 1, len(LEVELS) - 1)
            m._evaluated = True
        return m.level


class NadirTitrate(Policy):
    name, status = "nadir_titrate", "PROPOSED"
    description = ("start 75; after each course: nadir <0.5 -> down one level (floor 55), "
                   "nadir >=1.0 -> up one (cap 100)")

    def start_level(self):
        return 1

    def act(self, m):
        if m.doses_given > 0 and not getattr(m, "_evaluated", False):
            nd = m.nadir()
            if nd < G4:
                m.level = min(m.level + 1, len(LEVELS) - 1)
            elif nd >= G3:
                m.level = max(m.level - 1, 0)
            m._evaluated = True
        return m.level


POLICIES: list[Policy] = [
    NoTreatment(), Fixed(0), Fixed(1), Fixed(2), Fixed(0, max_doses=4), LabelReduction(), NadirGuided(), NadirTitrate(),
]


# ============================================================================================== simulation
def _recist_pd(obs: list[float]) -> int:
    """Index of the first scan meeting the RECIST 1.1 target-lesion PD rule (>=20% and >=5 mm above the smallest
    previous sum, baseline included), or -1. Non-target and new lesions are not simulated."""
    for k in range(1, len(obs)):
        ref = min(obs[:k])
        if obs[k] >= 1.2 * ref and obs[k] - ref >= 5.0:
            return k
    return -1


def run_episode(draw: pop.PatientDraw, key: str, policy: Policy) -> tuple[dict, list[dict]]:
    p = pop.individualize(draw, key, circ0_scenario=OZAWA_CIRC0)
    it = TreatmentCycleInterface(
        SimulatorConfig(anc_set=key, scan_noise=True), CycleConfig(horizon_days=HORIZON_D), patient=p
    )
    it.reset()
    anc0, sld0 = it.sim.anc, it.sim.sld_true
    mem = CourseMemory(anc_since_dose=[], level=policy.start_level())
    anc_t, t_t = [], []
    visits, done, k = [], False, 0
    first_dose_day = None
    forced = requested_holds = 0
    while not done:
        day = it.sim.time_days
        sld_before = it.sim.sld_true
        anc_before = it.sim.anc
        n_scans_before = len(it.sim.scans)
        a = policy.act(mem)
        _, info, done = it.step(a)
        traj = info["trajectory"]
        anc_seg = [r["anc"] for r in traj]
        if not info["held"]:
            mem.doses_given += 1
            mem.anc_since_dose = []
            mem._evaluated = False
            first_dose_day = day if first_dose_day is None else first_dose_day
        elif info["hold_reason"] == "anc_below_threshold":
            forced += 1
        else:
            requested_holds += 1
        mem.anc_since_dose.extend(anc_seg)
        anc_t.extend(anc_seg)
        t_t.extend(r["time_h"] / 24.0 for r in traj)
        new_scans = it.sim.scans[n_scans_before:]
        visits.append({
            "visit": k, "day": day, "dt_days": len(traj) * DT_D, "requested": a, "dose": info["dose_given_mg_m2"],
            "forced_hold": info["hold_reason"] == "anc_below_threshold",
            "anc_visit": anc_before, "anc_next": it.sim.anc,
            "dy_true": math.log(it.sim.sld_true / sld_before),
            "sld_ratio_next": it.sim.sld_true / sld0,
            "days_below_g4": DT_D * sum(x < G4 for x in anc_seg),
            "days_below_g3": DT_D * sum(x < G3 for x in anc_seg),
            "new_scan": len(new_scans) > 0,
            "dy_obs_scan": (math.log(new_scans[-1].sld_observed_mm / it.sim.scans[n_scans_before - 1].sld_observed_mm)
                            if new_scans else 0.0),
        })
        k += 1
    sld_h = it.sim.sld_true
    cum_dose = it.sim.signals()["cumulative_dose"]
    cum_auc = it.sim.signals()["cumulative_auc"]
    # untreated follow-up (no decisions): exposes toxicity and regrowth truncated by the horizon
    fu_anc, fu_t = [], []
    for _ in range(round(FOLLOW_UP_D / DT_D)):
        r = it.sim.advance()
        fu_anc.append(r.anc)
        fu_t.append(r.time_h / 24.0)
    sld_fu = it.sim.sld_true
    anc_all = np.array(anc_t + fu_anc)
    t_all = np.array(t_t + fu_t)
    in_h = t_all <= HORIZON_D + 1e-9
    runs, run = [], 0
    for x in anc_all:
        run = run + 1 if x < G4 else 0
        runs.append(run)
    scans = it.sim.scans
    obs = [s.sld_observed_mm for s in scans]
    tru = [s.sld_true_mm for s in scans]
    scan_days = [round(s.time_h / 24.0) for s in scans]
    assert scan_days[:4] == [0, 63, 126, 189], scan_days
    pct_obs = [100 * (v / obs[0] - 1) for v in obs[1:4]]
    pct_tru = [100 * (v / tru[0] - 1) for v in tru[1:4]]
    if first_dose_day is not None:
        c1 = anc_all[(t_all > first_dose_day) & (t_all <= first_dose_day + 21 + 1e-9)]
        c1_nadir = float(c1.min())
    else:
        c1_nadir = float("nan")
    pd_obs = _recist_pd(obs[:4])
    ep = {
        "cohort": draw.cohort, "patient_id": draw.patient_id, "config": key, "schedule": policy.name,
        "n_visits": len(visits), "n_doses": mem.doses_given, "forced_holds": forced, "requested_holds": requested_holds,
        "cum_dose": cum_dose, "cum_auc": cum_auc, "anc0": anc0, "sld0_true": sld0, "sld0_obs": obs[0],
        "y_h": math.log(sld_h / sld0), "y_fu": math.log(sld_fu / sld0),
        "pct_obs_63": pct_obs[0], "pct_obs_126": pct_obs[1], "pct_obs_189": pct_obs[2],
        "pct_true_63": pct_tru[0], "pct_true_126": pct_tru[1], "pct_true_189": pct_tru[2],
        "pr_obs_any": min(pct_obs) <= -30.0,
        "pr_obs_confirmed": any(pct_obs[j] <= -30.0 and pct_obs[j + 1] <= -30.0 for j in range(2)),
        "pr_true_any": min(pct_tru) <= -30.0,
        "pd_obs_scan_day": scan_days[pd_obs] if pd_obs > 0 else -1,
        "c1_nadir": c1_nadir, "nadir_h": float(anc_all[in_h].min()), "nadir_fu": float(np.min(fu_anc)),
        "dsn_g4_h": DT_D * float((anc_all[in_h] < G4).sum()), "dsn_g4_fu": DT_D * float((np.array(fu_anc) < G4).sum()),
        "days_g3_h": DT_D * float((anc_all[in_h] < G3).sum()),
        "days_g3_fu": DT_D * float((np.array(fu_anc) < G3).sum()),
        "longest_g4_run": DT_D * max(runs), "max_anc_ratio": float(anc_all.max() / anc0),
        "min_anc_at_visit": min(v["anc_visit"] for v in visits),
        "ahn_style_return": sum(v["anc_next"] / anc0 - v["sld_ratio_next"] - v["dose"] / 100.0 for v in visits),
    }
    for v in visits:
        v.update(cohort=draw.cohort, patient_id=draw.patient_id, config=key, schedule=policy.name)
    return ep, visits


def _worker(draw: pop.PatientDraw):
    eps, vis = [], []
    for key in SETS:
        for pol in POLICIES:
            e, v = run_episode(draw, key, pol)
            eps.append(e)
            vis.extend(v)
    return eps, vis


def simulate(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    draws = []
    for name, n in COHORTS.items():
        c = pop.build_cohort(name, n, master_seed=pop.DEFAULT_MASTER_SEED)
        if c.excluded:
            print(f"{name}: {len(c.excluded)} excluded draws (recorded, not resampled)")
        draws.extend(c.draws)
    assert not any(d.cohort == "test" for d in draws), "test cohort must never enter the reward study"
    t0 = time.time()
    eps, vis = [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (e, v) in enumerate(pool.imap(_worker, draws, chunksize=4)):
            eps.extend(e)
            vis.extend(v)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(draws)} patients, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(eps).to_csv(RAW / "episodes.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(vis).to_csv(RAW / "visits.csv.gz", index=False, float_format="%.6g")
    print(f"simulated {len(eps)} episodes in {time.time() - t0:.0f}s")


# ============================================================================================== analysis
def q(x, p):
    return float(np.nanpercentile(np.asarray(x, dtype=float), p))


def med_ci(x) -> str:
    return f"{np.nanmedian(x):.3g} [{q(x, 5):.3g}, {q(x, 95):.3g}]"


def md_table(df: pd.DataFrame, fmt: str = ".3g") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(format(v, fmt))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def boot_ci(x, n=2000, seed=0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def schedule_summary(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cohort, key, sch), g in ep.groupby(["cohort", "config", "schedule"], sort=False):
        rows.append({
            "cohort": cohort, "config": key, "schedule": sch, "n": len(g),
            "cum dose mg/m2 (mean)": g["cum_dose"].mean(),
            "SLD change d168 % (median)": 100 * np.expm1(g["y_h"].median()),
            "SLD change d189 % (median)": 100 * np.expm1(g["y_fu"].median()),
            "mean log ratio d189": g["y_fu"].mean(),
            "% >=30% decrease (obs, any scan)": 100 * g["pr_obs_any"].mean(),
            "% confirmed (2 scans)": 100 * g["pr_obs_confirmed"].mean(),
            "% RECIST-PD by d189": 100 * (g["pd_obs_scan_day"] > 0).mean(),
            "cycle-1 nadir (median)": g["c1_nadir"].median(),
            "% any ANC<0.5": 100 * (g["nadir_h"] < G4).mean(),
            "DSN<0.5 days 0-168 (mean)": g["dsn_g4_h"].mean(),
            "DSN<0.5 days 168-189 (mean)": g["dsn_g4_fu"].mean(),
            "days<1.0 0-168 (mean)": g["days_g3_h"].mean(),
            "% run<0.5 >7d": 100 * (g["longest_g4_run"] > 7.0).mean(),
            "forced holds / pt": g["forced_holds"].mean(),
        })
    return pd.DataFrame(rows)


def pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated schedules per configuration (train): maximise -mean log ratio, minimise mean DSN and dose."""
    rows = []
    for key, g in df.groupby("config", sort=False):
        pts = g[["schedule", "mean log ratio d189", "DSN<0.5 days 0-168 (mean)", "cum dose mg/m2 (mean)"]].to_numpy()
        for i, (s, y, d, u) in enumerate(pts):
            dom = any((y2 <= y and d2 <= d and u2 <= u) and (y2 < y or d2 < d or u2 < u)
                      for j, (_, y2, d2, u2) in enumerate(pts) if j != i)
            rows.append({"config": key, "schedule": s, "non-dominated (tumour, DSN, dose)": not dom})
    return pd.DataFrame(rows)


def paired_marginals(ep: pd.DataFrame) -> pd.DataFrame:
    """Per-patient paired differences between adjacent fixed dose levels (train)."""
    rows = []
    tr = ep[ep.cohort == "train"]
    for key, g in tr.groupby("config", sort=False):
        piv = {c: g.pivot(index="patient_id", columns="schedule", values=c)
               for c in ("y_fu", "dsn_g4_h", "cum_dose", "longest_g4_run", "c1_nadir")}
        for hi, lo in (("fixed_100", "fixed_75"), ("fixed_75", "fixed_55"), ("fixed_100", "fixed_100_x4"),
                       ("fixed_55", "no_treatment")):
            dy = piv["y_fu"][lo] - piv["y_fu"][hi]  # >0: higher-dose schedule shrinks more
            dd = piv["dsn_g4_h"][hi] - piv["dsn_g4_h"][lo]
            du = piv["cum_dose"][hi] - piv["cum_dose"][lo]
            ci = boot_ci(dy)
            rows.append({
                "config": key, "comparison": f"{hi} vs {lo}",
                "extra dose mg/m2 (mean)": du.mean(),
                "extra log-kill d189 (mean)": dy.mean(), "95% CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                "extra DSN days (mean)": dd.mean(),
                "% pts with extra DSN > 0": 100 * (dd > 0).mean(),
                "Spearman(extra kill, extra DSN)": stats.spearmanr(dy, dd).statistic if dd.std() > 0 else float("nan"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- rewards
def r1_return(g: pd.DataFrame, w_n: float, w_u: float) -> pd.Series:
    """R1 (weighted): -y_fu - w_N * DSN_total / 7 d - w_u * cum_dose / 100 mg/m2 (dimensionless)."""
    return -g["y_fu"] - w_n * (g["dsn_g4_h"] + g["dsn_g4_fu"]) / 7.0 - w_u * g["cum_dose"] / 100.0


def r1_grid(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in SETS:
        for w_n in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0):
            for w_u in (0.0, 0.01, 0.03, 0.1, 0.3):
                best = {}
                for cohort in COHORTS:
                    g = ep[(ep.cohort == cohort) & (ep.config == key)].copy()
                    g["R"] = r1_return(g, w_n, w_u)
                    m = g.groupby("schedule")["R"].mean().sort_values(ascending=False)
                    best[cohort] = (m.index[0], m.iloc[0] - m.iloc[1])
                rows.append({"config": key, "w_N": w_n, "w_u": w_u, "best (train)": best["train"][0],
                             "margin to 2nd (train)": best["train"][1], "best (validation)": best["validation"][0],
                             "same": best["train"][0] == best["validation"][0]})
    return pd.DataFrame(rows)


def withhold_thresholds(ep: pd.DataFrame) -> pd.DataFrame:
    """w_u (with w_N = 0) above which no treatment beats each schedule on mean R1 (train)."""
    rows = []
    tr = ep[ep.cohort == "train"]
    for key, g in tr.groupby("config", sort=False):
        none = g[g.schedule == "no_treatment"]["y_fu"].mean()
        for s, h in g.groupby("schedule"):
            if s == "no_treatment":
                continue
            gain = none - h["y_fu"].mean()
            rows.append({"config": key, "schedule": s, "mean log-kill vs none": gain,
                         "mean dose/100": h["cum_dose"].mean() / 100,
                         "w_u* (withhold above)": gain / (h["cum_dose"].mean() / 100)})
    return pd.DataFrame(rows)


def team_reward_table(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tr = ep[ep.cohort == "train"]
    for (key, s), g in tr.groupby(["config", "schedule"], sort=False):
        bonus = g["pr_obs_confirmed"] & (g["longest_g4_run"] <= 7.0)
        rows.append({"config": key, "schedule": s, "oncology return -y (mean)": -g["y_fu"].mean(),
                     "toxicity return -DSN/7 (mean)": -(g["dsn_g4_h"] + g["dsn_g4_fu"]).mean() / 7,
                     "team bonus rate %": 100 * bonus.mean()})
    return pd.DataFrame(rows)


def constrained_table(ep: pd.DataFrame) -> pd.DataFrame:
    """R3: best schedule by mean -y subject to E[DSN] <= kappa, and to P(run<0.5 > 7 d) <= delta (train), with the
    validation check; plus a per-patient ORACLE that picks the highest constant level satisfying the per-patient
    constraint using latent knowledge (an upper reference, not an implementable policy)."""
    rows = []
    for key in SETS:
        res = {}
        for cohort in COHORTS:
            g = ep[(ep.cohort == cohort) & (ep.config == key)]
            res[cohort] = g.groupby("schedule").agg(
                y=("y_fu", "mean"), dsn=("dsn_g4_h", "mean"), dsn_fu=("dsn_g4_fu", "mean"),
                p7=("longest_g4_run", lambda x: (x > 7.0).mean()), dose=("cum_dose", "mean"))
        ref = res["train"].loc["fixed_100"]
        for label, kappa_col, kappa in (
            ("E[DSN 0-189] <= 1.0 d", "dsn_tot", 1.0),
            ("E[DSN 0-189] <= 0.5 x fixed_100", "dsn_tot", 0.5 * (ref.dsn + ref.dsn_fu)),
            ("P(run<0.5 >7 d) <= 5%", "p7", 0.05),
            ("P(run<0.5 >7 d) <= 1%", "p7", 0.01),
        ):
            out = {"config": key, "constraint": label, "kappa": kappa}
            for cohort in COHORTS:
                r = res[cohort].copy()
                r["dsn_tot"] = r.dsn + r.dsn_fu
                feas = r[r[kappa_col] <= kappa + 1e-12]
                best = feas["y"].idxmin()
                out[f"best ({cohort})"] = best
                out[f"mean log ratio ({cohort})"] = feas.loc[best, "y"]
            out["fixed_100 meets it (train)"] = bool(
                (ref.dsn + ref.dsn_fu if kappa_col == "dsn_tot" else ref.p7) <= kappa + 1e-12)
            rows.append(out)
        # per-patient oracle: highest constant level with no run <0.5 longer than 7 days
        g = ep[(ep.cohort == "train") & (ep.config == key)]
        piv_y = g.pivot(index="patient_id", columns="schedule", values="y_fu")
        piv_r = g.pivot(index="patient_id", columns="schedule", values="longest_g4_run")
        choice = pd.Series("no_treatment", index=piv_y.index)
        for s in ("fixed_55", "fixed_75", "fixed_100"):
            choice[piv_r[s] <= 7.0] = s
        oracle_y = np.array([piv_y.loc[i, c] for i, c in choice.items()])
        rows.append({"config": key, "constraint": "ORACLE per patient: run<0.5 <= 7 d", "kappa": 7.0,
                     "best (train)": "per-patient constant level", "mean log ratio (train)": float(oracle_y.mean()),
                     "best (validation)": "-", "mean log ratio (validation)": float("nan"),
                     "fixed_100 meets it (train)": bool((piv_r["fixed_100"] <= 7.0).all())})
        for s in ("label_reduction", "nadir_guided"):
            rows.append({"config": key, "constraint": f"  for comparison: {s}", "kappa": float("nan"),
                         "best (train)": s, "mean log ratio (train)": float(piv_y[s].mean()),
                         "best (validation)": "-", "mean log ratio (validation)": float("nan"),
                         "fixed_100 meets it (train)": ""})
    return pd.DataFrame(rows)


def consistency_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of episode returns with terminal outcomes (train, all configs and schedules pooled)."""
    tr = ep[ep.cohort == "train"].copy()
    dsn = tr["dsn_g4_h"] + tr["dsn_g4_fu"]
    candidates = {
        "R0 Ahn-transfer sum_v[ANC/ANC0 - SLD/SLD0 - d/100]": tr["ahn_style_return"],
        "R1 w_N=0.3, w_u=0": r1_return(tr, 0.3, 0.0),
        "R1 w_N=0.3, w_u=0.1": r1_return(tr, 0.3, 0.1),
        "R2 oncology agent (-y)": -tr["y_fu"],
        "R2 toxicity agent (-DSN/7)": -dsn / 7,
        "R3 objective (-y), constraint DSN separate": -tr["y_fu"],
    }
    rows = []
    for name, r in candidates.items():
        rows.append({"return": name,
                     "rho vs -log SLD ratio d189": stats.spearmanr(r, -tr["y_fu"]).statistic,
                     "rho vs confirmed >=30% decrease": stats.spearmanr(r, tr["pr_obs_confirmed"]).statistic,
                     "rho vs -DSN": stats.spearmanr(r, -dsn).statistic,
                     "rho vs number of visits": stats.spearmanr(r, tr["n_visits"]).statistic})
    return pd.DataFrame(rows)


def sparsity_table(vis: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    tr = vis[vis.cohort == "train"]
    rows = []
    for s, g in tr.groupby("schedule", sort=False):
        e = ep[(ep.cohort == "train") & (ep.schedule == s)]
        rows.append({
            "schedule": s, "visits/episode": g.groupby(["patient_id", "config"]).size().mean(),
            "% visits with a new scan (observed-T reward nonzero)": 100 * g["new_scan"].mean(),
            "% visits with ANC<0.5 in interval (DSN cost nonzero)": 100 * (g["days_below_g4"] > 0).mean(),
            "SD per-visit true dlogSLD": g["dy_true"].std(),
            "SD per-visit DSN/7": (g["days_below_g4"] / 7).std(),
            "% episodes with team bonus": 100 * (e["pr_obs_confirmed"] & (e["longest_g4_run"] <= 7)).mean(),
        })
    return pd.DataFrame(rows)


def hacking_table(ep: pd.DataFrame) -> pd.DataFrame:
    tr = ep[ep.cohort == "train"]
    rows = []
    for (key, s), g in tr.groupby(["config", "schedule"], sort=False):
        if s not in ("fixed_100", "fixed_100_x4", "no_treatment", "nadir_guided"):
            continue
        rows.append({
            "config": key, "schedule": s,
            "max ANC/ANC0 (median)": g["max_anc_ratio"].median(),
            "% episodes ANC rebound >1.5x baseline": 100 * (g["max_anc_ratio"] > 1.5).mean(),
            "% of DSN occurring after day 168":
                100 * g["dsn_g4_fu"].sum() / max((g["dsn_g4_h"] + g["dsn_g4_fu"]).sum(), 1e-12),
            "mean regrowth d168->d189 (log)": (g["y_fu"] - g["y_h"]).mean(),
            "mean R0 (Ahn-transfer)": g["ahn_style_return"].mean(),
            "visits": g["n_visits"].mean(),
        })
    return pd.DataFrame(rows)


def resistance_weights() -> pd.DataFrame:
    """Closed-form per-dose log-kill (typical patient, Krishnan 2021) for q21d dosing, evaluated at day 189.

    log LD_j(H) = log LD0_j + kGROW_j H - kDRUG_j * BSA * sum_i d_i * exp(-lambda (t_i - t_1))
                  * (1 - exp(-(kKPD + lambda)(H - t_i))) / (kKPD + lambda)
    """
    lam = per_hour(KRISHNAN_2021.lam) * 24
    kk = per_hour(KRISHNAN_2021.kkpd) * 24
    H = HORIZON_D + FOLLOW_UP_D
    rows = []
    for i in range(8):
        t = 21.0 * i
        w = math.exp(-lam * t) * (1 - math.exp(-(kk + lam) * (H - t))) / (kk + lam)  # days
        row = {"dose #": i + 1, "day": t, "relative weight": math.exp(-lam * t)}
        for org in DEFAULT_LESIONS:
            o = KRISHNAN_2021.organs[org]
            kd = o.kdrug.value / 7.0  # 1/(mg*day)
            row[f"log-kill per 100 mg/m2 ({org})"] = kd * 100 * 1.64 * w
            row[f"growth per 21 d ({org})"] = per_hour(o.kgrow) * 24 * 21
        rows.append(row)
    return pd.DataFrame(rows)


def tail_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Heavy tails of tumour outcomes (train, Hansson configuration; the tumour model does not depend on the ANC set
    except through holds). Shows why linear SLD-ratio rewards are dominated by a few simulated patients."""
    tr = ep[(ep.cohort == "train") & (ep.config == "hansson_2010")]
    rows = []
    for s in ("no_treatment", "fixed_55", "fixed_100"):
        g = tr[tr.schedule == s]
        r0 = g["ahn_style_return"].to_numpy()
        top = np.sort(np.abs(r0))[::-1]
        rows.append({
            "schedule": s, "log ratio d189 median": g["y_fu"].median(), "p95": q(g["y_fu"], 95),
            "p99": q(g["y_fu"], 99), "max": g["y_fu"].max(), "max SLD ratio": float(np.exp(g["y_fu"].max())),
            "R0 mean": r0.mean(), "R0 median": float(np.median(r0)),
            "share of sum|R0| from top 1% episodes": top[: max(1, len(top) // 100)].sum() / top.sum(),
        })
    return pd.DataFrame(rows)


def cycle1_bound(vis: pd.DataFrame) -> pd.DataFrame:
    """Before the first dose nothing patient-specific about ANC sensitivity is observable, so cycle-1 toxicity is fixed
    by the starting dose. P(cycle-1 days with ANC<0.5 > 7) is therefore a floor (approximately; one cycle has one
    nadir) on the per-episode probability of the label trigger event for any policy with that starting dose."""
    tr = vis[(vis.cohort == "train") & (vis.visit == 0)]
    rows = []
    for key in SETS:
        row = {"config": key}
        for s in ("fixed_100", "fixed_75", "fixed_55"):
            g = tr[(tr.config == key) & (tr.schedule == s)]
            row[f"start {s[6:]}: P(c1 days<0.5 > 7) %"] = 100 * (g["days_below_g4"] > 7.0).mean()
            row[f"start {s[6:]}: P(c1 any <0.5) %"] = 100 * (g["days_below_g4"] > 0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def binary_endpoint_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Diagnostics of the 30% threshold as a reward (train, Hansson configuration)."""
    tr = ep[(ep.cohort == "train") & (ep.config == "hansson_2010")]
    piv = {c: tr.pivot(index="patient_id", columns="schedule", values=c)
           for c in ("pr_obs_confirmed", "pr_obs_any", "pr_true_any", "pct_true_126", "y_fu")}
    pr100 = piv["pr_obs_confirmed"]["fixed_100"].astype(bool)
    rows = [
        {"diagnostic": "observed vs true '>=30% at any scan' disagree (fixed_100), %",
         "value": 100 * float((piv["pr_obs_any"]["fixed_100"] != piv["pr_true_any"]["fixed_100"]).mean())},
        {"diagnostic": "true day-126 change within 30 +/- 5 percentage points (fixed_100), %",
         "value": 100 * float((piv["pct_true_126"]["fixed_100"].between(-35, -25)).mean())},
    ]
    for s in ("fixed_75", "fixed_55", "fixed_100_x4"):
        both = piv["pr_obs_confirmed"][s].astype(bool) & pr100
        dy = (piv["y_fu"][s] - piv["y_fu"]["fixed_100"])[both]
        rows.append({"diagnostic": f"of confirmed responders on fixed_100, % also confirmed on {s}",
                     "value": 100 * float(both.sum() / max(pr100.sum(), 1))})
        rows.append({"diagnostic": f"  ... their mean log-kill forgone on {s} (binary reward sees 0)",
                     "value": float(dy.mean())})
    return pd.DataFrame(rows)


def mean_ci_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Means with patient-bootstrap 95% CIs (train), for the quantities used in the tradeoff discussion."""
    rows = []
    tr = ep[ep.cohort == "train"]
    for (key, s), g in tr.groupby(["config", "schedule"], sort=False):
        dsn = (g["dsn_g4_h"] + g["dsn_g4_fu"]).to_numpy()
        y = g["y_fu"].to_numpy()
        cy, cd = boot_ci(y), boot_ci(dsn)
        rows.append({"config": key, "schedule": s, "mean log ratio d189": y.mean(),
                     "95% CI (y)": f"[{cy[0]:.3f}, {cy[1]:.3f}]", "mean DSN 0-189 d": dsn.mean(),
                     "95% CI (DSN)": f"[{cd[0]:.2f}, {cd[1]:.2f}]",
                     "P(run>7d) %": 100 * (g["longest_g4_run"] > 7).mean(), "mean dose": g["cum_dose"].mean()})
    return pd.DataFrame(rows)


def analyse() -> None:
    ep = pd.read_csv(RAW / "episodes.csv.gz")
    vis = pd.read_csv(RAW / "visits.csv.gz")
    assert set(ep.cohort) <= set(COHORTS) and "test" not in set(ep.cohort)
    summ = schedule_summary(ep)
    tables = {
        "schedule_summary": summ,
        "pareto_train": pareto(summ[summ.cohort == "train"]),
        "paired_marginals_train": paired_marginals(ep),
        "r1_coefficient_grid": r1_grid(ep),
        "r1_withhold_thresholds_train": withhold_thresholds(ep),
        "r2_team_reward_train": team_reward_table(ep),
        "r3_constrained": constrained_table(ep),
        "reward_outcome_consistency_train": consistency_table(ep),
        "sparsity_train": sparsity_table(vis, ep),
        "hacking_diagnostics_train": hacking_table(ep),
        "resistance_dose_weights_typical": resistance_weights(),
        "tumour_tails_train": tail_table(ep),
        "cycle1_floor_train": cycle1_bound(vis),
        "binary_endpoint_train": binary_endpoint_table(ep),
        "means_with_ci_train": mean_ci_table(ep),
    }
    lines = ["# OncoRL v2 reward-design study: simulation results",
             "",
             "Generated by `scripts/pmx_reward_study.py`. Research only; synthetic patients are not a validated "
             "population. Training (n=1000) and validation (n=200) cohorts only; the test cohort was not used.",
             "Interpretation and definitions: `docs/reward_design_study.md`.", "",
             "Schedules:", ""]
    lines += [f"- `{p.name}` ({p.status}): {p.description}" for p in POLICIES]
    lines += ["", f"Episodes: {len(ep)}; decision visits: {len(vis)}. Horizon {HORIZON_D:g} d plus "
              f"{FOLLOW_UP_D:g} d untreated follow-up (ends at the day-189 scan).", ""]
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
        lines += [f"## {name}", "", md_table(df), ""]
    (OUT / "reward_study_results.md").write_text("\n".join(lines))
    print(f"wrote {OUT / 'reward_study_results.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resimulate", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.resimulate or not (RAW / "episodes.csv.gz").exists():
        simulate(a.workers)
    analyse()


if __name__ == "__main__":
    main()
