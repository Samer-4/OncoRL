#!/usr/bin/env python
"""Export the cached data for the OncoRL showcase Space (research simulation only; synthetic patients).

    .venv/bin/python showcase/export_demo_data.py            # from the repository root, with the research venv

Deterministic rollouts of three FROZEN strategies on a NEW synthetic demo cohort, using the unchanged simulator,
environment, observation process and evaluation config (configs/v2rl/pilot.yaml). Nothing is trained or tuned.

Strategies (all read-only):
  rule   tuned titrate-κ10 ANC-guided rule        results/v2rl/study_k10/tuned_baselines.json["tuned_titrate_k10"]
  td3s   TD3 + structured critic, seeds 0-4      results/v2rl/structured_critic/online/td3s_clean_k10/seed_*/best.pt
  matd3  coordinated MATD3 n=1, seeds 0-4        results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_*/best.pt

Demo patients: oncorl.pmx.population.draw_patient(20261112, "showcase_demo", cohort_index=10, i). Cohort indices
0-9 are used by the research (2 = the held-out test cohort, never built here). Selection is stratified and never
looks at any strategy's outcome: the first POOL valid draws are simulated ONLY under a fixed 100 mg/m2 q3w reference
schedule; each draw's tumour drug sensitivity (mean day-189 tumour control under that schedule over the four ANC
models) is placed in the low / intermediate / high tertile of the same quantity on research validation patients
100-199; the first PER_STRATUM draws by index in each tertile are exported (3 x PER_STRATUM patients). (A first
export of draws 0-9 contained no low-sensitivity tumour, probability about 6% by chance, so it did not cover the
response profiles; it was discarded and replaced by this stratified rule.) Each patient is simulated under all four
ANC models, clean and medium observation noise (common random numbers: replicate 0 of the evaluation noise
stream).

Tracing: a read-only hook records the simulator's 6-hourly IntervalRecord (true ANC, true SLD) as it advances. It
changes nothing: --verify first reproduces saved research evaluation rows (validation patients 100-104) exactly.

Validation (every episode; the export aborts on any failure): DSN, longest severe run, prolonged-severe flag, ANC
nadir and day-189 tumour control recomputed from the trace equal the environment's own outcome; doses, holds, hold
reasons and visit spacing are consistent with the environment rules; lab and scan values equal the trace under
clean noise; all strategies share the same patient baseline (day-0 ANC, SLD, labs and scan).

Research labels (educational UI only; never a policy input): toxicity susceptibility = DSN and tumour drug
sensitivity = tumour control under a fixed 100 mg/m2 q3w reference schedule, classified by the tertiles of the same
quantities on validation patients 100-199 (saved evaluation, clean).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS, load_experiment  # noqa: E402
from oncorl.v2rl.data import EpisodeKey, report_keys  # noqa: E402
from oncorl.v2rl.env import DT_DAYS, DosingEnv  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy, FixedDose, make_policy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402

CFG = "configs/v2rl/pilot.yaml"  # the evaluation config of every reported comparison
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
RULE_KEY = "tuned_titrate_k10"
RUNS = {"td3s": "results/v2rl/structured_critic/online/td3s_clean_k10",
        "matd3": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10"}
SAVED_EVAL = "results/v2rl/structured_critic/online/eval/episodes.csv"  # merged research evaluation (read only)
SAVED_GROUPS = {"rule": "tuned_titrate_k10", "td3s": "td3s_clean_k10", "matd3": "matd3_seq-adj20_clean_k10"}
LABEL_EVAL = "results/v2rl/bounded_k10/eval/episodes.csv"  # fixed_100 reference rows, validation 100-199
FINDINGS = {"contrasts": "results/v2rl/structured_critic/online/report/contrasts_report_clean_best.csv",
            "arms": "results/v2rl/structured_critic/online/report/arms_report_clean_best.csv",
            "secondary": "results/v2rl/structured_critic/online/report/secondary_toxicity.csv"}
SEEDS = (0, 1, 2, 3, 4)
NOISE = ("clean", "medium")
DEMO_COHORT, DEMO_INDEX, POOL, PER_STRATUM = "showcase_demo", 10, 60, 4
STRATA = ("low", "intermediate", "high")
USED_INDICES = set(range(10))  # 0-2 population (2 = test), 3 audit, 4-6 offline, 7 dev, 8 confirmation, 9 posttrain
OUT = "showcase/huggingface_space/data"
REASON = {None: "given", "anc_below_threshold": "mandatory_hold", "below_min_dose": "requested_hold"}
POLICY_META = {
    "rule": {"label": "ANC-guided titration rule", "short": "ANC rule", "kind": "rule-based benchmark (not learned)",
             "color": "rule"},
    "td3s": {"label": "TD3 — Structured Critic", "short": "TD3", "kind": "reinforcement learning (one actor)",
             "color": "td3"},
    "matd3": {"label": "MATD3 — Coordinated Actors", "short": "MATD3",
              "kind": "multi-agent reinforcement learning (two coordinated actors)", "color": "matd3"},
}


# --------------------------------------------------------------------------------------------- simulation
class TracingEnv(DosingEnv):
    """DosingEnv plus a read-only record of each 6-hourly simulator interval (true ANC, true SLD)."""

    def reset(self, draw, anc_set, noise):
        out = super().reset(draw, anc_set, noise)
        self.trace = [(0.0, float(self.sim.anc), float(self.sim.sld_true))]
        advance = self.sim.advance

        def traced_advance():
            r = advance()
            self.trace.append((r.time_h / 24.0, float(r.anc), float(r.sld_true_mm)))
            return r

        self.sim.advance = traced_advance
        return out


class RecordingPolicy(AgentPolicy):
    """The learner's own deterministic policy (identical action path to AgentPolicy); for the sequential MATD3 it
    also records both actors' contributions at each visit (display only)."""

    def __init__(self, learner, name):
        super().__init__(learner, name)
        self.comp: list[dict] = []

    def reset(self):
        self.comp = []

    def act(self, env):
        a = self.learner.act(env.observation(self.learner.layout.name), explore=False)
        if hasattr(self.learner, "composition"):
            self.comp.append(self.learner.composition(a))
        doses = self.learner.to_dose(a)
        if len(doses) == 1:
            return float(doses[0]), None, {}
        return float(doses[0]), float(doses[1]), {}


_W: dict = {}


def _worker_init() -> None:
    import torch

    torch.set_num_threads(1)
    _W["exp"] = load_experiment(ROOT / CFG)
    _W["tuned"] = json.loads((ROOT / TUNED).read_text())
    _W["learners"] = {}


def _policy(pid: str, seed):
    if pid == "rule":
        return make_policy(_W["tuned"][RULE_KEY])
    if pid == "fixed100":
        return FixedDose(100.0)
    from oncorl.v2rl.learners import load_learner

    k = (pid, seed)
    if k not in _W["learners"]:
        _W["learners"][k] = load_learner(ROOT / RUNS[pid] / f"seed_{seed}" / "best.pt")
    return RecordingPolicy(_W["learners"][k], f"{pid}/seed_{seed}")


def _key(task) -> EpisodeKey:
    exp = _W["exp"]
    if task["purpose"] == "verify":
        keys = report_keys(exp, task["noise"])
        k = [x for x in keys if x.draw.patient_id == task["patient_id"] and x.anc_set == task["anc"]]
        assert len(k) == 1
        return k[0]
    d = pop.draw_patient(exp.cohort_master_seed, DEMO_COHORT, DEMO_INDEX, task["index"])
    return EpisodeKey(d, task["anc"], task["noise"], exp.eval.noise_replicate)


def _g4(x: float) -> float:
    return float(f"{x:.4g}")


def _validate(env: TracingEnv, out: dict, visits: list[dict], noise: str) -> list[str]:
    """Every displayed quantity re-derived from the trace and the event logs, against the environment's outcome."""
    s, err = env.spec, []
    tr = np.array(env.trace)
    t, anc, sld = tr[:, 0], tr[:, 1], tr[:, 2]
    n = int(round(s.evaluation_day / DT_DAYS)) + 1
    if len(t) != n or not np.allclose(t, np.arange(n) * DT_DAYS, atol=1e-9):
        err.append("trace grid")
    if not np.array_equal(anc[1:], np.asarray(env.anc_true_series)):
        err.append("trace ANC != env series")
    sev = anc[1:] < env.reward_spec.severe_anc
    run = best = 0
    for x in sev:
        run = run + 1 if x else 0
        best = max(best, run)
    checks = {"dsn_days": float(sev.sum() * DT_DAYS), "longest_severe_run_days": best * DT_DAYS,
              "prolonged_severe": float(best * DT_DAYS > 7.0), "anc_nadir": float(anc[1:].min()),
              "tumour_control": -math.log(sld[-1] / sld[0]),
              "cum_dose": float(sum(v["dose"] for v in visits)),
              "n_doses": sum(not v["held"] for v in visits),
              "forced_holds": sum(v["hold_reason"] == "anc_below_threshold" for v in visits),
              "requested_holds": sum(v["hold_reason"] == "below_min_dose" for v in visits)}
    for k, v in checks.items():
        if not math.isclose(v, out[k], rel_tol=1e-12, abs_tol=1e-12):
            err.append(f"{k}: {v} != {out[k]}")
    if not math.isclose(sum(v["severe_days"] for v in visits), out["dsn_days"], abs_tol=1e-9):
        err.append("per-visit severe days do not sum to DSN")
    for i, v in enumerate(visits):
        if v["held"] != (v["dose"] == 0.0):
            err.append(f"visit {i}: held flag")
        if v["hold_reason"] == "anc_below_threshold" and not v["anc_visit_measured"] < s.anc_hold_threshold:
            err.append(f"visit {i}: mandatory hold with measured ANC >= threshold")
        if v["hold_reason"] == "below_min_dose" and not (v["request"] < s.min_administered_dose
                                                          and v["anc_visit_measured"] >= s.anc_hold_threshold):
            err.append(f"visit {i}: requested hold inconsistent")
        if v["hold_reason"] is None and not math.isclose(v["dose"], v["request"], abs_tol=1e-12):
            err.append(f"visit {i}: administered != requested")
        nxt = v["visit_day"] + (s.cycle_days if not v["held"] else s.hold_days)
        if i + 1 < len(visits) and not math.isclose(visits[i + 1]["visit_day"], nxt, abs_tol=1e-9):
            err.append(f"visit {i}: next visit spacing")
        if i + 1 == len(visits) and not nxt >= s.horizon_days - 1e-9:
            err.append("last visit is not the final decision")
        j = int(round(v["visit_day"] / DT_DAYS))
        if not math.isclose(anc[j], v["anc_visit_true"], rel_tol=1e-12):
            err.append(f"visit {i}: true visit ANC != trace")
    for lab in env.labs:
        j = int(round(lab.day / DT_DAYS))
        if abs(lab.day - round(lab.day)) > 1e-9:
            err.append("lab not on a whole day")
        if noise == "clean" and (lab.value is None or not math.isclose(lab.value, anc[j], rel_tol=1e-12)):
            err.append(f"clean lab on day {lab.day} != trace")
    for day, sld_true, sld_obs in env.scans:
        j = int(round(day / DT_DAYS))
        if not math.isclose(sld_true, sld[j], rel_tol=1e-9):
            err.append(f"scan day {day}: true SLD != trace")
        if noise == "clean" and (sld_obs is None or not math.isclose(sld_obs, sld_true, rel_tol=1e-9)):
            err.append(f"clean scan day {day} != true SLD")
    return err


def _severe_intervals(anc: np.ndarray, thr: float) -> list[list[float]]:
    """Severe-neutropenia periods as [start_day, end_day): 6-hour interval k = (kΔ, (k+1)Δ] counts if ANC at its end
    is below the threshold (the environment's DSN definition)."""
    out, start = [], None
    for k, x in enumerate(anc[1:] < thr):
        if x and start is None:
            start = k * DT_DAYS
        if not x and start is not None:
            out.append([start, k * DT_DAYS])
            start = None
    if start is not None:
        out.append([start, (len(anc) - 1) * DT_DAYS])
    return out


def run_task(task: dict) -> dict:
    exp = _W["exp"]
    key = _key(task)
    pol = _policy(task["policy"], task.get("seed"))
    env = TracingEnv(exp.env, exp.reward)
    out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
    res = {"task": task, "patient_id": key.draw.patient_id, "spawn_key": list(key.draw.spawn_key),
           "outcome": {k: out[k] for k in ("tumour_control", "log_ratio_d189", "pct_change_d189", "dsn_days",
                                            "longest_severe_run_days", "prolonged_severe", "anc_nadir", "cum_dose",
                                            "n_doses", "forced_holds", "requested_holds", "dsn_exceeds_kappa",
                                            "n_visits")},
           "errors": _validate(env, out, visits, task["noise"])}
    if task["purpose"] != "demo":
        return res
    tr = np.array(env.trace)
    comp = getattr(pol, "comp", [])
    vis = []
    for i, v in enumerate(visits):
        row = {"day": float(v["visit_day"]), "request": round(v["request"], 3), "dose": round(v["dose"], 3),
               "status": REASON[v["hold_reason"]], "anc_measured": _g4(v["anc_visit_measured"]),
               "anc_true": _g4(v["anc_visit_true"]), "severe_days_next": float(v["severe_days"])}
        if comp:
            row.update(d_tox=round(comp[i]["d_tox"], 3), d_adj=round(comp[i]["d_adj"], 3))
        vis.append(row)
    res["episode"] = {
        "anc_true": [_g4(x) for x in tr[:, 1]],
        "sld_true": [round(float(x), 3) for x in tr[:, 2]],
        "severe_intervals": _severe_intervals(tr[:, 1], exp.reward.severe_anc),
        "labs": [[float(lab.day), None if lab.value is None else _g4(lab.value), int(lab.interim)] for lab in env.labs],
        "scans": [[float(d), round(st, 3), None if so is None else round(so, 3)] for d, st, so in env.scans],
        "visits": vis,
        "baseline": {"anc_true": float(tr[0, 1]), "sld_true": float(tr[0, 2]), "anc_lab": env.anc0_obs,
                     "sld_scan": env.t0_obs},
    }
    return res


# --------------------------------------------------------------------------------------------- provenance
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def provenance(exp, valid_draws, excluded, verify) -> dict:
    src = sorted(list((ROOT / "src/oncorl/v2rl").glob("*.py")) + list((ROOT / "src/oncorl/pmx").glob("*.py")))
    import torch

    return {
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "export_script": "showcase/export_demo_data.py", "export_script_sha256": _sha(Path(__file__)),
        "git_head": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_note": "src/oncorl/v2rl and the research results are untracked in git at this revision; source files are "
                    "identified by their sha256 below",
        "source_sha256": {str(p.relative_to(ROOT)): _sha(p) for p in src},
        "config": CFG, "config_sha256": _sha(ROOT / CFG),
        "simulator": {"environment": "oncorl.v2rl.env.DosingEnv (unchanged)", "interval_days": DT_DAYS,
                      "evaluation_day": exp.env.evaluation_day, "horizon_days": exp.env.horizon_days,
                      "cycle_days": exp.env.cycle_days, "hold_days": exp.env.hold_days,
                      "max_dose_mg_m2": exp.env.max_dose, "min_administered_dose_mg_m2": exp.env.min_administered_dose,
                      "mandatory_hold_anc": exp.env.anc_hold_threshold, "severe_anc": exp.reward.severe_anc,
                      "kappa_days": exp.reward.kappa_days, "lab_days_after_visit": list(exp.env.lab_days_after_visit),
                      "ozawa_circ0": exp.env.ozawa_circ0, "anc_models": list(ANC_SETS)},
        "patients": {"generator": "oncorl.pmx.population.draw_patient", "master_seed": exp.cohort_master_seed,
                     "cohort": DEMO_COHORT, "cohort_index": DEMO_INDEX, "indices": valid_draws,
                     "excluded_draws": excluded,
                     "selection": f"stratified by tumour drug sensitivity under a fixed 100 mg/m2 q3w reference schedule "
                                  f"(policy-independent): the first {PER_STRATUM} draws by index in each validation "
                                  f"tertile, from a pool of the first {POOL} valid draws; no strategy outcome is used. A "
                                  f"first export of draws 0-9 (no low-sensitivity tumour) was discarded.",
                     "test_cohort": "never built or accessed (research cohort index 2)"},
        "noise": {"levels": list(NOISE), "master_seed": exp.noise.master_seed, "replicate": exp.eval.noise_replicate},
        "policies": {
            "rule": {"source": TUNED, "key": RULE_KEY, "spec": json.loads((ROOT / TUNED).read_text())[RULE_KEY],
                     "sha256": _sha(ROOT / TUNED)},
            **{pid: {"run": RUNS[pid], "checkpoint": "best.pt",
                     "seeds": {str(s): {"sha256": _sha(ROOT / RUNS[pid] / f"seed_{s}" / "best.pt"),
                                        "config_sha256": _sha(ROOT / RUNS[pid] / f"seed_{s}" / "config.yaml")}
                               for s in SEEDS}} for pid in RUNS}},
        "verification": verify,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }


def research_findings() -> dict:
    """Verified population-level results, read from the saved research report tables (never typed by hand)."""
    import pandas as pd

    ct = pd.read_csv(ROOT / FINDINGS["contrasts"])
    at = pd.read_csv(ROOT / FINDINGS["arms"]).set_index("arm")
    sec = pd.read_csv(ROOT / FINDINGS["secondary"])
    out = {"source": {k: {"path": v, "sha256": _sha(ROOT / v)} for k, v in FINDINGS.items()},
           "view": "validation patients 100-199, clean observations, best checkpoint, 5 seeds per learner",
           "arms": {}, "contrasts": {}, "prolonged_severe_pct": {}, "prolonged_contrasts": {}}
    for arm in ("A1", "A2", "C1", "C2", "D"):
        out["arms"][arm] = {k: float(at.loc[arm, k]) for k in ("tc", "dsn", "adj")}
    for c in ("A2-A1", "C2-C1", "A2-D", "C2-D", "C1-D", "A1-D"):
        r = ct[(ct.contrast == c) & (ct.metric == "adj")].iloc[0]
        out["contrasts"][c] = {k: (float(r[k]) if k != "called" else str(r[k]))
                               for k in ("point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called")}
    lev = sec[(sec.metric == "prolonged_severe") & sec.row.isin(["A1", "A2", "C1", "C2", "D"])]
    out["prolonged_severe_pct"] = {r.row: 100 * float(r.point) for r in lev.itertuples()}
    for c in ("A2-A1", "A2-D", "C1-D"):
        r = sec[(sec.metric == "prolonged_severe") & (sec.row == c)].iloc[0]
        out["prolonged_contrasts"][c] = {k: (100 * float(r[k]) if k != "called" else str(r[k]))
                                         for k in ("point", "boot_lo", "boot_hi", "t_lo", "t_hi", "called")}
    return out


def patient_labels(ref: dict) -> tuple[dict, dict]:
    """Tertile labels from the saved fixed-100 evaluation of validation patients 100-199 (clean)."""
    import pandas as pd

    e = pd.read_csv(ROOT / LABEL_EVAL, low_memory=False)
    f = e[(e.group == "fixed_100") & (e.source == "report") & (e.noise == "clean")]
    if len(f) != 400:
        raise SystemExit(f"expected 400 fixed_100 reference rows, found {len(f)}")
    cut = {"dsn": [float(np.percentile(f.dsn_days, q)) for q in (100 / 3, 200 / 3)],
           "tc": [float(np.percentile(f.tumour_control, q)) for q in (100 / 3, 200 / 3)]}
    labels = {}
    for k, o in ref.items():
        d, t = o["dsn_days"], o["tumour_control"]
        labels[k] = {"fixed100_dsn_days": d, "fixed100_tumour_control": t,
                     "toxicity_susceptibility": "low" if d <= cut["dsn"][0] else
                     ("intermediate" if d <= cut["dsn"][1] else "high"),
                     "tumour_sensitivity": "low" if t <= cut["tc"][0] else
                     ("intermediate" if t <= cut["tc"][1] else "high")}
    meta = {"definition": "simulated under a fixed 100 mg/m2 dose every 21 days (clean labs); tertile cut points of the "
                          "same quantities on research validation patients 100-199",
            "source": LABEL_EVAL, "source_sha256": _sha(ROOT / LABEL_EVAL), "cut_points": cut,
            "policy_input": False}
    return labels, meta


# --------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-patients", type=int, default=5, help="validation report patients 100.. to reproduce")
    a = ap.parse_args()
    t0 = time.time()
    if DEMO_INDEX in USED_INDICES or DEMO_INDEX == pop.COHORT_INDEX["test"]:
        raise SystemExit("demo cohort index collides with a research cohort")
    exp = load_experiment(ROOT / CFG)
    # pool: the first POOL valid draws (individualisable under every ANC model); exclusions recorded, never hidden
    pool_ix, excluded, i = [], [], 0
    while len(pool_ix) < POOL:
        d = pop.draw_patient(exp.cohort_master_seed, DEMO_COHORT, DEMO_INDEX, i)
        try:
            for k in ANC_SETS:
                pop.individualize(d, k, pop.DEFAULT_LESIONS, "nonmem", circ0_scenario=exp.env.ozawa_circ0)
            pool_ix.append(i)
        except pop.InvalidDrawError as exc:
            excluded.append({"index": i, "reason": str(exc)})
        i += 1
    import pandas as pd

    saved = pd.read_csv(ROOT / SAVED_EVAL, low_memory=False)
    saved = saved[(saved.source == "report") & (saved.ckpt.fillna("").isin(["best", ""]))]
    vtasks = [{"purpose": "verify", "patient_id": f"validation-{100 + j:05d}", "anc": k, "noise": nz, "policy": pid,
               "seed": 0 if pid != "rule" else None}
              for j in range(a.verify_patients) for k in ANC_SETS for nz in NOISE for pid in ("rule", "td3s", "matd3")]
    rtasks = [{"purpose": "reference", "index": ix, "anc": k, "noise": "clean", "policy": "fixed100", "seed": None}
              for ix in pool_ix for k in ANC_SETS]
    with mp.get_context("spawn").Pool(a.workers, initializer=_worker_init) as pool:
        # 1. reproduce saved research evaluation rows (the tracing hook and wrappers must not change anything)
        vres = pool.map(run_task, vtasks, chunksize=4)
        mism = []
        for r in vres:
            tk = r["task"]
            g = SAVED_GROUPS[tk["policy"]]
            pol = g if tk["policy"] == "rule" else f"{g}/seed_0"
            row = saved[(saved.group == g) & (saved.policy == pol) & (saved.patient_id == r["patient_id"]) &
                        (saved.anc_set == tk["anc"]) & (saved.noise == tk["noise"])]
            if len(row) != 1:
                raise SystemExit(f"saved evaluation row not unique for {tk}")
            for k in ("tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds"):
                if not math.isclose(float(row[k].iloc[0]), float(r["outcome"][k]), rel_tol=2e-5, abs_tol=1e-6):
                    mism.append((tk, k, float(row[k].iloc[0]), r["outcome"][k]))
            if r["errors"]:
                mism.append((tk, "validation", r["errors"]))
        verify = {"saved_evaluation": SAVED_EVAL, "saved_evaluation_sha256": _sha(ROOT / SAVED_EVAL),
                  "episodes_reproduced": len(vres), "mismatches": len(mism),
                  "patients": f"validation 100-{99 + a.verify_patients} x 4 ANC models x clean/medium x "
                              "(rule, TD3 seed 0, MATD3 seed 0)",
                  "compared": "tumour_control, dsn_days, cum_dose, n_doses, forced_holds, requested_holds "
                              "(saved CSV precision)"}
        if mism:
            raise SystemExit(f"tracing export does not reproduce the saved evaluation: {mism[:5]}")
        print(f"verification: {len(vres)} saved evaluation episodes reproduced exactly", flush=True)
        # 2. policy-independent reference schedule for the pool -> stratified selection
        rres = pool.map(run_task, rtasks, chunksize=4)
        ref = {f"{r['task']['index']}|{r['task']['anc']}": r["outcome"] for r in rres}
        labels, label_meta = patient_labels(ref)
        cut = label_meta["cut_points"]["tc"]
        stratum = {}
        for ix in pool_ix:
            m = float(np.mean([ref[f"{ix}|{k}"]["tumour_control"] for k in ANC_SETS]))
            stratum[ix] = (m, "low" if m <= cut[0] else ("intermediate" if m <= cut[1] else "high"))
        valid = []
        for st in STRATA:
            pick = [ix for ix in pool_ix if stratum[ix][1] == st][:PER_STRATUM]
            if len(pick) < PER_STRATUM:
                raise SystemExit(f"pool too small: {len(pick)} {st}-sensitivity draws")
            valid += pick
        valid = sorted(valid)
        print("selected draws:", {ix: stratum[ix][1] for ix in valid}, flush=True)
        # 3. the demo rollouts
        dtasks = [{"purpose": "demo", "index": ix, "anc": k, "noise": nz, "policy": pid, "seed": s}
                  for ix in valid for k in ANC_SETS for nz in NOISE
                  for pid, s in [("rule", None)] + [(p, s) for p in ("td3s", "matd3") for s in SEEDS]]
        dres = pool.map(run_task, dtasks, chunksize=4)
    label_meta["patient_stratum"] = {str(ix): {"mean_fixed100_tumour_control": stratum[ix][0],
                                               "tumour_sensitivity": stratum[ix][1]} for ix in valid}
    label_meta["pool"] = {"draws": len(pool_ix), "per_stratum_available": {
        st: sum(stratum[ix][1] == st for ix in pool_ix) for st in STRATA}}
    rres = [r for r in rres if r["task"]["index"] in valid]
    bad = [(r["task"], r["errors"]) for r in dres + rres if r["errors"]]
    if bad:
        raise SystemExit(f"validation failed for {len(bad)} episodes: {bad[:3]}")
    # same patient baseline for every strategy (per patient x ANC model x noise level)
    base = {}
    for r in dres:
        tk = r["task"]
        b = r["episode"]["baseline"]
        sig = (r["patient_id"], b["anc_true"], b["sld_true"], b["anc_lab"], b["sld_scan"],
               json.dumps(r["episode"]["labs"][0]), json.dumps(r["episode"]["scans"][0]))
        base.setdefault((tk["index"], tk["anc"], tk["noise"]), set()).add(sig)
    if any(len(v) != 1 for v in base.values()):
        raise SystemExit("strategies do not share the same patient baseline")
    patients = []
    for n_, ix in enumerate(valid):
        pid = pop.draw_patient(exp.cohort_master_seed, DEMO_COHORT, DEMO_INDEX, ix).patient_id
        patients.append({"id": f"P{n_ + 1:02d}", "patient_id": pid, "index": ix,
                         "labels": {k: labels[f"{ix}|{k}"] for k in ANC_SETS}})
    episodes = {}
    for r in dres:
        tk = r["task"]
        pid = next(p["id"] for p in patients if p["index"] == tk["index"])
        seed = "-" if tk["policy"] == "rule" else str(tk["seed"])
        episodes[f"{pid}|{tk['anc']}|{tk['noise']}|{tk['policy']}|{seed}"] = {**r["episode"], "outcome": r["outcome"]}
    data = {
        "schema_version": 1,
        "title": "OncoRL showcase demo data (research simulation only; synthetic patients)",
        "key_format": "patient|anc_model|noise|policy|seed  (seed '-' for the rule)",
        "units": {"day": "days since the first visit", "anc": "1e9 cells/L", "sld": "mm (sum of target-lesion diameters)",
                  "dose": "mg/m2", "grid_days": DT_DAYS},
        "definitions": {
            "tumour_control": "-log(SLD(day 189) / SLD(day 0)), true SLD",
            "dsn_days": "days with true ANC < 0.5 x1e9/L over days 0-189 at 6-hour resolution",
            "prolonged_severe": "longest continuous severe-neutropenia run > 7 days",
            "mandatory_hold": "measured pre-dose ANC < 1.5 x1e9/L: dose withheld by the environment; next visit in 7 days",
            "requested_hold": "strategy requested < 5 mg/m2: treated as a hold; next visit in 7 days",
            "severe_intervals": "[start, end) day ranges in which the 6-hour DSN intervals count"},
        "anc_models": {"hansson_2010": "Hansson 2010", "friberg_2002": "Friberg 2002", "kloft_2006": "Kloft 2006",
                       "ozawa_2007": "Ozawa 2007"},
        "noise_levels": {"clean": "exact lab values and scans (the training condition)",
                         "medium": "measurement noise on labs and scans; occasional missing interim labs (robustness)"},
        "policies": POLICY_META, "seeds": list(SEEDS), "patients": patients, "label_meta": label_meta,
        "research_findings": research_findings(),
        "provenance": provenance(exp, valid, excluded, verify),
        "episodes": episodes,
    }
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    with gzip.open(out / "demo_data.json.gz", "wb", compresslevel=9) as fh:
        fh.write(raw)
    (out / "provenance.json").write_text(json.dumps({k: data[k] for k in ("title", "provenance", "label_meta")},
                                                     indent=2))
    print(f"wrote {out / 'demo_data.json.gz'}: {len(episodes)} episodes, {len(raw) / 1e6:.1f} MB raw, "
          f"{(out / 'demo_data.json.gz').stat().st_size / 1e6:.2f} MB gzip; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
