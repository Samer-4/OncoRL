#!/usr/bin/env python
"""Export the cached patient trajectories of the OncoRL showcase (research simulation only; synthetic patients).

    .venv/bin/python showcase/export_demo_data.py --tier final              # S22 policies (Bayesian LexTD3 first)
    .venv/bin/python showcase/export_demo_data.py --tier earlier            # earlier research agents (v1 showcase)
    .venv/bin/python showcase/export_demo_data.py --tier external           # S21 literature-inspired adaptations
    .venv/bin/python showcase/export_demo_data.py --manifest-only           # rebuild data/manifest.json

Deterministic rollouts of FROZEN strategies on the separate showcase cohort, using the unchanged simulator,
``DosingEnv``, observation process and evaluation configuration (``configs/v2rl/pilot.yaml``, the base config of every
S21/S22 evaluation). Nothing is trained, tuned or selected here. These are demonstration trajectories, not research
evidence: the population results come from the frozen research tables (``export_population.py``).

Policies (all read only; the registry is ``POLICIES``):

* **final (S22)**: Bayesian LexTD3 (BLX), LexTD3 (LXn), Bayesian TD3 (BTD3), noise-trained TD3 (TD3n), clean-trained
  TD3 (TD3c): seeds 0-4, the exact checkpoint of every seed taken from the frozen test pre-registration
  (``results/studies/bayes_lex/test/preregistration.json``) and checked against its SHA-256; the optimized dosing rule
  (the S22/S21 comparator ``T_s90_d30_u20_th1.5``, TN kappa 10) as the measured-only ``TitrateTheta`` policy.
  Bayesian arms run their real causal ``BeliefTracker`` (S21 particle filter, 1000 prior particles) through the S22
  evaluation policy (``bayeslex.evaluate.build_policy``); the belief features each decision used are exported.
* **earlier**: the v1 showcase strategies (ANC-guided titration rule ``tuned_titrate_k10``, structured-critic TD3,
  coordinated MATD3), regenerated with the same code and compared episode by episode with the v1 cache.
* **external (S21)**: recurrent TD3 (Kiram 2026, adapted), nominal and nearest-neighbour optimal control (Eastman
  2021, adapted), Bayesian MCTS with the published and the common objective (Maier 2021, adapted; reduced planning
  budget), built by ``extbench.evaluate.build_policy`` from the S21 arm registry.

Demo patients (unchanged from v1): ``draw_patient(20261112, "showcase_demo", cohort_index=10, i)`` (ledger index 10,
showcase only). The first 60 valid draws are simulated ONLY under a fixed 100 mg/m2 reference schedule; each draw's
tumour drug sensitivity (mean day-189 tumour control under that schedule over the four ANC models, clean) is placed in
the tertiles of the same quantity on research validation patients 100-199; the first 4 draws by index per tertile
are kept. No strategy outcome is used, and no research test cohort (indices 11, 12) is built or read.

Display labels (educational; never a policy input):

* tumour response (high / intermediate / low): the selection stratum above;
* toxicity susceptibility (sensitive / tolerant), per ANC model and observation condition: the S22 subgroup
  definition, i.e. more than 10 severe-neutropenia days under 100 mg/m2 at every visit on the SAME episode key.

Checks (the export aborts on any failure):

1. **Reproduction.** Saved research evaluation episodes are re-run through the same code and compared with the saved
   outcomes and per-visit records (including every Bayesian belief feature): S22 validation patients 100-102 x 4
   ANC models x clean/medium (seed 0) for the final tier; v1 saved rows plus every v1 cache episode for the earlier
   tier; S21 validation rows for the external tier where they exist.
2. **Validation of every exported episode** against the environment's own outcome definitions (``_validate``).
3. **Same baseline** (patient, initial true state, first lab and scan) for every strategy on one scenario.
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
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # the research packages resolve their artifacts relative to the repository root

from oncorl.pmx import population as pop  # noqa: E402
from oncorl.v2rl.config import ANC_SETS, load_experiment  # noqa: E402
from oncorl.v2rl.data import EpisodeKey, report_keys  # noqa: E402
from oncorl.v2rl.env import DT_DAYS, DosingEnv  # noqa: E402
from oncorl.v2rl.policies import AgentPolicy, FixedDose, make_policy  # noqa: E402
from oncorl.v2rl.rollout import run_episode  # noqa: E402

CFG = "configs/v2rl/pilot.yaml"
OUT = "showcase/data"
V1_CACHE = "showcase/huggingface_space/data/demo_data.json.gz"  # the v1 export (read only)
SEEDS = (0, 1, 2, 3, 4)
NOISE = ("clean", "medium")
DEMO_COHORT, DEMO_INDEX, POOL, PER_STRATUM = "showcase_demo", 10, 60, 4
USED_INDICES = set(range(10))  # research cohorts when the showcase cohort was registered (0-2 population, 3 audit, 4-6
#                               offline, 7 dev, 8 confirmation, 9 posttrain); later research cohorts are 11 and 12
RESEARCH_TEST_INDICES = {2: "ledger test (never built)", 11: "external_benchmark_test", 12: "bayes_lex_test"}
STRATA = ("low", "intermediate", "high")
REASON = {None: "given", "anc_below_threshold": "mandatory_hold", "below_min_dose": "requested_hold"}
SENSITIVE_DSN = 10.0  # S22 subgroup definition (research budget; not a clinical threshold)
LABEL_EVAL = "results/v2rl/bounded_k10/eval/episodes.csv"  # fixed_100 reference rows, validation 100-199 (clean)

# v1 sources (earlier tier)
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
RULE_ANC_KEY = "tuned_titrate_k10"
V1_RUNS = {"td3s": "results/v2rl/structured_critic/online/td3s_clean_k10",
           "matd3": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10"}
V1_SAVED_EVAL = "results/v2rl/structured_critic/online/eval/episodes.csv"
V1_SAVED_GROUPS = {"rule_anc": "tuned_titrate_k10", "td3s": "td3s_clean_k10", "matd3": "matd3_seq-adj20_clean_k10"}
V1_ID = {"rule_anc": "rule", "td3s": "td3s", "matd3": "matd3"}  # policy identifiers inside the v1 cache

# S22 sources (final tier)
S22_PREREG = "results/studies/bayes_lex/test/preregistration.json"
S22_CHOICES = "results/studies/bayes_lex/selection/checkpoint_choices.csv"
S22_EVAL = "results/studies/bayes_lex/eval"
RULE_OPT_GROUP = "T_s90_d30_u20_th1.5"  # extbench.rules.comparator_group(): TN kappa 10 (checked at run time)
VERIFY_PATIENTS = 3
HELDOUT_CHECK = 2  # S21 tree search: saved held-out episodes re-run as a loader check (patient 0, two ANC models)

# S21 sources (external tier)
S21_EVAL = "results/studies/external_benchmark/eval"

POLICIES: dict[str, dict] = {
    # ---- our methods (S22)
    "blx": {"tier": "final", "category": "ours", "study": "S22", "arm": "BLX", "seeded": True, "bayes": True,
            "label": "Bayesian LexTD3", "tagline": "Our final method.",
            "kind": "lexicographic TD3 with Bayesian patient inference (27 measured + 16 belief features)"},
    "lxn": {"tier": "final", "category": "ours", "study": "S22", "arm": "LXn", "seeded": True, "bayes": False,
            "label": "LexTD3", "tagline": "Our method without Bayesian patient inference.",
            "kind": "noise-aware lexicographic TD3 (27 measured features)"},
    # ---- baselines (S22)
    "rule_opt": {"tier": "final", "category": "baseline", "study": "S22", "arm": "RULE", "seeded": False,
                 "bayes": False, "label": "Optimized dosing rule", "tagline": "Rule-based benchmark, not learned.",
                 "kind": "ANC titration rule tuned on training patients (S22 and S21 comparator, TN kappa 10)"},
    "btd3": {"tier": "final", "category": "baseline", "study": "S22", "arm": "BTD3", "seeded": True, "bayes": True,
             "label": "Bayesian TD3", "tagline": "Standard TD3 with the same Bayesian patient inference.",
             "kind": "Lagrangian TD3 with Bayesian patient inference (27 measured + 16 belief features)"},
    "td3n": {"tier": "final", "category": "baseline", "study": "S22", "arm": "TD3n", "seeded": True, "bayes": False,
             "label": "Noise-trained TD3", "tagline": "Standard TD3 trained with noisy measurements.",
             "kind": "Lagrangian TD3, noise-mixture training (27 measured features)"},
    "td3c": {"tier": "final", "category": "baseline", "study": "S22", "arm": "TD3c", "seeded": True, "bayes": False,
             "label": "Clean-trained TD3", "tagline": "Standard TD3 trained with exact measurements.",
             "kind": "Lagrangian TD3, clean training (27 measured features)"},
    # ---- literature-inspired adaptations (S21)
    "rtd3": {"tier": "external", "category": "literature", "study": "S21", "arm": "RTD3", "seeded": True,
             "bayes": False, "label": "Recurrent TD3", "tagline": "Adapted from Kiram et al. 2026.",
             "kind": "recurrent TD3 (adapted; no official code)"},
    "oc_n": {"tier": "external", "category": "literature", "study": "S21", "arm": "OC_N", "seeded": False,
             "bayes": False, "label": "Nominal optimal control", "tagline": "Adapted from Eastman et al. 2021.",
             "kind": "open-loop optimal control for a nominal patient (adapted)"},
    "oc_nn": {"tier": "external", "category": "literature", "study": "S21", "arm": "OC_NN", "seeded": False,
              "bayes": False, "label": "Nearest-neighbor optimal control", "tagline": "Adapted from Eastman et al. 2021.",
              "kind": "nearest-neighbour trajectory optimal control (adapted)"},
    "mcts_t": {"tier": "external", "category": "literature", "study": "S21", "arm": "MCTS_T", "seeded": False,
               "bayes": False, "label": "Bayesian tree search (common objective)",
               "tagline": "Adapted from Maier et al. 2021, reduced planning budget.",
               "kind": "Bayesian data assimilation + MCTS, common objective (adapted; reduced budget)"},
    "mcts_g": {"tier": "external", "category": "literature", "study": "S21", "arm": "MCTS_G", "seeded": False,
               "bayes": False, "label": "Bayesian tree search (published objective)",
               "tagline": "Adapted from Maier et al. 2021, reduced planning budget.",
               "kind": "Bayesian data assimilation + MCTS, published grade objective (adapted; reduced budget)"},
    # ---- earlier research agents (v1 showcase)
    "rule_anc": {"tier": "earlier", "category": "earlier", "study": "S14", "arm": "tuned_titrate_k10",
                 "seeded": False, "bayes": False, "label": "Earlier ANC-guided rule",
                 "tagline": "Published-style titration rule from earlier studies.",
                 "kind": "ANC-guided titration rule (tuned_titrate_k10; not the S22 optimized rule)"},
    "td3s": {"tier": "earlier", "category": "earlier", "study": "S15", "arm": "td3s_clean_k10", "seeded": True,
             "bayes": False, "label": "Structured-critic TD3", "tagline": "An earlier single-agent design.",
             "kind": "TD3 with a structured critic, clean training"},
    "matd3": {"tier": "earlier", "category": "earlier", "study": "S11", "arm": "matd3_seq-adj20_clean_k10",
              "seeded": True, "bayes": False, "label": "Coordinated MATD3", "tagline": "An earlier two-agent design.",
              "kind": "multi-agent TD3: a toxicity actor proposes, an oncology actor adjusts"},
}
TIERS = ("final", "earlier", "external")
CATEGORIES = {"ours": "Our methods", "baseline": "Baselines", "literature": "Literature-inspired adaptations",
              "earlier": "Earlier research agents"}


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


VISIT_KEYS = ("visit_day", "dt_days", "request", "dose", "held", "hold_reason", "anc_visit_measured",
              "anc_visit_true", "severe_days")


def rollout(env, pol, key, exp):
    """One deterministic episode. Policies with a Bayesian belief run the S22 evaluation loop
    (``bayeslex.evaluate.run_task``: identical environment stepping, plus the belief's posterior predictive of each
    administered dose from the belief at that decision, analysis only); every other policy runs the canonical
    ``run_episode``. Returns (outcome, visits, predictions)."""
    if not hasattr(pol, "predict_executed"):
        out, visits = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
        return out, visits, [None] * len(visits)
    env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    pol.reset()
    visits, preds, done = [], [], False
    while not done:
        onc, cap, _ = pol.act(env)
        _, _, done, info = env.step(onc, cap)
        visits.append({"visit": len(visits), **{k: info[k] for k in VISIT_KEYS}})
        preds.append(pol.predict_executed(info["dose"]) if info["dose"] > 0 else None)
    out = env.outcome(exp.reward.kappa_days)
    out["n_visits"] = len(visits)  # as run_episode reports it
    return out, visits, preds


_W: dict = {}


def _worker_init() -> None:
    import torch

    torch.set_num_threads(1)
    _W["exp"] = load_experiment(ROOT / CFG)
    _W["tuned"] = json.loads((ROOT / TUNED).read_text())
    _W["prereg"] = json.loads((ROOT / S22_PREREG).read_text())
    _W["learners"] = {}


def s22_spec(arm: str, seed: int) -> dict:
    return _W["prereg"]["arms"][f"{arm}/seed_{seed}"]


def s21_spec(arm: str, seed) -> dict:
    from oncorl.v2rl.contrib.extbench import arms as XA

    sp = XA.specs(arm)
    return sp[0] if len(sp) == 1 else next(s for s in sp if s["seed"] == seed)


def build(pid: str, seed):
    """The frozen policy object (a fresh per-episode state is set by its own ``reset``)."""
    if pid == "fixed100":
        return FixedDose(100.0)
    m = POLICIES[pid]
    if m["tier"] == "final":
        if pid == "rule_opt":
            from oncorl.v2rl.contrib.bayeslex.frontier import rule_params
            from oncorl.v2rl.contrib.extbench.rules import TitrateTheta

            return TitrateTheta(**rule_params(RULE_OPT_GROUP), name=RULE_OPT_GROUP)
        from oncorl.v2rl.contrib.bayeslex.evaluate import build_policy

        return build_policy(s22_spec(m["arm"], seed))
    if m["tier"] == "external":
        from oncorl.v2rl.contrib.extbench.evaluate import build_policy

        return build_policy(s21_spec(m["arm"], seed))
    if pid == "rule_anc":
        return make_policy(_W["tuned"][RULE_ANC_KEY])
    from oncorl.v2rl.learners import load_learner

    k = (pid, seed)
    if k not in _W["learners"]:
        _W["learners"][k] = load_learner(ROOT / V1_RUNS[pid] / f"seed_{seed}" / "best.pt")
    return RecordingPolicy(_W["learners"][k], f"{pid}/seed_{seed}")


def _key(task) -> EpisodeKey:
    exp = _W["exp"]
    if task["purpose"] == "verify":
        if task["set"] == "v1":
            keys = report_keys(exp, task["noise"])
            k = [x for x in keys if x.draw.patient_id == task["patient_id"] and x.anc_set == task["anc"]]
            assert len(k) == 1
            return k[0]
        if task["set"] == "s22_validation":
            from oncorl.v2rl.contrib.bayeslex import patients as P
        else:
            from oncorl.v2rl.contrib.extbench import patients as P
        name = "heldout" if task["set"] == "s21_heldout" else "validation"
        return P.keys(exp, name, task["noise"])[task["idx"]]
    d = pop.draw_patient(exp.cohort_master_seed, DEMO_COHORT, DEMO_INDEX, task["index"])
    return EpisodeKey(d, task["anc"], task["noise"], exp.eval.noise_replicate)


def _g4(x: float) -> float:
    return float(f"{x:.4g}")


def _g6(x: float) -> float:
    return float(f"{x:.6g}")


def _validate(env: TracingEnv, out: dict, visits: list[dict], noise: str) -> list[str]:
    """Every displayed quantity re-derived from the trace and the event logs, against the environment's outcome."""
    s, err = env.spec, []
    tr = np.array(env.trace)
    t, anc, sld = tr[:, 0], tr[:, 1], tr[:, 2]
    n = int(round(s.evaluation_day / DT_DAYS)) + 1
    if len(t) != n or not np.allclose(t, np.arange(n) * DT_DAYS, atol=1e-9):
        err.append("trace grid")
    if not np.all(np.isfinite(tr)):
        err.append("non-finite trace value")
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
        if v["hold_reason"] not in REASON:
            err.append(f"visit {i}: unknown hold reason {v['hold_reason']!r}")
        if not (0.0 <= v["dose"] <= s.max_dose) or not math.isfinite(v["request"]):
            err.append(f"visit {i}: dose outside [0, max]")
        if v["held"] != (v["dose"] == 0.0):
            err.append(f"visit {i}: held flag")
        if v["hold_reason"] == "anc_below_threshold" and not v["anc_visit_measured"] < s.anc_hold_threshold:
            err.append(f"visit {i}: mandatory hold with measured ANC >= threshold")
        if v["hold_reason"] is None and v["anc_visit_measured"] < s.anc_hold_threshold:
            err.append(f"visit {i}: dose given with measured ANC below the hold threshold")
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
        if lab.day > s.evaluation_day + 1e-9:
            err.append("lab after the outcome day")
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


def _belief_display(rec: dict) -> dict:
    """Belief features of one decision in display units (exact inverse of the scaling in ``bayeslex.belief``)."""
    from oncorl.v2rl.contrib.bayeslex.belief import FEATURES, REF_DOSES

    f = [float(rec[k]) for k in FEATURES]
    return {"raw": [_g6(x) for x in f],
            "ref_doses": list(REF_DOSES),
            "nadir_ref": [_g4(math.exp(3.0 * f[i])) for i in range(4)],         # x1e9/L, posterior mean of ln
            "severe_ref": [round(7.0 * f[4 + i], 3) for i in range(4)],          # days in the next course
            "sd_ln_nadir_100": round(3.0 * f[8], 4),
            "p_tolerant": round(f[11], 4), "tumour_resp": round(f[12], 4),
            "dsn_past": round(10.0 * f[13], 3), "budget_left": round(10.0 * f[14], 3),
            "ess_frac": _g4(f[15])}


def run_task(task: dict) -> dict:
    exp = _W["exp"]
    key = _key(task)
    pol = build(task["policy"], task.get("seed"))
    env = TracingEnv(exp.env, exp.reward)
    t0 = time.perf_counter()
    out, visits, preds = rollout(env, pol, key, exp)
    wall = time.perf_counter() - t0
    recs = list(getattr(pol, "records", None) or [])
    res = {"task": task, "patient_id": key.draw.patient_id, "anc_set": key.anc_set, "noise": key.noise_level,
           "spawn_key": list(key.draw.spawn_key), "wall_s": wall,
           "outcome": {k: out[k] for k in ("tumour_control", "log_ratio_d189", "pct_change_d189", "dsn_days",
                                            "longest_severe_run_days", "prolonged_severe", "anc_nadir", "cum_dose",
                                            "n_doses", "forced_holds", "requested_holds", "dsn_exceeds_kappa",
                                            "n_visits")},
           "errors": _validate(env, out, visits, task["noise"])}
    if task["purpose"] == "verify":
        res["visits"] = [{**{k: v[k] for k in ("visit_day", "request", "dose", "hold_reason", "anc_visit_measured",
                                              "severe_days")},
                          **({k: float(x) for k, x in recs[i].items() if isinstance(x, (int, float, np.number))}
                             if i < len(recs) else {}),
                          **({"pred_ln_nadir": preds[i][0], "pred_sev": preds[i][1]} if preds[i] else {})}
                         for i, v in enumerate(visits)]
        return res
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
        if POLICIES[task["policy"]]["bayes"]:
            if len(recs) != len(visits):
                res["errors"].append("belief records do not match the visits")
            else:
                row["belief"] = _belief_display(recs[i])
                if not math.isclose(recs[i]["request_policy"], v["request"], rel_tol=1e-12, abs_tol=1e-12):
                    res["errors"].append(f"visit {i}: recorded belief decision != executed request")
            if preds[i] is not None:
                end = visits[i + 1]["visit_day"] if i + 1 < len(visits) else exp.env.evaluation_day
                j0, j1 = int(round(v["visit_day"] / DT_DAYS)), int(round(end / DT_DAYS))
                row["pred_exec"] = {"nadir": _g4(math.exp(preds[i][0])), "severe_days": round(preds[i][1], 3),
                                    "course_nadir_true": _g4(float(tr[j0 + 1: j1 + 1, 1].min()))}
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
    si = res["episode"]["severe_intervals"]
    if not math.isclose(sum(b - a for a, b in si), out["dsn_days"], abs_tol=1e-9):
        res["errors"].append("severe intervals do not sum to DSN")
    if not math.isclose(max([b - a for a, b in si], default=0.0), out["longest_severe_run_days"], abs_tol=1e-9):
        res["errors"].append("longest severe interval != longest severe run")
    return res


# --------------------------------------------------------------------------------------------- provenance
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def checkpoints(pid: str) -> dict:
    """Checkpoint path and SHA-256 of every seed (verified against the frozen manifest where one exists)."""
    m = POLICIES[pid]
    if m["tier"] == "final":
        if pid == "rule_opt":
            from oncorl.v2rl.contrib.extbench.rules import comparator_group

            if comparator_group() != RULE_OPT_GROUP:
                raise SystemExit(f"comparator rule {comparator_group()} != {RULE_OPT_GROUP}")
            return {"-": {"rule": RULE_OPT_GROUP, "source": "results/studies/root_cause/rules/selected_rules.csv",
                          "source_sha256": _sha(ROOT / "results/studies/root_cause/rules/selected_rules.csv")}}
        reg = json.loads((ROOT / S22_PREREG).read_text())
        out = {}
        for s in SEEDS:
            sp = reg["arms"][f"{m['arm']}/seed_{s}"]
            p = Path(sp["run"]) / sp["ckpt"] if sp["kind"] == "bayeslex" else Path(sp["run"]) / (
                f"{sp['ckpt']}.pt" if sp["ckpt"] in ("best", "last") else f"snapshots/{sp['ckpt']}.pt")
            h = _sha(ROOT / p)
            if h != sp["checkpoint_sha256"]:
                raise SystemExit(f"{pid} seed {s}: checkpoint {p} does not match the frozen pre-registration")
            cfg = sp.get("config")
            out[str(s)] = {"checkpoint": str(p), "sha256": h, "spec": {k: v for k, v in sp.items()
                                                                       if k != "checkpoint_sha256"},
                           "config": cfg, "config_sha256": _sha(ROOT / cfg) if cfg else None,
                           "matches_preregistration": True}
        if m["arm"] in ("BLX", "BTD3", "TD3n"):  # cross-check the selection table
            import pandas as pd

            ch = pd.read_csv(ROOT / S22_CHOICES)
            for s in SEEDS:
                r = ch[(ch.arm == m["arm"]) & (ch.seed == s)].iloc[0]
                ep = int(r.pls_episode if r.native == "pls" else r.historical_episode)
                if not out[str(s)]["checkpoint"].endswith(f"ep_{ep:04d}.pt"):
                    raise SystemExit(f"{pid} seed {s}: checkpoint does not match {S22_CHOICES}")
                out[str(s)]["selection_rule"] = r.native
        return out
    if m["tier"] == "external":
        from oncorl.v2rl.contrib.extbench import arms as XA

        out = {}
        for sp in XA.specs(m["arm"]):
            s = str(sp["seed"]) if m["seeded"] else "-"
            if sp["kind"] == "rtd3":
                p = Path(sp["run"]) / f"{sp['ckpt']}.pt"
                out[s] = {"checkpoint": str(p), "sha256": _sha(ROOT / p), "spec": sp}
            else:
                art = []
                if sp["kind"] == "mcts":
                    from oncorl.v2rl.contrib.extbench.mcts import table_path

                    pp = sp["params"]
                    art = [table_path(pp["objective"], pp.get("mu", 0.0), int(pp["offline_episodes"]))]
                elif sp["params"]["variant"] == "nominal":
                    art = [Path("results/studies/external_benchmark/optctrl/nominal_plan_B10.npy")]
                else:
                    art = [Path("results/studies/external_benchmark/optctrl/ntnoc_library_train200_250_B10.csv")]
                out[s] = {"spec": sp, "artifacts": {str(a): _sha(ROOT / a) for a in art}}
        out["_choices"] = {"path": "results/studies/external_benchmark/stage2/choices.json",
                           "sha256": _sha(ROOT / "results/studies/external_benchmark/stage2/choices.json")}
        return out
    if pid == "rule_anc":
        return {"-": {"source": TUNED, "key": RULE_ANC_KEY, "sha256": _sha(ROOT / TUNED),
                      "spec": json.loads((ROOT / TUNED).read_text())[RULE_ANC_KEY]}}
    return {str(s): {"checkpoint": f"{V1_RUNS[pid]}/seed_{s}/best.pt",
                     "sha256": _sha(ROOT / V1_RUNS[pid] / f"seed_{s}" / "best.pt"),
                     "config_sha256": _sha(ROOT / V1_RUNS[pid] / f"seed_{s}" / "config.yaml")} for s in SEEDS}


def source_hashes() -> dict:
    pats = ["src/oncorl/v2rl/*.py", "src/oncorl/pmx/*.py", "src/oncorl/v2rl/contrib/bayeslex/*.py",
            "src/oncorl/v2rl/contrib/anc_first/*.py", "src/oncorl/v2rl/contrib/lexmarl/*.py",
            "src/oncorl/v2rl/contrib/extbench/*.py", "src/oncorl/v2rl/contrib/rootcause/*.py"]
    files = sorted({p for pat in pats for p in ROOT.glob(pat)})
    return {str(p.relative_to(ROOT)): _sha(p) for p in files}


def simulator_info(exp) -> dict:
    return {"environment": "oncorl.v2rl.env.DosingEnv (unchanged)", "config": CFG, "config_sha256": _sha(ROOT / CFG),
            "interval_days": DT_DAYS, "evaluation_day": exp.env.evaluation_day, "horizon_days": exp.env.horizon_days,
            "cycle_days": exp.env.cycle_days, "hold_days": exp.env.hold_days, "max_dose_mg_m2": exp.env.max_dose,
            "min_administered_dose_mg_m2": exp.env.min_administered_dose,
            "mandatory_hold_anc": exp.env.anc_hold_threshold, "severe_anc": exp.reward.severe_anc,
            "kappa_days": exp.reward.kappa_days, "lab_days_after_visit": list(exp.env.lab_days_after_visit),
            "ozawa_circ0": exp.env.ozawa_circ0, "anc_models": list(ANC_SETS),
            "noise": {"levels": list(NOISE), "master_seed": exp.noise.master_seed,
                      "replicate": exp.eval.noise_replicate}}


# --------------------------------------------------------------------------------------------- patients
def patient_labels_v1(ref: dict) -> tuple[dict, dict]:
    """The v1 tertile labels (clean, fixed-100 reference; validation 100-199 cut points). Kept for compatibility."""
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
    meta = {"definition": "v1 tertile labels: simulated under a fixed 100 mg/m2 dose at every visit (clean labs); "
                          "tertile cut points of the same quantities on research validation patients 100-199. "
                          "These are NOT the S22 sensitive/tolerant definition.",
            "source": LABEL_EVAL, "source_sha256": _sha(ROOT / LABEL_EVAL), "cut_points": cut, "policy_input": False}
    return labels, meta


def select_patients(pool, exp) -> dict:
    """The v1 selection, unchanged: pool -> fixed-100 reference (clean) -> tumour-sensitivity strata -> 12 draws.
    Then the S22-definition toxicity labels on every demo scenario (fixed 100 under clean and medium)."""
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
    rtasks = [{"purpose": "reference", "index": ix, "anc": k, "noise": "clean", "policy": "fixed100", "seed": None}
              for ix in pool_ix for k in ANC_SETS]
    rres = pool.map(run_task, rtasks, chunksize=4)
    ref = {f"{r['task']['index']}|{r['task']['anc']}": r["outcome"] for r in rres}
    labels_v1, label_meta = patient_labels_v1(ref)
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
    # S22 toxicity susceptibility on the demo scenarios (same episode key: patient, ANC model, noise)
    ltasks = [{"purpose": "reference", "index": ix, "anc": k, "noise": nz, "policy": "fixed100", "seed": None}
              for ix in valid for k in ANC_SETS for nz in NOISE]
    lres = pool.map(run_task, ltasks, chunksize=4)
    if any(r["errors"] for r in rres + lres):
        raise SystemExit("reference-schedule validation failed")
    tox = {(r["task"]["index"], r["task"]["anc"], r["task"]["noise"]): r["outcome"] for r in lres}
    patients = []
    for n_, ix in enumerate(valid):
        d = pop.draw_patient(exp.cohort_master_seed, DEMO_COHORT, DEMO_INDEX, ix)
        scen = {}
        for k in ANC_SETS:
            for nz in NOISE:
                o = tox[(ix, k, nz)]
                scen[f"{k}|{nz}"] = {"ref_dsn_days": o["dsn_days"], "ref_tumour_control": o["tumour_control"],
                                     "ref_pct_change_d189": o["pct_change_d189"],
                                     "ref_longest_severe_run_days": o["longest_severe_run_days"],
                                     "ref_forced_holds": o["forced_holds"], "ref_n_doses": o["n_doses"],
                                     "toxicity": "sensitive" if o["dsn_days"] > SENSITIVE_DSN else "tolerant"}
        patients.append({"id": f"P{n_ + 1:02d}", "patient_id": d.patient_id, "index": ix,
                         "spawn_key": list(d.spawn_key), "tumour_response": stratum[ix][1],
                         "mean_ref_tumour_control_clean": stratum[ix][0], "scenarios": scen,
                         "labels": {k: labels_v1[f"{ix}|{k}"] for k in ANC_SETS}})
    label_meta["patient_stratum"] = {str(ix): {"mean_fixed100_tumour_control": stratum[ix][0],
                                               "tumour_sensitivity": stratum[ix][1]} for ix in valid}
    label_meta["pool"] = {"draws": len(pool_ix), "excluded_draws": excluded, "per_stratum_available": {
        st: sum(stratum[ix][1] == st for ix in pool_ix) for st in STRATA}}
    return {"patients": patients, "label_meta": label_meta, "valid": valid, "excluded": excluded}


def patients_digest(patients: list[dict]) -> str:
    return hashlib.sha256(json.dumps([(p["id"], p["patient_id"], p["index"], p["spawn_key"]) for p in patients])
                          .encode()).hexdigest()


# --------------------------------------------------------------------------------------------- reproduction
def _close(a, b, rel=2e-5, absol=1e-6) -> bool:
    if a is None or b is None or (isinstance(b, float) and math.isnan(b)):
        return (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (
            isinstance(b, float) and math.isnan(b)))
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=absol)


TIMING = re.compile(r"(_s|_ms|_sec|seconds|wall|time)$")
OUT_COLS = ("tumour_control", "dsn_days", "cum_dose", "n_doses", "forced_holds", "requested_holds", "anc_nadir",
            "longest_severe_run_days")


def verify_tasks(pids: list[str]) -> list[dict]:
    t = []
    for pid in pids:
        m = POLICIES[pid]
        seed = 0 if m["seeded"] else None
        for nz in NOISE:
            if m["tier"] == "final":
                t += [{"purpose": "verify", "set": "s22_validation", "idx": i, "anc": None, "noise": nz,
                       "policy": pid, "seed": seed} for i in range(VERIFY_PATIENTS * len(ANC_SETS))]
            elif m["tier"] == "external":
                if (ROOT / S21_EVAL / m["arm"] / f"validation_{nz}").exists():
                    t += [{"purpose": "verify", "set": "s21_validation", "idx": i, "anc": None, "noise": nz,
                           "policy": pid, "seed": seed} for i in range(VERIFY_PATIENTS * len(ANC_SETS))]
                elif nz == "medium":  # tree search was only ever evaluated on the S21 held-out cohort (index 11):
                    # re-run its first two saved episodes as a loader check only (nothing is selected from them)
                    t += [{"purpose": "verify", "set": "s21_heldout", "idx": i, "anc": None, "noise": nz,
                           "policy": pid, "seed": seed} for i in range(HELDOUT_CHECK)]
            else:
                t += [{"purpose": "verify", "set": "v1", "patient_id": f"validation-{100 + j:05d}", "anc": k,
                       "noise": nz, "policy": pid, "seed": seed} for j in range(5) for k in ANC_SETS]
    return t


def check_reproduction(vres: list[dict]) -> dict:
    """Compare re-run research episodes with their saved evaluation rows (and per-visit records where saved)."""
    import pandas as pd

    cache: dict = {}

    def table(path, kind):
        if path not in cache:
            p = ROOT / path
            cache[path] = (pd.read_csv(p, low_memory=False) if p.exists() else None) if kind == "csv" else \
                (pd.read_csv(p, low_memory=False) if p.exists() else None)
        return cache[path]

    summary: dict = {}
    mism = []
    for r in vres:
        tk = r["task"]
        pid, m = tk["policy"], POLICIES[tk["policy"]]
        seed = tk["seed"]
        if tk["set"] == "v1":
            sv = table(V1_SAVED_EVAL, "csv")
            sv = sv[(sv.source == "report") & (sv.ckpt.fillna("").isin(["best", ""]))]
            g = V1_SAVED_GROUPS[pid]
            pol = g if pid == "rule_anc" else f"{g}/seed_0"
            row = sv[(sv.group == g) & (sv.policy == pol) & (sv.patient_id == r["patient_id"]) &
                     (sv.anc_set == tk["anc"]) & (sv.noise == tk["noise"])]
            src, vrows = V1_SAVED_EVAL, None
        else:
            arm = RULE_OPT_GROUP if pid == "rule_opt" else m["arm"]
            base = S22_EVAL if tk["set"] == "s22_validation" else S21_EVAL
            if seed is None:  # deterministic: the saved shard carries the spec's seed (-1, or the planner seed 0)
                from oncorl.v2rl.contrib.extbench import arms as XA

                seed = XA.specs(m["arm"])[0]["seed"] if m["tier"] == "external" else -1
            part = "heldout" if tk["set"] == "s21_heldout" else "validation"
            d = f"{base}/{arm}/{part}_{tk['noise']}/seed_{seed}"
            ep = table(f"{d}/episodes.csv", "csv")
            row = ep[(ep.patient_id == r["patient_id"]) & (ep.anc_set == r["anc_set"])] if ep is not None else []
            src = d
            vt = table(f"{d}/visits.csv.gz", "visits")
            vrows = None if vt is None else vt[(vt.patient_id == r["patient_id"]) & (vt.anc_set == r["anc_set"])]
        if len(row) != 1:
            raise SystemExit(f"saved evaluation row not unique for {tk} in {src}")
        row = row.iloc[0]
        n_cmp = 0
        for k in OUT_COLS:
            if k in row and not _close(r["outcome"][k], row[k]):
                mism.append((pid, tk.get("noise"), r["patient_id"], k, float(row[k]), r["outcome"][k]))
            n_cmp += int(k in row)
        nv = 0
        if vrows is not None and len(vrows):
            vrows = vrows.sort_values("visit")
            if len(vrows) != len(r["visits"]):
                mism.append((pid, r["patient_id"], "n_visits", len(vrows), len(r["visits"])))
            for (_, sv_), mv in zip(vrows.iterrows(), r["visits"]):
                for k, x in mv.items():
                    if TIMING.search(k):  # wall-clock diagnostics (e.g. planning seconds) are not reproducible
                        continue
                    if k == "hold_reason":
                        a = None if (isinstance(sv_[k], float) and math.isnan(sv_[k])) else sv_[k]
                        if a != x:
                            mism.append((pid, r["patient_id"], k, a, x))
                    elif k in sv_ and not _close(x, sv_[k], rel=2e-5, absol=2e-6):
                        mism.append((pid, r["patient_id"], k, float(sv_[k]), x))
                    nv += int(k in sv_)
        if r["errors"]:
            mism.append((pid, r["patient_id"], "validation", r["errors"]))
        s = summary.setdefault(pid, {"sources": [], "episodes": 0, "outcome_values": 0, "visit_values": 0})
        if src not in s["sources"]:
            s["sources"].append(src)
        if tk["set"] == "s21_heldout":
            s["note"] = ("S21 held-out cohort 11 episodes re-run as a loader reproduction check only; showcase "
                         "patients are never selected from any research cohort")
        s["episodes"] += 1
        s["outcome_values"] += n_cmp
        s["visit_values"] += nv
    if mism:
        raise SystemExit(f"re-run research episodes do not reproduce the saved evaluation: {mism[:8]}")
    return summary


def compare_v1(dres: list[dict], patients: list[dict]) -> dict:
    """Every regenerated earlier-tier episode must equal the v1 cache episode (same rounding, same fields)."""
    v1 = json.load(gzip.open(ROOT / V1_CACHE))
    v1p = {p["id"]: (p["patient_id"], p["index"]) for p in v1["patients"]}
    if v1p != {p["id"]: (p["patient_id"], p["index"]) for p in patients}:
        raise SystemExit("the showcase patients differ from the v1 cache")
    n, bad = 0, []
    for r in dres:
        tk = r["task"]
        if POLICIES[tk["policy"]]["tier"] != "earlier":
            continue
        pid = next(p["id"] for p in patients if p["index"] == tk["index"])
        seed = "-" if tk["seed"] is None else str(tk["seed"])
        old = v1["episodes"].get(f"{pid}|{tk['anc']}|{tk['noise']}|{V1_ID[tk['policy']]}|{seed}")
        new = {**r["episode"], "outcome": r["outcome"]}
        n += 1
        if old is None or json.dumps(old, sort_keys=True) != json.dumps(new, sort_keys=True):
            bad.append((pid, tk["anc"], tk["noise"], tk["policy"], seed))
    if bad:
        raise SystemExit(f"{len(bad)} regenerated episodes differ from the v1 cache: {bad[:5]}")
    return {"v1_cache": V1_CACHE, "v1_cache_sha256": _sha(ROOT / V1_CACHE), "episodes_identical": n}


# --------------------------------------------------------------------------------------------- writing
def write_json_gz(path: Path, obj) -> tuple[int, int]:
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:  # mtime 0 and no file name in the header: byte-reproducible output
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as gz:
            gz.write(raw)
    return len(raw), path.stat().st_size


def write_policy(out: Path, pid: str, dres: list[dict], patients: list[dict], sel: dict, exp, ckpts: dict,
                 verification: dict) -> dict:
    by_shard: dict = {}
    for r in dres:
        tk = r["task"]
        if tk["policy"] != pid:
            continue
        p = next(p for p in patients if p["index"] == tk["index"])
        if r["patient_id"] != p["patient_id"]:
            raise SystemExit(f"patient identity mismatch for {tk}")
        seed = "-" if tk["seed"] is None else str(tk["seed"])
        ep = {**r["episode"], "outcome": r["outcome"],
              "meta": {"patient_id": p["patient_id"], "seed": seed,
                       "checkpoint_sha256": ckpts.get(seed, {}).get("sha256")}}
        sh = by_shard.setdefault((tk["anc"], tk["noise"]), {})
        k = f"{p['id']}|{tk['anc']}|{tk['noise']}|{pid}|{seed}"
        if k in sh:
            raise SystemExit(f"duplicate episode key {k}")
        sh[k] = ep
    shards = {}
    cohort = {"generator": "oncorl.pmx.population.draw_patient", "master_seed": exp.cohort_master_seed,
              "name": DEMO_COHORT, "index": DEMO_INDEX}
    for (anc, nz), eps in sorted(by_shard.items()):
        rel = f"episodes/{pid}/{anc}__{nz}.json.gz"
        obj = {"schema_version": 1, "shard_format": 2, "policy": pid, "anc_model": anc, "noise": nz,
               "cohort": cohort, "patients_sha256": patients_digest(patients),
               "patients": [{"id": p["id"], "patient_id": p["patient_id"], "index": p["index"]} for p in patients],
               "grid_days": DT_DAYS, "n_grid": int(round(exp.env.evaluation_day / DT_DAYS)) + 1,
               "episodes": dict(sorted(eps.items()))}
        raw, gz = write_json_gz(out / rel, obj)
        seeds = sorted({k.rsplit("|", 1)[1] for k in eps})
        shards[f"{anc}|{nz}"] = {"file": rel, "sha256": _sha(out / rel), "bytes": gz, "raw_bytes": raw,
                                 "episodes": len(eps), "seeds": seeds,
                                 "patients": sorted({k.split("|", 1)[0] for k in eps})}
    prov = {"policy": pid, "meta": POLICIES[pid], "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"), "git_head": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "src", "configs")),
            "export_script_sha256": _sha(Path(__file__)), "patients_sha256": patients_digest(patients),
            "cohort": cohort, "simulator": simulator_info(exp), "checkpoints": ckpts, "verification": verification,
            "validation": {"episodes": sum(s["episodes"] for s in shards.values()), "errors": 0,
                           "checks": "_validate (outcome re-derivation, doses, holds, spacing, labs, scans, finite "
                                     "trace) + severe-interval sums + identical baselines across strategies"},
            "shards": shards}
    (out / "episodes" / pid / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    return prov


def write_manifest(out: Path, sel: dict | None = None) -> dict:
    """Assemble data/manifest.json from the shared patient file and every policy's provenance (compatibility
    checked: same patients, cohort, simulator configuration and grid for every policy)."""
    pfile = out / "patients.json"
    shared = json.loads(pfile.read_text())
    digest = shared["patients_sha256"]
    policies, total, size = {}, 0, 0
    sim0 = None
    for pid in POLICIES:
        f = out / "episodes" / pid / "provenance.json"
        if not f.exists():
            continue
        pv = json.loads(f.read_text())
        if pv["patients_sha256"] != digest:
            raise SystemExit(f"{pid}: exported for different patients; re-export it")
        if sim0 is None:
            sim0 = pv["simulator"]
        elif {k: v for k, v in pv["simulator"].items() if k != "config_sha256"} != \
                {k: v for k, v in sim0.items() if k != "config_sha256"} or pv["simulator"]["config_sha256"] != \
                sim0["config_sha256"]:
            raise SystemExit(f"{pid}: simulator configuration differs from the other policies")
        for s in pv["shards"].values():
            if _sha(out / s["file"]) != s["sha256"]:
                raise SystemExit(f"{s['file']}: checksum mismatch")
            total += s["episodes"]
            size += s["bytes"]
        policies[pid] = {**POLICIES[pid], "category_label": CATEGORIES[POLICIES[pid]["category"]],
                         "shards": pv["shards"], "exported_at": pv["exported_at"], "git_head": pv["git_head"],
                         "verification": pv["verification"],
                         "checkpoints": {s: {k: c.get(k) for k in ("checkpoint", "sha256", "rule") if k in c}
                                         for s, c in pv["checkpoints"].items() if not s.startswith("_")}}
    man = {"schema_version": 2, "title": "OncoRL showcase data (research simulation only; synthetic patients)",
           "key_format": "patient|anc_model|noise|policy|seed  (seed '-' for deterministic strategies)",
           "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "units": {"day": "days since the first visit", "anc": "1e9 cells/L",
                     "sld": "mm (sum of target-lesion diameters)", "dose": "mg/m2", "grid_days": DT_DAYS},
           "definitions": {
               "tumour_control": "-ln(SLD(day 189) / SLD(day 0)), true SLD (sum of lesion diameters)",
               "pct_change_d189": "100 x (SLD(day 189) / SLD(day 0) - 1)",
               "dsn_days": "days with true ANC < 0.5 x1e9/L over days 0-189; 6-hour interval (k, k+1] counts when "
                           "the ANC at its end is below the threshold",
               "severe_intervals": "[start, end) day ranges made of the counted 6-hour intervals; they sum to dsn_days",
               "longest_severe_run_days": "longest continuous run of counted 6-hour intervals",
               "mandatory_hold": "measured pre-dose ANC < 1.5 x1e9/L at a visit: the environment withholds the dose; "
                                 "next visit in 7 days",
               "requested_hold": "the strategy requested less than 5 mg/m2 (the minimum administered dose): treated "
                                 "as a hold; next visit in 7 days",
               "given": "dose administered; the next visit is 21 days later (the last course runs to day 189)",
               "toxicity_budget": "10 cumulative severe-neutropenia days over 189 days (research budget; not a "
                                  "clinical threshold)",
               "sensitive": "more than 10 severe-neutropenia days under 100 mg/m2 at every visit on the same "
                            "patient, ANC model and observation condition (S22 subgroup definition)",
               "belief": "Bayesian arms only: the 16 belief features the policy used at that decision, computed by "
                         "the causal particle filter from measurements dated on or before the visit; nadir_ref and "
                         "severe_ref are posterior means of the next course's lowest ANC (geometric: exp of the "
                         "mean log) and severe days at the reference doses 25/50/75/100 mg/m2; sd_ln_nadir_100 is "
                         "the posterior sd of ln nadir at 100 mg/m2 only",
               "pred_exec": "Bayesian arms only: the posterior predictive (from the belief at that decision) of the "
                            "course's lowest ANC and severe days under the dose actually administered, with the "
                            "simulated true lowest ANC of that course (scoring only; never a policy input)"},
           "anc_models": {"hansson_2010": "Hansson 2010", "friberg_2002": "Friberg 2002", "kloft_2006": "Kloft 2006",
                          "ozawa_2007": "Ozawa 2007"},
           "noise_levels": {"clean": "exact measurements on the simulated lab and scan schedule",
                            "medium": "noisy labs (log-normal sd 0.20) and scans (sd 0.205); 10% of interim labs and "
                                      "5% of scheduled scans missing (the primary research setting)"},
           "categories": CATEGORIES, "seeds": [str(s) for s in SEEDS],
           "cohort": shared["cohort"], "patients_sha256": digest, "patients": shared["patients"],
           "label_meta": shared["label_meta"], "default_patient": shared["default_patient"],
           "baselines": shared["baselines"],
           "simulator": sim0, "policies": policies,
           "totals": {"episodes": total, "compressed_bytes": size}}
    (out / "manifest.json").write_text(json.dumps(man, separators=(",", ":"), allow_nan=False))
    return man


def default_patient(patients: list[dict]) -> dict:
    """Policy-independent: the first patient by draw index who is toxicity-sensitive (S22 definition) under the
    default setting (Hansson 2010, medium noise)."""
    for p in patients:
        if p["scenarios"]["hansson_2010|medium"]["toxicity"] == "sensitive":
            return {"id": p["id"], "rule": "first patient by draw index who is toxicity-sensitive (S22 definition) "
                                           "under Hansson 2010, medium noise; no strategy outcome is used"}
    return {"id": patients[0]["id"], "rule": "no sensitive patient; first patient by draw index"}


# --------------------------------------------------------------------------------------------- main
def _cost(task: dict) -> int:
    """Schedule the slowest rollouts first (tree search, then the Bayesian filter); order does not affect results."""
    p = task["policy"]
    return 0 if p.startswith("mcts") else 1 if p in POLICIES and POLICIES[p]["bayes"] else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tier", action="append", choices=TIERS, help="policy tiers to export (repeatable)")
    ap.add_argument("--policies", default="", help="comma-separated policy ids (overrides --tier)")
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    if a.manifest_only:
        man = write_manifest(out)
        print(f"manifest: {len(man['policies'])} policies, {man['totals']['episodes']} episodes, "
              f"{man['totals']['compressed_bytes'] / 1e6:.2f} MB")
        return
    pids = [p for p in a.policies.split(",") if p] or [p for p in POLICIES if POLICIES[p]["tier"] in (a.tier or [])]
    if not pids or any(p not in POLICIES for p in pids):
        raise SystemExit(f"choose policies from {list(POLICIES)} or a --tier")
    t0 = time.time()
    if DEMO_INDEX in RESEARCH_TEST_INDICES or DEMO_INDEX in USED_INDICES:
        raise SystemExit("demo cohort index collides with a research cohort")
    exp = load_experiment(ROOT / CFG)
    ckpts = {pid: checkpoints(pid) for pid in pids}  # verified before any rollout
    print("checkpoints verified:", {p: len([s for s in c if not s.startswith("_")]) for p, c in ckpts.items()},
          flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=_worker_init) as pool:
        sel = select_patients(pool, exp)
        patients = sel["patients"]
        print("selected draws:", {p["id"]: (p["index"], p["tumour_response"]) for p in patients}, flush=True)
        vt = verify_tasks(pids)
        vres = pool.map(run_task, sorted(vt, key=_cost), chunksize=1)
        verification = check_reproduction(vres)
        print(f"reproduction: {len(vres)} saved research episodes reproduced", verification, flush=True)
        dtasks = [{"purpose": "demo", "index": p["index"], "anc": k, "noise": nz, "policy": pid, "seed": s}
                  for pid in pids for p in patients for k in ANC_SETS for nz in NOISE
                  for s in (SEEDS if POLICIES[pid]["seeded"] else (None,))]
        dres = pool.map(run_task, sorted(dtasks, key=_cost), chunksize=1)
    bad = [(r["task"], r["errors"]) for r in dres if r["errors"]]
    if bad:
        raise SystemExit(f"validation failed for {len(bad)} episodes: {bad[:3]}")
    # same patient baseline for every strategy (per patient x ANC model x noise level), including earlier exports
    base = {}
    for r in dres:
        tk = r["task"]
        b = r["episode"]["baseline"]
        sig = (r["patient_id"], b["anc_true"], b["sld_true"], b["anc_lab"], b["sld_scan"],
               json.dumps(r["episode"]["labs"][0]), json.dumps(r["episode"]["scans"][0]))
        base.setdefault((tk["index"], tk["anc"], tk["noise"]), set()).add(sig)
    if any(len(v) != 1 for v in base.values()):
        raise SystemExit("strategies do not share the same patient baseline")
    baselines = {f"{i}|{k}|{n}": list(next(iter(v)))[1:5] for (i, k, n), v in base.items()}
    pfile = out / "patients.json"
    if pfile.exists():
        old = json.loads(pfile.read_text())
        if old["patients_sha256"] != patients_digest(patients):
            raise SystemExit("patient selection differs from the existing export")
        for k, v in baselines.items():
            if k in old["baselines"] and old["baselines"][k] != v:
                raise SystemExit(f"baseline of scenario {k} differs from the existing export")
        baselines = {**old["baselines"], **baselines}
    extra = {}
    if any(POLICIES[p]["tier"] == "earlier" for p in pids):
        extra["v1_comparison"] = compare_v1(dres, patients)
        print("v1 cache comparison:", extra["v1_comparison"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    shared = {"cohort": {"generator": "oncorl.pmx.population.draw_patient", "master_seed": exp.cohort_master_seed,
                         "name": DEMO_COHORT, "index": DEMO_INDEX, "ledger": "docs/research/cohort_ledger.md (10)",
                         "pool": POOL, "per_stratum": PER_STRATUM,
                         "research_test_cohorts_used": "none (indices 2, 11 and 12 are never built here)",
                         "selection": "stratified by tumour drug sensitivity under a fixed 100 mg/m2 reference "
                                      "schedule (policy-independent): the first 4 draws by index in each validation "
                                      "tertile, from the first 60 valid draws; no strategy outcome is used"},
              "patients_sha256": patients_digest(patients), "patients": patients, "label_meta": sel["label_meta"],
              "default_patient": default_patient(patients), "baselines": baselines,
              "source_sha256": source_hashes(), "environment": {"python": platform.python_version(),
                                                                "numpy": np.__version__}}
    pfile.write_text(json.dumps(shared, indent=1))
    for pid in pids:
        ver = {**verification.get(pid, {}), **({"v1": extra["v1_comparison"]} if POLICIES[pid]["tier"] == "earlier"
                                               else {})}
        if not ver:
            ver = {"note": "no saved non-test research episodes exist for this policy; not reproduced"}
        pv = write_policy(out, pid, dres, patients, sel, exp, ckpts[pid], ver)
        n = sum(s["episodes"] for s in pv["shards"].values())
        mb = sum(s["bytes"] for s in pv["shards"].values()) / 1e6
        print(f"  {pid}: {n} episodes, {mb:.2f} MB", flush=True)
    walls = {}
    for r in dres:
        walls.setdefault(r["task"]["policy"], []).append(r["wall_s"])
    print("mean episode wall time (s):", {k: round(float(np.mean(v)), 2) for k, v in walls.items()})
    man = write_manifest(out)
    print(f"wrote {out}: {len(man['policies'])} policies, {man['totals']['episodes']} episodes, "
          f"{man['totals']['compressed_bytes'] / 1e6:.2f} MB compressed; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
