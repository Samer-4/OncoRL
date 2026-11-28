"""Classical optimal control after Eastman, Przedborski & Kohandel (Sci Rep 11:17882, 2021), adapted to OncoRL.

Research only; simulated patients. FAITHFUL ADAPTATION of the two optimal-control comparators of the paper (its
deep double-Q agent is not reconstructed; see ``docs/research/external_benchmark_literature.md`` §C):

* ``nominal``  open-loop optimal schedule for the NOMINAL patient (all random effects zero), replayed for every
  patient. The paper's objective (bone-marrow mass minus a quadratic dose penalty, no constraint) is replaced by
  the OncoRL objective it would serve here: maximise tumour control subject to DSN <= B. Because the clinic does not
  know which of the four ANC models generated a patient, the nominal plan must satisfy DSN <= B for the nominal
  patient under EVERY ANC model. Solved by greedy maximum feasible dosing (front-loading; it matched a
  differential-evolution optimiser in every development pair, root-cause report §5) with joint feasibility.
* ``ntnoc``    nearest-neighbour trajectory optimal control: a library of optimal (privileged greedy-oracle)
  trajectories of TRAINING patients; at each visit the measured observation vector (the champion's ``base``
  features, standardised on the library) is matched to the nearest library state and that state's optimal request
  is applied. Library episodes are simulated under the training observation-noise mixture, so the matched states
  carry the measurement statistics a deployed policy sees. No evaluation-patient parameter is ever used.

Both policies receive only the visit index / measured observation at decision time.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.pmx import population as pop
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.policies import Policy

BASE = "configs/v2rl/pilot.yaml"
CACHE = Path("results/studies/external_benchmark/optctrl")
GRID = np.arange(100.0, 4.99, -0.5)


def nominal_draw() -> pop.PatientDraw:
    """The nominal (typical) patient: every random effect, lesion and occasion deviate is zero."""
    d = pop.draw_patient(pop.DEFAULT_MASTER_SEED, "train", 0, 0)
    return pop.PatientDraw(patient_id="nominal", cohort="nominal", master_seed=d.master_seed, spawn_key=(0, 0),
                           z={k: 0.0 for k in d.z}, z_lesion=tuple(0.0 for _ in d.z_lesion),
                           z_iov=tuple((0.0, 0.0) for _ in d.z_iov))


def nominal_plan(budget: float = 10.0) -> np.ndarray:
    """Greedy maximum feasible dosing with DSN <= budget for the nominal patient under all four ANC models."""
    from oncorl.v2rl.contrib.rootcause import fastsim as F

    exp = load_experiment(BASE)
    fps = [F.fast_patient(nominal_draw(), a, exp.env.ozawa_circ0) for a in exp.env.anc_sets]
    plan = np.zeros(F.MAX_VISITS)
    for k in range(F.MAX_VISITS):
        chosen = 0.0
        for d in GRID:
            plan[k] = d
            if all(F.simulate_plan(fp, plan).dsn <= budget + 1e-9 for fp in fps):
                chosen = d
                break
        plan[k] = chosen
    return plan


class NominalOCPolicy(Policy):
    status = "open-loop optimal control (nominal patient)"

    def __init__(self, plan, name: str = "OC_nominal"):
        self.plan, self.name, self.k = np.asarray(plan, float), name, 0

    def reset(self):
        self.k = 0

    def act(self, env):
        d = float(self.plan[self.k]) if self.k < len(self.plan) else 0.0
        self.k += 1
        return d, None, {}


# ------------------------------------------------------------------------------------------------ NTNOC
def _library_episode(task) -> list[dict]:
    """One library trajectory: the greedy-oracle plan of a TRAINING patient, replayed in DosingEnv under a noise
    level of the training mixture; records (measured base observation, optimal request) at every visit."""
    from oncorl.v2rl.contrib.lexmarl.selection import training_level, with_level
    from oncorl.v2rl.contrib.rootcause import fastsim as F
    from oncorl.v2rl.contrib.rootcause.oracle import greedy
    from oncorl.v2rl.data import train_keys
    from oncorl.v2rl.env import DosingEnv

    j, start, n, budget = task
    exp = load_experiment(BASE)
    key = train_keys(exp, start, n, "clean", replicate=0)[j]
    key = with_level(key, training_level(0, 900_000 + j, ("clean", "low", "medium", "high")))
    fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
    plan = greedy(fp, budget)
    env = DosingEnv(exp.env, exp.reward, layout="base")
    obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
    rows, done, k = [], False, 0
    while not done:
        req = float(plan[k]) if k < len(plan) else 0.0
        rows.append({"lib_patient": key.draw.patient_id, "anc_set": key.anc_set, "noise": key.noise_level,
                     "visit": k, "request": req, **{f"o{i}": float(v) for i, v in enumerate(obs)}})
        obs, _, done, _ = env.step(req)
        k += 1
    return rows


def build_library(start: int = 200, n_patients: int = 250, budget: float = 10.0, workers: int = 6,
                  out: Path = CACHE) -> pd.DataFrame:
    """Library over training patients ``start .. start + n_patients - 1`` x 4 ANC models (cached)."""
    f = Path(out) / f"ntnoc_library_train{start}_{n_patients}_B{budget:g}.csv"
    if f.exists():
        return pd.read_csv(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    n = n_patients * 4
    tasks = [(j, start, n_patients, budget) for j in range(n)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_library_episode, tasks, chunksize=4)
    lib = pd.DataFrame([r for rs in res for r in rs])
    lib.to_csv(f, index=False)
    return lib


class NTNOCPolicy(Policy):
    status = "nearest-neighbour trajectory optimal control"

    def __init__(self, library: pd.DataFrame, name: str = "OC_ntnoc", k: int = 1):
        cols = [c for c in library.columns if c.startswith("o") and c[1:].isdigit()]
        cols = sorted(cols, key=lambda c: int(c[1:]))
        X = library[cols].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        self.X = (X - self.mu) / self.sd
        self.y = library["request"].to_numpy(float)
        self.name, self.k = name, int(k)

    def act(self, env):
        o = (np.asarray(env.observation("base"), float) - self.mu) / self.sd
        d2 = ((self.X - o) ** 2).sum(1)
        if self.k == 1:
            i = int(np.argmin(d2))
            return float(self.y[i]), None, {"nn_dist": float(np.sqrt(d2[i]))}
        idx = np.argpartition(d2, self.k)[: self.k]
        return float(self.y[idx].mean()), None, {"nn_dist": float(np.sqrt(d2[idx].mean()))}


_LIB: dict = {}


class OptimalControlPolicy(Policy):
    """Dispatcher used by the evaluation harness: ``params = {"variant": "nominal" | "ntnoc", ...}``."""

    def __init__(self, params: dict, seed: int = 0, name: str = "OC"):
        v = params["variant"]
        if v == "nominal":
            key = ("nominal", params.get("budget", 10.0))
            if key not in _LIB:
                f = CACHE / f"nominal_plan_B{params.get('budget', 10.0):g}.npy"
                _LIB[key] = np.load(f) if f.exists() else nominal_plan(params.get("budget", 10.0))
            self.inner = NominalOCPolicy(_LIB[key], name)
        elif v == "ntnoc":
            key = ("ntnoc", params.get("start", 200), params.get("n_patients", 250), params.get("budget", 10.0))
            if key not in _LIB:
                f = CACHE / f"ntnoc_library_train{key[1]}_{key[2]}_B{key[3]:g}.csv"
                if not f.exists():
                    raise FileNotFoundError(f"{f}: build the NTNOC library first (extbench oc-library)")
                _LIB[key] = pd.read_csv(f)
            self.inner = NTNOCPolicy(_LIB[key], name, k=params.get("k", 1))
        else:
            raise ValueError(f"unknown optimal-control variant {v!r}")
        self.name = name

    def reset(self):
        self.inner.reset()

    def act(self, env):
        return self.inner.act(env)
