"""Bayesian data assimilation + Monte Carlo tree search after Maier et al. (CPT:PSP 10:241-254, 2021).

Research only; simulated patients. FAITHFUL ADAPTATION of the paper's DA-RL-guided dosing (Algorithm 1) to the
OncoRL docetaxel simulator (``docs/research/external_benchmark_literature.md`` §A lists every published element,
code-only element and adaptation). Components:

1. **Population prior and particle filter** (paper Eq. 16-17; code ``BMEsequParticleFilter.m``). M = 1000 particles
   = training-cohort patients 500-749 x the four ANC models (prior samples of the population model; the clinic does
   not know which ANC model generated a patient). Each particle carries its own simulator state (augmented state +
   parameters) and is propagated under the doses actually executed. Weights are multiplied by the log-normal
   likelihood of every measured ANC draw (sd 0.20, the anchor ANC measurement error) and, as an extension the
   paper's model lacked, of every observed tumour scan (sd 0.205, the published scan residual). Multinomial
   resampling when ESS < M/2 (as in the code). No rejuvenation (the code's jitter is ~1e-5 relative; documented).
2. **Offline RL-guided table** (paper Eq. 11-15; code ``MCTS_Main1.m``). MCTS with UCT on grade-history states over
   virtual patients from the population (training patients 750-999 x four ANC models), uniform random rollouts to
   the end of therapy, expansion of one node per episode, running-mean backup, unvisited actions first.
   ``c_k = 3 * sqrt(sum_j gamma^j (b - a)^2)`` over the remaining nominal cycles.
3. **Online DA-RL MCTS with PUCT** (paper Eq. 19, Algorithm 1; code ``runMCTS.m``). First dose from the offline
   table; at every later visit a fresh tree rooted at the smoothed-DA grade history (posterior log-mean course
   nadirs), one posterior particle sampled per simulation, PUCT with prior probabilities from a kernel-smoothed
   Boltzmann distribution of the offline values (tau = 1) and ``c = 30 x`` the offline constant, epsilon-greedy
   (0.1) rollouts on the offline table, greedy root action.

Objectives (pre-registered, spec §4.A):

* ``grade`` (published-method fidelity): per-interval reward -1 if the course nadir grade is 0, +1 if 1-3, -2 if 4
  (CTCAE ANC thresholds 2.0/1.5/1.0/0.5), gamma = 0.5 per decision; the tumour is not in the objective.
* ``tc`` (common objective): terminal return TC - mu * max(0, DSN - B), gamma = 1, B = 10 days, mu screened on
  development patients.

Action grid: hold (0) and 25-100 mg/m2 in 5 mg/m2 steps (the paper's 5 mg/m2 resolution). Simulations use the
noise-free replica (``rootcause.fastsim``; bit-identical to DosingEnv) of each particle; the mandatory hold uses the
particle's true ANC. Model-based access: the planner knows the simulator STRUCTURE and the population distribution
(as the paper's planner knows its NLME model); it never sees the evaluation patient's parameters, true states, ANC
model, noise realisation or future measurements (it decides from ``MeasuredView`` only).
"""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path

import numba as nb
import numpy as np

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.policies import ObservedPolicy

BASE = "configs/v2rl/pilot.yaml"
TABLES = Path("results/studies/external_benchmark/mcts")
DOSES = np.array([0.0] + list(np.arange(25.0, 100.01, 5.0)))
GRADE_EDGES = (2.0, 1.5, 1.0, 0.5)
SIG_ANC, SIG_SCAN = 0.20, 0.205
PRIOR_RANGE = (500, 750)
OFFLINE_RANGE = (750, 1000)
NOMINAL_CYCLES = 8


def grade(anc: float) -> int:
    if anc >= 2.0:
        return 0
    if anc >= 1.5:
        return 1
    if anc >= 1.0:
        return 2
    if anc >= 0.5:
        return 3
    return 4


GRADE_REWARD = np.array([-1.0, 1.0, 1.0, 1.0, -2.0])


# ------------------------------------------------------------------------------------------------ numba kernels
@nb.njit(cache=True)
def sim_visit(S, P, phi, gam, ok, osl, req, horizon, eval_day, cycle, hold, max_dose, min_dose, hold_thr):
    """One visit of the DosingEnv logic from state S (mutated): true-ANC mandatory hold, minimum dose, 21-day course
    or 7-day recheck, final transition to the outcome day. Returns (interval min ANC, done, dose)."""
    vd = S[F.T] / 24.0
    if S[F.ANC0 + 4] < hold_thr:
        dose = 0.0
    elif req < min_dose:
        dose = 0.0
    else:
        dose = min(req, max_dose)
    old = S[F.MINANC]
    S[F.MINANC] = 1e9
    if dose > 0.0:
        F.administer(S, P, dose)
        wait = cycle
    else:
        wait = hold
    final = vd + wait >= horizon - 1e-9
    end = eval_day if final else vd + wait
    F.advance_days(S, P, phi, gam, ok, osl, end)
    m = S[F.MINANC]
    S[F.MINANC] = min(old, m)
    return m, final, dose


@nb.njit(cache=True)
def outcome(S, P):
    sld0 = 0.0
    sld = 0.0
    for j in range(F.N_LES):
        sld0 += P[F.P_LD0 + j]
        sld += S[F.LD0 + j]
    return -math.log(sld / sld0), S[F.SEVERE] * 0.25


@nb.njit(cache=True)
def propagate_all(SA, PA, PHI, GAM, OK, OS, dose, stops, scan_flags, out_anc, out_sld, out_min):
    """Advance every particle through one executed interval: dose (0 = hold) at the current time, then to each stop
    day (labs / scans; the last stop is the next visit). Records ANC and relative SLD at the stops and the interval
    minimum ANC."""
    M = SA.shape[0]
    for i in range(M):
        S = SA[i]
        old = S[F.MINANC]
        S[F.MINANC] = 1e9
        if dose > 0.0:
            F.administer(S, PA[i], dose)
        for j in range(stops.shape[0]):
            F.advance_days(S, PA[i], PHI[i], GAM[i], OK[i], OS[i], stops[j])
            out_anc[i, j] = S[F.ANC0 + 4]
            if scan_flags[j]:
                s0 = 0.0
                s1 = 0.0
                for k in range(F.N_LES):
                    s0 += PA[i, F.P_LD0 + k]
                    s1 += S[F.LD0 + k]
                out_sld[i, j] = s1 / s0
        out_min[i] = S[F.MINANC]
        S[F.MINANC] = min(old, out_min[i])


# ------------------------------------------------------------------------------------------------ population
_POP: dict = {}


def population(lo: int, hi: int):
    """FastPatients of training patients lo..hi-1 x the four ANC models, as stacked arrays (cached per process)."""
    key = (lo, hi)
    if key not in _POP:
        from oncorl.v2rl.data import cohort

        exp = load_experiment(BASE)
        draws = cohort("train", exp.cohort_master_seed)[lo:hi]
        fps = [F.fast_patient(d, a, exp.env.ozawa_circ0) for d in draws for a in exp.env.anc_sets]
        n_occ = max(len(fp.occ_ktr) for fp in fps)
        OK = np.zeros((len(fps), n_occ))
        OS = np.zeros((len(fps), n_occ))
        for i, fp in enumerate(fps):
            OK[i, : len(fp.occ_ktr)] = fp.occ_ktr
            OS[i, : len(fp.occ_slope)] = fp.occ_slope
        _POP[key] = (np.stack([fp.p for fp in fps]), np.stack([fp.phi for fp in fps]),
                     np.stack([fp.gam for fp in fps]), OK, OS)
    return _POP[key]


def env_consts():
    s = load_experiment(BASE).env
    return (s.horizon_days, s.evaluation_day, s.cycle_days, s.hold_days, s.max_dose, s.min_administered_dose,
            s.anc_hold_threshold)


# ------------------------------------------------------------------------------------------------ objectives
class Objective:
    """Per-decision rewards and discount of one objective (returns are computed per decision index)."""

    def __init__(self, kind: str, mu: float = 0.1, budget: float = 10.0):
        self.kind, self.mu, self.budget = kind, float(mu), float(budget)
        self.gamma = 0.5 if kind == "grade" else 1.0
        self.span = 3.0 if kind == "grade" else 1.0  # (b - a): published grade reward range / unit TC scale

    def returns(self, grades: list[int], S, P) -> np.ndarray:
        """G_k for every decision k of a simulated continuation (k relative to its first decision)."""
        n = len(grades)
        if self.kind == "grade":
            r = GRADE_REWARD[np.array(grades, dtype=np.int64)]
            G = np.zeros(n)
            acc = 0.0
            for k in range(n - 1, -1, -1):
                acc = r[k] + self.gamma * acc
                G[k] = acc
            return G
        tc, dsn = outcome(S, P)
        return np.full(n, tc - self.mu * max(0.0, dsn - self.budget))

    def c_explore(self, t_day: float, scale: float) -> float:
        remaining = max(1, int(math.ceil((168.0 - t_day) / 21.0 - 1e-9)))
        if self.kind != "grade":
            remaining = 1  # one terminal reward
        return scale * math.sqrt(sum(self.gamma ** j * self.span ** 2 for j in range(remaining)))


# ------------------------------------------------------------------------------------------------ offline table
class OfflineTable:
    """Q / N per grade-history node (tuple of interval grades since day 0)."""

    def __init__(self, objective: Objective):
        self.obj = objective
        self.Q: dict[tuple, np.ndarray] = {}
        self.N: dict[tuple, np.ndarray] = {}
        self.episodes = 0
        self._prior: dict[tuple, np.ndarray] = {}

    def greedy(self, node: tuple, rng=None, eps: float = 0.0) -> int:
        if node not in self.Q or (rng is not None and rng.random() < eps):
            return int(rng.integers(len(DOSES))) if rng is not None else int(np.argmax(np.zeros(len(DOSES))))
        q, n = self.Q[node], self.N[node]
        q = np.where(n > 0, q, -np.inf)
        return int(np.argmax(q)) if np.isfinite(q).any() else int(rng.integers(len(DOSES)) if rng else 0)

    def prior(self, node: tuple, tau: float = 1.0, n_samples: int = 1000) -> np.ndarray:
        """Kernel-smoothed Boltzmann distribution of the offline values at ``node`` evaluated on the dose grid (a
        density per mg/m2, as the code's ksdensity of 1000 samples); uniform density if the node is unknown."""
        if node in self._prior:
            return self._prior[node]
        if node not in self.Q:
            return np.full(len(DOSES), 1.0 / (DOSES[-1] - DOSES[0] + 5.0))
        q = np.where(self.N[node] > 0, self.Q[node], self.Q[node].min() if (self.N[node] > 0).any() else 0.0)
        p = np.exp((q - q.max()) / tau)
        p /= p.sum()
        mu = float(p @ DOSES)
        sd = max(float(np.sqrt(p @ (DOSES - mu) ** 2)), 2.5)
        h = 1.06 * sd * n_samples ** (-0.2)
        K = np.exp(-0.5 * ((DOSES[:, None] - DOSES[None, :]) / h) ** 2) / (h * math.sqrt(2 * math.pi))
        self._prior[node] = K @ p
        return self._prior[node]

    def train(self, n_episodes: int, seed: int = 0, log=None) -> None:
        PA, PHI, GAM, OK, OS = population(*OFFLINE_RANGE)
        consts = env_consts()
        rng = np.random.default_rng(seed)
        t0 = time.time()
        for e in range(n_episodes):
            i = int(rng.integers(PA.shape[0]))
            P = PA[i]
            S = F.init_state(P)
            node, path, grades, done, in_tree = (), [], [], False, True
            while not done:
                if in_tree and node in self.Q:
                    n = self.N[node]
                    c = self.obj.c_explore(S[F.T] / 24.0, 3.0)
                    u = self.Q[node] + c * math.sqrt(n.sum()) / (n + 1.0)
                    u = np.where(n == 0, np.inf, u)
                    best = np.flatnonzero(u == u.max())
                    a = int(best[rng.integers(len(best))])
                    path.append((node, a, len(grades)))
                elif in_tree:  # expansion: add the first out-of-tree node, act uniformly, update it
                    self.Q[node], self.N[node] = np.zeros(len(DOSES)), np.zeros(len(DOSES))
                    a = int(rng.integers(len(DOSES)))
                    path.append((node, a, len(grades)))
                    in_tree = False
                else:
                    a = int(rng.integers(len(DOSES)))
                m, done, _ = sim_visit(S, P, PHI[i], GAM[i], OK[i], OS[i], DOSES[a], *consts)
                grades.append(grade(m))
                node = node + (grades[-1],)
            G = self.obj.returns(grades, S, P)
            for nd, a, k in path:
                self.N[nd][a] += 1.0
                self.Q[nd][a] += (G[k] - self.Q[nd][a]) / self.N[nd][a]
            self.episodes += 1
            if log and (e + 1) % 20000 == 0:
                log(f"offline {self.obj.kind}: {e + 1}/{n_episodes} episodes, {len(self.Q)} nodes "
                    f"({time.time() - t0:.0f}s)")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"kind": self.obj.kind, "mu": self.obj.mu, "budget": self.obj.budget, "Q": self.Q,
                         "N": self.N, "episodes": self.episodes, "doses": DOSES.tolist()}, f)

    @classmethod
    def load(cls, path: Path) -> OfflineTable:
        with open(path, "rb") as f:
            d = pickle.load(f)
        t = cls(Objective(d["kind"], d["mu"], d["budget"]))
        t.Q, t.N, t.episodes = d["Q"], d["N"], d["episodes"]
        t._prior = {}
        return t


def table_path(kind: str, mu: float, episodes: int) -> Path:
    return TABLES / f"offline_{kind}{'' if kind == 'grade' else f'_mu{mu:g}'}_{episodes}.pkl"


_TABLES: dict = {}


def get_table(kind: str, mu: float, episodes: int) -> OfflineTable:
    key = (kind, mu, episodes)
    if key not in _TABLES:
        p = table_path(kind, mu, episodes)
        if not p.exists():
            raise FileNotFoundError(f"{p}: train the offline table first (extbench mcts-offline)")
        _TABLES[key] = OfflineTable.load(p)
    return _TABLES[key]


# ------------------------------------------------------------------------------------------------ belief
class ParticleBelief:
    """Sequential importance resampling over prior particles with full simulator states."""

    def __init__(self, rng: np.random.Generator, prior_range=PRIOR_RANGE):
        PA, PHI, GAM, OK, OS = population(*prior_range)
        self.idx = np.arange(PA.shape[0])  # particle -> prior patient row (duplicates after resampling)
        self.PA, self.PHI, self.GAM, self.OK, self.OS = PA, PHI, GAM, OK, OS
        self.S = np.stack([F.init_state(PA[i]) for i in range(PA.shape[0])])
        self.logw = np.zeros(PA.shape[0])
        self.course_min: list[np.ndarray] = []  # per executed interval: particle interval-minimum ANC
        self.rng = rng
        self.n_resample = 0
        self.ess_log: list[float] = []

    @property
    def M(self) -> int:
        return len(self.idx)

    def weights(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.weights()
        return float(1.0 / np.sum(w ** 2))

    def assimilate_baseline(self, anc0: float) -> None:
        a = np.array([self.S[i][F.ANC0 + 4] for i in range(self.M)])
        self.logw += -0.5 * ((math.log(anc0) - np.log(np.maximum(a, 1e-9))) / SIG_ANC) ** 2

    def advance(self, dose: float, stops: list[float], scan_days: set, labs: dict, scans: dict, sld0_obs: float):
        """Propagate through one executed interval and assimilate its measurements. ``labs`` = {day: measured ANC}
        (missing draws absent), ``scans`` = {day: observed SLD}."""
        st = np.array(stops, dtype=np.float64)
        flags = np.array([any(abs(s - d) < 1e-9 for d in scan_days) for s in stops])
        PA, PHI, GAM, OK, OS = (self.PA[self.idx], self.PHI[self.idx], self.GAM[self.idx], self.OK[self.idx],
                                self.OS[self.idx])
        out_anc = np.zeros((self.M, len(stops)))
        out_sld = np.ones((self.M, len(stops)))
        out_min = np.zeros(self.M)
        propagate_all(self.S, PA, PHI, GAM, OK, OS, float(dose), st, flags, out_anc, out_sld, out_min)
        self.course_min.append(out_min)
        for j, s in enumerate(stops):
            for d, v in labs.items():
                if abs(d - s) < 1e-9 and v is not None:
                    self.logw += -0.5 * ((math.log(v) - np.log(np.maximum(out_anc[:, j], 1e-9))) / SIG_ANC) ** 2
            for d, v in scans.items():
                if abs(d - s) < 1e-9 and v is not None:
                    self.logw += -0.5 * ((math.log(v / sld0_obs) - np.log(np.maximum(out_sld[:, j], 1e-9)))
                                         / SIG_SCAN) ** 2
        e = self.ess()
        self.ess_log.append(e)
        if e < self.M / 2.0:
            pick = self.rng.choice(self.M, self.M, replace=True, p=self.weights())
            self.idx = self.idx[pick]
            self.S = self.S[pick].copy()
            self.course_min = [c[pick] for c in self.course_min]
            self.logw = np.zeros(self.M)
            self.n_resample += 1

    def smoothed_grades(self) -> tuple:
        """Grade of the posterior log-mean interval nadir of every executed interval (code getsmoothDAstate.m)."""
        w = self.weights()
        return tuple(grade(math.exp(float(w @ np.log(np.maximum(c, 1e-9))))) for c in self.course_min)


# ------------------------------------------------------------------------------------------------ online search
def online_mcts(belief: ParticleBelief, root: tuple, table: OfflineTable, obj: Objective, n_sim: int,
                rng: np.random.Generator, consts, c_mult: float = 30.0, eps: float = 0.1) -> tuple[int, dict]:
    Q: dict[tuple, np.ndarray] = {}
    N: dict[tuple, np.ndarray] = {}
    w = belief.weights()
    picks = rng.choice(belief.M, n_sim, replace=True, p=w)
    t_day = belief.S[0][F.T] / 24.0
    for e in range(n_sim):
        i = int(picks[e])
        r = belief.idx[i]
        P, phi, gam, ok, osl = belief.PA[r], belief.PHI[r], belief.GAM[r], belief.OK[r], belief.OS[r]
        S = belief.S[i].copy()
        node, path, grades, done, in_tree = root, [], [], False, True
        while not done:
            if in_tree and node in Q:
                n = N[node]
                c = obj.c_explore(S[F.T] / 24.0, 3.0 * c_mult)
                u = Q[node] + c * table.prior(node) * math.sqrt(n.sum()) / (n + 1.0)
                best = np.flatnonzero(u == u.max())
                pr = table.prior(node)[best]
                a = int(best[rng.choice(len(best), p=pr / pr.sum())]) if len(best) > 1 else int(best[0])
                path.append((node, a, len(grades)))
            elif in_tree:
                Q[node], N[node] = np.zeros(len(DOSES)), np.zeros(len(DOSES))
                a = table.greedy(node, rng, eps)
                path.append((node, a, len(grades)))
                in_tree = False
            else:
                a = table.greedy(node, rng, eps)
            m, done, _ = sim_visit(S, P, phi, gam, ok, osl, DOSES[a], *consts)
            grades.append(grade(m))
            node = node + (grades[-1],)
        G = obj.returns(grades, S, P)
        for nd, a, k in path:
            N[nd][a] += 1.0
            Q[nd][a] += (G[k] - Q[nd][a]) / N[nd][a]
    q = np.where(N[root] > 0, Q[root], -np.inf)
    a = int(np.argmax(q))
    return a, {"root_q": float(q[a]), "root_visits": int(N[root][a]), "t_day": t_day}


# ------------------------------------------------------------------------------------------------ policy
class MaierMCTSPolicy(ObservedPolicy):
    """DA-RL-guided dosing (Algorithm 1) from measured information only.

    ``params``: objective ("grade" | "tc"), mu, budget, n_sim (simulations per decision), offline_episodes,
    c_mult (online PUCT multiplier, 30), eps (rollout epsilon, 0.1), mode ("darl" = DA + online MCTS, "offline" =
    the static RL-guided table only)."""

    status = "model-based planner (Bayesian DA + MCTS)"

    def __init__(self, params: dict, seed: int = 0, name: str = "MCTS"):
        self.p = dict(params)
        self.obj = Objective(self.p.get("objective", "grade"), self.p.get("mu", 0.1), self.p.get("budget", 10.0))
        self.table = get_table(self.obj.kind, self.obj.mu, int(self.p.get("offline_episodes", 100000)))
        self.seed, self.name = int(seed), name
        self.consts = env_consts()
        self.records: list[dict] = []
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(71,)))
        self.belief = None if self.p.get("mode", "darl") == "offline" else ParticleBelief(self.rng)
        self.last_visit, self.last_dose, self.used_labs, self.used_scans = None, 0.0, set(), set()
        self.offline_hist: tuple = ()
        self.records = []
        self.plan_s = 0.0

    def _assimilate(self, view) -> None:
        b = self.belief
        if self.last_visit is None:
            b.assimilate_baseline(view.baseline_anc_measured)
            return
        prev, t = self.last_visit, view.t
        executed = 0.0
        for d, x in view.doses:
            if abs(d - prev) < 1e-9:
                executed = x
        labs = {lab.day: lab.value for lab in view.labs if prev < lab.day <= t + 1e-9}
        scans = {s.day: s.sld for s in view.scans if prev < s.day <= t + 1e-9}
        stops = sorted(set([d for d in labs] + [d for d in scans] + [t]))
        b.advance(executed, stops, set(scans), labs, scans, view.baseline_sld_observed)
        self.last_dose = executed

    def act_observed(self, view):
        t0 = time.perf_counter()
        info: dict = {}
        if self.belief is None:  # static RL-guided table: state = observed grades (lowest measured draw)
            if self.last_visit is not None:
                meas = [lab.value for lab in view.labs if self.last_visit < lab.day <= view.t + 1e-9
                        and lab.value is not None]
                self.offline_hist = self.offline_hist + (grade(min(meas)) if meas else 0,)
            a = self.table.greedy(self.offline_hist)
            root = self.offline_hist
        else:
            self._assimilate(view)
            root = self.belief.smoothed_grades()
            if self.last_visit is None:
                a = self.table.greedy(root)  # first dose from the offline table (Algorithm 1, line 2)
            else:
                a, info = online_mcts(self.belief, root, self.table, self.obj, int(self.p.get("n_sim", 400)),
                                      self.rng, self.consts, float(self.p.get("c_mult", 30.0)),
                                      float(self.p.get("eps", 0.1)))
            info["ess"] = self.belief.ess_log[-1] if self.belief.ess_log else float(self.belief.M)
        self.last_visit = view.t
        dt = time.perf_counter() - t0
        self.plan_s += dt
        self.records.append({"seq_grade_hist_len": len(root), "seq_action": float(DOSES[a]),
                             "seq_plan_s": dt, **{f"seq_{k}": v for k, v in info.items()}})
        return float(DOSES[a]), None, {}

    def episode_stats(self) -> dict:
        out = {"plan_s_total": self.plan_s}
        if self.belief is not None:
            out.update(mean_ess=float(np.mean(self.belief.ess_log)) if self.belief.ess_log else float("nan"),
                       n_resample=self.belief.n_resample)
        return out
