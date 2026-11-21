"""Population-level aggregation of the cached showcase episodes. Descriptive statistics only.

The 12 showcase patients are a deliberately selected synthetic cohort, not the held-out test population and not a
representative sample: four were chosen per tumour-sensitivity group under a fixed reference schedule. Nothing here is
a significance test, and the 96 scenarios below are repeated views of 12 patients, not 96 independent patients.

Aggregation
-----------
* **Scenario.** A scenario is one patient × ANC model × lab condition: 12 × 4 × 2 = 96 scenarios, the same for every
  strategy.
* **Seeds.** TD3 and MATD3 have five independently trained policies (seeds 0-4), giving five episodes per scenario.
  These are averaged first, so each scenario counts once for every strategy. The rule is deterministic and has exactly
  one cached episode per scenario. It is never replicated across seeds.
* **Point estimate.** The unweighted mean over the 96 scenario values. The design is balanced, so this gives equal
  weight to every patient, ANC model and lab condition. It equals the mean over patients of per-patient means.
* **Trajectories.** Every episode is cached on the same 6-hour grid (days 0, 0.25, ..., 189), so means are taken point
  by point without interpolation.
  - Tumour burden is the simulator's true SLD as a % of that scenario's day-0 SLD.
  - ANC is the true count, averaged arithmetically.
  - Severe share is the % of scenarios whose 6-hour interval ending at that time counts as severe neutropenia, using
    the export's own ``severe_intervals``. Its area equals the mean DSN.
  - Cumulative dose counts only administered doses (holds count 0; MATD3's two actor proposals are never used). It is
    a right-continuous step function that changes only on visit days.
* **Uncertainty.** A pointwise 95% percentile bootstrap (``N_BOOT`` replicates, fixed generator seed) that mirrors the
  research study's hierarchical bootstrap.
  - The 12 patients are resampled with replacement, keeping all 8 scenarios of a patient together.
  - For each learned strategy, its 5 training seeds are also resampled with replacement, independently per strategy.
  - The rule is resampled over patients only.
  - ANC models and lab conditions are fixed design conditions and are not resampled.
  - The intervals show how much these showcase averages depend on which patients and training runs were included. They
    do not generalise beyond this set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POLICIES = ("rule", "td3s", "matd3")
SERIES = ("tumour_pct", "anc", "severe_pct", "cum_dose")
# summary metric -> (outcome field, scale)
SCALARS = {"log_reduction": ("tumour_control", 1.0), "dsn_days": ("dsn_days", 1.0),
           "prolonged_pct": ("prolonged_severe", 100.0), "total_dose": ("cum_dose", 1.0)}
N_BOOT = 2000
BOOT_SEED = 20261116
LEVEL = 95.0


class PopulationError(ValueError):
    """The cached episodes do not form the balanced patient × condition × seed design the aggregation requires."""


def episode_series(e: dict, dt: float) -> dict[str, np.ndarray]:
    """One cached episode on the common 6-hour grid: the four displayed trajectories."""
    sld = np.asarray(e["sld_true"], dtype=float)
    anc = np.asarray(e["anc_true"], dtype=float)
    n = len(anc)
    if len(sld) != n:
        raise PopulationError("tumour and ANC series have different lengths")
    severe = np.zeros(n)
    for a, b in e["severe_intervals"]:  # [a, b) days; 6-hour interval k = (k dt, (k+1) dt] ends at grid point k+1
        severe[int(round(a / dt)) + 1: int(round(b / dt)) + 1] = 100.0
    given = np.zeros(n)
    for v in e["visits"]:
        j = v["day"] / dt
        if abs(j - round(j)) > 1e-9:
            raise PopulationError(f"visit day {v['day']} is not on the {dt}-day grid")
        given[int(round(j))] += v["dose"]  # administered dose only: 0 for a mandatory or requested hold
    return {"tumour_pct": 100.0 * sld / sld[0], "anc": anc, "severe_pct": severe, "cum_dose": np.cumsum(given)}


@dataclass
class Population:
    days: np.ndarray
    patients: list[str]
    conditions: list[tuple[str, str]]  # (ANC model, lab condition)
    seeds: dict[str, list[str]]
    series: dict[str, dict[str, np.ndarray]]  # policy -> name -> (patients, conditions, seeds, T)
    scalars: dict[str, dict[str, np.ndarray]]  # policy -> metric -> (patients, conditions, seeds)
    mean: dict[str, dict]  # policy -> name -> (T,) array or float
    lo: dict[str, dict]
    hi: dict[str, dict]
    seed_means: dict[str, dict[str, np.ndarray]]  # policy -> metric -> (seeds,): mean over the 96 scenarios
    replicates: dict[str, dict[str, np.ndarray]]  # policy -> metric -> (n_boot,) bootstrap means (scalars only)
    patient_draws: np.ndarray  # (n_boot, patients) resampled patient indices
    seed_draws: dict[str, np.ndarray | None]  # policy -> (n_boot, seeds) resampled seed indices; None for the rule
    n_boot: int
    boot_seed: int

    @property
    def n_patients(self) -> int:
        return len(self.patients)

    @property
    def n_scenarios(self) -> int:
        return len(self.patients) * len(self.conditions)

    def n_episodes(self, policy: str) -> int:
        return self.n_scenarios * len(self.seeds[policy])

    def cell(self, policy: str, name: str) -> np.ndarray:
        """Scenario-level values (seed episodes averaged): (patients, conditions[, T])."""
        src = self.series[policy] if name in self.series[policy] else self.scalars[policy]
        return src[name].mean(axis=2)

    def per_patient(self, policy: str, name: str) -> np.ndarray:
        """Per-patient means over that patient's 8 scenarios (and seeds): (patients[, T])."""
        return self.cell(policy, name).mean(axis=1)

    def count(self, policy: str, metric: str = "prolonged_pct") -> int:
        """Number of episodes with the flag (for ``prolonged_pct``: a severe run longer than 7 days)."""
        return int(round(float(self.scalars[policy][metric].sum()) / SCALARS[metric][1]))

    def group_means(self, policy: str, metric: str, by: str, strata: dict[str, str] | None = None) -> list[tuple]:
        """Descriptive subgroup means of a summary metric over seed-averaged scenarios: [(group, n_scenarios, mean)]."""
        c = self.cell(policy, metric)  # (patients, conditions)
        out = []
        if by == "anc":
            for a in dict.fromkeys(x[0] for x in self.conditions):
                m = [j for j, x in enumerate(self.conditions) if x[0] == a]
                out.append((a, c[:, m].size, float(c[:, m].mean())))
        elif by == "noise":
            for n in dict.fromkeys(x[1] for x in self.conditions):
                m = [j for j, x in enumerate(self.conditions) if x[1] == n]
                out.append((n, c[:, m].size, float(c[:, m].mean())))
        elif by == "patient":
            for i, p in enumerate(self.patients):
                out.append((p, c[i].size, float(c[i].mean())))
        elif by == "sensitivity":
            if strata is None:
                raise ValueError("grouping by sensitivity needs the patient strata")
            for g in ("low", "intermediate", "high"):
                m = [i for i, p in enumerate(self.patients) if strata[p] == g]
                if m:
                    out.append((g, c[m].size, float(c[m].mean())))
        else:
            raise ValueError(f"unknown grouping {by!r}")
        return out


def _weights(draws: np.ndarray, k: int) -> np.ndarray:
    """Resampled indices (n_boot, k) -> multiplicity weights summing to 1 per replicate."""
    w = np.zeros((draws.shape[0], k))
    np.add.at(w, (np.arange(draws.shape[0])[:, None], draws), 1.0)
    return w / draws.shape[1]


def aggregate(data: dict, n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED) -> Population:
    dt = float(data["units"]["grid_days"])
    patients = [p["id"] for p in data["patients"]]
    conditions = [(a, n) for a in data["anc_models"] for n in data["noise_levels"]]
    keys = [k.split("|") for k in data["episodes"]]
    seeds = {pol: sorted({k[4] for k in keys if k[3] == pol}, key=lambda s: (s != "-", int(s) if s.isdigit() else -1))
             for pol in POLICIES}
    for pol, ss in seeds.items():  # "-" = deterministic (no training seed); otherwise integer training seeds
        if not ss or not (ss == ["-"] or all(s.isdigit() for s in ss)):
            raise PopulationError(f"unexpected seed labels for {pol}: {ss}")
    expected = len(patients) * len(conditions) * sum(len(s) for s in seeds.values())
    if len(keys) != expected or any(k[3] not in POLICIES for k in keys):
        raise PopulationError(f"{len(keys)} cached episodes; a balanced design needs {expected}")
    n_t = len(data["episodes"][next(iter(data["episodes"]))]["anc_true"])
    days = np.arange(n_t) * dt
    if abs(days[-1] - 189.0) > 1e-9:
        raise PopulationError(f"grid ends at day {days[-1]}, expected 189")

    series, scalars = {}, {}
    for pol in POLICIES:
        shape = (len(patients), len(conditions), len(seeds[pol]))
        ser = {n: np.empty(shape + (n_t,)) for n in SERIES}
        sca = {m: np.empty(shape) for m in SCALARS}
        for i, p in enumerate(patients):
            for j, (a, nz) in enumerate(conditions):
                for k, s in enumerate(seeds[pol]):
                    key = f"{p}|{a}|{nz}|{pol}|{s}"
                    if key not in data["episodes"]:
                        raise PopulationError(f"missing cached episode {key}: the design is unbalanced")
                    e = data["episodes"][key]
                    arr = episode_series(e, dt)
                    if len(arr["anc"]) != n_t:
                        raise PopulationError(f"{key} is not on the common grid")
                    for n in SERIES:
                        ser[n][i, j, k] = arr[n]
                    for m, (field, scale) in SCALARS.items():
                        sca[m][i, j, k] = scale * float(e["outcome"][field])
        series[pol], scalars[pol] = ser, sca

    # ---- point estimates: seed episodes averaged within scenario, then the mean over scenarios
    mean = {pol: {**{n: series[pol][n].mean(axis=2).mean(axis=(0, 1)) for n in SERIES},
                  **{m: float(scalars[pol][m].mean(axis=2).mean()) for m in SCALARS}} for pol in POLICIES}
    seed_means = {pol: {m: scalars[pol][m].mean(axis=(0, 1)) for m in SCALARS} for pol in POLICIES}

    # ---- hierarchical percentile bootstrap: patients (clusters of 8 scenarios), and seeds for learned strategies.
    # Independent generator streams per factor: the patient draws do not depend on how many seeds any strategy has.
    patient_draws = np.random.default_rng([boot_seed, 0]).integers(0, len(patients), (n_boot, len(patients)))
    w_pat = _weights(patient_draws, len(patients))
    q = [(100.0 - LEVEL) / 2, 100.0 - (100.0 - LEVEL) / 2]
    lo, hi, reps, seed_draws = {}, {}, {}, {}
    for idx, pol in enumerate(POLICIES):
        n_s = len(seeds[pol])
        if n_s > 1:
            seed_draws[pol] = np.random.default_rng([boot_seed, 1 + idx]).integers(0, n_s, (n_boot, n_s))
            w_seed = _weights(seed_draws[pol], n_s)
        else:
            seed_draws[pol] = None
            w_seed = np.ones((n_boot, 1))
        # features averaged over the 8 conditions of each patient (balanced): (patients, seeds, features)
        feats = [series[pol][n].mean(axis=1) for n in SERIES] + [scalars[pol][m].mean(axis=1)[..., None] for m in SCALARS]
        f = np.concatenate(feats, axis=2)
        r = np.empty((n_boot, f.shape[2]))
        for b0 in range(0, n_boot, 250):
            sl = slice(b0, b0 + 250)
            r[sl] = np.einsum("bp,bs,psf->bf", w_pat[sl], w_seed[sl], f, optimize=True)
        lo_all, hi_all = np.percentile(r, q, axis=0)
        lo[pol], hi[pol], reps[pol] = {}, {}, {}
        for i, n in enumerate(SERIES):
            lo[pol][n], hi[pol][n] = lo_all[i * n_t:(i + 1) * n_t], hi_all[i * n_t:(i + 1) * n_t]
        for i, m in enumerate(SCALARS):
            c = len(SERIES) * n_t + i
            lo[pol][m], hi[pol][m], reps[pol][m] = float(lo_all[c]), float(hi_all[c]), r[:, c].copy()
    return Population(days=days, patients=patients, conditions=conditions, seeds=seeds, series=series,
                      scalars=scalars, mean=mean, lo=lo, hi=hi, seed_means=seed_means, replicates=reps,
                      patient_draws=patient_draws, seed_draws=seed_draws, n_boot=n_boot, boot_seed=boot_seed)
