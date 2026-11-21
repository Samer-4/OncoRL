# OncoRL v2 reward-design study (docetaxel, HER2-negative mBC)

> **Research only.** No agent has been implemented or trained. The simulator (`oncorl.pmx`, commit `7ef2bc3`)
> and the AhnChemoEnv benchmark are unchanged. The synthetic patients are **not** a clinically validated
> population, and the combined model is **not** clinically validated. Every empirical number below describes *this
> simulator*, not patients.
>
> Reproduce with `python scripts/pmx_reward_study.py` (about 40 min on 8 processes; set `OMP_NUM_THREADS=1`).
> Tables go to `results/pmx_v2/reward_study/` (`reward_study_results.md` plus CSVs). Only the **training
> (n = 1000)** and **validation (n = 200)** cohorts are simulated: 4 ANC configurations × 8 schedules × 1200
> patients = 38,400 episodes. The test cohort is never built (asserted at run time). The proposed environment is in
> `docs/rl_environment_spec.md`.

Labels: **[PUBLISHED]** a definition or value from a cited source; **[DERIVED]** follows mathematically from the
published models; **[PROPOSED]** a choice made in this study; **[EMPIRICAL]** measured in this simulator (training
cohort unless stated); **[OPEN]** cannot be settled here.

Notation: y(t) = log(SLD(t)/SLD(0)) is the log-ratio of the true sum of lesion diameters, and *log-kill* = −Δy.
C = number of days with ANC < 0.5 ×10⁹/L (*DSN*). L = the longest uninterrupted run with ANC < 0.5 (days).
D = cumulative dose (mg/m²). H = 168 d and F = 21 d (follow-up). Configurations: Hansson 2010 / Friberg 2002 /
Kloft 2006 / Ozawa 2007.

---

## 0. Main findings

1. **Tumour control alone is solved by the maximum-dose schedule. [DERIVED]** In the Krishnan model the terminal
   log tumour size is linear in every dose, with positive weights. Requesting 100 mg/m² q21d from day 0 therefore
   minimises the SLD at any time, for every patient (Proposition 1). A tumour-only reward is simply a
   "maximise dose" reward. All non-trivial structure of the problem is the toxicity trade-off.
2. **The benefit of each additional course decays geometrically; its toxicity does not.**
   - The resistance term exp(−λ·time since first dose) shrinks the log-kill of the i-th q21d course to 0.685^{i−1}
     of the first (typical λ) [DERIVED].
   - ANC recovers within each cycle, so each course costs about the same DSN [EMPIRICAL].
   - Consequence: any reward with a positive dose or toxicity cost learns to **stop treatment after a few courses**.
     Example: `fixed_100_x4` (four courses, 400 mg/m²) *dominates* `fixed_75` (eight courses, 600 mg/m²) in all four
     configurations on mean shrinkage, mean DSN and drug. It does not dominate on the probability of a > 7-day
     severe episode, because it keeps the 100 mg/m² cycle-1 risk.
   - This is a property of a phenomenological term that its authors say may not extrapolate beyond progression.
     It is a simulator limitation that an agent would exploit, not a clinical finding.
3. **The weighted reward (R1) has sharp phase transitions.** With w_T = 1:
   - the optimal schedule switches from `fixed_100` to "4 courses then stop" at w_u ≈ 0.05;
   - it switches to **withhold everything** at w_u ≈ 0.115–0.18 per 100 mg/m², or at w_N ≈ 0.2–0.5 per
     severe-neutropenia week;
   - the w_N threshold depends on which published ANC model is used.

   No published evidence fixes these coefficients.
4. **Separate oncology and toxicity rewards with a product action rule are degenerate.**
   - The two individual rewards are monotone in opposite directions in the single scalar D = a·m. The game's
     equilibrium is therefore set by the action bounds, not by the reward trade-off.
   - The product is non-injective, so credit assignment between the two agents is not identifiable (§7).
5. **A constrained formulation is the most defensible: maximise E[−y(189 d)] subject to E[DSN] ≤ κ, with the
   label ANC < 1.5 rule as an action mask.** κ is a value judgement that must be swept, not tuned. A chance
   constraint on the label's ">1 week below 500" event has a hard floor: the starting dose is chosen before any
   patient-specific ANC information exists, so cycle-1 risk at 100 mg/m² is already 7–19% [EMPIRICAL].
6. **Personalisation headroom exists but is bounded by unobservability.** A per-patient oracle constant dose that
   uses latent parameters reaches a mean log-ratio of −0.37 to −0.43 with *no* patient exceeding the label trigger.
   The best reference schedules that keep the trigger rate ≤ 5% reach −0.06 to −0.30, a gap of 0.14–0.33
   log-units (§4.3).
7. **The 30% threshold is a valid published response definition but a poor reward.** It is discontinuous and
   ignores 0.33–0.72 log-units of forgone shrinkage among patients who would respond anyway. It flips with scan
   noise in 12% of patients, and response is not an established surrogate for OS in mBC (Burzykowski 2008).
   It should be reported, not optimised.

---

## 1. Problem formulation

### 1.1 Constrained, partially observable, finite-horizon semi-Markov decision process

- **Patient.** θ ~ P_cohort: individual PK, ANC (Hansson also has per-course occasion effects) and lesion TGI
  parameters (`oncorl.pmx.population`). θ is drawn once per episode and is **never observed**.
- **Latent state** at time t:
  - x(t) = (PK amounts and cumulative AUC; ANC compartments Prol, Tr₁₋₃, Circ (+ Dex for Ozawa); K-PD amount A;
    lesion diameters LD₁..LD_J);
  - z(t) = (t, first-dose time t₁, number of doses n, time of the last dose, scan history);
  - s = (x, z, θ). Given θ the dynamics are Markov and deterministic: ODE flow, with exact or substepped solvers.
- **Decision epochs.** Visits t₀ = 0 < t₁ < … < t_K ≤ H = 168 d. The sojourn is Δ_k = 21 d after a dose and 7 d
  after a hold, so K is random (8–24) and the process is **semi-Markov**.
- **Actions.** a_k ∈ 𝒜 = {100, 75, 55, 0} mg/m² [PUBLISHED levels]. The admissible set is 𝒜(s_k) = {0} if
  ANC(t_k) < 1.5 ×10⁹/L [PUBLISHED label rule], otherwise 𝒜.
- **Transition.** x(t_{k+1}) = Φ_θ(x(t_k), a_k, Δ(a_k)). Stochasticity comes from θ and from the log-normal scan
  noise only.
- **Observation.** o_k = h(s_k, ε_k): ANC (noise-free, every 6 h), concentration, cumulative dose and AUC, timers,
  and the scanned SLD at days 0, 63 and 126 (+189 in follow-up) with residual SD 0.205 on log(LD) [PUBLISHED].
  Signals I and N are unavailable. θ, the true SLD between scans and all compartments are unobserved, so the
  problem is a **POMDP**. The optimal policy depends on the history o₀:k (equivalently on a belief over (θ, x)).
- **Outcome vector** of an episode, with the follow-up [0, H+F] simulated without treatment:
  Z = (Y, C, D, L, nadir, …), where Y = y(H+F) and C = ∫₀^{H+F} 1{ANC(s) < 0.5} ds.
- **Multi-objective.** The vector value is V(π) = (E[−Y], −E[C], −E[D]). The policy-achievable set of
  (E[−Y], E[C]) is convex under randomised (mixed) policies. Hence every Pareto-optimal point of its convex hull is
  the maximiser of a linear scalarisation E[−Y] − w·E[C] for some w ≥ 0, which is exactly R1 with w_u = 0.
- **Constrained form.** max_π E[−Y] s.t. E[C] ≤ κ, a_k ∈ 𝒜(s_k). For finite constrained MDPs, strong duality holds
  under Slater's condition (Altman 1999). Here it is satisfied by `no_treatment` (C = 0 < κ). Our state space is
  continuous, so this is a structural guide, not a proof of the duality gap.
- **Horizon and discounting.** Finite; γ = 1. Per-visit discounting is inappropriate in a semi-MDP, because it
  would weight 7-day and 21-day transitions equally (§3.5).

### 1.2 Structural properties of the simulator that determine reward behaviour

**Proposition 1 (tumour monotonicity) [DERIVED].** From the exact solution in `oncorl/pmx/tumor.py`, lesion j at
any T ≥ 0 satisfies

  log LD_j(T) = log LD0_j + g_j T − k_j·BSA·Σ_{i: t_i ≤ T} d_i · e^{−λ(t_i − t₁)} · φ(T − t_i),
  where φ(s) = (1 − e^{−(k_KPD+λ)s}) / (k_KPD + λ).

φ is increasing and non-negative. Compare any admissible schedule B with A = "100 mg/m² at t = 21(i−1) d".

- **Timing.** Consecutive doses are ≥ 21 d apart, so t_i^B ≥ t_i^A and t_i^B − t₁^B ≥ t_i^A − t₁^A.
- **Each term.** Every term of B is therefore at most the corresponding term of A, and B has no more doses by any
  T.
- **Conclusion.** LD_j^A(T) ≤ LD_j^B(T) for every lesion and every T, hence SLD^A(T) ≤ SLD^B(T).
- **Exactness.** The result is exact without the hold rule. It also holds for every patient–configuration pair in
  which `fixed_100` incurs no forced hold: 95.7–99.6% of training patients [EMPIRICAL].
- **Consequence.** Tumour efficacy is linear in dose. That linearity is an extrapolation, because Krishnan 2021
  was fitted at 100 mg/m² only (`parameters.py`, KRISHNAN_2021 notes). The *existence* of a dose–efficacy
  trade-off rests on an untested assumption.

**Proposition 2 (geometric decay of course benefit) [DERIVED].**
- **Typical patient.** The i-th q21d course has relative weight ρ^{i−1}, with ρ = e^{−21λ} = 0.685
  (λ = 0.126/week). With the last dose at day 147, ρ⁷ = 0.071.
  - Log-kill of a 100 mg/m² dose in a liver lesion: 0.287 (dose 1) and 0.020 (dose 8).
  - By dose 8, one dose's log-kill falls below the 21-day growth of the typical liver lesion (0.0275) and lung
    lesion (0.0136) (`resistance_dose_weights_typical.csv`).
- **Optimal number of courses.** With a constant per-course cost c (a dose penalty, or the near-constant DSN per
  course from Proposition 3), the reward-optimal number of courses is k* = 1 + ⌊ln(b₁/c)/(21 d·λ)⌋, where b₁ is
  the first-course benefit.
- **Sensitivity.** dk*/d ln c = −1/(21λ) ≈ −2.6. Halving the cost buys about 1.8 more courses. λ has 63% IIV, so k*
  varies between patients.

**Proposition 3 (per-course toxicity is close to stationary) [EMPIRICAL].** ANC recovers, usually above baseline,
before the next q21d visit. Forced holds occur in only 0.4–4.3% of `fixed_100` patients. DSN is close to additive
over courses: `fixed_100` versus `fixed_100_x4` gives 29.2 versus 14.7 days (Hansson), 13.0 versus 6.6 (Friberg).
There is no cumulative myelosuppression and no non-haematological toxicity in the model.

**Proposition 4 (efficacy and toxicity are informationally independent) [DERIVED from the construction].**
- **Construction.** The tumour branch sees the dose record only (K-PD), never the plasma concentration. Its random
  effects are drawn independently of the PK and ANC effects, because no correlation is published.
- **Consequence.** ANC observations carry no information about tumour sensitivity. In the paired comparisons the
  extra log-kill and the extra DSN are uncorrelated (Spearman |ρ| < 0.07; `paired_marginals_train.csv`).
- **Caveats.** This is an assumption of the simulator, not evidence that efficacy and toxicity are independent in
  patients. Any learned link between them would be an artefact.

**Proposition 5 (cycle-1 floor) [DERIVED + EMPIRICAL].** At t₀ nothing patient-specific is observed except
baseline ANC and SLD, and the simulator has no covariates. The first course's toxicity is therefore determined by
the starting dose and the population. For any policy that starts at dose d₀:

P(L > 7 d) ≥ P(cycle-1 days < 0.5 > 7 d | d₀)

| start | Hansson | Friberg | Kloft | Ozawa |
|---|---|---|---|---|
| 100 mg/m² | 10.6% | 7.1% | 18.8% | 15.3% |
| 75 mg/m² | 3.5% | 2.9% | 8.7% | 8.8% |
| 55 mg/m² | 0.8% | 1.4% | 2.6% | 3.3% |

These are cycle-1 days below 0.5 in the training cohort; one cycle has one nadir, so days ≈ run length
(`cycle1_floor_train.csv`).

---

## 2. Reference schedules (evaluated in §4)

| Schedule | Rule | Status |
|---|---|---|
| `no_treatment` | hold at every visit | reference |
| `fixed_100` / `fixed_75` / `fixed_55` | request the same level at every visit; label hold rule enforced | reference (100 = label mBC dose) |
| `fixed_100_x4` | 100 mg/m² for 4 courses, then hold | probe of Proposition 2 |
| `label_reduction` | 100 → 75 → 55 → stop when the previous course had > 7 consecutive days with ANC < 0.5 | **PUBLISHED-derived (partial)**: label §2.7 trigger "neutrophils <500 cells/mm3 for more than 1 week"; febrile-neutropenia and skin triggers cannot be simulated |
| `nadir_guided` | start 100; down one level after any course with nadir < 0.5 (floor 55) | PROPOSED |
| `nadir_titrate` | start 75; nadir < 0.5 → down, nadir ≥ 1.0 → up (cap 100) | PROPOSED |

All schedules observe only ANC (every 6 h), their own dosing history and the clock. None uses θ.

---

## 3. Candidate reward formulations and checks

Per transition k (from t_k to t_{k+1}; the last transition also covers the follow-up):

- Δy_k = y(t_{k+1}) − y(t_k), the change in the true log tumour size;
- c_k = ∫_{t_k}^{t_{k+1}} 1{ANC < 0.5} ds / 7 d, severe-neutropenia weeks;
- u_k = a_k / 100 mg/m².

**R0, "Ahn transfer" (control).**
- r_k = ANC_{k+1}/ANC₀ − SLD_{k+1}/SLD₀ − u_k. This is the AhnChemoEnv form (N/N₀ − T/T₀ − u), with ANC
  substituted for N. That substitution is itself invalid (signal N is unavailable by design).
- Included only to show why this form must not be transferred.

**R1, weighted.**
- r_k = −w_T·Δy_k − w_N·c_k − w_u·u_k
- Return: G = −w_T·Y − w_N·C/7 − w_u·D/100

**R2, separate rewards with a team bonus.**
- Oncology agent: r^O_k = −Δy_k. Toxicity agent: r^X_k = −c_k.
- Both receive B·𝟙[confirmed ≥ 30% decrease ∧ L ≤ 7 d] at the end.

**R3, constrained.**
- r_k = −Δy_k and cost c_k. Maximise E[Σ r] s.t. E[Σ c] ≤ κ/7 d.
- The label rule ANC < 1.5 is enforced as an action mask.

### 3.1 Units and normalisation

| | Units | Normalisation |
|---|---|---|
| R0 | dimensionless ratios | not scale-safe: **linear** SLD ratios are unbounded and heavy-tailed. The top 1% of episodes contribute > 99.98% of Σ\|R0\|. The R0 mean under no treatment is −2.6×10⁵ against a median of −1.7 (`tumour_tails_train.csv`) |
| R1 | Δy dimensionless; c in weeks; u in units of 100 mg/m² | consistent after division, but the divisors (7 d, 100 mg/m²) are choices; w_N and w_u carry units of log-kill per week and per 100 mg/m² |
| R2 | two incommensurable returns plus a binary bonus | B has no natural unit |
| R3 | objective dimensionless; constraint in days | κ is stated in clinical units; the multiplier μ is the learned shadow price (log-kill per severe-neutropenia week) |

**Heavy tail [EMPIRICAL; simulator limitation].** With no treatment, the training-cohort log-ratio at day 189 has
median 0.15, p99 4.7, and maximum 21.2 (an SLD ratio of 1.6×10⁹). These are extreme k_GROW draws (IIV CV 135%)
extrapolated far beyond progression. Two consequences:

- On the **log** scale the tail is a policy-independent offset. log LD is additive in growth and kill, so paired
  policy differences stay precise: the 100 versus 75 mg/m² log-kill is 0.225 [0.213, 0.236].
- Excluding the 45 extreme-flagged patients shifts all schedule means by about −0.035 and leaves the ranking
  unchanged.

Linear-scale tumour rewards (R0, "T/T₀") are unusable here.

### 3.2 Scaling and sensitivity to coefficients (R1)

**Withholding threshold in the dose penalty.** With w_N = 0, no treatment beats schedule s when
w_u > (E[Y_none] − E[Y_s]) / (E[D_s]/100).

- Every constant-dose schedule has the same threshold, **0.115–0.117** per 100 mg/m², because log-kill is linear
  in dose (Proposition 1).
- `fixed_100_x4` has 0.177 (Proposition 2). It beats `fixed_100` once w_u > 0.213/4 ≈ 0.053, so it is the R1
  optimum among these schedules for w_u ∈ (0.053, 0.177) when w_N = 0 (`r1_withhold_thresholds_train.csv`).

**Withholding threshold in the toxicity weight.** w_N* = gain/(E[C]/7):

| | Hansson | Friberg | Kloft | Ozawa |
|---|---|---|---|---|
| w_N* | 0.22 | 0.49 | 0.21 | 0.34 |

The weight at which "never treat" becomes optimal changes 2.3-fold with the (unobservable) choice of ANC model.

**Grid** (w_N ∈ {0, 0.03, 0.1, 0.3, 1, 3} × w_u ∈ {0, 0.01, 0.03, 0.1, 0.3}, `r1_coefficient_grid.csv`):

- `fixed_100` for small weights;
- `fixed_100_x4` at w_u = 0.1;
- `nadir_guided` or `nadir_titrate` in a narrow band w_N ≈ 0.1–0.3;
- `no_treatment` for w_N ≥ 1 or w_u ≥ 0.3.

Two caveats on the grid:

- The margin between the best and second-best schedule is often < 0.01–0.04 log-units.
- Training and validation pick different winners in 2 of 120 cells (both Kloft, at w_u = 0.03).

**R2 scaling.**
- The bonus fires in 29–52% of treated episodes, so its expected value is B × 0.3–0.5.
- The toxicity return of `fixed_100` is −1.9 to −4.4 per episode (`r2_team_reward_train.csv`).
- For the bonus to change the toxicity agent's preference, B·ΔP(bonus) must exceed ΔC/7. Example: Hansson
  `fixed_55` → `fixed_100` changes P(bonus) by 0.13 and C/7 by 3.0, which needs B > 23.
- At that scale the bonus dominates both individual signals.

**R3.** Invariant to the 1/7 normaliser: rescaling the cost only rescales μ. The only free parameter is κ, which
is clinically interpretable.

### 3.3 Sparsity (`sparsity_train.csv`)

| Signal | Frequency |
|---|---|
| Observed-scan tumour reward (Δ of scanned SLD) | non-zero on 25% of visits under q21d schedules (2 scans per 8 visits) and 8% under no treatment |
| True-SLD potential reward (R1/R3) | non-zero at every visit; per-visit SD 0.15–0.18 |
| DSN cost | non-zero on 54% of `fixed_100` visits and 22% of `fixed_55` visits |
| R2 team bonus | once per episode; fires in 0.5% (no treatment) to 52% of episodes |

The binary terminal bonus and a scan-only tumour reward are sparse. The potential-based true-SLD reward is
dense. Because the true SLD is unobservable, it is a privileged training signal: the policy must not observe it.

### 3.4 Incentive to withhold all treatment

| | Withholds when |
|---|---|
| R1 | w_N > 0.21–0.49 or w_u > 0.115–0.18 (§3.2) |
| R2 | toxicity agent: always (its return is maximised at D = 0, Proposition 6, §7); the bonus counters this only if very large |
| R3 | only if κ < the toxicity of the least toxic informative policy. κ = 1 d of expected DSN makes `no_treatment` the only feasible reference schedule (`r3_constrained.csv`); the cycle-1 floor (Proposition 5) makes chance constraints with δ ≤ 1% similarly restrictive |
| R0 | depends on visit count and tail patients (§3.6) |

### 3.5 Incentive to maximise dose

| | Maximises dose when |
|---|---|
| R1 | w_N, w_u ≲ 0.03 (Proposition 1) |
| R2 | the oncology agent always (its return increases in D) |
| R3 | whenever `fixed_100` satisfies the constraint |

**Semi-MDP accounting.** Every formulation must attach costs to *time*, not to *visits*. Holds create 7-day visits,
so a per-visit constant (or a per-visit discount) changes with the number of holds. R0 sums over visits, and its
correlation with the number of visits is ρ = 0.23 (`reward_outcome_consistency_train.csv`). R1 and R3 use
integrals over time and telescoping terms.

### 3.6 Reward hacking and exploitation of simulator limitations

| Exploit | Mechanism | Evidence | Mitigation |
|---|---|---|---|
| **Early stopping driven by resistance** | Proposition 2: later courses buy little tumour kill in this model | `fixed_100_x4` dominates `fixed_75` on mean outcomes in all configurations; R1-optimal at w_u = 0.1 | Report the number of courses; treat this as a model limitation (the resistance term is phenomenological, and the authors warn against extrapolating beyond progression); run sensitivity analyses on λ |
| **ANC rebound** | Friberg feedback overshoots baseline after nadir. A reward on ANC *level* (R0's ANC/ANC₀) pays for it | median max ANC/ANC₀ under `fixed_100`: 1.55 (Hansson), 2.00 (Ozawa); > 1.5× in 61% and 84% of episodes (`hacking_diagnostics_train.csv`) | Penalise deficits only (DSN), never reward ANC level |
| **Horizon truncation** | A dose late in the horizon has its nadir after H | DSN after day 168 is ≤ 1.2% of the total for these schedules; 49 doses on or after day 161 in 424k visits; regrowth of 0.04–0.05 log from day 168 to 189 | Include the 21-d follow-up in the last transition (proposed); test F = 42 d |
| **Extreme tumour growth** | Linear-scale rewards are dominated by a handful of biologically impossible trajectories | §3.1 | Log scale; robustness check excluding flagged patients; open question of terminating at progression |
| **Hold rule override** | The interface silently converts a dose request at ANC < 1.5 into a hold, so the requested action has no effect | 0.4–4.3% of `fixed_100` patients | Action mask in the environment (spec §1) |
| **Visit-count gaming** | Per-visit rewards change with the number of holds | R0 correlation with visits ρ = 0.23 | Time-based accounting |
| **Noise-free 6-hourly ANC** | Policies can react to information a clinic would not have | not measured | Robustness variant with weekly or noisy ANC [OPEN] |
| **Threshold gaming (binary PR)** | Once ≥ 30% is reached, further shrinkage earns nothing | §6.1: 76% of `fixed_100` responders also respond on `fixed_75`, forgoing 0.35 log-kill on average | Do not use a binary reward |
| **ANC-model choice** | A policy tuned to one configuration exploits its particular sensitivity | w_N* varies 2.3-fold; DSN of `fixed_100` ranges 13–31 d | Robust constraint over all four configurations (§8) |

### 3.7 Consistency between rewards and terminal outcomes

- **R1 and R3 (tumour part) [DERIVED and verified].** −Σ_k Δy_k telescopes exactly to −Y, potential-based shaping
  with Φ = −y. Numerically, |Σ Δy − y(H)| ≤ 5×10⁻⁵ over all 38,400 episodes, limited by CSV rounding. The
  potential-based form also preserves the optimal policy relative to the terminal-only reward (Ng, Harada & Russell,
  ICML 1999).
- **R1 return.** Its Spearman correlation with the terminal outcomes is 0.51–0.63 with −Y and 0.55–0.60 with −C,
  so it is a compromise by construction.
- **R0.** It correlates *negatively* with −C (ρ = −0.19), and it changes with the visit count.
- **R2.** The individual returns are each perfectly consistent with their own outcome. Their ρ with the other
  agent's outcome is −0.17, which is the conflict described in §7.

---

## 4. Empirical evaluation of reference schedules

### 4.1 Training cohort (n = 1000; means with patient-bootstrap 95% CIs; `means_with_ci_train.csv`)

The tumour outcome is almost identical across configurations, because the tumour model ignores ANC. Shown for
Hansson; the others differ by < 0.03.

| Schedule | D mg/m² | mean y(189) [95% CI] | median SLD change d189 | ≥ 30% decrease, any scan / confirmed | RECIST-like PD by d189 |
|---|---|---|---|---|---|
| no_treatment | 0 | +0.456 [0.387, 0.537] | +16.1% | 2.8% / 0.5% | 78% |
| fixed_55 | 440 | −0.058 [−0.134, 0.027] | −16.3% | 44.1% / 29.6% | 46% |
| fixed_75 | 600 | −0.241 [−0.321, −0.153] | −25.2% | 55.8% / 42.2% | 41% |
| fixed_100_x4 | 400 | −0.253 [−0.331, −0.166] | −28.1% | 63.3% / 49.5% | 47% |
| fixed_100 | 800 | −0.465 [−0.553, −0.372] | −36.0% | 66.9% / 55.6% | 36% |
| label_reduction | 760 | −0.431 | −34.6% | 65.6% / 53.9% | 38% |
| nadir_guided | 567 | −0.276 | −27.4% | 59.7% / 46.4% | 42% |
| nadir_titrate | 558 | −0.200 | −22.4% | 53.3% / 39.0% | 43% |

The dose and response rows for the adaptive schedules are for Hansson; their doses differ by configuration.

Toxicity: mean DSN in days over 0–189 / P(L > 7 d):

| Schedule | Hansson | Friberg | Kloft | Ozawa |
|---|---|---|---|---|
| fixed_55 | 8.1 / 3.1% | 3.9 / 1.4% | 10.3 / 2.6% | 7.1 / 3.4% |
| fixed_75 | 17.6 / 9.8% | 7.8 / 2.9% | 19.3 / 8.7% | 12.5 / 8.9% |
| fixed_100_x4 | 14.7 / 17.9% | 6.6 / 7.1% | 15.5 / 18.8% | 10.1 / 15.3% |
| fixed_100 | 29.2 / 23.3% | 13.0 / 7.1% | 30.6 / 18.8% | 19.0 / 15.3% |
| label_reduction | 26.2 / 23.3% | 11.8 / 7.1% | 27.4 / 18.8% | 16.3 / 15.3% |
| nadir_guided | 12.9 / 11.6% | 5.6 / 7.1% | 14.0 / 18.8% | 9.5 / 15.3% |
| nadir_titrate | 11.6 / 5.0% | 4.4 / 2.9% | 11.5 / 8.7% | 7.9 / 8.8% |

- **Reactive rules.** `label_reduction` has the same P(L > 7 d) as `fixed_100` in every configuration, because it
  reacts only *after* the triggering event. Proposition 5 says no policy can avoid the first event without
  starting lower.
- **Cycle-1 nadir** (median, `fixed_100`): 0.22 / 0.87 / 0.23 / 0.52 ×10⁹/L.

### 4.2 Validation cohort (n = 200)

The ranking of schedules by mean y is identical to training. The levels are shifted: no treatment +0.525,
`fixed_100` −0.345, from sampling variability in a 200-patient cohort. The toxicity orderings are the same. Three
constraint choices differ (§4.3). Validation is used only to check stability; no number in this report was selected
on it.

### 4.3 Constrained selection among reference schedules (`r3_constrained.csv`)

| Constraint (training) | Hansson | Friberg | Kloft | Ozawa |
|---|---|---|---|---|
| E[C] ≤ 1 d | no_treatment | no_treatment | no_treatment | no_treatment |
| E[C] ≤ ½·E[C \| fixed_100] | nadir_guided (−0.28) | nadir_guided (−0.38) | nadir_guided (−0.30) | nadir_guided (−0.36); validation: nadir_titrate |
| P(L > 7 d) ≤ 5% | nadir_titrate (−0.20) | nadir_titrate (−0.30) | fixed_55 (−0.06) | fixed_55 (−0.06) |
| P(L > 7 d) ≤ 1% | no_treatment | no_treatment (validation: nadir_titrate) | no_treatment (validation: fixed_55) | no_treatment |
| **Oracle**: per-patient highest constant level with L ≤ 7 d (uses θ) | −0.37, 0% | −0.43, 0% | −0.39, 0% | −0.39, 0% |

- **Headroom.** The gap between the oracle and the best implementable reference schedule under a ≤ 5% trigger
  rate is 0.14–0.33 log-units. That is the *maximum* any learned personalisation could recover here. It is
  unattainable in full, because cycle-1 sensitivity is unobservable (Proposition 5).
- **Selection on 200 patients.** Constraint selection on the 200-patient validation cohort flips at δ = 1%,
  because estimates of rare-event constraints from small cohorts are noisy.

---

## 5. Empirical trade-offs (`paired_marginals_train.csv`)

Paired per-patient differences, training cohort, mean (95% bootstrap CI for log-kill):

| Comparison | Extra dose | Extra log-kill at d189 | Extra DSN days: Hansson / Friberg / Kloft / Ozawa |
|---|---|---|---|
| fixed_55 vs none | 440 | 0.514 [0.486, 0.542] | 8.1 / 3.9 / 10.3 / 7.1 |
| fixed_75 vs fixed_55 | 160 | 0.182 [0.173, 0.192] | 9.5 / 3.9 / 9.1 / 5.3 |
| fixed_100 vs fixed_75 | 200 | 0.225 [0.213, 0.236] | 11.6 / 5.3 / 11.3 / 6.5 |
| fixed_100 vs fixed_100_x4 (courses 5–8) | 400 | 0.213 [0.196, 0.229] | 14.5 / 6.4 / 15.1 / 8.8 |

- **Dose level.** Log-kill per 100 mg/m² is constant across dose levels (0.115–0.117), as Proposition 1 predicts.
  Per course it is not: courses 5–8 yield 0.053 per 100 mg/m².
- **Exchange rate.** Severe-neutropenia days per unit of log-kill, going from 75 to 100 mg/m²:
  - Hansson 52, Kloft 50, Ozawa 29, Friberg 23;
  - for courses 5–8, 68 / 71 / 42 / 30.

  One log-unit is a 63% reduction in SLD. The shadow price of the constraint, μ, should therefore be expected in
  the range of roughly 0.1–0.3 log-kill per severe-neutropenia week near these schedules.
- **ANC nadir and cumulative dose.** Cycle-1 nadir falls monotonically with dose. Cumulative dose maps one-to-one
  onto tumour kill only for schedules that start at day 0 with equal spacing.
- **Pareto set** (mean −Y, mean DSN, mean dose; `pareto_train.csv`): every schedule except `fixed_75` is
  non-dominated in all four configurations. `fixed_75` is dominated by `fixed_100_x4` (Proposition 2) on these
  three means, but not on P(L > 7 d).

---

## 6. Are the 30% tumour target and the severe-ANC thresholds appropriate research endpoints?

### 6.1 Published definitions

All quotations were verified against the source documents.

| Quantity | Published definition | Source |
|---|---|---|
| Partial response | "At least a 30% decrease in the sum of diameters of target lesions, taking as reference the baseline sum diameters" | RECIST 1.1, Eisenhauer et al., *Eur J Cancer* 2009 |
| Partial response (1.0) | "at least a 30% decrease in the sum of the longest diameter of target lesions…"; up to 10 target lesions | RECIST 1.0, Therasse et al., *JNCI* 2000 (via the 2006 thesis reprint). Krishnan 2021 used AVADO RECIST 1.0 data |
| Confirmation | required "in non-randomised trials where response is the primary endpoint"; "generally 4 weeks later" | RECIST 1.1 §4.6.1, §4.4.3 |
| Progression | ≥ 20% above the smallest sum on study **and** ≥ 5 mm absolute (1.1; 1.0 has no 5 mm rule), or new lesions | RECIST 1.1 / 1.0 |
| Grade 4 neutropenia | "<500/mm3; <0.5 x 10e9 /L"; grade 3 "<1.0 – 0.5 x 10e9 /L" | CTCAE v5.0 (NCI 2017) |
| Febrile neutropenia | "ANC <1000/mm3 with a single temperature of >38.3 °C … or a sustained temperature of >=38 °C … for more than one hour" | CTCAE v5.0 |
| Pre-dose eligibility | "Do not administer TAXOTERE to patients with neutrophil counts of <1500 cells/mm3" | TAXOTERE label 01/2023, Boxed Warning |
| Dose-reduction trigger (mBC) | dosed at 100 and "neutrophils <500 cells/mm3 for more than 1 week" (or FN, or skin reactions) → 75; if it continues → 55 or discontinue | label §2.7. §5.3 phrases it as "severe neutropenia (<500 cells/mm3) lasting 7 days or more"; > 7 d and ≥ 7 d differ by one 6-h interval here |
| Duration of severe neutropenia | primary endpoint of the pegfilgrastim mBC studies (doxorubicin 60 + docetaxel 75 mg/m² q21d), "severe neutropenia (ANC < 0.5 × 10⁹/L)", in cycle 1 | Neulasta label §14.1 (rev. 08/2026); the label defines DSN only implicitly as days below 0.5 |
| Response as a surrogate | "No end point could be demonstrated as a good surrogate for OS… Tumor response may be an acceptable surrogate for PFS." | Burzykowski et al., *J Clin Oncol* 2008 (11 first-line anthracycline/taxane trials) |

### 6.2 Assessment

**30% decrease.** A legitimate, published *categorical* response criterion, appropriate as a **reported secondary
endpoint**. Here it must be labelled "RECIST-like, target lesions only, simulated". It is not appropriate as the
optimisation target:

- **Discontinuity and threshold gaming.** It is a step function of the same variable that the continuous objective
  uses. Of patients with a confirmed ≥ 30% decrease on `fixed_100`, 76% / 53% / 89% also have one on `fixed_75` /
  `fixed_55` / `fixed_100_x4`, while forgoing 0.35 / 0.72 / 0.33 log-units of shrinkage (`binary_endpoint_train.csv`).
  A binary reward is blind to that forgone shrinkage.
- **Noise.** Scan noise flips the "≥ 30% at any scan" call relative to the true SLD in 12.4% of `fixed_100`
  patients. 11.8% have a true day-126 change within ±5 percentage points of the threshold.
- **Incomplete RECIST.** Non-target lesions, new lesions and confirmation logistics are not simulated. Only 2
  scans fall inside the 168-d horizon (days 63 and 126), plus day 189 in follow-up.
- **Weak link to patient benefit.** Response was not a validated surrogate for OS in this disease setting
  (Burzykowski 2008).

The continuous log-ratio inherits the same weakness. Its use is a modelling choice [PROPOSED], not a validated
efficacy endpoint.

**Severe-ANC thresholds.**

| Threshold | Assessment |
|---|---|
| 0.5 ×10⁹/L | Grade 4 by CTCAE [PUBLISHED], the label's dose-reduction trigger [PUBLISHED], and the threshold of the published DSN endpoint [PUBLISHED]. Appropriate |
| DSN over the whole 189-d episode | [PROPOSED] extension: the published DSN was measured per cycle, mainly cycle 1, with G-CSF |
| L > 7 d | label trigger [PUBLISHED]; appropriate as a secondary chance-type endpoint |
| 1.0 ×10⁹/L | grade 3 [PUBLISHED]; report only |
| 1.5 ×10⁹/L | an *eligibility rule*, not a toxicity endpoint. Implement as a mask, never as a reward term |

Caveats on the ANC endpoints:

- **What DSN measures here.** It is a haematological surrogate. Febrile neutropenia needs fever, and infection is
  not modelled, so the simulator cannot produce FN or infection outcomes. ANC < 0.5 must not be relabelled as FN.
- **Resolution and noise.** The simulated ANC is noise-free at 6-h resolution. Clinical DSN comes from intermittent
  counts.
- **Model uncertainty.** The four published ANC models disagree substantially. P(any ANC < 0.5) under `fixed_100`
  is 92% / 34% / 72% / 49%. Every toxicity endpoint must therefore be reported per configuration.

---

## 7. The two-agent rule: Final_Dose = Oncology_Dose × Toxicity_Multiplier

Let a ∈ [a_min, a_max] be the oncology action and m ∈ [m_min, 1] the toxicity multiplier, with D = φ(a, m) = a·m.
The environment's response depends on (a, m) only through D, and even then only after projection onto the
admissible label set Π: D ↦ {0, 55, 75, 100}.

**7.1 Action redundancy (non-identifiability).**
- **Many joint actions per dose.** φ is not injective. Every dose D is reached on the level set
  {(a, m): a·m = D}, a hyperbola. The joint value function Q(s, a, m) = Q̃(s, a·m) is constant along it.
- **Flat directions for critics.** A joint critic has an exactly flat direction, and independent per-agent critics
  Q_O(s, a) and Q_X(s, m) each see a target that moves whenever the other policy moves along the hyperbola.
- **Gradients.** The deterministic policy gradients are ∇_a Q = m·Q̃′(D) and ∇_m Q = a·Q̃′(D). They are always
  collinear: both agents push D in the same direction, with step sizes scaled by the *other* agent's action.
- **Drift.** Nothing fixes where on the hyperbola the pair sits. With bounded actions it drifts to the bounds, a
  well-known failure mode of over-parameterised action spaces.

**7.2 Vanishing and saturating credit.**
- When m = 0 (hold), ∂D/∂a = 0: the oncology agent receives no learning signal on holds.
- When a = a_max and m = 1, both gradients point outward into the boundary. With tanh-squashed TD3 actors they
  vanish.
- With the label grid, Π∘φ is piecewise constant, so its gradient is zero almost everywhere. TD3/MATD3, which need
  a differentiable action→value map, then learn only through the critic's smoothing of a step function.
- Products of the label levels and a multiplier (e.g. 75 × 0.75 = 56.25) are not label doses unless projected.

**7.3 Game-theoretic outcome with separate rewards (R2 without the bonus).**

**Proposition 6.** Let G^O(D) be the oncology return and G^X(D) the toxicity return. Suppose G^O is
non-decreasing in D (Proposition 1 makes it strictly increasing per patient). Suppose G^X is non-increasing, and
strictly decreasing in any patient with a positive dose–toxicity response. Then:
- the oncology agent's best response to any m > 0 is a_max;
- the toxicity agent's best response to any a > 0 is m_min;
- the equilibrium is (a_max, m_min), so **D = a_max·m_min is set by the action bounds**, independent of the
  magnitudes of the rewards.

Comments:
- If m_min = 0, the result is no treatment.
- In patients with no toxicity at any dose (66% under Friberg at 100 mg/m²), G^X is flat, the equilibrium is not
  unique, and learning noise selects it.
- **The team bonus does not fix this.** It shifts the toxicity agent's preference only if B·ΔP(bonus) > ΔC/7
  (§3.2: B > 23 in the Hansson example). At that point the bonus dominates both individual returns, and the design
  collapses to a single shared reward with sparse, binary, threshold-gaming credit (§6.2).

**7.4 Credit assignment with a shared reward.**
- **Products are not additive.** Difference rewards G(a, m) − G(a, c_m) and counterfactual baselines (COMA)
  attribute contributions relative to an arbitrary default c. Because Q̃(a·m) is not additive in a and m, the
  attributed shares depend on that default, not on the agents' behaviour.
- **Shapley is no better.** The Shapley value of a two-player product game is defined only once "absent" actions
  are defined, which is the same arbitrary choice.
- **No actuator structure.** There is one actuator (one dose per visit), one patient and, if both agents observe
  the same signals, no information asymmetry.
  - Same observations: any joint policy (a, m) = (π_O(o), π_X(o)) is realisable by a single policy
    D = π_O(o)·π_X(o). A single agent is never worse.
  - Different observations (oncology sees T, toxicity sees ANC): the problem becomes a Dec-POMDP. Finite-horizon
    Dec-POMDPs are NEXP-complete (Bernstein et al. 2002), harder than the POMDP, for no modelling gain.

**7.5 If a two-agent design is still required** (project constraint: no MARL until the team's architecture is
chosen), these variants avoid the degeneracies:
1. **Lagrangian game.** The "toxicity agent" is the dual player that adjusts μ ≥ 0 to enforce E[C] ≤ κ. The
   oncology agent maximises E[−Y] − μ·E[C]. This is a zero-sum game with a well-defined saddle point (R3).
2. **Shield or cap.** The toxicity component outputs an admissible *set* (e.g. a maximum level) from ANC. The
   oncology agent chooses within it. This is lexicographic rather than multiplicative, so there are no hyperbolas.
3. **Centralised critic on D.** Train with Q(s, D) and a factored actor, with a team reward equal to the R3
   Lagrangian, and fix the redundancy by a convention (e.g. a ∈ label levels, m ∈ {0, 1}).

---

## 8. Recommendation

### 8.1 Primary objective [PROPOSED]

Maximise J(π) = E_{θ ~ train cohort, c ~ Uniform(configs)} [ −y(H + F) ] = E[ −log(SLD(189 d) / SLD(0)) ],
delivered as the dense per-transition reward r_k = −(y(t_{k+1}) − y(t_k)), computed from the true SLD.

Justification:
- **Scale.** Dimensionless, and the natural scale of the published model: log LD is additive in growth and kill.
  It is robust to the extreme-growth tail in the sense that matters, namely paired policy differences.
- **Shaping.** The per-step form is potential-based, so it is dense without changing the optimum. Its sum equals
  the terminal outcome exactly (verified).
- **Relation to response.** It is a monotone transform of the quantity on which the RECIST response is defined, so
  the ≥ 30% rate remains a reportable threshold of the same variable.
- **Post-horizon effects.** The 21-d untreated follow-up captures them and ends at the AVADO week-27 scan.
- **Evaluation.** It is evaluated across all four ANC models, because the configuration is unobservable model
  uncertainty.

### 8.2 Safety formulation [PUBLISHED rules + PROPOSED constraint]

1. **Hard constraint (mask):** a_k = 0 whenever ANC(t_k) < 1.5 ×10⁹/L (label Boxed Warning).
2. **Robust expected constraint:** max over configurations c of E_c[C] ≤ κ, with C = ∫₀^{189 d} 1{ANC < 0.5} dt.
   It is solved by primal–dual updates with one multiplier per configuration, μ_c ≥ 0.

   Lagrangian per episode: Σ_k [ −Δy_k − μ_c·c_k ] + μ_c·κ/7 d

   The constraint is robust over configurations because the policy cannot observe which ANC model is "true", and
   a pooled constraint would let it trade toxicity in Hansson/Kloft against the milder Friberg model.
3. **Reported (not constrained) safety endpoints:**
   - P(L > 7 d), the label trigger;
   - days < 1.0;
   - cycle-1 nadir;
   - forced or masked holds.

   P(L > 7 d) is not a constraint, because its feasible region is bounded below by the cycle-1 floor
   (Proposition 5); a chance constraint would mostly constrain the starting dose. It can be added as a second
   constraint once the team chooses δ ≥ the floor.

### 8.3 Coefficients and their justification

| Symbol | Value | Justification |
|---|---|---|
| w_T | 1 | normalisation: only ratios matter |
| cost normaliser | 1/7 d | makes μ "log-kill per severe-neutropenia week", matching the label's "1 week" wording; it has no effect on the constrained optimum |
| μ_c | learned (dual ascent) | the empirical exchange rates (§5) predict μ ≈ 0.1–0.3 near the reference schedules; the learned μ is a diagnostic, not an input |
| κ | **swept, e.g. 5, 10, 15, 20 d** | an acceptable DSN is a clinical value judgement and cannot come from the simulator. The values bracket the reference schedules (fixed_55 ≈ 4–10 d, fixed_100 ≈ 13–31 d). Results are reported as a frontier E[−Y] versus κ |
| w_u (dose penalty) | 0 | no evidence-based coefficient. Dose is already bounded by the action set; unmodelled toxicities are a stated limitation, not a penalty term. Report D, and optionally run a sensitivity constraint D ≤ 800 mg/m² |
| γ | 1 | finite horizon; semi-MDP accounting by time |
| F | 21 d | covers the nadir and recovery of the last q21d dose; coincides with the week-27 scan. Sensitivity: 42 d |
| H | 168 d | existing scenario (8 cycles) |

**Why not R1.** It produces the same frontier points as R3 when the frontier is convex. But it fixes the
unjustifiable w_N and w_u and induces κ implicitly, with phase transitions at w_N ≈ 0.2–0.5 (§3.2).

**Why not R2.** Proposition 6 and §7.

### 8.4 Algorithmic implications (for the next review; nothing implemented)

- The label action set is **discrete** (4 actions). TD3 and MATD3 are continuous-action methods, and using them
  would require a relaxation plus projection with a zero gradient almost everywhere (§7.2).
- A discrete constrained method (e.g. a PPO- or DQN-family method with a Lagrangian) matches the problem.
- A continuous-dose variant (e.g. 55–100 mg/m²) would be a non-label [PROPOSED] extension and needs an explicit
  decision.
- The minimum comparison set for any RL result is all eight reference schedules plus the oracle, per configuration,
  ≥ 5 seeds, with bootstrap CIs over patients, and the test cohort used once.

---

## 9. Questions that cannot be answered without experiments or external evidence

**External clinical or pharmacological evidence:**
1. Docetaxel dose–tumour response away from 100 mg/m². Krishnan was fitted at a single dose level, so the efficacy
   side of every dose trade-off is an extrapolation.
2. Whether the exp(−λt) resistance term should keep accruing during dose holds, and how it behaves beyond
   progression. This governs the "stop after 4 courses" incentive.
3. The acceptable severe-neutropenia burden κ, or equivalently the clinical exchange rate between tumour shrinkage
   and neutropenia. This is a value judgement (clinicians and patients), not a simulation output.
4. Whether tumour shrinkage at 6 months relates to survival or quality of life in this population; response is not
   a validated OS surrogate in mBC.
5. The correlation between efficacy and toxicity sensitivity (e.g. through PK exposure), which is independent by
   construction here.
6. The mapping from the ANC trajectory to febrile neutropenia and infection; G-CSF use; non-haematological and
   cumulative toxicities (neuropathy, fluid retention, skin), all absent from the model.
7. Which, if any, of the four ANC models is appropriate for a given population, and whether baseline covariates
   could predict cycle-1 toxicity. Their absence creates the cycle-1 floor.
8. Plausibility limits for k_GROW. The upper tail produces SLD growth of up to 10⁹-fold; whether to terminate
   episodes at progression needs a clinically motivated rule and its own exploit analysis.

**Empirical experiments (not run, by instruction):**

9. Whether any RL method closes part of the 0.14–0.33 log-unit oracle gap without violating the robust constraint,
   and with what sample complexity.
10. Robustness of learned policies to weekly or noisy ANC observation, to λ, k_DRUG and k_GROW sensitivity, to
    F = 42 d, and to excluding extreme-flagged patients.
11. Stability of constraint satisfaction from validation (n = 200) to test (n = 200). Rare-event constraints already
    flip between cohorts for the reference schedules.
12. Whether the Lagrangian multiplier converges under the robust (max over configurations) constraint, and how far
    the deterministic-policy frontier differs from the mixed-policy frontier.

---

## 10. Limitations of this study

- **Schedules.** Only eight hand-specified schedules were evaluated. The frontier of *all* policies is unknown;
  the oracle is restricted to constant per-patient levels.
- **Partial label rule.** `label_reduction` implements only the neutrophil trigger of the label rule, with the
  "more than 1 week" reading.
- **Uncertainty.** CIs are patient-bootstrap only. Parameter uncertainty (RSEs) is not propagated.
- **Known simulator limitations remain:**
  - Ozawa PK drives all ANC sets;
  - one BSA value and one lesion configuration;
  - no covariates and no G-CSF.

  See `docs/pharmacometric_v2.md` §8.
