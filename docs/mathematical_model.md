# Mathematical model of the AhnChemoEnv simulator

This document describes **what the pinned upstream code actually computes**. The source of truth is
the file `DTRGym/ahn_chemo_env.py` at commit
[`1f4fed4`](https://github.com/GilesLuo/DTRGym/blob/1f4fed49769b371c01d90959d2e012154068b3be/DTRGym/ahn_chemo_env.py)
(DTRGym v0.1.0, MIT licence, sha256 `0c02325…2b5a0e`; byte-identical to the PyPI wheel). Line
numbers below (`L90–L104`) refer to that file unless stated otherwise. The literature is used only to
*interpret* symbols. Each interpretation says where it comes from and whether we read the source
ourselves.

OncoRL does not modify any of this. The equations, reward, termination rule and noise model are used
exactly as published.

> Simulation only. The model is described by its own originators as "qualitative, rather than
> quantitative" (de Pillis & Radunskaya, 2001, §5.1). Nothing here is clinically validated.

---

## 0. Sources and how far each was verified

| Key | Reference | What we could read | Role here |
|---|---|---|---|
| **[code]** | DTRGym `ahn_chemo_env.py`, `base.py` @ `1f4fed4` | full source | ground truth for every equation below |
| **[dPR01]** | L. G. de Pillis, A. Radunskaya (2001). *A mathematical tumor model with immune resistance and drug therapy: an optimal control approach.* J. Theoretical Medicine 3(2):79–100. doi:10.1080/10273660108833067 (open access, CC BY 3.0) | **full text** | §2.2 has the same four-equation system (their drug amount *u* = our *B*, their dose *v* = our *u*). Verbatim parameter meanings come from here. |
| **[dPR03]** | L. G. de Pillis, A. Radunskaya (2003). *The dynamics of an optimally controlled tumor model: A case study.* Math. Comput. Modelling 37(11):1221–1244. doi:10.1016/S0895-7177(03)00133-X | abstract only | Ahn & Park's abstract names this as the model they use. The code's parameter *values* match this paper's parameterisation **as reproduced by second-hand sources** (Padmanabhan et al. 2020 Table 8, DTR-Bench Table IX, BioModels BIOMD0000000909). We did not read its own table. |
| **[AP11]** | I. Ahn, J. Park (2011). *Drug scheduling of cancer chemotherapy based on natural actor-critic approach.* BioSystems 106(2–3):121–129. doi:10.1016/j.biosystems.2011.07.005 | abstract only (paywalled) | Cited in the upstream docstring. The upstream comment says the initial state is "case 2" of this paper. **Not verified.** |
| **[PMH17]** | R. Padmanabhan, N. Meskin, W. M. Haddad (2017). *Reinforcement learning-based control of drug dosing for cancer chemotherapy treatment.* Math. Biosci. 293:11–20. doi:10.1016/j.mbs.2017.08.004 | abstract only. The authors' 2020 book chapter reproducing it was read. | Cited in the upstream docstring. That chapter uses **linear** drug-kill terms (*aᵢ·xᵢ·C*), not the code's saturating `1 − e^{−B}`, so the code's kill term does not come from that formulation. |
| **[DTRB24]** | Z. Luo, M. Zhu, F. Liu, J. Li, Y. Pan, J. Zhou, T. Zhu (2024). *DTR-Bench: An in silico Environment and Benchmark Platform for RL Based Dynamic Treatment Regime.* arXiv:2405.18610 (under review) | full text | Describes the environment. Its Eq. (8) has typos relative to the code (`q − e^{−B}` and a wrong d*I*/d*t* line). Its reward Eq. (9) contains a `+I(t)` term that is **absent from the code** at the pinned commit. |

---

## 1. State variables

All four are scalars stored as `float32` arrays (L81–L84, L115–L118).

| Symbol | Upstream key | Meaning | Units | Seen by the agent? |
|---|---|---|---|---|
| *N* | `"N"` / `"Normal Cell Population"` | normal (host) cells. [dPR01]: "*N(t)* the number of normal, or host cells at time *t*" | normalised cell count | **no** (hidden, L169: "consider normal cell count as hidden state") |
| *T* | `"T"` / `"Tumor Cell Population"` | tumour cells | normalised cell count | yes (noisy) |
| *I* | `"I"` / `"Immune Cell Population"` | immune cells | normalised cell count | yes (noisy) |
| *B* | `"B"` / `"Drug Concentration"` | drug in the body. Code docstring: "drug concentration in the blood system". [dPR01] calls the same quantity "the amount of drug at the tumor site". | normalised | yes (noisy) |
| *u* | action | dose (infusion) rate. [dPR01]: "the dose given, *v(t)*". [DTRB24] Table II: "Chemotherapy drug administration rate" | normalised, *u* ∈ [0, 1] | is the action |

**Units.** The model is non-dimensional. [dPR01] §5.1: "the units of cells were rescaled, so that one
unit represents the carrying capacity of the normal cells in the region of the tumor … it is
reasonable to allow this to be on the order of 10¹¹ cells". [DTRB24] Table II likewise lists
"No. cells (×10¹¹)" for *N*, *T* and *I*, and "unit/L" for *B*. Time is in **days**: the code
docstring says "Time unit is 1 day" (L51), and [dPR01] normalises time so that *r₂* = 1 and plots
in days. One environment step lasts `time_interv = 0.25` days, i.e. 6 hours (L61).

---

## 2. State-transition equations

Inside one step the dose rate *u* is held constant (zero-order hold). The right-hand side (L90–L97) is

$$
\begin{aligned}
\frac{dN}{dt} &= r_2 N (1 - b_2 N) - c_4 T N - a_3 \left(1 - e^{-B}\right) N \\
\frac{dT}{dt} &= r_1 T (1 - b_1 T) - c_2 I T - c_3 T N - a_2 \left(1 - e^{-B}\right) T \\
\frac{dI}{dt} &= s + \frac{\rho I T}{\alpha + T} - c_1 I T - d_1 I - a_1 \left(1 - e^{-B}\right) I \\
\frac{dB}{dt} &= -d_2 B + u
\end{aligned}
$$

**Numerical integration (L106–L114).** `scipy.integrate.solve_ivp` integrates from `cur_time` to
`cur_time + 0.25` with scipy's defaults: explicit Runge–Kutta 4(5) (`RK45`), `rtol = 1e-3`,
`atol = 1e-6`, computed in float64. Only the end point is kept. Then:

- every component is clipped below at 0, `max(0, ·)` (L113);
- every component is cast to float32 (L115–L118).

The simulator clock `cur_time` is never reset between episodes. The system is autonomous (no
explicit *t* dependence), so this has no effect on the dynamics.

**Term-by-term reading.** The equation *forms* are from the code; the wording quotes [dPR01] §2.2:

- *Logistic growth* `rᵢX(1 − bᵢX)`: "parameters *rᵢ* and *bᵢ* representing the per capita growth rates and
  reciprocal carrying capacities of the two types of cells: *i* = 1 identifies the parameters associated
  with the tumor, and *i* = 2 identifies those associated with the normal tissue."
- *Tumour–host competition* `c₃TN`, `c₄TN`: "two terms representing the competition between tumor and host cells."
- *Immune–tumour interaction* `c₁IT`, `c₂IT`: "the reaction of immune cells and tumor cells can result in either
  the death of tumor cells or the inactivation of the immune cells, resulting in the two competition terms".
- *Immune source and death* `s − d₁I`: "it is reasonable to assume a constant influx rate, *s*. Furthermore, in the
  absence of any tumor, the cells will die off at a per capita rate *d₁*, resulting in a long-term population
  size of *s/d₁* cells."
- *Immune recruitment* `ρIT/(α + T)`: "The presence of tumor cells stimulates the immune response, represented by the
  positive nonlinear growth term for the immune cells … where *ρ* and *α* are positive constants."
- *Drug kill* `aᵢ(1 − e^{−B})·X`: see §4.
- *Drug elimination* `−d₂B`: [dPR01] §5.1 calls *d₂* "the per capita death rate of the drug".

---

## 3. Parameters

Nominal values are set in `AhnODE.activate` (L71–L79). They are re-sampled at **every reset** when
PK/PD variation is enabled (§7).

| Symbol | Code value | Meaning (source) | Units |
|---|---|---|---|
| *r₁* | 1.5 | per-capita growth rate of tumour cells ([dPR01], quoted above) | 1/day (normalised) |
| *r₂* | 1.0 | per-capita growth rate of normal cells. [dPR01]: "time normalized so that *r₂* = 1" | 1/day (normalised) |
| *b₁* | 1.0 | reciprocal carrying capacity of tumour cells | 1/(cell unit) |
| *b₂* | 1.0 | reciprocal carrying capacity of normal cells. [dPR01]: "*b₁⁻¹* ≤ *b₂⁻¹* = 1" | 1/(cell unit) |
| *c₁* | 1.0 | immune-cell inactivation by tumour cells (competition term) | normalised |
| *c₂* | 0.5 | tumour-cell kill by immune cells (competition term) | normalised |
| *c₃* | 1.0 | tumour-cell loss from competition with normal cells | normalised |
| *c₄* | 1.0 | normal-cell loss from competition with tumour cells | normalised |
| *a₁* | 0.2 | drug response coefficient for immune cells ("fraction cell kill") | normalised |
| *a₂* | 0.3 | drug response coefficient for tumour cells | normalised |
| *a₃* | 0.1 | drug response coefficient for normal cells | normalised |
| *s* | 0.33 | immune influx rate. [dPR01]: "Immune Source Rate: *s*, a steady source rate for immune cells in the absence of a tumor" | cells/day (normalised) |
| *ρ* | 0.01 | immune response rate ([dPR01] "Immune Response Rate") | 1/day (normalised) |
| *α* | 0.3 | immune threshold. [dPR01]: "inversely related to the steepness of the immune response curve. When the number of tumor cells, *T*, is equal to *α*, the immune response rate is at half of its maximum value." | cell units |
| *d₁* | 0.2 | per-capita death rate of immune cells ([dPR01] uses the same value, *d₁* = .2) | 1/day |
| *d₂* | 1.0 | per-capita decay rate of the drug ([dPR01] uses the same value, *d₂* = 1) | 1/day |

**Units.** [dPR01] is non-dimensional, and [DTRB24] Table IX lists "–" for every parameter. The
Padmanabhan et al. chapter gives dimensional units (mg⁻¹·L·day⁻¹ etc.), but those belong to its
linear-kill variant and do not transfer to this code. The "Units" column above is therefore only
the normalised reading implied by the equations.

**Discrepancies with [dPR01].** [dPR01] used *ρ* with "a baseline value of 1" and 0 ≤ *s* ≤ 0.5.
It also assumed *c₂* is "larger than the rest" and "0 < *c₃* < *c₂*". The code uses *ρ* = 0.01 and
*c₂* = 0.5 < *c₃* = 1. The code's full value set equals the [dPR03] parameterisation as reproduced
second-hand (see §0). We could not confirm it against the [dPR03] text itself.

**Derived quantities** (computed by us from the equations above; not stated upstream):

- tumour-free, drug-free immune equilibrium: *I\** = *s/d₁* = 1.65;
- drug steady state under a constant dose rate *u*: *B\** = *u/d₂* (= *u* at the nominal *d₂* = 1),
  reached with time constant 1/*d₂* = 1 day;
- maximal per-day kill fractions at *B* = 1: *aᵢ(1 − e⁻¹)* = 0.126 (immune), 0.190 (tumour),
  0.063 (normal).

---

## 4. How chemotherapy acts on the system

1. The action *u* ∈ [0, 1] is a **dose rate**, held constant for the 6-hour step.
2. It drives the drug compartment through first-order kinetics, d*B*/d*t* = −*d₂B* + *u*.
3. The drug kills **all three** cell populations through a saturating "fraction cell kill" curve with
   cell-type-specific coefficients. [dPR01] §2.2: "We assume that the drug kills all types of cells,
   but that the kill rate differs for each type of cell, with the response curve in all cases given
   by an exponential *F(u) = a(1 − e^{−ku})*, where *F(u)* is the fraction cell kill for a given
   amount of drug … we let *k* = 1". The code uses *k* = 1.
4. With *a₂* > *a₁* > *a₃*, the drug hits tumour cells hardest. It also depletes immune cells, which
   weakens immune control of the tumour (*c₂IT*). And it depletes normal cells, which is the toxicity
   that can trigger the death condition (§8).

So dosing has three effects. It shrinks the tumour directly. It reduces *N* (toxicity). And by
reducing *I* it can *slow* tumour control later. The reward (§5) also charges for the dose itself.

---

## 5. Reward function

From `AhnReward.count_reward` (L38–L44), called in `step` at L225–L226:

$$
r_t = \begin{cases}
-100 & \text{if the episode terminates (death) at this step,}\\[2pt]
\dfrac{N_t}{N_0} - \dfrac{T_t}{T_0} - u_t & \text{otherwise.}
\end{cases}
$$

Properties worth knowing:

- **Pre-transition state.** *N_t* and *T_t* are the state *before* the step (`self.cur_state`, which
  is updated only afterwards at L239). The reward for action *u_t* therefore reflects the state the
  action was taken in, not its consequence. The death penalty is the exception: it depends on
  *N_{t+1}*. This is checked in `tests/test_env.py::test_reward_is_computed_from_pre_transition_state`.
- **Patient-relative.** *N₀* and *T₀* are this patient's own initial values (they vary between
  patients when `state_noise > 0`).
- **Not a function of the observation.** The reward depends on the hidden *N* and on the unobserved
  *N₀*, *T₀*.
- **Trade-offs.**
  - *+N_t/N₀* rewards preserving normal tissue. It is ≤ 1/(*b₂N₀*) ≈ 1.11 at the nominal *N₀* = 0.9.
  - *−T_t/T₀* penalises tumour burden relative to baseline. It is −1 at the start and goes to 0
    as the tumour is eliminated.
  - *−u_t* is a linear drug cost.
  - *−100* is a terminal penalty for death. Death also forfeits all later per-step rewards, which
    are positive once the tumour is controlled.
- **Undiscounted episode return** (the metric reported throughout) is Σ_t r_t over at most 600
  steps. Its rough upper limit is 600 × 1.11 ≈ 667. That limit is unreachable because the tumour
  starts at *T₀*.
- **Delayed rewards.** With `delayed_steps > 0` (L228–L236) rewards are accumulated and paid
  periodically. All registered settings use `delayed_steps = 0`.
- **Differences from the paper.** [DTRB24] Eq. (9) is *N/N₀ − T/T₀ + I − u*. The code at the pinned
  commit has **no immune term**. The env metadata `reward_range = (0, 4)` and
  `spec.reward_threshold = 4` (L151, L196) do not describe the actual reward scale.

---

## 6. Action and observation spaces

**Action** (L149–L150): `Box(low=0, high=1, shape=(1,), float32)`, the dose rate *u*. `step`
raises `ValueError` for any out-of-bounds action (L210–L211). The action must be array-like because
`update` reads `action[0]`. In OncoRL every action is clipped to the Box in float32 before stepping.

**Observation** (L147–L148, L168–L179): `Box(low=[0, 0, 0], high=[2, 2, 1], float32)`,
observation = `[T, I, B]`:

$$
o = \operatorname{clip}\!\big(x + \sigma_o \, x \odot \xi,\; [0,0,0],\; [2,2,1]\big),\qquad
x = (T, I, B),\;\; \xi_k \sim \mathcal{U}(-0.5, 0.5)\ \text{i.i.d.}
$$

with σ_o = `obs_noise`. This is multiplicative uniform noise of at most ±σ_o/2 relative to the true
value, followed by clipping to the box.

**Missingness.** With probability `missing_rate` the new observation is replaced by the previous
one (last observation carried forward). The reset observation is never missing.

**Full state.** `info["state"]` holds the full noise-free state (*N, T, I, B*) at every step.
OncoRL logs it for analysis only. Policies receive `obs` alone (see `docs/architecture.md`).

---

## 7. Stochasticity and the five upstream settings

All randomness uses NumPy's **global** RNG, re-seeded by `reset(seed)` through `np.random.seed(seed)`
(L200–L202). Three sources:

- **PK/PD (inter-patient) variability** (L70–L79, `base.uniform_random`). At every reset each of
  the 16 parameters is drawn as *p* ~ 𝒰[*p̄*(1 − *w*), *p̄*(1 + *w*)] with *w* = 0.5 · `pkpd_noise`.
  So `pkpd_noise = 0.1` means ±5 %. The DTRGym README describes this as "10 %".
- **Initial state** (L81–L84). *N₀* ~ 𝒰[0.9(1 ± *w_s*)], *T₀* ~ 𝒰[0.2(1 ± *w_s*)] and
  *I₀* ~ 𝒰[0.005(1 ± *w_s*)], with *w_s* = 0.5 · `state_noise`; *B₀* = 0. With `state_noise = 0`
  every patient starts at (0.9, 0.2, 0.005, 0), which the upstream comment attributes to "case 2"
  of [AP11] (unverified).
- **Process ("state") noise** (L98–L103). At *every* evaluation of the right-hand side, each
  derivative is multiplied by (1 + ε), ε ~ 𝒩(0, `state_noise`²). The noise is redrawn inside the
  function that the adaptive RK45 solver calls several times per step, so this is not a
  well-defined SDE: its effective size depends on solver internals. Because it multiplies the
  derivatives, it **vanishes at equilibria** and only perturbs transients.

| Registered id | obs_noise | state_noise | pkpd_noise | missing_rate | Character |
|---|---|---|---|---|---|
| `AhnChemoEnv-continuous-setting1` | 0.0 | 0.0 | 0.0 | 0.0 | deterministic, every patient identical |
| `AhnChemoEnv-continuous-setting2` | 0.0 | 0.0 | 0.1 | 0.0 | inter-patient PK/PD variation |
| `AhnChemoEnv-continuous-setting3` | 0.2 | 0.1 | 0.1 | 0.0 | + moderate process and observation noise |
| `AhnChemoEnv-continuous-setting4` | 0.5 | 0.2 | 0.1 | 0.0 | + large process and observation noise |
| `AhnChemoEnv-continuous-setting5` | 0.5 | 0.2 | 0.1 | 0.5 | + 50 % missing observations |
| `AhnChemoEnv-continuous` (defaults) | 0.2 | 0.5 | 0.1 | 0.0 | constructor defaults; accepts overrides |

(L291–L317; the *discrete* setting-5 factory uses `missing_rate = 0.75`.) Settings 4 and 5 differ
only in what the agent observes. An open-loop policy therefore produces identical trajectories in
both for the same seed.

---

## 8. Termination and safety-related conditions

- **Death (termination)**, L216–L218: `terminated = True` when *N_{t+1}* < 0.7 · *N₀*, i.e. normal
  cells fall below 70 % of the patient's own initial value. The step returns *r* = −100 and the
  episode ends.
- **Time limit (truncation)**, L219–L221: `truncated = True` when *t* + 1 = `max_t` (default 600
  steps = 150 days, the same treatment horizon as [dPR01]'s "treatment period of 150 days").
- **Edge case.** If the death condition is met on the final step, upstream overwrites it:
  `terminated = False`, `truncated = True`, and the ordinary reward (no −100) is returned
  (L219–L226).
- **Origin of the 0.7 threshold.** [dPR01] imposes a related but different *constraint* in its
  optimal-control problem: "we then require that the number of normal cells stay above
  three-fourths of the carrying capacity, or *N(t)* ≥ .75 for all *t*". We found no source for the
  code's 0.7·*N₀*. [AP11] may contain it, but we could not read it.
- **Nothing else is enforced.** There is no cap on cumulative dose and no immune-cell constraint.
  *B* is bounded only through the action bound (*B\** = *u/d₂* ≤ 1/*d₂*). With PK/PD variation,
  *d₂* can be as low as 0.95, so the true *B* can slightly exceed the observation ceiling of 1 and
  its observation is then clipped.
- **Metrics OncoRL derives from these quantities** (see `src/oncorl/evaluation/metrics.py`):
  - death rate and survival time;
  - normal-cell nadir min *N/N₀* and its margin to the 0.7 threshold;
  - immune nadir and peak drug concentration;
  - cumulative administered dose Σ*u*·Δ*t*;
  - final *T/T₀*.
  The "*T/T₀* < 1 %" response indicator uses a threshold chosen by this project and is not defined
  upstream.

---

## 9. Empirical properties observed with the unmodified simulator

These are outputs of this repository's runs, reproducible with the commands in the README:

- Setting 1, no treatment: *N* crosses 0.7·*N₀* after 73 steps (day 18.25). This is a regression
  test in `tests/test_env.py`.
- With PK/PD variation (settings 2–5), a sizeable fraction of sampled patients die early (within
  roughly 4–9 days) **under every constant dose tested, including the maximum**. On the 100 held-out
  test patients, max dose and the tumour-feedback heuristic each have a death rate of 0.17–0.18. At
  the same time, 42–43 % of patients survive with no treatment at all (death rate 0.57–0.58),
  because the immune response alone controls the tumour (`results/ahn_setting{2..5}/baselines/summary.csv`).
  Returns are therefore strongly bimodal across patients. This is why all comparisons in OncoRL are
  paired on identical patient seeds.
- For every open-loop baseline (constant doses, random doses), settings 4 and 5 produce identical
  results on the same seeds, as expected: missingness only changes what is observed.
