# OncoRL v2: n-step (n = 3) critic targets for TD3 and coordinated MATD3 at κ = 10, five seeds (research only, exploratory)

> **Erratum notice (added 2026-11-20; the report body below is unchanged).** The matched-toxicity values for
> coordinated MATD3 n = 3 in this report extrapolated the straight κ10–κ15 rule frontier beyond its support (DSN
> 6.9–11.1) and overstate its deficits about fourfold (erratum E1, `docs/v2_rl_engineering_audit.md` F3). With the full
> piecewise frontier: C3 − C1 −0.096 → **−0.010** (bootstrap [−0.041, +0.059], seed-level t [−0.042, +0.085]);
> C3 − rule −0.111 → **−0.026** (bootstrap [−0.044, +0.016]); interaction −0.079 → +0.006. TD3 n = 3 − rule is
> unchanged (−0.059, lower under both intervals). The qualitative conclusions stand: no critic-accuracy gain, no
> detectable n = 3 benefit, and 2 of 5 coordinated seeds collapsed. Details:
> [`docs/research/errata.md`](research/errata.md), entry E1.

> **Simulation only.** Synthetic patients drawn from published population models; not a clinically validated
> population. Nothing here makes a claim about real-world dosing safety or efficacy.

## Answers

All results below are pre-specified: all five seeds, clean observations, `best.pt`, validation patients 100–199,
paired patients. Seeds are paired within each algorithm, and intervals are 95%. "At matched toxicity" means tumour
control compared at equal severe-neutropenia days (DSN), against the titration-rule frontier.

| question | answer |
|---|---|
| 1. Does n = 3 improve critic accuracy? | **No.** On-policy calibration is unchanged for TD3 (correlation with realised return 0.385 → 0.386). It is not better in the coordinated seeds that trained stably. Counterfactual ranking is not better either: a higher dose is ranked correctly in 38% of states (n = 1: 39%) for TD3, and 43% (n = 1: 40%) for coordinated MATD3. TD3's errors in valuing dose changes get larger. |
| 2. Does it correct the undervaluation of higher doses in tolerant patients? | **No.** At the 2nd dose, in patients with no toxicity even at full dose, raising one dose to 100 mg/m² gains +0.04 to +0.06 tumour control (TC). The critics still predict a loss: −0.34 (TD3, n = 3) and −0.20 (coordinated, n = 3). Ranking accuracy is 0.37–0.39, against 0.33–0.35 at n = 1. |
| 3. Does it improve TC without disproportionate toxicity? | **TD3: no.** ΔTC −0.008 [−0.025, +0.011]; at matched toxicity −0.017 [−0.047, +0.013]. **Coordinated MATD3: no.** It gains +0.084 TC [+0.034, +0.138], but at +5.6 DSN days [−0.6, +12.1], and is −0.096 [−0.265, +0.058] at matched toxicity. Two of its five seeds collapsed into the maximum-dose policy. |
| 4. Does coordinated MATD3 benefit more than TD3? | **Not at matched toxicity.** The interaction is −0.079 [−0.242, +0.076]. It does benefit more in raw TC (+0.092 [+0.040, +0.152]), but only by adding toxicity. A post-hoc analysis excluding the two collapsed seeds gives +0.045 to +0.069. That depends on how seeds are compared, and is a hypothesis, not a finding. |
| 5. Does either beat the tuned ANC-titration rule at matched toxicity? | **No.** TD3 n = 3: −0.059 [−0.103, −0.022]. Coordinated n = 3: −0.111 [−0.255, +0.016]. The coordinated n = 3 seeds that trained stably reach the rule frontier (+0.012 [−0.009, +0.031], post hoc) but do not exceed it. |

## What happened, in plain English

- **The aim.** The critics systematically underrate higher doses. 3-step targets add up three real rewards before
  relying on the critic's own estimate, so the hope was that critics would learn faster and more correctly that more
  dose helps tolerant patients.
- **The implementation is correct.** It reproduces the original runs exactly when n = 1, matches hand-calculated
  returns, and is used unchanged by both learners.
- **TD3 did not improve.** Its critic became more sharply peaked around its own action: it now dislikes any deviation,
  up or down, even more. Its policy is essentially unchanged and very slightly worse.
- **Coordinated MATD3 became bimodal.**
  - **Collapse (2 of 5 seeds).** Within the first five learning episodes after warm-up, the critic's early,
    strengthened "more dose is better" signal pushed both actors above the 100 mg/m² cap. Once every request is
    clipped at the cap, the actors' gradient is exactly zero by construction, so they can never come back.
    λ rose to its limit while the policy stayed at maximum dose.
  - **Stable seeds (the other 3).** These seeds front-loaded treatment: near-maximum early doses, then a steep late
    taper. That gave more tumour control per mg than the n = 1 seeds, and they reached the rule frontier.
  - **The critics were no better at the single-visit dose-ranking test** even in the stable seeds. The gain looks like
    better credit for dose *timing*, which 3-step returns capture directly, not better valuation of individual dose
    changes.
- **Overall.** Multi-step targets did not fix the critic error they were meant to fix. They made coordinated MATD3
  unreliable, because the clipped dose composition has a region with genuinely zero gradient and no way out.

## 1. Phase 1: audit, implementation and verification

### Audit (code paths)

| item | where | finding |
|---|---|---|
| reward timing | `env.py:239-248` | per transition: tumour = −Δ log SLD_true over the interval; cost = true DSN days in the interval / 7. The last transition runs from the final visit to day 189 |
| discounting | `env.py:247`, `config.py:81` | d = γ^{Δt/21 d}, with γ = 1 in all κ = 10 runs, so d ≡ 1 (checked on replay) |
| termination | `env.py:237-242` | true terminal at the fixed day-189 outcome; no early termination and no time-limit truncation |
| horizon | replay | 8–24 transitions per episode (mean 8.2 TD3 / 8.5 coordinated); holds add 7-day transitions |
| replay | `buffer.py` | capacity 200,000 against about 25,000 transitions per run, so nothing is overwritten. Random-policy warm-up data stays in the buffer for the whole run |
| target | `learners.py` `update` | y = (T − λC) + d (1 − done) min_i Q′_i(o′, π′(o′) + ε), with λ applied at sampling time; Polyak τ = 0.005 |

### Compatibility

- **The reward is additive and undiscounted.** The return from any visit is the Lagrangian sum to day 189.
- **λ is linear.** One episode has one ANC configuration, so λ can be applied exactly to summed components at sampling
  time.
- **Bootstrapping at n = 3.** 64% of targets bootstrap (n = 1: 88%); the rest are full Monte-Carlo returns.
- **Off-policy replay.** The n − 1 intermediate rewards come from the behaviour policy at collection time. This is the
  standard uncorrected n-step estimator, and its bias is measured in §3.7.

### Implementation

- **Where.** `agent.n_step` (default 1) and `oncorl.v2rl.buffer.NStepReplay`. For n = 1, `make_replay` returns the
  original `ComponentReplay`.
- **What is stored.** For transition t, with m = min(n, transitions left):
  - T = Σ_{k<m} (Π_{j<k} d_{t+j}) T_{t+k}, and C likewise;
  - D = Π_{j<m} d_{t+j};
  - done = done_{t+m−1};
  - o′ = o_{t+m}.
- **Learners unchanged.** The learners' existing target becomes the n-step target.
- **Episode ends.** Terminal ends flush without bootstrapping. A truncated end would bootstrap; it is implemented and
  tested, though it never occurs in training.
- **Diagnostics buffer.** Raw 1-step transitions are kept for diagnostics only.
- **No other hyperparameter was changed.** None needed changing for a correct implementation.
- **Configs.** Each n = 3 arm differs from its stored baseline config only in `agent.n_step` (and the output folder).

### Verification

| check | result |
|---|---|
| `tests/test_v2rl_nstep.py` (12 tests) | the buffer against hand-computed trajectories (variable discounts, terminal, truncation, episode boundaries); the learner's actual target for TD3 and coordinated MATD3 against a hand-computed 3-step return with a known bootstrap function; bit-identical resume at n = 3 |
| baselines with the modified code | TD3 and coordinated MATD3 n = 1, seeds 0–4, 260 episodes: identical value by value (`verification/repro_n1_baselines.json`) |
| baseline evaluation | seed-0 recomputation of both baselines (4,400 episodes) identical to the saved evaluation (max difference 0.0). The saved baseline and rule rows were reused (`verification/eval_spotcheck.json`) |
| regression suite | 269 passed; the golden record of pre-existing learners is unchanged |

## 2. Critic-calibration diagnostics (design)

**On-policy return calibration.** At every validation visit (clean, `best.pt`), Q₁(o_t, π(o_t)) is compared with the
realised Lagrangian return-to-go G_t of the same rollout, using the checkpoint's λ. Reported:

- bias and Pearson correlation;
- Spearman correlation within each visit index, i.e. ranking patients at the same decision.

This tests whether the critic predicts the value of *its own* behaviour.

**Counterfactual action-value accuracy.** At the policy's 2nd and 4th administered dose, the trajectory is re-run
with that one dose changed and the policy acting as usual afterwards. Patients 100–199 are used, with identical noise
seeds. Two changes are tested:

- **up:** the dose raised to 100 mg/m²;
- **down:** the dose lowered to max(dose − 20, 5) mg/m².

The critic's predicted value change at the same state is compared with the realised change ΔG. Reported: pairwise
ranking accuracy (up vs own, own vs down, up vs down) and the mean error ΔQ − ΔG, by susceptibility third and by what
was observable at the visit. This tests whether the critic ranks *alternative* doses correctly, which is what the
actor's gradient relies on. "Tolerant-looking" means all measured ANC draws of the course were ≥ 1.0. The
susceptibility thirds are analysis labels only, never policy inputs.

## 3. Results

### 3.1 Primary comparison (all seeds; clean; best.pt; patients 100–199)

| arm | TC | DSN (d) | adj (matched toxicity) | seeds with mean DSN ≤ κ |
|---|---|---|---|---|
| A1 TD3, n = 1 | 0.215 | 9.43 | −0.042 [−0.088, −0.007] | 4/5 |
| A3 TD3, n = 3 | 0.207 | 9.70 | −0.059 [−0.103, −0.022] | 4/5 |
| C1 coordinated, n = 1 | 0.225 | 8.92 | −0.016 [−0.066, +0.020] | 4/5 |
| C3 coordinated, n = 3 | 0.309 | 14.49 | −0.111 [−0.255, +0.016] | 3/5 |
| D titrate-κ10 rule | 0.177 | 6.94 | 0 (frontier) | – |

| contrast | ΔTC | ΔDSN (d) | Δadj |
|---|---|---|---|
| **E_TD3** A3 − A1 | −0.008 [−0.025, +0.011] | +0.26 [−0.67, +1.16] | −0.017 [−0.047, +0.013] |
| **E_MAT** C3 − C1 | +0.084 [+0.034, +0.138] | +5.57 [−0.64, +12.05] | −0.096 [−0.265, +0.058] |
| **INT** E_MAT − E_TD3 | +0.092 [+0.040, +0.152] | +5.31 [−0.90, +11.76] | −0.079 [−0.242, +0.076] |

Unpaired-seed resampling gives the same conclusions: E_TD3 −0.017 [−0.061, +0.028], E_MAT −0.095 [−0.241, +0.038],
INT −0.079 [−0.235, +0.067].

**C3 seeds:**

| seed | TC | DSN (d) | note |
|---|---|---|---|
| 0 | 0.280 | 9.75 | |
| 1 | 0.394 | 22.87 | collapsed: the fixed-100 mg/m² outcome |
| 2 | 0.241 | 8.66 | |
| 3 | 0.238 | 8.29 | |
| 4 | 0.394 | 22.87 | collapsed: the fixed-100 mg/m² outcome |

![frontier](../results/v2rl/nstep_k10/report/frontier.png)

### 3.2 Robustness (all seeds, Δadj)

| setting | E_TD3 | E_MAT | INT |
|---|---|---|---|
| 100–199, clean, best | −0.017 [−0.047, +0.013] | −0.096 [−0.265, +0.058] | −0.079 [−0.242, +0.076] |
| 100–199, medium, best | −0.008 [−0.040, +0.021] | −0.064 [−0.185, +0.050] | −0.056 [−0.185, +0.059] |
| 25–99, clean, best | −0.013 [−0.047, +0.020] | −0.073 [−0.233, +0.074] | −0.060 [−0.221, +0.086] |
| 25–99, medium, best | −0.009 [−0.044, +0.022] | −0.032 [−0.136, +0.065] | −0.022 [−0.128, +0.078] |
| 100–199, clean, last | −0.028 [−0.058, +0.000] | −0.089 [−0.223, +0.035] | −0.061 [−0.195, +0.066] |
| 100–199, medium, last | −0.023 [−0.050, +0.005] | −0.065 [−0.170, +0.026] | −0.042 [−0.150, +0.051] |

- **Raw ΔTC for E_MAT is +0.071 to +0.107 in every setting** (all intervals exclude 0), always with about +4.5 to +5.6
  more DSN days.
- **Frontier slope ×0.5 / ×1.5:** E_TD3 −0.012 / −0.021; E_MAT −0.006 / −0.185; INT +0.007 / −0.165.
- **By ANC model:** E_TD3 is about zero except Ozawa (−0.055 [−0.115, −0.008]; uncorrected).

### 3.3 Post-hoc sensitivity: excluding the two never-feasible coordinated n = 3 seeds (not pre-specified)

The exclusion rule was "never produced a feasible selection checkpoint during training". That is measured on selection
patients 0–24, not on the evaluation patients.

| comparison (clean, best, 100–199) | Δadj |
|---|---|
| C3 (seeds 0, 2, 3) − C1 (seeds 0, 2, 3), seed-paired | +0.053 [+0.017, +0.102] |
| C3 (seeds 0, 2, 3) − C1 (all 5 seeds), unpaired | +0.028 [−0.007, +0.068] |
| INT, seed-paired / unpaired | +0.069 [+0.024, +0.126] / +0.045 [−0.012, +0.106] |
| C3 (seeds 0, 2, 3) vs the rule frontier | +0.012 [−0.009, +0.031] (confirm set −0.023; medium −0.031; last +0.001) |

- **The seed-paired version exaggerates the gain.** It also drops C1 seed 1, the best n = 1 seed (TC 0.270).
- **Conditional on stable training, the coordinated benefit from n = 3 is modest:** about +0.03 to +0.05 at matched
  toxicity.

### 3.4 Critic calibration

**On-policy** (clean; mean over seeds; bias = Q − G):

| arm | bias | Pearson r(Q, G) | Spearman within visit index |
|---|---|---|---|
| A1 TD3 n = 1 | −0.035 | 0.385 | 0.527 |
| A3 TD3 n = 3 | +0.021 | 0.386 | 0.524 |
| C1 coordinated n = 1 | −0.044 | 0.369 | 0.525 |
| C3 coordinated n = 3, all seeds | −0.026 | 0.500 | 0.591 |
| C3, stable seeds 0, 2, 3 | −0.062 | 0.362 | 0.485 |

- **The collapsed seeds look well calibrated only because their policy is constant.** At maximum dose, returns
  depend only on the patient, so they are easy to predict (r = 0.69 and 0.73).
- **No critic predicts outcomes at the first decision** (r ≈ 0), when nothing patient-specific has been observed.

**Counterfactual, at the 2nd administered dose** (`report/counterfactual_calibration.csv`; figure
`report/critic_calibration.png`):

| arm | up to 100 mg/m²: realised ΔG | critic ΔQ₁ | ranking correct | down by 20 mg/m²: realised ΔG | critic ΔQ₁ | ranking correct |
|---|---|---|---|---|---|---|
| A1 | +0.039 [+0.025, +0.055] | −0.283 | 39% | −0.029 [−0.037, −0.022] | −0.146 | 64% |
| A3 | +0.046 [+0.031, +0.060] | −0.423 | 38% | −0.026 [−0.034, −0.019] | −0.287 | 63% |
| C1 | +0.040 [+0.025, +0.059] | −0.262 | 40% | −0.025 [−0.032, −0.018] | −0.095 | 60% |
| C3 (up valid in 682 of 2000 states, because C3 often already doses at 100) | +0.029 [−0.003, +0.043] | −0.337 | 43% | +0.007 [−0.024, +0.042] | +0.154 | 54% |

**Zero-toxicity third, raising the dose:** A1 +0.042 realised vs −0.231 predicted; A3 +0.062 vs −0.336; C1 +0.043 vs
−0.225; C3 +0.037 vs −0.202. Ranking accuracy is 0.35 / 0.37 / 0.33 / 0.39.

**Paired differences, n = 3 − n = 1** (all states, 2nd dose):

| | E_TD3 | E_MAT |
|---|---|---|
| ranking accuracy, raising the dose | −0.013 [−0.059, +0.031] | +0.033 [−0.074, +0.131] |
| error when raising (ΔQ − ΔG) | −0.146 [−0.315, +0.007] | −0.064 [−0.355, +0.082] |
| error when lowering | −0.144 [−0.241, −0.056] | – |

- **Critics are worse than chance at ranking a large increase,** and only moderately better than chance at ranking a
  local decrease. n = 3 changes neither.
- **The critics' preference for the maximum dose improves slightly but stays negative.** On their own post-course-1
  states in zero-toxicity patients, Q(max) − Q(own) is A1 −0.136 → A3 −0.108, and C1 −0.083 → C3 −0.045 (both
  seeds 0, 2, 3) (`probe/critic_dose_preference.csv`).

### 3.5 Tolerant patients and susceptibility thirds (clean)

| third | A1 TC / DSN / dose | A3 | C1 | C3 (all seeds) |
|---|---|---|---|---|
| zero-toxicity | 0.197 / 0 / 620 | 0.177 / 0 / 613 | 0.216 / 0 / 656 | 0.282 / 0 / 707 |
| mid | 0.189 / 5.6 / 555 | 0.173 / 5.7 / 537 | 0.206 / 6.0 / 579 | 0.284 / 10.7 / 642 |
| high | 0.259 / 22.7 / 453 | 0.272 / 23.5 / 450 | 0.254 / 20.8 / 449 | 0.362 / 32.9 / 570 |

- **Coordinated MATD3 gives tolerant patients more useful dose with n = 3,** at no added severe neutropenia:
  ΔTC +0.066 [+0.046, +0.091], Δdose +52 mg/m² [−11, +119].
- **TD3 does not:** ΔTC −0.020 [−0.044, +0.006].
- **The coordinated gain in the mid and high thirds costs much more toxicity:** +4.7 and +12.1 DSN days, almost
  entirely from the collapsed seeds.

### 3.6 Early-cycle behaviour (clean)

- **Delays to the first dose disappear with n = 3.** TD3: 6–9% of episodes → 0–0.3%. Coordinated: 0.6–2.4% → 0%.
- **Dose in courses 1–3 rises for coordinated MATD3.** C3: 269–284 mg/m², against C1 216–246 and the rule 198–240.
- **The stable coordinated n = 3 seeds front-load** (`report/front_loading_by_seed.csv`,
  `report/dose_by_course_stable_seeds_posthoc.png`). Course-1 dose is 95–100 mg/m². The share of total dose given in
  courses 1–3 is 0.62 / 0.44 / 0.47, against 0.46 / 0.37 / 0.42 for the same seeds at n = 1. The dose-weighted day
  is 48–64, against 67–74.
- **TD3 shows no consistent change in timing** across seeds.

![stable-seed dosing](../results/v2rl/nstep_k10/report/dose_by_course_stable_seeds_posthoc.png)

### 3.7 n-step diagnostics (training replay, final networks; `ndiag/`)

| | A1 | A3 | C1 | C3 stable | C3 collapsed |
|---|---|---|---|---|---|
| targets that bootstrap, 1-step / 3-step | 88% / 64% | 88% / 65% | 88% / 64% | 88% / 64% | 88% / 63% |
| target SD, 1-step / 3-step | 0.74 / 0.96 | 0.72 / 0.91 | 0.66 / 0.86 | 0.72 / 0.90 | 11.6 / 11.7 (λ = 5) |
| TD-error SD, 1-step / 3-step | 0.32 / 0.68 | 0.40 / 0.60 | 0.29 / 0.60 | 0.43 / 0.57 | 5.8 / 5.8 |
| replay-policy dose gap, oldest → newest 20% of replay (mg/m²) | 28.7 → 8.8 | 32.5 → 8.6 | 30.3 → 10.2 | 29.1 → 9.7 | 9.2 → 0 |

**Bootstrapping.**

- n = 3 replaces about a quarter of bootstrapped targets with observed returns.
- The n = 3-trained critics fit 3-step targets better (TD-error SD 0.60 vs 0.68 for TD3) but are less consistent one
  step ahead (0.40 vs 0.32).
- The actor's gradient depends on the critic's local action-dependence, and that did not improve (§3.4).

**Return variance.** 3-step targets are about 25% more variable than 1-step targets.

**Replay-policy mismatch.**

- The intermediate actions inside 3-step targets differ from the current policy by 9–33 mg/m² on average. The gap is
  largest for old data, including the random warm-up, which is never evicted.
- It is similar for n = 1 and n = 3, so mismatch is not specific to the n = 3 runs. For n = 3 it does enter the
  targets directly.

### 3.8 The coordinated n = 3 collapse (seeds 1 and 4)

![collapse](../results/v2rl/nstep_k10/report/coordinated_collapse.png)

**What happened, in order.**

1. **Early signal.** After warm-up (episode 100), the n = 3 critics' push toward higher doses at episode 150 was
   0.38–0.41 in the collapsing seeds, against 0.19–0.22 in the other n = 3 seeds and 0.08–0.16 at n = 1.
2. **Full clipping.** By episode 104–105, 100% of replay states had their request clipped at 100 mg/m².
3. **Zero gradient.** Under the clip, ∂request/∂action = 0, so both actors' gradients became exactly 0. Their logged
   gradient norm is 0.0000 for the rest of training.
4. **No escape through exploration.** It was about 120 ± 8 mg/m² before clipping, so it never left the clipped region.
5. **The constraint and critic diverge.** λ climbed to its maximum (5.0) by episode 1,750. The critic's targets
   diverged in scale (critic loss 0.25 → 33). The critic correctly wanted lower doses: at the final checkpoint
   ∂Q/∂dose was −1.0 to −1.3 per 10 mg/m², negative in 74–86% of replay states. The actors could not respond.
6. **Selection kept the collapse.** Neither seed ever had a feasible selection checkpoint. The selection rule therefore
   kept the first least-infeasible checkpoint (episode 249): the maximum-dose policy.

**Why TD3 is immune.** TD3's tanh output never reaches the bound exactly, so its gradient is attenuated, never zero.

**Why this didn't happen at n = 1.** At n = 1 the request was clipped in 13–27% of states, never all, in 5 of 5 seeds.

**Compliance:**

| | A1 | A3 | C1 | C3 |
|---|---|---|---|---|
| seeds with mean DSN ≤ κ, clean | 4/5 | 4/5 | 4/5 | 3/5 |
| seeds with mean DSN ≤ κ, medium | 2/5 | 2/5 | 2/5 | 1/5 |
| mean DSN by ANC model (Friberg / Hansson / Kloft / Ozawa) | – | – | 4.8 / 10.8 / 12.2 / 7.9 | 7.8 / 17.2 / 20.3 / 12.7 |

### 3.9 Training dynamics (`report/training_dynamics.*`)

**Median λ over episodes 1500+:**

| | A1 | A3 | C1 | C3 stable | C3 collapsed |
|---|---|---|---|---|---|
| median λ | 0.04–0.08 | 0.07–0.11 | 0.05–0.10 | 0.09–0.11 | 5.0 |

**Training DSN** stays at about κ, except in the collapsed seeds (23–24 days).

**Best checkpoints:**

| | best episodes |
|---|---|
| A3 | 2499, 2999, 1749, 2249, 2749 |
| C3 | 249, 249, 1749, 1499, 249 |

C3 seed 0, which trained stably, also selected its first checkpoint.

## 4. Interpretation

1. **The premise failed.** n = 3 did not make the critics more accurate, either on their own behaviour or on
   alternative doses. The undervaluation of higher doses persists (ranking accuracy below chance) for both algorithms.
   That rules out short-horizon bootstrapping bias as the main cause of the critic error.
   - **Remaining hypothesis (untested):** extrapolation. Exploration noise is about 7.5 mg/m², and the critics rank a
     20 mg/m² decrease better (60–64%) than a jump to 100 mg/m² (38–43%). That would fit an extrapolation error in
     the action dimension. It needs its own diagnostic.
2. **Policy improvement without better critics,** in the stable coordinated seeds. The improvement came through dose
   *timing*: front-loading followed by a late taper.
   - Multi-step returns credit an early dose's multi-cycle tumour effect directly, so they can improve the valuation
     of timing while single-visit ranking stays wrong.
   - This is consistent with the data: front-loading appears in 3 of 3 stable pairs and not in TD3. Front-loading
     also gives more tumour control per mg in this simulator (time-only taper rule vs fixed dose).
   - It is post hoc, rests on three seeds, and was not tested causally.
3. **Why n = 3 performed worse:**
   - **TD3.** Higher target variance, and a critic more sharply peaked at its own action (|∂Q/∂dose| 0.114 vs 0.084
     per 10 mg/m²), with no gain in ranking. The net effect is a small, non-significant loss.
   - **Coordinated MATD3.** The dominant problem is not bootstrapping or variance. It is the interaction between a
     faster, stronger early value signal (from n-step returns on random-policy warm-up data) and a composition whose
     upper clip is an absorbing zero-gradient region. Replay-policy mismatch was similar across arms and is not the
     discriminating factor.
4. **Toxicity.** The raw TC gains of coordinated n = 3 cost disproportionate toxicity: +5.6 DSN days, and mean DSN
   above κ. In tolerant patients its extra dose was genuinely useful, with no severe neutropenia.

## 5. Recommendation

1. **Do not adopt n = 3 targets.** They do not improve critic accuracy. They do not improve TD3. They make coordinated
   MATD3 unreliable: 2 of 5 seeds collapse irrecoverably.
2. **Before any further critic-target experiment on coordinated MATD3, the composition's absorbing clip has to be
   addressed.** This would be a change to the fixed architecture, so it needs approval.
   - **Option A:** a bounded composition with non-vanishing gradient, e.g. squashing D_tox + ΔD smoothly instead of
     hard-clipping.
   - **Option B:** delay actor updates until the critic has seen non-random data.
   - Either is a single-mechanism change with its own n = 1 baseline.
3. **For the critic error itself, the next step should be diagnostic, not training.** Map counterfactual ranking
   accuracy against deviation size (for example ±10, ±20, +40 mg/m² and 100 mg/m²), using existing checkpoints. That
   would test the extrapolation hypothesis before committing to a remedy.
4. **The stable-seed front-loading result is a hypothesis worth keeping,** that multi-step credit helps the coordinated
   policy learn timing. Testing it requires (2) first.

## 6. Limitations

- **Exploratory scope.** Five seeds per arm. Intervals crossing 0 are not evidence of no effect or of equivalence.
  The interaction test has low power.
- **The post-hoc exclusion analysis is not pre-specified.** It conditions on a training outcome, and its size depends
  on seed pairing (§3.3).
- **Patients 25–99 are not untouched.** They were used in earlier reward-design work and as the confirmation set of
  previous studies.
- **The counterfactual test covers single-visit changes at the 2nd and 4th dose only.** It does not test first-dose
  or timing changes.
- **Medium noise is off-distribution** for every arm (all trained on clean observations).
- **The frontier is linear.** Contrasts that differ in DSN depend on its slope (§3.2).

## 7. Reproduce

```bash
.venv/bin/python -m pytest tests/test_v2rl_nstep.py                         # implementation correctness
.venv/bin/python scripts/v2rl_coordinated.py repro --episodes 260 --out <dir> \
    --runs results/v2rl/pilot/td3_clean_k10/seed_{0..4} results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_{0..4}
PARALLEL=10 bash scripts/v2rl_nstep_k10.sh                                  # trains the two n = 3 arms
bash scripts/v2rl_nstep_pipeline.sh                                         # evaluation, verification, calibration,
                                                                            # diagnostics, probes, report
.venv/bin/python scripts/v2rl_nstep_figures.py                              # supplementary figures
```

**Outputs** are in `results/v2rl/nstep_k10/`:

- `verification/`, `eval/`, `intervention/`, `calibration/`, `ndiag/`, `probe/`, `report/`;
- checkpoints in `td3-n3_clean_k10/` and `matd3_seq-adj20-n3_clean_k10/`.

Nothing was committed or merged, and no historical result was modified.
