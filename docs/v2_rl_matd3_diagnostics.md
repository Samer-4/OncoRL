# OncoRL v2: why MATD3 underperforms TD3 at κ = 10 (diagnostics on existing checkpoints; research only)

> **Simulation only.** Synthetic patients drawn from published population models (not a clinically validated
> population). The 0–100 mg/m² range is an exploratory simulated dose range, not a dosing recommendation. Nothing here
> makes a claim about real-world dosing safety or efficacy.

## Scope and method

No model was trained, retrained or modified. The simulator, reward, constraint and test cohort were not touched.

**Data**

- **Saved evaluations.**
  - History study: `results/v2rl/history_k10/eval` (arms A TD3, B TD3-history, C MATD3 hard-min and D MATD3-history;
    seeds 0–4; validation patients 100–199 × 4 ANC models; clean and medium noise).
  - κ = 10 study: `results/v2rl/study_k10`. These are the four MATD3 coordination variants on the same patients.
- **Deterministic replay of the already-saved validation episodes** (`best.pt`, same keys and noise seeds).
  - **Why:** to recover the full observation vector at each visit, because the saved table kept only 7 features.
  - **Check against the saved table:** all 134,886 visits match. Dose differs by at most 5×10⁻⁵ mg/m² (CSV
    rounding) and severe days match exactly (`replay_check.json`).
  - **Shadow observations for medium-noise visits:** the same state with true labs and scans, with or without the
    missing values. The shadow code reproduces clean observations exactly (max difference 0, `shadowcheck`).
- **Network probes.**
  - Forward and backward passes of the saved actors and critics at the played states (`best.pt`).
  - The same on each run's own training replay buffer (`last.pt`).

**Susceptibility**

- **Definition:** a patient's DSN under fixed 100 mg/m² every cycle, on the same patient and ANC model. It does not
  depend on any policy.
- **Thirds:**
  - **low:** DSN = 0 for *every* patient;
  - **mid:** 0–34.75 days;
  - **high:** 34.75–87.5 days.

**Code paths examined**

| what | where |
|---|---|
| executed dose = min(proposal, ceiling) | `src/oncorl/v2rl/env.py:209` |
| hard-min | `src/oncorl/v2rl/combiner.py:28` |
| critic input Q(o, a_O, a_X, m = min) (`raw_and_min`) | `src/oncorl/v2rl/learners.py:288-296` |
| actor update: loss = −Q1(o, π_O, π_X, min), joint backward, gradient clip 10 | `learners.py:177-210` |
| exploration: independent N(0, 0.15) on each actor's action, then the min | `learners.py:131` |
| TD target min(Q1′, Q2′) | `learners.py:152` |
| pooled Lagrangian reward r = tumour − λ·cost (cost in DSN weeks), λ dual update on mean DSN | `learners.py:145`, `train.py:43-65` |

Tables are written by `scripts/v2rl_matd3_diagnostics.py` to `results/v2rl/history_k10/diagnostics/`. Gradients are
quoted per +10 mg/m² of executed dose, in tumour-control (TC) units.

## Findings at a glance

| # | finding | MATD3-specific? |
|---|---|---|
| F1 | Every agent under-doses patients who tolerate full dose. The critics value the maximum dose *below* the current dose in exactly these patients. | no (worse in MATD3) |
| F2 | Under the hard-min, the oncology actor can cap the dose, but its inputs barely identify tolerant patients. | yes |
| F3 | The raw-proposal critic inputs create large "phantom" credit, and the non-binding actor gets misleading gradients. Removing this channel did not help in the κ = 10 study. | yes |
| F4 | Taking the min of two independently-noised actions biases exploration downward. MATD3 tried high doses in tolerant states about half as often as TD3. | yes |
| F5 | MATD3-history delivers its dose later, so it gets less tumour control per mg in susceptible patients. | yes |
| F6 | The 81–87% κ-exceedance in the high-risk third is mainly a property of the pooled-mean constraint. Most of it is not a policy failure. | no |
| F7 | Medium noise moves the agents' inputs off their training distribution, and the agents shift dose more than the rules do. This is consistent with distribution shift but not MATD3-specific. | no |

## 1. Coordination and gradients

### Who sets the executed dose

Percentage of visits where the toxicity ceiling binds (`coordination.csv`; clean, 100–199):

| | by seed 0–4 | Friberg / Hansson / Kloft / Ozawa | low / mid / high susceptibility |
|---|---|---|---|
| C MATD3 | 59.5, 52.2, 87.6, 61.5, 68.9 | 60.2 / 68.6 / 69.2 / 65.6 | 57.5 / 66.5 / 73.5 |
| D MATD3-history | 53.3, 43.3, 63.7, 46.1, 67.5 | 48.8 / 62.3 / 60.3 / 49.6 | 40.5 / 56.7 / 67.3 |

- **Confirmation set and medium noise:** the confirmation set (patients 25–99) and medium noise give the same pattern,
  for example C 59.0 / 68.6 / 75.2 by third.
- **The ceiling binds most in susceptible patients, but also often in patients who never have severe neutropenia.**
- **Zero-toxicity patients by decision course** (`zero_tox_tertile_by_course.csv`):
  - **Course 2:** the ceiling binds in 81% (C) and 77% (D) of decisions and cuts the dose to 68–72 mg/m². This happens
    although none of these patients had a measured draw below 0.5 in course 1.
  - **Courses 4–6:** the oncology proposal itself is the limit: 64–74 mg/m² for C (82 for D), with the ceiling at
    85–95.

### What the actor gradient is (learners.py)

- **Critic and actor loss.** The critic sees (o, a_O, a_X, m), with m = min(a_O, a_X). Each actor is updated through
  −Q1 evaluated at both actors' current actions.
- **Gradient decomposition.** Let g_O = ∂Q/∂a_O and g_X = ∂Q/∂a_X be the raw-channel gradients, and g_m = ∂Q/∂m.
  - The binding actor receives g_own + g_m. That is the critic's **executed-dose gradient** E: its estimate of the
    value of changing the dose.
  - The non-binding actor receives only its raw-channel gradient.
- **The environment ignores the non-binding proposal locally.** That makes the non-binding actor's whole gradient
  *misleading*: it is credit the environment does not pay.
- **Zero gradients come from the tanh bound.** A gradient is "zero" when the actor's tanh output is saturated
  (|a| > 0.99), which attenuates the parameter gradient by at least 50×.

### Magnitudes, directions, saturation (`gradients_validation.csv` on played states; `gradients_replay_last.csv` on training replay)

| quantity (clean, 100–199) | A / B TD3 | C MATD3 | D MATD3-history |
|---|---|---|---|
| executed-dose gradient \|E\| per 10 mg | 0.04–0.09 | 0.06–0.09 | 0.07–0.09 |
| mean E per 10 mg (sign) | −0.03 to +0.02 | −0.01 to +0.01 | −0.03 to +0.02 |
| states with E > 0 | 42–58% | 45–53% | 42–57% |
| non-binding actor gradient / \|E\| | – | 0.65–0.94 | 0.66–0.77 |
| non-binding gradient sign agrees with E | – | 46–55% | 44–52% |
| **phantom ΔQ**: move the non-binding proposal to the binding one, executed dose unchanged (true value 0) | – | **0.09–0.13** | **0.10–0.15** |
| critic ΔQ for executed ±10 mg | −0.01 to −0.03 | −0.01 to −0.02 | −0.01 to −0.02 |
| oncology actor pinned at 100 mg/m² (tanh-saturated) | – | 16–74% of visits | 22–35% |
| non-binding actor saturated | – | 32–75% | 36–50% |
| binding actor saturated (zero gradient on the actor that sets the dose) | – | 1–9% | 2–15% |

The training-replay values (`last.pt`) are similar: non-binding/|E| 0.65–0.82, sign agreement 45–55%, phantom
0.08–0.15.

**What this means:**

- **Misleading credit is large.** The critic gives 0.09–0.15 TC units of value to a proposal the environment ignores.
  That is 4–10× its own value for a real ±10 mg change, and larger than the TD3–MATD3 gap itself. The non-binding actor
  is pushed with magnitude comparable to the real gradient, in a direction no better than chance.
- **Zero gradients mainly affect the pinned oncology actor.** It sits at 100 mg/m², where it cannot learn, which is
  harmless while it doesn't bind. The actor that sets the dose is rarely saturated.

**Removing the misleading channel did not fix MATD3** (existing κ = 10 runs). The executed-dose critic, Q(o, m), has
no raw channel and therefore no phantom credit.

| | TD3 | hard-min | hard-min + executed-dose critic |
|---|---|---|---|
| tumour control | 0.215 | 0.149 | 0.165 |
| matched-toxicity gap to the frontier | −0.042 | −0.061 | −0.071 |
| zero-toxicity cumulative dose (mg/m²) | 620 | 587 | 600 |

So F3 is real but is not the main cause.

**Pinned oncology actor and outcome.** Across all 25 existing MATD3 runs, the more often the oncology actor is pinned
at 100 (so the toxicity actor alone sets the dose), the better the matched-toxicity tumour control. Spearman 0.50,
p = 0.011 (`matd3_oncology_saturation_vs_outcome.csv`). This is post hoc and correlational.

## 2. Action behaviour (`actions.csv`)

- **No actor collapsed into a constant.**
  - The executed dose varies by 20–28 mg/m² across patients on the same visit day in every arm. The titrate-κ10 rule
    varies by 15.5.
  - Dose tracks susceptibility (Spearman −0.57 to −0.69).
- **MATD3 is more schedule-driven.** Visit day explains 21–63% of the variance in MATD3's executed dose, against 10–32%
  for TD3. For C seed 0 it explains 63% of both the ceiling and the dose.
- **The oncology actor is often pinned at the upper bound.** This happens in 16–74% of visits (C seed 2: 74%). In
  those states MATD3 is effectively a single toxicity actor.
- **Requested holds per episode:** TD3 0.05–0.58, C 0.13–1.02, D 0.08–2.20.
  - Holds mostly come from the ceiling going below 5 mg/m² (C seeds 0 and 3: 91–97%; D seeds 2 and 4: 97–99%).
  - In C seed 4, 87% of holds come from the oncology proposal.
  - D seed 4's repeated-hold loops come from both actors.

## 3. High-risk patients (`high_risk_by_policy.csv`, `hidden_severity.csv`, `critic_calibration.csv`)

**Exceedance in the high-risk third is mostly a population-average effect.** The constraint is E[DSN] ≤ κ pooled over
patients. The table shows every policy on the same patients:

| policy | population DSN | % of high third with DSN > κ |
|---|---|---|
| titrate κ5 / fixed 42.5 (κ5) | 2.6 / 3.2 | 26 / 35 |
| titrate κ10 / fixed 55 (κ10) | 6.9 / 7.0 | 64 / 62 |
| taper κ10 | 7.3 | 79 |
| C / B / D / A | 7.9 / 8.8 / 8.9 / 9.4 | 81 / 82 / 87 / 85 |
| taper κ15 / titrate κ15 | 9.4 / 11.1 | 92 / 91 |

- **Even rules tuned for κ = 10 leave most high-risk patients above κ.** The κ10-tuned titration rule leaves 64% above,
  and fixed 42.5 mg/m² every cycle still leaves 35%.
- **The policy component is modest.** At matched population DSN, the agents sit about 4–10 points above the titration
  line (about 77% at DSN 8.9), level with the time-only taper.
- **The excess accrues after feedback, not in course 1.** Course 1 alone exceeds κ in only 1.2–1.8% of high-risk
  episodes for the agents (5.8–6.3 DSN days). The remaining 13.5–16.9 days accrue in courses 2–8, after feedback is
  available.
- **The objective prices individual toxicity cheaply.**
  - **Training multiplier:** median λ over the second half of training is 0.04–0.07 per DSN-week (arm means; seeds
    0.02–0.09).
  - **Frontier's marginal rate:** 0.23 TC per DSN-week.
  - **Consequence:** an extra week of severe neutropenia for one high-risk patient costs the agents almost nothing.
    This is a property of the objective, not a broken toxicity actor.
- **Part of the toxicity is invisible to every policy.** In the high third, 12–16% of course-ending visits had a true
  nadir below 0.5 that no measured draw caught. That is 23–27% of truly severe courses, and 38–41% in the mid third.
  The true nadir falls at day 9.2–9.5 (median), while draws are taken on days 7 and 14. (The low-third "100%" in that
  table comes from a single course and is not meaningful.)
- **The critic is not a toxicity predictor.** It predicts the λ-weighted return, not toxicity.
  - **Weak prediction:** within the high third, Q correlates 0.19–0.21 with the realized return and *underestimates*
    it by 0.03–0.06.
  - **No measurable link to future toxicity:** the regression coefficient of Q on realized future DSN-weeks is −0.008
    to +0.011. That is statistically indistinguishable from both zero and the expected value (≈ −λ × its 0.16–0.19
    coefficient on tumour return).
  - **Why:** at the trained λ, toxicity is a small part of the critic's target.

### The main policy failure is in the zero-toxicity third, not the high-risk one (F1)

**Extra dose is free and helpful in this third.**

- Every evaluated policy, including fixed 100 mg/m² every cycle (maximum exposure), produces DSN = 0 here.
- Tumour control rises monotonically with dose: fixed 55 → −0.04, 67.5 → 0.07, 77.5 → 0.15, 100 → 0.33.

**The agents under-dose these patients anyway.** They give 587–650 mg/m² of a possible 800, for TC 0.12–0.20 against
0.33.

**The tolerant patients are identifiable from what the agents observe.**

- Course-1 measured minimum ANC separates them from the rest with AUC 0.91–0.93.
- A linear probe on each actor's inputs gives AUC 0.92–0.95 for the toxicity-actor and joint inputs, but only
  **0.58–0.84** for the oncology actor (`identifiability.csv`).

**The critics value the maximum dose below the current one** (`critic_dose_preference.csv`). After course 1 in this
third:

- Q(maximum dose) − Q(current dose) = **−0.12 to −0.16** (mean by arm). Only 35–39% of states prefer the maximum.
- Both +10 and −10 mg/m² look worse (−0.01 to −0.02), so the critic has a peak at the current action.

**High doses were in the training data.** In tolerant-looking training states, 12–25% (TD3) and 5–15% (MATD3) of
transitions used ≥ 95 mg/m² (`replay_coverage.csv`). So this is not simply missing data. The cause of the critic's
error is not identified.

**This shortfall matches each agent's whole gap to the rule frontier.** Against the 0.33 achievable in this third, the
population-weighted TC loss is:

| arm | loss in zero-toxicity third | gap to frontier |
|---|---|---|
| A TD3 | 0.046 | −0.042 |
| B TD3-history | 0.044 | −0.028 |
| C MATD3 | 0.070 | −0.061 |
| D MATD3-history | 0.046 | −0.055 |

- **C vs A:** C loses 0.024 more than A in this third, which accounts for the matched-toxicity C − A gap (−0.019).
- **D vs B:** the difference here is only −0.002. Their remaining gap (P3 = −0.027) lies in the mid and high thirds.
  There, D gives as much dose as B (571 vs 551 and 438 vs 438 mg/m²) but later: 38% / 47% of it in courses 1–3,
  against 41% / 50%. D gets less TC (0.156 vs 0.178 and 0.209 vs 0.253) (F5). Front-loading pays in this simulator:
  the time-only taper reaches TC 0.15 at 416 mg/m², against 0.03 at 440 mg/m² for fixed 55, at similar DSN.

## 4. Observation noise (`noise_shift.csv`)

**At the outcome level, the agents degrade more than the rules.** From clean to medium noise:

- Agents' DSN rises by +0.7 to +1.2 days (arm means; seeds −0.6 to +2.3), with tumour control about unchanged.
- The rules change by −0.10 (titrate κ10), +0.65 (titrate κ15) and −0.09 (nadir-guided).

**Same-state decomposition** (each medium-noise visit compared with its clean shadow):

| mean \|Δ executed dose\| (mg/m²) | A | B | C | D |
|---|---|---|---|---|
| total | 14.8 | 13.8 | 11.6 | 12.3 |
| from noise in measured values | 12.2 | 10.5 | 9.3 | 8.8 |
| from missing values (all visits / visits with missing data) | 4.6 / 15.6 | 5.5 / 17.4 | 3.6 / 12.0 | 4.5 / 13.6 |
| from the untrained missingness-flag weights alone (all / with missing data) | 1.6 / 5.4 | 1.4 / 4.4 | 1.6 / 5.3 | 0.8 / 2.6 |
| visits with a feature outside the clean-training range (0.1–99.9%) | 21% | 26% | 21% | 28% |
| … the same states seen cleanly | 0.8% | 2.6% | 0.9% | 4.1% |
| … visits with missing data (noisy vs clean view) | 67% vs 1.2% | 75% vs 5.1% | 67% vs 1.5% | 78% vs 6.1% |

- **The size of the dose shift tracks how far off-distribution the input is**, weakly: Spearman 0.23–0.26 against
  the increase in Mahalanobis distance.
- **The two seeds that cut dose under noise are the two most off-distribution.** B seed 0 and D seed 0 cut cumulative
  dose by 45–61 mg/m². They also have the most out-of-range visits (33% and 38%) and the largest same-state shifts
  (−5.8 and −12.4 mg/m² mean).
- **This is consistent with distribution shift, but correlations do not establish causality.**
- **The untrained missingness weights are a small direct contributor** (1–2 mg/m² on average). The zero-filled values
  themselves matter more.
- **Noise does not explain the MATD3 gap.** C is the *least* noise-sensitive arm, and MATD3 also trails on clean
  observations.

## 5. Interventions (ranked; at most two)

1. **Toxicity-led residual coordination in place of the hard-min.**
   - **Design:** executed d = clip(d_X + r_O, 0, 100). Here d_X ∈ [0, 100] is the toxicity actor's dose and
     r_O ∈ [−R, +R] is a bounded oncology adjustment. The executed-dose critic Q(o, d) is the existing
     `critic_input=executed`.
   - **What it addresses:**
     - **F2:** the dose level is set by the actor whose inputs identify tolerant patients (AUC 0.93). The oncology
       actor (AUC 0.58–0.84) can move the dose by at most R, instead of capping it.
     - **F3:** there is no raw channel, so no phantom credit. Both actors get the critic's chain-rule gradient
       whenever d is inside the bounds, so there is no dead zone.
     - **F4:** the exploration noise adds rather than passing through a min.
   - **What it does not address:** F1, the critics' undervaluation of dose in tolerant patients, which TD3 shares. The
     expected benefit is therefore to close the MATD3-specific part of the gap (about 0.02–0.03 TC), not to beat TD3
     or the rules.
   - **Why not plain multiplicative coordination** (d = d_O × s_X)? It keeps the oncology proposal as an upper bound
     on the dose, which is exactly F2.
2. **Noise- and missingness-matched training** (train under the medium observation model).
   - **What it addresses:** F7, and the documented untrained missingness inputs (§3b of the architecture doc).
   - **Limits:** it is not MATD3-specific, and the evidence for it is correlational. Lower priority.

**Not recommended now: tail-risk-aware optimisation** (CVaR or per-patient DSN constraints).

- **It targets a definitional effect, not a policy failure.** The evidence attributes high-risk exceedance mainly to
  the pooled-mean constraint, the extreme susceptibility of these patients, and nadirs the lab schedule doesn't
  catch.
- **It addresses none of F1–F5.**
- **It would change the constraint definition.** Rule baselines would have to be re-tuned for the same tail metric.
- **When it would fit:** as a separate research question, if per-patient toxicity becomes an objective.

## 6. Proposed next experiment (awaiting approval; nothing has been run)

**One mechanism change:** the combiner, hard-min → toxicity-led residual.

**Comparator:** the existing `matd3-hard_min-exec_clean_k10` seeds 0–4, which already use the executed-dose critic.
TD3 (A) and the tuned rules serve as references.

**Configuration:** identical to `configs/v2rl/pilot.yaml`: κ = 10, the same λ schedule, 3000 episodes, clean
training, base observation layout, and selection on patients 0–24. R is pre-specified at 20 mg/m² and not tuned. The
simulator and environment are unchanged: the learner computes d, and the environment receives it as a single request.

**Pre-checks:**

1. **Reproduction:** retrain the comparator for 160 episodes with the current code and require bit-for-bit
   reproduction before reusing it (as was done for TD3 and hard-min).
2. **Optional one-step counterfactual rollouts.** At one visit, deviate to 100 mg/m² in zero-toxicity patients on
   validation patients 100–199, using existing checkpoints. This would measure the true one-step value directly. It
   is the only way to confirm the sign of the critic error in F1. It needs about 10 minutes of simulation and your
   approval, because it is new simulation.

**Endpoints, pre-specified.**

- **Primary:** matched-toxicity Δadj, residual − hard-min-executed-critic (clean, `best.pt`, patients 100–199).
- **Mechanistic:**
  - cumulative dose and TC in the zero-toxicity third (DSN ≡ 0 there, so no trade-off confound);
  - the course-2 dose cut in that third;
  - gradient magnitudes for both actors.
- **Secondary:** confirmation set 25–99, medium noise, and the contrast against TD3.

**Power.** With five seeds per arm, the minimum detectable difference is about 0.13 TC and 190 mg/m² of cumulative
dose in the zero-toxicity third. The seed SD of the comparator is 0.07 TC and 97 mg/m². The plausible effect is
smaller than that, so a five-seed result is exploratory. Eight new seeds, plus three more comparator seeds, would
tighten it.

**Compute:** about 1 h of wall time for 5 parallel runs, plus about 15 min of evaluation.

## Limitations

- **Relationships, not proof of cause.** Most results relate network outputs to outcomes on 5 seeds per arm.
  Correlations across seeds (n = 25 for the saturation analysis) are post hoc.
- **The "true" local value of extra dose in the zero-toxicity third is inferred, not measured.** It comes from
  outcomes across policies (DSN 0 under every policy, monotone TC), not from one-step counterfactual rollouts.
- **The shadow observations approximate a clean observer.** They replace measured values with true values at the same
  state. The policy's trajectory is not re-run.
- **Gradient magnitudes describe the deterministic policy at its played or replay states.** They are not averaged
  over training.

## Reproduce

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/v2rl_matd3_diagnostics.py shadowcheck
OMP_NUM_THREADS=1 .venv/bin/python scripts/v2rl_matd3_diagnostics.py replay --workers 7   # ~13 min, verified vs saved
.venv/bin/python scripts/v2rl_matd3_diagnostics.py analyze
.venv/bin/python scripts/v2rl_matd3_diagnostics.py extras
```
