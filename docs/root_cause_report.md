# Root-cause investigation: why multi-agent RL has not won, and whether it can

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness. Meeting a simulated toxicity budget is not
> a clinical safety guarantee.

- **Branch:** `research/root-cause-investigation`, from `4f20e1a`. `main` is untouched and nothing is pushed.
- **Specification:** [`root_cause_specification.md`](root_cause_specification.md) (`da3ae95`), committed before the
  corrective experiments.
- **Code:** `src/oncorl/v2rl/contrib/rootcause/`. **Outputs:** `results/studies/root_cause/`.
- **Data:**
  - development patients only: validation 25–99, mostly 25–49;
  - training-cohort patients for tuning, priors and supervised training;
  - the reporting patients 100–199 are used only to re-score stored evaluations (rule audit, §4); no sealed or audit
    cohort is accessed.
- **Labels used for every conclusion:** **confirmed**, **strongly supported**, **unresolved**, **disproven**.

## Summary

1. **The environment is numerically correct and identical across architectures.**
   - **Agreement:** every check passed. An independent Numba re-expression of the environment agrees with `DosingEnv`
     to 4e-16 in tumour control, with identical severe-neutropenia days, on 240 random schedules and 360 closed-loop
     rule episodes.
   - **Biological validity:** not testable here.
2. **The comparisons were fair in the sense intended, apart from two documented confounds.**
   - **Shared inputs:** all arms received the same patient and noise streams per seed and the same critic
     update-to-data ratio.
   - **Warm-up confound:** Stage 1 used a 30-episode warm-up, the full-scale runs 100.
   - **SAC entropy cap:** SAC's target entropy of −1 caps its deterministic dose at 95.7 mg/m², structurally
     disadvantaging it where the optimum is the 100 mg/m² boundary.
3. **The problem's structure makes the oncology decision redundant (confirmed, analytic and numerical).**
   - **Tumour response:** tumour control is an increasing, concave function of the dose vector; the closed form matches
     the simulator to 5e-15.
   - **Oracle:** in 100 of 100 development pairs, the full-information oracle never improves on front-loaded maximum
     feasible dosing.
   - **Consequence:** the only real decision is how much toxicity to accept, and when. Ceiling × fraction and
     hierarchical budget allocation both reduce to that one decision.
4. **There is large headroom, and it is a toxicity-information problem, not a tumour-critic problem.**
   - **Full-information headroom:** on the same development pairs, the oracle reaches 0.50 tumour control at
     2.8 severe days with no patient over budget, against 0.32 at 3.4 days for the best learner. It gives tolerant
     patients 100 mg/m² every cycle; every policy, the rule included, under-doses them by 0.15–0.30 tumour control.
   - **Corrections that remove the tumour critic do not help.** Both pre-registered corrections dose up to the learned
     toxicity boundary (C1 on existing checkpoints, C2 trained). They raise dose and tumour control but move along the
     frontier, with 18–34 more percentage points of patients over budget. The learned toxicity models cannot
     tell which patients tolerate 100 mg/m².
   - **Measured-information headroom:** a measured-information planner recovers part of the patient-specific
     information: updating is worth +0.17 to +0.21 adj over the population prior. But its belief is over-confident (27–35%
     of patients over budget against a 10% target), so it lands on the rule frontier. The privileged planner, with the
     same plan family, is +0.15 to +0.17 above it.
5. **The published rule frontier was too weak.**
   - **Richer frontier:** a richer titration family (with escalation), tuned on training patients exactly like the
     published rules, dominates the published frontier.
   - **Calls that disappear:** several earlier "above the rule" calls (SAC, MASAC and MAn on clean observations; LXn on
     clean) are no longer called.
   - **Call that survives:** noise-trained lexicographic TD3 under medium noise (+0.052, called).
6. **Tumour critics are "at chance" for four reasons, and it barely matters for decisions.**
   - **Small action effect:** the dose effect is about 1/16 of the between-state variation.
   - **Known direction:** it is "up" in 99.8% of fixed-continuation cases, so balanced accuracy only scores rare
     exceptions.
   - **Unobservable magnitude:** the magnitude depends on tumour sensitivity, which two scans in 168 days cannot reveal.
   - **Replay coverage:** deterministic-policy replay covers a narrow dose band.
7. **Further multi-agent research on this formulation is not justified.** The strongest defensible alternative is a
   single-agent, model-based toxicity-budget controller with explicit state estimation, benchmarked against a properly
   tuned escalating rule (§10).

## 1. Environment correctness (Phase 1.1)

Code: `rootcause/envaudit.py`, `rootcause/fastsim.py`; outputs `results/studies/root_cause/environment/`.

| check | method | result | status |
|---|---|---|---|
| PK | 1-h infusion then 2000-h washout: eliminated / administered, AUC × CL / dose (typical and extreme CL, V1) | 1 ± 5e-15 | confirmed |
| ANC integration | production scheme vs the implicit Radau reference (rtol 1e-11) on 40 individual patients × realistic 8-dose schedules | max relative ANC error 0.014% (Friberg, Kloft, Hansson); 2.1% in one deeply neutropenic Ozawa patient (DSN 71.75); **0** six-hourly severe-indicator flips; identical DSN | confirmed |
| Tumour model | closed form (M1) vs simulator on 120 random schedules | max difference 4.9e-15 | confirmed |
| No-dose dynamics | 8 patients | ANC stays at Circ0 exactly; DSN 0; tumour grows at its closed-form rate | confirmed |
| Reward identities | every stored evaluation episode of the rule, A1, C1, LXn, MAn, SAC, MASAC (51,400 episodes) | per-transition tumour increments telescope to −log(SLD189/SLD0) (≤ 1e-5, CSV rounding); severe days sum exactly to DSN; cost × 7 = DSN | confirmed |
| Cross-architecture replay | requests recorded by 7 architectures (210 episodes, clean and medium) replayed through a bare `DosingEnv` and the replica | identical DSN and forced holds; TC within 5e-6 (stored precision) | confirmed: no adapter alters the environment |
| Replay buffers | all 20 training buffers (LXn, MAn, SAC, MASAC × 5 seeds) | per-episode sums equal the logged outcomes; one terminal per episode; discount 1 (γ = 1); next-state continuity; executed dose = request when given | confirmed |
| Visit logic, holds, labs, noise | independent re-expression (fixed and closed-loop) vs `DosingEnv`, clean/medium/high, missing labs | bit-identical (TC 4e-16, DSN 0) | confirmed |

Two properties that matter for interpretation, neither of them a defect:
- **Requests below 5 mg/m² are stored as executed requests.** The critics therefore see a discontinuity at 5 mg/m²:
  3–20% of transitions are requested holds (SAC 4.5%, LXn 6.3%, MASAC 15%, MAn 19.5%).
- **Sparse tumour scans.** Scans are taken on days 63, 126 and 189 only, so within the 168-day decision horizon a
  policy sees two post-baseline tumour measurements.

**Not established:** the biological validity of the coupled PK/ANC/tumour model (research model; documented in
`docs/limitations.md`).

## 2. Experimental fairness (Phase 1.2)

Code: `rootcause/fairness.py`; outputs `fairness/`. Per-run means over 5 seeds of the full-scale campaigns:

| arm | episodes | patient-days | transitions (after warm-up) | critic updates per transition | actor-network updates per transition | identical patient and noise streams per seed |
|---|---|---|---|---|---|---|
| LXn | 3000 | 567,000 | 24,504 | 2.00 | 1.00 | yes |
| MAn | 3000 | 567,000 | 27,227 | 2.00 | 1.00 (×2 specialists) | yes |
| SAC | 3000 | 567,000 | 24,171 | 2.00 | 2.00 | yes |
| MASAC | 3000 | 567,000 | 26,300 | 2.00 | 2.00 (×2 specialists) | yes |

Identical across arms:
- batch 256, learning rate 3e-4, buffer 200,000, warm-up 100 episodes;
- 256×256 critics, the patient budget B = 10 days;
- the lexicographic gate P̂ + max Q_C ≤ B;
- the patient-level selection rule, deterministic evaluation actions.

Differences that are **algorithmic**, and intended:
- target smoothing and delay (TD3);
- soft targets and temperature (SAC);
- actor update ratio (1 for TD3, 2 for SAC);
- multi-agent arms have about 10% more transitions because they hold more often.

Differences that are **confounds or structural disadvantages**:

| item | effect | status |
|---|---|---|
| Stage 1 warm-up 30 vs full-scale 100 episodes (`reversal/config_diff.csv`) | screening runs and full-scale runs share patients and noise but diverge from episode 30. Stage 1 checkpoints at 99/199/299 episodes had 70/170/270 learning episodes; the first full-scale snapshot (249) had 150 | confirmed |
| SAC target entropy −1 with tanh squashing | caps the deterministic action at 95.7 mg/m² (§M2); deterministic 99 mg/m² allows at most −1.69 entropy. Under 2% of SAC requests and 0% of MASAC ceilings reach 99 mg/m², against 11–24% for LXn | confirmed (analytic and empirical); a secondary effect, see §6 |
| SAC lexicographic gate on the **sampled** action; MASAC toxicity specialist trained with the sign objective (2g − 1)·a_c on the sampled ceiling | the stochastic spread interacts with the gate; MASAC's ceiling cannot reach the boundary for tolerant patients (mean 96) | confirmed (code), effect size not isolated |
| Deterministic evaluation of SAC (tanh μ), whose trained objective is the stochastic policy | the evaluated action is not the trained objective's optimiser near the bounds | confirmed (code); small next to §6 |

**Verdict.** The nominal budgets were equal and the shared inputs identical. The lexicographic objective was
translated into SAC consistently: the tumour soft target carries the entropy of the tumour-optimising policy only, and
the toxicity target is hard. However, the maximum-entropy prior penalises exactly the boundary actions that are
optimal for tolerant patients. "Identical hyper-parameters" did not mean equal suitability.

## 3. Why the screening advantage disappeared (Phase 1.3)

Code: `rootcause/reversal.py`; outputs `reversal/`.

- **Configuration (confirmed).** Only the schedule differed (warm-up 30 → 100, cadence 100 → 250). The seeds, patient
  sequence and noise levels are identical; the trajectories diverge at episode 30.
- **Training trajectories (confirmed; `mechanism_summary.csv`).** No arm deteriorated in training. Training tumour
  control rose from episodes 250–500 to 2750–3000 in every arm: LXn +0.071 with DSN −1.05, SAC +0.084 with DSN −0.88,
  MASAC +0.100 with DSN −0.06.
  - **No sign of exploration collapse:** SAC entropy settled at its target (−0.15 → −1.0; α 0.030 → 0.010).
  - **No sign of gradient decay or critic divergence:**
    - actor gradients grew;
    - TD errors grew slightly and alike (+0.04 to +0.05 in every arm);
    - the gate's feasible share rose (LXn +0.08, SAC +0.06).
  - **No evidence of over-conservatism developing:** requested holds fell.
- **Learning curves on the screening scenario:** every saved checkpoint of seeds 0–2 evaluated on the screening scenario (validation 25–99, medium noise),
`reversal/checkpoint_adj.csv`. Mean adj against the published frontier, with the richer frontier (§4) in brackets:

| arm | Stage 1: 100 / 200 / 300 episodes | full scale: 250 | 750 | 1250 | 2250 | 3000 |
|---|---|---|---|---|---|---|
| MASAC | +0.006 / +0.021 / **+0.035** (+0.016) | +0.008 | −0.017 | **−0.034** | −0.001 | +0.003 (−0.016) |
| SAC | +0.002 / −0.005 / +0.011 (−0.008) | 0.000 | +0.002 | −0.008 | +0.022 | +0.022 (+0.003) |
| TD3 (S0 / LXn) | −0.064 / −0.048 / +0.002 (−0.015) | −0.029 | +0.014 | +0.029 | +0.031 | **+0.055** (+0.036) |

**What the curves show:**
- **The screening signal was real but transient (confirmed).** MASAC also leads TD3 at the first full-scale
  checkpoint (+0.008 vs −0.029 at 250 episodes).
- **TD3 overtook by improving steadily (confirmed):** +0.084 over full-scale training.
- **MASAC did not improve at matched toxicity (confirmed).** Its training gains became more dose and more toxicity
  (DSN 3.2 → 4.4–5.0) at the same or lower adj, with a dip to −0.034 at 1250 episodes.

**Decomposition of the swing.** MASAC − TD3 goes from +0.033 at 300 episodes (Stage 1) to −0.052 at 3000
episodes, a swing of −0.085:
- TD3's improvement accounts for −0.053 (62%);
- MASAC's change accounts for −0.032 (38%).

The Stage 1 warm-up (30 episodes; 270 learning episodes by episode 300, against 200 at full scale) makes the Stage 1
points slightly more trained than full-scale points of the same episode count.

**Disproven as explanations:**
- SAC deteriorating with extended training (SAC is flat to slightly improving);
- entropy or exploration collapse;
- critic divergence specific to SAC;
- actor-gradient decay;
- increasingly conservative toxicity constraints (MASAC's DSN rose);
- the frontier choice (the curves shift by about 0.02 under the richer frontier but keep their shape).

**Strongly supported.** A three-seed, 300-episode screen ranks architectures by early learning speed at a low-toxicity
operating point, not by asymptotic matched-toxicity performance.

## 4. Evaluation audit and the rule frontier (Phase 1.4)

**Recomputation (confirmed).** Matched-toxicity adj recomputed with an independent loader and the canonical polyline
reproduces every arm's published value exactly (`sac_full_scale/report/arms.csv`, LXn/MAn/LX/A1/C1, three views).
Keys are paired across arms (identical patient × ANC × noise realisations; §1 replay).

**The published frontier is inadequate (confirmed; `rules/`).**
- **What the published frontier is.** Four titration rules tuned on training patients for E[DSN] ≤ κ.
- **Why it is weak at low toxicity.** Its low-toxicity end is the κ5 rule `titrate_50_d10_u0`: it starts at
  50 mg/m² and never escalates, and is far below what simple rules achieve. The κ10 rule (`titrate_80_d20_u0`) never
  escalates either, so it gives tolerant patients 80 mg/m² for ever.
- **What was done.** A richer family was tuned **only on training patients 0–99, with the original criterion**:
  generalised titration with an escalation threshold, and nadir-proportional dosing. The chosen rules escalate at every
  κ.

| arm | validation 100–199, medium: published frontier → richer frontier | clean: published → richer |
|---|---|---|
| LXn (noise-trained lexicographic TD3) | +0.079 (called) → **+0.052 (called)** | +0.119 (called) → +0.028 (not called) |
| LX (lexicographic TD3, ANC-first study) | +0.038 (called) → +0.015 | +0.118 (called) → **+0.037 (called)** |
| MAn | +0.047 (called) → +0.023 | +0.075 (called) → +0.011 |
| SAC | +0.023 → −0.004 | +0.065 (called) → **−0.035 (called lower)** |
| MASAC | +0.021 → −0.005 | +0.047 (called) → −0.036 |

Previous conclusions that change:
- **ANC-first study (S16):** lexicographic TD3's clean-observation advantage, +0.121 against the published frontier,
  is +0.037 against an adequately tuned simple rule. It is still called.
- **Lexmarl study (S17):** MAn and MA "above the rule" are no longer called.
- **Full-scale SAC study (S19):** SAC's clean "supported" superiority over the rule becomes inferiority. MASAC's
  clean "supported" superiority disappears.
- **What survives:** LXn under medium noise remains above even the richer frontier (+0.052, both intervals).
- **What does not change:** contrasts between learners, which do not depend on the frontier (e.g. MASAC − LXn), and
  every "not established" call.

## 5. Headroom (Phase 2.1, 2.2)

### 5.1 Full-information oracle (privileged; confirmed as an achievable reference, not a proven bound)

Code: `rootcause/oracle.py`; outputs `oracle/`.
- **Setup:** 100 development pairs (validation 25–49 × 4 ANC models), clean measurements, per-patient budget DSN ≤ B.
- **Method:** greedy front-loaded maximum feasible dosing on a 0.5 mg/m² grid; uniform budget release; differential
  evolution over 12 requests seeded with both, then coordinate refinement down to 0.5 mg/m².
- **Verification:** every plan was re-run in `DosingEnv`.

| reference or policy (same 100 pairs, clean) | TC | mean DSN | share DSN > 10 | prolonged severe neutropenia | cumulative dose |
|---|---|---|---|---|---|
| oracle B = 5 (greedy = optimised) | **0.502** | 2.83 | 0 | 0.00 | 660 |
| oracle B = 10 (greedy = optimised) | **0.548** | 5.37 | 0 | 0.17 | 679 |
| oracle B = 10, uniform budget release | 0.473 | 5.29 | 0 | 0.00 | 657 |
| tuned rule κ10 | 0.376 | 6.32 | 0.19 | 0.11 | 559 |
| LXn | 0.322 | 3.42 | 0.08 | 0.13 | 493 |
| MAn | 0.333 | 4.46 | 0.15 | 0.15 | 488 |
| MASAC | 0.257 | 3.77 | 0.10 | 0.13 | 445 |
| SAC | 0.243 | 3.06 | 0.08 | 0.10 | 440 |

- **Optimisation never beat greedy front-loading** in any of 100 pairs × 4 budgets (5, 10, 15, 20).
- **Even budget spreading costs** 0.075 tumour control.
- **Oracle dose allocation at B = 10:** tolerant pairs get 800 mg/m² (100 every cycle) with DSN 0; intermediate pairs
  get 799 mg/m² with DSN 3.2; sensitive pairs get 558 mg/m² with DSN 10.0.
- **Prolonged neutropenia is the oracle's cost.** At B = 10 it accepts more prolonged severe neutropenia (0.17), a
  dimension the patient budget does not constrain.

### 5.2 Measured-information planner

Code: `rootcause/planner.py`; outputs `planner/`.

**Setup:**
- **Pairs:** 48 development pairs (validation 25–36 × 4 ANC models), clean and medium noise, budget B = 10.
- **What the planner sees:** what an RL policy sees, i.e. measured labs with the episode's noise and missing values,
  observed scans, its own record and mandatory holds.
- **Belief:** a particle belief over 200 training-cohort patients × the 4 ANC models (800 particles; policies never
  learn the ANC model), weighted by the measured labs and scans.
- **Plans and decision:** "dose now × constant continuation" plans, re-planned at every visit; choose the plan
  maximising E[TC] subject to P(DSN ≤ 10) ≥ 0.9.
- **Controls:** the same planner with no updating (the prior throughout), and with the true patient as its only
  particle.

| variant | noise | TC | DSN | share DSN > 10 | prolonged | cumulative dose | adj vs titration frontier [patient bootstrap 95%] | − LXn [95%] |
|---|---|---|---|---|---|---|---|---|
| privileged (true patient) | clean | 0.689 | 4.85 | 0.00 | 0.10 | 692 | **+0.165 [+0.090, +0.354]** | +0.085 [+0.016, +0.196] |
| measured belief | clean | 0.642 | 7.09 | 0.27 | 0.08 | 678 | +0.015 [−0.066, +0.133] | −0.065 [−0.206, +0.067] |
| prior only | clean | 0.276 | 3.80 | 0.13 | 0.10 | 355 | −0.157 [−0.305, +0.007] | −0.237 [−0.371, −0.126] |
| privileged | medium | 0.689 | 4.85 | 0.00 | 0.10 | 692 | **+0.150 [+0.097, +0.301]** | +0.122 [−0.067, +0.213] |
| measured belief | medium | 0.633 | 6.98 | 0.35 | 0.13 | 675 | +0.013 [−0.059, +0.090] | −0.015 [−0.255, +0.100] |
| prior only | medium | 0.276 | 3.80 | 0.13 | 0.10 | 355 | −0.197 [−0.312, −0.021] | −0.225 [−0.438, −0.102] |

Same 48 pairs, stored evaluations: LXn +0.080 (clean) and +0.028 (medium), oracle (greedy, B = 10) +0.180.

**Interpretation:**
- **The plan family is adequate (confirmed).** The privileged planner is within 0.03 TC of the oracle (0.689 vs
  0.722).
- **Measured information carries a lot of patient-specific toxicity information (confirmed).** Updating the belief
  from labs and scans moves the planner from the prior's 0.28 TC at 3.8 days to 0.64 at 7.0 days, which is +0.17 to
  +0.21 adj.
- **Our estimator does not turn that information into matched-toxicity gains.**
  - **Over-confident belief:** realised budget violations are 27–35% against the 10% target, so the planner overshoots
    along the frontier (adj ≈ 0, not distinguishable from LXn).
  - **Likely reasons:** a finite 800-particle prior, effective sample size 60–70, and tempered likelihood floors.
- **The remaining gap is large:** privileged − measured ≈ +0.14 to +0.15 adj.
- **Unresolved:** how much of that gap is irreducible (information) and how much is the estimator. The supervised
  results (§6: toxicity effects predictable with correlation 0.62–0.72, not near 1) point to a real information limit:
  sensitivity becomes visible only after the first course's nadir draws.

## 6. Dose-effect identifiability and the tumour critics (Phase 2.3)

Code: `rootcause/identify.py`; outputs `identify/`. Snapshots of random behaviour schedules at visits 1–5, with four
candidate doses (30, 50, 70, 90 mg/m²) and a fixed continuation. Supervised models were trained on 400
training-cohort pairs and tested on 100 development pairs (patient-disjoint), medium noise. Clean noise gives the same
pattern.

| question | finding |
|---|---|
| 1. Does the simulator make doses differ? | Yes. +20 mg/m² raises tumour control by 0.029 (SD 0.026), positive in 99.5–100% of snapshots. It raises total DSN by 0.55–0.80 days on average but changes it in only 18–45% of snapshots. |
| 2. Are the differences observable? | **Toxicity: partly.** Measured features predict ΔDSN with correlation 0.62 (clean 0.72) and balanced accuracy 0.64 (0.71), and immediate severe days with R² 0.37 (0.63). **Tumour magnitude: barely.** Measured correlation 0.34; the privileged model reaches R² 0.98. Tumour sensitivity (k_drug, λ) is not revealed by two scans. |
| 3. Is it in the training targets? | The action-dependent part of tumour control is 1/15–1/17 of the between-snapshot variation; for DSN, 1/11. A TD critic must resolve 0.029 per 20 mg/m² against TD errors of about 0.15. |
| 4. Can supervised models learn it? | For toxicity, yes, as above. For the tumour **direction** nothing needs learning ("up" 99.8%). Its **magnitude** is not learnable from measurements. |
| 5. Can the RL critics learn it? | **Toxicity critics:** correlation 0.40–0.63, balanced accuracy 0.54–0.69, close to the supervised measured model. **Tumour critics:** correlation about 0, and "higher is better" in only 43–62% of snapshots against a truth of 99.8%. Their dose-response shape is noise: 49–59% of grid steps are increasing, and the argmax is at 100 mg/m² in 11–32% of states (`critic_dose_shape.csv`). |
| 6. Does better dose-effect prediction improve decisions? | **No, for the tumour side.** Removing the tumour critic altogether and dosing to the learned toxicity boundary (C1, C2) does not raise matched-toxicity tumour control (§8). The decision-relevant quantity is patient-level toxicity, whose prediction is only moderately good. |

**Why the tumour critics are "at chance":**
- **Confirmed causes:**
  - the small action effect relative to state variation (question 3);
  - an a priori constant direction, so the balanced-accuracy metric scores only the rare exceptions;
  - an unobservable magnitude;
  - deterministic-policy replay covering a narrow dose band around the policy.
- **Not the cause:**
  - a software defect (§1);
  - missing tumour-direction information: the direction follows from the closed form;
  - the lexicographic translation (§2).

## 7. Agent decomposition (Phase 3)

The derivations are in the appendix (§M1–§M3).

- **Ceiling × fraction (confirmed redundant).**
  - **Structure:** the executed dose is c·f, a one-dimensional manifold of equivalent decompositions that no data can
    identify. The oncology gradient is c/2 (starved when the toxicity specialist withholds).
  - **Optimum:** the oncology optimum is f = 1 whenever the ceiling encodes the toxicity limit (M1).
  - **Empirical:** MASAC's oncology specialist mainly lowers dose (mean fraction 0.73). Replacing it with f ≡ 1 does
    not change matched-toxicity tumour control (−0.007 medium, −0.017 clean, both n.s.; `sac_full_scale`). It is
    useful only as a budget-keeping dose reduction.
- **Maximum feasible vs optimised dosing (confirmed).** In 100 of 100 pairs, global schedule optimisation found nothing
  better than front-loaded maximum feasible dosing (§5.1). Tumour-optimal dosing within the feasible set equals the
  maximum feasible dose under monotone TC.
- **Dynamic budget allocation.** Front-loading is optimal: an even release costs 0.075, and the oracle front-loads
  wherever toxicity allows.
- **Hierarchical toxicity-budget allocation (M3).** Numerical check: 12 development pairs at B = 10 (`oracle/hierarchical_oracle.csv`). Allocation fractions were optimised by
  differential evolution, and the oncology layer is the toxicity inverse:
  - **Equal to greedy:** identical tumour control in 11 of 12 pairs.
  - **Slightly better in one:** +0.004 TC at 0.25 fewer severe days, a schedule the direct optimiser also missed.
  - **Overall:** a mean difference of +0.0003, so no meaningful benefit.
  - **Structure:** with a monotone tumour response the oncology specialist's choice is the inverse of the toxicity
    response, d_k = ΔDSN_k⁻¹(b_k), and the strategic allocation reparameterises the dose sequence.
  - **Accounting:** delayed toxicity must be counted over the remaining horizon (not within the course) to avoid double
    counting, which makes the allocation depend on the future policy, i.e. the original problem.
  - **Conclusion:** the formulation recreates the original problem under different terminology. **Rejected.**

## 8. Controlled corrections (Phases 4–5; pre-registered in `root_cause_specification.md`)

Development patients only (validation 25–99, clean and medium); canonical statistics; both intervals.

**C1: boundary actor on the existing checkpoints.** The tumour critic and actor are replaced by the largest dose the
arm's own learned toxicity test accepts. 5 seeds per arm.

| arm (medium noise) | ΔTC | ΔDSN (days) | Δadj | Δ share DSN > 10 |
|---|---|---|---|---|
| LXn | +0.164 (higher) | +4.51 (higher) | **−0.051 (lower)** | +0.32 (higher) |
| SAC | +0.241 (higher) | +5.29 (higher) | −0.006 (n.s.) | +0.34 (higher) |
| MASAC | +0.201 (higher) | +4.54 (higher) | −0.008 (n.s.) | +0.30 (higher) |

Clean observations give the same pattern (LXn Δadj −0.067, lower; SAC −0.029 and MASAC −0.017, n.s.).
**H1 not supported**, and a safety regression of about 30 points (predicted in the specification: Q_C estimates
toxicity under the learned, lower-dosing continuation).

**C2: boundary policy iteration** (single agent; LXn without actor and tumour critics; the policy consistent with its
own toxicity critic). Seeds 0–2 × 1000 episodes, against LXn restricted to its first 1000 episodes with the same
selection rule:

| noise | BPI TC / DSN | LXn (≤ 999) TC / DSN | Δadj | Δ share DSN > 10 |
|---|---|---|---|---|
| medium | 0.265 / 6.67 | 0.124 / 3.98 | −0.009 (n.s.) | +0.18 (higher) |
| clean | 0.277 / 6.27 | 0.140 / 3.54 | −0.029 (n.s.) | +0.21 (higher) |

**Decision by the pre-registered rule: not promising.** Learning only the toxicity boundary gives more dose and more
tumour control, at proportionally more toxicity and more budget violations.

**What the corrections establish:**
- **Disproven as the binding defect:** the random tumour-critic dose shape (D1). Removing it changes the operating
  point but not the matched-toxicity performance.
- **Strongly supported as the binding defect:** the quality of patient-level toxicity prediction from measured data.
  This is what separates every learner from the oracle (§5).

## 9. Answers to the twelve questions

Labels: **confirmed** (direct numerical or analytic evidence); **strongly supported** (consistent evidence, a
residual alternative); **unresolved**; **disproven**.

1. **Is the environment mathematically and numerically correct?** **Confirmed**, within the model.
   - **Integration and accounting:** PK mass balance to 1e-15. ANC integration within 0.014% of a tight implicit
     reference (2.1% in one extreme Ozawa patient) with no severe-indicator flips. Tumour model equal to its closed
     form.
   - **Rewards, replay and architectures:** rewards telescope, replay buffers are consistent, and identical executed
     doses give identical outcomes in every architecture.
   - **Biological validity:** **unresolved**; it is a research model.
2. **Were the architecture comparisons genuinely fair?** **Confirmed** for the shared inputs, but with structural
   asymmetries.
   - **What matched:** patient and noise streams, critic update ratio, budgets, selection and evaluation.
   - **Confirmed confound:** Stage 1 vs Stage 3 warm-up (30 vs 100 episodes).
   - **Confirmed structural disadvantage:** SAC's target entropy −1 caps its deterministic dose at 95.7 mg/m² where
     100 mg/m² is optimal for tolerant patients. A secondary effect: SAC's tolerant median dose is 66 mg/m², because
     its tumour critic, not the cap, sets the dose.
3. **Why did SAC's screening advantage disappear?** **Confirmed.**
   - **TD3 improved steadily and overtook:** +0.084 adj over training; 62% of the −0.085 swing.
   - **MASAC never improved at matched toxicity:** its training progress became more dose and more toxicity at the
     same adj, with a mid-training dip; 38% of the swing.
   - **The screen measured early learning speed:** its three-seed, 300-episode horizon measured that, not asymptotic
     performance. The Stage 1 warm-up (30 vs 100) adds a small confound.
   - **Disproven:**
     - SAC deterioration;
     - entropy or exploration collapse;
     - gradient decay;
     - critic divergence;
     - over-conservative constraints;
     - frontier artefacts.
4. **Were previous conclusions caused by evaluation or implementation defects?**
   - **Evaluation: yes, confirmed.**
     - **What was wrong:** the published rule frontier is dominated at low toxicity by equally simple rules tuned the
       same way.
     - **Calls that disappear:** the "above the rule" calls for SAC, MASAC and MAn (clean), LXn (clean) and MAn/MA
       (medium).
     - **Calls that shrink:** LX's ANC-first advantage, from +0.121 to +0.037.
     - **Call that survives:** LXn under medium noise (+0.052, called) against the richer frontier.
   - **Implementation: no defect found** in the environment, rewards, replay or statistics.
   - **Learner versus learner:** these contrasts (e.g. MASAC < LXn) do not depend on the frontier and stand.
5. **How much optimisation headroom remains?** **Confirmed large** with full information.
   - **Size:** on the same development pairs the oracle reaches TC 0.50 at DSN 2.8 (B = 5) and 0.55 at 5.4 (B = 10),
     with no patient over budget. The best learner (LXn) reaches 0.32 at 3.4, and the tuned rule κ10 0.38 at 6.3.
   - **Where it lies:** most of it is in tolerant and intermediate patients. The oracle gives them 100 mg/m² every
     cycle; every policy, the rule included, under-doses them by 0.15–0.30 TC.
   - **Status of the oracle:** an achievable reference, not a proven bound. Its optimiser never beat greedy
     front-loading.
6. **Can measured observations support better dosing decisions?** **Partly.**
   - **Strongly supported:** measured labs carry substantial patient-specific toxicity information. Belief updating is
     worth +0.17 to +0.21 adj over the population prior. Supervised models predict the toxicity effect of a dose
     change with correlation 0.62–0.72.
   - **Unresolved:** whether that information can beat a well-tuned rule at matched toxicity. Our particle planner
     reached only +0.01 adj (CI including 0), because its belief was over-confident (27–35% violations against a 10%
     target). The privileged planner shows +0.15 to +0.17 is available with perfect information.
7. **Why do tumour critics remain at chance?** **Confirmed (four causes).**
   - **Small action effect:** the action-dependent part of the return is about 1/16 of the between-state variation, and
     small next to TD errors.
   - **Known direction:** the direction is known a priori (up in 99.8% of fixed-continuation cases), so balanced
     accuracy scores only rare exceptions.
   - **Unobservable magnitude:** the magnitude depends on tumour sensitivity, which two scans cannot reveal (measured
     correlation 0.34; privileged R² 0.98).
   - **Narrow replay:** deterministic-policy replay is narrow.
   - **Consequence:** the learned dose-response shapes are noise. **Disproven:** that this is the binding defect.
     Removing the tumour critic (C1, C2) does not improve matched-toxicity performance.
8. **Does the oncology specialist have a meaningful independent role?** **No (confirmed).**
   - **Analytically:** tumour control is increasing in dose, so its optimum within the toxicity ceiling is f = 1.
   - **Oracle:** never improves on maximum feasible dosing.
   - **Intervention:** f ≡ 1 does not change matched-toxicity tumour control.
   - **What it does in practice:** it acts only as a dose reduction that happens to keep patients within the budget.
9. **Is the current multi-agent decomposition fundamentally redundant?** **Yes, for this formulation (confirmed).**
   The ceiling × fraction product has a non-identifiable one-dimensional manifold of equivalent joint actions. The
   fraction's optimum is the boundary. The squashed-Gaussian policies cannot reach that boundary.
10. **Does hierarchical toxicity-budget allocation resolve that redundancy?** **No.**
    - **Analytic (confirmed):** with monotone tumour control the oncology choice is the inverse of the toxicity
      response, and the allocation reparameterises the dose sequence. Counting delayed toxicity correctly makes the
      allocation depend on the future policy.
    - **Numerical (confirmed):** it equals greedy front-loaded dosing in 11 of 12 pairs, with +0.004 in one.
    - **Verdict:** rejected.
11. **Which targeted corrections demonstrate measurable improvements?**
    - **None of the two pre-registered learner corrections.** C1 (boundary actor) and C2 (boundary policy iteration)
      raise TC by 0.14–0.24 but add 2.7–5.3 severe days and 18–34 points of budget violations, with no matched-toxicity
      gain: **disproven** as remedies.
    - **The evaluation correction** (a properly tuned rule frontier) materially changes conclusions (Q4).
    - **The measured-information planner** is a diagnostic, not a correction. It shows the value of belief updating
      but no matched-toxicity gain yet.
12. **Is further multi-agent research scientifically justified?** **Not for this formulation (confirmed by Q8–Q10).**
    - **Why:** the problem has one decision dimension, how much toxicity to accept and when, and a known monotone tumour
      response.
    - **What would change it:** multi-agent decomposition becomes worth testing only when the problem has genuinely
      separate decisions with distinct trade-offs, for example:
      - several drugs with different therapeutic indices;
      - supportive care (G-CSF) versus dose intensity;
      - schedule shape (dose splitting) versus dose level.

## 10. Recommendation

**Explicit conclusion.** For this simulator and formulation, multi-agent specialisation provides no meaningful
benefit, and none can be expected:
- **One decision dimension.** The tumour objective is monotone in dose, so the only decision is how much toxicity to
  accept and when.
- **Redundant oncology specialist.** It is redundant by construction.
- **Hierarchy recreates the problem.** The hierarchical alternative recreates the original problem.
- **Recommendation.** Stop multi-agent and new-architecture campaigns on this formulation.

**Strongest scientifically defensible alternative: single-agent, model-based toxicity-budget control with explicit
patient-state estimation.**
1. **Re-baseline first.** Replace the published titration frontier with a properly tuned escalating rule family
   (`rules/`, tuned on training patients only) and report the full-information oracle as the headroom reference.
   Every future "beats the rule" claim should be made against this frontier.
2. **Treat the tumour side as known structure, not something to learn.** Tumour control is increasing and concave in
   dose, with front-loading weights. Encode it (or simply dose to the feasible maximum, front-loaded) rather than
   learning a tumour critic whose dose slope is unidentifiable.
3. **Put the learning effort where the headroom is: patient-level toxicity prediction.**
   - **Approach:** a calibrated, uncertainty-aware model of each patient's future severe-neutropenia days, from
     measured labs. The planner experiment shows such information is worth +0.17–0.21 adj over a prior, and that
     calibration, not the plan family, is what failed.
   - **Methods:** Bayesian or particle state estimation with a population prior (as in the planner), or a supervised
     sequence model trained on simulated counterfactual courses (§6: measured features already reach correlation
     0.62–0.72 for the toxicity effect).
4. **Control.** Model-predictive or one-step boundary dosing under a chance constraint P(DSN ≤ B) ≥ 1 − α, re-planned
   at every visit.
   - **Prolonged neutropenia:** add a constraint on prolonged severe neutropenia, which the patient budget alone
     leaves unconstrained. The oracle shows maximum feasible dosing raises it.
5. **If RL is still wanted:**
   - **Agent design:** a single agent whose action is the budget allocation, with the toxicity model as its critic and
     no tumour critic.
   - **Evaluation:** test it against items 1–4 on development patients, then once on a fresh sealed cohort.

**Decisions this evidence does not settle (for review):**
- whether the patient budget B = 10 days without a prolonged-neutropenia limit is the right clinical-style objective;
- whether a richer simulator (multiple agents or drugs, G-CSF, dose splitting) is in scope. Only such a problem would
  give a multi-agent decomposition a genuinely separate decision to make.

## Appendix: mathematical analysis

### M1. Tumour control is an increasing, concave function of the dose vector (for fixed timing)

Source: `src/oncorl/pmx/tumor.py` (`KrishnanTGI.step_exact`), `src/oncorl/pmx/simulator.py` (`administer`, `advance`).

For lesion j with growth rate g_j, drug potency k_j, K-PD elimination k_K and resistance rate λ, a dose d_i (mg/m²)
given at time τ_i adds d_i·BSA to the K-PD amount A(t), and

    d log LD_j / dt = g_j − k_j · A(t) · exp(−λ (t − τ_1)),     τ_1 = time of the first dose.

Since A(t) = Σ_i d_i BSA exp(−k_K (t − τ_i)) for t ≥ τ_i, integrating to the outcome day T gives

    log LD_j(T) = log LD_j(0) + g_j T − k_j BSA Σ_i d_i W_i,
    W_i = exp(−λ (τ_i − τ_1)) · (1 − exp(−(k_K + λ)(T − τ_i))) / (k_K + λ).

The log-kill is linear in each dose, with weights W_i > 0 that fall with the dose time (resistance and the shorter
time to act). Tumour control is

    TC(d) = −log Σ_j (LD_j(0)/SLD_0) exp(g_j T − k_j BSA Σ_i d_i W_i) = −logsumexp(affine(d)) + const,

which is strictly increasing in every d_i (all k_j, W_i > 0) and concave in d (logsumexp is convex).

The simulator reproduces this expression to 5e-15 on 120 random schedules
(`results/studies/root_cause/env/tumour_closed_form.csv`). Consequences:

- **No tumour trade-off within a schedule.** For a fixed visit timing, more dose is always better for the tumour.
  The only reasons to give less are toxicity (the patient budget) and timing: a dose that triggers a mandatory hold
  delays later doses, which lowers their weights W_i.
- **Front-loading pays.** Earlier doses carry larger weights. For typical λ ≈ 2·10⁻⁴ h⁻¹, the eighth dose (day 147)
  weighs about exp(−0.71) ≈ 0.49 of the first.
- **The sign of a tumour dose effect is known a priori.** It is "up" except when the extra dose changes the timing of
  later doses. A critic needs to learn the magnitude and the toxicity side, not the tumour direction.

### M2. The ceiling × fraction decomposition

Source: `src/oncorl/v2rl/contrib/screening/coordination.py`, `offpolicy.py` (`LexSACLearner.actor_losses`).

The executed request is d = c · f, with c = 50(a_c + 1) ∈ [0, 100] and f = (a_f + 1)/2 ∈ [0, 1].

- **Gradients.** ∂d/∂a_f = c/2 and ∂d/∂a_c = 50 f. The oncology gradient vanishes as c → 0 (gradient starvation when
  the toxicity specialist withholds), and the toxicity gradient vanishes as f → 0.
- **Non-identifiability.** Every (c', f') with c'f' = d executes the same dose: the joint action has a
  one-dimensional manifold of equivalent decompositions. Critics on the executed dose (correctly) cannot tell them
  apart, so nothing in the data identifies "how much of the reduction is the oncology specialist's".
- **The oncology optimum is the boundary.**
  - **Objective.** The oncology specialist maximises Q_T(s, c·f) (+ entropy). By M1 the true tumour value increases in
    dose under a fixed continuation.
  - **Optimum.** f* = 1 whenever the ceiling c already encodes the toxicity limit. Any f* < 1 must come from (i) the
    timing effect of mandatory holds, (ii) an error in the learned Q_T, or (iii) the entropy bonus.
  - **Consequence.** In the exact-critic limit the decomposition collapses to "the toxicity specialist chooses the
    dose": the oncology specialist has no independent decision.
- **Squashed-Gaussian boundary penalty.**
  - **Entropy of the squashed action.** For a = tanh(u), u ~ N(μ, σ²),
    H(a) = ½ log(2πeσ²) + E[log(1 − tanh² u)], which → −∞ as μ → ∞.
  - **Cap on the deterministic action.** With the configured target entropy −1, the largest deterministic action
    compatible with the target is tanh(μ*) = 0.914, i.e. 95.7 mg/m² (sampled mean 92.9 mg/m²), even when more dose
    is strictly better. A deterministic 99 mg/m² allows at most −1.69 entropy.
  - **Effect on the two-specialist product.** Both specialists carry this cap, so c·f ≤ 0.957 × 0.957 × 100 ≈
    91.6 mg/m² as a deterministic product.

### M3. Hierarchical toxicity-budget allocation does not create an independent oncology decision

Proposed formulation:
- **Strategic specialist.** At visit k, with remaining budget R_k (days) and remaining horizon, it allocates b_k ∈
  [0, R_k] to the current course.
- **Oncology specialist.** It chooses d_k = argmax_d ΔTC_k(d) subject to ΔDSN_k(d) ≤ b_k.

**Without double counting.** ΔDSN_k(d) must be the incremental DSN attributable to dose k over the whole remaining
horizon: DSN(d, π_{>k}) − DSN(0, π_{>k}). A dose also depletes the progenitor pool and lowers the next courses'
nadirs, so within-course toxicity alone undercounts. Including it makes the allocation depend on the future policy
π_{>k}, which is the original sequential problem.

**Under M1** (ΔTC_k increasing in d) and with ΔDSN_k increasing in d over the relevant range,

    d_k = max{ d : ΔDSN_k(d) ≤ b_k } = ΔDSN_k⁻¹(b_k).

So the oncology "decision" is the inverse of the toxicity response: a deterministic function of the allocation, not
an independent choice. The strategic allocation b_{1:8} is a reparameterisation of the dose sequence d_{1:8}. The
hierarchy recreates the original problem under a different name.

**When it would not.** The hierarchy would give the oncology specialist a genuine decision only if, for a given
toxicity allocation, several tumour-relevant actions differed in value:
- several agents or drugs with different therapeutic indices;
- fractionated or split dosing within a course;
- schedule timing that trades tumour effect against toxicity at equal DSN;
- a tumour response that is non-monotone in dose.

None of these exists in this simulator: one drug, fixed 21-day courses, and a monotone tumour response.

The numerical checks are in §5.1 and §7: maximum feasible dosing versus optimised schedules, uniform versus
front-loaded allocation, and a hierarchical oracle versus direct optimisation.

## Deviations from the specification

- **Analyses added:** two analyses not in the specification, both diagnostic and not corrections. One is the
  tumour-critic dose-shape probe (`identify.critic_dose_shape`), run on validation 100–199 states (every third pair,
  medium noise) to inspect existing critics. The other is the C1/C2 per-seed tables.
- **Planner budget:** the measured-information planner was run on 48 development pairs (validation 25–36 × 4 ANC
  models), not 100, to bound compute.
- **Thread caps:** the C1 evaluation ran with uncapped BLAS threads (load average up to about 70 for a few minutes).
  Results are unaffected; no thermal warning was recorded. Later runs used capped threads.
- **Privileged supervised model:** it overfits its 100 training patients, so it is not an upper bound (§6). The oracle
  is the privileged reference.
- **No statistic, decision rule or evaluation set** was changed after results were seen.

## Reproduction

```bash
scripts/root_cause.sh tests        # 6 tooling gates (replica = DosingEnv, closed form, boundary actor, hierarchy)
scripts/root_cause.sh env-audit    # Phase 1.1        -> results/studies/root_cause/environment/
scripts/root_cause.sh fairness     # Phase 1.2        -> fairness/
scripts/root_cause.sh reversal     # Phase 1.3        -> reversal/
scripts/root_cause.sh rules        # Phase 1.4        -> rules/
scripts/root_cause.sh oracle       # Phase 2.1        -> oracle/
scripts/root_cause.sh planner      # Phase 2.2        -> planner/
scripts/root_cause.sh identify     # Phase 2.3        -> identify/
scripts/root_cause.sh hierarchical # Phase 3          -> oracle/hierarchical_oracle.csv
scripts/root_cause.sh c1           # correction C1    -> corrections/c1_*
scripts/root_cause.sh c2           # correction C2    -> corrections/c2*, corrections/c2/seed_<k>/
scripts/root_cause.sh manifest     # ARTIFACTS.sha256 for gitignored raw rows and checkpoints
```

Every step is deterministic given its seeds. The replica (`fastsim`) is used only inside optimisers and is checked
against `DosingEnv` by `tests/test_rootcause.py` and `environment/replica_validation.csv`.
