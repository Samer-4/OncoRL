# ANC-first formulations at κ = 10: experimental specification

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness.

- Study id: `anc_first_k10`. Branch `research/anc-first`, started from `58022d8` (= `main` = `origin/main`).
- Written before any experiment code. Changes made after this commit are listed in the report under "deviations".
- Code is in `src/oncorl/v2rl/contrib/anc_first/`, configurations are in `configs/anc_first/` and
  `configs/studies/anc_first_k10.yaml`, and outputs go to `results/studies/anc_first_k10/`.

## 1. Question

Earlier studies optimised tumour control under a *population-average* toxicity constraint, E[DSN] ≤ κ. **Does putting
patient-specific ANC (neutrophil) feasibility first, then optimising tumour control, give better policies?**

"Better" means the outcomes defined in §6. The experiment must be able to refute the hypothesis: a null or negative
result is a valid outcome.

## 2. Fixed elements (verified against the repository, not assumed)

- **Environment, reward components and protocol.** These are taken from `configs/v2rl/pilot.yaml`, which is
  byte-identical in content to the saved config of the original TD3 runs, `results/v2rl/pilot/td3_clean_k10/seed_*/`.
  - Visits every 21 days; a hold re-checks after 7 days; horizon 168 days, outcome at day 189.
  - Doses in [0, 100] mg/m²; requests below 5 mg/m² are holds.
  - Mandatory hold if the *measured* pre-dose ANC is below 1.5 ×10⁹/L.
  - Lab draws on days 7 and 14 after each visit; four ANC models; patient master seed 20261112; noise master seed
    7000001.
- **Endpoints, unchanged.**
  - Tumour control TC = −log(SLD₁₈₉/SLD₀).
  - DSN = days with true ANC below 0.5 at 6-hour resolution.
  - Prolonged severe neutropenia = longest run longer than 7 days.
- **Learning algorithm.** TD3 (Fujimoto et al. 2018) with the historical hyper-parameters:
  - networks 256×256; learning rates 3e-4; τ 0.005;
  - target smoothing 0.2, clip 0.5; policy delay 2; exploration σ 0.15;
  - batch 256; buffer 200 000; gradient clip 10;
  - 3000 episodes, 100 warm-up episodes, 2 updates per step; γ = 1 per 21-day cycle.
- **Observation.** The 27-feature `base` layout for every arm: measured labs, observed scans and the clinic's own
  dosing record only. No arm adds features. Learned auxiliary models (§3) are functions of the same 27-vector.
- **Cohorts.**
  - Training: train cohort 0 (`TrainSampler`).
  - Checkpoint selection: validation patients 0–24 × 4 ANC models, every 250 episodes, with the historical rule: best
    mean TC among checkpoints with mean DSN ≤ κ, otherwise the smallest violation.
  - Arm D parameter selection: train patients 0–99 (the existing "tune" set).
  - Reporting: validation 100–199 (primary) and 25–99 (confirmation).
  - No new cohort index is allocated. The test cohort and the consumed audit cohort are not touched.
- **Seeds.** 0–4 for every trained arm. All completed seeds are reported; none is replaced.

**Notation.**
- o_t: the observation at decision t. a ∈ [−1, 1]: the actor output. d = 50(a + 1) mg/m²: the requested dose.
- Reward components per transition, all from true simulator quantities (training signals only, never inputs):
  - r^T_t: tumour reward;
  - S_t: severe-neutropenia days in the interval after decision t;
  - c_t = S_t/7: cost in weeks.
- C_{<t} = Σ_{k<t} c_k. DSN = 7·Σ_t c_t.
- **Patient budget B = 10 days per patient-episode.** This is the historical κ moved from the population mean to the
  individual patient. Using the same number isolates the level at which the constraint applies. In code it is
  B_w = 10/7 weeks.

## 3. Shared components

- **Tumour critics** Q_T1, Q_T2 on (o, a_exec): standard TD3 with a clipped double-Q (min) target,
  y_T = r^T + γ^{Δt/21}(1 − done)·min_i Q'_Ti(o', a'_exec).
- **Toxicity critics** Q_X1, Q_X2. X is the arm's toxicity signal: c_t (cost) or v_t (violation). The target uses the
  *max* of the twin targets, y_X = x_t + γ^{Δt/21}(1 − done)·max_i Q'_Xi(o', a'_exec). For a cost that the actor
  reduces, the max is the pessimistic estimate, mirroring TD3's min for a reward it increases.
- **Past-toxicity estimator** P̂(o) ≥ 0 (MLP 64×64, softplus output). It is regressed by MSE on the realised C_{<t}.
  The label is privileged and used for training only; the input is the 27-vector only. It estimates how much of the
  patient's budget has been spent, which the observation shows only indirectly (measured draws below 0.5, courses
  with a severe draw, and so on).
- **Action semantics.**
  - The replay stores the proposed action u (the actor output) and the executed request a_exec = 2d/100 − 1 separately.
  - The critics are always evaluated on a_exec. For arms without a shield, a_exec ≡ u.
  - The environment's mandatory hold is a dynamics rule after the request, exactly as for historical TD3.
- **Target actions.** a' = clip(π'(o') + clip(N(0, 0.2²), ±0.5), −1, 1), mapped through the same composition as
  acting (§4, arm C).

## 4. Arms and the intervention each isolates

| arm | label | toxicity requirement | how it is enforced | critics | intervention isolated |
|---|---|---|---|---|---|
| A, thresholded lexicographic | LX | patient: predicted final DSN ≤ B | state-wise priority gate, no multiplier | Q_T, Q_C (cost) | priority ordering of objectives |
| B, patient-level constrained | PC | patient: E[(DSN − B)⁺] ≤ ε | one global Lagrange multiplier ν | Q_T, Q_V (violation) | patient-level constraint (vs SC) |
| B0, ablation | SC | population: E[DSN] ≤ κ (historical) | historical pooled multiplier λ | Q_T, Q_C (cost) | separate critics (vs original TD3) |
| C, predictive shield | SH | patient: per-cycle allowance from the remaining budget | external feasible set before acting | Q_T only, plus shield model | external feasibility layer |
| D, dose stability | SD | none added | post-hoc limit on upward dose changes | none (original TD3 weights) | dose fluctuation alone |

**Arm A (LX).**
- Predicted final patient DSN: D̂(o, a) = P̂(o) + max_i Q_Ci(o, a), in weeks.
- Feasible set F(o) = {a : D̂(o, a) ≤ B_w}. The tolerance is zero: the threshold is B itself. The safety margin comes
  only from the pessimistic max-of-twins estimate.
- Lexicographic order: first minimise the predicted excess (D̂ − B_w)⁺; among feasible actions, maximise Q_T.
- Actor (gated lexicographic ascent):
  - g(o) = 1[D̂(o, π(o)) > B_w], computed without gradient;
  - L = mean[ g·Q_C1(o, π(o))/ŝ_C − (1 − g)·Q_T1(o, π(o))/ŝ_T ];
  - ŝ_X is an exponential moving average of mean |∂Q_X1/∂a|. It equalises step sizes between the two kinds of sample,
    is never a trade-off weight inside a state, and no state ever receives both terms.
- **When no action is feasible,** the gate stays at 1 and the actor moves to the action with the lowest predicted
  toxicity. For a patient whose budget is spent this is a hold. The behaviour is defined, not hidden, and is measured
  as "trivial satisfaction" (§7).
- Zero dose is not optimal in general: toxicity is minimised only where the prediction already exceeds B.

**Arm B (PC).**
- Per-transition violation increment v_t = ((C_{<t} + c_t) − B_w)⁺ − (C_{<t} − B_w)⁺, so Σ_t v_t = (DSN − B)⁺/7.
- Constraint: E_patients[(DSN − B)⁺] ≤ ε, with ε = 0.5 day (5% of the budget, fixed a priori).
- Actor: maximise Q_T1(o, π(o)) − ν·Q_V1(o, π(o)).
- Dual update, in the same form and on the same cadence as the historical λ: every 20 learning episodes,
  ν ← clip(ν + 0.05·(mean episode violation in days − ε)/B, 0, 5), with ν₀ = 0.2.
- There is one multiplier for all patients, so nothing indexes a patient identity. Patient specificity enters only
  through the hinge applied per episode.

**Ablation B0 (SC).** Q_T and Q_C are separate critics, and the actor maximises Q_T1 − λ·Q_C1, with λ updated by the
historical pooled rule (mean DSN ≤ κ = 10, η 0.05, every 20 episodes, λ₀ 0.2, cap 5). Mathematically this is the
original TD3 objective, with the reward split into two critics. Comparisons:
- SC versus the original TD3 isolates the critic split.
- PC versus SC isolates the patient-level constraint.

**Arm C (SH).**
1. Measured observation o.
2. Shield ensemble: K = 5 MLPs (64×64), each with a monotone Poisson head μ_k(o, d) = exp(α_k(o) + softplus(β_k(o))·d/100)
   for the expected severe days in the next interval. Each member is fitted on a bootstrap resample of the arm's own
   replay (o, executed dose, S). The first fit is at the end of warm-up (uniform random doses); refits follow every
   250 episodes. The weights are frozen in each checkpoint.
3. Conservative risk μ⁺ = mean_k μ_k + 1·sd_k μ_k.
4. Allowance A(o) = max(0, B − 7·P̂(o)) / R(o), where R(o) = max(1, ⌈(168 − t)/21⌉) is the number of remaining 21-day
   dosing opportunities. This spreads the remaining budget over future treatment opportunities.
5. Ceiling c(o) = the largest d on the grid {5, 7.5, …, 100} such that μ⁺(o, d′) ≤ A(o) for every grid d′ ≤ d. If
   even 5 mg/m² is infeasible, c = 0 and the visit is a hold (a shield hold, logged separately).
6. The tumour-oriented actor chooses a fraction: d = ½(u + 1)·c(o), so every executed request is feasible by
   construction.
7. Mandatory protocol checks.
8. Simulator.

- Reward: r^T only (toxicity is handled by the shield). The critic Q_T(o, a_exec) uses the executed request.
- Target: a'_exec = 2·½(u' + 1)·c(o')/100 − 1, with c(o') from the current shield.
- Actor loss: −Q_T1(o, a_exec(π(o), c(o))), with c held fixed (no gradient).
- No min-clamp: ∂d/∂u = c(o)/2 > 0 whenever a positive dose is feasible, so the zero-gradient plateaus of hard-min
  MATD3 cannot arise.
- During warm-up the ceiling is 100 (no fitted shield exists yet).

**Arm D (SD).**
- Wraps the original TD3 checkpoints (`results/v2rl/pilot/td3_clean_k10`, best.pt and last.pt) without retraining:
  d_t = min(π_TD3(o_t), d_prev + Δ_up).
- d_prev is the last administered dose, read from the observation (`last_dose_frac`). There is no limit before the
  first dose, downward changes are immediate, and mandatory holds still apply.
- Δ_up is chosen from {0, 5, 10, 20, 40, ∞} mg/m² before any reporting-set evaluation, on train patients 0–99 × 4 ANC
  models with clean observations. The criterion is the highest mean over the 5 seeds of matched-toxicity TC, against
  the frontier of the four tuned titration rules on the same patients; a tie goes to the larger Δ.
- Secondary diagnostic: the same Δ applied to structured TD3 (A2) and coordinated MATD3 (C1) tests whether any
  effect depends on the architecture.
- Arm D measures a post-training intervention only. A policy retrained with the limit in the loop could adapt to it,
  so D says nothing about retraining.

**Attribution limits.**
- LX and PC differ in the enforcement mechanism *and* in the toxicity signal (predicted total versus hinge
  violation).
- SH changes three things: the action parametrisation, the reward (tumour only) and adds the external model.
- Diagnostics that partly separate these effects:
  - critic direction accuracy per critic (§7);
  - shield calibration;
  - the share of decisions at the shield ceiling.

## 5. Experience and compute accounting

- Every trained arm uses 3000 training episodes, the same as TD3.
- P̂ and the shield are fitted on each arm's own replay, so they add **no** simulation.
- Selection evaluations are identical in number to the historical runs.
- Arm D uses no training simulation. Its Δ selection uses 6 candidates × 5 seeds × 400 episodes on train 0–99, plus the
  4 rules × 400 episodes. This is evaluation-only simulation and is reported.
- The critic-accuracy probe simulates extra continuations (evaluation only), which are reported.
- Wall time is reported per run.

## 6. Hypotheses, endpoints and decision rules

**Primary endpoint.** Matched-toxicity tumour control, `adj` = TC − F(DSN), with F the polyline through the tuned
titration rules for κ = 5, 10, 15 and 20 on the same patients (`oncorl.v2rl.stats`).
- Primary view: validation 100–199, clean observations, best.pt.
- A difference is **called** only if the hierarchical bootstrap and the seed-level t intervals (95%) both exclude
  zero (errata E2).
- **Equivalence** is declared only if both intervals lie within ±0.05 TC. A difference that is neither called nor
  equivalent is "inconclusive".

**Primary contrasts.**
- vs the tuned titration κ10 rule: LX − D, PC − D, SH − D and SD − D.
- Bonferroni sensitivity: the seed-level t at 98.75% for these four contrasts.

**Key secondary contrasts.**
- each arm minus the original TD3 (A1);
- SD − A1 (paired seeds);
- SC − A1: separate critics;
- PC − SC: patient-level constraint;
- LX − PC: priority mechanism;
- each arm minus structured TD3 (A2) and minus coordinated MATD3 (C1).

**Replication views.** Confirmation patients 25–99, medium observation noise, and last.pt.

**Patient-level endpoints** (per patient × ANC model, then averaged):
- share with DSN > B, mean (DSN − B)⁺, mean DSN;
- prolonged severe neutropenia;
- true nadir below 0.2 ×10⁹/L;
- mean |change between consecutive administered doses|;
- cumulative dose and TC within policy-independent sensitivity groups, defined by DSN under fixed 100 mg/m² on the
  same patient × ANC model: tolerant (0 days), intermediate (0–15), sensitive (≥ 15).

**Hypotheses.** Each states what refutes it.

1. **H1, stability (SD).** SD reduces mean |Δdose| by at least 50% relative to A1, and adj(SD) − adj(A1) is called
   positive. *Refuted* if that contrast is called negative. Not supported if inconclusive.
2. **H2, separate critics (SC).** The tumour-critic direction accuracy of SC on the probe states (§7) exceeds that of
   A1's combined critic (patient-cluster bootstrap 95% CI excludes 0), and adj(SC) ≥ adj(A1) (not called lower).
   *Refuted* if the accuracy difference is ≤ 0 or adj is called lower.
3. **H3, patient-level constraint (PC; also LX and SH).** Relative to SC and A1, the arm lowers the share of
   patient-episodes with DSN > B and lowers sensitive-patient DSN, without adj being called lower. *Refuted* if the
   violation share is not lower or adj is called lower.
4. **H4, shield (SH).** Mean |Δdose| below A1's. Shield calibration: mean predicted versus realised severe days within
   ±1 day in every prediction decile with at least 50 visits. False-safe rate (realised S > allowance + 1 day) is
   reported.
5. **H5, ANC-first overall.**
   - *Supported* if at least one of LX, PC and SH (a) has adj − A1 called positive, (b) has a patient-level violation
     share no higher than A1's, and (c) keeps the sign of adj − A1 on the confirmation set and under medium noise.
   - *Strongly supported* if, in addition, adj − D is called positive.
   - *Refuted* if none of LX, PC and SH meets (a)–(b), and the arm with the lowest violation share has adj called
     lower than A1.
   - Otherwise inconclusive.
6. **Foundation recommendation.** The formulation with the best primary adj that meets H3 without a reliability flag
   (§7) is recommended for SAC or multi-agent follow-up. If none qualifies, the report says so.

## 7. Diagnostics and automated flags

Logged every training episode or update:
- critic losses, TD errors and twin disagreement for each critic;
- actor loss, actor gradient norm and ∂Q/∂a for each critic;
- action saturation (|u| > 0.98);
- multiplier;
- the gate's feasible share (LX);
- ceiling, shield holds and predicted versus realised severe days (SH);
- P̂ error;
- tumour, cost and violation components;
- proposed and executed requests;
- consecutive dose changes and holds.

**Critic dose-direction probe** (evaluation-time simulation; method of audit F1):
- States: the second administered dose of the deterministic policy, validation 100–149 × 4 ANC models × 5 seeds.
- Re-run with the dose changed by ±10 and ±20 mg/m² (bounded to [5, 100]); the policy then continues, with identical
  noise.
- Score: sign agreement between critic differences, Q(d + δ) − Q(d − δ), and realised return differences.
  - tumour critic versus realised Δ tumour return;
  - toxicity critic versus realised Δ cost;
  - A1's combined critic versus the realised change in its own objective, tumour − λ_ckpt·cost.
- Raw and balanced accuracy are reported.

**Automatic flags.** Reported per seed. No seed is excluded because of a flag.

| flag | condition |
|---|---|
| zero-dose collapse | best.pt selection mean cumulative dose below 100 mg/m², or at least 50% of visits held on request |
| maximum-dose collapse | at least 90% of requests ≥ 99 mg/m² in the final 250 training episodes |
| actor saturation | mean share of \|u\| > 0.98 above 0.5 in the final 20% of updates |
| vanishing gradient | actor gradient norm below 1e-7 in more than 25% of late update-episodes |
| critic overestimation | mean (Q_T at the first visit − realised tumour return) above 0.1 on the evaluation |
| non-finite | NaN or Inf (hard stop) |
| multiplier divergence | multiplier at its cap, or at 0, in at least 25% of the last 1000 learning episodes |
| proposed/executed mismatch | hard assertion |
| excessive shield intervention | shield holds above 25% of decisions, or mean ceiling below 30 mg/m² |
| trivial satisfaction | requested holds above 25% of visits, or mean cumulative dose below 50% of the κ10 rule's on the same patients |

**Correctness gates before full training** (automated tests):
- unit tests and the existing suite;
- reward and constraint consistency: Σ r^T = TC, 7Σc = DSN, 7Σv = (DSN − B)⁺;
- replay integrity: proposed versus executed, and C_{<t};
- observation leakage: policies read only `env.observation("base")`;
- action bounds and mandatory holds;
- non-zero actor gradients;
- checkpoint round trip;
- deterministic evaluation, including exact reproduction of stored original-TD3 evaluation rows;
- shield monotonicity and ceiling feasibility;
- end-to-end smoke training of every arm.

Implementation defects found by these gates are fixed before full training. Once full training starts, arm definitions,
hyper-parameters and decision rules are frozen.

## 8. Comparators and reuse

Comparators are taken unchanged from `results/v2rl/structured_critic/online/eval`, which was produced by the same
evaluation code on the same keys:
- A1: original TD3;
- A2: structured TD3;
- C1: coordinated MATD3;
- the tuned rules;
- fixed 100 mg/m², for the sensitivity groups.

Re-running those rows exactly through the new evaluator is a gate. Validation 100–199 has been reused across earlier
studies (audit F7), and five formulations are compared here, so every result is exploratory. The confirmation set and
medium noise are replications, not independent confirmation.
