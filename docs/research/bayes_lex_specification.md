# Bayesian-informed lexicographic TD3: experimental specification (S22)

Research only; simulated patients; no clinical claim. Branch `research/bayesian-lexicographic-td3`, created from the
completed external benchmark (`research/external-literature-benchmarking`, `f0d976e`).

**Committed before any comparative result was examined.** At the commit of this document, the full-scale training
queue had been running for under an hour, and none of its selection logs had been read. The only outputs inspected
were two kinds of checks, all implementation checks rather than comparative evaluations:

- bit-identity and reproduction checks;
- 40-episode smoke runs with shortened warm-up and selection sets (`results/studies/bayes_lex/smoke/`).

Every later change is listed as a deviation in the report.

## 1. Question and hypotheses

The external benchmark (S21, `docs/research/external_benchmark_report.md`) found two complementary results:

- The noise-aware lexicographic TD3 (LXn) controls toxicity, but under-doses chemotherapy-tolerant patients.
- The Maier-style Bayesian particle filter halves the error of next-course ANC-nadir prediction, yet its tree-search
  planner did not turn that into better dosing.

S22 asks whether giving the filter's posterior to LXn, as extra observation features, raises tumour control at
comparable toxicity. It also asks whether any gain comes from the Bayesian information, from lexicographic
optimisation, or from their combination.

The S21 LXn reference values were TC 0.225, DSN 3.76 days and P(DSN > 10) of 9.7%. These are values on another
cohort, not targets.

- **H1 (primary):** BLX − LXn > 0 in matched-toxicity tumour control (adj).
- **H2:** BLX − BTD3 > 0 in adj (lexicographic optimisation, given equal Bayesian information).
- **H3:** BTD3 − TD3n ≠ 0 in adj (Bayesian information within standard TD3).
- **H4:** BLX − RULE ≠ 0 in adj.

## 2. Arms

| label | arm | provenance |
|---|---|---|
| **TD3n** | noise-aware standard TD3: historical Lagrangian TD3 (`configs/v2rl/pilot.yaml`), base observation, trained with the noise mixture | **new training.** No full-scale noise-trained standard TD3 exists: `results/v2rl/pilot/td3_medium_k10` has 2 seeds trained at medium noise only. TD3n is therefore trained here, with 5 seeds and the champion's protocol, as the base-observation control of the factorial |
| **LXn** | noise-aware lexicographic TD3, the **frozen champion** | `results/studies/lexmarl_k10/runs/lex_noise_k10`, patient-level-selected checkpoints; unchanged, the same specs as S21 |
| **BTD3** | Bayesian-informed standard TD3: TD3n's learner on base + belief features | new training |
| **BLX** | Bayesian-informed lexicographic TD3: LXn's learner on base + belief features | new training |
| **RULE** | optimised adaptive rule: TN κ10 selection `T_s90_d30_u20_th1.5` (root-cause study; S21 comparator) | frozen, deterministic |
| TD3c | clean-trained standard TD3 (S21 "TD3", `results/v2rl/pilot/td3_clean_k10`) | reference only; not in any confirmatory family |
| FIXED100 | 100 mg/m² at every visit | subgroup definition only (§9) |
| frontier rules | the dense rule frontier (§8) | deterministic |

The four learned arms form a 2 × 2 factorial: {standard, lexicographic} × {base, Bayesian}.

**Reuse verification.** For both base learners, the new training loop reproduces the historical runs bit for bit over
their first 112 episodes (outcomes, losses and gradient norms; test `tests/test_bayeslex.py`):

- the lexicographic loop (`lex`, base observation, mixture) reproduces `lex_noise_k10` seed 0;
- the standard loop (`td3`, base observation, clean) reproduces `td3_clean_k10` seed 0.

The LXn evaluation specs are those of S21, whose harness reproduces the stored LXn evaluations (S21 test).

## 3. Belief features (architecture: `docs/research/bayes_lex_architecture.md`)

**Filter.** The S21 particle filter (`extbench.mcts.ParticleBelief`) is used with its mathematics unchanged:

- M = 1000 prior particles, i.e. training-cohort patients 500–749 × the four ANC models;
- particle propagation by the bit-identical replica (`rootcause.fastsim`) under the executed doses;
- log-normal likelihoods of every measured ANC draw (sd 0.20) and of every observed scan (sd 0.205);
- multinomial resampling when ESS < M/2; no rejuvenation.

Two additions leave every number the filter produces unchanged:

- **Exact de-duplication.** Each distinct particle is propagated once. The test checks that states, weights and
  resampling draws are bit-identical.
- **Leave-one-out prior in training.** When a training patient is one of the prior patients, that patient's four
  particles start at zero weight. This happens in about 25% of training episodes, because the sampler is uniform over
  training patients 0–999. Evaluation patients (validation and test cohorts) are disjoint from the prior.

The filter is reset at every episode. Its resampling seed is a function of the measured baseline record only, so it is
identical across arms for one episode key.

**Features.** There are 16 features, computed at each visit after assimilating that visit's measurements and before
the action:

| feature | definition (posterior over distinct particles with non-zero weight) | intent |
|---|---|---|
| `bel_lognadir_d{25,50,75,100}` | mean ln(next-course nadir) if that dose were given now, ÷ 3 | action-conditioned predicted nadir |
| `bel_sev_d{25,50,75,100}` | mean severe days (ANC < 0.5) in that next course, ÷ 7 | action-conditioned predicted DSN |
| `bel_sd_lognadir_d100` | sd of ln nadir at 100 mg/m², ÷ 3 | posterior uncertainty |
| `bel_sens_mean`, `bel_sens_sd` | mean and sd of the particle's baseline first-course ln nadir at 100 mg/m², ÷ 3 | patient chemotherapy sensitivity |
| `bel_p_tolerant` | P(particle's DSN ≤ 10 under 100 mg/m² at every visit) | tolerance |
| `bel_tumour_resp` | mean particle TC under 100 mg/m² at every visit | tumour sensitivity |
| `bel_dsn_past_frac` | mean accrued severe days of the particles under the executed doses, ÷ 10 | estimated cumulative toxicity |
| `bel_budget_left` | mean (10 − accrued severe days)+, ÷ 10 | estimated remaining toxicity budget |
| `bel_ess_frac` | effective number of distinct particles ÷ M | posterior concentration |

**Information constraints.**

- **Allowed inputs.** The features are functions of `MeasuredView` only: measured labs and observed scans dated on
  or before the visit, plus the clinic's dosing record. The tracker refuses a measurement dated after the visit.
- **Action conditioning.** Action-conditioned quantities use fixed reference doses, never the agent's own pending
  action.
- **The final transition.** The transition that ends an episode repeats the last features. Its next observation is
  masked in every TD target, and no post-horizon measurement is ever assimilated.
- **Never exposed:** true patient parameters, true states, the ANC model, the noise realisation, and the true
  cumulative toxicity.

**Additional model access, compared with the base learners.** These items are the same access the S21 tree-search
planner had, and they are documented as such:

- the simulator structure, through the replica;
- a population prior built from training patients;
- the fixed filter noise sds.

Both Bayesian arms receive the identical features from the identical tracker.

## 4. Learners

BLX and BTD3 are the frozen learner classes (`anc_first.AncFirstLearner` arm `lex`; `oncorl.v2rl.learners.TD3Learner`).
Only the input width changes, from 27 to 43; the base features come first, so every index the frozen code reads is
unchanged.

Unchanged in both, with the champion's and historical values:

- actor and critic architectures ([256, 256]);
- the lexicographic gate and the P-hat estimator;
- the Lagrangian reward and its pooled dual update;
- every hyper-parameter;
- the RNG streams and the initialisation order.

## 5. Training (all four learned arms are trained or were trained by the same protocol)

- **Schedule.** 3000 episodes per seed; seeds 0–4; 100 warm-up episodes; 2 updates per step; the training sampler of
  the historical runs.
- **Observation noise.** A per-episode level drawn statelessly and uniformly from {clean, low, medium, high}. This is
  the champion's noise-mixture protocol.
- **Selection points.** Every 250 episodes, on validation patients 0–24 × 4 ANC models under the balanced mixture
  assignment, with a snapshot at every selection point.
- **Runs.** All runs are resumable at 250-episode checkpoints.
- **No early elimination.** No architecture is eliminated on early training performance, and no run is shortened.
- **Monitoring.** Episode outcomes, losses, gradient norms, Q statistics, the lexicographic feasible fraction, filter
  wall time, resampling counts, distinct particles and leave-one-out exclusions.
- **Smoke test.** A 40-episode smoke test (warm-up 10, 2 selection patients) checked implementation correctness only.

## 6. Checkpoint selection (frozen before any test or validation evaluation)

Each learner family keeps its own established rule, so each base arm keeps the rule under which it was frozen or
historically selected:

- **Lexicographic arms (LXn, BLX):** the patient-level rule (`lexmarl.selection.pls_choice`):
  - exclude trivially safe checkpoints (requested-hold share > 0.25, or cumulative dose < 0.5 × the rule's selection
    cumulative dose of 555.95 mg/m²);
  - take the highest selection TC with P(DSN > 10) ≤ 0.10;
  - otherwise take the smallest violation share.
- **Standard TD3 arms (TD3n, BTD3, TD3c):** the historical `best.pt` rule: the highest selection TC with mean DSN ≤ 10,
  otherwise the smallest violation.
- **Sensitivity:** the other family's rule applied to each new arm.

## 7. Patient sets

| set | patients | use |
|---|---|---|
| tune | training patients 0–199 × 4 | dense-frontier rule tuning |
| selection | validation 0–24 × 4 | checkpoint selection |
| dev | validation 25–99 × 4 | development: frontier coverage and density check, sanity checks |
| validation | validation 100–199 × 4 | secondary validation analysis (reused across studies; LXn was chosen as foundation on it in S17, so it favours LXn) |
| **test** | **new cohort `bayes_lex_test` (ledger index 12), 200 patients × 4 ANC models = 800 episodes per seed and noise level** | **confirmatory, one shot** |

The S21 held-out cohort (index 11) has been examined and is not reused as a test set. The ledger's `test` cohort
(index 2) is never built by RL code.

Cohort 12 was registered in `docs/research/cohort_ledger.md` before any draw. The code refuses to build it unless
`results/studies/bayes_lex/test/preregistration.json` exists and its cohort hash matches. That freeze manifest records
the cohort hash, every checkpoint hash, the frontier rule list, the configurations and the code hashes, and it is
written only after training, checkpoint selection and the frontier are final.

## 8. Dense reference frontier (fixes the S21 low-toxicity gap)

**Grid.** Generalised titration rules (`extbench.rules.TitrateTheta`; replica rule `RULE_TITRATE`), 675 rules in all:

- start ∈ {20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100};
- floor ∈ {10, 25}, with floor ≤ start;
- down ∈ {10, 20, 30};
- up ∈ {0, 10, 20};
- θ ∈ {0.75, 1.0, 1.5, 2.0}, varied only when up > 0.

The grid contains every TN rule.

**Tuning.** Training patients only: tune patients 0–199 × 4, replica, noise replicate 0, separately at each
evaluation noise level L ∈ {clean, low, medium, high}.

**Selection.** For each κ in {0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20}:

- take the rule with the highest tune TC among rules with tune mean DSN ≤ κ;
- break ties by lower DSN, then by name.

The frontier rules for level L are the distinct selections at L, plus the comparator RULE: the canonical design
requires the comparator to be a frontier rule.

**Coverage and density check.** This runs on validation, on dev patients at medium and clean, before the freeze.
Required:

- the frontier's DSN span includes [1.0, 15] days;
- consecutive frontier points are at most 1.0 day apart below 6 days, and at most 2.5 days apart above 6 days.

If the check fails, κ midpoints are added deterministically and the selection is rerun, still on training patients
only. The final rule list is frozen in the manifest.

**Matched-toxicity tumour control** (canonical `oncorl.v2rl.stats`):

- adj = TC − F(DSN), where F is the piecewise-linear frontier through the frontier rules' (DSN, TC) points on the
  same patients and noise level, recomputed in every bootstrap replicate.
- An arm whose mean DSN lies outside the frontier's DSN range is **unsupported**. Its adj is an extrapolation, and
  no claim is made from it. **No other frontier is substituted for a primary claim.**

**Matched violation rate (secondary).**

- Rules are additionally selected on the tune set for each α in {0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20,
  0.25, 0.30, 0.40}: the highest tune TC with tune P(DSN > 10) ≤ α.
- G is the piecewise-linear curve through the Pareto-efficient (P(DSN > 10), TC) points of these rules and the
  frontier rules on the evaluation patients.
- adj_v = TC − G(P(DSN > 10)), at arm and seed level, with support defined in the same way.

**Continuity (secondary).** adj against the S21 TN frontier is also reported.

## 9. Endpoints

**Primary:** adj (dense frontier) on the test cohort at medium noise.

**Secondary:**

- raw TC;
- mean DSN;
- P(DSN > 10);
- adj_v;
- adj at clean, low and high noise;
- validation-set results;
- cumulative dose and holds;
- **ANC-nadir prediction error:** posterior predictive RMSE of ln(course nadir) at each executed dose, by course, for
  the Bayesian arms; the truth comes from the replica of the true patient, used for scoring only;
- **subgroups:** a patient episode is *tolerant* if its DSN ≤ 10 under FIXED100 on the same episode key, and
  *sensitive* otherwise. TC, DSN, P(DSN > 10) and cumulative dose are reported per subgroup;
- **compute:** training wall time, filter time per episode, and decision latency.

## 10. Statistics

These are the canonical methods of S17–S21 (`extbench.stats`):

- **Bootstrap.** Hierarchical bootstrap over patients (the four ANC rows of a patient together) × seeds, 2000
  replicates.
- **Seed-level interval.** A seed-level t interval.
- **Deterministic arms** are replicated over the five seed labels.
- **Calling a contrast.** A contrast is called superior or inferior only if **both** intervals exclude 0 on the same
  side. It is called *equivalent* if both TOST intervals lie within ±0.05 TC. Otherwise it is *inconclusive*.

**Confirmatory family.** H1–H4 on the test cohort at medium noise, with Bonferroni m = 4: test level 1 − 0.0125, and
TOST level 1 − 0.025.

**Toxicity (pre-registered for "comparable toxicity").** For BLX − LXn, both conditions must hold:

- the upper bounds of both 95% intervals of ΔDSN are below +1.0 day;
- the upper bounds of both 95% intervals of ΔP(DSN > 10) are below +0.05.

**Secondary analyses, unadjusted 95% intervals, descriptive:**

- the interaction (BLX − LXn) − (BTD3 − TD3n), on adj;
- subgroup contrasts;
- adj_v;
- other noise levels;
- validation.

## 11. Success criteria (pre-registered)

- **"Bayesian LexTD3 improves tumour control at comparable toxicity"** requires all three of the following. A raw TC
  increase alone is **not** success.
  - H1 called superior;
  - BLX inside the frontier's support;
  - the toxicity criterion (§10) met.
- **"Outperforms Bayesian TD3":** H2 called superior, with both arms supported.
- **Tolerant-patient dosing:** described by the tolerant-subgroup TC, cumulative dose and P(DSN > 10) contrasts
  (BLX − LXn). **Protection of sensitive patients:** described by the sensitive-subgroup P(DSN > 10) contrast. Both
  are descriptive with 95% intervals.

## 12. Order of work and incompleteness policy

1. Smoke test (done; correctness only).
2. Full-scale training of TD3n, BTD3 and BLX (5 seeds each).
3. Checkpoint selection.
4. Frontier tuning, then the coverage check on dev.
5. Dev and validation evaluation.
6. Freeze manifest.
7. Test evaluation, in this order:
   - medium noise: all arms and frontier rules;
   - clean noise: all arms and rules;
   - high noise, then low noise: all arms and rules;
   - validation for the remaining conditions.
8. Analysis.

If compute runs out, checkpoints are preserved and incomplete runs or conditions are reported as incomplete. Sample
sizes, episodes and seeds are never reduced and then described as full scale.
