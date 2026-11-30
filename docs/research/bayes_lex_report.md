# Bayesian-informed lexicographic TD3 (S22): report

Research only; simulated patients; no clinical claim.

- **Branch:** `research/bayesian-lexicographic-td3`, not pushed.
- **Documents:** specification [`bayes_lex_specification.md`](bayes_lex_specification.md), pre-registered at commit
  `a10a823`; architecture [`bayes_lex_architecture.md`](bayes_lex_architecture.md).
- **Code:** `src/oncorl/v2rl/contrib/bayeslex/`.
- **Outputs:** `results/studies/bayes_lex/`.

## 0. Answers in simple terms

1. **Did Bayesian LexTD3 improve tumour control?** **Not established.**
   - **Raw TC:** 0.251 vs 0.220. The raw difference, +0.030, has a 95% interval of [−0.020, 0.075] (bootstrap) and
     [−0.031, 0.091] (seed-level).
   - **Matched-toxicity TC** (the primary endpoint), against the pre-registered dense frontier: +0.014. The 95%
     interval is [−0.016, 0.051] and the Bonferroni-adjusted interval [−0.027, 0.060]; the call is inconclusive.
   - **On the frontier:** both arms lie essentially on the frontier of tuned rules (adj +0.016 and +0.002). On the
     test cohort, at medium noise, neither beats a well-tuned simple rule at its own toxicity level.
2. **Did toxicity increase?** **No, within the pre-registered margins.**
   - **Mean DSN:** 3.95 vs 3.71 days. The difference, +0.24, has an upper 95% bound of +0.85 (< +1.0).
   - **Share of patients over 10 DSN days:** 7.6% vs 8.6%. The difference, −1.0 point, has an upper bound of +1.0
     point (< +5). The "comparable toxicity" criterion is met.
3. **Did we improve dosing for tolerant patients?** **Slightly, and not established.**
   - **Dose:** Bayesian LexTD3 gave tolerant patients about 45 mg/m² more chemotherapy (95% interval [−5, +92];
     seed-level [−18, +109]).
   - **Tumour control:** +0.037 for tolerant patients ([−0.035, +0.104]).
   - **Still under-dosed:** tolerant patients remain clearly under-dosed relative to the optimised rule: 116 mg/m²
     less and 0.095 lower TC.
   - **Sensitive patients stayed protected:** 14.2% over budget, against 16.1% for LexTD3 and 56.9% for the rule.
4. **Did Bayesian TD3 perform equally well?** **No.**
   - **Matched-toxicity TC:** Bayesian standard TD3 is lower than Bayesian LexTD3 (−0.059). This is not called after
     the pre-registered correction, though it is significant before correction.
   - **Toxicity:** Bayesian standard TD3 has more than twice the toxicity of Bayesian LexTD3: 8.3 vs 3.9 DSN days, and
     32.9% vs 7.6% of patients over budget.
   - **Within standard TD3:** the Bayesian features raised matched-toxicity TC by +0.088. This is not called (the
     seed-level interval includes 0), but it is the largest Bayesian effect seen. It is not robust to the checkpoint
     rule: under the patient-level rule it is +0.023.
   - **Interaction:** Bayesian information helps standard TD3 more than lexicographic TD3, with an interaction of
     −0.073 [−0.135, +0.013]. The likely reason is that the lexicographic gate already extracts much of what the
     belief adds.
5. **Are the improvements statistically supported?** **No.** None of the four confirmatory contrasts is called.
   - **Other test noise levels (secondary)** show the same picture: Bayesian LexTD3 − LexTD3 is +0.004 (clean),
     +0.032 (high) and −0.003 (low; formally equivalent within ±0.05). None is called.
   - **Validation and development sets (secondary)** also agree: the difference is between +0.001 and +0.019.
   - **Secondary, unadjusted analyses:** at matched violation rate, Bayesian LexTD3 is above the rule (+0.078) and
     above Bayesian TD3 (+0.157). The difference from LexTD3 (+0.038) is not established.
6. **What limitations remain?** See §11. In short:
   - The filter collapses onto a few prior patients, because it has no rejuvenation, and its first-course
     predictions are poor (RMSE 1.38 in log nadir).
   - Five seeds give wide seed-level intervals.
   - Under noise, the standard TD3 arms select near-zero-dose early checkpoints in several seeds.
   - Everything happens in one simulator; the filter's prior uses the simulator's own population model.

## 1. Question

S21 found two complementary results:

- The noise-aware lexicographic TD3 (LXn) protects toxicity-sensitive patients, but under-doses tolerant ones.
- A Bayesian particle filter halves the toxicity-prediction error, yet its tree-search planner did not turn that into
  better dosing.

S22 gave LXn the filter's posterior as observation features, and built a 2 × 2 factorial so that the Bayesian effect
can be separated from the lexicographic effect.

## 2. Design (pre-registered, `a10a823`)

| item | S22 choice |
|---|---|
| arms | TD3n (noise-aware standard TD3, **new**: no full-scale one existed), LXn (frozen champion), BTD3, BLX (new), RULE (S21 comparator, TN κ10); TD3c (clean-trained TD3) as a reference |
| belief | S21 particle filter (1000 particles = training patients 500–749 × 4 ANC models), unchanged mathematics; exact de-duplication; leave-one-out prior in training; 16 measured-only features, including next-course nadir and severe days at 25/50/75/100 mg/m² |
| learners | frozen classes; input 27 → 43; everything else unchanged |
| training | 3000 episodes × 5 seeds per new arm, champion protocol (noise mixture, selection every 250 episodes on validation 0–24); identical in the base and Bayesian versions |
| checkpoints | lexicographic arms: patient-level rule; standard TD3 arms: historical best.pt; the other rule as sensitivity |
| frontier | 675-rule titration grid tuned on training patients 0–199 at each noise level; κ from 0.5 to 20 (22 values); coverage and density checked on validation 25–99 |
| test | **new cohort 12** `bayes_lex_test` (200 patients × 4 ANC models), evaluated once after the freeze manifest (`f119145`) |
| primary | adj on the dense frontier, test, medium noise; Bonferroni m = 4 (H1 BLX−LXn, H2 BLX−BTD3, H3 BTD3−TD3n, H4 BLX−RULE); both intervals must exclude 0 |
| toxicity | BLX−LXn: upper 95% bounds of ΔDSN < +1.0 day and of ΔP(DSN > 10) < +0.05, for both intervals |

**Verification before any comparison:**

- **Bit-identical filter.** The de-duplicated filter is bit-identical to the S21 filter.
- **Bit-for-bit base loops.** With the belief off, both training loops reproduce the historical runs bit for bit:
  `lex_noise_k10` seed 0 and `td3_clean_k10` seed 0, over 104–112 episodes.
- **Reused checkpoints.** LXn and TD3c evaluate identically in the new harness (`checks/s21_compatibility.md`).
- **Information leakage tests.**
  - The features are causal: a fresh tracker fed only the past views reproduces them.
  - Measurements dated after the visit are refused.
  - The belief never individualises the patient (monkeypatched constructors raise).
  - The leave-one-out exclusion works.
  - The prior is disjoint from every evaluation and tuning patient.

## 3. Training (§5)

All 15 new runs completed 3000 episodes, with no non-finite value. See `report/training_summary.csv` and
`report/fig_training_curves.png`.

| arm | wall time per seed | last-500-episode TC / DSN / P(DSN > 10) | filter s per episode | leave-one-out share | checkpoints (native rule) |
|---|---|---|---|---|---|
| TD3n | 0.57 h | 0.254 / 9.90 / 0.349 | — | — | best.pt: 2999, 999, 249, 1749, 2499 |
| BTD3 | 4.21 h | 0.301 / 9.88 / 0.360 | 3.10 | 0.245 | best.pt: 2999, 249, 249, 1249, 2749 |
| BLX | 4.27 h | 0.212 / 4.29 / 0.116 | 3.07 | 0.245 | patient-level: 1249, 999, 2999, 1499, 2499 (all feasible) |
| LXn (frozen, S19) | 1.03 h (other load) | 0.203 / 4.50 / 0.143 | — | — | patient-level: 2999, 2499, 2749, 1499, 1999 |

**Bayesian runs.** BLX's lexicographic feasible fraction (0.82–0.85) and gradient norms match LXn's.

**Posterior stability.** The posterior is stable but degenerate: by the end of an episode about 11 distinct particles
remain (effective fraction 0.002), because the S21 filter has no rejuvenation.

**Standard TD3 checkpoints.** Under the noise mixture, neither TD3n nor BTD3 ever met the patient-level rule. The
historical rule picked an early, low-dose checkpoint (episode 249) for 1 TD3n seed and 2 BTD3 seeds, because later
checkpoints exceeded a mean of 10 DSN days on the selection set. This is the pre-registered native rule.

## 4. Dense frontier (§8)

Rules were tuned on training patients only.

- **Coverage on development patients:**
  - **medium:** 23 rules spanning DSN 0.22–15.53; span and density pass.
  - **clean:** 22 rules, 0.08–14.66; a 11.3–14.7 gap remains after the midpoint round, and the span is 0.34 days short
    of 15.
  - **high:** 23 rules, 0.20–14.99; gaps at 3.9–4.9 and 5.3–6.6.
  - **low:** 23 rules, 0.30–15.30; a 12.0–15.3 gap.
- **Residual shortfalls** are reported, not repaired by other means.
- **Strength.** The dense frontier is much stronger at low toxicity than the S21 TN frontier. On the test cohort at
  medium noise every arm is inside its support, so **the S21 support problem is fixed**.

## 5. Primary results: test cohort (index 12), medium noise, 200 patients × 4 ANC models

| arm | TC | DSN [95% CI] | P(DSN > 10) [95% CI] | cumulative dose (mg/m²) | adj (dense frontier) [95% CI] | support |
|---|---|---|---|---|---|---|
| TD3n | 0.266 | 8.93 [7.58, 10.33] | 0.336 [0.287, 0.386] | 530 | −0.131 [−0.178, −0.075] | yes |
| LXn | 0.220 | 3.71 [3.14, 4.31] | 0.086 [0.064, 0.109] | 467 | +0.002 [−0.026, +0.036] | yes |
| BTD3 | 0.321 | 8.34 [7.13, 9.58] | 0.329 [0.272, 0.384] | 545 | −0.043 [−0.100, −0.004] | yes |
| **BLX** | 0.251 | 3.95 [3.45, 4.45] | 0.076 [0.059, 0.095] | 496 | **+0.016 [−0.008, +0.054]** | yes |
| RULE | 0.364 | 8.35 [7.22, 9.56] | 0.302 [0.254, 0.351] | 632 | 0 | yes |
| TD3c | 0.306 | 9.94 [8.12, 11.78] | 0.366 [0.306, 0.426] | 556 | −0.104 [−0.146, −0.071] | yes |

The intervals of absolute TC are wide (about ±0.12) because of between-patient heterogeneity shared by every arm.
Inference therefore rests on the paired contrasts below.

**Confirmatory family** (adj; Bonferroni m = 4; bootstrap and seed-level intervals):

| contrast | Δadj | 95% bootstrap | 95% seed-level | adjusted bootstrap | adjusted seed-level | decision |
|---|---|---|---|---|---|---|
| H1 BLX − LXn | +0.014 | [−0.016, +0.051] | [−0.024, +0.053] | [−0.027, +0.060] | [−0.040, +0.069] | inconclusive |
| H2 BLX − BTD3 | +0.059 | [+0.018, +0.129] | [+0.005, +0.141] | [+0.005, +0.148] | [−0.025, +0.171] | inconclusive (superior before correction) |
| H3 BTD3 − TD3n | +0.088 | [+0.013, +0.145] | [−0.009, +0.161] | [−0.009, +0.165] | [−0.042, +0.194] | inconclusive |
| H4 BLX − RULE | +0.016 | [−0.008, +0.054] | [−0.015, +0.059] | [−0.017, +0.063] | [−0.036, +0.080] | inconclusive |

**Toxicity of BLX − LXn** (pre-registered criterion):

- ΔDSN +0.24 days, bootstrap [−0.27, +0.72], seed-level [−0.38, +0.85];
- ΔP(DSN > 10) −0.010, [−0.032, +0.010] and [−0.030, +0.009];
- **comparable toxicity: met.**

**Raw TC, BLX − LXn:** +0.030, bootstrap [−0.020, +0.075], seed-level [−0.031, +0.091].

**Cumulative dose, BLX − LXn:** +29 mg/m², bootstrap [+6, +53], seed-level [−1, +60].

**Pre-registered success criteria (§11):**

- "Improves tumour control at comparable toxicity" requires H1 superior; **not met**, although BLX is supported and
  toxicity is comparable.
- "Outperforms Bayesian TD3" requires H2 superior; **not met** after correction.

**Secondary contrasts** (unadjusted 95%; both intervals):

| contrast | Δadj | call |
|---|---|---|
| BLX − TD3n | +0.146 | superior |
| LXn − TD3n | +0.132 | superior |
| BLX − TD3c | +0.120 | superior |
| LXn − RULE | +0.002 | equivalent within ±0.05 |
| BTD3 − RULE | −0.043 | inconclusive |
| TD3n − RULE | −0.131 | inferior |
| LXn − BTD3 | +0.045 | inconclusive |

**Interaction** (BLX − LXn) − (BTD3 − TD3n): −0.073, bootstrap [−0.135, +0.013], seed-level [−0.150, +0.027].

**Matched violation rate (secondary; G through the Pareto-efficient rules):**

| arm | adj_v |
|---|---|
| BLX | +0.078 [+0.048, +0.125] |
| LXn | +0.040 [+0.008, +0.076] |
| BTD3 | −0.079 |
| TD3n | −0.136 |

Contrasts: BLX − LXn +0.038 (inconclusive; bootstrap lower bound −0.000); BLX − BTD3 +0.157 (superior); BLX − RULE
+0.078 (superior).

**Continuity with the S21 TN frontier:** BLX adj +0.062 (supported); LXn +0.046, still below the TN frontier's range
on this cohort.

Figures:

- `report/fig_tradeoff_test_medium.png`: TC vs DSN, with the frontier;
- `report/fig_forest_test_medium.png`: adj contrasts;
- `report/fig_subgroups_test_medium.png`: subgroups.

## 6. Tolerant and sensitive patients (descriptive)

A patient episode is *tolerant* when DSN ≤ 10 under 100 mg/m² at every visit on the same episode key. On the test
cohort, at medium noise, 375 of 800 episodes are tolerant.

| subgroup | arm | TC | DSN | P(DSN > 10) | cumulative dose |
|---|---|---|---|---|---|
| tolerant | LXn | 0.370 | 0.24 | 0 | 604 |
| tolerant | BLX | 0.407 | 0.37 | 0 | 650 |
| tolerant | BTD3 | 0.420 | 0.37 | 0 | 640 |
| tolerant | RULE | 0.502 | 0.34 | 0 | 766 |
| sensitive | LXn | 0.089 | 6.77 | 0.161 | 345 |
| sensitive | BLX | 0.113 | 7.10 | 0.142 | 361 |
| sensitive | BTD3 | 0.233 | 15.37 | 0.619 | 462 |
| sensitive | RULE | 0.242 | 15.41 | 0.569 | 513 |

Contrasts (95%, bootstrap and seed-level):

**Tolerant patients, BLX − LXn:**

- TC +0.037, [−0.035, +0.104] and [−0.055, +0.128];
- dose +45, [−5, +92] and [−18, +109];
- DSN +0.13, [−0.00, +0.26].

**Tolerant patients, BLX − RULE:** TC −0.095, [−0.153, −0.046]; dose −116, [−155, −83].

**Sensitive patients, BLX − LXn:** P(DSN > 10) −0.019, [−0.058, +0.020]; dose +15, [+2, +28].

The belief moved dosing in the intended direction: more for tolerant patients, protection kept for sensitive ones.
But the shift is small, and tolerant patients are still far below the rule's dosing.

## 7. ANC-nadir prediction error (the belief inside the agents)

Posterior predictive RMSE of ln(course nadir) at the executed dose, test cohort, medium noise, mean over seeds:

| course | 1 | 2 | 3 | 4 | 6 | 8 | all |
|---|---|---|---|---|---|---|---|
| BLX | 1.38 | 0.45 | 0.34 | 0.28 | 0.27 | 0.24 | 0.57 |
| BTD3 | 1.39 | 0.53 | 0.42 | 0.34 | 0.33 | 0.32 | 0.62 |

**Course 1** is essentially the prior: only the baseline ANC has been seen, and the first-course RMSE (1.38) is above S21's overall prior-predictive error (1.02 on development patients under the rule).

**From course 2 on**, the error falls to about a quarter. The bias is small (|mean error| < 0.035).

**Severe-day prediction:** the mean absolute error is 0.49 days per course for BLX.

**Under BTD3's doses**, which are higher and more variable, prediction is slightly worse.

## 8. Secondary noise levels, sensitivity rule, validation

**Test cohort at the other noise levels** (each with its own dense frontier; secondary; Bonferroni m = 4 calls
reported for the confirmatory contrasts, 95% elsewhere):

| noise | adj: TD3n / LXn / BTD3 / BLX / TD3c | BLX − LXn | BLX − BTD3 | BTD3 − TD3n | BLX − RULE | LXn − RULE | interaction | toxicity criterion (BLX − LXn) |
|---|---|---|---|---|---|---|---|---|
| **medium (primary)** | −0.131 / +0.002 / −0.043 / +0.016 / −0.104 | +0.014 | +0.059 | +0.088 | +0.016 | +0.002 (equivalent) | −0.073 | met |
| clean | −0.105 / +0.020 / −0.034 / +0.024 / −0.087 | +0.004 | +0.058 | +0.071 | +0.024 | +0.020 (equivalent) | −0.067 | not met (ΔDSN upper bound +1.09) |
| high | −0.126 / −0.024 / −0.090 / +0.008 / −0.124 | +0.032 | +0.098 | +0.036 | +0.008 | −0.024 (equivalent) | −0.004 | met |
| low | −0.107 / +0.028 / −0.033 / +0.025 / −0.093 | −0.003 (**equivalent** within ±0.05) | +0.058 | +0.074 | +0.025 | +0.028 (equivalent) | −0.077 | not met (ΔDSN upper bound +1.03) |

At every noise level, all arms are inside the frontier's support. No contrast among H1–H4 is called at any noise
level. BLX − LXn ranges from −0.003 (low noise: formally equivalent) to +0.032. It is largest at high noise, where
LXn falls slightly below the rules (−0.024) and BLX does not (+0.008).

**Checkpoint-rule sensitivity** (test, medium; the other family's rule for each new arm,
`report/contrasts_test_medium_sensitivity.csv`):

| arm, other rule | TC | DSN | P(DSN > 10) | adj |
|---|---|---|---|---|
| BLX, historical best.pt | 0.279 | 4.46 | 0.123 | +0.034 [+0.013, +0.061] |
| BTD3, patient-level | 0.256 | 7.82 | 0.291 | −0.104 |
| TD3n, patient-level | 0.206 | 6.90 | 0.268 | −0.127 |

Contrasts under the other rule (Bonferroni m = 4):

| contrast | Δadj | call |
|---|---|---|
| BLX(alt) − LXn | +0.033 | inconclusive |
| BLX − BTD3(alt) | +0.120 | **superior** |
| BTD3(alt) − TD3n(alt) | +0.023 | inconclusive |
| BLX(alt) − RULE | +0.034 | inconclusive (superior before correction) |

So **the Bayesian gain within standard TD3 depends on the checkpoint rule**: +0.088 under the native rule, +0.023
under the other. BLX's lead over Bayesian TD3 is larger, and is called, when TD3 uses the patient-level rule.

**Validation** (patients 100–199; secondary; favours LXn by construction, because LXn was selected on it in S17):

| view | adj: TD3n / LXn / BTD3 / BLX / TD3c | BLX − LXn | BLX − BTD3 | BTD3 − TD3n | BLX − RULE |
|---|---|---|---|---|---|
| medium | −0.119 / +0.029 / −0.042 / +0.048 / −0.097 | +0.019 (equivalent) | +0.090 | +0.076 | +0.048 (superior, m = 4) |
| clean | −0.088 / +0.030 / −0.030 / +0.043 / −0.077 | +0.013 | +0.073 | +0.058 | +0.043 |

**Development** (patients 25–99, medium): BLX − LXn +0.001; BTD3 − TD3n +0.069.

The validation and development sets reproduce the test pattern:

- BLX ≈ LXn;
- Bayesian information helps standard TD3;
- LXn and BLX are at or slightly above the rule frontier;
- the standard TD3 arms are below it.

## 9. Compute and additional model access

| arm | mean decision latency | worst decision | filter s per episode | training wall time per seed |
|---|---|---|---|---|
| TD3n / TD3c | 0.19 ms | 7 ms | — | 0.57 h |
| LXn | 0.58 ms | 20 ms | — | 1.03 h (S19, other load) |
| BTD3 | 302 ms | 18.0 s | 2.5 | 4.21 h |
| BLX | 315 ms | 17.8 s | 2.6 | 4.27 h |

Latencies were measured with 6 evaluation workers. Training wall times were measured with 6 runs in parallel; TD3n,
under the same queue, is the like-for-like reference.

**Cost of the belief.** It is the whole cost: about 7× the training time of TD3n.

**Why decisions are expensive.** The latency comes from the next-course predictions over the distinct particles.
The first visit uses an exact cache. After resampling, few particles remain, so later visits are cheap.

**Additional model access, compared with the base arms and the rule.** The belief uses:

- the simulator structure, through the replica;
- a population prior from 250 training patients × 4 ANC models;
- fixed filter noise sds.

This is the same access as S21's tree-search planner.

## 10. Interpretation

**What the belief changes.** The Bayesian features did what they were designed to do:

- BLX doses tolerant patients more and keeps the sensitive patients protected;
- its nadir predictions are accurate after the first course;
- standard TD3 gains the most from them, with 0.6 fewer DSN days and higher matched-toxicity TC.

**Why the effect is small.** BLX's matched-toxicity gain over LXn is about +0.014 TC, smaller than the seed-to-seed
spread. Three reasons are plausible:

1. **The lexicographic gate already uses most of the information.** P-hat and the toxicity critics act as a learned
   belief over measured labs. The negative interaction (Bayesian features help TD3 more than LX) points the same way.
2. **The posterior is weakest exactly where it matters most.** The first-course prediction is prior-level, and with
   no rejuvenation the posterior later collapses onto a few prior patients. It cannot represent patients outside the
   250-patient prior.
3. **The dense frontier is a strong reference.** At LXn's toxicity a well-tuned titration rule already reaches
   TC ≈ 0.22. LXn sits on that frontier (+0.002; equivalent within ±0.05) rather than above it. S21's apparent margin
   came from comparing against a frontier that did not reach this toxicity level.

**How S21's conclusion changes.** With a frontier that covers LXn's operating point, the champion's advantage over
simple rules disappears at matched toxicity: LXn − RULE is +0.002, equivalent. The learned agents' remaining value is
the *operating point* they choose, not efficiency at a given toxicity: at about 4 DSN days, an 8.6% over-budget
share against the κ10 rule's 30%.

## 11. Limitations

- **Statistical power.** Five seeds per arm; the seed-level intervals dominate. The confirmatory differences of
  interest (about 0.015–0.06) are near the resolution of this design.
- **The filter is the S21 filter, unchanged.** Its limitations are:
  - no rejuvenation, so the posterior degenerates after about three courses;
  - fixed noise sds (0.20 / 0.205) at every noise level, so it is over-confident at high noise;
  - a 250-patient prior;
  - first-course predictions at prior level.
- **Standard TD3 checkpoints.** Under the noise mixture the standard TD3 arms never met the patient-level rule. The
  historical rule picks early, low-dose checkpoints in several seeds, which makes TD3n and BTD3 seed-to-seed variable.
  The other rule is reported as a sensitivity analysis (§8).
- **Frontier coverage shortfalls at clean, high and low noise** (§4). They lie above the learned arms' operating
  range except for the high-noise gap at 3.9–4.9 days.
- **One simulator.** The belief's prior comes from the same population model as the patients. This favours the
  Bayesian arms relative to a real setting, where the model would be misspecified.
- **The validation set was reused across studies.** LXn was chosen as the foundation on it.

## 12. Deviations (each decided before the affected results were examined)

| id | what | why | effect |
|---|---|---|---|
| D1 | The training queue was launched about 25 minutes before the specification commit (`a10a823`), from identical code. `training_code.sha256` hashes the learner, belief, policy and train modules and the configurations; they are unchanged through the end of training (verified). | compute: training was the bottleneck | none; no training output was read before the commit |
| D2 | Three malformed config files (names containing spaces, from a failed shell loop) were committed in `a10a823` and removed in `076c0f5`. | shell quoting | none; no run used them |
| D3 | The bash process running the training queue was terminated after `scripts/bayes_lex.sh` was edited, because bash reads scripts incrementally. `xargs` and every training job continued. | prevent bash from executing edited bytes | none on training |
| D4 | `__main__.py`, `arms.py` and `analysis.py` gained CLI and reporting features after the training launch (`cmd_train` unchanged). After the freeze, `analysis.py` received reporting-only fixes: the frontier-point table's column order, and the trade-off figure drawing DSN intervals only (`32e9638`). Also, the checkpoint-rule sensitivity arms are analysed in their own panel: adding them to the primary panel changes the bootstrap's random-number sequence. Point estimates and decisions are unaffected; the primary tables equal those of the first analysis run. | tooling / reporting | none on any statistic or decision |
| D5 | Frontier coverage residuals at clean, high and low noise after the pre-registered midpoint round (§4). | the grid has no rule in those ranges | support narrower than specified there; reported |
| D6 | One full-suite test (`test_import_listing_and_validation_mutate_nothing`) failed while training and evaluation jobs were writing to `results/studies/`, and was rerun when the tree was idle (§13). | concurrency artefact | none |
| D7 | Evaluation order: the checkpoint-rule sensitivity arms (medium) were run after clean and before high and low. | priority | none |

## 13. Tests

- **Study gates.** `tests/test_bayeslex.py` has 19 gates, all passing. They include:
  - the bit-for-bit reproduction of the historical runs;
  - bit-for-bit resume of both Bayesian arms;
  - filter exactness and the leave-one-out prior;
  - causality and leakage of the features;
  - replica equivalence of the rules.
- **Full repository suite** (single-threaded, during training): 1400 passed and 1 failed (D6). The skipped remainder
  then passed (126). With the results tree idle at the end, the concurrency-sensitive test passed, and `tests/test_bayeslex.py` plus `tests/test_v2rl_cohorts.py` were rerun after the last code edit: 51 passed (19 + 32). `ruff` is clean.
- **Artifacts:** `results/studies/bayes_lex/ARTIFACTS.sha256` covers 906 gitignored files (checkpoints, buffers, raw episode and visit rows).

## 14. Reproduction

Environment:

- Python 3.10 virtual environment (`requirements-lock.txt`);
- PyTorch on CPU, one thread per process;
- Numba for the replica and the belief kernels.

Hardware: Apple M1 (4 performance + 4 efficiency cores), 8 GB RAM.

```bash
scripts/bayes_lex.sh tests        # study gates (tests/test_bayeslex.py)
scripts/bayes_lex.sh smoke        # 40-episode correctness smoke (not evidence)
scripts/bayes_lex.sh train        # BLX, BTD3, TD3n x seeds 0-4 x 3000 episodes (job queue; WORKERS=6)
scripts/bayes_lex.sh select       # checkpoint choices
scripts/bayes_lex.sh frontier     # dense rule frontiers (training patients) + dev coverage check
scripts/bayes_lex.sh dev          # development evaluation (validation 25-99)
scripts/bayes_lex.sh validate     # validation analysis (validation 100-199, medium + clean)
scripts/bayes_lex.sh freeze       # test pre-registration -- once
scripts/bayes_lex.sh test         # one-shot test evaluation (medium, clean, alt rules, high, low)
scripts/bayes_lex.sh analyze      # tables + figures in results/studies/bayes_lex/report
scripts/bayes_lex.sh manifest     # ARTIFACTS.sha256
```

**Determinism.**

- Every run and shard is resumable.
- Re-running the evaluation reproduces the stored shards bit for bit: the policies are deterministic given their
  checkpoint, the noise uses common random numbers, and the filter's resampling seed is derived from the measured
  baseline record.
- The training loops are deterministic on CPU, and resuming a run is bit-identical (tested).
