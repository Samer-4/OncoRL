# Full-scale lexicographic SAC and multi-agent SAC: report

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness. Meeting a simulated toxicity budget is not
> a clinical safety guarantee.

- **Study:** `sac_full_scale`, branch `research/sac-full-scale` (from `130f856`).
- **Pre-registration:** [`sac_full_scale_specification.md`](sac_full_scale_specification.md), committed at
  `7fc3194` before any full-scale training.
- **Outputs:** `results/studies/sac_full_scale/` (tables and figures in `report/`).
- **Status:** exploratory. The primary reporting patients (validation 100–199) have been reused by every study since
  the engineering audit (audit F7). Validation 25–99 chose the shortlist, so results on it are not independent.

## Summary

At full scale (5 seeds × 3000 episodes, validation 100–199, medium observation noise, patient-level checkpoint rule):

| achievement | contrast | difference in adj | claim (spec §6) |
|---|---|---|---|
| A: multi-agent SAC beats the tuned rule | P1 MASAC − D | +0.021; bootstrap [−0.014, +0.063]; seed t [−0.004, +0.045] | **not established** (inconclusive; not equivalence) |
| B: multi-agent SAC beats noise-trained lexicographic TD3 | P2 MASAC − LXn | −0.058; [−0.086, −0.034]; [−0.084, −0.032] | **contradicted**: called lower, Bonferroni-robust, lower under both alternative frontiers |
| C: multi-agent SAC beats single-agent SAC | P3 MASAC − SAC | −0.003; [−0.025, +0.020]; [−0.027, +0.021] | **not established**; both intervals lie within the pre-specified ±0.05 equivalence margin |

Single-agent SAC:
- **P4, SAC − LXn:** −0.056, contradicted on the same criteria as P2.
- **P5, SAC − D:** +0.023, not established. The seed interval excludes zero but the bootstrap does not.

Main conclusions:
- **Screening did not hold up at full scale.** Neither SAC architecture improved on the existing noise-trained
  lexicographic TD3, and the +0.034 screening advantage of multi-agent SAC over the TD3 reference reversed.
- **Toxicity specialist: useful.**
- **Oncology specialist: no value at matched toxicity.** It adds nothing beyond always dosing at the permitted
  ceiling, but it keeps more patients inside the budget.
- **Withholding fell but did not disappear.** Stochastic training reduced the toxicity specialist's withholding
  relative to lexicographic MATD3, but voluntary holds stayed far above the single-agent arms.
- **Critics did not improve.** The tumour critics remain at chance for dose direction.

## 1. What was run

The full design is in the specification. In brief:

**Arms:**
- **Arm A, noise-trained lexicographic TD3 (LXn):** reused. Bit-identical reproduction and 93 artifact hashes were
  verified before the specification commit (`verification/arm_a_reuse.json`).
- **Arm B, lexicographic SAC:** fresh runs.
- **Arm C, lexicographic multi-agent SAC (ceiling × fraction):** fresh runs.

Arms B and C used the unchanged Stage 3 screening configurations: seeds 0–4, 3000 episodes, the noise-mixture
training distribution, the patient budget B = 10 days and checkpoints every 250 episodes. No screening checkpoint was
continued and no seed was discarded.

**Selection:** the patient-level rule (α = 0.10) on validation 0–24 under the mixture assignment. The historical rule
and last.pt are sensitivity analyses.

**Gates before training:**
- 50 screening gates plus 7 study tests passed, and the full suite passed (1368 tests);
- the parity audit (34 settings, 11 justified differences) was produced;
- the Arm A reuse verification passed;
- both 50-episode smoke runs were finite.

No defect was found and no training-time change was made.

**Evaluation:** the screening evaluator with common random numbers, on validation 100–199 (primary) and 25–99, under
clean and medium noise. Statistics use the canonical package, with one shared bootstrap per view.

### Deviations

- **SAC seed 0 post-processing ran outside the launcher.** Selection, evaluation and the probe for SAC seed 0 were run
  directly, at low priority, to validate the pipeline while training continued. The code and outputs are identical to
  the launcher's; only their wall time is absent from `launcher_summary.json`.
- **Overlapping campaigns.** The post-processing campaign started on finished runs while the last two MASAC runs were
  still training. This used a `--ready-only` option added to the study CLI after the specification commit; it changes
  only which jobs a campaign launches. Post-processing and probe campaigns write their own resource logs
  (`resources_post.csv`, `resources_probe.csv`).
- **Separate thermal log.** A process logged `pmset -g therm` and the free-memory level every 60 s (`thermal.csv`).
- **Report fixes before any claim was read.** Two report-code defects were fixed: an invalid intervention label and a
  pandas attribute clash. No statistic changed.
- **No decision rule changed.**

## 2. Primary family (medium noise, validation 100–199)

| id | contrast | point | bootstrap 95% | seed t 95% | seed t 99% (Bonferroni) | dense frontier | hindsight frontier | seed-level d | claim |
|---|---|---|---|---|---|---|---|---|---|
| P1 | MASAC − D | +0.021 | [−0.014, +0.063] | [−0.004, +0.045] | [−0.020, +0.061] | +0.023, n.s. | −0.005, n.s. | 1.05 | not established |
| P2 | MASAC − LXn | −0.058 | [−0.086, −0.034] | [−0.084, −0.032] | [−0.096, −0.020] | −0.058, lower | −0.057, lower | −3.33 | contradicted |
| P3 | MASAC − SAC | −0.003 | [−0.025, +0.020] | [−0.027, +0.021] | [−0.039, +0.034] | −0.002, n.s. | −0.000, n.s. | −0.17 | not established (equivalent within ±0.05) |
| P4 | SAC − LXn | −0.056 | [−0.084, −0.033] | [−0.075, −0.037] | [−0.084, −0.027] | −0.056, lower | −0.057, lower | −4.40 | contradicted |
| P5 | SAC − D | +0.023 | [−0.004, +0.053] | [+0.011, +0.035] | [+0.004, +0.043] | +0.025, n.s. | −0.005, n.s. | 2.43 | not established |

- Seed intervals are Welch t between independent seed families, or a one-sample t against the rule. "n.s." means not
  called.
- The seed-level d is the difference divided by the pooled seed SD.
- The seed-t reconstruction matches the canonical package exactly (maximum deviation 0).

**Every seed** (adj, medium):

| arm | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean (SD) |
|---|---|---|---|---|---|---|
| LXn (Arm A) | +0.079 | +0.060 | +0.079 | +0.102 | +0.073 | +0.079 (0.015) |
| SAC (Arm B) | +0.033 | +0.015 | +0.033 | +0.012 | +0.024 | +0.023 (0.010) |
| MASAC (Arm C) | +0.049 | +0.029 | −0.004 | +0.018 | +0.011 | +0.021 (0.020) |

Every SAC and MASAC seed is below the lowest LXn seed. MASAC seed 2's primary checkpoint is episode 249: it was the
only checkpoint meeting the chance constraint (selection violation share 0.08). Seed 3 of MASAC and seeds 1 and 3 of
SAC had no feasible checkpoint, so the pre-specified fallback applied (smallest violation share). Fallbacks are common
in every lexicographic arm: LXn 2 of 5 seeds, MAn 3 of 5.

![Primary contrasts](../results/studies/sac_full_scale/report/fig_primary_contrasts.png)

## 3. Secondary analyses

**Clean observations** (`secondary_clean_contrasts.csv`):

| contrast | point | bootstrap | seed t | claim |
|---|---|---|---|---|
| MASAC − D | +0.047 | [+0.007, +0.092] | [+0.018, +0.076] | supported but sensitive: not Bonferroni-robust, not called under either alternative frontier |
| MASAC − LXn | −0.072 | [−0.104, −0.042] | [−0.103, −0.042] | contradicted |
| MASAC − SAC | −0.018 | [−0.043, +0.006] | [−0.046, +0.011] | not established (equivalent within ±0.05) |
| SAC − LXn | −0.055 | [−0.082, −0.030] | [−0.078, −0.031] | contradicted |
| SAC − D | +0.065 | [+0.033, +0.105] | [+0.050, +0.080] | supported but sensitive: not called under the hindsight frontier (+0.025) |

**Replication views** (adj difference; called direction in brackets; `contrasts.csv`):

| view | MASAC − LXn | SAC − LXn | MASAC − SAC | MASAC − D | SAC − D |
|---|---|---|---|---|---|
| primary checkpoint, validation 25–99, medium (not independent) | −0.068 (lower) | −0.054 (lower) | −0.013 | −0.003 | +0.010 |
| primary checkpoint, validation 25–99, clean (not independent) | −0.079 (lower) | −0.050 (lower) | −0.029 | +0.024 | +0.052 |
| last.pt, validation 100–199, medium | −0.053 (lower) | −0.049 (lower) | −0.004 | +0.028 | +0.032 (higher) |
| last.pt, validation 100–199, clean | −0.071 (lower) | −0.052 (lower) | −0.020 | +0.056 (higher) | +0.076 (higher) |
| historical rule, validation 100–199, medium | −0.050 (lower) | −0.037 (lower) | −0.014 | +0.015 | +0.029 (higher) |
| historical rule, validation 100–199, clean | −0.058 (lower) | −0.035 (lower) | −0.024 | +0.049 (higher) | +0.072 (higher) |

Both SAC arms are called below LXn in all eight views, every checkpoint rule, both noise levels and both partitions. So
the deficit is not an artefact of MASAC seed 2's early checkpoint or of the selection rule.

**Per ANC model** (medium, adj; `per_anc_model.csv`):

| contrast | Friberg 2002 | Hansson 2010 | Kloft 2006 | Ozawa 2007 |
|---|---|---|---|---|
| MASAC − LXn | −0.068 (lower) | −0.046 (lower) | −0.059 (lower) | −0.061 (lower) |
| SAC − LXn | −0.085 (lower) | −0.036 (lower) | −0.053 (lower) | −0.050 (lower) |
| MASAC − D | +0.051 | −0.044 (lower) | −0.001 | +0.085 (higher) |
| SAC − D | +0.034 | −0.035 (lower) | +0.004 | +0.095 (higher) |
| MASAC − SAC | +0.017 | −0.009 | −0.005 | −0.011 |

Against the rule, the sign depends on the ANC model: higher under Ozawa, lower under Hansson. LXn and MAn show the same
pattern.

**All comparators** (`arms.csv`; adj with bootstrap 95%; training noise / objective):

| arm | training | medium | clean |
|---|---|---|---|
| A1 original TD3 | clean / pooled Lagrangian | −0.074 [−0.114, −0.042] | −0.042 [−0.087, −0.007] |
| A2 structured-critic TD3 | clean / pooled Lagrangian | +0.011 [−0.010, +0.035] | +0.024 [−0.004, +0.058] |
| HM hard-min MATD3 | clean / pooled Lagrangian | −0.094 [−0.133, −0.059] | −0.071 [−0.108, −0.038] |
| C1 coordinated MATD3 | clean / pooled Lagrangian | −0.053 [−0.092, −0.023] | −0.016 [−0.063, +0.021] |
| CB bounded coordinated MATD3 | clean / pooled Lagrangian | −0.064 [−0.095, −0.035] | −0.030 [−0.054, −0.009] |
| CS structured coordinated MATD3 | clean / pooled Lagrangian | −0.022 [−0.097, +0.025] | −0.004 [−0.086, +0.050] |
| LXh lexicographic TD3, historical rule | clean / lexicographic | +0.044 [+0.008, +0.084] | +0.121 [+0.078, +0.174] |
| LX lexicographic TD3 | clean / lexicographic | +0.038 [+0.003, +0.077] | +0.118 [+0.076, +0.170] |
| MA lexicographic MATD3 | clean / lexicographic | +0.043 [−0.002, +0.091] | +0.083 [+0.035, +0.134] |
| MAn lexicographic MATD3 | mixture / lexicographic | +0.047 [+0.007, +0.093] | +0.075 [+0.033, +0.122] |
| **LXn (Arm A)** | mixture / lexicographic | **+0.079 [+0.041, +0.125]** | **+0.119 [+0.076, +0.172]** |
| **SAC (Arm B)** | mixture / lexicographic | **+0.023 [−0.004, +0.053]** | **+0.065 [+0.033, +0.105]** |
| **MASAC (Arm C)** | mixture / lexicographic | **+0.021 [−0.014, +0.063]** | **+0.047 [+0.007, +0.092]** |

- MASAC − MAn (medium): −0.026 [−0.051, −0.006], seed t [−0.050, −0.002], called lower.
- MASAC is called above A1 and C1 in most views. Those arms differ in objective and training noise, so these
  comparisons do not isolate architecture.
- The medium-noise-trained historical TD3/MATD3 runs are excluded (incompatible stored schema, spec §5).

![Trade-off, medium](../results/studies/sac_full_scale/report/fig_tradeoff_pls_report_medium.png)

## 4. Patient-level outcomes (medium noise, validation 100–199)

| metric | rule D | LXn | SAC | MASAC | MAn |
|---|---|---|---|---|---|
| tumour control | 0.174 | 0.120 | 0.047 | 0.070 | 0.129 |
| mean DSN (days) | 6.83 | 3.93 | 3.54 | 4.11 | 4.82 |
| share DSN > 10 days | 0.248 | 0.106 | 0.101 | 0.104 | 0.145 |
| mean excess over budget (days) | 3.03 | 0.34 | 0.35 | 0.36 | 0.55 |
| prolonged severe neutropenia | 0.078 | 0.084 | 0.063 | 0.089 | 0.092 |
| nadir < 0.2 × 10⁹/L | 0.270 | 0.301 | 0.238 | 0.306 | 0.332 |
| visits with true ANC ≥ 1.5 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| cumulative dose (mg/m²) | 549 | 449 | 406 | 421 | 453 |
| dose, sensitive / tolerant patients | 473 / 640 | 330 / 602 | 325 / 507 | 314 / 548 | 308 / 626 |
| tumour control, sensitive / tolerant | 0.136 / 0.218 | 0.042 / 0.218 | 0.004 / 0.098 | 0.000 / 0.151 | 0.009 / 0.272 |
| mean dose change between doses | 2.3 | 19.5 | 23.2 | 25.4 | 23.4 |
| voluntary holds (share of visits) | 0.000 | 0.025 | 0.025 | 0.134 | 0.203 |
| mandatory holds (per episode) | 0.005 | 0.006 | 0.006 | 0.010 | 0.008 |
| premature discontinuation | 0.000 | 0.009 | 0.001 | 0.010 | 0.011 |

Called patient-level contrasts (both intervals; `patient_metric_contrasts.csv`):

- **Budget violations.** All three lexicographic noise-trained arms violate the patient budget less often than the
  rule (−0.14 to −0.15) and in sensitive patients (−0.27 to −0.28). MASAC also violates less than MAn (−0.041). There
  is no difference among LXn, SAC and MASAC.
- **Prolonged neutropenia and extreme nadirs.** No called difference between any SAC arm and LXn or the rule.
- **Voluntary holds.** MASAC holds more often than LXn and SAC (+0.109) and less often than MAn (−0.069).
- **Tumour control by sensitivity group.** Both SAC arms reach lower tumour control in sensitive patients than LXn
  (MASAC −0.042, SAC −0.038). SAC is also lower in tolerant patients (−0.120). MASAC is lower than MAn in tolerant
  patients (−0.121).
- **Dose.** SAC gives less cumulative dose than LXn (−43 mg/m²) and less to tolerant patients (−95 mg/m²).
- **ANC recovery is uninformative.** The visit-level ANC-recovery share is about 1 for every policy, because the
  mandatory hold and 7-day recheck rarely let a visit proceed below 1.5.

![Median sensitive case](../results/studies/sac_full_scale/report/fig_trajectory_sensitive.png)

The trajectory cases (median sensitive and median tolerant pair by fixed-100 DSN, seed 0) are documented, not chosen
for effect: `report/trajectory_cases.csv`, `fig_trajectory_tolerant.png`. In the tolerant case every learner doses
below the rule's flat 80 mg/m² and reaches lower tumour control at zero severe days.

## 5. Multi-agent diagnostics (Arm C)

### Specialists

Medium noise, mean over seeds (`specialist_diagnostics.csv`):

| | MASAC | MAn (lexicographic MATD3, noise-trained) | MA (clean-trained) |
|---|---|---|---|
| mean ceiling (mg/m²) | 64.5 | 56.9 | 51.9 |
| mean fraction | 0.73 | 0.85 | 0.88 |
| toxicity-specialist holds (ceiling < 5) | 0.150 | 0.270 | 0.339 |
| oncology-specialist holds | 0.047 | 0.019 | 0.017 |
| dose at the ceiling (fraction > 0.98, dosed visits) | 0.140 | 0.295 | 0.349 |
| oncology dose > 5 mg/m² below the ceiling | 0.555 | 0.371 | 0.301 |
| executed dose predicted to exceed the budget | 0.260 | 0.371 | 0.431 |
| ceiling: sensitive / tolerant patients | 43.7 / 95.9 | 32.9 / 98.3 | 28.9 / 96.8 |
| rank correlation of patient ceiling with fixed-100 DSN | −0.89 | −0.91 | −0.91 |

Seed 2 (episode-249 checkpoint) is the outlier: ceiling 80, fraction 0.52, toxicity holds 0.03. The other four seeds
have toxicity holds of 0.17–0.19.

**Training statistics** (last 20% of updates, `training_diagnostics.csv`):
- temperatures α_X ≈ 0.092 and α_O ≈ 0.004 at the target entropy −1;
- specialist gradient norms 0.90 (toxicity) and 0.31 (oncology), never vanishing;
- squashing saturation 12% (ceiling) and 11% (fraction), against 44% at the upper ceiling bound for MAn;
- ceiling infeasible 31% of updates, no freedom for the oncology specialist 10% (MAn 20%), fraction at the ceiling
  17% (MAn 37%).
- No seed carries a collapse flag; three MAn seeds are flagged for toxicity-specialist collapse.

### Paired interventions

Primary checkpoints, validation 100–199 (`intervention_contrasts.csv`):

| contrast (learned − replaced) | medium adj | clean adj | medium tumour control | medium DSN | medium violation share |
|---|---|---|---|---|---|
| MASAC − (oncology := ceiling) | −0.007 [−0.027, +0.008] | −0.017 [−0.039, +0.004] | −0.125 (lower) | −2.57 (lower) | −0.197 (lower) |
| MASAC − (toxicity := 100) | **+0.152** [+0.097, +0.211] | **+0.175** [+0.118, +0.238] | −0.125 (lower) | −9.10 (lower) | −0.308 (lower) |

- **The toxicity specialist is useful.** Replacing it with a fixed 100 mg/m² ceiling costs 0.15–0.18 at matched
  toxicity and adds 31 percentage points of patient budget violations.
- **The oncology specialist adds no matched-toxicity value** beyond always giving the permitted ceiling. Neither
  difference is called. Its effect is to move the operating point: 0.125 lower tumour control, 2.6 fewer severe days
  and 20 points fewer budget violations. Always dosing at the ceiling would itself breach the budget more often than
  the rule (+0.053, not called).
- **Same pattern as historical MATD3.** MAn's oncology specialist also added no matched-toxicity value (medium +0.014,
  n.s.; clean +0.011, n.s.). Its toxicity specialist was also useful (+0.100 medium; +0.126 clean).
- **The Stage 1 oncology-specialist signal did not persist.** At 300 episodes it was +0.039 (bootstrap excluded zero,
  seed t did not).

![Specialists](../results/studies/sac_full_scale/report/fig_specialists.png)

## 6. Critics

**Dose-direction probe:** validation 100–149 × 4 ANC models, clean, second administered dose, d0 ± 10/20 mg/m²,
200 states per seed (`probe_summary.csv`, `probe_differences.csv`).

| arm | tumour critic, balanced accuracy | toxicity critic, balanced accuracy |
|---|---|---|
| LXn | 0.425 (seeds 0.33–0.49) | 0.671 (0.64–0.71) |
| SAC | 0.480 (0.35–0.52) | 0.592 (0.52–0.62) |
| MASAC | 0.507 (0.38–0.68) | 0.561 (0.47–0.62) |

A higher dose truly improves the tumour return in about 95% of probed states.

| difference | tumour critic | toxicity critic |
|---|---|---|
| MASAC − LXn | +0.082 [+0.001, +0.161] | −0.109 [−0.179, −0.031] |
| SAC − LXn | +0.055 [−0.011, +0.129] | −0.078 [−0.159, +0.001] |
| MASAC − SAC | +0.027 [−0.083, +0.122] | −0.031 [−0.088, +0.029] |

Intervals are patient-cluster bootstrap 95%.

- **Tumour critic: from below chance to chance.** MASAC's soft tumour critic moves LXn's below-chance accuracy up to
  chance (0.507), which is not dose-direction knowledge.
- **Toxicity critic: worse than LXn's.** MASAC's centralised toxicity critic is less accurate than LXn's.
- **First-visit critic values barely track outcomes.** Their correlation with realised returns is close to zero for
  every arm (`critic_errors.csv`). This is expected at visit 0, where the patient's sensitivity is not yet observable.

## 7. Training, compute and resources

| arm | episodes | transitions | patient-days | critic updates | actor updates | wall (min, mean) | campaign |
|---|---|---|---|---|---|---|---|
| LXn | 3000 | 25,351 | 567,000 | 49,008 | 24,504 | 61.8 | `lexmarl_k10` (reused) |
| SAC | 3000 | 25,017 | 567,000 | 48,342 | 48,342 | 29.0 | this study |
| MASAC | 3000 | 27,147 | 567,000 | 52,600 | 52,600 (both specialists per update) | 36.7 | this study |
| MAn | 3000 | 28,073 | 567,000 | 54,454 | 27,227 | 74.5 | `lexmarl_k10` |

Values are per-run means.

- **Experience differs despite equal episodes.** Simulated patient-days are equal by construction. MASAC's extra
  transitions come from its 7-day hold rechecks.
- **Optimisation budgets differ.** SAC-type actors take twice as many policy steps as the delayed-update TD3 actors.
- **Wall times are not comparable across campaigns.** They depend on how many jobs ran concurrently.

**Resources:**
- **Training:** 10 runs, 4 concurrent jobs, 1.69 h wall, 5.47 CPU-hours; 260,821 transitions and 504,710 critic
  updates.
- **Post-processing and probe:** 1.05 h and 0.30 h, partly overlapping training.
- **Failures:** no failures, no interruptions, no launcher pauses.
- **Thermal and memory:** no thermal warnings in 127 samples. The free-memory level stayed at or above 30%.
- **Swap:** 6.9–9.0 GB against a pre-launch baseline of about 8.1 GB. The peak, about 0.95 GB above baseline, came
  while extra validation jobs ran alongside wave 1.
- **Load:** a transient spike to 47 for about two minutes when eight post-processing and probe processes started at
  once.

![Learning curves](../results/studies/sac_full_scale/report/fig_learning_curves.png)

On the selection set, SAC and MASAC tumour control plateaus near −0.64 from about episode 500. LXn stays higher
throughout (−0.58 to −0.61), at a similar violation share.

## 8. Answers to the ten questions

1. **Did multi-agent SAC beat the tuned baseline?**
   - **Medium noise (primary): not established.** +0.021, both intervals include zero, and the point estimate is
     −0.005 under the hindsight frontier.
   - **Clean observations:** +0.047, called at 95% but not robust to Bonferroni or to either alternative frontier.
   - **Patient-level safety:** MASAC breaches the patient budget less often than the rule (−0.14). It gives 127 mg/m²
     less dose, reaches lower tumour control in sensitive patients (−0.136), and shows no difference in prolonged
     neutropenia or extreme nadirs.
2. **Did it outperform lexicographic TD3?** No. It was called lower (−0.058), robust to Bonferroni and both
   alternative frontiers, in every replication view and in every ANC model.
3. **Did it outperform single-agent SAC?** No.
   - **Medium:** −0.003, with both intervals inside the pre-specified ±0.05 equivalence margin.
   - **Clean:** −0.018, also inside the margin.
4. **Did the screening advantage persist at full scale?** No.
   - **Stage 1:** after 300 episodes and 3 seeds, MASAC was +0.034 above the TD3 reference (S0) on validation 25–99
     under medium noise.
   - **Full scale, same partition and noise:** MASAC is −0.068 below LXn, called lower. That partition is not
     independent, but it is the same partition the screen used.
   - **Single-agent SAC:** it went from +0.004 to −0.054.
   - **Learning curves:** LXn improved with training more than either SAC arm did.
5. **Did both specialists remain useful?**
   - **Toxicity specialist: yes.** Replacing it with a fixed ceiling costs 0.15–0.18 at matched toxicity.
   - **Oncology specialist: not at matched toxicity.** Always dosing at the ceiling is not distinguishable
     (−0.007 medium, −0.017 clean). The oncology specialist mainly lowers dose and keeps patients inside the budget
     (−20 points of violations).
   - **Training health:** both specialists keep nonzero gradients and moderate saturation.
6. **Did stochastic learning reduce the MATD3 withholding problem?** Partly.
   - **Fewer holds than MAn:** toxicity-specialist holds fell from 0.27 to 0.15 of decisions, and patient-level
     voluntary holds fell from 0.203 to 0.134 (called lower).
   - **Better execution:** less dosing at the ceiling, fewer executed doses predicted to exceed the budget, and no
     collapse flags.
   - **Still far above the single-agent arms:** voluntary holds remain at 0.134 against 0.025 for LXn and SAC
     (called higher).
   - **No overall gain from it:** MASAC is still below MAn at matched toxicity (−0.026, called).
7. **Did patient-level dose allocation improve?** No.
   - **Patient specificity is kept:** MASAC's ceiling tracks patient sensitivity (rank correlation −0.89; 44 mg/m² for
     sensitive patients against 96 for tolerant ones).
   - **Dose is lower:** both SAC arms give less dose than LXn and the rule. MASAC gives less than MAn to tolerant
     patients (548 against 626 mg/m²) and reaches lower tumour control in them (−0.121).
   - **Violations unchanged:** budget violations are at LXn's level, not below it.
8. **Did critic dose-effect accuracy improve?** No meaningful improvement.
   - **Tumour critics stay at chance.** Balanced accuracy is 0.48–0.51 for the SAC arms. MASAC's +0.08 over LXn only
     brings LXn's below-chance score up to chance.
   - **Toxicity critics got worse.** They are less accurate than LXn's (MASAC −0.109, called).
9. **Were improvements robust across seeds, ANC models and observation noise?**
   - **Against LXn:** the deficit is robust. All 10 SAC-arm seeds are below every LXn seed, it holds in every ANC model,
     and it holds under clean and medium noise.
   - **Against the rule:** results are not robust. They are positive under Ozawa and Friberg, negative under Hansson,
     and called only on clean observations at 95%.
10. **Which limitations remain before a defensible multi-agent superiority claim?** Section 9.

## 9. Limitations and what a superiority claim would need

- **This experiment provides no multi-agent superiority claim.**
  - The multi-agent architecture did not beat its single-agent counterpart. The specialisation question is therefore
    moot here.
  - Even a positive result would have needed the capacity- and decomposition-matched single-agent control (spec §8):
    one squashed-Gaussian network with two heads, about 142k parameters, the same composition and objectives. That
    control is specified but was not run.
  - One coordination mechanism (ceiling × fraction) was tested. No conclusion about multi-agent RL in general follows.
- **The reporting patients have been reused** by every study since the engineering audit, and validation 25–99 chose
  the shortlist. A confirmatory claim needs a fresh, sealed cohort evaluated once.
- **Checkpoint selection is noisy.**
  - The patient-level rule uses 100 selection episodes. Violation shares fluctuate between 0.08 and 0.28 across
    checkpoints of one run.
  - Feasible checkpoints are rare: 0–3 per run, with fallbacks in 2 of 5 MASAC/SAC seeds. MASAC seed 2's primary
    checkpoint comes from episode 249.
  - The last.pt and historical-rule views agree with the primary results, but a larger selection set would reduce this
    variance.
- **Matched-toxicity comparisons depend on the frontier.**
  - Rule comparisons change sign under the hindsight envelope.
  - The single-agent SAC's operating point (DSN about 3.5 days) lies near the low end of the tuned frontier (κ5,
    DSN 2.5).
- **The critics remain uninformative about dose direction.** None of the tested algorithmic changes — entropy
  regularisation, centralised critics, or specialisation — fixed this. The ANC-first and lexmarl studies identified it
  as the binding problem.
- **The simulator is a research model.** The ANC models disagree (the rule contrast changes sign across them).
  Severe-neutropenia days are a proxy, and nothing here is clinical evidence.

## 10. Reproduction and artifacts

```bash
scripts/sac_full_scale.sh gates      # screening gates + study tests (run `pytest` for the full suite)
scripts/sac_full_scale.sh parity     # parity audit
scripts/sac_full_scale.sh verify     # Arm A reuse verification
scripts/sac_full_scale.sh smoke      # 50-episode smoke runs (seed 99)
WORKERS=4 scripts/sac_full_scale.sh train   # resumable; finished runs are skipped
scripts/sac_full_scale.sh post       # selection, evaluation, interventions
scripts/sac_full_scale.sh probe      # critic probe and summary
scripts/sac_full_scale.sh report
scripts/sac_full_scale.sh manifest   # rewrites ARTIFACTS.sha256
```

A single interrupted run resumes from its last 250-episode checkpoint:

```bash
.venv/bin/python -m oncorl.v2rl.contrib.screening train --config configs/screening/stage3/s3.yaml --seed 1 \
    --out results/studies/sac_full_scale/runs/s3_lex_masac_stage3
```

- **Artifacts:** checkpoints, replay buffers, raw episode and visit rows, and probe rows are gitignored.
  `results/studies/sac_full_scale/ARTIFACTS.sha256` lists their SHA-256 hashes.
- **Registration:** `configs/studies/sac_full_scale.yaml` validates against the study schema.
- **Directory layout:** `results/studies/sac_full_scale/README.md`.
