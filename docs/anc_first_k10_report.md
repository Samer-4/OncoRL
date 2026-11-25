# ANC-first formulations at κ = 10: research report

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness. Every comparison is exploratory: five
> formulations were compared on validation patients that earlier studies also used (audit F7).

- Study `anc_first_k10`, run 2026-11-24 on branch `research/anc-first`.
- Started from `58022d8`. The specification was committed first (`1d204c8`) and the implementation before training
  (`9c9559b`).
- Pre-registered specification: [`anc_first_k10_specification.md`](anc_first_k10_specification.md).
- Tables, figures and provenance: `results/studies/anc_first_k10/`; report tables are in `report/`.
- Definitions:
  - **TC**: tumour control.
  - **DSN**: days of severe neutropenia (true ANC < 0.5 ×10⁹/L).
  - **adj**: matched-toxicity tumour control. It is TC minus the TC of the tuned titration-rule frontier at the same
    mean DSN.
  - **Both intervals**: a difference is *called* only if the hierarchical bootstrap and the seed-level t intervals
    (95%) both exclude zero (errata E2).

## Executive summary

**Lexicographic TD3 (LX) performed best.** It enforces patient-specific feasibility first: the predicted final patient
DSN must stay at or below 10 days. Only then does it maximise tumour control.

**It reached TC about equal to the rule's at much lower toxicity.** On the primary view (validation patients 100–199,
clean observations, best.pt) it reached TC 0.168 at a mean DSN of 4.1 days. The tuned titration rule reaches TC 0.177
at 6.9 days.
- adj − rule: **+0.121**, called higher with both intervals [+0.078, +0.171] / [+0.094, +0.148]. It also survives a
  Bonferroni correction over the four primary contrasts.
- adj − original TD3: **+0.163**, called higher.

**The advantage survives the robustness checks on clean observations, not under noise.**
- It replicates on the confirmation patients (+0.100), at last.pt (+0.107) and under medium noise on the reporting
  patients (+0.044).
- It survives a post-hoc, deliberately rule-favouring frontier: the hindsight upper envelope of all 24 titration rules
  on the same patients (+0.081 [+0.052, +0.112]).
- With medium observation noise on the confirmation patients it shrinks to +0.012, which is inconclusive.

**Patient-constrained TD3 (PC)** has separate tumour and violation critics and one multiplier on the patient-level
violation.
- It beat original TD3 in every view (+0.09 to +0.13).
- It beat the rule only on the clean reporting patients (+0.070 at best.pt, +0.094 at last.pt). It does not survive
  the Bonferroni correction.

**The other arms did not beat the rule.**
- The **predictive shield (SH)** did not beat the rule. Its primary checkpoints were barely trained (see the
  selection finding below). The trained shield is calibrated on clean observations, but under noisy observations it
  withholds treatment at 55% of decisions.
- The **post-hoc dose-stability limit (SD)** sets Δ_up = 0, chosen on training patients, so the dose can never rise.
  - It cut dose fluctuation by 63% and moved original TD3 onto the rule frontier: adj − rule +0.000, adj − TD3 +0.043.
  - The TD3 contrast is called in 4 of 6 views but not in the primary view.
  - It did so by under-treating tolerant patients, so it did not exceed the rule.
- The **separate-critic ablation (SC)** keeps the population constraint. It did not differ from original TD3 (−0.010)
  and was below the rule (−0.052).

**The gains came from patient-level toxicity allocation, not from steadier dosing or better critics.**
- LX cut the share of patient-episodes with DSN > 10 to 9% (rule 23%, TD3 34%).
- It cut sensitive patients' DSN to 7.4 days (rule 13.0, TD3 17.4), while tolerant patients kept about rule-level dose.
- PC − SC isolates the patient-level constraint: +0.122, called in all six views.
- Dose fluctuations did not fall for LX, PC or SH (16–17 mg/m² against 18.9 for TD3).
- Separate critics did not learn dose effects better: tumour-critic balanced direction accuracy was 0.45–0.49,
  which is chance.

**Costs.**
- Sensitive patients got lower tumour control under LX (0.087 against 0.140 for the rule).
- Prolonged severe neutropenia and nadirs below 0.2 were *not* lower than under the rule; they were slightly higher.
- Patients whose budget is spent are no longer treated (the defined fallback).

**Verdict on the pre-registered hypothesis.** By its own criteria (H5) the ANC-first hypothesis is *strongly
supported*, through LX. That conclusion has three important qualifications:
- it is exploratory and on reused validation patients;
- the effect weakens under observation noise;
- it is confounded with operating at a lower toxicity level, because no population-constrained TD3 was trained at
  κ ≈ 4.

**Selection finding.** The historical checkpoint-selection rule (best TC among checkpoints with *mean* DSN ≤ 10)
conflicts with patient-level objectives. It picked the episode-249 checkpoint for all five shield seeds, one PC seed
and one LX seed.

**Foundation for later work.** The strict pre-registered rule (H6) names no foundation, because every patient-level
arm has at least one flagged seed. As a judgment, LX is the strongest candidate for SAC or multi-agent follow-up,
after two fixes: a patient-level checkpoint-selection rule and noise robustness.

## 1. What was run

| arm | label | formulation (spec §4) | training | reused or new |
|---|---|---|---|---|
| tuned titration κ10 rule | D | start 80 mg/m², −20 after a severe draw, no re-escalation | — | reused evaluation rows |
| original TD3 | A1 | pooled Lagrangian, E[DSN] ≤ 10 | 5 seeds | reused |
| structured TD3 | A2 | structured dose-effect critic | 5 seeds | reused |
| coordinated MATD3 | C1 | sequential two-actor | 5 seeds | reused |
| lexicographic TD3 | LX | gate: P̂(o) + max Q_C ≤ 10 days, then maximise Q_T | 5 seeds | new |
| patient-constrained TD3 | PC | Q_T − ν·Q_V, E[(DSN − 10)⁺] ≤ 0.5 day | 5 seeds | new |
| separate-critic TD3 | SC | Q_T − λ·Q_C, pooled E[DSN] ≤ 10 (ablation) | 5 seeds | new |
| shielded TD3 | SH | tumour-only TD3 inside a monotone Poisson-ensemble shield | 5 seeds | new |
| rate-limited TD3 | SD | A1 checkpoints, dose ≤ last dose + Δ_up | none | new evaluation |

**Training.**
- All new arms use TD3 with the historical hyper-parameters, the 27-feature base observation, 3000 episodes, seeds
  0–4 and the historical selection rule.
- Transitions per run: 24,644–27,118 (A1: 24,623–25,973).
- P̂ and the shield are fitted on each arm's own replay, so they add no simulation.
- Wall time: 32–44 min per run, 6–8 concurrent processes on an 8-core M1.

**Arm D.** Δ_up was selected before any evaluation on validation patients. The candidates were {0, 5, 10, 20, 40, ∞};
selection used train patients 0–99 × 4 ANC models with clean observations.
- adj on those patients fell steadily as Δ grew: +0.002 (Δ = 0) down to −0.036 (unmodified). Δ = 0 was best or
  tied-best in every seed.
- So arm D forbids any dose increase.

**Evaluation.**
- Validation patients 100–199 (primary) and 25–99, clean and medium noise, best.pt, plus last.pt on 100–199.
- This is 11,000 episodes per arm, through the contrib adapter.
- The adapter reproduces the stored original-TD3 rows exactly (test gate).
- Comparator rows were reused unchanged. Re-running the four tuned rules in the post-hoc grid reproduced their
  1,400 stored rows each with maximum difference 0.

**Extra evaluation-only simulation.**
- 13,600 episodes for arm D's selection.
- 33,600 episodes for the post-hoc frontier grid.
- 7,000 probe states × 5 continuations.

## 2. Primary results (validation 100–199, clean, best.pt)

| arm | TC | DSN | adj [bootstrap 95%] | share DSN > 10 | prolonged severe | mean \|Δdose\| (mg/m²) | cumulative dose |
|---|---|---|---|---|---|---|---|
| D rule κ10 | 0.177 | 6.94 | 0 | 0.230 | 0.078 | 2.0 | 555 |
| A1 TD3 | 0.215 | 9.43 | −0.042 [−0.084, −0.005] | 0.342 | 0.110 | 18.9 | 543 |
| A2 structured TD3 | 0.300 | 9.97 | +0.024 [−0.005, +0.059] | 0.415 | 0.142 | 11.5 | 572 |
| C1 coordinated MATD3 | 0.225 | 8.92 | −0.016 [−0.063, +0.022] | 0.344 | 0.112 | 16.6 | 561 |
| **LX lexicographic** | 0.168 | **4.13** | **+0.121 [+0.078, +0.171]** | **0.092** | 0.105 | 17.0 | 501 |
| PC patient-constrained | 0.187 | 5.64 | +0.070 [+0.025, +0.115] | 0.234 | 0.114 | 16.6 | 514 |
| SC separate critics | 0.203 | 9.35 | −0.052 [−0.093, −0.015] | 0.346 | 0.117 | 20.0 | 545 |
| SH shield | 0.145 | 6.87 | −0.029 [−0.064, +0.014] | 0.324 | 0.049 | 15.9 | 544 |
| SD rate limit (Δ = 0) | 0.106 | 5.40 | +0.000 [−0.055, +0.051] | 0.170 | 0.092 | 7.1 | 416 |

All arms lie inside the frontier's DSN support (2.6–15.3 days). Figure: `report/fig_tradeoff_report_clean.png`.

**Contrasts on adj.** Source: `report/contrasts.csv`.

| contrast | point | bootstrap 95% | seed-level t 95% | call |
|---|---|---|---|---|
| LX − D | +0.121 | [+0.078, +0.171] | [+0.094, +0.148] | **higher** |
| PC − D | +0.070 | [+0.025, +0.115] | [+0.021, +0.119] | **higher** |
| SH − D | −0.029 | [−0.064, +0.014] | [−0.062, +0.013] | inconclusive |
| SD − D | +0.000 | [−0.055, +0.051] | [−0.068, +0.068] | inconclusive |
| SC − D | −0.052 | [−0.093, −0.015] | [−0.093, −0.011] | lower |
| LX − A1 | +0.163 | [+0.107, +0.232] | [+0.117, +0.210] | **higher** |
| PC − A1 | +0.112 | [+0.058, +0.173] | [+0.056, +0.169] | **higher** |
| SH − A1 | +0.013 | [−0.030, +0.073] | [−0.032, +0.068] | inconclusive |
| SD − A1 (paired) | +0.043 | [+0.009, +0.083] | [−0.005, +0.091] | inconclusive |
| SC − A1 | −0.010 | [−0.053, +0.033] | [−0.061, +0.042] | inconclusive |
| PC − SC | +0.122 | [+0.070, +0.183] | [+0.069, +0.176] | **higher** |
| LX − PC | +0.051 | [+0.014, +0.097] | [+0.002, +0.100] | **higher** |
| LX − A2 / LX − C1 | +0.097 / +0.137 | | | higher / higher |

**Bonferroni** (seed-level t at 98.75%, four primary contrasts):
- LX − D [+0.078, +0.163] still excludes zero.
- PC − D [−0.006, +0.146] does not.
- SH − D and SD − D do not.

**Selection finding.** The historical selection rule (best TC with *mean* DSN ≤ 10) picked an early checkpoint:
- the episode-249 checkpoint for all five SH seeds, LX seed 2 and PC seed 0;
- episode 499 for SC seed 2.

That checkpoint is the least constrained one. For SH it is the shield fitted on warm-up data only. The pre-registered
last.pt view therefore shows the trained formulations.

## 3. Robustness

**adj − rule and adj − original TD3 in every pre-registered view:**

| contrast | report clean best | report clean last | report medium best | report medium last | confirm clean best | confirm medium best |
|---|---|---|---|---|---|---|
| LX − D | **+0.121** | **+0.107** | **+0.044** | **+0.033** | **+0.100** | +0.012 |
| PC − D | **+0.070** | **+0.094** | +0.015 | +0.029 | +0.033 | −0.019 |
| SH − D | −0.029 | +0.040 | *−0.087* | −0.044 | *−0.073* | *−0.130* |
| SD − D | +0.000 | −0.001 | −0.026 | −0.018 | −0.047 | *−0.076* |
| LX − A1 | **+0.163** | **+0.138** | **+0.117** | **+0.096** | **+0.191** | **+0.125** |
| PC − A1 | **+0.112** | **+0.125** | **+0.089** | **+0.092** | **+0.124** | **+0.094** |
| SD − A1 | +0.043 | +0.029 | **+0.048** | **+0.045** | **+0.044** | **+0.037** |
| SC − A1 | −0.010 | −0.015 | −0.003 | −0.012 | −0.015 | −0.002 |
| PC − SC | **+0.122** | **+0.140** | **+0.092** | **+0.103** | **+0.139** | **+0.097** |

Bold means called higher; italic means called lower; everything else is inconclusive. For comparison, A2 − D is
"equivalent within ±0.05" in five views.

**Post-hoc frontier sensitivity.** This analysis was decided after seeing that LX and PC lie between the κ5 and κ10
rule points, where the frontier is steep and concave. A straight line there could understate what a titration rule
can reach at the same DSN. Two alternative frontiers were used; the source is `report/posthoc_frontier_*.csv`.
- **Dense, tuned out of sample:** the rules selected on training patients for κ = 4, 5, 6, 7, 8, 9, 10, 15 and 20,
  read from the saved tuning table with no new tuning.
- **Hindsight:** the upper concave envelope of all 24 titration-grid rules evaluated on the *same* evaluation
  patients. This favours the rules.

| adj (clean) | pre-registered | dense (tuned on training patients) | hindsight envelope |
|---|---|---|---|
| LX, report, best | +0.121 | +0.087 [+0.057, +0.125] | **+0.081 [+0.052, +0.112]** |
| PC, report, best | +0.070 | +0.067 [+0.017, +0.099] | +0.042 [+0.007, +0.074] |
| LX, confirm, best | +0.100 | +0.076 | +0.051 (called) |
| LX, report medium, best | +0.044 | +0.027 (inconclusive) | +0.026 (inconclusive) |

About a third of LX's primary advantage came from interpolating the frontier. The rest holds against every frontier on
clean observations, not under medium noise.

## 4. Patient-level toxicity and allocation

**Patient-level contrasts with both intervals** (`report/patient_metric_contrasts.csv`; validation 100–199, clean,
best.pt):

| metric | LX − D | LX − A1 | PC − D | PC − SC | SD − A1 | SH − A1 |
|---|---|---|---|---|---|---|
| share DSN > 10 | **−0.138** | **−0.251** | +0.004 | −0.112 (n.d.) | **−0.173** | −0.019 |
| mean excess (DSN − 10)⁺, days | **−2.89** | **−4.46** | **−1.84** | **−3.31** | **−2.82** | **−2.81** |
| DSN, sensitive patients | **−5.60** | **−10.0** | −2.79 (n.d.) | **−7.04** | **−7.38** | **−4.96** |
| prolonged severe neutropenia | *+0.027* | −0.004 | *+0.036* | −0.004 | **−0.018** | **−0.060** |
| nadir < 0.2 | *+0.054* | −0.015 | *+0.084* | +0.002 | **−0.045** | −0.050 |
| cumulative dose, sensitive | −108 | −101 | −79 | −79 | −114 | −60 |
| cumulative dose, tolerant | +17 (n.d.) | +31 (n.d.) | +11 (n.d.) | +26 (n.d.) | −139 | +68 (n.d.) |
| TC, sensitive | *−0.053* | *−0.100* | −0.014 | −0.048 | *−0.102* | *−0.129* |
| TC, tolerant | +0.049 (n.d.) | +0.015 | +0.043 | +0.020 | *−0.117* | −0.004 |
| mean \|Δdose\| | *+15.0* | −1.9 (n.d.) | *+14.5* | −3.4 (n.d.) | **−11.8** | −3.0 (n.d.) |

Bold means called lower (better for toxicity); italic means called higher, or lower for TC; n.d. means not called.

**Sensitivity groups** are policy-independent, defined by DSN under fixed 100 mg/m² on the same patient × ANC model
(`report/fig_allocation_report_clean.png`). Under LX:
- **Sensitive patients (≥ 15 days; 53%)** received 376 mg/m² for 7.4 days of severe neutropenia. The rule gives 484
  mg/m² for 13.0 days and TD3 477 for 17.4.
- **Tolerant patients (0 days; 37%)** received 657 mg/m² (rule 640, TD3 626) for TC 0.266 (rule 0.218).
- **What patient-level feasibility achieved:** it stopped spending toxicity on sensitive patients.
- **What it cost:** TC in sensitive patients (0.087 against 0.140).
- **What it did not achieve:** tolerant patients still did not receive the 800 mg/m² they tolerate.

**Severity was not improved.** Prolonged severe neutropenia (10.5% against the rule's 7.8%) and nadirs below 0.2 (32%
against 27%) were *higher* than under the rule for LX and PC, and unchanged against TD3. The patient-level budget is
on DSN, so it reduced the *number* of severe days, not the depth or duration of each severe episode.

**Withholding.**
- Requested holds stayed rare for LX and PC (1–2% of decisions).
- Patients whose estimated budget is exhausted stop receiving treatment. In LX's worst-toxicity episode, treatment
  stops after two doses: 18 days DSN, TC −0.01, against 40.8 days DSN and TC 0.24 under the rule
  (`report/fig_trajectories_failures_LX.png`).

## 5. Dose fluctuation

- **Rate limit (SD).** Only SD reduced the cut-then-raise pattern: mean |Δdose| 7.1 against 18.9 mg/m² for TD3 (−63%).
  - It reduced DSN, prolonged neutropenia and nadirs.
  - It also cut tolerant patients' dose by 139 mg/m² and their TC by 0.117.
  - The net matched-toxicity effect is positive in every view (+0.03 to +0.05) but not called in the primary view.
- **Same limit on other architectures.** Applied to structured TD3 and coordinated MATD3 (secondary diagnostic, not
  formally tested), it raised adj in both: +0.016 and +0.024 clean, +0.019 and +0.027 under medium noise
  (`report/rate_limit_across_architectures.csv`). So stabilisation helps independently of architecture, by a small
  amount.
- **LX, PC and SH** did not reduce fluctuation (15.9–17.0 mg/m²). The shield did not reduce reactive dosing: its share
  of rises of 25 mg/m² or more was 0.138, against 0.105 for TD3.
- **Conclusion.** The cut-then-raise pattern is not what limited the learned policies. The patient-level arms improved
  matched-toxicity TC while fluctuating as much as TD3.

## 6. Critic dose-direction accuracy

**Method.** Spec §7, following audit F1 (`results/studies/anc_first_k10/probe/`).
- States: the second administered dose of each arm's deterministic policy on validation patients 100–149 × 4 ANC
  models × 5 seeds.
- Each state was re-run at d0 ± 10 and ± 20 mg/m² with the same policy continuing, which gives about 2,000 pairs per
  arm.
- A pair is "material" when |Δ realised| ≥ 0.005 (tumour or objective) or ≥ 0.25 day (toxicity).

| arm | critic, scored against | n | raw accuracy | **balanced accuracy** | realised "higher is better" | critic says "higher" | seed range (balanced) |
|---|---|---|---|---|---|---|---|
| A1 original TD3 | combined Q, own objective | 1801 | 0.530 | **0.514** | 0.847 | 0.533 | 0.46–0.61 |
| A2 structured TD3 | combined Q, own objective | 1697 | 0.653 | **0.553** | 0.687 | 0.788 | 0.50–0.62 |
| C1 coordinated MATD3 | combined Q, own objective | 1802 | 0.497 | **0.482** | 0.814 | 0.512 | 0.42–0.52 |
| LX | tumour Q_T, tumour return | 1839 | 0.539 | **0.477** | 0.970 | 0.545 | 0.32–0.60 |
| LX | toxicity Q_C, cost | 839 | 0.689 | **0.548** | 0.750 | 0.806 | 0.51–0.55 |
| PC | tumour Q_T, tumour return | 1788 | 0.605 | **0.488** | 0.944 | 0.621 | 0.42–0.72 |
| PC | violation Q_V, violation | 555 | 0.632 | **0.569** | 0.690 | 0.694 | 0.46–0.72 |
| SC | tumour Q_T, tumour return | 1807 | 0.517 | **0.446** | 0.964 | 0.526 | 0.35–0.64 |
| SC | toxicity Q_C, cost | 1079 | 0.632 | **0.598** | 0.754 | 0.616 | 0.55–0.64 |
| SH | tumour Q_T, tumour return | 1773 | 0.671 | **0.483** | 0.929 | 0.704 | 0.36–0.70 |

Balanced-accuracy differences against A1, with a patient-cluster bootstrap 95% interval (`probe/probe_differences.csv`):

| tumour critic of | − A1 combined critic vs its own objective | − A1 combined critic vs tumour return |
|---|---|---|
| SC | −0.068 [−0.141, +0.014] | −0.129 [−0.208, −0.042] |
| PC | −0.026 [−0.081, +0.030] | −0.086 [−0.175, −0.009] |
| LX | −0.037 [−0.123, +0.062] | −0.097 [−0.186, +0.004] |
| SH | −0.031 [−0.085, +0.027] | −0.092 [−0.170, −0.013] |

- Not one difference is positive.
- Against tumour return (the same target), SC, PC and SH are significantly *worse* than A1's combined critic.
- The probe ran 34,940 continuations from 7,000 states.

- **Separate critics did not improve tumour dose-effect learning.**
  - Every separate tumour critic is at or below chance in balanced accuracy, and below A1's combined critic.
  - Higher doses raise the realised tumour return in 93–97% of pairs, yet the tumour critics say "higher" only 53–70% of
    the time. The undervaluation of higher doses found in the earlier diagnostics persists.
  - Raw accuracy above 0.5 comes from the base rate (most pairs favour the higher dose), not from discrimination.
- **The toxicity and violation critics are modestly above chance** (0.55–0.60), so the toxicity signal is somewhat
  learnable.
- **A1 reproduces the audit's chance-level critic** (0.51 balanced here; audit F1: 48–50% raw).
- **The patient-level arms' gains therefore did not come from better critics.** They came from how the toxicity
  objective is structured:
  - LX: a per-patient feasibility gate on predicted final DSN;
  - PC: a hinge violation with a global multiplier.

  Both act mainly by cutting dose in patients who are accumulating toxicity.

## 7. Training health, flags and the shield

**Training health** (`report/training_diagnostics.csv`, `report/fig_training.png`).
- No zero-dose collapse, maximum-dose collapse, actor saturation (late |u| > 0.98 share ≤ 0.20), exactly-zero actor
  gradients (0% of late updates), non-finite values or multiplier divergence in any of the 20 runs.
- **PC's multiplier did not converge.** ν was still rising at episode 3000 in four seeds (0.77–1.24). One seed went
  through an early maximum-dose phase (training DSN about 22) and settled at 2.18. Training violation stayed at about
  1.0–1.2 days, above ε = 0.5 day, for the exploring policy.
- **SC's λ** stayed near 0, because training DSN sat at κ, as with the historical λ.
- **LX's gate** classed 83–88% of training states as feasible. At evaluation its predicted final DSN at the first
  visit averaged 5.97 days against 4.13 realised (conservative). The patient-level correlation at the first visit was
  0.08, which is expected because nothing is yet observed about the patient.

**Flags.** Every flagged seed is reported; none was excluded.
- **Critic overestimation:** LX seed 2, PC seed 0, SH seeds 0 and 4 (first-visit Q_T exceeds the realised tumour
  return by more than 0.1). Except SH seed 4, all are episode-249 checkpoints.
- **Excessive shield intervention:** SH seed 1 (shield holds at 25.2% of decisions).

**The shield** (`report/shield_by_view.csv`, `report/fig_shield_calibration.png`):

| | shield holds | false-safe | upper bound covers realised | largest decile error (days) | P̂ bias (days) | TC |
|---|---|---|---|---|---|---|
| best.pt (episode 249), clean | 19.9% | 17.0% | 75% | 1.14 (fails ±1) | +0.18 | 0.145 |
| last.pt, clean | 2.9% | 5.3% | 86% | 0.27 (passes) | +0.21 | 0.073 |
| last.pt, medium noise | **54.8%** | 6.7% | 88% | 0.18 | +0.53 | −0.078 |

The trained shield is calibrated on clean observations, but under noisy measurements it fails by withholding:
- 7.5 requested holds per episode, cumulative dose 302 mg/m² and TC −0.078.
- The trigger is noisy low ANC readings, which inflate the estimated spent budget and the predicted risk.

This failure was not visible in training (clean observations).

## 8. Pre-registered hypotheses

| hypothesis | result |
|---|---|
| H1 stability (SD) | **Not supported** in the primary view. Fluctuation fell 63% (criterion met), but SD − A1 = +0.043 is inconclusive (bootstrap excludes 0, t does not). The same direction was called in 4 of 6 views. |
| H2 separate critics (SC) | **Refuted.** SC's tumour critic has a lower balanced direction accuracy than A1's combined critic: 0.446 vs 0.514, difference −0.068 [−0.141, +0.014]. Against the same tumour-return target the difference is −0.129 [−0.208, −0.042]. adj(SC) − adj(A1) = −0.010 is not called. |
| H3 patient-level constraint | **Supported for LX:** violation share 0.092, below SC 0.346 and A1 0.342; sensitive DSN lower; adj not lower. **Partly supported for PC:** points lower; sensitive DSN called lower than SC; violation share against SC not called. **Not supported for SH** at best.pt (0.324). |
| H4 shield | **Not supported** at best.pt (fluctuation not lower, calibration fails, false-safe 17%). At last.pt calibration passes and false-safe is 5%, but fluctuation is not lower and the shield collapses under noise. |
| H5 ANC-first | **Strongly supported by its pre-registered criteria, through LX.** (a) adj − A1 called positive; (b) violation share 0.092 ≤ 0.342; (c) positive on the confirmation set and under medium noise; plus adj − D called positive. Qualified by §3 (noise), §4 (severity, sensitive-patient TC) and §9 (operating-point confound). |
| H6 foundation | **No arm qualifies under the strict rule.** LX and PC each have one seed flagged for critic overestimation, an episode-249 checkpoint. See "Recommendation". |

## 9. Which original failure mechanisms were resolved

**Resolved or reduced.**
- **The population-average constraint spent toxicity on sensitive patients.** Patient-level feasibility (LX, and PC
  relative to SC) cut sensitive-patient DSN by 7–10 days at similar tolerant dose. This is the clearest mechanistic
  result: PC − SC +0.122 is called in all views.
- **Dose fluctuation.** Removed by the post-hoc limit (SD), which is architecture-independent but small and costly for
  tolerant patients.
- **Gradient starvation.** The shield's fraction-of-ceiling parametrisation avoided min-clamp plateaus. A pre-launch
  check found exact tanh saturation (100% of late updates), which the pre-activation bound fixed.

**Unresolved.**
- **Critic dose effects:** every tumour critic is still at chance and still undervalues higher doses (§6).
- **Tolerant patients remain under-dosed:** 657 mg/m² against 800 tolerated.
- **Severity of each severe episode:** prolonged neutropenia and nadir depth were not improved by DSN budgets.
- **Robustness to observation noise:** gains shrink under medium noise, and the shield collapses.
- **Checkpoint selection** is misaligned with patient-level objectives.
- **Attribution: the operating-point confound.**
  - The patient-level arms run at 4–6 days mean DSN; every TD3 ever trained here ran at κ = 10.
  - The frontier is steepest at low DSN, so part of the gain may come from the operating point rather than from the
    prioritisation.
  - The allocation pattern (sensitive patients cut while tolerant patients keep rule-level doses) argues against a pure
    operating-point effect.
  - A population-constrained TD3 at κ ≈ 4 is the missing control.

## 10. Recommendation

**LX is the strongest candidate foundation** for SAC or multi-agent follow-up. This is a judgment, because the strict H6
rule selects nothing. LX had the best adj in every view, is robust to the frontier choice on clean observations,
survives Bonferroni and has the lowest patient-level violation share.

**Before building on it:**
1. Train population-constrained TD3 at a κ matched to LX's DSN (the operating-point control).
2. Use a patient-level checkpoint-selection rule, decided before running.
3. Test robustness to observation noise in training.
4. Add a severity term (longest run or nadir) if prolonged neutropenia matters.

**Not recommended as foundations:**
- **PC:** its multiplier did not converge and it is weaker than LX.
- **SH:** it collapses under noise.
- **SD:** a useful post-hoc stabiliser, not a policy class.

## 11. Limitations

- **Exploratory study.** Five formulations, validation patients reused across studies, no independent test cohort (by
  design).
- **Single setting.** κ = 10 operating region only, one patient budget (B = 10 days), one ε, one shield
  configuration.
- **Post-hoc analyses.** The frontier sensitivity analysis is post hoc. The primary analysis is unchanged.
- **Severity outcome.** DSN-based patient-level budgets do not limit prolonged neutropenia.
- **Comparator compute.** Structured TD3 (A2) used extra counterfactual simulation. All new arms match TD3's training
  experience.
- **Simulation only.** No clinical validity.

## 12. Reproduction

```bash
scripts/anc_first_k10.sh train       # 20 runs (resumable)
scripts/anc_first_k10.sh dselect     # arm D: delta_up on train patients 0-99
scripts/anc_first_k10.sh evaluate    # LX, PC, SC, SH, SD (+ SD on A2 and C1, reporting set)
.venv/bin/python -m oncorl.v2rl.contrib.anc_first rules-grid --out results/studies/anc_first_k10/rules_grid
scripts/anc_first_k10.sh probe
scripts/anc_first_k10.sh report      # then: python -m oncorl.v2rl.contrib.anc_first posthoc --out .../report
scripts/anc_first_k10.sh manifest    # SHA-256 of the ignored artifacts
.venv/bin/python -m pytest tests/test_anc_first.py
.venv/bin/python -m oncorl.v2rl.studies --plugin oncorl.v2rl.contrib.anc_first validate configs/studies/anc_first_k10.yaml
```

- **Commands actually run.** The evaluation parts were run with the same `evaluate` commands as the script, with 2–3
  workers each (`results/studies/anc_first_k10/logs/`).
- **Provenance.** Each run directory holds `run_metadata.json`, `arm_config.yaml` and `train_summary.json`.
- **Determinism.** Every evaluation is deterministic for a checkpoint.

## Verification

| check | result |
|---|---|
| ANC-first tests | 38 passed (`tests/test_anc_first.py`) |
| what they cover | configuration, registry, deterministic construction, action semantics, violation signal, replay integrity, shield monotonicity and feasibility, gradients, the lexicographic gate, checkpoint round trip, bit-identical resume, observation leakage, rate limiter, test and audit cohort refusal, exact reproduction of stored original-TD3 rows, smoke training of every arm, analysis helpers |
| full local suite | **1276 passed** (previous 1238 + 38 new), 0 failed, 9 min 24 s |
| study registry | `configs/studies/anc_first_k10.yaml` is VALID. One expected pending item remains: arm D is derived and has no checkpoints of its own. |
| historical artifacts | `ARTIFACTS.sha256`: 937 listed, 937 matching |
| protected paths | frozen learners, config, train, environment, simulator, policies, evaluation, stats, historical scripts, results and configs unchanged since `58022d8`; `main` untouched |
| frozen hashes and baseline manifest | checked by the full suite (`tests/test_frozen_files.py`, `tests/test_v2rl_integrity.py`) |
| ruff | clean on the contrib package and the new tests |

## Deviations from the specification

1. **Shield pre-activation bound** (`preact_bound = 3`; before full training, as §7 allows). In the 400-episode
   pre-launch check (seed 99) the shield actor saturated with an exactly zero gradient. Saturation fell to 5% after the
   fix. A test covers it.
2. **Post-hoc frontier sensitivity** (§3) and the shield-by-checkpoint supplement (§7) were added after the results.
   Both are labelled. No primary analysis changed.
3. **Operational incidents with no effect on results.** All evaluations are deterministic.
   - The critic probe was restarted after I mistakenly killed its workers.
   - The titration-grid evaluation was restarted with more workers.
   - The pipeline script was edited while its training stage ran. Training completed normally (launcher log: "training
     finished").
4. **Arm D configuration parser.** It was registered after training began. Training behaviour is unchanged.
5. **Cosmetic.** Trajectory figures were re-rendered without a meaningless "ceiling = 100" marker on non-shield arms.
   The outcomes are identical (`trajectory_cases.csv`).
6. **Two existing tests in `tests/test_v2rl_studies.py` (Batch 7) were relaxed.** They hard-coded that
   `configs/studies/` holds only the three illustrative files and that `results/studies/` does not exist.
   - They now require the illustrative files to be present, every listed study to parse, and listing and validation
     to leave `results/studies/` byte-for-byte unchanged.
   - The intent is preserved, and real studies can now sit beside the examples, as the study guide intends.
