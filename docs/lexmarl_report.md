# Lexicographic multi-agent dosing at κ = 10: research report

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness. Every comparison is exploratory: the
> validation patients have been reused across studies (audit F7), and nothing here is independent confirmation.

- Study `lexmarl_k10`, run 2026-11-25/26 on branch `research/lexicographic-multiagent` (from `0153a24`).
- Pre-registered specification: [`lexmarl_specification.md`](lexmarl_specification.md), committed first (`6d88ef3`),
  with one pre-launch amendment (A1) committed with the implementation before any full training (`8448616`).
- Tables, figures and provenance: `results/studies/lexmarl_k10/` (report tables in `report/`, decision rules applied
  mechanically in `report/hypotheses.json`).
- Definitions: **TC** tumour control; **DSN** days of severe neutropenia (true ANC < 0.5 ×10⁹/L); **adj** TC minus
  the tuned titration-rule frontier at the same mean DSN; a difference is **called** only if the hierarchical
  bootstrap and the seed-level t 95% intervals both exclude zero (errata E2); **equivalent** if both lie within ±0.05.
- Arms: **K4** original population-constrained TD3 at κ = 4; **LX** lexicographic TD3 (the ANC-first learner,
  retrained bit-identically, patient-level checkpoint selection); **LXh** the historical LX rows; **MA** lexicographic
  MATD3; **SDC** single-agent decomposed control; **LXn**, **MAn** the same trained under observation noise;
  **D** tuned κ10 titration rule; **A1** original TD3.

## Executive summary

**The multi-agent hypothesis is refuted by its pre-registered criteria.** Lexicographic MATD3 had *lower*
matched-toxicity tumour control than single-agent lexicographic TD3: MA − LX = **−0.035** [bootstrap −0.065, −0.010;
seed-t −0.063, −0.008], called lower (clean, validation 100–199). Not one MA seed reached LX's mean. Under noise the
noise-trained MATD3 was also lower than noise-trained LX: MAn − LXn = **−0.032**, called lower and Bonferroni-robust.
MATD3 still beat the tuned rule (+0.083) and original TD3 (+0.125), but the specification says that is not enough.

**Why it failed.** The toxicity specialist learned what it was meant to learn. Its ceilings were strongly patient-specific:
36 mg/m² for sensitive patients and 99.6 for tolerant ones, Spearman −0.94 against the patient's fixed-dose toxicity.
Removing it (ceiling fixed at 100) costs 0.124 adj, and replacing it with the titration rule costs 0.079. The problem is
that it enforces the lexicographic fallback literally:
- In 25% of decisions it set the ceiling to zero, a hold, almost always with the patient's ANC recovered (99.9%) and
  their true spent budget still within 10 days (96%).
- Those holds rest on a pessimistic feasibility estimate. The predicted final DSN was 11.2 days in hold states; the
  realised value was 8.7, and only 17% of those episodes actually exceeded 10.
- LX uses the same estimate, which is biased the same way (11.8 predicted vs 9.7 realised), but its gradient lowers the
  dose rather than stopping. Only 5.6% of its infeasible-gate decisions became holds.

The oncology specialist made real choices: it dosed more than 5 mg/m² below the ceiling in 34% of decisions. But
replacing it with "always dose at the ceiling" did not change matched-toxicity TC (+0.004, not detectable). Its choices
moved the policy along the trade-off, not above it. So the pre-registered requirement that both specialists contribute
useful learned behaviour is not met.

**Attribution.** MA beat the capacity- and information-matched single-agent decomposed control (MA − SDC +0.033,
called), so separate specialist parameters helped relative to one shared network with the same objectives. But SDC
was far below LX (−0.068, called): the ceiling × fraction decomposition itself is what costs, and specialization only
recovers part of it.

**Secondary questions.**
- **LX's earlier advantage was not explained by its lower toxicity.**
  - LXh − K4 = **+0.052**, called; against the dense and hindsight frontiers it is +0.059 and +0.055, both called. K4
    ran at 3.5 days of DSN, against LXh's 4.1.
  - The low-toxicity TD3's own apparent advantage over the rule (+0.069) disappears against the denser frontiers
    (+0.028, +0.026, not detectable): it was interpolation bias.
  - K4 reaches low toxicity by cutting every patient's dose, tolerant ones included (557 vs 657 mg/m²); LX cuts mainly
    sensitive patients.
  - P1 is not Bonferroni-robust.
- **Noise-aware training restored robustness.**
  - LXn − LX under medium noise = **+0.041**, called and Bonferroni-robust. LXn − rule under noise = +0.079, called
    and Bonferroni-robust.
  - It replicated on the confirmation patients (+0.056) and cost nothing on clean observations (+0.001, equivalent
    within ±0.05).
  - Under noise LXn cut the share of patients over budget from 0.202 to 0.106.
- **Critics did not learn dose effects better.** Every tumour critic is still at chance (balanced 0.43–0.52), and none
  differs from LX's. The only improvement is noise-trained LX's toxicity critic: 0.668 against 0.562, +0.106 [+0.030,
  +0.178].
- **Severity and fluctuation did not improve.**
  - MA fluctuated more than LX (+3.7 mg/m², called).
  - Noise training reduced fluctuation under noise (−3.4 mg/m², called).
  - No arm reduced prolonged severe neutropenia or nadirs below 0.2 relative to LX. LX and MA remain worse than the
    rule on both (called); for LXn the excess over the rule is smaller and not detectable.

**Foundation (pre-registered rule): noise-trained lexicographic TD3 (LXn), with patient-level checkpoint selection.**
It is single-agent, has no reliability flag, beats the rule in every pre-registered view (clean and noise), and is not
worse than LX on clean observations. The multi-agent arms are not recommended. Separately, MA, MAn and SDC carry
disqualifying "toxicity-specialist collapse" flags on 1, 3 and 1 seeds.

## 1. What was run

| label | arm | trainer | training observations | primary checkpoint | runs |
|---|---|---|---|---|---|
| K4 | original population-constrained TD3, κ = 4 (Control 1) | frozen `oncorl.v2rl.train`, 250-episode chunks | clean | historical rule (mean DSN ≤ 4) | 5 new |
| LX | lexicographic TD3, ANC-first learner unchanged (Control 2) | `lexmarl.train` | clean | patient-level rule | 5 new (bit-identical to LXh) |
| MA | lexicographic MATD3 (Arm A) | `lexmarl.train` | clean | patient-level rule | 5 new |
| SDC | single-agent decomposed control (attribution) | `lexmarl.train` | clean | patient-level rule | 5 new |
| LXn | lexicographic TD3 (Arm B) | `lexmarl.train` | uniform mixture of clean/low/medium/high | patient-level rule | 5 new |
| MAn | lexicographic MATD3 (Arm C) | `lexmarl.train` | same mixture | patient-level rule | 5 new |
| D, A1, A2, C1, LXh | tuned κ10 rule, original TD3, structured TD3, coordinated MATD3, historical LX | — | — | as stored | reused rows |

**Lexicographic MATD3** (spec §6).
- *Toxicity specialist X.* Observes shared + toxicity features and sets a ceiling c ∈ (0, 100) mg/m².
  - Its objective tracks the feasibility boundary of the predicted final DSN, D̂(o, c) = P̂(o) + max_i Q_Ci(o, c) ≤ 10
    days.
  - The step is unit-signed: the ceiling rises when predicted feasible and falls when not. It is independent of the
    critic's slope.
  - X owns the twin toxicity critics and P̂.
- *Oncology specialist O.* Observes shared + oncology features and the ceiling, chooses a fraction f ∈ (0, 1), and
  ascends its tumour critic.
- *Composition.* The executed request is d = f·c, followed by the mandatory protocol.
- *Critics.* Centralised, on the executed request only. Separate optimisers, and a pre-activation bound on both actors.
- *What this rules out.* By construction there is no hard-min, no additive clip, no phantom credit and no shared reward
  (spec §6.5).
- *SDC.* The same objectives and critics, with one shared network on the full observation (142,268 actor parameters
  against MA's 141,570).

**Training.**
- 3000 episodes, seeds 0–4, historical TD3 hyper-parameters, the 27-feature base observation, train cohort 0.
- Transitions per run: LX/LXn 24.9–25.7k, K4 25.1–27.3k, MA/MAn/SDC 26.9–28.8k. The multi-agent arms have more
  transitions for the same number of episodes because every hold adds a 7-day recheck visit.

**Selection.** Every 250 episodes on validation 0–24 × 4 ANC models: clean for clean-trained arms, and the balanced
noise mixture for noise-trained arms. All 12 checkpoints per run are kept, and both selection rules are applied.

**Evaluation.**
- Primary checkpoint: validation 100–199 (reporting) and 25–99 (confirmation), clean and medium noise.
- Reporting patients only: last.pt, and the historical-rule checkpoint where it differs.
- 89,000 new evaluation episodes.

**Extra evaluation-only simulation.**
- 32,000 specialist-counterfactual episodes.
- 29,930 probe continuations from 6,000 states.
- 6,000 episodes re-evaluating K4's snapshots on the selection set, plus 200 rule episodes for the selection
  thresholds.

**Reproduction checks.**
- LX's five retrained runs are bit-identical to the historical ANC-first runs: training episodes, selection logs, and
  best.pt and last.pt weights of every network (`selection/lx_reproduction_check.json`).
- Their evaluation rows equal the stored LXh rows wherever the checkpoint is the same: 10,400 rows, maximum difference
  0 (`selection/lx_evaluation_reproduction.json`).
- Re-evaluating K4's snapshots reproduced the frozen trainer's logged selection TC and DSN exactly (60 rows), and the
  historical rule picked the frozen trainer's own best.pt episode in all five seeds.

## 2. Primary results

**Validation 100–199, primary checkpoints** (`report/arms.csv`):

| arm | TC (clean) | DSN | adj [bootstrap 95%] | TC (medium) | DSN | adj [bootstrap 95%] |
|---|---|---|---|---|---|---|
| D rule κ10 | 0.177 | 6.93 | 0 | 0.174 | 6.83 | 0 |
| A1 original TD3 | 0.215 | 9.43 | −0.042 [−0.084, −0.007] | 0.204 | 10.41 | −0.074 [−0.113, −0.042] |
| K4 TD3 κ = 4 (historical rule) | 0.088 | 3.53 | +0.069 [+0.030, +0.119] | 0.072 | 4.43 | +0.008 |
| LX lexicographic TD3 | 0.159 | 3.99 | **+0.118** [+0.074, +0.169] | 0.138 | 5.21 | +0.038 [+0.002, +0.075] |
| SDC decomposed, one network | 0.116 | 4.54 | +0.050 [+0.002, +0.101] | 0.087 | 4.97 | −0.002 [−0.045, +0.042] |
| MA lexicographic MATD3 | 0.162 | 4.82 | +0.083 [+0.034, +0.136] | 0.132 | 4.97 | +0.043 [−0.001, +0.093] |
| LXn LX, noise-trained | 0.140 | 3.56 | **+0.119** [+0.075, +0.173] | 0.120 | 3.93 | **+0.079** [+0.042, +0.123] |
| MAn MATD3, noise-trained | 0.148 | 4.68 | +0.075 [+0.032, +0.123] | 0.129 | 4.82 | +0.047 [+0.006, +0.090] |

Figures: `report/fig_tradeoff_pls_report_clean.png`, `report/fig_tradeoff_pls_report_medium.png`.

**Primary contrasts** (`report/primary_contrasts.csv`, `report/fig_primary_contrasts.png`). Bonferroni = seed-level t
at 1 − 0.05/7.

| id | contrast | view | point | bootstrap 95% | seed-t 95% | call | Bonferroni excludes 0 |
|---|---|---|---|---|---|---|---|
| P1 | LXh − K4 | report, clean, own original selection | +0.052 | [+0.018, +0.090] | [+0.011, +0.094] | **higher** | no |
| P2 | MA − LX | report, clean | **−0.035** | [−0.065, −0.010] | [−0.063, −0.008] | **lower** | no |
| P3 | LXn − LX | report, medium | +0.041 | [+0.022, +0.063] | [+0.025, +0.057] | **higher** | yes |
| P4 | MAn − LXn | report, medium | **−0.032** | [−0.055, −0.011] | [−0.050, −0.013] | **lower** | yes |
| P5 | MA − D | report, clean | +0.083 | [+0.034, +0.136] | [+0.060, +0.106] | **higher** | yes |
| P6 | LXn − D | report, medium | +0.079 | [+0.042, +0.123] | [+0.060, +0.097] | **higher** | yes |
| P7 | MAn − D | report, medium | +0.047 | [+0.006, +0.090] | [+0.037, +0.057] | **higher** | yes |

**Every view** (`report/contrasts.csv`). Bold = called higher, italic = called lower, "eq" = equivalent within ±0.05.

| contrast | report clean | report medium | confirm clean | confirm medium | last clean | last medium | hist. rule clean | hist. rule medium |
|---|---|---|---|---|---|---|---|---|
| MA − LX | *−0.035* | +0.005 eq | *−0.057* | −0.014 eq | −0.028 | +0.008 eq | *−0.048* | −0.010 eq |
| MAn − LXn | *−0.045* | *−0.032* | *−0.072* | *−0.049* | *−0.060* | *−0.036* | *−0.033* | −0.024 |
| MA − SDC | **+0.033** | **+0.045** | +0.026 | +0.027 | **+0.037** | **+0.047** | +0.017 | +0.024 |
| SDC − LX | *−0.068* | *−0.040* | *−0.082* | *−0.041* | *−0.065* | *−0.039* | *−0.065* | *−0.034* |
| LXn − LX | +0.001 eq | **+0.041** | +0.003 eq | **+0.056** | **+0.020** | **+0.047** | −0.014 eq | +0.022 |
| MAn − MA | −0.008 eq | +0.004 eq | −0.012 eq | **+0.021** | −0.012 eq | +0.003 eq | +0.001 eq | +0.008 eq |
| LXh − K4 | **+0.065** | **+0.040** | **+0.061** | +0.034 | **+0.044** | +0.027 | **+0.052** | **+0.036** |
| K4 − D | **+0.056** | +0.004 eq | +0.039 | −0.022 | **+0.064** | +0.007 eq | **+0.069** | +0.008 eq |
| LX − D | **+0.118** | **+0.038** | **+0.099** | +0.008 | **+0.107** | **+0.033** | **+0.121** | **+0.044** |
| LXn − D | **+0.119** | **+0.079** | **+0.103** | **+0.064** | **+0.127** | **+0.081** | **+0.107** | **+0.065** |
| MA − D | **+0.083** | +0.043 | +0.042 | −0.006 | **+0.079** | +0.042 | **+0.073** | +0.033 |

The confirmation-set columns of the historical rule show only K4 and LXh (P1: +0.060 clean, called; +0.038 medium).
New arms' historical-rule checkpoints were evaluated on the reporting set only.

## 3. Q1: was LX's advantage explained by lower toxicity?

**No, by the pre-registered rule H1** (P1 called positive). The supporting evidence is in four parts.

- **Operating points.** K4 reached the intended low-toxicity region: 3.53 days mean DSN against LXh's 4.13 (gap −0.6
  day, under the 1.5-day threshold for stating frontier dependence).
  - Training λ settled at 0.26–0.68.
  - Its tumour control was much lower: 0.088 against 0.168.
- **Frontier robustness.** The pre-specified dense and hindsight frontiers (`report/frontier_sensitivity.csv`) give
  the following.

  | adj | pre-registered polyline | dense (tuned on training patients) | hindsight envelope |
  |---|---|---|---|
  | LXh − K4, clean | +0.052 (called) | +0.059 (called) | +0.055 (called) |
  | K4 − D, clean | +0.069 (called) | +0.028 (n.d.) | +0.026 (n.d.) |
  | LXh − D, clean | +0.121 (called) | +0.087 (called) | +0.081 (called) |
  | LXh − K4, medium | +0.036 (called) | +0.016 (n.d.) | +0.042 (called) |

  The low-toxicity TD3's own advantage over the rule exists only under the straight-line frontier between the κ5 and
  κ10 rules. Against a frontier with intermediate tuned rules it disappears. Operating at low toxicity is not by itself
  an advantage over a well-tuned titration family; LX's priority ordering is.
- **Mechanism: allocation** (`report/patient_metric_contrasts.csv`, historical-rule view, clean).
  - K4 achieves its population constraint by cutting every patient's dose:
    - tolerant patients 557 mg/m² against LXh's 657 (called);
    - tolerant TC 0.161 against 0.266 (called);
    - sensitive TC 0.031 against 0.087 (called).
  - Its share of patient-episodes over 10 days (0.112) is no lower than LXh's (0.092; not detectable).
  - K4 is better on severity: prolonged severe neutropenia 0.064 against 0.105 and nadir < 0.2 0.243 against 0.322,
    both called. A lower population operating point protects against deep nadirs better than the patient-level DSN
    budget does.
- **Caveat.** P1 does not survive the Bonferroni correction (seed-t at 99.29%: [−0.014, +0.118]).

## 4. Q2: did lexicographic MATD3 outperform lexicographic TD3?

**No.** H2 is *refuted* by its pre-registered rule (P2 called negative). Each of the five pre-registered criteria
(`report/hypotheses.json`):

| criterion | result |
|---|---|
| (a) P2 called positive | no: −0.035, called lower |
| (b) no patient-level deterioration vs LX | no: share over budget higher, 0.115 against 0.076 (+0.038, called) |
| (c) ≥ 4 of 5 MA seeds above LX's mean seed adj (0.118) | no: 0 of 5 (MA seeds 0.054–0.104) |
| (d) both specialists contribute | toxicity yes, oncology **no** (§5) |
| (e) P4 not called negative | no: −0.032, called lower |

- **Attribution.** MA − SDC = +0.033 [+0.007, +0.062], called. With identical objectives, critics, composition,
  information and capacity, separate specialist networks on partitioned observations beat one shared network.
- SDC − LX = −0.068, called lower in every view. The loss comes from the ceiling × fraction decomposition itself,
  which uses the same critics and feasibility criterion as LX, together with the extra actor capacity that goes with
  it.
- Within the decomposition, specialization helps; the decomposition does not beat the single gated actor.
- Against the dense frontier MA − LX is −0.020 (not detectable). Against the hindsight frontier it is −0.030 (called
  lower). Under medium noise MA and LX are equivalent within ±0.05.

## 5. Q3: did both specialists learn meaningful responsibilities?

**The toxicity specialist did; the oncology specialist made choices that added no matched-toxicity value.**

**Decision-level diagnostics** (validation 100–199, clean, primary checkpoints; `report/specialist_diagnostics.csv`,
`report/fig_specialists.png`):

| | MA | MAn | SDC |
|---|---|---|---|
| mean ceiling, sensitive / tolerant patients (mg/m²) | 36.3 / 99.6 | 36.6 / 99.5 | 37.4 / 99.4 |
| Spearman: patient-mean ceiling vs fixed-100 DSN | −0.944 | −0.938 | −0.935 |
| X-holds (ceiling < 5), share of decisions | 0.249 | 0.247 | 0.238 |
| O doses > 5 mg/m² below the ceiling, share of decisions | 0.342 | 0.393 | 0.430 |
| dose at the ceiling (f > 0.98), share of dosed decisions | 0.348 | 0.289 | 0.175 |
| ceiling predicted infeasible / executed dose predicted infeasible | 0.369 / 0.338 | 0.367 / 0.330 | 0.333 / 0.296 |
| ceiling vs own-critic grid boundary, mean absolute difference (mg/m²) | 9.0 | 10.3 | 8.0 |

Training health: no exact-zero gradients and no pre-activation beyond the bound (spec amendment A1). Both
specialists received gradients throughout: late mean actor gradient norms X 1.60, O 0.26 for MA (seed ranges
1.42–1.80 and 0.16–0.34).

**Specialist counterfactuals** (paired seeds, primary checkpoints, validation 100–199; `report/counterfactual_*.csv`):

| replacement | TC | DSN | adj | MA − replacement, adj (clean) | MA − replacement, share over budget | adj, medium |
|---|---|---|---|---|---|---|
| none (MA) | 0.162 | 4.82 | +0.083 | — | — | — |
| O := ceiling (f ≡ 1) | 0.206 | 5.84 | +0.079 | +0.004 (n.d.) | −0.119 (called) | +0.019 (n.d.) |
| X := 100 (no toxicity specialist) | 0.321 | 18.00 | −0.041 | **+0.124** (called) | −0.372 (called) | **+0.085** |
| X := titration rule's dose | 0.098 | 5.15 | +0.004 | **+0.079** (called) | −0.074 (called) | **+0.048** |
| X := own critic's grid boundary | 0.122 | 4.54 | +0.056 | **+0.026** (called) | −0.002 (n.d.) | — |

MAn shows the same pattern: O := ceiling +0.011 (n.d.), X := 100 +0.126, X := rule +0.072, X := grid +0.044, all
called. SDC's fraction head was *worse* than always dosing at the ceiling (SDC − SDC[O := ceiling] = −0.025, called).

The table supports three conclusions.
- **The toxicity specialist is the policy's working part.** It is patient-specific, much better than no ceiling or a
  rule-based one, and better than the boundary of its own centralised critic, so its decentralised actor smooths the
  critic's errors.
- **The oncology specialist mostly trades tumour control for toxicity along the frontier.** Dosing below the ceiling
  cuts the share of patients over budget by 0.119, but matched-toxicity TC is unchanged.
- **Its decisions are therefore not neutral.** The ceiling alone is not a sufficient toxicity control: dosing at the
  ceiling everywhere breaks the budget more often, because the ceiling was learned under a continuation in which O doses
  below it. But by the pre-registered criterion (d) O adds no useful learned behaviour on the primary endpoint.

**Why MA withheld: the main mechanistic finding.** This is an added descriptive analysis of the evaluation visits, not
a pre-registered test.
- 32% of MA's patient-episodes contain X-holds, about 7.6 each. The first hold usually comes at day 21, right after the
  first cycle. After it, only 36% of visits are dosed, at a mean 27.7 mg/m². Only 2.8% of episodes end on a hold, so
  these are repeated delays, not permanent stops.
- In X-hold states the patient's true ANC had recovered (≥ 1.5 in 99.9%) and the true spent budget was ≤ 10 days in
  96%. P̂ was nearly unbiased there (+0.4 day).
- The trigger was the predicted *future* toxicity: D̂ at even the lowest ceiling was 11.2 days, against a realised final
  DSN of 8.7; only 17% of those episodes ended over budget.
- X's unit-signed step drives the ceiling to its lower bound whenever D̂ > B, however small the excess.
- LX applies the same criterion with a pessimism bias of the same size (11.8 predicted, 9.7 realised in its 11%
  infeasible-gate decisions). Its scale-normalised descent of Q_C lowered the dose to a mean 29.7 mg/m² but produced a
  hold in only 5.6% of those decisions.
- The multi-agent decomposition thus implements the lexicographic fallback more faithfully than LX. Combined with a
  pessimistically biased feasibility estimate (max of twin cost critics), faithful enforcement becomes over-withholding.
- The pre-registered "premature discontinuation" metric (a trailing run of ≥ 2 holds with ≥ 42 days left) understates
  this pattern: 0.020 for MA against 0.002 for LX, not detectable, because the delays are interrupted by occasional
  doses.
- See `report/fig_trajectories_median_sensitive.png`. After the first dose (nadir 0.05), MA holds weekly through day
  100 with ANC normal. LX gives about 25 mg/m² every cycle at the same DSN (9.0 days).

## 6. Q4: did specialization improve patient-specific allocation?

**Partly for tolerant patients, worse for sensitive patients, worse overall** (clean, MA − LX; `report/patient_level.csv`,
`report/patient_metric_contrasts.csv`):

| | LX | MA | MA − LX |
|---|---|---|---|
| cumulative dose, tolerant (mg/m²) | 654 | 698 | +45 (n.d.) |
| TC, tolerant | 0.250 | 0.319 | **+0.069** (called) |
| cumulative dose, sensitive (mg/m²) | 386 | 340 | −45 (called) |
| TC, sensitive | 0.083 | 0.025 | −0.058 (called lower) |
| DSN, sensitive | 7.1 | 8.5 | +1.4 (called higher) |
| share of patient-episodes over 10 days | 0.076 | 0.115 | +0.038 (called higher) |

- The ceiling let tolerant patients get closer to the dose they tolerate. That addresses the under-dosing left
  unresolved by the ANC-first study (657 against 800 mg/m²), but only partly: 698 mg/m².
- Sensitive patients received a full first dose, accumulated severe days, and were then withheld. That gave *more*
  severe days with *less* tumour benefit.
- Noise-trained LX allocated like LX on clean observations. Under noise it gave sensitive patients 44 mg/m² less and
  cut their DSN by 2.3 days, both called.

## 7. Q5–Q6: noise robustness

**Q5, noise-aware training restored robustness for the single agent.** H3 is "restored": P3 and P6 are both called
positive, and both are Bonferroni-robust.
- Under medium noise LXn reached adj +0.079 against LX's +0.038. It replicated on the confirmation patients (+0.056),
  at last.pt (+0.047), and against both alternative frontiers (dense +0.062, hindsight +0.033, both called).
- **No clean-observation cost:** LXn − LX on clean observations is +0.001, equivalent within ±0.05, and +0.020 at
  last.pt.
- **Mechanism.** LXn kept toxicity under control when measurements were noisy:
  - DSN 3.93 against 5.21;
  - share over budget 0.106 against 0.202;
  - mean excess −0.61 day (called);
  - dose fluctuation −3.4 mg/m² (called).
- Its toxicity critic discriminated dose effects better (§8). Training against noisy ANC draws taught its feasibility
  estimate not to over-read single readings.
- This was the failure the ANC-first study left open (LX − rule +0.044 on the reporting set, +0.012 on the
  confirmation set under noise).

**Q6, the multi-agent architecture did not add robustness beyond noise-aware training.** H4 is not supported:
- P4 = −0.032, called lower and Bonferroni-robust, and lower in every medium-noise view.
- Noise training did not help MATD3: MAn − MA under noise is +0.004, equivalent within ±0.05.
- Clean-trained MA was already less degraded by noise than LX (adj 0.083 → 0.043 against 0.118 → 0.038). Its
  over-withholding is a floor that noise training does not remove.

## 8. Q7: critic dose-effect accuracy

**Not improved for tumour critics; improved for the noise-trained LX toxicity critic.**
- Method: the probe of ANC-first §7, at the second administered dose, d0 ± 10/20 mg/m² with the policy continuing.
  6,000 states, 29,930 continuations (`results/studies/lexmarl_k10/probe/`).

| critic | n | balanced accuracy | seed range | − LX (patient-cluster bootstrap 95%) |
|---|---|---|---|---|
| LX tumour | 1846 | 0.453 | 0.32–0.58 | — |
| MA tumour (oncology specialist) | 1698 | 0.509 | 0.41–0.62 | +0.055 [−0.061, +0.158] |
| MAn tumour | 1659 | 0.503 | 0.44–0.59 | +0.049 [−0.048, +0.130] |
| SDC tumour | 1670 | 0.520 | 0.43–0.67 | +0.067 [−0.063, +0.189] |
| LXn tumour | 1828 | 0.425 | 0.34–0.49 | −0.028 [−0.117, +0.044] |
| K4 combined, vs tumour return | 1802 | 0.506 | 0.30–0.65 | LX − K4: −0.053 [−0.132, +0.031] |
| LX toxicity | 845 | 0.562 | 0.51–0.59 | — |
| MA toxicity (toxicity specialist) | 853 | 0.562 | 0.50–0.57 | +0.000 [−0.057, +0.056] |
| MAn toxicity | 866 | 0.514 | 0.48–0.58 | −0.048 [−0.102, +0.009] |
| SDC toxicity | 812 | 0.556 | 0.50–0.64 | −0.006 [−0.068, +0.054] |
| **LXn toxicity** | 733 | **0.668** | 0.64–0.72 | **+0.106 [+0.030, +0.178]** |

- Higher doses raise the realised tumour return in 94–97% of material pairs. The tumour critics say "higher" only
  55–68% of the time, which is the same undervaluation as before.
- Specialization did not teach either critic more about dose effects.
- The toxicity specialist's patient-specific ceilings therefore come from the critic's *level* across states (who is
  sensitive), not from its local dose slope. That is also why the slope-free step was the right design choice.

## 9. Q8: prolonged neutropenia, nadirs and fluctuation

Patient-level metrics, called differences in bold (`report/patient_metric_contrasts.csv`):

| | prolonged severe | nadir < 0.2 | mean \|Δdose\| (mg/m²) |
|---|---|---|---|
| D rule (clean) | 0.078 | 0.268 | 2.0 |
| LX (clean) | 0.100 | 0.316 | 16.4 |
| MA − LX (clean) | +0.003 | +0.026 | **+3.7 (worse)** |
| LX − D (clean) | **+0.022 (worse)** | **+0.049 (worse)** | **+14.4 (worse)** |
| LXn − LX (medium) | −0.015 | −0.042 | **−3.4 (better)** |
| MAn − LXn (medium) | +0.008 | +0.031 | **+3.9 (worse)** |
| LXn − D (clean) | +0.005 | +0.032 | **+13.4 (worse)** |
| K4 − LXh (clean, historical rule) | **−0.040 (better)** | **−0.078 (better)** | −1.2 |

H6 (severity and stability):
- Not supported for MA.
- Supported for LXn only on fluctuation, under noise.
- Severity remains the clearest weakness of the patient-level DSN budget. LX and MA have more prolonged severe
  neutropenia and deeper nadirs than the rule (called), and LX more than the population-constrained κ = 4 TD3 (called).
  LXn's excess over the rule is smaller and not detectable (+0.005, +0.032), but it is not a reduction either. The
  budget limits the *number* of severe days, not the depth or length of each episode.

## 10. Checkpoint selection, training health and flags

**Patient-level rule (PLS) against the historical rule** (`report/selection_summary.csv`).
- The historical rule again picked barely trained checkpoints, episode 249 or 499, in 9 of 25 new-arm runs: LX 1, LXn
  1, MA 2, MAn 2, SDC 3.
- PLS never chose a checkpoint earlier than episode 749.
- For 9 of the 30 runs no checkpoint met the chance constraint P(DSN > 10) ≤ 0.10 on the selection set, so PLS used
  its pre-registered fallback (smallest violation share): LXn 2, MA 1, MAn 3, SDC 1, K4 2.
- For LX the two rules agree in four seeds; seed 2 moves from episode 249 to 2499. LX − LXh = −0.003, equivalent
  within ±0.05.
- Applied to the historical ANC-first logs without retraining (`selection/anc_first_*_pls.csv`):
  - PLS would change only LX seed 2, among the LX runs;
  - for the shield arm it would avoid every episode-249 choice, but 4 of the 5 required checkpoints were never saved;
  - for patient-constrained TD3 no checkpoint was feasible in 4 of 5 seeds.

**Flags** (`report/training_diagnostics.csv`; no seed excluded).
- No non-finite values, zero-dose or maximum-dose collapse, or vanishing gradient in any of the 30 runs.
- No critic overestimation in any new arm: first-visit Q_T minus realised return is negative throughout.
- **Actor saturation, as written** (|a| > 0.98 in > 50% of late updates): every MA, MAn and SDC seed is flagged, at
  51–61%.
- **Actor saturation, bound-aware** (amendment A1: |z| more than 1 beyond the bound): no seed is flagged. The ceiling
  rests at its bound where every dose, or none, is feasible.
- **Toxicity-specialist collapse** (X-holds > 25% of decisions): MA seed 0, MAn seeds 0, 1 and 3, and SDC seed 4, at
  27–31%. This is the withholding of §5, and it disqualifies those arms under the foundation rule irrespective of
  their performance.

## 11. Pre-registered hypotheses

| hypothesis | result |
|---|---|
| H1 operating point | **Not explained by lower toxicity.** P1 called positive, robust to the frontier choice; not Bonferroni-robust. |
| H2 multi-agent specialization | **Refuted.** P2 called negative; criteria (a), (b), (c), (e) and the oncology half of (d) fail. MA − SDC is called positive (specialization helps within the decomposition). |
| H3 noise-aware training | **Restored.** P3 and P6 called positive and Bonferroni-robust; no clean cost (equivalent within ±0.05). |
| H4 multi-agent robustness beyond noise training | **Not supported.** P4 called negative, Bonferroni-robust. |
| H5 critic dose effects | Tumour critics: no difference for any arm. Toxicity critic: **improved for LXn** (+0.106 [+0.030, +0.178]); no difference for MA, MAn, SDC. |
| H6 severity and stability | Not improved for MA (fluctuation called worse). LXn: fluctuation called lower under noise, severity not called. |
| Foundation | **LXn**, no disqualifying flag under either saturation definition. |

## 12. Q9: which historical failure mechanisms remain?

**Resolved or reduced.**
- **Hard-min starvation, phantom credit, sequential clipping and proposed/executed inconsistency.** Absent by
  construction and by test. Both specialists received gradients throughout, and neither saturated in float32.
- **Noise sensitivity of the lexicographic policy.** Removed by noise-mixture training (§7).
- **The operating-point confound.** Resolved: LX beats a population-constrained TD3 at similar toxicity (§3).
- **Early checkpoint selection.** Avoided by the patient-level rule.
- **Tolerant-patient under-dosing.** Reduced by MA's ceiling (698 mg/m²), at the expense of sensitive patients.

**Remaining.**
- **Critic dose effects.** Every tumour critic is still at chance and undervalues higher doses. This is the root
  limitation identified by the engineering audit (F1); neither specialization nor noise training changed it.
- **Pessimistic feasibility estimates.** The max-of-twins cost critic overestimates final DSN by about 2 days in the
  states where it matters. A literal lexicographic fallback turns that bias into withholding. *Strongly supported
  (decision-level evidence above), not experimentally isolated:* no arm was trained with a calibrated or less
  pessimistic estimate.
- **Severity.** DSN budgets do not limit prolonged neutropenia or nadir depth.
- **Fluctuation.** 15–24 mg/m² mean change against the rule's 2.
- **Sensitive-patient tumour control.** 0.005–0.087 for the lexicographic arms (LX 0.083, LXn 0.053, MA 0.025),
  against 0.140 for the rule.
- **Selection feasibility.** 9 of 30 runs never met the patient-level chance constraint on the selection set.

## 13. Q10: foundation for SAC, MADDPG or MAPPO

**Recommendation (pre-registered rule): noise-trained lexicographic TD3 (LXn), single-agent, with patient-level
checkpoint selection.** It is the only arm that:
- beats the rule in every pre-registered view, clean and noisy;
- improves on LX under noise without a clean cost;
- carries no reliability flag.

The multi-agent formulation should not be the foundation in its current form.
- **What would need to change** for a multi-agent version to be worth re-testing, each as its own pre-registered
  experiment:
  - a toxicity specialist whose infeasible-state response is graded rather than unit-signed;
  - or a calibrated, less pessimistic feasibility estimate;
  - and an oncology objective whose value can be shown above the frontier.
- **Untested here:** SAC, MADDPG and MAPPO were not run, per the instructions.
- **Severity.** Any successor should add a severity term (longest run or nadir) if prolonged neutropenia matters.

## 14. Limitations

- **Exploratory study.** Reused validation patients, many comparisons; only P3–P7 survive the Bonferroni correction.
  Nothing is independent confirmation.
- **Single setting.** κ = 10 region, one budget (B = 10), one noise mixture, one α (0.10, informed by the earlier
  reporting-set result). One multi-agent parameterisation (ceiling × fraction, unit-signed boundary step) stands for
  "multi-agent"; other decompositions were not tested.
- **The withholding mechanism** is supported by decision-level evidence but was not isolated by a training
  intervention.
- **Wall time.** Run times are inflated for 9 runs by system sleep and by pausing processes under memory pressure (§16).
  Episodes, transitions and simulations are exact.
- **Simulation only.** No clinical validity.

## 15. Reproduction

```bash
scripts/lexmarl_k10.sh train            # 30 runs (resumable; skips finished runs)
scripts/lexmarl_k10.sh select           # both selection rules (K4: snapshots re-evaluated on the selection set)
scripts/lexmarl_k10.sh evaluate         # primary, last and historical-rule checkpoints
scripts/lexmarl_k10.sh counterfactual   # specialist replacements (MA, MAn, SDC)
scripts/lexmarl_k10.sh probe            # critic dose-direction probe
scripts/lexmarl_k10.sh report           # tables, figures, hypotheses.json
scripts/lexmarl_k10.sh manifest         # SHA-256 of the gitignored artifacts
.venv/bin/python -m pytest tests/test_lexmarl.py
.venv/bin/python -m oncorl.v2rl.studies --plugin oncorl.v2rl.contrib.lexmarl validate configs/studies/lexmarl_k10.yaml
```

- **Resume.** Rerunning any stage skips finished outputs. An interrupted training run resumes bit-identically from its
  last 250-episode checkpoint (automatic in the script); K4 resumes through the frozen trainer's own resume.
- **Commands actually run.** The evaluation stages were run with the same CLI commands as the script, with 1–2 workers
  each and several in parallel (`results/studies/lexmarl_k10/logs/`). Every evaluation is deterministic for a
  checkpoint.

## 16. Deviations and operational record

1. **Amendment A1 (pre-launch, before full training).** A bound-aware saturation flag was added and is reported next to
   the flag as written; the foundation rule uses the bound-aware flag for bounded actors. The recommendation is the same
   under either definition: LXn is unflagged, and the multi-agent arms are also disqualified by toxicity-specialist
   collapse.
2. **Added descriptive analyses** (not pre-registered), labelled where used:
   - the hold-pattern and pessimism analysis of §5;
   - the K4 allocation comparison in §3.
3. **Resource incidents, with no effect on results.** Training and evaluation are deterministic, and pausing does not
   change computation.
   - About 2.5 hours into training, other applications' memory use pushed the 8 GB machine into heavy swapping.
   - The laptop lid was closed, and the Mac entered clamshell sleeps, including "Dark Wake Thermal Emergency" sleeps
     under full load.
   - Response:
     - three, then four, runs were paused with SIGSTOP and resumed with SIGCONT, keeping three or four active;
     - `caffeinate -is` held off idle and AC sleep until the end of the study;
     - evaluation ran with 1–2 workers per job.
   - Training finished at 06:25 with all 30 runs complete. Wall times in `training_diagnostics.csv` include the pauses
     and sleeps.
4. **Report fixes before the final run.** Two pandas attribute collisions (`Series.flags`, `Series.view`), the
   per-figure layout of the trajectories, and a column name in the counterfactual tables. These are presentation
   fixes; every statistic is unchanged and deterministic.
5. **Monitoring script false positive.** A literal path in my monitor reported a probe file that did not yet exist.
   Nothing acted on it.

## Verification

| check | result |
|---|---|
| lexmarl tests | 35 passed (`tests/test_lexmarl.py`): configuration, registry, parameter counts, specialist observation isolation, leakage, composition, warm-up equivalence, finite-difference and isolation gradient tests, gate direction, critic/actor separation, pre-activation bound, checkpoint round trip, noise draw and selection mixture, selection rules, evaluation plan, specialist replacements, rule ceiling, cohort refusal, exact reproduction of stored TD3 rows, smoke training of every arm, bit-identical resume, LX through the new trainer = ANC-first trainer, chunked frozen trainer = uninterrupted run |
| full local suite | **1311 passed** (previous 1276 + 35 new), 0 failed, 10 min 11 s |
| bit-identical LX reproduction | 5/5 seeds: episodes, selection logs, best.pt and last.pt weights |
| evaluation reproduction | 10,400 LX rows equal to stored LXh rows (max difference 0); K4 selection re-evaluation equal to the frozen trainer's logs (60 rows) |
| study registry | `configs/studies/lexmarl_k10.yaml` is VALID and executable. Two expected warnings: K4's κ = 4 configuration differs from the study environment by design, and the output directory holds results |
| artifacts | `results/studies/lexmarl_k10/ARTIFACTS.sha256`: 575 gitignored files (checkpoints, buffers, snapshots, raw rows) |
| protected paths | frozen learners, trainer, environment, simulator, statistics, ANC-first code and results unchanged; `main` untouched; nothing pushed |
