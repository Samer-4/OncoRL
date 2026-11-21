# OncoRL v2: history-aware TD3 and MATD3 at κ = 10, five seeds (research only, exploratory)

> **Erratum notice (added 2026-11-20; the report body below is unchanged).** (1) Four ablation rows lay outside the
> support of the straight κ10–κ15 rule frontier used here. With the full piecewise frontier the largest change is
> TD3-history "no-tox": −0.193 → −0.128; the primary contrasts were within support (erratum E1,
> `docs/v2_rl_engineering_audit.md` F3). (2) Intervals here are hierarchical-bootstrap only (erratum E2). Under the later
> both-intervals rule, arm A (original TD3) versus the titration rule is not called on clean observations (entry R1);
> arms B–D were not re-analysed. Details: [`docs/research/errata.md`](research/errata.md), entries E1, E2 and R1.

> **Simulation only.** Synthetic patients drawn from published population models (not a clinically validated
> population). The combined model is not clinically validated. The 0–100 mg/m² range is an exploratory simulated
> dose range, not a dosing recommendation. Nothing here makes a claim about real-world dosing safety or efficacy.

## Question

Does giving the agents a short, strictly causal treatment-response history improve the tumour-control/toxicity
trade-off at κ = 10? The history has seven features, built only from measured labs, observed scans and the clinic's own
dosing record. Does it change the TD3-vs-MATD3 comparison? The aim was to find out whether history helps, not to make
MATD3 win.

Pre-specified contrasts. Primary setting: clean observations, `best.pt`, validation patients 100–199.

| contrast | definition |
|---|---|
| P1 | B − A = TD3-history − TD3 |
| P2 | D − C = MATD3-history − MATD3 |
| P3 | D − B = MATD3-history − TD3-history |
| ref | C − A = original MATD3 − original TD3 (reproduces the κ = 10 study) |

**Answer: no detectable benefit.**

- **No measurable gain at matched toxicity.** Neither algorithm gained tumour control at matched toxicity from the
  history features.
  - TD3: Δadj = **+0.015** [−0.018, +0.052].
  - MATD3: Δadj = **+0.006** [−0.039, +0.048].
- **MATD3's raw gain is a trade, not an improvement.** MATD3-history reached higher raw tumour control (+0.038
  [−0.006, +0.084]) but paid for it with about one more DSN day (+0.99 [−0.25, +2.26]). That is a move along the rule
  frontier, not above it.
- **The MATD3 gap did not close.** MATD3-history − TD3-history at matched toxicity was **−0.027** [−0.061, +0.005]. The
  direction favours TD3 in every main evaluation.
- **Behaviour changed, outcomes did not.** The agents demonstrably *use* the new features (see the ablations). They
  changed how they dose, but the changes did not show up as a better trade-off.
- **Every arm is still below the tuned ANC-titration rule frontier.**
- **Exploratory.** All effects are smaller than what five seeds per arm can resolve.

## Design

| item | setting |
|---|---|
| arms | **A** TD3 and **C** MATD3 hard-min (critic `raw_and_min`): the original κ = 10 runs (`results/v2rl/pilot/{td3_clean_k10, matd3-hard_min_clean_k10}/seed_0..4`), reused unchanged and not retrained. **B** TD3-history and **D** MATD3-history (hard-min, `raw_and_min`): new runs, `agent.observation=history_v1` (`results/v2rl/history_k10/`) |
| only change | observation layout (`base` 27-d → `history_v1` 34-d). Simulator, biological equations, reward, constraint (κ = 10, Lagrangian schedule), hyperparameters, 3000 episodes, clean training noise, seeds 0–4 and checkpoint selection (validation patients 0–24) are identical to `configs/v2rl/pilot.yaml` |
| why hard-min | chosen before this study, from κ = 10 outcomes on patients 100–199: smallest DSN-matched shortfall among MATD3 variants, and both actors bind. Because the choice used 100–199, patients 25–99 were added as a confirmation set |
| reporting | validation patients 100–199 × 4 ANC models (400 paired episodes per policy per noise level); identical patients and noise seeds for every policy |
| confirmation | validation patients 25–99 × 4 ANC models (300 paired episodes). Never used for any agent, rule tuning or selection before this study |
| test cohort | never built or accessed |
| evaluation noise | clean (primary) and medium (secondary; agents were trained on clean observations, so medium is off-distribution) |
| checkpoints | `best.pt` (primary) and `last.pt` (sensitivity, patients 100–199 only) |
| rule baselines | the 12 tuned rules from `results/v2rl/study_k10/tuned_baselines.json`, tuned on **training** patients 0–99 and **not re-tuned**; plus fixed 100, two-draw reduction, nadir-guided and no-treatment |
| uncertainty | hierarchical bootstrap. Patients (all four ANC rows together) are resampled once per replicate and shared by every arm and rule (paired). Each arm's five seeds are resampled independently. Replicates: 2000 for pooled results, 500 per ANC model, 1000 per susceptibility tertile |
| matched toxicity | adj = TC − F(DSN). F is the line through tuned_titrate_κ10 and tuned_titrate_κ15 on the same patients, which is the TC of the randomised mixture of the two rules with that expected DSN. Unlike the κ = 10 report, the mixture weight is re-estimated in every bootstrap replicate. Δadj between two arms is a comparison at matched toxicity. No arm's pooled DSN lies outside the two rules' range (no extrapolation in the pooled results) |

TC is −log(SLD189/SLD0). Higher is better.

DSN is the number of days with true ANC < 0.5. Lower is better.

### The seven history features (`history_v1`)

All features use only measured or observed quantities dated on or before the current visit. An unavailable value is
0.0, and an existing base feature already encodes whether it is available. Definitions are in
`src/oncorl/v2rl/env.py`, and the layout is described in `docs/v2_rl_architecture.md` §3a.

| feature | actors | definition | available iff |
|---|---|---|---|
| `hist_prev_dose_frac` | both | dose before the last one / 100 | n_doses ≥ 2 |
| `hist_last_delay_frac` | both | (interval between the last two doses − 21 d) / 21 d | n_doses ≥ 2 |
| `toxh_depth_last` | tox | log(lowest **measured** draw since the last dose / **measured** pre-dose ANC) | has_dosed and ≥ 1 measured draw |
| `toxh_depth_prev` | tox | the same for the previous course | tox_has_prev_course |
| `toxh_nadir_day_last` | tox | day of that lowest measured draw after the dose / 21 (not the true nadir) | as depth_last |
| `toxh_recovery_per_week` | tox | log rise from the lowest to the latest measured draw, per week (actual draw dates) | as depth_last |
| `onch_dose_between_scans` | onc | dose given between the two most recent observed scans / 300 | onc_has_trend |

The rule-parity check was done before this study. The tuned titrate-κ10 rule is an exact function of base features
the agents already had (0 mismatches in 3,207 decisions). So the rules held no information or timing advantage over
the agents, which corrects hypothesis 3 of the κ = 10 report. The information probe was also done beforehand
(out-of-fold R² on training patients 0–299). Adding the seven features raised the prediction of next-course measured
minimum ANC only from 0.864 to 0.897 (clean, TD3 observation) and from 0.570 to 0.593 (medium). That is a small
amount of extra predictive information.

**Leakage and missingness verification.** `tests/test_v2rl_history.py` has 17 tests, all passing. The full suite is
238 tests, all passing. The tests check:

- **The base observation is unchanged.** It is bit-identical to a golden record from the pre-change code (964 states
  × 27 features, clean/medium/high noise).
- **No hidden state is used.** The history vector equals the base vector plus the seven appended features, and each
  feature can be recomputed independently from the visit records. No feature reads hidden simulator state: the
  simulator was removed and the true values corrupted, and the features did not change.
- **No future information is used.** No feature depends on future actions.
- **Unavailable history is handled correctly.**
  - Unavailable history is 0 and is flagged by the existing base features.
  - When every interim draw of a course is missing, the features are handled correctly.
  - The pre-dose count is the *measured* visit value.
- **Checkpoints are backward-compatible.** Old checkpoints load as `base`.
- **Base runs are reproduced exactly.** Retraining 160 episodes with the modified code reproduces the original base
  runs bit-for-bit (TD3 seeds 0 and 3, MATD3 seeds 0 and 4).

## Results

### Primary: pooled over ANC models, clean, `best.pt`, patients 100–199

| arm | TC | DSN (d) | adj (matched toxicity) | seeds with mean DSN ≤ κ | % episodes DSN > κ | cum. dose (mg/m²) |
|---|---|---|---|---|---|---|
| A TD3 | 0.215 | 9.43 | −0.042 [−0.087, −0.007] | 4/5 | 34.3 | 543 |
| B TD3-history | 0.211 | 8.84 | −0.028 [−0.057, −0.004] | 5/5 | 32.3 | 547 |
| C MATD3 | 0.149 | 7.95 | −0.061 [−0.105, −0.024] | 5/5 | 30.3 | 509 |
| D MATD3-history | 0.187 | 8.93 | −0.055 [−0.090, −0.022] | 4/5 | 35.5 | 552 |
| tuned titrate κ10 (rule) | 0.177 | 6.94 | 0 (frontier) | – | 23.0 | 555 |
| tuned titrate κ15 (rule) | 0.310 | 11.05 | 0 (frontier) | – | 39.0 | 668 |
| nadir-guided (rule) | 0.309 | 12.72 | – | – | 34.8 | 673 |
| fixed 100 | 0.394 | 22.87 | – | – | 56.0 | 799 |

The original arms reproduce the κ = 10 report exactly: TD3 adj −0.042 (clean) and −0.074 (medium); MATD3 hard-min
−0.061 and −0.081. TC levels have wide CIs (for example A: 0.03–0.40) because patients differ greatly in how their
tumours respond, so the arms are compared only through paired contrasts.

| contrast | ΔTC | ΔDSN (d) | Δadj (matched toxicity) |
|---|---|---|---|
| **P1** B − A (TD3-history − TD3) | −0.005 [−0.049, +0.038] | −0.59 [−1.91, +0.69] | **+0.015 [−0.018, +0.052]** |
| **P2** D − C (MATD3-history − MATD3) | +0.038 [−0.006, +0.084] | +0.99 [−0.25, +2.26] | **+0.006 [−0.039, +0.048]** |
| **P3** D − B (MATD3-history − TD3-history) | −0.024 [−0.067, +0.017] | +0.09 [−1.32, +1.44] | **−0.027 [−0.061, +0.005]** |
| ref C − A (MATD3 − TD3) | −0.067 [−0.118, −0.017] | −1.49 [−2.87, −0.12] | −0.019 [−0.064, +0.030] |

![frontier](../results/v2rl/history_k10/report/frontier.png)

### Robustness: confirmation set, medium noise, last checkpoint

Δadj (matched toxicity), with ΔTC and ΔDSN in `contrasts.csv`:

| setting | P1 B − A | P2 D − C | P3 D − B | ref C − A |
|---|---|---|---|---|
| **primary**: 100–199, clean, best | +0.015 [−0.018, +0.052] | +0.006 [−0.039, +0.048] | −0.027 [−0.061, +0.005] | −0.019 [−0.064, +0.030] |
| 100–199, medium, best | +0.015 [−0.016, +0.049] | +0.003 [−0.035, +0.037] | −0.019 [−0.051, +0.009] | −0.007 [−0.045, +0.034] |
| **25–99 (confirm)**, clean, best | +0.018 [−0.019, +0.058] | −0.006 [−0.054, +0.041] | −0.029 [−0.068, +0.014] | −0.006 [−0.050, +0.045] |
| 25–99 (confirm), medium, best | +0.019 [−0.018, +0.056] | +0.001 [−0.045, +0.045] | −0.013 [−0.050, +0.029] | +0.004 [−0.036, +0.051] |
| 100–199, clean, **last** | −0.011 [−0.039, +0.017] | +0.003 [−0.056, +0.058] | **−0.068 [−0.119, −0.023]** | **−0.082 [−0.131, −0.038]** |
| 100–199, medium, last | −0.011 [−0.041, +0.016] | +0.003 [−0.051, +0.055] | −0.038 [−0.083, +0.002] | −0.052 [−0.102, −0.008] |

**Raw contrasts on the confirmation set** (clean):
- P1: ΔTC −0.007, ΔDSN −0.68.
- P2: ΔTC +0.038 [−0.007, +0.084], ΔDSN **+1.16 [+0.00, +2.27]**.
- P3: ΔTC −0.021, ΔDSN +0.23.

So MATD3-history's raw TC gain was bought with extra toxicity on both patient sets.

**What these contrasts show:**

- **P1 points the same way everywhere, but is not significant.** P1 is small and positive in all four `best.pt`
  settings (+0.015 to +0.019), and every interval includes 0. The four settings are not independent: the same agents
  are evaluated each time. The small TD3 gain also vanishes at `last.pt` (−0.011).
- **P2 is essentially zero.**
- **P3 favours TD3-history.** Its direction is negative in every setting. Its CI excludes 0 only at `last.pt`, where
  both MATD3 arms drift to DSN above κ (see the checkpoint audit).
- **Absolute shortfalls are larger on patients 25–99.** All four arms fall further short of the rule frontier there
  (adj −0.07 to −0.10, against −0.03 to −0.06 on 100–199). This set of patients favours the rules. The paired
  contrasts barely move.

### By ANC model (secondary; 4 models × 4 contrasts × several settings, no multiplicity correction)

These intervals exclude 0:

- **P3 favours TD3-history at matched toxicity:**
  - Hansson: clean, 100–199 −0.047 [−0.090, −0.006]; clean, 25–99 −0.041 [−0.078, −0.009].
  - Kloft: clean, 100–199 −0.041 [−0.078, −0.004].
- **The P2 raw gain comes with more toxicity:**
  - Hansson: ΔTC +0.040 [+0.002, +0.090] on 25–99.
  - Kloft: ΔDSN +2.30 [+0.10, +4.29] and +1.48 [+0.04, +2.98] on 25–99. In both, the matched-toxicity Δadj is
    negative or about zero.

No P1 or P2 matched-toxicity interval excludes 0 in any ANC model. The largest point estimate is P2 for Ozawa: +0.055
[−0.005, +0.121] on 100–199 and +0.049 [−0.059, +0.157] on 25–99. Given the number of comparisons, these per-model
results only generate hypotheses.

### Constraint compliance (seeds with mean DSN ≤ 10 d, of 5)

| setting | A TD3 | B TD3-hist | C MATD3 | D MATD3-hist |
|---|---|---|---|---|
| 100–199 clean | 4 | 5 | 5 | 4 |
| 100–199 medium | 2 | 2 | 4 | 4 |
| 25–99 clean | 4 | 5 | 5 | 5 |
| 25–99 medium | 1 | 2 | 5 | 4 |

Per-seed results on 100–199, clean, `best.pt` (also in `checkpoint_audit.csv`):

| arm | TC by seed | DSN by seed (d) |
|---|---|---|
| A TD3 | 0.17, 0.22, 0.26, 0.20, 0.23 | 9.8, 9.2, 10.7, 7.9, 9.5 |
| B TD3-history | 0.15, 0.22, 0.25, 0.25, 0.19 | 7.7, 8.3, 9.9, 9.9, 8.3 |
| C MATD3 | 0.11, 0.13, 0.22, 0.12, 0.17 | 7.2, 8.6, 9.3, 7.9, 6.7 |
| D MATD3-history | 0.17, 0.18, 0.23, 0.17, 0.18 | 9.7, 8.0, 10.2, 8.9, 7.8 |

Between-seed SD of mean TC is 0.03–0.04 for every arm, and between-seed SD of mean DSN is about 1.0 d. History did
not make training more or less reproducible.

- **Toxicity concentrates in susceptible patients for every arm.** In every arm, 30–36% of individual episodes exceed
  κ. These episodes are concentrated in the most susceptible third of patients, where 81–87% exceed κ (A 85%, B 82%,
  C 81%, D 87%). History did not protect these patients. For comparison, the titrate-κ10 rule exceeds κ in 23% of
  episodes overall.
- **Medium-noise compliance is poor for TD3.** Under medium noise, only 1–2 TD3 seeds (with or without history) keep
  mean DSN ≤ κ.

### Behaviour

**Dose trajectory (clean, 100–199; `dose_trajectory.csv`).**

![doses](../results/v2rl/history_k10/report/doses_and_control.png)

- **C (MATD3) cuts deeply after course 1.** Its requested dose is 88 → 63 → 46 mg/m² over days 0–42, and 17% of visits
  around day 21 are held. It then climbs back to about 65.
- **D (MATD3-history) cuts less and recovers sooner.** Its dose is 83 → 59 → 51, back to about 63 by day 63. Its
  cumulative dose is 552 mg/m², against 509 for C.
- **D holds 5–14% of visits in every 21-day bin** (about 8–10% from day 63 on). This includes day 0, and the day-0
  holds come almost entirely from seed 2, which holds the first dose in 49% of episodes. Seed 4 falls into repeated-hold loops in 39 of 400
  episodes (2.2 requested holds per episode, 7.4 doses).
- **Day-0 holds are learned quirks of individual seeds.** They depend only on baseline observations. The original TD3
  also has one: seed 1 holds the first dose in 38% of episodes.
- **B (TD3-history) starts higher** than A (91 against 82 mg/m²) and otherwise has a similar profile.

**Which MATD3 actor sets the dose** (clean, `best.pt`, visits on 100–199; `actor_control.csv`).

| | toxicity actor's ceiling binds | range across seeds | mean proposal − ceiling gap |
|---|---|---|---|
| C MATD3 | 65.9% of visits | 52–88% | 30 mg/m² |
| D MATD3-history | 55.3% of visits | 43–67% | 25 mg/m² |

With history, the toxicity actor caps the dose less often and less severely. The gradient probe on replay states
(`last.pt`; `gradient_probe.csv`) agrees: the oncology actor binds on 30–49% of states for D, against 24–80% for C.
Non-binding actors still receive actor gradients of 0.17–0.44, against 0.19–0.50 for C. So the spurious-credit
pattern described in the κ = 10 report is unchanged.

The by-visit panel of the figure is reliable only for visit indices 0–7, which have 2000 visits each. Later indices
exist only for episodes with holds: at most 588 visits at index 8, at most 68 from index 10 on, and as few as 1.

**Individualisation** (clean; `adaptation_tertiles.csv`). Patients were split into thirds by susceptibility, measured
as their DSN under fixed 100 mg/m², which does not depend on the policy.

| arm | Spearman(cum. dose, susceptibility), within ANC model | within-model SD of cum. dose | cum. dose, low / mid / high third |
|---|---|---|---|
| A TD3 | −0.57 | 121 | 620 / 555 / 453 |
| B TD3-history | −0.64 | 131 | 650 / 551 / 438 |
| C MATD3 | −0.65 | 104 | 587 / 523 / 416 |
| D MATD3-history | −0.69 | 124 | 646 / 571 / 438 |

- **History arms individualise doses slightly more.** Dose tracks susceptibility a little more strongly and doses are
  more spread out. These are descriptive means over seeds, without intervals.
- **D's gain over C is concentrated in the least susceptible third.** There, D gives about 59 mg/m² more dose for
  ΔTC = +0.070 [+0.003, +0.156], and DSN is 0 in both arms. In the most susceptible third, P2 ΔTC is +0.008
  [−0.025, +0.040].
- **P3 is most negative in the most susceptible third:** ΔTC −0.043 [−0.101, +0.003] clean, −0.053 [−0.109, +0.000]
  medium.

**Response to the last course's measured nadir** (`adaptation_responsiveness.csv`). This is the change in requested
dose after a course, set against that course's measured log depth.

| arm | slope, clean (seed range) | slope, medium (seed range) | change after a severe draw, clean / medium | change with no severe draw, clean / medium |
|---|---|---|---|---|
| A TD3 | 12.0 (10.6–13.8) | 11.9 (9.7–13.0) | −22.6 / −25.0 | −0.8 / −0.6 |
| B TD3-history | 14.4 (11.3–17.5) | 10.8 (**3.1**–14.8) | −28.9 / −29.6 | −0.4 / **−3.5** |
| C MATD3 | 15.6 (11.7–18.9) | 15.1 (13.2–17.6) | −32.9 / −34.2 | −1.9 / −1.8 |
| D MATD3-history | 16.7 (12.7–20.7) | 11.7 (**−1.0**–17.0) | −30.4 / −31.0 | −1.8 / **−4.7** |

- **On clean observations, history makes the agents react more.** Both history arms respond more steeply to a deep
  measured nadir.
- **Under medium noise, the reaction weakens and turns more conservative.** The original arms keep their slopes. In
  each history arm, one seed's slope collapses (to 3.1 for B and −1.0 for D). Both history arms also reduce the dose
  more when no severe draw occurred.
- **Missing data may explain this, but that is untested.** The history features are computed from noisy draws that
  can be missing, and clean training never produced a missing draw. See the missingness issue below.

**Ablations** (clean, 100–199, `best.pt`; `ablations.csv`). Features are replaced by their training-replay means.
Values are full − ablated.

| arm | removed | ΔTC | ΔDSN (d) |
|---|---|---|---|
| A TD3 | tox | +0.097 [+0.030, +0.189] | −1.46 [−3.31, +0.21] |
| A TD3 | onc | +0.084 [+0.019, +0.162] | +1.74 [−0.01, +3.59] |
| B TD3-history | tox (incl. toxh_*) | +0.009 [−0.013, +0.033] | **−4.83 [−6.64, −2.99]** |
| B TD3-history | onc (incl. onch_*) | +0.066 [+0.019, +0.122] | +2.60 [+1.28, +4.15] |
| B TD3-history | **7 history features** | **+0.100 [+0.019, +0.196]** | −0.39 [−2.58, +1.81] |
| C MATD3 | tox | +0.040 [−0.060, +0.151] | −3.51 [−7.15, −0.00] |
| C MATD3 | onc | +0.047 [−0.001, +0.118] | +0.75 [−0.19, +1.76] |
| D MATD3-history | tox (incl. toxh_*) | +0.245 [+0.033, +0.438] | +2.00 [−4.06, +6.77] |
| D MATD3-history | onc (incl. onch_*) | +0.024 [−0.010, +0.068] | −0.45 [−1.24, +0.21] |
| D MATD3-history | **7 history features** | **+0.133 [+0.036, +0.266]** | +1.33 [−0.89, +3.73] |

- **Both history agents depend on the new inputs.** Removing the seven features lowers TC by 0.10–0.13.
- **TD3-history uses the toxicity inputs mainly to control toxicity.** Without them, its DSN rises by 4.8 days while
  TC is unchanged. For TD3 the corresponding rise is 1.5 days, with a CI that includes 0.
- **Ablated MATD3-history behaves erratically from seed to seed.** For example, without the toxicity inputs, cumulative
  dose ranges from 154 to 701 mg/m² across seeds.
- **Ablations measure reliance, not information value.** A network fed constant inputs it never saw in training is
  off-distribution. These results show that the features are used, not that using them helps. The primary contrasts
  answer that second question.

### Checkpoint audit (`checkpoint_audit.csv`)

- **Best episodes:**
  - B: 499, 2749, 2499, 749, 2249.
  - D: 2749, 2499, 1999, 1999, 1749.
  - The originals were A 1749–2749 and C 249–2499.
- **Two TD3-history seeds were selected early** (episodes 499 and 749). Selection uses 25 patients, so it is noisy.
- **`best.pt` and `last.pt` differ little for TD3.** At `last.pt`, mean DSN is A 8.97 and B 8.93.
- **Both MATD3 arms drift above κ by `last.pt`.** At `last.pt`, C has DSN 10.26 (1/5 seeds compliant) and D has 10.84
  (2/5 seeds compliant). D seed 4 reaches 13.7 d. That is why the matched-toxicity contrasts against MATD3 widen
  there.
- **Final λ values are similar across arms** (0.000–0.137).

## Interpretation

1. **History, as defined here, did not improve the trade-off for either algorithm.**
   - **TD3:** the point estimates are consistently small and positive (+0.015 to +0.019 on `best.pt`), but every
     interval includes 0 and the estimate turns negative at `last.pt`.
   - **MATD3:** the raw TC gain (+0.038) comes with about one extra DSN day. At matched toxicity the effect is zero
     (+0.006).
   - **Both outcomes agree with the information probe.** The features add little predictive information beyond what
     the base observation already gives (R² 0.86 → 0.90 clean).
2. **History did not rescue MATD3.**
   - **The ranking is unchanged.** MATD3-history − TD3-history is −0.027 [−0.061, +0.005] at matched toxicity, against
     −0.019 for the original pair. The direction favours TD3 in every main setting.
   - **Some per-model intervals exclude 0** (Hansson and Kloft, uncorrected).
   - **History made the toxicity actor bind less, not better.** Its ceiling now binds less often, and the extra dose
     mostly reached the least susceptible patients. That did not translate into a better frontier position.
3. **The agents use the features, but use is not benefit.** The ablations and the steeper nadir response show the
   features shape behaviour. Under medium noise, though, one seed per history arm loses most of its nadir response.
   This fits the documented weakness that the networks never saw missing or noisy draws in training (hypothesis, not
   tested here).
4. **Rules still win.** All four arms stay below the tuned ANC-titration frontier at matched toxicity: the best arm,
   B, is at −0.028 [−0.057, −0.004]. That titration rule is an exact function of the base features, so missing information does not
   explain the gap. It points instead to learning: optimisation, credit assignment or exploration.
5. **Treat this as exploratory.** With between-seed SD of 0.03–0.05, the minimum detectable raw TC effect with 5 vs 5
   seeds is about 0.07. Every pre-specified effect here is below that. These results do not show that history has *no*
   effect. They show that any effect is too small for this design to detect, and smaller than the gap to the rule
   frontier.

## Limitations and caveats

- **Variant choice.** MATD3 hard-min was chosen from κ = 10 outcomes on patients 100–199. The confirmation set (25–99)
  gives the same picture.
- **Missingness inputs never trained** (`docs/v2_rl_architecture.md` §3b). Under clean training, the first-layer
  weights for `tox_missing_frac_course` and `onc_last_scan_missing` stay exactly at their initial values. The new
  history features are built from measured draws, so under noisy evaluation they are also partly computed from inputs
  the network never trained on. This issue is documented, not fixed. Medium-noise results are therefore
  off-distribution for every arm.
- **Rule parity.** The κ = 10 report's hypothesis that the rules had an information or timing advantage is wrong: the
  titrate-κ10 rule is an exact function of the agents' base observation (0 mismatches in 3,207 decisions).
- **Frontier.** F is a straight line between two tuned rules. A nonlinear rule frontier would move adj levels but not
  the paired contrasts much, because all four arms sit at similar DSN (7.9–9.4 d).
  - The interval for adj levels includes uncertainty in DSN, because the mixture weight is refit in every replicate.
  - The report script's low-susceptibility tertile has DSN = 0 for both rules, so the frontier is undefined there.
    The script then emits divide-by-zero warnings, but tertile results report raw ΔTC and ΔDSN only, so no output is
    affected.
- **Multiplicity.** Only P1, P2 and P3 in the primary setting are pre-specified. The confirmation set, medium noise,
  `last.pt`, ANC models, tertiles and ablations are secondary and uncorrected.
- **Five seeds per arm,** one κ, one training-noise level. The κ = 5/15/20 matrix was not run, as instructed.
- **Simulation only.** No clinical interpretation.

## Compute

- **Training:** 10 runs (B, D × seeds 0–4), 58–59 min each, run in parallel.
- **Evaluation:** 86,400 episodes on 7 workers, about 85 min.

## Reproduce

```bash
PARALLEL=10 bash scripts/v2rl_history_k10.sh            # trains B and D (seeds 0-4); A and C are reused
OMP_NUM_THREADS=1 .venv/bin/python scripts/v2rl_study.py history-evaluate --config configs/v2rl/pilot.yaml \
  --out results/v2rl/history_k10/eval --workers 7 \
  --runs results/v2rl/pilot/td3_clean_k10/seed_{0,1,2,3,4} results/v2rl/pilot/matd3-hard_min_clean_k10/seed_{0,1,2,3,4} \
         results/v2rl/history_k10/td3-hist_clean_k10/seed_{0,1,2,3,4} \
         results/v2rl/history_k10/matd3-hard_min-hist_clean_k10/seed_{0,1,2,3,4}
.venv/bin/python scripts/v2rl_history_report.py --study results/v2rl/history_k10
.venv/bin/python -m pytest tests/test_v2rl_history.py
```

Outputs are in `results/v2rl/history_k10/report/`:

- **Levels and contrasts:** `arm_levels.csv`, `contrasts.csv`.
- **Outcomes and actor control:** `outcomes_and_compliance.csv`, `actor_control*.csv`, `dose_trajectory.csv`.
- **Adaptation and ablations:** `adaptation_*.csv`, `ablations.csv`.
- **Audit and gradients:** `checkpoint_audit.csv`, `gradient_probe.csv`.
- **Figures:** `frontier.png`, `doses_and_control.png`.
