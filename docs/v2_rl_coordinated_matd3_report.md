# OncoRL v2: sequential (toxicity-led) coordinated MATD3 at κ = 10, five seeds (research only, exploratory)

> **Erratum notice (added 2026-11-20; the report body below is unchanged).** Intervals in this report are
> hierarchical-bootstrap only. Erratum E2 (`docs/v2_rl_engineering_audit.md` F4) recomputed the main contrasts with
> seed-level Welch t intervals. C − B raw tumour control (+0.060) stays called: t [+0.016, +0.104]. C − B at matched
> toxicity, +0.055 with bootstrap [+0.007, +0.101], is **not** excluded from zero by the t interval [−0.003, +0.113].
> C − A at matched toxicity, +0.027, has t [−0.035, +0.088]: still no demonstrable difference. Under the
> both-intervals rule, the "Better" verdict for C over B therefore rests on raw tumour control, not on the
> matched-toxicity contrast. Details: [`docs/research/errata.md`](research/errata.md), entry E2.

> **Simulation only.** Synthetic patients are drawn from published population models; this is not a clinically
> validated population. The 0–100 mg/m² range and the ±20 mg/m² adjustment bound are experimental design choices,
> not dosing recommendations or safety margins. Nothing here makes a claim about real-world dosing safety or efficacy.

## Answer

**Setting.** Clean observations, best checkpoint, validation patients 100–199, paired patients. 95% intervals
resample patients and each arm's five training seeds. "At matched toxicity" means tumour control (TC) compared at
equal mean days of severe neutropenia (DSN), against the titration-rule frontier.

| question | result |
|---|---|
| Coordinated MATD3 (C) vs hard-min MATD3 with executed-dose critic (B) | **Better.** +0.060 TC [+0.023, +0.101] at essentially the same DSN (+0.15 d [−0.92, +1.22]). At matched toxicity: +0.055 [+0.007, +0.101]. Same sign in every setting, frontier and ANC model. |
| C vs single-agent TD3 (A) | **No demonstrable difference.** +0.010 TC [−0.025, +0.049] at −0.52 d DSN [−1.75, +0.85]. At matched toxicity: +0.027 [−0.024, +0.076]. Point estimates favour C in every setting (+0.001 to +0.033), but every interval includes 0. That is neither superiority nor equivalence. |
| C vs the tuned ANC-titration rule (D) | **Not beaten.** C has more TC (+0.048 [+0.021, +0.081]) but also more DSN (+1.98 d [+0.83, +3.28]). At matched toxicity: −0.016 [−0.064, +0.023]. This is the first learned arm whose interval includes 0, but only in the primary setting. With medium noise, patients 25–99 or the final checkpoint, the gap is −0.030 to −0.080 and excludes 0. It also depends on the frontier slope (−0.048 to +0.016). |

**What happened.**

- **The coordination change works as a mechanism.** In the old MATD3, the oncology actor's dose could cap the
  executed dose without the actor learning from it. It received no gradient in 73% of states and was pinned at the
  dose bound in 66%.
  - In the new design, the toxicity actor sets the dose and the oncology actor adjusts it.
  - Both actors now get a real gradient except where the dose is clipped (22.5% of states).
  - The variant tries high doses about twice as often in patients who look tolerant.
  - The result recovers the whole MATD3 deficit relative to TD3.
- **It does not fix the problem every learner shares: the critics undervalue higher doses.** A pre-registered
  single-visit test raised one dose to 100 mg/m².
  - **Realised effect:** tumour control rose in every subgroup. In patients who tolerate full dose it added no
    severe-neutropenia days.
  - **Critics' prediction:** all three critics predicted a loss in those same patients (−0.23 to −0.35), including the
    new arm's critic.
  - **Consequence:** the coordinated agent therefore still cuts tolerant patients' doses after course 1 (to about
    66 mg/m² from its toxicity actor). It still ends below the simple titration rule once toxicity is matched.

**Recommendation.**

- **Retain the coordinated architecture** as the MATD3 variant of record.
- **Direct the next decision at critic learning** (how the value of higher doses is estimated), not at further
  coordination mechanisms.
- **Treat this five-seed study as exploratory.** Confirming C ≥ TD3 would need a separately approved, larger study.

## 1. Design

| item | setting |
|---|---|
| arms | **A** TD3, `results/v2rl/pilot/td3_clean_k10`. **B** MATD3 hard-min + executed-dose critic, `results/v2rl/pilot/matd3-hard_min-exec_clean_k10`. **C** coordinated MATD3 (new), `results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10`. **D** tuned titrate-κ10 rule (start 80, −20 after any measured ANC < 0.5, floor 25); never re-tuned. All learned arms use seeds 0–4. |
| training (C) | κ = 10 Lagrangian, 3000 episodes, training cohort, 4 ANC models, clean observations. Optimiser, budget, reward, constraint and checkpoint selection (validation patients 0–24) are identical to A and B. The config differs from B's only in `agent.type` and `agent.combiner`. |
| primary | clean, `best.pt`, validation 100–199 × 4 ANC models: 400 paired episodes per policy, identical noise seeds |
| secondary | medium noise; `last.pt`; patients 25–99 (also used in earlier reward-design work and the history study); per ANC model; per susceptibility third |
| endpoint | day-189 TC = −log(SLD189/SLD0) at matched mean DSN |
| matched toxicity | adj = TC − F(DSN), where F is the line through tuned titrate κ10 and κ15 on the same patients, re-estimated in each bootstrap replicate. F(d) is the TC of the randomised mixture of the two rules whose expected DSN is d. Audit in §5.2. |
| uncertainty | hierarchical bootstrap, 2000 replicates (500 per ANC model, 1000 per third). Patients (all four ANC rows together) are resampled once per replicate and shared by every arm and rule; each arm's 5 seeds are resampled independently. |
| test cohort | never built or accessed |

## 2. Pre-experiment verification (before any code change)

**Inspection** (code paths):

| item | where | finding |
|---|---|---|
| observation partitions | `env.py:43-53` | oncology actor: 7 shared + 8 oncology features; toxicity actor: 7 shared + 12 toxicity features; TD3: all 27 |
| critic inputs | `learners.py` `MATD3Learner.critic_input` | `raw_and_min`: (o, a_O, a_X, min); `executed`: (o, min) |
| action scaling | `learners.py` `to_dose` | dose = 50 (a + 1), with a = tanh(·) ∈ [−1, 1] |
| checkpoint selection | `train.py:68-84, 173` | every 250 episodes on validation patients 0–24 × 4 ANC models; keep the best feasible mean TC (mean DSN ≤ κ), else the smallest violation |
| safety holds | `env.py:214-219, 234` | measured visit ANC < 1.5 → no dose; request < 5 mg/m² → hold; re-check after 7 days |

**Reproduction.**

- **Retraining check.** 15 original runs were retrained for 260 episodes with the current code: TD3, executed-critic
  MATD3 and hard-min MATD3, seeds 0–4. Every one matches the stored run value by value: `episodes.csv` (260 rows),
  `updates.csv` (160 rows) and the first selection evaluation.
  - This was done before the change and again after the variant was added
    (`results/v2rl/coordinated_k10/verification/repro_{pre,post}_change.json`).
- **Golden record.** A new record, `tests/data/v2rl_learner_golden.npz`, was written with the original code. It pins
  the initial weights, the weights after six updates, and the greedy and exploratory actions of all five
  pre-existing learner types. All 21 arrays are unchanged.
- **Evaluation.** Recomputed with the modified code and compared value by value with the saved historical
  evaluations (`eval_reproduction.json`):
  - TD3 `best.pt`: 7,000 rows; TD3 `last.pt`: 4,000 rows.
  - Executed-critic MATD3: 4,000 rows.
  - All 16 rules: 1,400 rows each.
- **Tests.** 257 pass (238 existing + 19 new) (`verification/full_test_suite.log`).

## 3. Single-visit dose intervention (pre-registered gate, run before any code change)

**Procedure.**

- **Which dose.** For every validation episode (patients 100–199, clean), the policy's 2nd (or 4th) administered
  dose was replaced by 100 mg/m², if it was below 99.5.
- **What stays fixed.** Patient initial conditions and noise seeds are identical. Everything before that visit is
  identical, and the policy acts as usual afterwards.
- **Critic comparison.** The critic's own prediction for the same change was recorded at the same state.
- **Labels.** The analysis labels are not policy inputs:
  - **Susceptibility third:** DSN under fixed 100 mg/m²; "zero-toxicity" means DSN = 0 even then.
  - **Observable state at the visit:** "tolerant-looking" means all measured ANC draws of the current course were
    ≥ 1.0.
- **Decision rule.** Fixed in advance in `intervention/pre_registration.json`.
  - **H1:** in the zero-toxicity third, ΔTC > 0 (CI excludes 0) and ΔDSN < 0.5 d.
  - **H2:** the critic's predicted ΔQ < 0 while the realised Lagrangian change ΔG > 0.
  - Each must hold in each arm and at each timepoint.
  - An 8-episode smoke test preceded the run; the rule was not changed after it.

**Results.**

| arm | subgroup at the 2nd dose (n) | realised ΔTC | realised ΔDSN (d) | realised ΔG (training λ) | critic ΔQ1 | sign agreement |
|---|---|---|---|---|---|---|
| A TD3 | zero-tox (542) | +0.042 [+0.024, +0.062] | +0.00 | +0.042 [+0.024, +0.062] | −0.231 [−0.370, −0.087] | 35% |
| A TD3 | tolerant-looking (587) | +0.047 [+0.028, +0.067] | +0.33 [+0.03, +0.58] | +0.043 [+0.026, +0.063] | −0.257 [−0.377, −0.125] | 36% |
| A TD3 | high third (658) | +0.061 [+0.041, +0.089] | +2.84 [+1.70, +4.09] | +0.033 [+0.016, +0.055] | −0.345 [−0.555, −0.173] | 43% |
| B MATD3-exec | zero-tox (661) | +0.066 [+0.033, +0.104] | +0.00 | +0.066 [+0.033, +0.104] | −0.345 [−0.615, −0.121] | 30% |
| B MATD3-exec | tolerant-looking (716) | +0.069 [+0.033, +0.109] | +0.31 [+0.09, +0.58] | +0.068 [+0.032, +0.107] | −0.400 [−0.689, −0.156] | 28% |
| B MATD3-exec | high third (633) | +0.063 [+0.042, +0.087] | +3.28 [+1.45, +5.44] | +0.041 [+0.020, +0.062] | −0.266 [−0.456, −0.097] | 41% |
| *C coordinated (after training, diagnostic)* | zero-tox (609) | +0.043 [+0.024, +0.068] | +0.00 | +0.043 [+0.024, +0.068] | −0.225 [−0.427, −0.102] | 33% |
| *C coordinated* | tolerant-looking (611) | +0.048 [+0.027, +0.075] | +0.20 [+0.05, +0.41] | +0.047 [+0.026, +0.074] | −0.245 [−0.481, −0.103] | 36% |
| *C coordinated* | high third (586) | +0.066 [+0.046, +0.089] | +3.44 [+2.46, +4.32] | +0.036 [+0.016, +0.056] | −0.308 [−0.454, −0.159] | 45% |

Full tables, including the 4th-dose timepoint, are in `intervention*/intervention_summary.csv`, and the figure in
`report/intervention.png`.

- **H1 and H2 held in both arms at both timepoints, so training proceeded.** At the 4th dose, ΔTC in the
  zero-toxicity third was +0.012 / +0.023, against critic predictions of −0.040 / −0.034.
- **A higher single dose always raised tumour control.** Its cost was toxicity in the mid and high thirds. At the
  frontier's price of toxicity (0.227 TC per DSN-week), the gain is positive in tolerant-looking states at the 2nd dose
  (A +0.036, B +0.059) and negative in the high third.
- **The benefit is visible in observable states.** At the 2nd dose, 77% of zero-toxicity patients already looked
  tolerant, and 71% of tolerant-looking states belonged to zero-toxicity patients. So the benefit is largely
  observable at the visit, not only in hindsight.

## 4. The coordinated variant (C)

`agent.type = matd3_seq` (`SequentialMATD3Learner`; config `configs/v2rl/coordinated_k10.yaml`; launcher
`scripts/v2rl_coordinated_k10.sh`). The original MATD3 behaviour is unchanged (golden record, §2). Details are in
`docs/v2_rl_architecture.md` §5a.

| step | definition |
|---|---|
| toxicity actor (shared + toxicity features) | a_X = π_X(o_X), D_tox = 50 (a_X + 1) ∈ [0, 100] |
| oncology actor (shared + oncology features + D_tox/100) | a_O = π_O(o_O, D_tox/100), ΔD = 20 a_O ∈ [−20, +20] |
| request | D_req = clip(D_tox + ΔD, 0, 100), i.e. m = clamp(a_X + 0.4 a_O, −1, 1) |
| environment (unchanged) | measured visit ANC < 1.5 → no dose; D_req < 5 → hold |
| critics | twin Q_i(o_joint, m): only the executed request enters. No proposal, no future or hidden state. |

**Actor loss.**

- **Update step.** One joint Adam step every 2 critic updates, with critic 1 frozen. D_tox is not detached.
- **Loss.** L = − mean Q₁(o, m(o)). With Q_m = ∂Q₁/∂m and I = 1[|a_X + 0.4 a_O| < 1]:
  - **Oncology:** ∂L/∂θ_O = − Q_m · I · 0.4 · ∂a_O/∂θ_O.
  - **Toxicity:** ∂L/∂θ_X = − Q_m · I · (1 + 0.4 ∂a_O/∂a_X) · ∂a_X/∂θ_X. This is the direct path plus the path
    through the oncology actor's response.
- **Zero gradients.** Both gradients are exactly 0 while the request is clipped. Holds act after the request, and
  critic gradients in hold states are reported, not masked (as for A and B).
- **Targets.** min_i Q′_i(o′, m′), with the target actors acting sequentially: smoothing noise is applied to a_X′
  before the target oncology actor sees it.
- **Exploration.** N(0, 0.15²) on a_X, then the oncology actor sees the noisy proposal, then N(0, 0.15²) on a_O.

**Information.** The two actors together see the same 27 patient features as TD3, plus D_tox, which is itself a
function of the toxicity features.

**Tests.** 19 new tests (`tests/test_v2rl_coordinated.py`) cover:

- composition values, and gradients in the interior and under clipping;
- autograd against finite differences for both pathways, and zero gradient under full clipping;
- conditioning on the actual noisy proposal, and sequential target smoothing;
- forced-ANC and minimum-dose holds after the composed request;
- checkpoint identity, a training smoke test, and the golden record.

## 5. Results

### 5.1 Primary comparison (clean, best.pt, patients 100–199)

| arm | TC | DSN (d) | adj (matched toxicity) | seeds with mean DSN ≤ κ | % episodes DSN > κ | cumulative dose (mg/m²) |
|---|---|---|---|---|---|---|
| A TD3 | 0.215 | 9.43 | −0.042 [−0.085, −0.006] | 4/5 | 34.3 | 543 |
| B MATD3 hard-min (exec) | 0.165 | 8.77 | −0.071 [−0.107, −0.035] | 5/5 | 32.4 | 525 |
| **C coordinated MATD3** | **0.225** | **8.92** | **−0.016 [−0.064, +0.023]** | 4/5 | 34.5 | 561 |
| D titrate-κ10 rule | 0.177 | 6.94 | 0 (frontier) | – | 23.0 | 555 |

| contrast | ΔTC | ΔDSN (d) | Δadj (matched toxicity) |
|---|---|---|---|
| **P1** C − B | **+0.060 [+0.023, +0.101]** | +0.15 [−0.92, +1.22] | **+0.055 [+0.007, +0.101]** |
| **P2** C − A | +0.010 [−0.025, +0.049] | −0.52 [−1.75, +0.85] | +0.027 [−0.024, +0.076] |
| **P3** C − D | +0.048 [+0.021, +0.081] | +1.98 [+0.83, +3.28] | −0.016 [−0.064, +0.023] |
| ref B − A | −0.050 [−0.093, −0.011] | −0.67 [−1.69, +0.61] | −0.028 [−0.070, +0.013] |

The A and B levels reproduce the κ = 10 report: TD3 adj −0.042, executed-critic MATD3 −0.071.

- **Seed spread.** Seed-level TC: C 0.193–0.270 (SD 0.031), A 0.167–0.255 (SD 0.032), B 0.145–0.214 (SD 0.029).
- **C against TD3.** C beats TD3 on both TC and DSN in point estimates. Neither difference is statistically
  supported.

![frontier](../results/v2rl/coordinated_k10/report/frontier.png)

### 5.2 Audit of the frontier interpolation

- **The linear frontier is achievable.** Each point on it is the expected outcome of randomising patients between two
  deterministic rules.
- **It is close to the rule family's true frontier.** On training patients (`study_k10/tuning_table.csv`),
  intermediate titration rules lie at most +0.013 TC above the κ10–κ15 line. The line is therefore close to, and
  slightly kinder to the agents than, the frontier of the rule family.
- **Alternative frontiers (primary setting):**

| | titration (primary) | time-only taper κ10–κ15 | fixed dose κ10–κ15 | titration, slope ×0.5 | titration, slope ×1.5 |
|---|---|---|---|---|---|
| P1 C − B | +0.055 [+0.007, +0.101] | +0.056 [+0.014, +0.097] | +0.056 [+0.014, +0.098] | +0.057 [+0.017, +0.093] | +0.053 [−0.007, +0.115] |
| P2 C − A | +0.027 [−0.024, +0.076] | +0.022 [−0.019, +0.066] | +0.022 [−0.020, +0.066] | +0.018 [−0.021, +0.057] | +0.035 [−0.026, +0.099] |
| P3 C − D | −0.016 [−0.064, +0.023] | +0.002 [−0.038, +0.034] | +0.001 [−0.039, +0.033] | +0.016 [−0.016, +0.043] | −0.048 [−0.118, +0.007] |

- **P1 does not depend on the interpolation.** C has more TC at essentially the same DSN.
- **P3 does depend on it.** C sits 2 days of DSN above the rule, so the conclusion about the rule rests on the
  frontier's slope and is not robust.

### 5.3 Robustness: medium noise, patients 25–99, final checkpoint

Δadj (matched toxicity). Raw ΔTC and ΔDSN are in `report/levels_and_contrasts.csv`.

| setting | P1 C − B | P2 C − A | P3 C − D |
|---|---|---|---|
| **100–199, clean, best (primary)** | +0.055 [+0.007, +0.101] | +0.027 [−0.024, +0.076] | −0.016 [−0.064, +0.023] |
| 100–199, medium, best | +0.041 [−0.006, +0.086] | +0.021 [−0.024, +0.067] | −0.053 [−0.095, −0.021] |
| 25–99, clean, best | +0.035 [−0.020, +0.080] | +0.023 [−0.022, +0.068] | −0.068 [−0.120, −0.027] |
| 25–99, medium, best | +0.035 [−0.016, +0.078] | +0.033 [−0.005, +0.070] | −0.080 [−0.119, −0.045] |
| 100–199, clean, **last** | +0.060 [+0.026, +0.094] | +0.001 [−0.030, +0.032] | −0.030 [−0.065, −0.001] |
| 100–199, medium, last | +0.048 [+0.021, +0.076] | +0.006 [−0.019, +0.031] | −0.057 [−0.084, −0.031] |

- **P1 holds up everywhere.** Raw ΔTC for C − B excludes 0 in all six settings (+0.060 to +0.072), with ΔDSN
  intervals that include 0.
- **P2 is a consistent non-difference.** Raw ΔTC for C − A is +0.006 to +0.016 (all intervals include 0), with ΔDSN
  −0.55 to +0.43.
- **The rule stays ahead outside the primary setting.**

### 5.4 By ANC model (secondary, uncorrected)

- **P1:** Δadj is positive in all 16 model × setting cells (+0.022 to +0.085). The interval excludes 0 in 4 of them:
  - clean 100–199: Hansson +0.047, Kloft +0.048, Ozawa +0.085;
  - medium 100–199: Kloft +0.045.
- **P2:** positive in all 16 cells (+0.017 to +0.047), and no interval excludes 0.
- **P3:** negative in 15 of 16 cells. The exception is Ozawa, clean 100–199: +0.048 [+0.000, +0.109].

### 5.5 Susceptibility thirds and the tolerant subgroup (clean, patients 100–199; labels never used as inputs)

| third | A TD3: TC / DSN / dose | B MATD3-exec | C coordinated | D titrate-κ10 |
|---|---|---|---|---|
| zero-toxicity | 0.197 / 0 / 620 | 0.153 / 0 / 600 | **0.216 / 0 / 656** | 0.170 / 0 / 640 |
| mid | 0.189 / 5.6 / 555 | 0.134 / 4.9 / 532 | 0.206 / 6.0 / 579 | 0.159 / 2.6 / 580 |
| high | 0.259 / 22.7 / 453 | 0.209 / 21.5 / 443 | 0.254 / 20.8 / 449 | 0.203 / 18.2 / 443 |

**Tolerant patients.** C gives more useful dose than the comparators without adding severe neutropenia (DSN is 0 for
every policy in this third):

| contrast | cumulative dose (mg/m²) | ΔTC |
|---|---|---|
| C − B | +55 [−21, +136] | +0.063 [−0.002, +0.126] |
| C − A | +35 [−7, +73] | +0.019 [−0.024, +0.067] |
| C − D | +16 [−12, +39] | +0.046 [+0.016, +0.086] |

- **C still under-doses these patients.** Fixed 100 mg/m² gives every patient in this third 800 mg/m² and TC 0.33 at
  zero DSN.
- **High-risk exceedance is unchanged.** In the high third, 84–85% of episodes exceed κ for every learned arm (A 85.4%,
  B 83.9%, C 84.1%; titration rule 63.9%). As the earlier diagnostics found, this is largely a property of the
  pooled-mean constraint.

### 5.6 Dosing behaviour and the two actors' recommendations (clean; `report/coordinated_actor_recommendations*.csv`)

![doses](../results/v2rl/coordinated_k10/report/dose_by_course.png)

| C, by course | zero-toxicity: D_tox / ΔD / request | high third: D_tox / ΔD / request |
|---|---|---|
| 1 | 92 / +8.0 / 90 (60% clipped at 100) | 89 / +8.0 / 88 |
| 2 | 66 / +7.4 / 74 (oncology raises 75%) | 57 / +0.3 / 58 |
| 3 | 69 / +6.7 / 74 | 49 / −0.6 / 50 |
| 4–6 | 82–85 / +1 to +4 / 84 | 57–58 / −7.5 to −8.4 / 49–50 |
| 8 | 82 / −3.6 / 76 | 49 / −10.1 / 39 (oncology lowers 79%) |

**How the oncology actor adjusts.**

- **Up versus down.** It raises the toxicity proposal in 49% of visits and lowers it in 51%. The mean |ΔD| is 14.5
  mg/m², and the adjustment is at its ±20 bound in 21% of visits.
- **Timing.** It raises early and in tolerant patients, and lowers late and in high-risk patients.
- **Clipping.** Requests are clipped at 100 in 20% of visits and at 0 in 2.5%.
- **Response to the proposal.** On average it amplifies the toxicity proposal: ∂ΔD/∂D_tox = +0.36 mg per mg
  (10th–90th percentile −0.05 to +1.06). The proposal's total effect on the request is therefore ×1.36, and is
  negative in < 1% of states.

**Remaining under-dosing comes from the toxicity actor.** It still cuts tolerant patients from about 92 to about 66
mg/m² at course 2. The oncology actor offsets about +7, so the course-2 dose is 74 (TD3 74.5, rule 80).

**Holds and delays.** Requested holds per episode are C 0.24, B 0.23 and A 0.21.

- **Where C's holds come from.** In 63% of C's holds (297 of 475), the oncology actor's −20 adjustment pulled a
  positive toxicity proposal below 5 mg/m². They are concentrated in high-risk patients and seed 0.
- **Early-course holds are higher in high-risk patients.** C holds 12–19% of high-risk visits at courses 2–3,
  against 5–7% for TD3.
- **Day-0 delays are rare.** C delays the first dose in 0.6–2.4% of episodes, against 6–9% for TD3 and 0% for B
  (`report/early_delays.csv`).

### 5.7 Gradients, saturation and dose sensitivity (`probe/`; clean validation states, best.pt)

| | A TD3 | B MATD3-exec | C coordinated |
|---|---|---|---|
| critic \|∂Q/∂dose\| per +10 mg/m² | 0.084 | 0.070 | 0.076 |
| oncology actor gradient exactly 0 | – | 73% (not binding) | **22.5%** (request clipped) |
| toxicity actor gradient exactly 0 | – | 25% | 22.5% |
| oncology actor saturated (\|a\| > 0.99) | – | 66% | 21.5% (adjustment at ±20) |
| toxicity actor saturated | – | 23% | 1.1% |
| mean \|actor gradient\| per 10 mg, oncology / toxicity | – | 0.015 / 0.055 | 0.021 / 0.077 |
| critic ΔQ(100 mg − own dose), zero-toxicity third after course 1 | −0.136 | −0.135 | −0.072 |
| critic ΔQ for ±10 mg, same states | −0.024 / −0.024 | −0.012 / −0.013 | −0.017 / −0.016 |
| training states with ≥ 95 mg/m² among tolerant-looking states (replay) | 16.4% | 11.8% | **23.8%** |

- **Hold states are diagnosed, not masked.** In forced-hold states the true value of the request is flat. The
  critics still show |∂Q/∂dose| of 0.10–0.13 per 10 mg there, but these states are rare: 2–3 per seed on validation.
- **Training-replay values agree** (`gradients_replay_last.csv`). C's oncology gradient is zero in 23% of states,
  against 67% for B.

### 5.8 Compliance, best versus final checkpoint, training dynamics

**Compliance** (seeds with mean DSN ≤ κ, of 5):

| | A | B | C |
|---|---|---|---|
| clean 100–199 | 4 | 5 | 4 (seed 2: 10.2 d) |
| medium 100–199 | 2 | 5 | 2 |
| clean 25–99 | 4 | 5 | 4 |
| medium 25–99 | 1 | 5 | 1 |

- **By ANC model** (clean, mean over seeds): C 4.8 (Friberg), 10.8 (Hansson), 12.2 (Kloft), 7.9 (Ozawa); TD3 5.1,
  11.1, 13.2, 8.3. The constraint is pooled across models, as in every κ = 10 run.
- **Best versus final checkpoint (adj):**

| | best | final |
|---|---|---|
| C | −0.016 | −0.030 |
| A | −0.042 | −0.031 |
| B | −0.071 | −0.090 |

  At the final checkpoint, C − A is +0.001 [−0.030, +0.032].
- **Training dynamics** (`report/training_dynamics.*`): similar constraint behaviour in all arms.

| | A | B | C |
|---|---|---|---|
| median λ, episodes 1500+ | 0.055 | 0.055 | 0.074 |
| training DSN | ≈ κ | ≈ κ | ≈ κ |
| feasible selection checks (of 12) | 6–11 | 3–10 | 6–10 |
| training TC (exploring policy) | 0.242 | 0.199 | 0.261 |

  C's best episodes: 749, 2749, 1999, 2499, 1749.

## 6. Why C did not clearly beat TD3 or the rule

| candidate | evidence | assessment |
|---|---|---|
| **Critics value higher doses incorrectly** | In all three arms, one dose raised to 100 mg/m² increases TC in every subgroup and adds no DSN in the zero-toxicity third. All three critics predict a loss there: −0.23 / −0.35 / −0.23. C's critic still rates 100 mg/m² below its own dose (−0.072), and its toxicity actor still cuts tolerant patients to about 66 mg/m² at course 2. | **Dominant; supported by evidence.** Shared by TD3, the old MATD3 and C. |
| Poor credit assignment between actors | In C, both actors receive the chain-rule gradient in 77.5% of states (B's oncology actor: 27%). The toxicity effect multiplier is 1.36 and negative in < 1% of states. No proposal enters the critic. Residual: 63% of C's holds are caused by the coordination, in high-risk patients. | **Largely resolved** relative to B; a minor residual. |
| Too little exploration of beneficial doses | C tries ≥ 95 mg/m² in 24% of tolerant-looking training states (A 16%, B 12%), yet its critic still undervalues them. | **Not the binding constraint;** evidence against it. |
| Too many early delays | C rarely delays the first dose (0.6–2.4%, against TD3 6–9%), but holds more often in high-risk patients at courses 2–3 (12–19% against 5–7%). | **Minor.** Specific to C in high-risk patients. |
| Unstable constraint optimisation | λ, training DSN, feasibility and best-checkpoint behaviour are similar to A and B. 4 of 5 seeds are compliant on clean observations. | **Not supported.** |
| Too little information about each patient's sensitivity | Tolerant patients are identifiable from the toxicity inputs (AUC 0.93, earlier diagnostics), and the oncology actor now sees D_tox. Nadirs that no lab draw catches (23–27% of severe courses) limit every policy equally. | **Not dominant** for the remaining gap; the hidden-nadir effect is a hypothesis-level limit. |

**Evidence versus hypothesis.**

- **Measured directly:** that the critics misjudge single-visit dose changes. It was measured with an intervention on
  every arm's own checkpoints.
- **Inferred, not shown:** that this error is what keeps C below the rule. That is consistent with the dosing pattern,
  but a critic-side experiment would be needed to show it.

## 7. Recommendation

1. **Retain the coordinated architecture.** It is the MATD3 variant of record: it removes the MATD3-specific deficit
   (+0.055 against the executed-critic MATD3 at matched toxicity) and is at least on par with TD3 in this five-seed
   study.
2. **Next research decision: critic learning, holding both architectures fixed.** The supported failure is the
   critics' undervaluation of higher doses. These are candidates for a separately approved, single-mechanism study;
   none has been implemented:
   - Monte-Carlo or n-step return targets. Episodes have only about 8 decisions and γ = 1.
   - Less pessimistic targets than the twin-critic minimum.
   - Ensemble critics with uncertainty.
   The pre-registered single-visit intervention gives a cheap, direct calibration metric for any such change.
3. **Do not invest in further coordination mechanisms until critic valuation improves.**
4. **A confirmatory C vs TD3 study would need many more seeds.** The observed difference is about +0.01–0.03 TC;
   with between-seed SD of about 0.03, five seeds per arm can resolve only about 0.07. Expanding seeds requires a
   separate decision.

## 8. Limitations

- **Exploratory only.** There are five seeds per arm. Intervals that cross 0 (C vs TD3) are not evidence of
  equivalence or of no effect.
- **Fixed design choices.** R = 20 mg/m², sequential smoothing and exploration were fixed in advance and not tuned.
  Other choices could behave differently.
- **Patients 25–99 are not untouched.** They were used in earlier reward-design work (constant-dose schedules) and as
  the history study's confirmation set.
- **The rule comparison depends on the frontier.** Matched-toxicity comparisons with the rule depend on its slope
  (§5.2). The raw contrasts are reported alongside.
- **Medium noise is off-distribution.** All arms were trained on clean observations, and the missingness inputs are
  untrained (architecture doc §3b).
- **The intervention measures one-visit deviations from each policy.** It does not identify the optimal dose.

## 9. Reproduce

```bash
.venv/bin/python scripts/v2rl_coordinated.py repro --episodes 260 --out <dir> \
    --runs results/v2rl/pilot/{td3_clean_k10,matd3-hard_min-exec_clean_k10,matd3-hard_min_clean_k10}/seed_{0,1,2,3,4}
.venv/bin/python scripts/v2rl_coordinated.py intervene --out results/v2rl/coordinated_k10/intervention \
    --runs "A TD3=results/v2rl/pilot/td3_clean_k10/seed_0" ...   # 5 seeds each of A and B
PARALLEL=5 bash scripts/v2rl_coordinated_k10.sh                     # trains C, seeds 0-4
.venv/bin/python scripts/v2rl_coordinated.py evaluate --part rules  --out results/v2rl/coordinated_k10/eval_parts/rules --runs <any>
.venv/bin/python scripts/v2rl_coordinated.py evaluate --part agents --out results/v2rl/coordinated_k10/eval_parts/agents \
    --runs results/v2rl/pilot/td3_clean_k10/seed_{0..4} results/v2rl/pilot/matd3-hard_min-exec_clean_k10/seed_{0..4} \
           results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_{0..4}
.venv/bin/python scripts/v2rl_coordinated.py merge --parts results/v2rl/coordinated_k10/eval_parts/{agents,rules} \
    --out results/v2rl/coordinated_k10/eval
.venv/bin/python scripts/v2rl_coordinated.py verify --eval results/v2rl/coordinated_k10/eval --out results/v2rl/coordinated_k10/verification
.venv/bin/python scripts/v2rl_coordinated.py probe --eval results/v2rl/coordinated_k10/eval --out results/v2rl/coordinated_k10/probe --runs <15 runs>
.venv/bin/python scripts/v2rl_coordinated_report.py --eval results/v2rl/coordinated_k10/eval --out results/v2rl/coordinated_k10/report \
    --intervention results/v2rl/coordinated_k10/intervention results/v2rl/coordinated_k10/intervention_coordinated
```

**Process notes.**

- **Training launch.** The first training launch used the system interpreter and failed at import, before any
  training started. It was relaunched with the project virtualenv.
- **Script fixes.** A `selection.csv` comparison artefact in the reproduction script, and a variable-shadowing bug in
  `verify`, were fixed before their results were used.
- **Nothing was committed or merged.** No previous result was overwritten.
