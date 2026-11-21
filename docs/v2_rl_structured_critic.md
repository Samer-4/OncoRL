# Structured dose-effect critic: offline gate → TD3 and coordinated MATD3, five seeds (κ = 10, 2026-11-16)

**Simulation only.** The patients are synthetic, drawn from published population models. Nothing here is a claim
about real-world dosing safety or efficacy.

## Conclusion

**Offline gate: GO.** The structured critic was tested once on 60 new patients (confirmation cohort 8) against
criteria fixed in advance. It ranked doses correctly with **73.7%** balanced accuracy; the existing critics scored
**53.3%**.

**Online: five seeds of each learner, every seed reported.** The primary endpoint is matched-toxicity tumour control
(adj) on validation patients 100–199, clean observations, best checkpoint. A difference is called only when both the
hierarchical bootstrap and the seed-level t interval exclude 0.

| question | answer | evidence (adj; bootstrap 95% · t 95%) |
|---|---|---|
| Does the structured critic improve TD3? | **Yes, against the original TD3** | A2 − A1 **+0.067** [+0.040, +0.102] · [+0.035, +0.099]; positive in 5/5 seed pairs; also with medium noise (+0.085) and on patients 25–99 (+0.074); at last.pt +0.033, not called |
| Does it improve coordinated MATD3? | **No detectable difference** | C2 − C1 +0.012 [−0.032, +0.045] · [−0.045, +0.069]; seed 2 failed (adj −0.155) |
| Is the benefit the same for both? | **No: TD3 benefited more** (primary and medium-noise views only) | (C2 − C1) − (A2 − A1) −0.055 [−0.107, −0.013] · [−0.108, −0.002]; not called at last.pt or on patients 25–99 |
| Does either beat the ANC-guided titration rule? | **No detectable difference** | A2 − D +0.024 [−0.005, +0.057] · [−0.007, +0.056]; C2 − D −0.004 [−0.082, +0.051] · [−0.109, +0.102] |
| Does the trained critic rank doses better on new patients (cohort 9)? | **TD3 yes; MATD3 not detectably** | balanced accuracy 68.4% vs 48.2% (+20.2 points [+5.6, +34.1] · [+3.8, +34.2]; 5/5 seeds); MATD3 62.8% vs 54.5% (+8.3 [−8.9, +23.3]) |
| Is the directional failure fixed? | **Partly** | lower-is-better recall TD3 73.0% vs 48.6% (not called: one seed fell); MATD3 61.8% vs 62.0%. Gradient direction not detectably better for either. The critic's best-dose pick is still no better than always choosing the highest dose |

**How the better TD3 policies dose.** They front-load near-maximal doses, then add voluntary one-week delays
(3.7 per patient). They give the same cumulative drug (572 vs 543 mg/m²) in 6.8 doses instead of 8.0. Tumour
control rises by 0.084, with no detectable change in days of severe neutropenia (DSN, +0.54).

**The toxicity cost.** More patients have prolonged severe neutropenia (a run of more than 7 days): **14.2% vs
11.0%**, with both intervals excluding 0. Under the rule it is 7.8%. The primary endpoint matches toxicity on DSN
only, so it does not count this.

**Simulator cost.** The counterfactual rollouts used 2.1× (TD3) and 2.3× (MATD3) the total simulator steps of the
original runs. The comparison is at equal episodes and updates, not at equal simulation.

**Answer to the study question.** Explicitly learning patient-specific dose effects partly fixes the critic's
directional failures in TD3. It gives TD3 better matched-toxicity dosing than the original TD3, but not better than the
titration rule. It comes with more prolonged severe neutropenia and about twice the simulation. Coordinated MATD3
shows no detectable benefit.

## Plain-English summary

**What we changed.** Each RL agent has a "critic" that scores doses. Earlier work showed the critics could not tell
when a lower dose would be better. We split the critic into two parts:
- an ordinary part that values the patient's situation;
- a small dose-effect part that learns, for this patient, how the outcome changes with the dose.

The dose-effect part learns from "what if" replays: the same simulated patient, the same moment, a different dose.

**First test: the critic on its own.** On 60 brand-new simulated patients it picked the better of two doses 74% of
the time (53% before). That passed the bar set in advance, so we went on to train agents with it.

**Second test: training agents.** We trained the standard agent (TD3) and the two-agent team (coordinated MATD3) with
the new critic, five times each.
- **TD3** became clearly better than the original TD3 at the same level of toxicity, and about as good as the
  hand-tuned blood-count rule. It was not better than the rule.
- **The two-agent team** did not detectably improve. One of its five runs failed.

**How the improved TD3 doses.** It gives big doses early, then often waits an extra week before the next dose.
Overall it gives about the same amount of drug as before, in fewer, larger doses. That raises tumour control. But
more patients spend over a week in severe neutropenia (14% vs 11%; 8% under the rule), which our main score does not
count.

**The cost.** The "what if" replays doubled the amount of simulation.

## 1. Design (approved 2026-11-16)

**Approved decomposition.** For each of the twin critics:

    Q(s, a) = V(s) + g(s, a) − g(s, a_ref(s)),        V(s) = Qbase(s, a_ref(s))
    g(s, a) = u(s)·a + v(s)·a²,                       (u, v) = W·φ(s) + b

- **Base.** Qbase is the original critic network, with its original seed initialisation.
- **Head input.** φ is the standardised policy observation: 27 features, with mean and SD frozen from the warm-up
  replay observations.
- **Head size.** The head has 56 parameters (2 × (27 + 1)). It is zero-initialised (Q starts flat in dose) and L2
  penalised (1e-3). It has no sign constraint, so a higher dose is never assumed to be better.
- **Reference dose.** a_ref is the last administered dose (observation `last_dose_frac`, gated by `has_dosed`), or
  75 mg/m² before the first dose. It is observation-derived and always feasible.

**Losses.** Each critic is trained independently on:

    L = MSE(Q(s, a), y) / EMA var(y)  +  1.0 · L_cf  +  1e-3 · ‖W‖²

- **Bellman target y.** Unchanged: n = 1, the minimum of the twin target critics, target-policy smoothing, and the
  original discount. The reward is tumour − λ·cost.
- **Counterfactual loss L_cf.** A class-balanced Huber loss (β = 1) on within-state dose pairs.
  - The residual is (ΔQ − ΔG) / SD(ΔG), with ΔG = Δ(G_tumour − λ·G_cost) at the current multiplier.
  - Only material pairs (|ΔG| ≥ 0.005) are used.
  - Lower-is-better and higher-is-better pairs carry equal total weight.
  - V(s) cancels within a state, so L_cf trains only the head.

**Counterfactual data (online).** Collection runs on every fourth training episode.
- **The state.** The training loop snapshots that episode and takes the second administered dose, or with
  probability ½ a later administered dose.
- **Candidate doses.** The policy's own dose d0, d0 ± 5, ± 10, ± 20 mg/m², and 100 mg/m², bounded to [5, 100], with
  duplicates within 0.5 mg/m² removed.
- **Rollout.** Each candidate is requested from a copy of the snapshot. The **current deterministic policy** then
  continues to the end, so the targets are the current policy's continuation values.
- **Storage.** A FIFO store keeps 300 states. Each update draws 32 states, once at least 8 are stored.
- **No leakage.** Counterfactual returns are critic targets only. They never enter an observation, the replay buffer
  or the actor's input.

**Unchanged:**
- the TD3 and sequential-MATD3 actors (architecture and update);
- the twin critics, the discounted objective and n = 1 updates;
- the simulator biology (`src/oncorl/pmx`: no diff against HEAD);
- the reward and the DSN ≤ κ = 10 dual constraint;
- checkpoint selection (validation patients 0–24).

The new configs differ from the saved A1 / C1 run configs only in the agent type, the counterfactual and head fields,
the run name and the output directory.

## 2. Mandatory correctness checks

| # | check | evidence | result |
|---|---|---|---|
| 1 | Decomposition and gradient flow | Tests (`tests/test_v2rl_structured_critic.py`, `tests/test_v2rl_structured_online.py`): Q(s, a_ref) = V(s) exactly; dose differences come from the head alone; dQ/da = u + 2va, analytic and independent of the base; gradients reach both parts; no sign imposed. Online, the counterfactual-loss gradient on the base is float32 rounding only (ratio ~8e-8) | pass |
| 2 | Both critics estimate the correct policy-continuation objective | The TD target equals the original n = 1 target (test). Counterfactual targets are discounted returns of the same objective under the current policy's continuation, from exact snapshot restores (max restore error 3.6e-15 offline, 8.9e-16 in the cohort-9 diagnostic). Offline T9: held-out Bellman ≤ 1.10 × the Bellman-only minimum, and absolute Q RMSE ≤ 1.10 × the existing critic's, for all 10 critics | pass |
| 3 | No future outcomes or hidden biology in observations | The head reads the policy observation layout only (test); a_ref comes from two observation features; counterfactual returns are targets only; actor inputs are unchanged; offline T11 integrity | pass |
| 4 | Logistic comparator, same inputs, patient-disjoint | Offline arm L on the identical confirmation pairs: 76.6% balanced; structured critic 73.7% (T4 requires ≥ L − 5 points) | pass |
| 5 | No memorisation; gains on unseen patients | Offline: 76.4% on its training patients vs 73.7% on new ones (gap 2.7 ≤ 10 points). After online training, on new cohort 9: TD3 68.4% vs 48.2% | pass |
| 6 | Lower-is-better recall, gradient direction, calibration, regret | Offline: lower-is-better recall 64.0%; gradient-direction balanced 68.3%; size inflation 0.66 (existing 7.07); decision regret 0.0080 vs 0.0261 (always-highest 0.0126) | pass (offline) |
| 7 | Patient-specific effects, not a global higher-dose lean | Offline: slope correlation with the true dose effect 0.565 (≥ 0.30); S − A ≥ 0 in every ANC model and timing group; S > A in 10/10 critics. Online: cumulative dose tracks susceptibility more strongly (ρ −0.73 vs −0.57 for TD3; § 6.6) | pass |

**Weaknesses the offline gate already showed:**
- lower-is-better recall was 29.6% at course 2 and 21% in the Friberg ANC model;
- the downward gradient direction was at chance (52%).

**After online training (§ 6.7):**
- the slope correlation fell to 0.26 (TD3) and 0.13 (MATD3);
- gradient-direction accuracy is not detectably better than the originals'.

## 3. Offline gate (pre-registered; confirmation cohort 8, evaluated once)

**Data.**
- Training: cohorts 4–6 (188 patients, cached).
- Development: cohort 7 (32 patients).
- Confirmation: cohort 8 (60 patients).
- Critics: 10 (TD3 n=1 and coordinated MATD3 n=1, seeds 0–4).
- Pairs: 18,077 material pairs.

The criteria T1–T11 were written before cohorts 7 and 8 were simulated. All 11 passed.

| arm | balanced accuracy |
|---|---|
| A: existing critics | 53.3% |
| B: structured, Bellman only | 58.1% |
| **S: structured + counterfactual loss** | **73.7%** (higher-is-better 83.5%, lower-is-better 64.0%) |
| L: logistic comparator | 76.6% |

**Contrasts** (bootstrap 95% · t 95%):

| contrast | difference | intervals |
|---|---|---|
| S − A | +20.4 points | [+15.7, +25.0] · [+16.9, +22.7] |
| S − B | +15.6 points | [+11.6, +19.4] · [+8.5, +21.2] |
| regret A − S | +0.018 | [+0.015, +0.021] |

Script: `scripts/v2rl_structured_critic.py`. Results: `results/v2rl/structured_critic/confirmation_result.json`.
Run time: 538 s.

## 4. Online integration

**Code (additive).**
- `src/oncorl/v2rl/learners.py`: `TD3StructuredLearner` (`td3_struct`) and `SequentialStructuredMATD3Learner`
  (`matd3_seq_struct`).
- `src/oncorl/v2rl/counterfactual.py`: the counterfactual helpers and store.
- `src/oncorl/v2rl/train.py`: a flag-gated counterfactual block.
- Configs: `configs/v2rl/structured_{td3,matd3}_k10.yaml`.

**Checks.**
- After the change, the original TD3 and MATD3 retrain value-identically for 130 episodes (preflight `g1_train`).
- Structured training resumes bit-identically.
- The counterfactual helpers equal the validated offline versions.
- At integration, 86 focused tests passed. At the end of the study the four relevant files still pass
  (39 tests, 38 s).

**Reused baselines.** The baselines are A1 (TD3, `results/v2rl/pilot/td3_clean_k10`) and C1 (coordinated MATD3,
`results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10`).
- **Checkpoints.** All 779 files in the frozen manifest `results/v2rl/bounded_k10/verification/baseline_manifest.json`
  are unchanged, including their 20 checkpoints.
- **Evaluation rows.** Their rows, and the titration rules', are reused read-only from `results/v2rl/bounded_k10/eval`.
  - `episodes.csv` sha256 `63b37a35…3adc0`.
  - `visits.csv.gz` sha256 `6a934f11…7ad2d`.
  - Both were last modified 2026-11-15 22:36–22:37.

## 5. Canary (pre-registered 2026-11-16 02:07; seed 0; 1,000 episodes per learner)

Both canaries passed K1–K8: completion, live gradients, no saturation collapse, non-degenerate dosing, dual not
pinned, at least one feasible selection, no divergence, and working counterfactual machinery. The code and config
hashes were unchanged between registration and the full runs.

| | TD3 + structured | MATD3 + structured |
|---|---|---|
| s / episode | 0.468 | 0.509 |
| feasible selection checkpoints | 2 / 4 | 1 / 4 |
| counterfactual states added | 189 | 216 |
| doses ≥ 99 mg/m² (last.pt, patients 0–24) | 55.2% (original 3.3%) | 49.7% (original 15.2%) |
| held visits | 37.3% | 25.2% |

The max-or-hold pattern was flagged at the canary. It stayed within the registered K4 limits (< 75% and < 50%), so
the full runs went ahead as planned. It persisted (§ 6.4).

## 6. Five-seed comparison

**Arms.** A1 and C1 are the originals (verified checkpoints, evaluation reused). A2 and C2 add the structured critic
(new; seeds 0–4; 3,000 episodes each). D is the tuned titrate-κ10 rule.

**Statistics.** Statistics come from `scripts/v2rl_bounded_stats.py`, unchanged.
- **Endpoint.** adj = tumour control (−log SLD₁₈₉/SLD₀) minus the tuned-titration frontier (κ = 5, 10, 15, 20) at the
  same mean DSN.
- **Bootstrap.** Patients are resampled; seeds are paired within an algorithm family.
- **Seed-level t.** Paired over seeds, or one-sample against the rule.
- **Pre-specification.** The arms, contrasts and interaction were set in `scripts/v2rl_structured_report.py` and
  dry-run on historical runs before any structured run was evaluated.

### 6.1 Primary endpoint (validation 100–199, clean, best.pt)

| arm | tumour control | DSN (days) | adj [bootstrap 95%] | seeds with DSN ≤ 10 |
|---|---|---|---|---|
| A1 TD3 | 0.215 | 9.43 | −0.042 [−0.086, −0.009] | 4/5 |
| C1 coordinated MATD3 | 0.225 | 8.92 | −0.016 [−0.061, +0.023] | 4/5 |
| **A2 TD3 + structured** | **0.300** | 9.97 | **+0.024** [−0.005, +0.057] | 2/5 |
| C2 coordinated MATD3 + structured | 0.263 | 9.70 | −0.004 [−0.082, +0.051] | 4/5 |
| D titrate-κ10 rule | 0.177 | 6.94 | 0 (frontier) | — |

| contrast | adj | bootstrap 95% | t 95% | called |
|---|---|---|---|---|
| **A2 − A1** | **+0.067** | [+0.040, +0.102] | [+0.035, +0.099] | **higher** |
| C2 − C1 | +0.012 | [−0.032, +0.045] | [−0.045, +0.069] | no detectable difference |
| C2 − A2 | −0.028 | [−0.106, +0.026] | [−0.132, +0.075] | no detectable difference |
| A2 − D | +0.024 | [−0.005, +0.057] | [−0.007, +0.056] | no detectable difference |
| C2 − D | −0.004 | [−0.082, +0.051] | [−0.109, +0.102] | no detectable difference |
| C1 − A1 | +0.027 | [−0.020, +0.076] | [−0.035, +0.088] | no detectable difference |
| A1 − D | −0.042 | [−0.086, −0.009] | [−0.089, +0.004] | no detectable difference |
| C1 − D | −0.016 | [−0.061, +0.023] | [−0.072, +0.041] | no detectable difference |
| **(C2 − C1) − (A2 − A1)** | **−0.055** | [−0.107, −0.013] | [−0.108, −0.002] | **lower** |

**Raw components** (bootstrap 95% · t 95%):

| contrast | tumour control | DSN (days) |
|---|---|---|
| A2 − A1 | **+0.084** [+0.058, +0.116] · [+0.052, +0.117] | +0.54 [−0.32, +1.31] · [+0.26, +0.83], not called |
| A2 − D | **+0.122** | **+3.04** |
| C2 − C1 | +0.038 | +0.79 (neither called) |

Against the rule, A2 gains tumour control by using more toxicity. Its adj, which matches on DSN, is not
distinguishable from the rule.

![Tumour control vs DSN](../results/v2rl/structured_critic/online/report/fig_frontier.png)

![Contrasts](../results/v2rl/structured_critic/online/report/fig_contrasts.png)

### 6.2 Every seed (validation 100–199, clean, best.pt)

| seed | A1 adj | A2 adj | C1 adj | C2 adj | A1 DSN | A2 DSN | C1 DSN | C2 DSN |
|---|---|---|---|---|---|---|---|---|
| 0 | −0.104 | +0.006 | −0.008 | +0.032 | 9.84 | 10.30 | 7.91 | 10.23 |
| 1 | −0.027 | +0.028 | +0.018 | +0.032 | 9.21 | 10.06 | 9.26 | 9.97 |
| 2 | −0.043 | +0.013 | −0.090 | **−0.155** | 10.69 | 10.98 | 10.20 | 9.50 |
| 3 | −0.003 | +0.067 | −0.024 | +0.029 | 7.88 | 8.59 | 9.54 | 9.47 |
| 4 | −0.036 | +0.008 | +0.023 | +0.044 | 9.54 | 9.94 | 7.67 | 9.34 |

**TD3 (A2 − A1).** Every seed pair is positive (+0.044 to +0.110). Every A2 seed sits on or above the rule frontier.
Three of five A2 seeds exceed DSN 10 on these patients (10.06–10.98). The budget is enforced on the training and
selection patients.

**MATD3 (C2 − C1).** Positive in 4/5 seed pairs. C2 seed 2 failed:
- tumour control 0.105, with 45.6 voluntary holds per 100 visits;
- its multiplier fell to 0 by the end of training;
- its last.pt under-doses (DSN 5.6, tumour control 0.004).

It is included in every statistic. C2's other four seeds lie at +0.029 to +0.044.

![Every seed](../results/v2rl/structured_critic/online/report/fig_seed_adj.png)

### 6.3 Robustness views (adj; bootstrap 95% · t 95%)

| view | A2 − A1 | C2 − C1 | A2 − D | C2 − D | interaction |
|---|---|---|---|---|---|
| primary (100–199, clean, best) | **+0.067 higher** | +0.012 n.d. | +0.024 n.d. | −0.004 n.d. | **−0.055 lower** |
| medium noise, best | **+0.085 higher** [+0.058, +0.121] · [+0.040, +0.121] | +0.030 n.d. | +0.011 n.d. | −0.022 n.d. | **−0.055 lower** [−0.106, −0.014] · [−0.097, −0.0001] |
| clean, last.pt | +0.033 n.d. [+0.005, +0.067] · [−0.008, +0.075] | +0.020 n.d. | +0.002 n.d. | −0.009 n.d. | −0.012 n.d. |
| patients 25–99, clean, best | **+0.074 higher** [+0.039, +0.115] · [+0.032, +0.115] | +0.027 n.d. | −0.017 n.d. | −0.041 n.d. | −0.047 n.d. [−0.105, +0.007] · [−0.101, +0.013] |

n.d. = no detectable difference. With medium noise the originals fall below the rule (A1 − D −0.074, C1 − D −0.053,
both called lower); A2 and C2 do not. Tables: `results/v2rl/structured_critic/online/report/tables.md`.

### 6.4 What the policies do (validation 100–199, clean, best.pt; mean over seeds)

| | A1 | A2 | C1 | C2 | D |
|---|---|---|---|---|---|
| doses per patient | 7.98 | **6.83** | 7.97 | **7.05** | 8.00 |
| mean administered dose (mg/m²) | 68.1 | **84.2** | 70.4 | **80.4** | 69.3 |
| administered doses ≥ 99 mg/m² | 12.5% | **54.2%** | 21.4% | **48.8%** | 0% |
| voluntary one-week delays per patient | 0.21 | **3.69** | 0.24 | **2.99** | 0 |
| ANC-forced holds per 100 visits | 0.09 | 0.06 | 0.07 | 0.07 | 0.06 |
| cumulative dose (mg/m²) | 543 | 572 | 561 | 567 | 555 |
| individualisation ρ (cumulative dose vs susceptibility) | −0.57 | −0.73 | −0.66 | −0.70 | −0.78 |

A voluntary hold (request < 5 mg/m²) re-schedules the next visit 7 days later.
- **Paired contrasts.** Fewer doses (A2 − A1 −1.15 per patient) and more delays (+3.48) are both called, with both
  intervals excluding 0. The cumulative dose is not detectably different (+28.5 mg/m², bootstrap [−9, +75]).
- **Over time.** The structured policies give 100 / 92 / 86 mg/m² in the first three 21-day windows (A2; rule
  80 / 73 / 69). From day 63 onward they add 0.43–0.88 voluntary delays per patient per window. A held visit is
  re-scheduled 7 days later, so visit numbers are not comparable courses; the windows are.

![Dose and delays by 21-day window](../results/v2rl/structured_critic/online/report/fig_dose_by_window.png)

### 6.5 Secondary toxicity (post hoc; not part of the primary endpoint)

| | A1 | A2 | C1 | C2 | D |
|---|---|---|---|---|---|
| prolonged severe neutropenia (> 7 days), % patients | 11.0 | **14.2** | 11.2 | 13.5 | 7.8 |
| ANC nadir (10⁹/L) | 0.66 | 0.60 | 0.63 | 0.61 | 0.81 |
| longest severe run (days) | 3.00 | 3.39 | 3.12 | 3.34 | 2.44 |

| contrast | prolonged severe neutropenia (bootstrap 95% · t 95%) | other measures |
|---|---|---|
| A2 − A1 | **+3.2 points** [+1.2, +5.9] · [+0.4, +6.0], higher | longest severe run +0.39 days, higher; nadir −0.06, not called |
| C2 − C1 | +2.4 points [+0.4, +4.9] · [−0.7, +5.4], not called | — |
| A2 − D | +6.4 points, higher | — |
| C2 − D | +5.8 points, higher | — |

The originals were also above the rule: A1 − D +3.2 points and C1 − D +3.4 points, both called higher. Table:
`report/secondary_toxicity.csv`.

### 6.6 Subgroups (validation 100–199, clean, best.pt)

**Susceptibility thirds.** These are an analysis label only, never a policy input: each patient's DSN under a fixed
100 mg/m² dose.

| third | cumulative dose A1 / A2 / D | A2 − A1 | C2 − C1 |
|---|---|---|---|
| zero-toxicity (DSN 0 for every arm) | 620 / **727** / 640 | tumour control **+0.119** higher; adj undefined (every rule has DSN 0) | tumour control +0.063 n.d. |
| mid | 555 / 600 / 580 | adj **+0.044** higher; DSN +3.3 higher | adj −0.001 n.d. |
| high | 453 / **386** / 443 | adj **+0.041** higher; DSN −1.7 n.d. | adj −0.007 n.d. |

**ANC models.** A2 − A1 is called higher in Friberg (+0.087), Hansson (+0.069) and Kloft (+0.059). In Ozawa it is
+0.079, not called (t interval includes 0). C2 − C1 is not called in any model.

**Reading.** The structured TD3 individualises more strongly than the original: more drug for tolerant patients and
less for susceptible ones. That is the patient-specific behaviour the head was meant to enable. Table:
`report/subgroups.csv`.

### 6.7 Critic decision quality after online training (new cohort 9; 24 patients; best.pt; diagnostic)

**Method.**
- Each critic is scored on its own policy's states, with counterfactuals under its own continuation.
- The patients are the same for every arm; the pairs are not.
- The structured policies' own doses are often near 100 mg/m², so they have fewer candidate doses above their own:
  1,905–2,083 material pairs vs 3,678–3,767.
- Intervals:
  - hierarchical bootstrap (patients, with seeds paired within family);
  - paired seed-level t (df 4).

| | A1 | A2 | C1 | C2 |
|---|---|---|---|---|
| balanced accuracy | 48.2% | **68.4%** | 54.5% | 62.8% |
| lower-is-better recall | 48.6% | 73.0% | 62.0% | 61.8% |
| higher-is-better recall | 47.9% | 63.7% | 47.0% | 63.7% |
| gradient-direction balanced (states) | 47.8% (130) | 57.5% (50) | 54.0% (131) | 51.8% (51) |
| decision regret of the critic's best-dose pick | 0.046 | 0.013 | 0.044 | 0.029 |
| same, minus always-highest's regret | +0.040 | +0.003 | +0.034 | +0.017 |
| slope correlation with the true dose effect | 0.06 | 0.26 | 0.04 | 0.13 |

Per seed balanced accuracy: A1 .47 .62 .55 .40 .46 · A2 .74 .65 .73 .74 .59 · C1 .44 .56 .51 .50 .59 ·
C2 .63 .63 .71 .64 .49.

| contrast | balanced accuracy | lower-is-better recall | regret, minus always-highest's | gradient direction |
|---|---|---|---|---|
| A2 − A1 | **+20.2 points** [+5.6, +34.1] · [+3.8, +34.2], 5/5 seeds | +24.4 points, n.d. (seed 1 −15) | **−0.037**, called | n.d. |
| C2 − C1 | +8.3 points [−8.9, +23.3] · [−5.1, +25.0], n.d. (seed 4 −9.8) | −0.1 points, n.d. (seed 4 recall 20.8%) | −0.018, n.d. | n.d. |

**Reading.** In TD3 the critic's ranking clearly improved on unseen patients, but its best-dose pick still only
matches always-highest. For A2 that excess is +0.003, with intervals [−0.006, +0.013] · [−0.001, +0.008]. The offline
critic did beat always-highest (0.0080 vs 0.0126). Table: `online/posttrain/critic_quality_ci.csv`.

### 6.8 Training health and simulation budget

**Health.**
- All 10 runs completed 3,000 episodes, with no failures or replacements.
- Every run has a feasible best checkpoint; 4–11 of 12 selection checkpoints were feasible per run.
- λ never exceeded 0.23, so the dual was never pinned.
- No ceiling collapse: the highest 100-episode ceiling share was 0.41–0.57 (originals 0.10–0.49).

**Simulator steps per run** (mean over seeds):

| | training steps | counterfactual steps | total | vs original |
|---|---|---|---|---|
| A1 | 25,203 | — | 25,203 | — |
| A2 | 28,916 | 24,793 (0.86× training) | 53,709 | **2.13×** |
| C1 | 25,288 | — | 25,288 | — |
| C2 | 30,321 | 27,451 (0.91× training) | 57,772 | **2.28×** |

The counterfactual rollouts reuse the training patients (copies of their own episodes); no extra patients are drawn.
The structured runs also take more training steps because each voluntary delay adds a visit.

## 7. Limitations and deviations (disclosed)

1. **Unequal simulation.** The comparison is at equal episodes and updates, not equal simulator steps (2.1–2.3×). No
   equal-budget control was run: that would be an additional experiment. Some original runs selected their best
   checkpoint at episode 2,750 of 3,000, so more training might have helped them.
2. **Toxicity matching is DSN-only.** The structured policies' gain comes with more prolonged severe neutropenia and
   lower nadirs (§ 6.5), which adj does not penalise.
3. **Online learning rate.** The online critic optimiser uses one Adam at the original critic learning rate (3e-4)
   for base and head alike. The offline gate validated base 1e-4 and head 1e-2. This is a deviation from "the exact
   offline method", and it was not tuned. The online head still learned: the highest 100-episode means of |u| and
   |v| were 0.08 and 0.10 at the canary, and 0.08–1.07 and 0.07–1.68 across the full runs.
4. **Guard redefinition.** The offline T9 guard was redefined before the run (held-out Bellman ≤ 1.10 × B's
   minimum), before cohorts 7 and 8 were evaluated.
5. **Canary record.** The canary JSON's `extra_sim_steps_per_training_step` is NaN: my evaluator used a wrong
   column name. The ratios were computed separately (0.90 / 0.995 at the canary). This report computes them correctly
   (§ 6.8).
6. **Reused cohorts.** Validation patients 100–199 and 25–99 have been used in earlier studies' research decisions,
   so they are not pristine. Patients 0–24 select checkpoints. The final 200-patient test cohort was never built or
   accessed.
7. **Post hoc analyses.**
   - The secondary-toxicity table and the dose-by-window view were added after the primary results were seen. They
     are descriptive and select nothing.
   - In the zero-toxicity third adj is undefined, so it is not reported there.
8. **Post-training diagnostic design.** Each arm is scored on its own policy's pairs, and the structured arms have
   fewer pairs and very few gradient states (50 vs 130). Gradient-direction results are therefore not informative.
9. **Behaviour.** The learned schedule (front-loaded maximal doses, then voluntary delays) is a property of this
   simulator and objective. It is reported, not endorsed.

## 8. Wall-clock time (actual)

All runs used one math-library thread per process.

| stage | wall-clock |
|---|---|
| offline experiment and gate (generation 449 s) | 538 s |
| canary (TD3 and MATD3 in parallel) | 527 s |
| full training: 10 runs, 8 in parallel | **5,903 s (98.4 min)** |
| evaluation of A2 / C2: 22,000 episodes, 8 workers | 956 s |
| merge and report | ~10 s |
| post-training critic diagnostic, cohort 9 (504 counterfactual tasks) | 192 s |
| supplement and intervals | 11 s |

Per-run training time depended on contention: 4,068–4,424 s with 8 runs at once; 1,717–1,745 s for the two seed-4
runs once the others had finished. Canary to report took about 2.1 h.

## 9. Integrity review

- **Seeds and cohorts.** Every seed of every arm is reported; none was replaced or excluded. No test-cohort access:
  - evaluation rows are validation patients 25–199 only;
  - the diagnostic used cohort 9;
  - indices 0–9 are now used, so the next fresh cohort is index 10+.
- **Code and baselines unchanged.**
  - The learner, counterfactual, training and config hashes match the canary registration.
  - The 779 baseline-manifest files are unchanged.
  - The simulator biology has no diff.
- **Tests.** The focused tests pass (39 in 38 s).
- **State at the end.** No processes are left running, and nothing was committed, merged or pushed.

## 10. Reproduction and files

    bash scripts/v2rl_structured_online.sh canary          # after canary-register
    PARALLEL=8 bash scripts/v2rl_structured_online.sh full # only after canary_result.json passed
    bash scripts/v2rl_structured_eval.sh                   # evaluate, merge, report, cohort-9 diagnostic
    .venv/bin/python scripts/v2rl_structured_supplement.py # behaviour, windows, subgroups, secondary toxicity, figures
    .venv/bin/python scripts/v2rl_structured_posttrain_ci.py

**Results.** Under `results/v2rl/structured_critic/online/`:
- `td3s_clean_k10/`, `matd3_seqs-adj20_clean_k10/`: the runs;
- `eval/`: merged evaluation;
- `report/`: tables, per-seed tables, behaviour, subgroups, secondary toxicity, figures;
- `posttrain/`: critic quality and intervals;
- `canary_*.json`.

Offline gate: `results/v2rl/structured_critic/`.
