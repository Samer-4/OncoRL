# Critic root cause and fix: diagnosis → one fix → offline gate (κ = 10, 2026-11-16)

**Simulation only.** The patients are synthetic, drawn from published population models. Nothing here is a claim
about real-world dosing.

## Conclusion: NO-GO

The fix (class-balanced counterfactual dose-difference learning with a Bellman anchor) failed the pre-registered
offline gate on fresh patients. **Online TD3/MATD3 training was not run.**

**Remaining root cause** (post-hoc evidence): the critic network memorises the counterfactual comparisons of its
training patients instead of learning the dose response that generalises across patients.

- **The information is there.** A 32-parameter logistic model on the agents' own observations, trained on the same
  data, ranks doses with **74.5%** balanced accuracy on the fresh patients.
- **The corrected critic does not learn it.** It reaches **81%** on its training patients but only **56%** on new
  ones.

## Plain-English summary

We asked why the agents' critics cannot tell when a higher dose helps and when a lower dose is better.

**What the diagnosis found:**
- **Not a bug.** Every part of the value-learning pipeline we checked is correct.
- **Not missing information.** The agents' own observations (blood counts, tumour scans, treatment history) predict
  the better dose about 74–80% of the time, even with a very simple model.
- **The real problem.** The effect of a dose change on the outcome is tiny: about 30 times smaller than the critic's
  ordinary errors in predicting outcomes. Standard learning cannot pick it out.

**The fix and the test:**
- **The fix.** We taught the critic directly from "what if" comparisons, with lower-is-better and higher-is-better
  cases given equal weight.
- **The test.** We checked it on 60 brand-new simulated patients, against thresholds fixed in advance.
- **The result.** The critic stopped leaning one way, but it still picked the better dose only 56% of the time
  (55% before).
- **Why.** It had memorised its training patients (81% on them) rather than learning the general rule.

Because it failed the gate, we stopped before any RL training, as planned.

## 1. Root-cause investigation (Phase 1; cached data only; exploratory)

**Data.**
- 128 cached patients: cohort 4 (48) and cohort 5 (80, including its already-consumed evaluation partition).
- 10 critics: TD3 n=1 and coordinated MATD3 n=1, seeds 0–4, best.pt.
- 36,891 material pairs (|ΔG| ≥ 0.005); 77.7% favour the higher dose.

The script is `scripts/v2rl_critic_diagnosis.py`; outputs are in `results/v2rl/critic_fix/diagnosis/`.

### Ranked diagnosis

| rank | explanation | verdict | key evidence |
|---|---|---|---|
| 1 | **C. Value-learning signal: dose effects are not identifiable by TD** | primary | between-state SD of G 0.95 vs within-state SD 0.034; level correlation 0.28 (RMSE 0.94); slope correlation with truth 0.03 |
| 2 | **A. Imbalanced signal** | compounding | 78% of pairs favour the higher dose. The existing critics lean low; plain difference supervision learns the opposite lean and memorises (70% in-sample vs 55% held-out) |
| 3 | **B. Insufficient observable information** | not the limit | patient-grouped CV: dose-only 59.7%, observations 73.6%, oracle 79.5% balanced |
| 4 | **D. Action support or boundaries** | not supported | accuracy flat across replay coverage (51.8–58.8%, no trend), change size and ANC model; replay actions spread ±24 mg |

### Evidence

**A. What the existing critics do** (Q1, pooled):

| metric | existing critic |
|---|---|
| higher-is-better recall (TPR) | 47.3% |
| lower-is-better recall (TNR) | 62.4% |
| balanced accuracy | **54.9%** |
| says "higher is better" | 45.1% |
| Q2 / min(Q1, Q2) balanced accuracy | 53.5% / 55.3% |
| local gradient direction, balanced (1,335 states) | 51.6% |

The twin choice does not matter.

**State-level decision regret** (return lost against the best candidate dose):

| rule | regret |
|---|---|
| critic argmax | 0.029 |
| policy's own dose | 0.029 |
| uniform random | 0.032 |
| **always the highest candidate** | **0.011** |
| always the lowest candidate | 0.049 |

The existing critics choose no better than chance. The learned policies under-dose relative to their own objective
at single decisions.

**B. Information.** Class-balanced classifiers of sign(ΔG), 5-fold CV grouped by patient:

| features | logistic, balanced (AUC) | MLP, balanced |
|---|---|---|
| dose levels only | 59.7% (0.63) | 60.1% |
| dose + the agent's 27 observations (deployable) | **73.6% (0.83)** | 73.0% |
| + hidden simulator parameters (**oracle**; diagnosis only, never used anywhere else) | 79.5% (0.875) | 76.4% |

Two further tests used the same split the previous difference-trained critic had: train on cohort 4 + cohort-5
train/val, test on cohort-5 eval.
- The logistic model reached **79.8%** pooled across critics, and **77.0%** using each critic's own data (66–88%).
- That critic itself reached **55.0%** on the same patients.

So information and data quantity are not the binding limits.

**C. Value-signal verification:**
- **No defect.** Bellman targets equal the learner's own `update()` targets (test). λ_ckpt is applied per critic. The
  clipped double-Q minimum is used. Target networks soft-update after the policy delay. Replay alignment, reward
  timing and termination pass (preflight Gate 3). Dose transforms are monotone.
- **Continuation policy.** The counterfactual continuation is the deterministic actor, while the critic's target uses
  the smoothed target actor. The smoothing gap shifts levels by 0.015–0.018 (audit F8) and largely cancels in
  within-state differences.
- **The quantity is right, but the action dependence is unresolved:**
  - The dose effect at a state (within-state SD 0.034; median |ΔG| for ±10 mg, 0.0076) is about 1/28 of the
    variation in state value (SD 0.95). That is about 0.1% of the variance.
  - The critics' level predictions correlate 0.28 with realised returns (RMSE 0.94). Their errors are about 28× the
    dose effects they would need to resolve.
  - Their within-state dose slopes are uncorrelated with the true slopes (r = 0.03) and 5.8× too variable.

**D. Where it fails** (existing critic, balanced accuracy):

| subgroup | balanced accuracy |
|---|---|
| course 2 | 50.1% |
| courses 3–4 | 57.6% |
| course 5+ | 58.2% |
| d0 ≥ 90 mg/m² (lower-is-better recall 38%) | 52.1% |
| ANC models | 54.1–55.6% |
| change sizes | 52.4–54.9% |
| replay-coverage quartiles | 51.8–58.8%, not monotone |

The failure is pervasive rather than local.

## 2. The one fix (Phase 2)

**Class-balanced counterfactual dose-difference learning with a Bellman anchor** (`scripts/v2rl_critic_fix.py`).
This is your preferred candidate, and it was selected because the diagnosis supports it: the information is
observable, TD cannot identify the dose effects, and unbalanced supervision learns a lean.

**Per checkpoint** (actors frozen; architecture unchanged):

- **L_bell** is the checkpoint's own Bellman objective, as a frozen-target regression on its own replay buffer (20%
  held out):
  - y = r + d (1 − done) min(Q1′, Q2′)(o′, smoothed target action), with r = tumour − λ_ckpt·cost.
  - It is normalised by Var(y).
- **L_cb** is the class-balanced difference loss, over within-state pairs (i lower dose, j higher) with
  |ΔG| ≥ 0.005:

  L_cb = Σ_ij w_ij · Huber_β=1(((Q_j − Q_i) − (G_j − G_i)) / s)

  - w_ij = 0.5/n_up for higher-is-better pairs and 0.5/n_down for lower-is-better pairs.
  - Immaterial pairs get weight 0.
  - The factual labels ΔG are unchanged.
  - s is the training SD of the material ΔG.
  - The loss is applied to Q1 and Q2.
- **C** minimises L_bell + w·L_cb, with w = ‖∇L_bell‖/‖∇L_cb‖ at initialisation (α = 1; w was 0.06–0.19).
- **B** (value-only control) minimises L_bell alone.

**Shared settings for B and C.** Adam lr 10⁻⁴, 300 steps, anchor minibatch 2048 from the same seeded generator,
gradient clip 10, seed 0.

**Selection.** Every 10 steps, the lowest validation L_cb among steps whose held-out Bellman loss is ≤ 1.10 × its
start. This is identical for B and C.

**Data.** All 128 cached patients: 96 training and 32 validation, patient-disjoint, one patient per ANC model per
block.

## 3. Offline pre-flight (Phase 3)

**Confirmation patients.**
- 60 new patients: cohort index 6, 15 per ANC model.
- Indices 0–5 are already used (population 0–2, audit 3, offline 4–5); the test cohort was never built.
- The protocol, configuration, metrics and the fixed gate G1–G9 were written to `offline_plan.json` before any
  confirmation patient was simulated.
- Simulation: 660 of 660 tasks, no truncation, 0 errors, restore error ≤ 4.4 × 10⁻¹⁶.
- Evaluated once.

| confirmation (60 patients, 10 critics, 17,908 material pairs; 79.9% higher-is-better) | A existing | B value-only | C class-balanced fix |
|---|---|---|---|
| **Balanced accuracy** | 55.0% | 55.3% | **56.1%** |
| Higher-is-better recall / lower-is-better recall | 47.3% / 62.8% | 48.8% / 61.9% | 56.9% / 55.4% |
| Says "higher is better" | 45.2% | 46.7% | 54.4% |
| Local gradient direction | 50.9% | 52.9% | 54.7% |
| Return-difference error: RMSE(ΔQ − ΔG) / size inflation | 0.239 / 6.0× | 0.229 / 5.8× | 0.168 / 4.7× |
| Absolute Q: RMSE / correlation with G | 0.591 / 0.27 | 0.590 / 0.28 | 0.603 / 0.25 |
| Decision regret of the critic's choice | 0.0277 | 0.0275 | 0.0247 |
| Regret, always-highest / always-lowest / policy's own dose | 0.0099 / 0.0486 / 0.0284 | (same) | (same) |
| Lower-is-better recall on increases > 20 mg/m² | 71.4% | 71.1% | 62.5% |
| Critics actually updated | — | 8 of 10 | 10 of 10 |
| Critics with C > A in balanced accuracy | — | — | 7 of 10 |

**Uncertainty.** Patient-cluster paired bootstrap 95% and checkpoint-level paired t 95%, df 9:

| contrast | patient bootstrap | checkpoint t |
|---|---|---|
| balanced accuracy C − A | +1.1 points [−0.7, +3.0] | +0.8 [−1.6, +3.2] |
| balanced accuracy C − B | +0.8 [−1.0, +2.7] | +0.5 [−2.4, +3.4] |
| balanced accuracy B − A | +0.3 [−0.6, +1.2] | +0.3 [−0.8, +1.4] |
| regret A − C (positive favours C) | +0.0030 [+0.0012, +0.0049] | +0.0030 [+0.0003, +0.0057] |
| regret B − C | +0.0028 [+0.0008, +0.0049] | +0.0028 [−0.0008, +0.0065] |

### Gate (fixed before simulation)

| check | requirement | result |
|---|---|---|
| G1 | balanced accuracy C − A and C − B ≥ +5 points, both intervals exclude 0 | **fail** (+1.1, +0.8) |
| G2 | regret C < A and C < B; A − C excludes 0 under both intervals | pass |
| G3 | lower-is-better and higher-is-better recall both ≥ 60% | **fail** (55.4%, 56.9%) |
| G4 | held-out Bellman loss ≤ 1.10× for every critic; absolute RMSE ≤ 1.10× A | pass (max 1.098×; 1.02×) |
| G5 | RMSE(ΔQ − ΔG) ≤ 1.10× A | pass (0.70×) |
| G6 | safety: lower-is-better recall on large increases ≥ A − 5 points | **fail** (62.5% vs 71.4%) |
| G7 | balanced accuracy C − A ≥ 0 in every ANC model and timing group | **fail as implemented**; **pass as registered** (see below) |
| G8 | C > A in ≥ 8 of 10 critics | **fail** (7) |
| G9 | integrity | pass |

**Decision: NO-GO.** It rests on G1, G3, G6 and G8, independently of G7.

**What C did.** It traded lower-is-better recall for higher-is-better recall: the lean moved from 45% to 54% "higher
is better". It did not gain discrimination. Its slightly lower regret comes from choosing higher doses more often,
which also cuts its safety-relevant recall on large increases by 9 points.

## 4. Online RL (Phases 4–5): not run

The offline gate failed, so no RL training was started, as the protocol requires. No extra simulator budget was used
for online learning.

## 5. Post-hoc analyses (after the single evaluation; disclosed; none changes the decision)

| analysis | result |
|---|---|
| G7 as registered | **pass.** C − A by ANC model is +0.1 to +2.2 points; by timing group, +0.1 to +1.2. The implemented filter `str.contains("=")` also matched per-critic names ("n=1"), so G7 was stricter than registered. Fixed in the script after the evaluation. |
| independent recomputation of A and C | identical to the pipeline: A 47.25 / 62.77 / 55.01%; C 56.90 / 55.38 / 56.14%. Metric code and sign conventions verified |
| C on its own training / validation / confirmation patients | **81.4%** (TPR 76%, TNR 87%) / 54.4% / 56.1%: memorisation |
| logistic reference on observations (cached data → fresh confirmation patients) | **74.5%** balanced (TPR 71.7%, TNR 77.3%); per critic 75.8% (71.4–81.8%) |

**Most likely remaining root cause.** Generalisation of the critic network, not information, labels or value-target
correctness.
- Fine-tuning the unchanged two-hidden-layer critic on about 96 patients' counterfactual pairs lets it fit
  state-specific dose slopes, which it memorises.
- A low-capacity model given the same observations and data recovers about 75% on new patients.

**What would address it.** Each option is a new design decision, and none is implemented or launched:
- a structured, low-capacity dose-effect component in the critic (an architecture change);
- far more counterfactual simulation per critic (an explicit simulator budget);
- a dose-response model shared across critics.

The reference classifier shows the information exists. It does not show that a policy using it would beat the
titration rule.

## 6. Independent review (Phase 7)

| check | result |
|---|---|
| original checkpoints byte-identical | 10 of 10 (hashes in `offline_plan.json`) |
| historical experiments not overwritten | 0 of 779 manifest files changed; both cached datasets unchanged |
| test cohort never accessed | only cohort indices 4–6 were drawn; no script references the test cohort; the data module raises for it |
| results verified against saved data | independent recomputation matches (section 5) |
| all seeds inspected | every critic in `confirmation_metrics.csv`; no seed excluded or replaced |
| metric implementations and signs | verified; the G7 filter bug was found and disclosed |
| regression tests | 38 focused tests pass (critic fix, offline critic, difference experiment, bounded learner, integrity) |
| processes | none running; no monitors |
| commits | none (HEAD 7ef2bc3) |

**Engineering correctness vs performance.** The pipeline is correct: exact restores, Bellman targets identical to
the learner's, verified metrics. The negative result is statistical. The fix did not generalise.

## 7. Timings (wall clock)

| phase | time |
|---|---|
| 1. diagnosis on cached data (Q values, support, classifiers, subgroups) | 52 s, plus 1 s for two follow-up checks |
| 3. dry run (mechanics, stand-in data; output deleted) | 8 s |
| 3. confirmation simulation: 60 patients × 10 critics, 8 pinned workers, 2.44 tasks/s | 274 s |
| 3. training B and C for 10 critics | 51 s |
| 3. single evaluation | 2 s |
| post hoc / tests | 2 s / 13 s |
| **total experimental compute** | **about 6.8 min (406 s)** |

## 8. Limitations

- **Phase 1 is exploratory.** It reused consumed partitions for diagnosis only. The fix was not tuned on the
  confirmation data.
- **Only one fix was tested,** with predetermined settings and no sweep. A different weighting α, more regularisation
  or more steps might change C. Trying them would be a new experiment.
- **Partial observability.** The oracle gap (about 6 points) bounds what any observation-only critic can reach.
- **Regret is single-decision.** It is measured for one-step deviations under the critic's own continuation policy.
  "Always highest" having the lowest regret is not evidence that a maximum-dose policy is good.
- **Offline gates are necessary, not sufficient.** Even a passing offline critic would not guarantee better trained
  policies.

## Files

| item | location |
|---|---|
| diagnosis | `scripts/v2rl_critic_diagnosis.py`; `results/v2rl/critic_fix/diagnosis/` (`recalls`, `regret`, `gradient`, `levels`, `information`, `subgroups`, `replay_spread` CSVs; `summary.json`) |
| fix and offline gate | `scripts/v2rl_critic_fix.py`; `results/v2rl/critic_fix/offline/` (`offline_plan.json`, `confirmation_rows.csv.gz`, `generation_meta.json`, `training.csv`, `training_history.csv`, `critics/`, `confirmation_metrics.csv`, `confirmation_result.json`, `posthoc_checks.json`) |
| tests | `tests/test_v2rl_critic_fix.py`, `tests/test_v2rl_offline_critic_diff.py`, `tests/test_v2rl_offline_critic.py` |
| earlier offline reports | `docs/v2_rl_offline_critic_benchmark.md`, `docs/v2_rl_offline_critic_difference.md` |
