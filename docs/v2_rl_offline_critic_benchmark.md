# Offline critic benchmark and pairwise-ranking pilot (κ = 10, 2026-11-15/16)

**Simulation only.** The patients are synthetic, drawn from published population models. Nothing here is a claim
about real-world dosing. No RL agent was trained; actors and checkpoints were only read.

**Follow-up:** `docs/v2_rl_offline_critic_difference.md` reports the final difference-focused experiment. Its
pre-registered verdict is GO, but the gain is a corrected dose lean, not discrimination.

## Recommendation: C. INCONCLUSIVE

**The question:** can the critic reliably tell a better chemotherapy dose from a worse one?

**The answer: not yet.**

- **Existing critics are at chance.** On new patients they rank dose pairs correctly 49% of the time.
- **They get worse on the clear-cut cases.** Accuracy falls to 48% when the true difference is large.
- **The ranking-trained candidate does a little better on held-out patients: 54%.** That gain is not established
  under the project's standard calling rule. It also comes from only 4 of the 10 critics; the training procedure
  left the other 6 unchanged.

**The registered rule says GO; I am not following it.** The decision rule I registered before generation
(`plan.json`) returns **A. GO**: all six checks G1–G6 pass. The reason I don't follow it is set out in section 6.
Briefly:

- The registered G1 used only the patient bootstrap. The project's standing rule, adopted after erratum E2, calls a
  difference only if the seed-level interval also excludes zero.
- At the checkpoint level the gain is +5.4 points, with a t interval of [−0.7, +11.5]. This was computed post hoc.

| Metric (held-out patients) | Existing critic | Offline candidate |
|---|---|---|
| Pairwise ranking accuracy (material pairs, \|ΔG\| ≥ 0.005) | 49.1% [46.4, 51.7] | 54.4% [51.9, 56.9] |
| Local gradient accuracy (sign of ∂Q1/∂dose vs ±5 mg/m² central difference) | 47.3% | 50.1% |
| Q-value calibration error (RMSE of ΔQ1 − ΔG, change from the policy's own dose) | 0.238 (ΔQ 6.1× too large) | 0.233 (6.2× too large) |
| Large-dose ranking accuracy (increase to 100 mg/m²) | 43.9% | 49.8% |
| Evaluation patients | 24 held-out; 10 critics (TD3 n=1 and coordinated MATD3 n=1, seeds 0–4); 6,963 material pairs | same |
| Runtime | 6.4 min of experimental compute in total: generation 336 s, analysis 26 s, post hoc 3 s, tests and timing 16 s | (included) |

Brackets are 95% patient-cluster bootstrap intervals. The change in ranking accuracy is +5.3 points, with a patient
bootstrap interval of [+3.6, +7.0] and a checkpoint-level t interval of [−0.7, +11.5] (post hoc).

## 1. What was reused (phase 1)

- **Counterfactual method.** `scripts/v2rl_audit.py deviations` is the audit F1 code. It defines the exact
  objective (tumour log-kill − λ_ckpt · DSN/7, undiscounted) and the dose-intervention idea. `_Override` in
  `scripts/v2rl_coordinated.py` is its full-replay intervention; it is used here as the reference implementation in
  the unit test.
- **Critic inputs.** `critic_values` defines each learner's critic input. Both critics take (27 observation
  features, normalised dose d/50 − 1). TD3 takes its action directly; coordinated MATD3 takes the executed request.
- **Simulator and policy.** `DosingEnv`, `EpisodeKey`, `AgentPolicy` and `FixedDose` are used unchanged.
- **Patient draws.** The audit cohort's draw-and-validate pattern is reused, with a new cohort index.
- **Why no existing dataset was reused.** F1's deviation rows cover validation patients 100–199, which are reporting
  patients. They have one state per episode and no ±5 or later-cycle changes. They are not an untouched development
  set.

## 2. Benchmark (phase 2)

**Patients.**
- 120 new synthetic patients were drawn from `population.draw_patient(20261112, "offline_critic", cohort_index=4)`.
- Index 4 is used by neither the population module (train 0, validation 1, held-out test 2) nor the consumed audit
  cohort (3). The test cohort was never built.
- Patient i is simulated under ANC model `ANC_SETS[i % 4]`, with clean observations as in training.

**Split, fixed in advance.**
- In each block of 8 patients, 4 are dev and 4 are eval, one per ANC model each.
- Every 4th dev block is inner-validation, used for early stopping. Eval patients were never used for any choice.

**Decision states and doses.**
- For each critic's own frozen actor (best.pt), the deterministic policy was rolled out once.
- Decision states: the 2nd administered dose (course 2) and one later administered dose, chosen by a fixed
  per-patient draw.
- At each state the whole environment was snapshotted with `copy.deepcopy`: simulator state and every random stream.
- Doses compared: the policy's own d0, d0 ± 5, ± 10, ± 20 and 100 mg/m², bounded to [5, 100].
- Each dose was applied to a fresh copy of the snapshot, and the same frozen policy continued to the end of
  treatment.

**Target.** G = Σ_t Π_{k<t} d_k (tumour_t − λ_ckpt · cost_t). This is the critic's exact training objective from that
visit on: per-transition discount d_k = 1 (γ_per_cycle = 1), λ frozen at the checkpoint, no bootstrap at the horizon,
holds exactly as in training. Tumour control alone is never used as a proxy.

**Mismatches to know about:**
- The critics were trained toward a target policy with smoothing noise and a clipped double-Q minimum, under a λ
  that drifted during training. The benchmark continuation is the deployed deterministic actor at λ_ckpt (audit F8
  measured the smoothing gap).
- The critic sees observations only, not the hidden patient parameters, so some ranking error is irreducible.

**Integrity:**
- Restore error ≤ 8.9 × 10⁻¹⁶. The policy's own dose re-run from the snapshot reproduces the original trajectory.
- The forced dose was administered exactly in every case: 0 mismatches, 0 holds.
- A unit test shows snapshot-restore equals full replay to below 10⁻¹².
- The 10 checkpoints are byte-identical to the hashes in `plan.json`.

**Truncation, applied under the predetermined rule.**
- Generation hit its 330 s budget after 533 of 1,320 tasks. Only complete 8-patient blocks were kept.
- **Result: 48 patients** (24 dev, 24 eval; 6 per ANC model per split), 960 decision states and 6,669
  counterfactual rollouts.
- Cause: parallel tasks ran about 3× slower than the single-process timing benchmark. I did not pin numpy/BLAS
  threads per worker, which the training launcher does.
- Nothing was regenerated.

## 3. How good are the existing critics? (phase 3)

The existing critics have never seen any of these patients, so dev and eval are both out-of-sample for them.

| Existing critics (Q1) | dev (24 patients) | eval (24 patients) |
|---|---|---|
| A. Pairwise ranking accuracy, material pairs | 50.8% | 49.1% |
| A. Pairwise ranking accuracy, all pairs | 49.2% | 49.6% |
| B. Local gradient accuracy | 49.9% (415 states) | 47.3% (427 states) |
| C. Predicted changes vs true changes: inflation of \|ΔQ\| | 7.6× | 6.1× |
| C. Slope of ΔG on ΔQ / correlation | −0.02 / −0.16 | −0.02 / −0.10 |
| Material pairs where the higher dose is truly better | 75% | 81% |
| Material pairs where the critic prefers the higher dose | 44% | 46% |

**D. By dose change** (eval, change from the policy's own dose):

| change | accuracy |
|---|---|
| ±5 | 48.2% |
| ±10–20 | 52.8% |
| increase to 100 | 43.9% |

**Against the size of the true difference** (eval, post hoc):

| true difference \|ΔG\| | accuracy |
|---|---|
| > 0 | 49.6% |
| ≥ 0.005 | 49.1% |
| ≥ 0.02 | 48.5% |
| ≥ 0.05 | 47.7% |

The simulator is deterministic (restore error ~10⁻¹⁶), so simulation noise is zero. The thresholds are about
materiality, not noise.

**E. By subgroup** (eval):

| subgroup | level | accuracy |
|---|---|---|
| ANC model | Friberg | 45.9% |
| | Hansson | 49.9% |
| | Kloft | 47.9% |
| | Ozawa | 51.7% |
| Hidden susceptibility (DSN under fixed 100 mg/m², thirds; diagnostic only, never an input) | low | 44.3% |
| | mid | 49.0% |
| | high | 53.2% |
| Timing | course 2 | 48.1% |
| | courses 3–4 | 54.4% |
| | course 5+ | 49.5% |
| Individual critics | range | 42.7% to 57.9% |

This reproduces audit F1 on new patients, more states and more dose changes. The critics' predicted dose effects are
unrelated to the true effects (slope ≈ 0) and about 6–8 times too large. They lean toward lower doses, while the true
objective favours the higher dose in 75–81% of material pairs.

## 4. The pilot (phase 4)

**Setup.**
- Starting point: each checkpoint's own twin critics, with the architecture unchanged. Both actors are frozen and
  untouched.
- Candidates are saved separately in `analysis/candidates/`.

**Objective:** L_total = L_value + w · L_pairwise. The code is in `train_critic` and `pairwise_loss`.
- **L_value** is Monte-Carlo action-value regression on the policy's own counterfactual returns:
  mean[(Q1 − G)² + (Q2 − G)²] / (2 Var_train(G)).
- **L_pairwise** is a soft-label RankNet loss over every within-state dose pair, applied to Q1 and Q2:
  `BCEWithLogits((Q_i − Q_j)/τ, σ((G_i − G_j)/τ))` minus the target entropy.
  - It is stable for any logit.
  - It is zero exactly at ΔQ = ΔG, so it cannot inflate margins.
  - Near-zero ΔG give targets near 0.5.
  - τ is the inner-train median |ΔG| (0.009–0.015).
- **Weighting.** w = α · ‖∇L_value‖ / ‖∇L_pairwise‖, computed once at initialisation on inner-train, with α = 1. This
  stops scale differences from letting the ranking term dominate. The resulting w was 0.37–0.77.
- **Control:** α = 0, with an identical procedure.

**Training.** Adam, lr 10⁻⁴, full batch, at most 400 steps, gradient clip 10, torch seed 0. The kept step is the one
with the lowest inner-validation L_total.

**What happened:**
- **Value regression overfit badly.** Inner-train L_value fell from 1.8–3.4 to ≤ 10⁻³. Inner-validation L_value never
  went below its starting value in any of the 20 runs, and ended 1.7–5.6× higher. Return levels are
  patient-specific and cannot be learned from about 20 patients.
- **Early stopping mostly kept the unchanged critic.** The truncation left a single inner-validation block of 4
  patients. Early stopping kept step 0 (the unchanged critic) in all 10 controls and in 6 of the 10 candidates. The
  value-only control therefore tells us nothing.
- **The ranking signal partly generalised.** Inner-validation L_pairwise ended lower in 8 of 10 candidate runs (at
  46–98% of its starting value) and higher in 2 (104% and 114%). Value-only training also lowered it in 6 of 10 runs.
- **Four candidates moved** (steps 10–40).

## 5. Results on held-out patients

| critic (eval) | existing | candidate | kept step |
|---|---|---|---|
| TD3 seed 0 | 42.7% | 58.1% | 20 |
| TD3 seed 1 | 49.1% | 49.1% | 0 (unchanged) |
| TD3 seed 2 | 43.3% | 67.9% | 10 |
| TD3 seed 3 | 46.8% | 46.8% | 0 (unchanged) |
| TD3 seed 4 | 55.8% | 55.8% | 0 (unchanged) |
| coordinated seed 0 | 57.9% | 57.9% | 0 (unchanged) |
| coordinated seed 1 | 53.9% | 58.6% | 40 |
| coordinated seed 2 | 49.4% | 49.4% | 0 (unchanged) |
| coordinated seed 3 | 48.4% | 48.4% | 0 (unchanged) |
| coordinated seed 4 | 44.0% | 52.9% | 20 |

| change, candidate − existing (eval) | mean | patient bootstrap 95% | checkpoint-level t 95% (post hoc) |
|---|---|---|---|
| ranking accuracy, material pairs, pooled | +5.3 points | [+3.6, +7.0] | [−0.7, +11.5] |
| … TD3 critics | +7.6 | [+5.7, +9.6] | [−6.2, +22.2] |
| … coordinated critics | +3.0 | [+1.1, +5.3] | [−2.3, +7.7] |
| local gradient accuracy, pooled | +2.8 | — | [−0.8, +6.5] |
| ΔQ calibration RMSE, pooled | −0.004 | — | [−0.020, +0.012] |
| level RMSE of Q at the policy's dose, pooled | +0.040 (worse) | — | [−0.009, +0.088] |

**Consistency across subgroups** (pooled, eval). The candidate's ranking accuracy was higher in every ANC model,
dose-change bucket, susceptibility third and timing group, by +3 to +7 points. Every one of those gains comes from the
4 moved critics.

The pooled mean is pair-weighted in the bootstrap column (+5.3) and checkpoint-weighted in the t column (+5.4).

![offline critic](../results/v2rl/offline_critic/analysis/fig_offline_critic.png)

*Left: predicted against realised change for the held-out reference pairs. The critics' changes span ±0.8, while the
true changes mostly lie within ±0.1; the candidate does not fix the scale. Right: ranking accuracy by dose change.*

## 6. Why INCONCLUSIVE rather than GO

**Reasons against GO:**

1. **The improvement is not established under the project's calling rule.** The checkpoint-level interval includes
   zero. The registered G1 omitted that interval; this is the same lesson as erratum E2.
2. **The method did not reliably change the critic.** Six of 10 critics were unchanged. A procedure that works on 4
   of 10 checkpoints is not ready to put inside online training.
3. **Absolute accuracy remains low.** Pooled accuracy is 54%, against the 75% aspiration. Even the best candidate,
   at 68%, would still get about 1 pair in 3 wrong.
4. **The evidence base is small.** There are only 24 held-out patients, because of the truncation.
5. **The gain cannot be attributed to the ranking term.** The value-only control never moved, so it is uninformative.
6. **Level calibration got slightly worse,** though not significantly.

**Reasons against NO-GO:**

- In every critic the protocol allowed to train, held-out ranking improved (+5 to +25 points).
- Inner-validation ranking loss ended lower in 8 of 10 candidate runs.
- The candidate's accuracy rises as true differences grow (53.9% → 55.7%), while the existing critic's falls
  (49.6% → 47.7%).

The signal is real but small and unstable. More diagnostic evidence is needed before any online integration.

## 7. Plain-English explanation

The critic is the part of the learning agent that answers: "if I give a bit more, or a bit less, drug here, will
things turn out better?" We tested that directly. For 48 new simulated patients, we froze the simulation at a
treatment decision. We tried several doses from exactly the same starting point, let the agent finish treatment
each time, and scored each outcome with the agent's own scoring rule.

The existing critics guessed right about half the time, no better than a coin flip. They were wrong most often on
the cases that matter most: when one dose really is much better.

We then retrained the critic offline to put those doses in the right order.
- **It improved somewhat on held-out patients:** from about 49% to 54% overall, and to 58–68% for the best few.
- **But in 6 of 10 cases the training was rejected and the old critic kept.** The part of the training that tries to
  predict each patient's exact score memorised the training patients instead of learning anything general.

So the critic can learn some of this ordering, but not yet reliably. It is not ready to plug into full training.

## 8. Limitations and deviations

- **Post-hoc analyses.** The checkpoint-level intervals and threshold sensitivity
  (`analysis/posthoc_*.csv`, subcommand `posthoc`) were added after the registered analysis had been seen, and are
  labelled so.
- **Script edits after `plan.json` was written** (so the script hash in `plan.json` differs):
  1. A bug fix before the analysis ran: susceptibility thirds had been ranked per row instead of per patient. It
     affects only subgroup labels.
  2. The `posthoc` subcommand.
- **Smaller dataset than planned.** 48 patients instead of 120 (section 2), under the predetermined rule.
- **Partial observability.** Critics cannot see hidden patient parameters, so some ranking error is irreducible. This
  benchmark does not separate that from learning error.
- **Offline is not online.** A better offline critic is not evidence of a better trained policy. Nothing was
  integrated into online training.

## 9. If you want a decisive follow-up (not launched; needs your approval)

1. **Pin numpy/BLAS threads to 1 per worker.** That should be enough to simulate all 120 planned patients within the
   same budget.
2. **Replace absolute Monte-Carlo value regression with a within-state difference (advantage) regression, or with an
   anchor to the original critic.** The value term is what failed.
3. **Use more inner-validation patients.**
4. **Report both intervals in the go/no-go rule from the start.**

## Files, commands, seeds

| item | location |
|---|---|
| benchmark and pilot script | `scripts/v2rl_offline_critic.py` (`generate`, `analyse`, `posthoc`) |
| unit tests (5) | `tests/test_v2rl_offline_critic.py` |
| plan (written before any simulation; includes the go/no-go rule) | `results/v2rl/offline_critic/plan.json` |
| cached dataset (reused, never regenerated) | `results/v2rl/offline_critic/dataset_rows.csv.gz` (SHA-256 in `dataset_meta.json`), `generation_status.csv` |
| metrics | `analysis/metrics.csv` (dev and eval; pooled, by algorithm, by checkpoint), `subgroups.csv`, `bootstrap.csv` |
| training | `analysis/training.csv`, `training_history.csv`; candidate critics in `analysis/candidates/` |
| post hoc | `analysis/posthoc_checkpoint_level.csv`, `posthoc_thresholds.csv` |
| decision | `analysis/summary.json` (registered rule: GO; checks G1–G6) |
| figure | `analysis/fig_offline_critic.png` |

Seeds:
- master seed 20261112, cohort index 4;
- state-selection seed 20261115;
- torch seed 0;
- bootstrap seed 0 (2,000 replicates).

```bash
.venv/bin/python -m pytest tests/test_v2rl_offline_critic.py
.venv/bin/python scripts/v2rl_offline_critic.py generate --out results/v2rl/offline_critic --seeds 0 1 2 3 4 \
    --patients 120 --workers 8 --budget-s 330        # refuses to run if the cached dataset exists
.venv/bin/python scripts/v2rl_offline_critic.py analyse --out results/v2rl/offline_critic
.venv/bin/python scripts/v2rl_offline_critic.py posthoc --out results/v2rl/offline_critic
```
