# Final offline critic experiment: supervising counterfactual dose differences (κ = 10, 2026-11-16)

**Simulation only.** The patients are synthetic, drawn from published population models. No actor was trained, no
RL run was launched, and nothing was integrated into TD3/MATD3. This follows `docs/v2_rl_offline_critic_benchmark.md`.

## Verdict: GO, by the pre-registered criteria, with a major post-hoc caveat

**Decision.** All seven criteria fixed in `plan.json` before any new patient was simulated pass (S1–S7). As
instructed, the criteria were not changed after the results were seen.

**Caveat (post hoc, computed from the saved summary metrics; no second pass over the final partition).** Almost all
of C's ranking gain comes from a change in its overall lean, not from better discrimination:

- **The base rate.** In 79% of material comparisons the higher dose is truly better.
- **The existing critics lean the wrong way.** They prefer the lower dose in most comparisons.
- **C learned to prefer the higher dose more often.** It says "higher is better" in 55% of comparisons, against 46%
  for A.
- **That lean explains the gain.** It accounts for about +5.8 of the +6.0-point improvement.
- **Discrimination did not improve.** C did not get better at telling *which* states call for more or less drug.
  Balanced accuracy is 54.7% (A) against 55.0% (C); checkpoint-level C − A is −1.0 points, t interval
  [−6.6, +4.5].

**What a GO means here.** Difference supervision corrects the critic's systematic lean toward under-dosing without
breaking its Bellman consistency. It does not yet give a critic that recognises the better dose for a particular
patient. Any online experiment would test the value of the lean correction only.

## Results (final-evaluation partition, evaluated once)

| | A existing | B value-only | C difference-focused |
|---|---|---|---|
| Pairwise ranking accuracy, material pairs (\|ΔG\| ≥ 0.005) [patient 95%] | 50.5% [47.8, 53.4] | 51.2% [48.5, 54.2] | **56.5%** [53.8, 59.3] |
| Change vs A: patient bootstrap / checkpoint-level t | — | +0.8 [−0.1, +1.6] / +0.7 [−1.2, +2.6] | **+6.0 [+2.8, +9.3] / +5.6 [+1.6, +9.7]** |
| Change vs B: patient bootstrap / checkpoint-level t | — | — | **+5.3 [+2.2, +8.5] / +4.9 [+1.6, +8.2]** |
| Balanced accuracy (post hoc; removes the 79% higher-dose base rate) | 54.7% | 55.6% | 55.0% |
| Critic says the higher dose is better | 45.6% | 45.8% | 55.4% |
| Local gradient-direction accuracy (±5 mg/m²) | 48.8% | 51.4% | 54.0% |
| Difference calibration: RMSE of ΔQ − ΔG / size inflation / correlation | 0.207 / 5.3× / −0.15 | 0.198 / 5.1× / −0.13 | 0.137 / 3.9× / +0.04 |
| Level calibration: RMSE of Q − G at the policy's dose | 0.916 | 0.915 | 0.924 |
| Held-out Bellman loss at the selected step vs start (median) | 1 | 0.96× | 1.02× (all ≤ 1.10, guard) |
| Large-increase (to 100 mg/m²) ranking accuracy | 43.2% | 42.9% | 54.5% |
| Critics actually updated (selected step > 0), of 10 | — | 9 | 10 |
| Critics with C > A | — | — | 9 of 10 (TD3 seed 2: −3.4 points) |
| Final-evaluation patients | 32 (8 per ANC model); 10 critics; 8,780 material pairs | same | same |
| Elapsed wall clock | 475 s for the run (generation 423 s, training 49 s, evaluation 1 s) + 13 s tests and dry run = **8.1 min** | | |

Pre-registered checks:

| check | requirement | result |
|---|---|---|
| S1 | C − A ≥ +5 points, both intervals exclude 0 | pass |
| S2 | C − B > 0, both intervals exclude 0 | pass |
| S3 | gradient accuracy C − A ≥ −2 points | +5.2, pass |
| S4 | C's difference RMSE and level RMSE each ≤ 1.10 × A's | 0.66× and 1.01×, pass |
| S5 | C − A ≥ −3 points in every ANC model and dose bucket | +1.2 to +11.3, pass |
| S6 | C updated in ≥ 8 of 10 critics and C > A in ≥ 8 of 10 | 10 and 9, pass |
| S7 | integrity | pass |

## Design (fixed before simulation; `results/v2rl/offline_critic_diff/plan.json`)

**Patients.**
- **New cohort.** `draw_patient(20261112, "offline_critic2", cohort_index=5)`. Index 5 is unused: 0–2 belong to the
  population module (including the held-out test cohort, never built), 3 is the consumed audit cohort and 4 the
  first benchmark.
- **Partitions.** In each 20-patient super-block, one patient per ANC model per block of 4: 8 final-evaluation,
  4 validation (selection) and 8 training.
- **Cached patients.** The cached 48 cohort-4 patients, including the 24 evaluated last time, were used for
  training only.
- **Truncation.** Generation hit its 420 s deadline. Under the pre-set rule, only the 4 complete super-blocks were
  kept: 80 new patients (32 evaluation, 16 validation, 32 training) plus the 48 cached training patients. Nothing was
  regenerated.
- **Integrity.** 0 errors, 0 excluded draws, restore error ≤ 1.8 × 10⁻¹⁵, no forced-dose mismatch, no holds at the
  forced visit.

**Simulator.**
- The validated paired-counterfactual simulator (`v2rl_offline_critic.gen_task`) was used unchanged.
- Exact training objective: tumour − λ_ckpt·cost, per-transition discount, frozen continuation policy, holds as in
  training, deep-copied state and random streams.

**Threads.** Every worker ran with OMP/MKL/OpenBLAS/vecLib/numexpr at 1 thread; the workers reported this
themselves. Policy tasks took 2.1–2.5 s with 4 workers. With 8 workers the machine sustained only 2.25 tasks/s
(about 3.6 s per task), which is why the dataset was truncated.

**The three critics, per checkpoint** (TD3 n=1 and coordinated MATD3 n=1, seeds 0–4, best.pt; actors frozen):
- **A:** the existing critic.
- **B:** the checkpoint's own Bellman objective, as a frozen-target regression on its own replay buffer. Targets
  come from the learner's own code (`bellman_targets`): target actors with TD3 smoothing noise, clipped double-Q,
  r = tumour − λ_ckpt·cost. A test shows they match the learner's `update()` target exactly. 20% of transitions were
  held out.
- **C:** B's Bellman anchor + w·L_diff.
  - L_diff = Huber(((Q_j − Q_i) − (G_j − G_i))/s) over every pair of doses at the same state, on Q1 and Q2.
  - s is the training-pair SD.
  - w = ‖∇L_bell‖/‖∇L_diff‖ at initialisation (α = 1); w was 0.06–0.21.

**Shared settings for B and C.**
- Adam, lr 10⁻⁴, 300 steps, anchor minibatch 2048 from the same seeded generator, gradient clip 10, seed 0.
- Selection: the step with the lowest validation-partition L_diff, among steps whose held-out Bellman loss is
  ≤ 1.10 × its start. Step 0 is always eligible.

**Unit tests and dry run.** 3 new focused tests cover the partitions, the Bellman targets against the learner's own
update, and Huber stability. The dry run checked the mechanics only, on cached cohort-4 data and on cohort-5
patients 200–201, outside every partition. Its output was deleted before the real run.

## Plain-English answer

We asked whether teaching the critic directly "dose X turned out better than dose Y here" makes it better at
spotting the better dose.

It did learn something real. The old critics wrongly leaned toward lower doses, even though in this simulation the
higher of two doses was the better choice about 4 times in 5. After training on dose differences, the critic leans
the right way more often. As a result, it picks the better dose 56.5% of the time instead of 50.5%. Training on
values alone did not do this (51.2%). The critic's long-run value estimates stayed as consistent as before.

What it did not learn is the hard part: telling *when* more drug helps a particular patient and when it hurts. If
you score it fairly, giving equal weight to "more is better" and "less is better" situations, it is no better than
before (55% against 55%). So it learned the general direction, not to recognise the better dose for each patient.

## Limitations

- **The decomposition is post hoc.** Balanced accuracy was not a pre-registered criterion. It was computed from the
  saved pooled and per-critic shares, not from a second pass over the final partition.
- **A further base-rate issue in the gradient metric.** The gradient-direction metric probably carries the same
  base-rate effect, since most local comparisons also favour the higher dose. Its decomposition was not computed,
  because it would need a second pass.
- **Smaller dataset.** 32 evaluation patients rather than the planned 48, under the predetermined truncation rule.
- **Absolute calibration is poor in all three critics** (level RMSE about 0.92 against a return SD of about 0.35).
  C keeps it unchanged rather than improving it.
- **Offline is not online.** A better offline critic is not evidence of a better trained policy. A lean toward
  higher doses could raise toxicity online; the DSN constraint and λ would have to absorb it.

## If an online experiment is ever approved (not launched)

- **Test the narrow claim.** Does correcting the critic's lean improve matched-toxicity tumour control? Monitor DSN
  and λ.
- **Pre-register balanced accuracy and DSN as criteria.** Raw accuracy alone is not enough.
- **Before that, the open problem is state-specific discrimination.** It has not improved in any offline variant
  tried so far.

## Files

| item | location |
|---|---|
| script | `scripts/v2rl_offline_critic_diff.py` (`dryrun`, `run`) |
| tests | `tests/test_v2rl_offline_critic_diff.py` (3) and `tests/test_v2rl_offline_critic.py` (5); all pass |
| plan and criteria (written before simulation) | `results/v2rl/offline_critic_diff/plan.json` |
| dataset (cached; never regenerated) | `results/v2rl/offline_critic_diff/dataset_rows.csv.gz`, `generation_meta.json`, `generation_status.csv` |
| training | `training.csv`, `training_history.csv`, critics in `critics/` (A's originals untouched) |
| final evaluation (once) | `final_eval.json` (decision, intervals, per-critic), `final_metrics.csv`, `final_subgroups.csv` |
| post hoc | `posthoc_balanced_accuracy.csv` |
