# Isolated architecture screening, Stage 1: report

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness. This is a **screening** stage: 3 seeds ×
> 300 episodes per architecture. It supports triage decisions, not claims of superiority.

- Study `screening_stage1`, run 2026-11-26/27 on branch `research/architecture-screening` (from `7ff6298`).
- Specification: [`screening_specification.md`](screening_specification.md), committed before any screening code
  (`6fc8227`). Implementation and gates were committed before Stage 0/1 (`1e7a612`).
- Outputs: `results/studies/screening_stage1/`. Report tables are in `report/`, and the classification is applied
  mechanically in `report/classification.csv`.
- Screening set: validation 25–99 × 4 ANC models (300 episodes per checkpoint), clean and medium noise. The primary
  reporting partition (validation 100–199) was **not** used.
- **adj** is tumour control minus the tuned titration-rule frontier at the same mean DSN. With three seeds, all
  intervals are descriptive.

## Summary

**A working, isolated screening platform now exists, and all seven sandboxes passed every correctness and isolation
gate.**
- 50 automated gates passed. Every learner solved a controlled problem with a known lexicographic optimum, landing
  0.8–6.7 mg/m² from d* = 69.0.
- The reference sandboxes reproduce the `lexmarl` trainer bit for bit.
- Concurrent processes reproduce sequential runs exactly. Mutating one sandbox leaves another unchanged.
- Evaluation never alters learner state.
- One silent defect was caught and fixed before screening: a PPO rollout shape bug that broadcast log-probabilities to
  N×N. No sandbox is INVALID.

**Stage 1 classification** (pre-specified rules, medium noise, patient-level-rule checkpoints):

| | sandbox | class | adj (medium) [bootstrap 95%] | − S0 | trend 100→300 (seeds improving) | share DSN > 10 | requested holds |
|---|---|---|---|---|---|---|---|
| S0 | lexicographic TD3, noise-trained (reference) | **PROMISING** | +0.001 [−0.085, +0.081] | — | +0.066 (3/3) | 0.168 | 0.129 |
| S1 | lexicographic SAC | **PROMISING** | +0.005 [−0.070, +0.086] | +0.004 | +0.009 (1/3) | 0.098 | 0.015 |
| S2 | lexicographic PPO | INCONCLUSIVE | −0.037 [−0.104, +0.024] | −0.038 | −0.004 (1/3) | 0.100 | 0.003 |
| S3 | lexicographic multi-agent SAC | **PROMISING** | **+0.035** [−0.017, +0.102] | +0.034 | +0.030 (3/3) | 0.134 | 0.093 |
| S4 | lexicographic MAPPO | INCONCLUSIVE (constraint failed) | −0.170 [−0.213, −0.109] | −0.171 | +0.086 (3/3) | **0.259** | 0.002 |
| S5 | lexicographic MADDPG | **UNPROMISING** | −0.196 [−0.334, −0.058] | −0.197 | −0.052 (1/3) | 0.176 | **0.533** |
| S6 | lexicographic MATD3, noise-trained (reference) | INCONCLUSIVE (constraint failed) | −0.037 [−0.103, +0.035] | −0.038 | +0.032 (1/3) | **0.252** | 0.251 |

The κ10 rule's share of patients over budget on these patients is 0.207. No contrast against S0 is called in either
noise view. The only called differences are that S4 is below S0 and below the rule, and that S3 is above the rule on
clean observations (+0.063). That last one is not robust: against the dense and hindsight frontiers it is +0.029 and
+0.015, neither called.

**What the screen shows:**
- **Multi-agent SAC (S3) is the most encouraging architecture.**
  - It has the highest adj, all three seeds positive and improving, and the smallest seed spread (SD 0.018).
  - It is the **only multi-agent sandbox in which both specialists show measurable contributions** (§5).
- **Under the same ceiling × fraction coordination, the learning algorithm changed the coordination failure:**
  - the deterministic toxicity specialists withheld (MATD3: toxicity-specialist holds in 35% of decisions);
  - the entropy-regularised SAC specialist did not (8.5%);
  - MADDPG's failure sits in its oncology specialist (oncology-specialist holds in 53% of decisions), consistent with
    its single, non-twin tumour critic;
  - MAPPO's toxicity specialist never constrained anything (ceiling ≈ 99 mg/m²), a failure of its state-level gate
    translation.
- **Tumour critics are still at chance in every sandbox** (balanced 0.44–0.50). No architecture showed better
  dose-effect learning.
- **Even the reference is weak at 300 episodes.** S0's adj is +0.001 here, against +0.079 at 3000 episodes in the
  previous study. Stage 1 ranks early learning behaviour only.

**Recommended for Stage 2** (pre-specified rule: PROMISING plus INCONCLUSIVE with a positive trend): S0, S1, S3, S4
and S6. Not recommended: S2 (no improving trend) and S5 (UNPROMISING). Stage 2 and Stage 3 configurations are
prepared and were **not** run.

## 1. The framework

| | architecture | agents | actor parameters | critics / value functions | lexicographic semantics |
|---|---|---|---|---|---|
| S0 | TD3 (`anc_first` learner, `lexmarl` trainer, unchanged) | 1 | 73,217 | Q_T×2, Q_C×2, P̂ | reference |
| S1 | SAC | 1 | 73,474 | soft Q_T×2, Q_C×2, P̂ | equivalent (gate on a sampled action) |
| S2 | PPO | 1 | 73,218 | V_T, V_C, P̂ | **different formulation** (state-level gate) |
| S3 | multi-agent SAC | 2 | 71,426 + 70,658 | centralised soft Q_T×2, Q_C×2, P̂ | equivalent (gate on a sampled ceiling) |
| S4 | MAPPO | 2 | 71,170 + 70,402 | centralised V_T, V_C, P̂ | **different formulation** (state-level gate) |
| S5 | MADDPG | 2 | 71,169 + 70,401 | centralised Q_T, Q_C (single), P̂ | equivalent except the single (not max-of-twins) cost critic |
| S6 | MATD3 (`lexmarl` learner, unchanged) | 2 | 71,169 + 70,401 | centralised Q_T×2, Q_C×2, P̂ | reference |

- **Shared across all seven:**
  - the problem, observation (27 features), training noise mixture, patient budget, protocol, selection and
    evaluation endpoints;
  - for S3–S6, the `lexmarl` ceiling × fraction coordination;
  - critics always see only the executed request.
- **Coordination interface.** Coordination is a separate module (`coordination.py`: `compose`, `condition`,
  `warmup_action`, `ceiling_to_action`), so residual adjustment, feasible-action masking, hierarchical or
  budget-allocation mechanisms can be plugged in later without touching the learners. Stage 1 used only ceiling ×
  fraction, as specified.
- **Algorithm equations** (spec §4):
  - SAC: squashed Gaussian with the exact tanh log-density correction, automatic temperature (target entropy −1), soft
    tumour target, hard cost target.
  - Multi-agent SAC: the soft tumour target includes only the oncology specialist's entropy.
  - PPO/MAPPO: exact likelihood ratios from stored pre-squash samples; GAE with per-transition discounts and no
    bootstrap after termination; per-specialist clipping in MAPPO.
  - MADDPG: single centralised critics, no target smoothing, actor updated every step.
- **Isolation.** One OS process per (sandbox, seed). Each process owns its environment, RNG streams, networks,
  optimisers, buffers, estimator, checkpoints and output directory. No sandbox loads another's state.
- **Launcher** (`launcher.py`):
  - bounded workers and memory-level gating (start at ≥ 20% free, pause the newest job below 10%);
  - SIGSTOP/SIGCONT, PID lock files, failure detection, a resource log every 30 s and `caffeinate`.

## 2. Q1: which architectures passed all correctness and isolation gates?

**All seven.** `tests/test_screening.py`: 50 passed (committed before any screening run). Coverage:

| gate | result |
|---|---|
| squashed-Gaussian density equals the change-of-variables density; integrates to 1 | passed |
| SAC soft target (correct agent's entropy; none in the cost target); no bootstrap after `done`; temperature direction | passed (S1, S3) |
| MADDPG: single critics, deterministic targets (no smoothing noise drawn), actor updated every update, D̂ on the single Q_C | passed |
| PPO/MAPPO: stored log-probabilities equal the policy's at collection; first ratio exactly 1; GAE against a hand computation (mixed discounts, terminations); clipping zeroes the gradient outside the trust region; joint log-likelihood = sum of specialist terms | passed |
| specialist observation isolation (X: 19 features; O: 15 + ceiling); critics on (o, a_exec) or centralised V(o) | passed (S3, S4, S5) |
| zero cross-gradients between specialists; finite-difference gradient check (MADDPG) | passed |
| **controlled problem** (lexicographic optimum d* = 69.0 mg/m²) | **all within ±10**: S0 67.5, S1 67.5, S2 62.3, S3 64.0, S4 67.4, S5 68.2, S6 67.4 |
| smoke training, deterministic and protocol-compliant evaluation, checkpoint round trip, bit-identical resume | passed |
| evaluation leaves every learner fingerprint unchanged; policies read only `env.observation("base")` | passed |
| cross-sandbox contamination: mutating one sandbox's model, environment, buffer and RNG leaves another (and the global RNGs) unchanged; no shared parameter storage | passed |
| two sandboxes in concurrent OS processes = the same runs sequentially (byte-identical logs) | passed |
| cohort partitions disjoint (selection 0–24, screening 25–99, reporting 100–199); test and audit refused | passed |
| regression: S0/S6 sandboxes = `lexmarl.train` bit for bit; the adapter reproduces stored LXn evaluation rows exactly | passed |
| launcher: duplicates skipped, stale locks cleared, failures detected, pause and resume under simulated memory pressure | passed |

**Stage 0** (`results/studies/screening_stage1/stage0/`). Each sandbox ran 50 OncoRL episodes at seed 99. All values
stayed finite, there were no proposed/executed mismatches (a hard assertion), and every specialist received non-zero
gradients.

**Defects found and fixed before screening:**
- **PPO rollout shapes.** Stored actions came back 1-D. S4 crashed; S2 broadcast silently to an N×N log-probability
  and so had wrong values. `squashed_log_prob` now refuses mismatched shapes, and the ratio-equals-one gate covers it.
- **Launcher.** Reading the system sleep log took about 2.7 s per check, delaying scheduling. It now reads
  `kern.sleeptime`.
- **Stage 0 schedule.** The 30-episode smoke run never filled the off-policy batch of 256, so S0, S5 and S6 did not
  learn in it. It was lengthened to 50 episodes (see deviations).

## 3. Stage 1 runs, experience and cost

21 runs (7 × 3 seeds), each 300 episodes and 56,700 simulated patient-days per sandbox (189 days per episode). No run
failed.

| | transitions per run | critic updates | actor updates | wall time per run |
|---|---|---|---|---|
| S0 | 2,610–3,451 | 4,710–6,392 | 2,355–3,196 | 2.4–2.5 min |
| S1 | 2,490–2,552 | 4,470–4,592 | same | 2.8 min |
| S2 | 2,678–2,789 | 910–1,000 (minibatches) | 300 (epochs) | 2.0–2.1 min |
| S3 | 2,649–2,729 | 4,786–4,948 | same | 2.8 min |
| S4 | 2,531–2,615 | 910 | 300 | 2.1–2.2 min |
| S5 | 3,030–3,215 | 5,550–5,920 | same | 2.6 min |
| S6 | 3,011–3,256 | 5,512–6,002 | 2,756–3,001 | 2.7–2.8 min |

- **Experience is matched in episodes and patient-days.** Transitions differ because every hold adds a 7-day recheck
  visit.
- **The on-policy sandboxes made far fewer gradient steps** (30 rollouts × 10 epochs). This is their intended
  sample-efficiency profile, and it is why they cannot be judged at 300 episodes.

**Campaign cost and resources** (`report/resources_summary.json`, `report/fig_resources.png`).

| phase | jobs | job-time |
|---|---|---|
| training (3 workers) | 21 | 52.6 job-min |
| post-processing (5 workers) | 21 | 213 job-min |
| probes | 5 | 3.4 job-min recorded (S6 only) |

- The launcher ran only the S6 probe (3.4 job-min). S0, S1, S3 and S5 were started directly with the same CLI
  command, so their durations were not recorded.
- Over 138 resource samples covering 69 minutes: minimum free memory 31%, peak swap 8.75 GB.
- There were **no pauses, no system sleeps and no failures**. The previous sprint's swapping and thermal incident was
  not repeated: concurrency was kept at 3–5 and the lid was open.

## 4. Q2 and Q7: learning behaviour and extended training

Validation 25–99, mean over seeds, with seed range in `report/learning_curves.csv` (`report/fig_learning_curves.png`).

| adj, medium | ep 100 | ep 200 | ep 300 | primary checkpoint | adj, clean (primary) |
|---|---|---|---|---|---|
| S0 | −0.064 | −0.048 | +0.002 | +0.001 | +0.042 |
| S1 | +0.002 | −0.005 | +0.011 | +0.005 | +0.026 |
| S2 | −0.056 | −0.044 | −0.060 | −0.037 | −0.023 |
| S3 | +0.006 | +0.022 | +0.035 | +0.035 | +0.063 |
| S4 | −0.151 | −0.082 | −0.065 | −0.170 | −0.187 |
| S5 | −0.107 | −0.133 | −0.160 | −0.196 | −0.174 |
| S6 | −0.072 | −0.031 | −0.041 | −0.037 | −0.014 |

- **Improving across all three checkpoints:** S3, the most consistent; S0, with the steepest rise; and S4, from a very
  poor start.
- **Flat:** S1 and S2.
- **Declining:** S5, its toxicity control drifting into withholding.
- **S4's primary checkpoint is its episode-100 one,** because the patient-level rule's fallback chooses the smallest
  violation share. Its later checkpoints have higher adj but more toxicity: DSN 13.0 days on the screening set at
  episode 300, and 41% of patients over budget on the selection set.
- **Frontier sensitivity** (dense and hindsight frontiers; `report/frontier_sensitivity.csv`). Medium-noise estimates
  move by at most 0.035. Clean estimates move by up to 0.05.
  - The only verdict that changes is S3's clean advantage over the rule: +0.063, called, against the pre-registered
    frontier; +0.029 and +0.015, not called, against the alternatives.
  - S4 stays called below the rule under every frontier.

**Extended training (Stage 2), by the pre-specified rule:** S0, S1 and S3 (PROMISING), and S4 and S6 (INCONCLUSIVE with
a positive mean trend). S2 and S5 are not recommended.

As a judgment beyond the rule: S4 should get Stage 2 only after its toxicity translation is reconsidered (§6), because
its specialist structure is currently inert.

## 5. Q5: multi-agent specialist contributions

**Decision diagnostics** (primary checkpoints, clean; `report/specialist_diagnostics.csv`):

| | mean ceiling (mg/m²) | mean fraction | toxicity-specialist holds | oncology-specialist holds | dose at ceiling | oncology > 5 mg/m² below ceiling |
|---|---|---|---|---|---|---|
| S3 MASAC | 71.3 | 0.65 | 0.085 | 0.054 | 0.04 | 0.75 |
| S4 MAPPO | 99.0 | 0.61 | 0.000 | 0.003 | 0.00 | 0.99 |
| S5 MADDPG | 78.3 | 0.30 | 0.122 | **0.527** | 0.22 | 0.74 |
| S6 MATD3 | 52.6 | 0.94 | **0.353** | 0.004 | 0.57 | 0.13 |

**Paired interventions** (screening set, clean, primary checkpoints; `report/counterfactual_contrasts.csv`). Bold means
called by both intervals.

| | learned − oncology := ceiling (adj) | learned − oncology := ceiling (share over budget) | learned − toxicity := 100 (adj) | learned − toxicity := 100 (share over budget) |
|---|---|---|---|---|
| S3 | +0.039 (bootstrap [+0.003, +0.076]; seed-t [−0.005, +0.077]) | **−0.207** | **+0.170** | **−0.247** |
| S4 | **−0.176** | −0.259 | +0.004 (equivalent) | −0.009 (equivalent) |
| S5 | −0.176 | −0.190 | +0.173 | −0.191 |
| S6 | −0.000 (equivalent) | −0.028 | +0.023 | **−0.270** |

**Reading:**
- **S3:** both specialists matter. The toxicity specialist sets the toxicity level (removing it costs 0.170 adj and
  adds 25 points of violations). The oncology specialist doses below the ceiling in 75% of decisions, lowering
  violations by 21 points. Its matched-toxicity benefit (+0.039) is positive in the bootstrap but not called with
  three seeds.
- **S6:** reproduces the previous study's pattern at 300 episodes. The toxicity specialist controls toxicity but
  withholds; the oncology specialist adds nothing.
- **S4:** the toxicity specialist is inert, and the oncology specialist carries the whole policy without
  personalisation (sensitive and tolerant patients both get about 480 mg/m²).
- **S5:** the oncology specialist collapses to small fractions (53% oncology holds). The intervals are wide (seed SD
  0.125).

## 6. Q6: coordination-related versus algorithm-related failures

The coordination mechanism was identical for S3–S6, so differences among them come from the learning algorithm and the
lexicographic translation it requires.

- **Toxicity-specialist withholding** (the previous study's main failure) **depends on the learning algorithm.**
  - It appears with deterministic boundary tracking: S6 35%, and S5 12% from the toxicity specialist plus 53% from its
    oncology specialist.
  - It nearly disappears with the entropy-regularised stochastic specialist: S3 8.5%.
  - So ceiling × fraction coordination does not by itself cause over-withholding. The deterministic unit-signed
    boundary step, together with pessimistic feasibility estimates, is the likelier cause.
  - Strength of evidence: decision-level and between sandboxes. It is not isolated by an intervention.
- **MAPPO's toxicity failure is a formulation/coordination translation problem**, not evidence against MAPPO.
  - PPO has no action-value cost critic. The state-level gate credits the joint cost advantage to the ceiling, whose
    effect on cost runs through the fraction, so the ceiling drifted to its maximum.
  - The flagged formulation difference (spec §4) is exactly where it failed.
  - Single-agent PPO with the same gate kept toxicity in check but under-dosed (332 mg/m²). Its V_C had negative
    explained variance and overestimated future cost by 0.34 weeks.
- **MADDPG's failure is algorithmic.**
  - The same coordination as S6 without TD3's clipped double-Q, target smoothing and delay sent the oncology specialist
    to tiny fractions.
  - This matches DDPG's known over-estimation and instability. S5 − S6 = −0.158 is not called.
- **The single-agent references differ from the multi-agent ones only in decomposition and algorithm.** S3 − S6 =
  +0.073 is not called (bootstrap [+0.024, +0.116], seed-t [−0.003, +0.142]). Within ceiling × fraction coordination,
  SAC is the better learner so far.

## 7. Q3 and Q4: patient-level allocation and dose-effect learning

**Allocation** (medium noise, primary checkpoints; `report/patient_level.csv`):

| | share DSN > 10 | prolonged severe | nadir < 0.2 | dose, tolerant / sensitive (mg/m²) | TC, tolerant / sensitive |
|---|---|---|---|---|---|
| D rule | 0.207 | 0.063 | 0.247 | 640 / 466 | 0.221 / 0.220 |
| S0 | 0.168 | 0.090 | 0.288 | 535 / 313 | 0.181 / 0.065 |
| S1 | 0.098 | 0.061 | 0.214 | 450 / 321 | 0.075 / 0.017 |
| S2 | 0.100 | 0.073 | 0.258 | 376 / 296 | 0.036 / 0.012 |
| S3 | 0.134 | 0.089 | 0.281 | 519 / 328 | 0.182 / 0.070 |
| S4 | 0.259 | 0.072 | 0.238 | 484 / 481 | 0.096 / 0.188 |
| S5 | 0.176 | 0.082 | 0.256 | 386 / 219 | −0.016 / −0.157 |
| S6 | 0.252 | 0.116 | 0.357 | 716 / 310 | 0.298 / 0.040 |

**Q3: no architecture improved patient-level allocation credibly at 300 episodes.**
- S6 gave tolerant patients the most (716 mg/m², TC 0.30) but broke the budget for 25% of patients.
- S1 and S2 had the fewest violations by under-dosing everyone.
- S3 personalised much as S0 did, with fewer violations.
- S4 did not personalise at all.

**Q4: no evidence of improved dose-effect learning.**
- Tumour critics are at chance: balanced 0.50 (S0), 0.44 (S1), 0.46 (S3), 0.46 (S5), 0.50 (S6). None differs from S0
  (`report/probe_differences.csv`).
- Toxicity critics: S0 0.65 (consistent with the earlier noise-trained LX result), S3 0.60, S5 0.58, S1 0.54. S6 is
  0.52, worse than S0 (−0.141 [−0.230, −0.053]).
- For PPO and MAPPO, V_T explains only 13–16% of the variance in realised tumour returns-to-go. V_C explains 31–35%
  for MAPPO and none for PPO (`report/value_diagnostics.csv`).

## 8. Q8: conclusions that cannot yet be supported

- **Any superiority among architectures.** No contrast against the reference is called. Three seeds and 300 episodes
  give wide intervals, and S0 itself is far from its 3000-episode level.
- **That PPO or MAPPO is inferior.** Both are on-policy, received 30 updates, and use a flagged different formulation.
- **That multi-agent RL beats single-agent RL,** or that S3's oncology specialist adds matched-toxicity value (not
  called).
- **That SAC's entropy regularisation causes the reduced withholding.** The association is between sandboxes and is
  not isolated.
- **Anything about the 3000-episode protocol, the reporting partition, or clinical relevance.**

## 9. Q9: controls required before a multi-agent superiority claim

1. **Matched single-agent controls for the winning algorithm.**
   - A single-agent decomposed SAC (shared network, same objectives), to separate specialization from decomposition.
   - A capacity-matched single-agent SAC.
2. **Coordination robustness.** The same algorithms under at least one alternative coordination mechanism (residual
   adjustment or feasible-action masking), using the plug-in interface. A multi-agent advantage that holds under only
   one coordination is not an architectural claim.
3. **A specialist-isolating intervention.** Train a deterministic toxicity specialist with a graded or calibrated
   feasibility step, against the stochastic one, to test the withholding mechanism directly.
4. **For on-policy multi-agent methods,** a translation with an action-level cost signal or per-agent credit
   assignment, before judging MAPPO.
5. **The full protocol:** 5 seeds × 3000 episodes, pre-registered primary contrasts against noise-trained LX (S0) on
   the reporting partition, Bonferroni sensitivity, and the specialist interventions.
6. **Independent confirmation** on an evaluation cohort not used for development. That would need a new authorized
   cohort, which this sprint did not allocate.

## Reproduction and resumption

```bash
scripts/screening_stage1.sh gates      # 50 correctness, isolation and leakage tests
scripts/screening_stage1.sh stage0     # controlled problem + 50-episode OncoRL smoke runs (seed 99)
scripts/screening_stage1.sh train      # 21 runs through the resource-aware launcher (resumable)
scripts/screening_stage1.sh post       # selection, screening evaluation, specialist interventions
scripts/screening_stage1.sh probe      # critic probe (S0, S1, S3, S5, S6)
scripts/screening_stage1.sh report     # tables, learning curves, classification
scripts/screening_stage1.sh manifest   # SHA-256 of the gitignored artifacts
```

- **Resuming one sandbox.**
  - `python -m oncorl.v2rl.contrib.screening train --config configs/screening/stage1/s3.yaml --seed 1 --out
    results/studies/screening_stage1/runs/s3_lex_masac` resumes automatically from its last atomic checkpoint.
  - Rerunning a campaign phase skips finished jobs (marker files) and refuses duplicates (PID locks).
- **Later stages.** Stage 2 (`configs/screening/stage2/`, 1000 episodes) and Stage 3 (`configs/screening/stage3/`,
  3000 episodes, 5 seeds) are prepared and **not run**.

## Deviations

1. **Stage 0 smoke length: 50 episodes, not 30** (spec §6/§8; before Stage 1). With the historical batch size of 256,
   30 episodes never trained S0, S5 or S6. 50 episodes is within the task's 20–50 range.
2. **Defects fixed before screening:** the PPO rollout-shape bug, with a new shape guard, and the launcher's
   sleep-log latency (§2).
3. **Probe launch.** Four of the five probes (S0, S1, S3, S5) were started as standalone CLI processes as soon as their
   post-processing finished. The launcher ran S6.
4. **Report presentation fixes before the final run:** two pandas attribute collisions (`DataFrame.flags`) and the S0
   and S6 update-count extraction. These are presentation and accounting fixes; the statistics are deterministic.

## Verification

| check | result |
|---|---|
| screening gates | 50 passed (`tests/test_screening.py`) |
| full local suite | **1361 passed** (previous 1311 + 50 new), 0 failed, 13 min |
| study registry | `configs/studies/screening_stage1.yaml` is VALID and executable (one expected warning: the output directory holds results) |
| artifacts | `results/studies/screening_stage1/ARTIFACTS.sha256`: 335 gitignored files (checkpoints, snapshots, buffers, raw rows) |
| isolation | frozen learners, simulator, environment, `anc_first` and `lexmarl` code and all earlier results unchanged; `main` untouched; nothing pushed; sealed test cohort not accessed; no new cohort |
