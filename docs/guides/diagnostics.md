# Cohorts and research diagnostics

> **Simulation only.** Synthetic patients drawn from published population models; no clinical claims. These modules
> analyse learned and rule-based policies; they do not change any policy, learner, simulator or environment.

Phase 2 Batch 5 moved reusable research logic out of the historical scripts into canonical modules. The scripts are
unchanged (several are hash-frozen), and every function is tested against the script function it came from.

| module | extracted from | what it provides |
|---|---|---|
| `oncorl.v2rl.cohorts` | `docs/research/cohort_ledger.md`; the cohort-drawing code of the audit, offline-critic, critic-fix, structured-critic and showcase scripts | `LEDGER`, `next_free_index()`, `draw_validated()`, `cohort_hash()`, `verify_registered_hashes()` |
| `oncorl.v2rl.diagnostics.critic_probe` | `v2rl_coordinated.critic_values`, `v2rl_audit._both_q`, the deviation and intervention summaries | critic values at a requested dose; action-direction metrics |
| `oncorl.v2rl.diagnostics.intervention` | `v2rl_coordinated._Override`, `_Recorder`, `_intervene_one` | single-visit dose override, paired episodes, intervention rows |
| `oncorl.v2rl.diagnostics.counterfactual_eval` | `v2rl_offline_critic.candidate_doses`, `continue_from`, `gen_task` | counterfactual dose comparisons from environment snapshots |
| `oncorl.v2rl.diagnostics.integrity` | `v2rl_preflight.replay_integrity` and Gate 1, `v2rl_canary.feasible_flags` | replay-buffer integrity, selection-log parsing, manifest checks |

## 1. Cohort ledger

`LEDGER` is the machine-readable form of [`docs/research/cohort_ledger.md`](../research/cohort_ledger.md), which
stays the human-readable historical record (a test fails if the two disagree). Each entry records the index, name,
**registered extent** (the patient indices the defining code drew; for example 120 drawn for cohort 4, of which 48
were used), defining script, purpose and status. `next_free_index()` returns **11**: one past the largest registered
index, so gaps are never reused.

`draw_validated(index, name, n, start=0)` draws patients exactly as every research script did: individualise under
every ANC parameter set (NONMEM CVs, default lesions, scenario baseline ANC 5.0), and exclude invalid draws explicitly
without resampling. Before drawing anything it refuses:

- an index registered under a different name, or a name registered under a different index;
- an index that is not in the ledger (register it first);
- the held-out test cohort (index 2);
- patients beyond the registered extent (they would be new patients under an existing index).

The result gives the draws in each script's form: `patients` (audit), `by_index` (cohorts 5 and 6) and `aligned()`
(cohort 4, with `None` for exclusions). Importing the module draws nothing, and no test draws a research cohort index
that is not registered.

**Evidence** (`tests/test_v2rl_cohorts.py`): the draws equal every defining script for cohorts 0, 1, 3–9 and the
showcase pool (cohort 10); forced exclusions match the scripts' records; the registered audit-cohort hash is
reproduced (on the recorded platform; the deviates are compared within tolerance everywhere); the first draws of
cohorts 4–10 equal the Batch 0 goldens. Simulating fixed 100 mg/m² for drawn patients reproduces the reference
outcomes saved in the cached datasets of cohorts 4–9 (`tests/test_v2rl_diagnostics_counterfactual.py`). Only the
audit cohort registered a hash of its deviates; the other cohorts recorded their index, name, size and (empty)
exclusion lists.

## 2. Critic probes and action direction

`critic_values(lr, obs, dose)` returns (Q1, min(Q1, Q2)) and `critic_pair` returns (Q1, Q2), at an observation for a
requested dose (or the policy's own action, `dose=None`), using each learner's own critic-input convention. A dose
becomes the normalised action `dose / (max_dose / 2) - 1` with the **learner's** `max_dose`. The scripts hard-coded
`dose / 50 - 1`, which is the same number at `max_dose = 100`, the value of every historical run:

- at `max_dose = 100` the results are **bit-identical** to the scripts for all six learner types (and a history
  layout), on fresh learners and on six trained research checkpoints;
- at other dose ranges the scaling is **new behaviour**, tested separately: the requested dose maps to the action
  the learner itself converts back to that dose (the scripts' constant would not).

Direction metrics: the realised change `d_G = d_tc - lambda * d_dsn / 7`, direction correct when
`sign(dQ) == sign(d_G)`, material when `|d_G| >= 0.005`. From their saved rows, these reproduce the saved deviation
summaries of the audit (`results/v2rl/bounded_k10/audit/deviations*/`), the coordinated intervention summary and the
n-step study's three-dose ranking columns.

## 3. Interventions

`SingleVisitOverride(inner, visit, dose=100)` is the inner policy except at one decision (0-based, holds included),
where `dose` is requested; the mandatory hold still applies. It never reads the environment itself.
`paired_override(...)` runs the recorded base episode and the deviation, and raises `InterventionError` if any visit
before the intervention differs (the script asserted this). `intervention_rows(exp, key, learner, arm, run)` is the
coordinated study's design: 100 mg/m² at the 2nd and 4th administered dose. Recording uses the canonical
`evaluation.recorders.AgentRecorder`.

**Evidence** (`tests/test_v2rl_diagnostics_intervention.py`): episode and visit records are identical to the script's
override at every visit of clean and noisy episodes, for smoke-trained TD3 and coordinated MATD3 learners and for rule
policies; recorded observations are byte-identical to `_Recorder`'s; intervention rows equal `_intervene_one`'s.

## 4. Counterfactual dose comparisons

`policy_task(exp, draw, pidx, learner, arm, run)` reproduces the generator of every offline-critic dataset (cohorts
4–9): snapshots before each decision of the frozen agent's base trajectory, decision states at the 2nd administered
dose and one later dose chosen by `default_rng([20261115, pidx])`, candidate doses `d0`, `d0 ± 5, 10, 20` and 100 in
[5, 100] (deduplicated within 0.5 mg/m²), and the exact discounted objective of each continuation.
`reference_task` is the fixed 100 mg/m² reference outcome.

- The candidate doses come from the frozen `oncorl.v2rl.counterfactual.candidate_doses`; the tags (`own`, `m20` …
  `to100`) are the script's.
- The continuation is **ported, not reused**: the frozen `continue_from` returns only `G_tumour` and `G_cost`, and
  `G_tumour - lambda * G_cost` equals the script's step-by-step `G` only to rounding (about 1e-16 relative). The port
  keeps `G` bit-identical to the datasets; its parts equal the frozen function's exactly.
- The design is defined for 5–100 mg/m² only. `policy_task` refuses other dose ranges instead of redefining the
  candidates.
- Errors are raised; the script's batch driver recorded them per task instead (the deadline and pool are not ported).

**Evidence** (`tests/test_v2rl_diagnostics_counterfactual.py`): rows equal `gen_task`'s on smoke-trained TD3,
coordinated MATD3 and structured TD3 learners; reference outcomes reproduce the cached datasets of cohorts 4–9; with
the checkpoint present, a cohort-4 patient's cached rows are reproduced to their saved 9 significant digits.

## 5. Integrity checks

- `replay_integrity(run_dir)`: the preflight's re-derivation of a complete n = 1 replay buffer against the run's
  episode log. Each one-way corruption (action, reward, cost, discount, terminal flag, chaining, ANC model, out-of-box
  action, episode-log edits) is reported exactly as by the script.
- `feasible_flags(col)`: strict parsing of `selection.csv`'s `sel_feasible` (equal to the script's on all 76 saved
  selection logs).
- `verify_manifest(root, manifest)`: preflight Gate 1 (changed and missing files of a JSON SHA-256 manifest), hashing
  through `oncorl.artifacts`. It equals Gate 1 on the frozen 779-file manifest and on tampered copies. Unlike the
  gate, it refuses a malformed manifest (unsafe paths, malformed digests) instead of reading it.
- `verify_artifacts(root)`: `oncorl.artifacts.status` for `ARTIFACTS.sha256`.

## 6. Deferred components

- **`RecordingPolicy`** (`scripts/v2rl_matd3_diagnostics.py`) records the true ANC and builds shadow observations by
  temporarily rewriting the environment's lab and scan records inside the policy's `act`. Extracting it would put
  hidden-state access and environment mutation inside a reusable policy wrapper, against the measured-only boundary of
  Batch 4. A canonical version would need an analysis-side observer design, which is a new decision.
- **`_Smoothed`** (`scripts/v2rl_audit.py`) adds target-policy smoothing noise to a learner's actions. It chooses its
  noise path by learner class name, so the structured sequential learner (never used in that study) would take the
  single-actor path, unlike its own training. Extracting it would mean either keeping that undefined case or choosing
  a new definition.
- The audit's deviation rows (`_deviation_one`) also need replay-buffer coverage from each run's training buffer. Their
  building blocks (override, critic pair, direction metrics) are canonical; the row builder is not ported.

## 7. Limitations

- These modules reproduce historical analyses. They add no new scientific definition except the dose scaling at
  non-default `max_dose`, which is labelled as new behaviour.
- Smoke-trained learners show that canonical and historical code compute the same thing; they are not research
  results. Reproduction of research rows from trained checkpoints needs the gitignored artifacts (two tests skip in a
  fresh clone).
- Python cannot sandbox analysis code: the counterfactual and intervention helpers simulate from environment
  snapshots (hidden state included), as the scripts did. Policies still act only on their usual inputs.
