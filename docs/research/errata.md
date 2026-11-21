# Errata and later re-analyses

> **Simulation only.** Every number below describes synthetic patients in a research simulator that is not
> clinically validated.

The historical study reports are kept as written. Their original text is preserved in git under tag
`v2rl-snapshot-2026-11-20`. Where a later analysis materially corrected a reported finding, a short notice was added at
the top of the affected report (2026-11-20). The notice links here, and the body was left unchanged.

| id | type | affects | status |
|---|---|---|---|
| [E1](#e1-frontier-extrapolation) | numerical correction | n-step report; four history-study ablation rows | corrected values below; notices added |
| [E2](#e2-bootstrap-intervals-narrower-than-seed-level-intervals) | statistical rule change | every report written before the engineering audit | both-intervals rule adopted; notices added |
| [R1](#r1-original-td3-versus-the-tuned-titration-rule) | re-analysis under E2 | κ = 10 and history reports (TD3 vs rule) | notices added |
| [C1](#c1-canary-evaluator-parser-defect) | gate implementation defect | action-boundary canary | recorded; user decision on file |
| [N1](#n1-renamed-baseline-and-analysis-code-drift) | naming / code drift | pilot outputs; `src/oncorl/v2rl/analysis.py` | documented; code not changed |
| [P1](#p1-scripts-modified-after-their-registered-plans) | provenance | offline-critic and critic-fix studies | documented; not correctable |
| [D1](#d1-stale-references-in-historical-documents) | stale references | three historical documents | documented here |

## E1: frontier extrapolation

**Source:** `docs/v2_rl_engineering_audit.md` F3. Recomputed with `scripts/v2rl_audit.py frontier`, output in
`results/v2rl/bounded_k10/audit/frontier/frontier_support.csv`.

Matched-toxicity tumour control (`adj`) compares an arm with the tuned ANC-titration rules at the same days of severe
neutropenia (DSN). Before the audit, reports used a straight line through the κ = 10 and κ = 15 rules, whose support
is DSN 6.9–11.1 on validation patients 100–199. Coordinated MATD3 with n = 3 sat at DSN 14.0–15.2, outside that
support. The audit recomputed every value with the full piecewise-linear frontier through the κ = 5, 10, 15 and 20
rules, which covers DSN 4–20.

| contrast (coordinated MATD3 n = 3, clean, best.pt) | reported | corrected | bootstrap 95% | seed-level t 95% |
|---|---|---|---|---|
| C3 − C1 (n = 3 minus n = 1) | −0.096 | **−0.010** | [−0.041, +0.059] | [−0.042, +0.085] |
| C3 − titrate-κ10 rule | −0.111 | **−0.026** | [−0.044, +0.016] | [−0.006, +0.017]† |
| interaction (E_MAT − E_TD3), point | −0.079 | **+0.006** | | |
| A3 − rule (TD3 n = 3), unchanged | −0.059 | −0.059 | [−0.101, −0.021] | [−0.107, −0.011] |

† Centred on the mean of per-seed `adj` (+0.006), not on the arm-level point (audit F10).

- **Conclusions that stand:** no critic-accuracy gain from n = 3, no detectable n = 3 benefit, and 2 of 5 coordinated
  seeds collapsed. The size of the coordinated n = 3 matched-toxicity deficit was overstated about fourfold.
- **History study:** only four ablation rows were outside support. The largest change is TD3-history "no-tox":
  −0.193 → −0.128. The primary contrasts were within support.

## E2: bootstrap intervals narrower than seed-level intervals

**Source:** `docs/v2_rl_engineering_audit.md` F4.

With five seeds, the hierarchical percentile bootstrap (patients and seeds resampled) was about 20–25% narrower than
a seed-level Welch t interval. Percentile bootstraps are known to under-cover with very few clusters. **From the audit
onward, a difference is called only if both intervals exclude zero** (`scripts/v2rl_bounded_stats.py`). The pilot,
κ = 10, history, coordinated and n-step reports predate this rule.

Recomputed contrasts of the coordinated report (clean, best.pt):

| contrast | bootstrap (as reported) | seed-level Welch t | called under both-intervals rule? |
|---|---|---|---|
| C − B, matched-toxicity tumour control | +0.055 [+0.007, +0.101] | [−0.003, +0.113] | no |
| C − B, raw tumour control | +0.060 [+0.023, +0.101] | [+0.016, +0.104] | yes |
| C − A, matched-toxicity tumour control | +0.027 [−0.024, +0.076] | [−0.035, +0.088] | no (as reported) |

Here B is hard-min MATD3 with the executed-dose critic, C is coordinated MATD3 and A is TD3.

## R1: original TD3 versus the tuned titration rule

**Affects:** `docs/v2_rl_k10_study_report.md` ("A simple tuned ANC-guided titration rule beat every learned agent,
including TD3, at matched toxicity") and `docs/v2_rl_history_study_report.md` (arm A below the rule frontier).

**Re-analysis source:** `docs/v2_rl_structured_critic.md` §6.1 and §6.3, with the table in
`results/v2rl/structured_critic/online/report/contrasts_report_clean_best.csv`. It uses the both-intervals rule and the
piecewise frontier.

| contrast (validation 100–199, best.pt) | point | bootstrap 95% | seed-level t 95% | call |
|---|---|---|---|---|
| A1 − D, clean (original TD3 − titrate-κ10 rule) | −0.042 | [−0.086, −0.009] | [−0.089, +0.004] | no detectable difference |
| C1 − D, clean (coordinated MATD3 − rule) | −0.016 | [−0.061, +0.023] | [−0.072, +0.041] | no detectable difference |
| A1 − D, medium noise | −0.074 | | | lower (both intervals) |
| C1 − D, medium noise | −0.053 | | | lower (both intervals) |

- **What still holds:** no learned agent was shown to *exceed* the rule.
- **What changes:** on clean observations, original TD3 is not called *below* the rule under the stricter rule. With
  medium observation noise, both original learners are called lower.
- **Not recomputed with seed-level intervals:** the κ = 10 report's MATD3 − TD3 contrasts, and history arms B–D versus
  the rule.

## C1: canary evaluator parser defect

**Source:** `docs/v2_rl_engineering_audit.md` F16 and `docs/v2_rl_action_boundary_report.md` §4.

The canary evaluator parsed `sel_feasible`, which is stored as 1.0/0.0, as the string `"true"`, so criterion C6 could
never pass. The canary as run is recorded as **failed**. A corrected evaluation of the unchanged registered criteria
passed. The continuation was explicitly authorised by the user, and every record is kept:

- `results/v2rl/bounded_k10/canary/canary_result_as_run.json`
- `results/v2rl/bounded_k10/canary/canary_result_corrected.json`
- `results/v2rl/bounded_k10/canary/implementation_erratum.json`
- `results/v2rl/bounded_k10/canary/user_decision.json`

A regression test covers the parser (`tests/test_v2rl_canary.py`).

## N1: renamed baseline and analysis-code drift

- **Rename.** `label_reduction` in the pilot outputs is the PROPOSED two-draw rule now named `two_draw_reduction`
  (`src/oncorl/v2rl/policies.py`, class `LabelReductionObserved`). It is *inspired by* the label's neutrophil trigger
  but is not the label's exact rule (`docs/v2_rl_pilot_report.md`, naming note).
- **Code drift (not fixed; documentation only).** `src/oncorl/v2rl/analysis.py` (`paired_comparisons`) still lists
  `"label_reduction"` among its reference groups. Re-running `scripts/v2rl_evaluate.py` with agents would therefore
  omit the renamed rule from `paired_comparisons.csv`. On 2026-11-20 the current evaluator was confirmed to write the
  group name `two_draw_reduction`.
- **Stored pilot table.** `results/v2rl/pilot/eval/paired_comparisons.csv` came from an earlier version of that code. It
  has no `fixed_55` rows, which the current code would produce, so it cannot be regenerated exactly.

## P1: scripts modified after their registered plans

These two mismatches are documented rather than corrected. The registered bytes are not recoverable, because the
scripts were not under version control at the time.

| script | SHA-256 at tag `v2rl-snapshot-2026-11-20` | SHA-256 registered in | registered value |
|---|---|---|---|
| `scripts/v2rl_offline_critic.py` | `413bade682cc…` | `results/v2rl/offline_critic/plan.json` | `324652975e34…` |
| `scripts/v2rl_critic_fix.py` | `986ce0a9a713…` | `results/v2rl/critic_fix/offline/offline_plan.json` | `9bf831482803…` |

- The current `v2rl_offline_critic.py` equals the `base_script_sha256` registered by the *later* difference study
  (`results/v2rl/offline_critic_diff/plan.json`).
- Whether either edit changed the behaviour of the original studies is unknown.
- The mismatches are recorded in commit `f1ab708` and in the annotated tag `v2rl-snapshot-2026-11-20`.

## D1: stale references in historical documents

| document | stale item | current fact |
|---|---|---|
| `docs/v2_rl_matd3_diagnostics.md` | `learners.py` line numbers (`:288-296`, `:177-210`, `:131`, `:145`, `:152`) | Lines moved when later learner classes were added. Use names instead: `MATD3Learner.critic_input`, `_Learner._actor_step`, `_Learner.act`, `_Learner.update` in `src/oncorl/v2rl/learners.py`. `env.py:209` and `combiner.py:28` are still correct. |
| `docs/v2_rl_architecture.md` §7 | `ruff check scripts src tests` presented as part of the test commands | At tag `v2rl-snapshot-2026-11-20` it reports 55 pre-existing style findings, left unfixed because three are in the hash-frozen `src/oncorl/v2rl/learners.py`. |
| `docs/v2_rl_architecture.md` §5, §7 | no structured-critic learners; `scripts/v2rl_evaluate.py` as the evaluator | Structured critics: `docs/guides/rl_algorithms.md`. From the coordinated study onward, evaluation used `scripts/v2rl_coordinated.py evaluate` / `merge`. |
| `docs/v1_ahn_benchmark.md` (the former root README) | "78 tests"; multi-agent RL "deferred" | The suite now runs 344 tests. Multi-agent RL was studied in v2. |

The current, maintained description of the system is `docs/guides/architecture.md`.
