# results/studies/root_cause

Outputs of the root-cause investigation (research only; simulated patients). Report:
[`docs/root_cause_report.md`](../../../docs/root_cause_report.md); pre-registered corrections:
[`docs/root_cause_specification.md`](../../../docs/root_cause_specification.md). Reproduced by `scripts/root_cause.sh`.

| path | content | in git |
|---|---|---|
| `environment/` | Phase 1.1: integration accuracy vs the Radau reference, PK mass balance, no-dose dynamics, tumour closed form, reward identities, replay integrity, cross-architecture replay, replica validation | yes |
| `fairness/` | Phase 1.2: learning budgets per run (transitions, updates, update ratios, identical streams) and the fairness summary | yes |
| `reversal/` | Phase 1.3: Stage 1 vs Stage 3 configuration differences, training-log mechanisms per 250-episode bin, checkpoint learning curves on the screening scenario (adj vs published and richer frontiers) | summaries yes; `checkpoint_eval_medium.csv` (raw rows) no |
| `rules/` | Phase 1.4: richer rule families tuned on training patients 0–99 (`tuned_grid.csv`), selected rules per κ, every arm's adj against the published and richer frontiers | summaries yes; `rule_episodes.csv` no |
| `oracle/` | Phase 2.1 / 3: full-information oracle (greedy, uniform release, optimised; 100 pairs × 4 budgets), oracle vs policies, hierarchical oracle | yes |
| `planner/` | Phase 2.2: measured-information planner (belief, prior-only, privileged; 48 pairs × clean/medium), comparison and patient bootstrap | yes |
| `identify/` | Phase 2.3: dose effects, variance decomposition, supervised predictability (measured / privileged / dose-only), RL critic comparison, tumour-critic dose shape | summaries yes; `candidates_*.csv` (raw rows) no |
| `corrections/` | Phase 5: C1 boundary actor (statistics), C2 boundary policy iteration (runs: configs, selection, summaries; statistics; per seed) | summaries yes; raw rows, checkpoints and training logs no |
| `logs/` | stdout logs | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above | yes |

Development patients only (validation 25–99; mostly 25–49). Stored evaluations of validation 100–199 are re-scored
against the richer rule frontier but no new policy is evaluated there; the sealed test and audit cohorts are never
accessed.
