# OncoRL documentation

> **Simulation only.** OncoRL studies chemotherapy dosing in synthetic patients. Nothing here is clinically validated,
> and nothing is a dosing recommendation.

## Start here

| if you are… | read |
|---|---|
| an **AI/ML engineer** evaluating the technical work | [`guides/architecture.md`](guides/architecture.md) → [`guides/rl_algorithms.md`](guides/rl_algorithms.md) → [`research/index.md`](research/index.md) |
| a **researcher** reproducing experiments | [`guides/reproducibility.md`](guides/reproducibility.md) → [`research/index.md`](research/index.md) → [`research/integrity.md`](research/integrity.md) → [`research/errata.md`](research/errata.md) |
| a **healthcare-AI reviewer** | [`limitations.md`](limitations.md) → [`research/integrity.md`](research/integrity.md) → [`research/index.md`](research/index.md) (verdicts and caveats) → `pharmacometric_v2.md` |
| a **developer** extending the simulator or algorithms | [`guides/architecture.md`](guides/architecture.md) §8 → [`guides/agents.md`](guides/agents.md) → [`guides/studies.md`](guides/studies.md) → [`guides/baselines.md`](guides/baselines.md) → [`research/cohort_ledger.md`](research/cohort_ledger.md) → [`research/integrity.md`](research/integrity.md) §4 (files that must not change) |

## Current guides (maintained)

| document | content |
|---|---|
| [`guides/architecture.md`](guides/architecture.md) | whole-repository architecture; biological simulation; measured versus hidden state; RL interaction; training and evaluation pipeline (Mermaid diagrams) |
| [`guides/rl_algorithms.md`](guides/rl_algorithms.md) | TD3 and every MATD3 variant, structured critics, hyperparameters, checkpoints, limitations |
| [`guides/baselines.md`](guides/baselines.md) | v1 and v2 baselines, tuned rule families, the matched-toxicity frontier |
| [`guides/reproducibility.md`](guides/reproducibility.md) | install, tests, verified and inferred commands, artifacts |
| [`guides/evaluation.md`](guides/evaluation.md) | canonical evaluation package: plans, patient sets, exact parity with the historical evaluators, `python -m oncorl.v2rl.evaluation` |
| [`guides/statistics.md`](guides/statistics.md) | canonical statistics package: current vs legacy methods, exact parity, edge cases, `python -m oncorl.v2rl.stats` |
| [`guides/agents.md`](guides/agents.md) | agent registry: identifiers, aliases, metadata, validated construction and checkpoint loading; registering new agents; contribution checklist; `python -m oncorl.v2rl.agents` |
| [`guides/studies.md`](guides/studies.md) | study registry: the `oncorl.study/1` schema, validation (agents, cohorts and leakage, checkpoints, evaluation, statistics, outputs), fingerprints, example studies, two-contributor workflow, `python -m oncorl.v2rl.studies` |
| [`guides/diagnostics.md`](guides/diagnostics.md) | cohort ledger and validated drawing; critic probes, interventions, counterfactual comparisons and integrity checks extracted from the scripts; deferred components |
| [`limitations.md`](limitations.md) | clinical, simulator, RL, statistical and reproducibility limitations |

## Research record

| document | content |
|---|---|
| [`research/index.md`](research/index.md) | every study: question, config, scripts, results, verdict, caveats; glossary |
| [`research/errata.md`](research/errata.md) | corrections and later re-analyses (E1, E2, R1, C1, N1, P1, D1) |
| [`research/integrity.md`](research/integrity.md) | data partitions, pre-registrations and gates, hash records, statistical conventions |
| [`research/cohort_ledger.md`](research/cohort_ledger.md) | synthetic-cohort indices in use (next free: 11) |

## Historical documents (preserved as written)

These are the records of each phase. Four of the study reports carry a short notice at the top pointing to
[`research/errata.md`](research/errata.md). Otherwise the bodies are unchanged.

| document | phase | content |
|---|---|---|
| [`v1_ahn_benchmark.md`](v1_ahn_benchmark.md) | v1 | the former root README: setup, results, limitations of the AhnChemoEnv TD3 benchmark |
| [`architecture.md`](architecture.md) | v1 | v1 layout, execution flow, seeding, outputs |
| [`mathematical_model.md`](mathematical_model.md) | v1 | AhnChemoEnv equations, reward and noise, as implemented upstream |
| [`td3_explained.md`](td3_explained.md) | v1 | TD3 derivation, code map and observed behaviour |
| [`upstream_environment.md`](upstream_environment.md) | v1 | DTRGym provenance, dependency pins, preserved quirks |
| [`pharmacometric_v2.md`](pharmacometric_v2.md) | v2 simulator | models, equations, provenance, assumptions, variability, limitations |
| [`reward_design_study.md`](reward_design_study.md) | v2 simulator | reward-formulation analysis (no agent trained) |
| [`rl_environment_spec.md`](rl_environment_spec.md) | v2 simulator | proposed environment, **not implemented** (superseded) |
| [`v2_rl_architecture.md`](v2_rl_architecture.md) | v2 RL | pipeline design record as of 2026-11-15 (no structured critics) |
| [`v2_rl_pilot_report.md`](v2_rl_pilot_report.md) | v2 RL, S3 | two-seed pilot |
| [`v2_rl_k10_study_report.md`](v2_rl_k10_study_report.md) | S4 | TD3 vs MATD3 at κ = 10 (erratum notice) |
| [`v2_rl_history_study_report.md`](v2_rl_history_study_report.md) | S5 | treatment-history features (erratum notice) |
| [`v2_rl_matd3_diagnostics.md`](v2_rl_matd3_diagnostics.md) | S6 | why MATD3 underperformed |
| [`v2_rl_coordinated_matd3_report.md`](v2_rl_coordinated_matd3_report.md) | S7 | sequential coordinated MATD3 (erratum notice) |
| [`v2_rl_nstep_report.md`](v2_rl_nstep_report.md) | S8 | n-step critic targets (erratum notice) |
| [`v2_rl_engineering_audit.md`](v2_rl_engineering_audit.md) | S9 | engineering and mathematical audit; source of errata E1/E2 |
| [`v2_rl_action_boundary_report.md`](v2_rl_action_boundary_report.md) | S10 | clamp-free MATD3, gates, canary, audit cohort |
| [`v2_rl_offline_critic_benchmark.md`](v2_rl_offline_critic_benchmark.md) | S11 | offline critic benchmark |
| [`v2_rl_offline_critic_difference.md`](v2_rl_offline_critic_difference.md) | S12 | difference-supervised critic |
| [`v2_rl_critic_root_cause_and_fix.md`](v2_rl_critic_root_cause_and_fix.md) | S13 | critic root cause; class-balanced fix (NO-GO) |
| [`v2_rl_structured_critic.md`](v2_rl_structured_critic.md) | S14 | structured dose-effect critic, offline gate and online five-seed study |

Related outside `docs/`: `showcase/README.md` (showcase developer notes) and `results/pmx_v2/validation_report.md`
(simulator numerical verification).

## Conventions

- **Labels.** PUBLISHED / DERIVED / INFERRED / PROPOSED mark where a value or choice comes from
  (`src/oncorl/pmx/provenance.py`).
- **Calling rule.** "Called" means both the hierarchical bootstrap and the seed-level t interval exclude zero. This
  applies to studies from S9 onward.
- **Metrics.** TC = −log(SLD₁₈₉/SLD₀); DSN = days with ANC < 0.5 ×10⁹/L; `adj` = matched-toxicity tumour control
  ([`research/integrity.md`](research/integrity.md) §5).
