# Cohort ledger

> **Simulation only.** All cohorts are synthetic patients drawn from published population models. They are not a
> clinically validated population.

Every synthetic patient is defined by `oncorl.pmx.population.draw_patient(master_seed, cohort_name, cohort_index,
patient_index)`. The cohort index enters the NumPy `SeedSequence` spawn key, so two cohorts with different indices
can never share a random stream. **Reusing an index would silently reuse patients.** This ledger is the authoritative
list of indices in use.

- **Patient master seed:** `20261112` (`oncorl.pmx.population.DEFAULT_MASTER_SEED`; `cohort_master_seed` in every
  `configs/v2rl/*.yaml`).
- **Observation-noise master seed:** `7000001` (`noise.master_seed`), an independent stream keyed by cohort, patient,
  ANC model and replicate (`src/oncorl/v2rl/noise.py`).
- **Next free cohort index: 13.**

| index | name | patients | defined in | purpose | status |
|---|---|---|---|---|---|
| 0 | `train` | 1000 | `src/oncorl/pmx/population.py` (`COHORT_INDEX`) | RL training; rule tuning on patients 0–99 (`scripts/v2rl_study.py tune`) | in use |
| 1 | `validation` | 200 | same | 0–24 checkpoint selection · 25–99 confirmation · 100–199 reporting | in use; 100–199 reused across studies (audit F7) |
| 2 | `test` | 200 | same | held-out test cohort | never built by the RL pipeline (`src/oncorl/v2rl/data.py`); simulated once under a fixed regimen by `scripts/pmx_population_report.py`, with outcomes in `results/pmx_v2/population/test_cohort_*.csv` |
| 3 | `audit` | 200 | `scripts/v2rl_audit_cohort.py` | pre-registered one-shot confirmation of the action-boundary study | **consumed**: evaluated once (2026-11-15) |
| 4 | `offline_critic` | 48 | `scripts/v2rl_offline_critic.py` | offline critic benchmark (24 held-out evaluation patients) | consumed; later used as training data |
| 5 | `offline_critic2` | 80 kept (120 planned) | `scripts/v2rl_offline_critic_diff.py` | difference-supervised critic: 32 evaluation, 16 validation, 32 training; truncated at its pre-set time limit | consumed |
| 6 | `critic_fix_confirm` | 60 | `scripts/v2rl_critic_fix.py` | critic-fix offline gate (confirmation) | consumed: evaluated once |
| 7 | `structured_dev` | 32 | `scripts/v2rl_structured_critic.py` | structured-critic development (selection only) | consumed |
| 8 | `structured_confirm` | 60 | `scripts/v2rl_structured_critic.py` | structured-critic offline gate (confirmation) | consumed: evaluated once |
| 9 | `structured_posttrain` | 24 | `scripts/v2rl_structured_posttrain.py` | critic decision quality after online training | consumed |
| 10 | `showcase_demo` | 60 screened, 12 exported | `showcase/export_demo_data.py` | Hugging Face showcase: 4 patients per tumour-sensitivity tertile, selected under a fixed reference schedule | showcase only; not research evidence |
| 11 | `external_benchmark_test` | 200 | `src/oncorl/v2rl/contrib/extbench/patients.py` | external literature benchmark (`docs/research/external_benchmark_specification.md` §6): pre-registered one-shot held-out test cohort | registered 2026-11-28 before any draw; evaluated once, only after `results/studies/external_benchmark/heldout/preregistration.json` freezes the protocol |
| 12 | `bayes_lex_test` | 200 | `src/oncorl/v2rl/contrib/bayeslex/patients.py` | Bayesian-informed lexicographic TD3 (`docs/research/bayes_lex_specification.md` §7): pre-registered one-shot test cohort | registered 2026-11-29 before any draw; evaluated once, only after `results/studies/bayes_lex/test/preregistration.json` freezes the protocol |

Sizes come from the defining scripts and their reports. Cohort 5's truncation is described in
`docs/v2_rl_offline_critic_difference.md` (Design).

## Rules for new cohorts

1. Take the next free index (13) and add a row here **before** simulating any patient.
2. Use a new, descriptive `cohort_name`. Validate draws as `population.build_cohort` does: individualise under every
   ANC parameter set, and record exclusions explicitly without resampling.
3. Never build the `test` cohort (index 2) in RL code.

Collision guards exist in only two scripts: `scripts/v2rl_audit_cohort.py` and `scripts/v2rl_offline_critic.py` check
`population.COHORT_INDEX`. The other scripts rely on this ledger.
