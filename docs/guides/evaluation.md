# Evaluation guide

> **Simulation only.** Evaluations run policies on synthetic patients in a jointly unvalidated simulator. Nothing
> here is a dosing recommendation.

`src/oncorl/v2rl/evaluation/` is the canonical, reusable evaluator for new OncoRL experiments (Phase 2 Batch 3,
2026-11-21). The historical evaluators are unchanged and remain the record of how each study was run. The reference
implementation is `scripts/v2rl_coordinated.py` (`evaluate`, `merge`, `verify`), which evaluated every study from
the coordinated study onward. The tests compare the canonical package with it exactly, and with the pilot evaluator
where the two overlap.

## 1. What is evaluated, and how

- **Episodes.** One episode is one policy on one key: (patient, ANC model, noise level, noise replicate). It uses
  the unchanged `oncorl.v2rl.rollout.run_episode` and `DosingEnv`, with the experiment config's environment and
  reward specs, noise master seed and κ.
- **Common random numbers.** Patient parameters come from the cohort master seed. Observation noise comes from
  (noise master seed, cohort, patient, ANC model, replicate). Every policy therefore meets the same patients and the
  same noise draws, and results do not depend on task order, worker count or process.
- **Policies.** Learned agents act deterministically (no exploration noise) through the historical interface,
  `act(env)`. The recorder reads only `env.observation(...)`, the measured observation the agent uses anyway.
  Rule policies are those of `oncorl.v2rl.policies.make_policy`. Since Batch 4 they decide from a read-only
  `MeasuredView` (see the architecture guide §4). The environment enforces mandatory holds.
- **Patient sets** (the `source` column), as defined historically:

| source | patients | noise replicate | historical use |
|---|---|---|---|
| `report` | validation `eval.report_patient_start` … +`eval.report_patients` (100–199) | `eval.noise_replicate` | primary reporting |
| `confirm` | validation 25–99 | `eval.noise_replicate` | secondary (coordinated and κ = 10 studies) |
| `selection` | validation 0 … `train.selection_patients` − 1 | 0 | checkpoint-selection set |
| `tune` | training 0–99 | 0 | rule tuning (κ = 10 study) |
| `project` | training 0–49 | 0 | schedule projection |

Each set is crossed with every ANC model in `env.anc_sets`. Custom `PatientSet`s (validation or training range,
replicate) are allowed and recorded. The **test cohort is never built**, and the one-shot **audit cohort is not
available**: it is evaluated exactly once by `scripts/v2rl_audit_cohort.py`.

## 2. Public API

```python
from oncorl.v2rl.evaluation import EvaluationPlan, PolicySpec, tuned_rules, reference_rules, run_plan, write_evaluation

plan = EvaluationPlan(
    config="configs/v2rl/pilot.yaml",                 # explicit; nothing is hard-coded
    policies=(PolicySpec.agent("results/v2rl/pilot/td3_clean_k10/seed_0"),
              *tuned_rules("results/v2rl/study_k10/tuned_baselines.json"), *reference_rules()),
    sources=("report", "confirm"), noise_levels=("clean", "medium"),
    last_checkpoint_sources=("report",), keep_observation_sources=("report",))
result = run_plan(plan, workers=8)                    # episodes, visits, observations, obs_index
write_evaluation(result, "<scratch>/eval")            # never overwrites; refuses results/
```

| module | contents |
|---|---|
| `plan` | `EvaluationPlan`, `PatientSet`, `historical_patient_set`, `PolicySpec` (`agent`, `rule`, `with_checkpoint`), `tuned_rules`, `reference_rules`, `check_checkpoints` |
| `recorders` | `EPISODE_COLUMNS`, `EPISODE_KEY`, `visit_columns`, `UNITS`, `AgentRecorder`, `annotate` |
| `runner` | `run_task` (one episode), `run_plan`, `build_tasks`, `EvaluationResult` |
| `io` | `write_evaluation`, `read_evaluation`, `validate_tables`, `merge_evaluations`, `verify_against` |

The plan's task order is the coordinated evaluator's: per noise level, per source, agents then rules; then the
last-checkpoint agents on their sources. Agent names follow the historical convention: `<group>/seed_<k>`, with
`@last` appended for `last.pt`.

## 3. Exact parity with the historical evaluators

| check | result |
|---|---|
| patient sets and noise variates vs `v2rl_coordinated._keys` and `v2rl_study._keys` | identical keys and noise draws |
| task list vs what `v2rl_coordinated.py evaluate` would run (pool intercepted) | identical, including the full 55,400-episode count |
| `run_task` vs `_eval_one`: every coordinated rule; smoke-trained TD3, hard-min MATD3, coordinated and bounded MATD3 (best and last) | identical episode rows, visit rows (key order included) and observations |
| rule baselines and an agent vs the pilot `v2rl_evaluate._work` | identical on every shared column (see §5 for labelling) |
| statistical input tables, and contrasts computed from them | identical |
| end to end: the canonical CLI vs `scripts/v2rl_coordinated.py evaluate` (subprocess, smoke agents, all rules) | `episodes.csv` byte-identical; `visits.csv.gz` and `obs_index.csv.gz` identical after decompression; observation arrays identical |
| canonical `merge` vs historical `merge` on valid parts | identical content (`episodes.csv` byte-identical; gzip files identical after decompression; observation arrays identical) |
| **saved research rows** (needs artifacts): coordinated study (16 rules; TD3, hard-min MATD3, coordinated MATD3; best and last), bounded study (bounded MATD3), structured study (TD3 and coordinated MATD3 with the structured critic) | every sampled episode and visit **exact at the saved `%.6g` precision**; no discrepancy found |

## 4. Command line

```bash
# rule-only evaluation: no placeholder run directory needed
python -m oncorl.v2rl.evaluation run --config configs/v2rl/pilot.yaml \
    --tuned-rules results/v2rl/study_k10/tuned_baselines.json --reference-rules --out <scratch>/rules

# agents and rules, as the coordinated study did
python -m oncorl.v2rl.evaluation run --config configs/v2rl/pilot.yaml --agents <run>/seed_0 <run>/seed_1 \
    --tuned-rules results/v2rl/study_k10/tuned_baselines.json --reference-rules --workers 8 --out <scratch>/eval

python -m oncorl.v2rl.evaluation plan ... --write plan.json   # summary and a reusable plan file (run --plan plan.json)
python -m oncorl.v2rl.evaluation validate --eval <dir>
python -m oncorl.v2rl.evaluation merge --parts <dirA> <dirB> --out <scratch>/merged
python -m oncorl.v2rl.evaluation verify --eval <new dir> --saved <saved dir or episodes.csv> [--report rep.json]
```

Options: `--sources`, `--noise`, `--rule NAME=JSON`, `--last-checkpoint-sources` / `--no-last-checkpoint`,
`--no-observations`, `--limit N` (smoke tests), `--workers N`, `--no-provenance`.

- `--out` is required. Existing files are never overwritten, and directories inside `results/` are refused (exit 1).
  Invalid plans or inputs exit 2. `verify` exits 1 on a mismatch.
- Missing or unreadable checkpoints fail before any episode runs.

**Output schemas** (the historical layout):

| file | content |
|---|---|
| `episodes.csv` | `EPISODE_COLUMNS`: patient_id, anc_set, noise, log_ratio_d189, pct_change_d189, tumour_control, dsn_days, anc_nadir, longest_severe_run_days, prolonged_severe, cum_dose, n_doses, forced_holds, requested_holds, progression_obs, best_pct_true, pr_true_any, dsn_exceeds_kappa, policy, tumour_return, cost_return, lagrangian_return, n_visits, override_rate, group, kind, source, seed, ckpt. Key: (policy, source, noise, patient_id, anc_set) |
| `visits.csv.gz` | visit, visit_day, dt_days, oncology_proposal, ceiling, request, dose, held, hold_reason, ceiling_binding, anc_visit_measured, anc_visit_true, severe_days, tumour_r, cost, obs_<recorded features>, policy, patient_id, anc_set, noise, group, source, ckpt, and `seq_*` for coordinated learners |
| `obs_index.csv.gz`, `obs_<group>.npz` | observations of report-source agents (best checkpoint) |
| `evaluation_metadata.json` | schema `oncorl.v2rl.evaluation-run/1`, the plan (repository-relative paths, home directory masked), task summary, config and checkpoint SHA-256, row counts, output hashes, provenance, timestamps |

Units are listed in `recorders.UNITS` (DSN in days with true ANC < 0.5 ×10⁹/L, doses in mg/m², tumour control as
−log of the true SLD ratio). Numbers are written with `%.6g`, as historically.

## 5. Inconsistencies between the historical evaluators

None changes a scientific value. All are documented here, not corrected in the historical files.

| # | finding | canonical behaviour |
|---|---|---|
| 1 | The pilot evaluator (`v2rl_evaluate.py`) names the group column `policy_group` and writes `kind = "baseline"` for every rule. The coordinated evaluator writes `group` and the rule's own kind (`fixed`, `titrate`, …). The pilot also has no `source`, `seed` or `ckpt` columns and no per-visit features | coordinated schema; values identical on shared columns |
| 2 | Evaluators record different per-visit features: the κ = 10 study recorded `toxh_depth_last` and lacks `tox_n_below_1_course` and `tox_below_hold` | the coordinated feature set by default; configurable |
| 3 | The κ = 10 study evaluator adds `ablate` and `resistance_scale`; the audit-cohort evaluator writes `source = "audit"`, `kind` in {`agent`, `rule`, `fixed100`}, `share_doses_ge99` and `share_held`, and saves no visits | not reproduced (the ablation and resistance studies, and the audit cohort, are outside this package) |
| 4 | `v2rl_coordinated.py evaluate` requires `--runs` even for rule-only evaluations (a placeholder directory was used) | agents optional |
| 5 | The historical `merge` concatenates parts silently, including duplicated episodes or mismatched schemas | rejected with an error |
| 6 | The historical scripts use `configs/v2rl/pilot.yaml` and the tuned-rule file as paths relative to the working directory | explicit `--config` / plan paths |
| 7 | `ckpt` is an empty string for rules, written as an empty field and read back as missing | unchanged (format artifact) |
| 8 | Visit column order depends on which record comes first (pandas orders columns by first appearance), so `seq_*` columns can sit in different positions in different files | same procedure, so same order |
| 9 | Historical `.gz` files embed a write timestamp, so identical content gives different bytes | timestamp zeroed; content identical |
| 10 | The pilot's stored `paired_comparisons.csv` predates the renamed baseline (errata N1) | see the statistics guide |

## 6. Limitations

- Learned agents (`AgentPolicy`, `AblatedAgentPolicy`) still receive the environment object through the historical
  `act(env)` interface and read only `env.observation()`. They were left unchanged on purpose, because they are on
  the historical training path. Rule policies are bounded by the `MeasuredView` (Batch 4).
- Diagnostic evaluations (intervention, ablation, resistance sensitivity, critic probes) and the audit cohort remain
  in their scripts.
- Summary tables of the pilot evaluator (`summary.csv`, `noise_degradation.csv`, `matd3_actions.csv`) and the
  figures are not ported. Statistics live in `oncorl.v2rl.stats`.
- A full evaluation takes a single process about 0.25 s per episode, so use `--workers`.
