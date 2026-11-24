# Study registry

> **Simulation only.** Synthetic patients drawn from published population models; no clinical claims. The study
> registry is a configuration and validation layer. It trains, evaluates and draws nothing, and it does not change
> any simulator, environment, reward, policy, learner, evaluation or statistical method.

`oncorl.v2rl.studies` (Phase 2 Batch 7) lets several researchers declare comparisons between existing and new agents
under controlled conditions. A study file names the arms, their agents, configurations, seeds and checkpoints, the
environment, the cohorts and how each is used, the evaluation protocol, the statistical design and calling rule, and
where the outputs go. Validation checks all of it against the existing canonical components: the agent registry
([agents.md](agents.md)), the cohort ledger ([cohort_ledger.md](../research/cohort_ledger.md)), the evaluation plan
([evaluation.md](evaluation.md)), the statistics ([statistics.md](statistics.md)), provenance hashing and artifact
path safety. It duplicates none of them.

## 1. A study file (`oncorl.study/1`)

YAML or JSON, one mapping. Paths are repository-relative POSIX paths; absolute paths, `..`, `.` and backslashes are
refused. Unknown fields are refused. Nothing is filled in silently: optional evaluation fields left unset take the
`EvaluationPlan`'s documented defaults, which `describe` and `plan` print.

| field | content |
|---|---|
| `schema` | `oncorl.study/1` |
| `id`, `title`, `status`, `description`, `hypothesis` (optional) | `id` matches `[a-z][a-z0-9_]{2,63}` and is unique in its directory. `status` is `draft` (under development), `example` (illustrative, over existing materials; claims no result) or `template` (an illustrative skeleton; never executable) |
| `environment` | `config`: the experiment configuration whose environment, reward, noise seed and cohort seed define every episode; `sha256` (optional) pins it |
| `cohorts` | uses of registered cohorts: `{role, cohort, index, patients: [start, stop)}`, with role `training`, `tuning`, `selection` or `evaluation` |
| `arms` | one or more arms (below); ids follow the statistical design's label rule `[A-Za-z0-9_]+` |
| `evaluation` | `protocol` (`canonical` or `external`), `sources` (historical source names or patient sets), `noise_levels`, optional `tuned_rules`, `reference_rules`, `last_checkpoint_sources`, `keep_observation_sources` |
| `statistics` | `design`: a built-in design name (`bounded_k10`, `structured_k10`, …) or an inline `StudyDesign`; `calling_rule`: stated explicitly (`historical_both_intervals` or `direction_consistent`) |
| `outputs` | `dir` under `results/studies/`; `provenance`: the records its runs must keep (`run_metadata`, `checkpoint_sha256`, `evaluation_plan`, `evaluation_provenance`, `study_fingerprint`) |

**Agent arm** (`kind: agent`):

- **Required:** `agent` (registered identifier or alias), `group` (the evaluation group, which is the run folder
  name for historical runs), `observation_layout` and `seeds`.
- **Optional:** `implementation`, which must equal the registered one; `agent_config`, an inline mapping parsed by
  the agent's registered parser; `training: {config, entry_point}`; `checkpoints: {runs, checkpoint}` (run
  directories `<runs>/seed_<k>`, checkpoint `best`, `last` or a file name); and `evaluation_adapter`, a
  `module:qualname` reference, never imported.

Arms do not have to share a learner class, training loop, checkpoint format or action structure.

**Rule arm** (`kind: rule`): `rule`, `group` (the rule name), and exactly one of `parameters` (inline) or
`parameters_from` (a tuned-baselines JSON file, read but never re-tuned).

## 2. Validation

`validate_study_file(path)` and `python -m oncorl.v2rl.studies validate PATH` return findings at four levels:

- `error`: the study is invalid.
- `pending`: valid so far, but not executable yet. Examples: an arm without checkpoints, or an adapter that still has
  to be written.
- `warning`: worth a look.
- `note`: information only.

A study is **valid** with no errors, and **executable** when it is also free of pending items and not a template. In
a `template`, five kinds of problem are reported as pending instead of errors: an unregistered agent, a missing agent
configuration, a missing referenced file, a missing checkpoint and a missing evaluation interface (codes
`unknown_agent`, `agent_config_missing`, `reference_missing`, `checkpoint_missing`, `evaluation_interface`). Every
other check applies unchanged: schema, cohorts, statistics, outputs and provenance.

| area | what is checked |
|---|---|
| environment | the file exists; its optional pin matches; the frozen loader accepts it; its `cohort_master_seed` is the ledger's (20261112) |
| agents | registered (an alias is resolved and noted, and the file is not rewritten); the implementation matches; the observation layout is supported by the agent and, for canonical evaluation, by the environment; the configuration passes the agent's own validation (historical learners: the frozen `AgentSpec` rules and the explicit settings of the sequential types); inline and training configurations agree; a training configuration's environment, reward or noise seed differing from the study's is a warning |
| checkpoints | each `<runs>/seed_<k>` checkpoint exists. A listed artifact must match `ARTIFACTS.sha256`. The header (read with `torch.load(weights_only=True)`, no learner built) must belong to the arm's agent and match its observation layout, configuration and the environment's `max_dose`. The group must equal the runs folder name |
| evaluation | canonical arms must be historical-format checkpoints that `AgentPolicy` can wrap. Any other agent needs a declared adapter (pending) or `protocol: external` (note); it is never assumed compatible. The derived `EvaluationPlan` must be valid, and rule parameters must agree with tuned and reference rules of the same name |
| cohorts | see §3 |
| statistics | the design is valid; its arms are agent arms with the same groups; the comparator rule and every frontier rule are evaluated; arms of one seed family share seeds; the calling rule exists; arms in no contrast and a design κ that differs from the environment's are warnings |
| outputs | under `results/studies/`, with no historical file beneath it and no symbolic link on the way; an existing non-empty directory is a warning. The provenance records must include `study_fingerprint`, plus `run_metadata` if an arm still has to be trained and `checkpoint_sha256` if checkpoints are evaluated |
| registry | no other study file in the same directory uses the same `id` |

**Validation only reads.** It writes no file and draws no patient: episode counts come from the patient-set
definitions, never from building a cohort. It builds, trains and evaluates nothing, and consumes no random number.
Agent plugins are imported only when asked (`--plugin MODULE`); a study file never causes code to be imported.

## 3. Cohort rules

A study may use only registered cohorts, and only for the purposes recorded in the ledger:

| cohort | permitted roles | anything else |
|---|---|---|
| 0 `train` | training, tuning | evaluation is refused as leakage (results may not be reported on training patients) |
| 1 `validation` | selection, evaluation | — |
| 2 `test` | none | training, tuning or selection is refused as leakage; evaluation needs explicit research approval (the RL pipeline never builds it) |
| 3 `audit` | none | consumed one-shot confirmation; never reused |
| 4–9 | none | consumed by their studies; reuse needs explicit research approval |
| 10 `showcase_demo` | none | showcase patients only, not research evidence |

The following are also refused:

- **Unregistered indices.** A new cohort needs explicit research approval and a ledger entry before any patient is
  drawn. The registry reports the next free index (11) but never allocates it.
- **Ledger mismatches.** An index or name that collides with the ledger, and patient ranges beyond a cohort's
  registered extent.
- **Selection/reporting overlap.** Validation patients may not be used both for checkpoint selection and for
  reporting. The selection patients come from each arm's own run configuration (`train.selection_patients`) and from
  the declared selection uses. The reporting patients come from the evaluation sources and the declared evaluation
  uses. Reporting on the `selection` source, or on training-cohort sources (`tune`, `project`), is therefore refused.
- **Undeclared uses.** Agent arms need a declared training use and selection use, every study an evaluation use, and
  tuned rules a tuning use (train 0–99). Every evaluation source must lie inside a declared evaluation use.

## 4. Fingerprint

`StudyReport.fingerprint` is `sha256:` followed by the SHA-256 of the canonical JSON (sorted keys, compact, ASCII) of:

- the schema id `oncorl.study-fingerprint/1`;
- the parsed specification, with each agent's resolved canonical identifier and implementation reference, and with a
  built-in design expanded to its definition;
- the SHA-256 of every referenced file: the environment and training configurations, rule-parameter and tuned-rule
  files, and checkpoints. A checkpoint listed in `ARTIFACTS.sha256` contributes its listed digest, so a fresh clone
  without artifacts computes the same value. A missing file is recorded as missing.

**What changes it:** any value in the study, any byte of a referenced file, or a change to a built-in design.

**What does not:** formatting, comments, key order, or writing an alias instead of the identifier.

**What it does not cover:** the code. The implementation reference is included, but not its source. The git commit,
package versions, source-file hashes and output hashes are recorded per run by the existing provenance:
`run_metadata.json` from `scripts/v2rl_train.py`, the evaluation CLI's provenance, `python -m oncorl.provenance`, and
`python -m oncorl.artifacts verify`. A matching fingerprint shows that the same specification and inputs were used.
**It does not by itself guarantee that an experiment reproduces.**

## 5. Command line

```bash
python -m oncorl.v2rl.studies list [DIR] [--json]                      # default: configs/studies
python -m oncorl.v2rl.studies validate PATH [--no-artifact-check] [--json]
python -m oncorl.v2rl.studies describe PATH [--no-artifact-check] [--json]
python -m oncorl.v2rl.studies plan PATH [--no-artifact-check]          # dry run
python -m oncorl.v2rl.studies --plugin mylab.agents validate PATH      # include agents registered by a module
```

`--no-artifact-check` skips reading checkpoints; absent ones become notes, which is the fresh-clone view. `plan`
prints the resolved study plan without running anything. It shows the pending items, the canonical `EvaluationPlan`
as JSON, and the episode and task counts. It lists any agent arm left out of the plan and, for an executable study,
the evaluation command that a researcher may choose to run:
`python -m oncorl.v2rl.evaluation run --plan <file> --out <outputs.dir>/evaluation`. Exit status:

- 0: success;
- 1: invalid, or for `list`, an unreadable file or a duplicate id;
- 2: a usage error, for example a plugin that cannot be imported.

## 6. Example studies (`configs/studies/`)

| file | status | validation |
|---|---|---|
| `example_td3_vs_tuned_rule_k10.yaml` | example | valid and executable with the checkpoints present. It restates the A1 − D contrast of the built-in designs `bounded_k10` and `structured_k10` over the existing pilot TD3 checkpoints and tuned rules |
| `example_matd3_vs_structured_td3_k10.yaml` | example | valid and executable with the checkpoints present. Coordinated MATD3 (C1) versus TD3 with the structured critic (A2, written with the alias `td3s`): two learner classes with their own training configurations. Its A2 − C1 contrast was **not** a registered contrast of any historical design |
| `template_custom_multiagent.yaml` | template | valid, not executable, 4 pending items: the agent `comm_marl` is not registered, its training configuration does not exist, it has no checkpoints, and its evaluation adapter is not implemented |

None of the three has been run, and none records or claims a result. The historical results are in
[docs/research/](../research/index.md).

## 7. Working as two (or more) contributors

1. **Implement agents independently**, each in its own module or package, never in the hash-frozen files. Each agent
   may have its own configuration schema, architecture, training loop, checkpoint format and action structure.
2. **Register** each agent with `oncorl.v2rl.agents.register_agent` and complete metadata ([agents.md](agents.md) §5).
   Use distinct identifiers; collisions are refused.
3. **Declare compatibility** in the metadata: observation layouts, action components and dose mapping, checkpoint
   format, evaluation interfaces and training entry point. Nothing is inferred from registration.
4. **Define arms** in one study file per comparison: each contributor's agent as an agent arm, next to existing
   learned arms and rules. Arms do not need to share anything except the evaluation protocol and the design.
5. **Select approved cohorts only.** Train on `train` (0); select checkpoints and report on disjoint `validation`
   patients (1). Any other cohort, or a new one, needs explicit research approval and a ledger entry first.
6. **Evaluate under the shared protocol.** For historical-format agents, use the canonical `EvaluationPlan` that
   `plan` prints. Any other agent needs an adapter that produces the canonical episode schema; until it exists, the
   arm stays pending.
7. **Preserve provenance.** Train into `results/studies/<id>/` with `run_metadata.json`, keep checkpoint hashes, the
   evaluation plan and its provenance, and record the study fingerprint with the results. Never write into
   historical result directories.
8. **Compare with the canonical statistics** (`python -m oncorl.v2rl.stats`) using the study's design and its stated
   calling rule. Report every seed, and make no clinical claim.

Before starting, each contributor runs `python -m oncorl.v2rl.studies validate` on the study and resolves every
error. The [contribution checklist](agents.md#contribution-checklist-for-a-new-agent) lists the steps for a new agent.

## 8. What is historical, what is infrastructure, what is future

- **Historical reproducibility (unchanged).** The frozen files, the 779-file manifest, the 937 artifacts, the
  registrations, the Batch 0 goldens and the historical scripts are untouched. The study registry reads historical
  configurations, tuned rules and checkpoint headers, and writes nothing.
- **Current engineering infrastructure (this batch).** Schema, parsing, validation, fingerprint and command line.
  The examples validate against existing materials.
- **Future experimental capability (not provided).** Running a study end to end, training a new agent, evaluating a
  non-historical agent through the canonical runner, and drawing a new cohort all need further, separately
  approved work: an agent's own training entry point, an evaluation adapter, and research approval for any cohort.

## 9. Evidence

`tests/test_v2rl_studies.py`:

- **Parsing:** round trips, and 41 kinds of structural error, each reported with its location.
- **Examples:** valid in both the fresh-clone view and with the checkpoints present.
- **Agents:** heterogeneous arms; agent-registry integration; a registered future agent is declared but not assumed
  compatible.
- **Leakage:** every cohort restriction and leakage path.
- **References:** duplicate ids, missing and corrupted checkpoints, header mismatches, invalid references and
  output-path safety.
- **Statistics:** designs are checked against the study.
- **Fingerprints:** deterministic and canonical, they cover referenced files and do not depend on artifact
  availability.
- **Side effects:** no patient draw, training, construction, file write or RNG change during import, listing or
  validation.
- **Parity:** the derived `EvaluationPlan` and design equal the canonical components built directly, and the episode
  and task counts equal `EvaluationPlan`'s own.
- **Command line:** covered.

## 10. Limitations

- **Only historical-format agents run through the canonical runner.** A future agent can be declared and validated,
  but it needs an adapter before the canonical evaluation can run it.
- **Some checks are against declarations.** For an agent without a checkpoint inspector, compatibility with its own
  checkpoints cannot be checked.
- **Selection patients are known only from historical-format runs.** They are read from a run's `config.yaml`; for
  other agents, leakage is checked only against the declared uses.
- **The schema is deliberately small.** It has no hyperparameter search, orchestration, distributed runs or
  automatic cohort generation.
- **Plugins are imported only on request.** The registry is process-local, so `--plugin` is needed for agents
  registered by other modules.
