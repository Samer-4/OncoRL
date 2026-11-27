# Agent registry

> **Simulation only.** Synthetic patients drawn from published population models; no clinical claims. The registry
> describes, builds and loads learning agents. It adds no behaviour, and it does not change any learner, simulator,
> environment, reward or policy.

`oncorl.v2rl.agents` (Phase 2 Batch 6A) gives every OncoRL v2 agent a stable identifier, a metadata record, a
validated factory and a checkpoint loader. The six historical learners are registered as the classes of the
hash-frozen `src/oncorl/v2rl/learners.py`, which stays the authoritative implementation. Agents written later
register through the same mechanism, without editing any historical code.

## 1. Registered agents

| id | class (`oncorl.v2rl.learners`) | family / variant | output per decision | aliases |
|---|---|---|---|---|
| `td3` | `TD3Learner` | td3 / single agent | 1 requested dose | `TD3Learner` |
| `matd3` | `MATD3Learner` | matd3 / independent actors, min-combiner | 2 proposals; the environment executes their minimum | `MATD3Learner` |
| `matd3_seq` | `SequentialMATD3Learner` | matd3 / sequential (toxicity-led) coordination | 1 request | `SequentialMATD3Learner` |
| `matd3_seq_bounded` | `SequentialBoundedMATD3Learner` | matd3 / sequential, headroom-bounded adjustment | 1 request | `SequentialBoundedMATD3Learner`, `matd3_seqb` |
| `td3_struct` | `TD3StructuredLearner` | td3 / structured dose-effect critic | 1 requested dose | `TD3StructuredLearner`, `td3s` |
| `matd3_seq_struct` | `SequentialStructuredMATD3Learner` | matd3 / sequential with a structured critic | 1 request | `SequentialStructuredMATD3Learner`, `matd3_seqs` |

The identifiers are the `agent.type` strings already stored in every configuration and checkpoint. The aliases are
the class names (each checkpoint's `kind`) and the run labels used in result folders (`matd3_seqb` from
`scripts/v2rl_train.run_name`; `td3s` and `matd3_seqs` from the structured study's `--run-name`). Aliases only
resolve; nothing is renamed, and no configuration or checkpoint is rewritten. Full metadata:
`python -m oncorl.v2rl.agents describe <id>`.

**Contributed agents.** These are not part of the six historical learners and are registered only when their package
is imported (`--plugin oncorl.v2rl.contrib.anc_first`):
- `td3_lex`, `td3_patient_constrained`, `td3_sepcrit` and `td3_shield`;
- the post-hoc wrapper `td3_rate_limited`.

They form a worked example of a new agent family with its own configuration, training loop, checkpoint format and
evaluation adapter. See [`docs/anc_first_k10_report.md`](../anc_first_k10_report.md).

The lexicographic multi-agent study adds two more (`--plugin oncorl.v2rl.contrib.lexmarl`):
- `lex_matd3`: lexicographic MATD3, a toxicity specialist that sets a dose ceiling at the patient-level feasibility
  boundary and an oncology specialist that chooses the fraction of it;
- `lex_sdc`: the single-agent decomposed control (one network with both heads and the same objectives).

The single-agent arms of that study reuse `td3_lex` unchanged, and the κ = 4 control is the historical `td3` trained
by the frozen trainer. See [`docs/lexmarl_specification.md`](../lexmarl_specification.md) and
[`docs/lexmarl_report.md`](../lexmarl_report.md).

The architecture-screening study adds five more (`--plugin oncorl.v2rl.contrib.screening`): `lex_sac`, `lex_ppo`,
`lex_masac`, `lex_mappo` and `lex_maddpg` (lexicographic SAC, PPO, multi-agent SAC, MAPPO and MADDPG). Two-specialist
coordination is a pluggable module (`oncorl.v2rl.contrib.screening.coordination`). See
[`docs/screening_specification.md`](../screening_specification.md) and [`docs/screening_report.md`](../screening_report.md).

The full-scale study trains `lex_sac` and `lex_masac` for 5 seeds × 3000 episodes with the unchanged screening
implementations and Stage 3 configurations; `oncorl.v2rl.contrib.sac_full` adds only the parity audit, the reuse
verification, the campaign, the evaluation plan, the probe and the report. See
[`docs/sac_full_scale_specification.md`](../sac_full_scale_specification.md) and
[`docs/sac_full_scale_report.md`](../sac_full_scale_report.md).

The original benchmark's `oncorl.agents.td3.TD3Agent` (AhnChemoEnv, v1) is a **separate legacy implementation** and is
not registered here. It acts on a different environment, and its constructor, update, action conversion and
checkpoint format (`format_version` 1) all differ.

## 2. Public API

| function | purpose |
|---|---|
| `list_agents()` | metadata (`AgentInfo`) of every registered agent, the historical learners first |
| `describe_agent(id)` | metadata of one agent (identifier or alias) |
| `resolve_agent_id(name)` | canonical identifier of an identifier or alias |
| `agent_id_from_run_label(label)` | identifier of a historical run label or evaluation group (`td3s_clean_k10`, `matd3-hard_min-exec_clean_k10@last`) |
| `get_agent_class(id)` | the implementation class (imports its module) |
| `check_agent_config(id, config, **context)` | validate a configuration without building anything |
| `agent_config_from_mapping(id, mapping)` | parse a plain mapping, such as a study file's agent section |
| `build_registered_agent(id, config, seed, **options)` | build a new agent through its registered builder |
| `load_registered_agent(path, id=None, **options)` | load a checkpoint through the registered loader |
| `inspect_checkpoint(path, id=None)`, `checkpoint_agent_id(path)` | read a checkpoint's header without building an agent |
| `register_agent(info, build=..., ...)`, `unregister_agent(id)` | add or remove a non-historical agent |

The historical classes are re-exported as the same objects (`oncorl.v2rl.agents.TD3Learner is
oncorl.v2rl.learners.TD3Learner`), with `build_learner`, `load_learner`, `CHECKPOINT_VERSION`, `DoseEffectHead` and
`StructuredCritic`. Importing `oncorl.v2rl.agents`, listing and describing import neither PyTorch nor the simulator.
The re-exported classes are resolved on first access.

## 3. Metadata

`AgentInfo` records:

- the identifier, implementation (`module:qualname`), family, variant and summary;
- the configuration type and the settings a configuration must state;
- the observation layouts the agent can be built for, and the layouts actually used by research runs;
- the action components, action space and dose mapping, and whether one dose or two values (proposal and ceiling)
  are returned per decision;
- the checkpoint format identifier, details and loader;
- the declared evaluation interfaces and the training entry point;
- aliases, known limitations and references.

Two evaluation interfaces have a defined meaning:

- `agent_policy`: the agent can be wrapped by `oncorl.v2rl.policies.AgentPolicy`. It provides `layout.name`,
  `act(obs, explore)` and `to_dose(action)`.
- `observed_policy`: the agent provides an `ObservedPolicy` that decides from a measured-only `MeasuredView`.

Other names may be declared, but consumers treat them as unknown.

## 4. Construction and loading of the historical learners

`build_registered_agent(id, spec, seed, max_dose=100.0, device="cpu", observation_layout=None)` validates, then calls
`Class(spec, seed, max_dose, device)`, the exact call made by `learners.build_learner`.

- **Nothing is filled in.** The `AgentSpec` is passed through as the same object, and no setting is completed or
  changed. `max_dose` and `device` default to the constructor's own defaults; training passes
  `max_dose=exp.env.max_dose`.
- **Validation happens before construction.** The configuration must be an `AgentSpec` whose `type` is the
  requested identifier. The sequential types must state `combiner` (`sequential` or `sequential_bounded`) and
  `critic_input='executed'`. The frozen `AgentSpec` checks are re-run on a copy, which catches fields changed after
  construction. The seed must be a non-negative integer, `max_dose` finite and positive, and an optional
  `observation_layout` must match `spec.observation`.
- **Random-number behaviour is preserved.** That includes the structured learners' constructor side effect: building
  `td3_struct` or `matd3_seq_struct` advances the global torch RNG, because the zero-initialised dose-effect head is
  first created with PyTorch's default random initialisation. The other learners leave it untouched. This historical
  behaviour is documented, not fixed.
- **Checkpoints:** `load_registered_agent(path)` reads the header (format `oncorl.v2rl-learner/1`, written by
  `_Learner.save`), checks that it belongs to the requested agent, and calls `learners.load_learner`. 92 of the 160
  research checkpoints predate later `AgentSpec` fields (`n_step`, `observation`, `critic_input`); they load with the
  frozen defaults, exactly as before. `inspect_checkpoint` lists such defaulted fields.

## 5. Registering a new agent

A new agent lives in its own module, for example `src/oncorl/v2rl/contrib/<name>/` or the contributor's own package.
It may have its own configuration schema, architecture, training loop, checkpoint format and action structure.
Nothing requires it to be TD3-like.

```python
from dataclasses import dataclass
from oncorl.v2rl.agents import AgentConfigError, AgentInfo, OBSERVED_POLICY, register_agent

@dataclass(frozen=True)
class CommAgentConfig:
    n_agents: int = 3
    hidden: int = 128

def check(config, **_):
    if not isinstance(config, CommAgentConfig) or config.n_agents < 2:
        raise AgentConfigError("comm_marl needs a CommAgentConfig with n_agents >= 2")
    return config

register_agent(
    AgentInfo(agent_id="comm_marl", implementation="mylab.comm:CommAgent", family="marl",
              variant="communicating actors", summary="...", config_schema="mylab.comm:CommAgentConfig",
              observation_layouts=("base",), action_components=("oncology", "toxicity", "pk"),
              action_space="...", dose_mapping="...", checkpoint_format="mylab.comm/1",
              evaluation_interfaces=(OBSERVED_POLICY,), training="mylab.comm:train",
              limitations=("not trainable by oncorl.v2rl.train",)),
    build=lambda config, seed, **_: CommAgent(check(config), seed),
    load=CommAgent.load, check_config=check,
    config_from_mapping=lambda m: check(CommAgentConfig(**m)))
```

Rules enforced by the registry:

- identifiers are lower-case `[a-z][a-z0-9_]`;
- an identifier or alias may not collide with an existing identifier or alias;
- historical entries cannot be replaced or unregistered;
- `historical=True` is reserved for the six learners.

Registration runs when the registering module is imported. For the command lines, pass
`--plugin mylab.comm` (repeatable). Study files never import code by themselves.

**What registration does not do.** It does not make an agent trainable by `oncorl.v2rl.train` (frozen; it builds
only the six historical types), loadable by `learners.load_learner`, or evaluable by the canonical evaluation runner,
which loads `oncorl.v2rl-learner/1` checkpoints from run directories. A new agent declares what it supports. The
study registry ([studies.md](studies.md)) checks those declarations and reports an arm that needs an adapter instead
of assuming compatibility. Subclassing `_Learner` is possible but not required. A subclass still records its own
class name as the checkpoint `kind`, and `AgentSpec` accepts only the six historical `type` values, so such an agent
needs its own configuration type and loader.

### Contribution checklist for a new agent

1. Put the code in a new module. Never edit `learners.py`, `config.py`, `train.py`, the simulator, the environment
   or the historical scripts.
2. Choose an unused identifier. Register it with complete metadata: configuration type and requirements,
   observation layouts, action components and dose mapping, checkpoint format, evaluation interfaces, training
   entry point and known limitations.
3. Act only on measured information: `env.observation(layout)` or a `MeasuredView`, never hidden simulator state.
   The environment's mandatory hold rules apply unchanged.
4. Give the checkpoint format its own identifier and loader. Never reuse `oncorl.v2rl-learner/1`.
5. Write tests: configuration validation, deterministic construction for a seed, a save/load round trip, and the
   declared action and dose mapping.
6. Train into a new directory under `results/studies/<study id>/` with run provenance (`run_metadata.json`, or the
   equivalent from `python -m oncorl.provenance`), and only on cohorts the study registry permits.
7. Compare against existing arms through a study file ([studies.md](studies.md)) and the canonical statistics.
   Report the comparison without clinical claims.

## 6. Command line

```bash
python -m oncorl.v2rl.agents list [--json]
python -m oncorl.v2rl.agents describe td3s [--json]        # aliases resolve
python -m oncorl.v2rl.agents --plugin mylab.comm list      # include agents registered by a module
```

Exit status: 0 on success, 2 for an unknown agent or a plugin that cannot be imported.

## 7. Evidence

`tests/test_v2rl_agents.py`:

- **Identity:** the six identifiers equal `AGENT_TYPES` and the frozen `_LEARNERS`, and every class and re-export
  is the frozen object.
- **Construction:** for 15 configurations, covering every type, combiner, critic input, the history layout and
  n-step, registry construction equals direct construction exactly. That covers weights, optimiser and RNG states,
  the effect on the global torch RNG, greedy and exploratory actions, six update outputs, the action-to-dose map
  and the resulting checkpoint.
- **Goldens:** both learner goldens (`tests/data/v2rl_learner_golden.npz` and the Batch 0
  `tests/data/golden/learners.npz`) are reproduced through the registry.
- **Smoke checkpoints:** checkpoints of five learner types load identically through the registry, and training
  continues identically after loading.
- **Research checkpoints** (gitignored; skipped when absent): 15 checkpoints, one per research arm, load with
  identical weights, actions and doses. All 160 research learner checkpoints are recognised as their run's
  recorded agent type.
- **Other coverage:** aliases and every historical run label, validation errors, registration rules, the command line
  and import side effects.

## 8. Limitations

- **Process-local registry.** New agents must be imported, or passed with `--plugin`, before they appear.
- **Metadata is declared, not proven.** A declared evaluation interface is not verified by registration. The tests
  verify it for the historical learners only.
- **No execution path for new agents.** The frozen training loop and the canonical evaluation runner support only
  the six historical types. New agents need their own training entry point, and an evaluation adapter before the
  canonical runner can evaluate them. Neither is provided here.
