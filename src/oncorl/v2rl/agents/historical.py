"""Registrations of the six historical v2rl learners (research only; simulated patients).

The implementations are the classes of the hash-frozen ``src/oncorl/v2rl/learners.py``, which stays the authoritative
implementation; nothing here changes them. The builders validate, then call ``Class(spec, seed, max_dose, device)``,
the exact call of ``learners.build_learner``. The loader is ``learners.load_learner``. Class identity, initial weights,
optimiser states, random-number behaviour (including the structured learners' constructor side effect on the global
torch RNG), actions, updates and checkpoints are therefore those of direct construction.

Importing this module imports neither PyTorch nor the learner module.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from oncorl.v2rl.agents.registry import (
    _HISTORICAL_TOKEN,
    AGENT_POLICY,
    REGISTRY,
    V2RL_LEARNER_CHECKPOINT,
    AgentCheckpointError,
    AgentConfigError,
    AgentInfo,
    check_device,
    check_max_dose,
    check_seed,
    get_agent_class,
)

#: settings that a configuration must state for an agent type (the registry never fills them in)
REQUIRED_SETTINGS: Mapping[str, Mapping[str, str]] = {
    "matd3_seq": {"combiner": "sequential", "critic_input": "executed"},
    "matd3_seq_bounded": {"combiner": "sequential_bounded", "critic_input": "executed"},
    "matd3_seq_struct": {"combiner": "sequential", "critic_input": "executed"},
}

_SCHEMA = "oncorl.v2rl.config:AgentSpec"
_LOADER = "oncorl.v2rl.learners:load_learner"
_TRAINING = "oncorl.v2rl.train:train"
_LAYOUTS = ("base", "history_v1")
_CHECKPOINT = ("torch dict written by _Learner.save and read by load_learner (weights_only=True): version 1, kind = "
               "the class name, spec (AgentSpec fields), seed, max_dose, the six networks, three Adam states, update "
               "counters, both RNG states and 'extra'. Fields added to AgentSpec later take their defaults when an "
               "older checkpoint is loaded.")
_STRUCT_CHECKPOINT = _CHECKPOINT + " Adds 'structured': the counterfactual store, its RNG state, the pair scale, the " \
    "target-variance EMA and whether the head's observation statistics are set."
_MAX_DOSE = ("max_dose must equal the environment's max_dose (oncorl.v2rl.train passes exp.env.max_dose); every "
             "research run used 100 mg/m2")
_STRUCT_LIMITS = (
    "constructing the learner advances the global torch RNG: the zero-initialised dose-effect head is first created "
    "with PyTorch's default random initialisation (historical behaviour, preserved; the learner's own weights are "
    "unaffected)",
    "the reference action a_ref = 2 * last_dose_frac - 1 assumes the learner's max_dose equals the environment's",
    "training requires the counterfactual-state collection of oncorl.v2rl.train (it detects cf_store)",
    "only n_step = 1 and the base layout were used in research runs; other values are accepted but were never run",
    _MAX_DOSE,
)
_ONE_DOSE = ("(a + 1) / 2 * max_dose, clipped to [0, max_dose]; the environment then applies the mandatory ANC hold "
             "and treats requests below min_administered_dose as holds")
_SEQ_ACTION = "stored action (a_O, a_X), each in [-1, 1]: oncology adjustment and toxicity proposal"


def _info(agent_id: str, cls: str, **kw: Any) -> AgentInfo:
    return AgentInfo(agent_id=agent_id, implementation=f"oncorl.v2rl.learners:{cls}", config_schema=_SCHEMA,
                     observation_layouts=_LAYOUTS, checkpoint_format=V2RL_LEARNER_CHECKPOINT,
                     checkpoint_loader=_LOADER, evaluation_interfaces=(AGENT_POLICY,), training=_TRAINING,
                     historical=True, **{"checkpoint_details": _CHECKPOINT, **kw})


HISTORICAL_AGENTS: tuple[AgentInfo, ...] = (
    _info("td3", "TD3Learner", family="td3", variant="single agent",
          summary="TD3 (Fujimoto et al. 2018): one deterministic actor on the joint observation, twin critics Q(o, a), "
                  "clipped double-Q targets, delayed policy updates and target-policy smoothing.",
          config_requirements=("AgentSpec with type='td3'",
                               "combiner, critic_input, softmin_temperature_mg, gap_coef, seq_adjust_mg and the "
                               "cf_* / head_l2 / ref_default_mg fields are not used"),
          studied_layouts=("base", "history_v1"), action_components=("dose",),
          action_space="one normalised action a in [-1, 1]", dose_mapping="one requested dose " + _ONE_DOSE,
          doses_per_decision=1, aliases=("TD3Learner",), limitations=(_MAX_DOSE,),
          references=("docs/guides/rl_algorithms.md", "docs/v2_rl_architecture.md")),
    _info("matd3", "MATD3Learner", family="matd3", variant="independent actors with a min-combiner",
          summary="Two deterministic actors (oncology: shared + oncology features; toxicity: shared + toxicity "
                  "features) with centralised twin critics; the environment executes the minimum of their proposals.",
          config_requirements=("AgentSpec with type='matd3'",
                               "combiner: hard_min, hard_min_gap, softmin_st or softmin_st_gap",
                               "critic_input: raw_and_min, Q(o, a_O, a_X, m), or executed, Q(o, m); executed requires "
                               "a hard_min combiner"),
          studied_layouts=("base", "history_v1"), action_components=("oncology", "toxicity"),
          action_space="two normalised actions (a_O, a_X), each in [-1, 1]",
          dose_mapping="two values, the oncology proposal and the toxicity ceiling, each " + _ONE_DOSE.split(";")[0]
                       + "; AgentPolicy passes them as (proposal, ceiling), and the environment executes their "
                       "minimum before applying the hold rules",
          doses_per_decision=2, aliases=("MATD3Learner",),
          limitations=("an evaluation adapter must pass both proposals: the executed dose is formed by the "
                       "environment, not by the learner",
                       "softmin combiners change only the actors' training gradient; execution is always the hard "
                       "minimum", _MAX_DOSE),
          references=("docs/v2_rl_architecture.md", "docs/v2_rl_matd3_diagnostics.md")),
    _info("matd3_seq", "SequentialMATD3Learner", family="matd3", variant="sequential (toxicity-led) coordination",
          summary="The toxicity actor proposes a reference dose; the oncology actor, conditioned on that proposal, "
                  "adds an adjustment of at most +-seq_adjust_mg; executed-dose critics Q(o, m).",
          config_requirements=("AgentSpec with type='matd3_seq'",
                               "combiner='sequential' and critic_input='executed', stated explicitly",
                               "seq_adjust_mg = R > 0 (research runs: 20)"),
          studied_layouts=("base",), action_components=("oncology", "toxicity"), action_space=_SEQ_ACTION,
          dose_mapping="one requested dose clip(D_tox + R a_O, 0, max_dose), D_tox = (a_X + 1) / 2 * max_dose; the "
                       "environment then applies the hold rules",
          doses_per_decision=1, aliases=("SequentialMATD3Learner",),
          limitations=("only the base layout was used in research runs; history_v1 is accepted but was never run",
                       _MAX_DOSE),
          references=("docs/v2_rl_coordinated_matd3_report.md",)),
    _info("matd3_seq_bounded", "SequentialBoundedMATD3Learner", family="matd3",
          variant="sequential coordination with a headroom-bounded adjustment",
          summary="As matd3_seq, but the oncology adjustment is scaled to the remaining headroom, so the request stays "
                  "in [0, max_dose] without clamping and has no zero-gradient plateau.",
          config_requirements=("AgentSpec with type='matd3_seq_bounded'",
                               "combiner='sequential_bounded' and critic_input='executed', stated explicitly",
                               "seq_adjust_mg = R > 0 (research runs: 20)"),
          studied_layouts=("base",), action_components=("oncology", "toxicity"), action_space=_SEQ_ACTION,
          dose_mapping="one requested dose D_tox + a_O * min(R, max_dose - D_tox) if a_O >= 0, else "
                       "D_tox + a_O * min(R, D_tox), D_tox = (a_X + 1) / 2 * max_dose; the environment then applies "
                       "the hold rules",
          doses_per_decision=1, aliases=("SequentialBoundedMATD3Learner", "matd3_seqb"),
          limitations=("several training-log diagnostics (mean_request_mg, mean_tox_proposal_mg, mean_adjust_mg and "
                       "the frac_request_* and frac_onc_induced_hold columns) convert actions with a hard-coded "
                       "50 mg/m2 per unit and are correct only at max_dose = 100; the updates use max_dose",
                       "only the base layout was used in research runs; history_v1 is accepted but was never run",
                       _MAX_DOSE),
          references=("docs/v2_rl_action_boundary_report.md",)),
    _info("td3_struct", "TD3StructuredLearner", family="td3", variant="structured dose-effect critic",
          summary="TD3 whose twin critics are Q(s, a) = V(s) + g(s, a) - g(s, a_ref), g quadratic in the action, "
                  "trained with the TD loss plus a class-balanced counterfactual dose-difference loss.",
          config_requirements=("AgentSpec with type='td3_struct'",
                               "cf_every_episodes, cf_buffer_states, cf_batch_states, cf_min_states, cf_weight, "
                               "cf_material, cf_huber_beta, head_l2 and ref_default_mg configure the structured "
                               "critic"),
          studied_layouts=("base",), action_components=("dose",), action_space="one normalised action a in [-1, 1]",
          dose_mapping="one requested dose " + _ONE_DOSE, doses_per_decision=1,
          checkpoint_details=_STRUCT_CHECKPOINT, aliases=("TD3StructuredLearner", "td3s"),
          limitations=_STRUCT_LIMITS, references=("docs/v2_rl_structured_critic.md",)),
    _info("matd3_seq_struct", "SequentialStructuredMATD3Learner", family="matd3",
          variant="sequential coordination with a structured dose-effect critic",
          summary="matd3_seq whose executed-dose critics are structured, Q(s, m) = V(s) + g(s, m) - g(s, m_ref), "
                  "trained with the TD loss plus a class-balanced counterfactual dose-difference loss.",
          config_requirements=("AgentSpec with type='matd3_seq_struct'",
                               "combiner='sequential' and critic_input='executed', stated explicitly",
                               "seq_adjust_mg = R > 0 (research runs: 20)",
                               "the cf_*, head_l2 and ref_default_mg fields configure the structured critic"),
          studied_layouts=("base",), action_components=("oncology", "toxicity"), action_space=_SEQ_ACTION,
          dose_mapping="one requested dose clip(D_tox + R a_O, 0, max_dose), D_tox = (a_X + 1) / 2 * max_dose; the "
                       "environment then applies the hold rules",
          doses_per_decision=1, checkpoint_details=_STRUCT_CHECKPOINT,
          aliases=("SequentialStructuredMATD3Learner", "matd3_seqs"), limitations=_STRUCT_LIMITS,
          references=("docs/v2_rl_structured_critic.md",)),
)


# ------------------------------------------------------------------------------------------------ validation
def _agent_spec():
    from oncorl.v2rl.config import AgentSpec

    return AgentSpec


def _layout_name(layout: Any) -> str:
    name = getattr(layout, "name", layout)
    if not isinstance(name, str) or not name:
        raise AgentConfigError(f"observation_layout must be a layout name or an ObsLayout, got {layout!r}")
    return name


def make_check_config(agent_id: str):
    def check_config(config: Any, *, observation_layout: Any = None) -> Any:
        spec_cls = _agent_spec()
        if not isinstance(config, spec_cls):
            raise AgentConfigError(f"{agent_id}: the configuration must be an oncorl.v2rl.config.AgentSpec, got "
                                   f"{type(config).__name__} (use agent_config_from_mapping for a mapping)")
        if config.type != agent_id:
            raise AgentConfigError(f"{agent_id}: the AgentSpec has type {config.type!r}; the registry never changes "
                                   "a configuration's type")
        for key, value in REQUIRED_SETTINGS.get(agent_id, {}).items():
            if getattr(config, key) != value:
                raise AgentConfigError(f"{agent_id} requires {key}={value!r}, got {getattr(config, key)!r}; state it "
                                       "explicitly (the registry does not fill it in)")
        try:  # re-run the frozen AgentSpec validation on a copy (catches fields changed after construction)
            spec_cls(**{f.name: getattr(config, f.name) for f in fields(spec_cls)})
        except (TypeError, ValueError) as exc:
            raise AgentConfigError(f"{agent_id}: invalid AgentSpec: {exc}") from exc
        if observation_layout is not None and _layout_name(observation_layout) != config.observation:
            raise AgentConfigError(f"{agent_id}: incompatible observation layout: the configuration uses "
                                   f"{config.observation!r}, {_layout_name(observation_layout)!r} was required")
        return config

    return check_config


def make_config_from_mapping(agent_id: str, check_config):
    def config_from_mapping(data: Mapping[str, Any]) -> Any:
        if not isinstance(data, Mapping):
            raise AgentConfigError(f"{agent_id}: the agent configuration must be a mapping, got {type(data).__name__}")
        if "type" not in data:
            raise AgentConfigError(f"{agent_id}: the agent configuration must state type: {agent_id} explicitly")
        if data["type"] != agent_id:
            raise AgentConfigError(f"{agent_id}: the agent configuration states type {data['type']!r}")
        from oncorl.v2rl.config import AgentSpec, _build  # the experiment loader's own rule (unknown keys raise)

        try:
            spec = _build(AgentSpec, dict(data), "agent")
        except (TypeError, ValueError) as exc:
            raise AgentConfigError(f"{agent_id}: {exc}") from exc
        return check_config(spec)

    return config_from_mapping


def make_build(agent_id: str, check_config):
    def build(config: Any, seed: int, *, max_dose: float = 100.0, device: Any = "cpu",
              observation_layout: Any = None) -> Any:
        check_config(config, observation_layout=observation_layout)
        check_seed(seed)
        check_max_dose(max_dose)
        check_device(device)
        return get_agent_class(agent_id)(config, seed, max_dose, device)  # = learners.build_learner's call

    return build


def read_v2rl_checkpoint(path: Path) -> dict[str, Any]:
    """Header of a historical-format checkpoint (no learner is built; no random number is drawn)."""
    path = Path(path)
    if not path.is_file():
        raise AgentCheckpointError(f"checkpoint {path} does not exist")
    import torch

    from oncorl.v2rl.learners import _LEARNERS, CHECKPOINT_VERSION

    try:
        with warnings.catch_warnings():  # the same filter as load_learner
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated", category=UserWarning)
            st = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # truncated, corrupted or not a torch file
        raise AgentCheckpointError(f"checkpoint {path} cannot be read: {exc!r}") from exc
    if not isinstance(st, dict) or not {"version", "kind", "spec"} <= set(st):
        raise AgentCheckpointError(f"{path} is not a {V2RL_LEARNER_CHECKPOINT} checkpoint (no version/kind/spec)")
    if st["version"] != CHECKPOINT_VERSION:
        raise AgentCheckpointError(f"{path}: unsupported checkpoint version {st['version']!r}")
    spec_cls = _agent_spec()
    try:
        spec = spec_cls(**st["spec"])
    except (TypeError, ValueError) as exc:
        raise AgentCheckpointError(f"{path}: invalid spec: {exc}") from exc
    cls = _LEARNERS.get(spec.type)
    if cls is None or st["kind"] != cls.__name__:
        raise AgentCheckpointError(f"{path}: kind {st['kind']!r} does not match agent type {spec.type!r}")
    return {"format": V2RL_LEARNER_CHECKPOINT, "agent_id": spec.type, "kind": st["kind"], "config": spec,
            "observation_layout": spec.observation, "max_dose": float(st["max_dose"]), "seed": int(st["seed"]),
            "defaulted_fields": sorted({f.name for f in fields(spec_cls)} - set(st["spec"]))}


def make_load(agent_id: str):
    def load(path: Path, *, device: Any = "cpu") -> Any:
        header = read_v2rl_checkpoint(path)
        if header["agent_id"] != agent_id:
            raise AgentCheckpointError(f"{path} holds a {header['agent_id']} learner ({header['kind']}), not "
                                       f"{agent_id}")
        check_device(device)
        from oncorl.v2rl.learners import load_learner

        return load_learner(path, device)

    return load


def make_inspect(agent_id: str):
    def inspect(path: Path) -> dict[str, Any]:
        header = read_v2rl_checkpoint(path)
        if header["agent_id"] != agent_id:
            raise AgentCheckpointError(f"{path} holds a {header['agent_id']} learner, not {agent_id}")
        return header

    return inspect


def _register_all() -> None:
    for info in HISTORICAL_AGENTS:
        if info.agent_id in REGISTRY.ids():  # idempotent on re-import
            continue
        check = make_check_config(info.agent_id)
        REGISTRY.register(info, build=make_build(info.agent_id, check), load=make_load(info.agent_id),
                          check_config=check, config_from_mapping=make_config_from_mapping(info.agent_id, check),
                          inspect_checkpoint=make_inspect(info.agent_id), _token=_HISTORICAL_TOKEN)


_register_all()
