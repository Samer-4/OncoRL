"""Agent facade and registry for OncoRL v2 (research only; simulated patients; no clinical claims).

Stable identifiers, metadata, construction and checkpoint loading for every registered agent:

* the six historical learners of the hash-frozen ``src/oncorl/v2rl/learners.py`` (``td3``, ``matd3``, ``matd3_seq``,
  ``matd3_seq_bounded``, ``td3_struct``, ``matd3_seq_struct``). That module stays the authoritative implementation.
  The classes are re-exported here as the same objects, so ``oncorl.v2rl.agents.TD3Learner is
  oncorl.v2rl.learners.TD3Learner``;
* agents registered later with :func:`register_agent`, without editing any historical code.

Public API: :func:`list_agents`, :func:`describe_agent`, :func:`resolve_agent_id`, :func:`agent_id_from_run_label`,
:func:`get_agent_class`, :func:`check_agent_config`, :func:`agent_config_from_mapping`,
:func:`build_registered_agent`, :func:`load_registered_agent`, :func:`inspect_checkpoint`,
:func:`checkpoint_agent_id`, :func:`register_agent` and :func:`unregister_agent`.

Registration describes an agent; it does not make it compatible with the historical training loop, the canonical
evaluation runner or a statistical design. Those requirements are declared in :class:`AgentInfo` and checked where
they apply. The original benchmark's ``oncorl.agents.td3.TD3Agent`` (AhnChemoEnv) is a separate legacy
implementation and is not part of this registry.

Importing this package imports neither PyTorch nor the learner module: the re-exported classes are resolved on
first access. Command line: ``python -m oncorl.v2rl.agents list | describe AGENT_ID``. Guide:
``docs/guides/agents.md``.
"""

from __future__ import annotations

from typing import Any

from oncorl.v2rl.agents import historical as _historical  # noqa: F401  (registers the six historical learners)
from oncorl.v2rl.agents.historical import HISTORICAL_AGENTS, REQUIRED_SETTINGS
from oncorl.v2rl.agents.registry import (
    AGENT_ID_PATTERN,
    AGENT_POLICY,
    ALIAS_PATTERN,
    EVALUATION_INTERFACES,
    OBSERVED_POLICY,
    REGISTRY,
    V2RL_LEARNER_CHECKPOINT,
    AgentCheckpointError,
    AgentConfigError,
    AgentEntry,
    AgentInfo,
    AgentRegistrationError,
    AgentRegistry,
    AgentRegistryError,
    UnknownAgentError,
    agent_config_from_mapping,
    agent_id_from_run_label,
    build_registered_agent,
    check_agent_config,
    checkpoint_agent_id,
    describe_agent,
    get_agent_class,
    import_reference,
    inspect_checkpoint,
    list_agents,
    load_registered_agent,
    register_agent,
    resolve_agent_id,
    unregister_agent,
)

#: names re-exported from the hash-frozen ``oncorl.v2rl.learners`` (the same objects, resolved on first access)
LEARNER_EXPORTS = ("TD3Learner", "MATD3Learner", "SequentialMATD3Learner", "SequentialBoundedMATD3Learner",
                   "TD3StructuredLearner", "SequentialStructuredMATD3Learner", "DoseEffectHead", "StructuredCritic",
                   "build_learner", "load_learner", "CHECKPOINT_VERSION")


def __getattr__(name: str) -> Any:
    if name in LEARNER_EXPORTS:
        from oncorl.v2rl import learners

        value = getattr(learners, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *LEARNER_EXPORTS})


__all__ = [
    "AGENT_ID_PATTERN", "AGENT_POLICY", "ALIAS_PATTERN", "EVALUATION_INTERFACES", "HISTORICAL_AGENTS",
    "LEARNER_EXPORTS", "OBSERVED_POLICY", "REGISTRY", "REQUIRED_SETTINGS", "V2RL_LEARNER_CHECKPOINT",
    "AgentCheckpointError", "AgentConfigError", "AgentEntry", "AgentInfo", "AgentRegistrationError", "AgentRegistry",
    "AgentRegistryError", "UnknownAgentError", "agent_config_from_mapping", "agent_id_from_run_label",
    "build_registered_agent", "check_agent_config", "checkpoint_agent_id", "describe_agent", "get_agent_class",
    "import_reference", "inspect_checkpoint", "list_agents", "load_registered_agent", "register_agent",
    "resolve_agent_id", "unregister_agent", *LEARNER_EXPORTS,
]
