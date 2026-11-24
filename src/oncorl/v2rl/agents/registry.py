"""Agent registry: identifiers, metadata, construction and loading of OncoRL v2 agents (research only; simulated).

The registry maps a stable identifier to an implementation plus a metadata record (:class:`AgentInfo`) and to the
functions that validate a configuration, build an agent and load a checkpoint. It **adds no behaviour**. The six
historical learners are registered by :mod:`oncorl.v2rl.agents.historical`. Their builders call the classes of the
hash-frozen ``src/oncorl/v2rl/learners.py`` exactly as ``build_learner`` does, and their loader is ``load_learner``.

Registration is explicit, and a registered entry is only a description: it does not make an agent compatible
with the historical training loop (``oncorl.v2rl.train``), the canonical evaluation runner or a statistical design.
Those requirements are declared in the metadata (``training``, ``evaluation_interfaces``, ``checkpoint_format``) and
checked by the consumers, for example the study registry (:mod:`oncorl.v2rl.studies`).

Importing this module imports neither PyTorch nor the simulator. Implementations are imported only when a class
is requested (:func:`get_agent_class`) or an agent is built or loaded.
"""

from __future__ import annotations

import importlib
import math
import numbers
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

from oncorl.v2rl.config import NOISE_LEVELS

#: canonical identifiers: lower-case letters, digits and underscores (the historical ``agent.type`` strings)
AGENT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
#: aliases may also contain upper-case letters (class names such as ``TD3Learner``)
ALIAS_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")
_REFERENCE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")

#: evaluation interfaces with a defined meaning (an agent may declare others; consumers ignore unknown names)
AGENT_POLICY = "agent_policy"
OBSERVED_POLICY = "observed_policy"
EVALUATION_INTERFACES: Mapping[str, str] = MappingProxyType({
    AGENT_POLICY: "wrapped by oncorl.v2rl.policies.AgentPolicy: the agent provides layout.name, act(obs, explore) "
                  "returning its normalised action, and to_dose(action) returning either one requested dose or two "
                  "values (proposal, ceiling) that the environment executes as their minimum",
    OBSERVED_POLICY: "the agent provides an oncorl.v2rl.policies.ObservedPolicy that decides from a measured-only "
                     "MeasuredView (Phase 2 Batch 4)",
})
#: checkpoint format of the six historical learners (written by ``_Learner.save``, read by ``load_learner``)
V2RL_LEARNER_CHECKPOINT = "oncorl.v2rl-learner/1"

_RUN_SUFFIX = re.compile(r"_(?:" + "|".join(NOISE_LEVELS) + r")_(?:k|lam)[0-9][0-9.eE+-]*$")


# ------------------------------------------------------------------------------------------------ errors
class AgentRegistryError(Exception):
    """Base class of the registry's errors."""


class UnknownAgentError(AgentRegistryError, LookupError):
    """No registered agent has this identifier or alias."""

    def __str__(self) -> str:  # LookupError would quote the message like a dictionary key
        return str(self.args[0]) if self.args else ""


class AgentConfigError(AgentRegistryError, ValueError):
    """A configuration, seed or construction option is invalid for the requested agent."""


class AgentRegistrationError(AgentRegistryError, ValueError):
    """A registration is malformed or collides with an existing identifier or alias."""


class AgentCheckpointError(AgentRegistryError, ValueError):
    """A checkpoint is missing, unreadable, or belongs to a different agent or format."""


# ------------------------------------------------------------------------------------------------ metadata
_TUPLE_FIELDS = ("config_requirements", "observation_layouts", "studied_layouts", "action_components",
                 "evaluation_interfaces", "aliases", "limitations", "references")
_REQUIRED_TEXT = ("implementation", "family", "variant", "summary", "config_schema")


@dataclass(frozen=True)
class AgentInfo:
    """What a consumer needs to know about an agent before using it. Every field is plain data (JSON-serialisable).

    * ``implementation``, ``config_schema``, ``checkpoint_loader``: ``"module:qualname"`` references.
    * ``observation_layouts``: layouts the agent can be built for (names of ``oncorl.v2rl.env.OBS_LAYOUTS``, or the
      agent's own); ``studied_layouts``: the subset used by research runs (historical agents only).
    * ``action_components`` / ``action_space`` / ``dose_mapping``: the agent's own action and how it becomes a dose.
      ``doses_per_decision`` is 1 (one requested dose) or 2 (proposal and ceiling, executed by the environment as
      their minimum); ``None`` if the agent does not use the dose convention of the historical learners.
    * ``checkpoint_format``: an identifier (``oncorl.v2rl-learner/1`` for the historical learners); a future agent
      names its own. ``checkpoint_details`` is free text.
    * ``evaluation_interfaces``: declared interfaces (see :data:`EVALUATION_INTERFACES`); ``training``: the training
      entry point, or ``""`` if none is provided.
    * ``historical``: one of the six learners of the hash-frozen ``learners.py`` (set only by the registry itself).
    """

    agent_id: str
    implementation: str
    family: str
    variant: str
    summary: str
    config_schema: str
    config_requirements: tuple[str, ...] = ()
    observation_layouts: tuple[str, ...] = ()
    studied_layouts: tuple[str, ...] = ()
    action_components: tuple[str, ...] = ()
    action_space: str = ""
    dose_mapping: str = ""
    doses_per_decision: int | None = None
    checkpoint_format: str = ""
    checkpoint_details: str = ""
    checkpoint_loader: str = ""
    evaluation_interfaces: tuple[str, ...] = ()
    training: str = ""
    aliases: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    historical: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str) or not AGENT_ID_PATTERN.match(self.agent_id):
            raise AgentRegistrationError(f"agent id {self.agent_id!r} must match {AGENT_ID_PATTERN.pattern}")
        for name in _TUPLE_FIELDS:
            value = getattr(self, name)
            if isinstance(value, str) or not all(isinstance(v, str) and v for v in value):
                raise AgentRegistrationError(f"{self.agent_id}: {name} must be a sequence of non-empty strings")
            object.__setattr__(self, name, tuple(value))
        for name in _REQUIRED_TEXT:
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise AgentRegistrationError(f"{self.agent_id}: {name} is required")
        for name in ("implementation", "config_schema", "checkpoint_loader"):
            ref = getattr(self, name)
            if ref and not _REFERENCE.match(ref):
                raise AgentRegistrationError(f"{self.agent_id}: {name} {ref!r} must have the form 'module:qualname'")
        if self.doses_per_decision not in (None, 1, 2):
            raise AgentRegistrationError(f"{self.agent_id}: doses_per_decision must be 1, 2 or None")
        if not isinstance(self.historical, bool):
            raise AgentRegistrationError(f"{self.agent_id}: historical must be a bool")
        for alias in self.aliases:
            if not ALIAS_PATTERN.match(alias) or alias == self.agent_id:
                raise AgentRegistrationError(f"{self.agent_id}: invalid alias {alias!r}")
        if len(set(self.aliases)) != len(self.aliases):
            raise AgentRegistrationError(f"{self.agent_id}: duplicate aliases")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: (list(v) if isinstance(v := getattr(self, f.name), tuple) else v) for f in fields(self)}


@dataclass(frozen=True)
class AgentEntry:
    """A registered agent: its metadata and the functions that use it.

    * ``build(config, seed, **options)`` returns a new agent (required).
    * ``load(path, **options)`` returns an agent from a checkpoint (optional).
    * ``check_config(config, **context)`` validates a configuration without building anything and returns it
      unchanged (optional). The historical entries accept ``observation_layout``.
    * ``config_from_mapping(mapping)`` parses a plain mapping (a study file) into the agent's configuration type
      (optional).
    * ``inspect_checkpoint(path)`` reads a checkpoint's header without building an agent (optional). It returns a
      mapping with at least ``format``, ``agent_id`` and ``observation_layout``.
    """

    info: AgentInfo
    build: Callable[..., Any]
    load: Callable[..., Any] | None = None
    check_config: Callable[..., Any] | None = None
    config_from_mapping: Callable[[Mapping[str, Any]], Any] | None = None
    inspect_checkpoint: Callable[[Path], Mapping[str, Any]] | None = None


def import_reference(ref: str) -> Any:
    """The object named by ``"module:qualname"``."""
    if not isinstance(ref, str) or not _REFERENCE.match(ref):
        raise AgentRegistrationError(f"{ref!r} is not a 'module:qualname' reference")
    module, _, qualname = ref.partition(":")
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


# ------------------------------------------------------------------------------------------------ registry
_HISTORICAL_TOKEN = object()


class AgentRegistry:
    """Identifier -> :class:`AgentEntry`, plus an alias table. Historical entries cannot be replaced or removed."""

    def __init__(self) -> None:
        self._entries: dict[str, AgentEntry] = {}
        self._aliases: dict[str, str] = {}
        self._lock = threading.RLock()

    def register(self, info: AgentInfo, *, build: Callable[..., Any], load: Callable[..., Any] | None = None,
                 check_config: Callable[..., Any] | None = None,
                 config_from_mapping: Callable[[Mapping[str, Any]], Any] | None = None,
                 inspect_checkpoint: Callable[[Path], Mapping[str, Any]] | None = None, replace: bool = False,
                 _token: object = None) -> AgentEntry:
        if not isinstance(info, AgentInfo):
            raise AgentRegistrationError("register an AgentInfo")
        if info.historical and _token is not _HISTORICAL_TOKEN:
            raise AgentRegistrationError(f"{info.agent_id}: only the six learners of oncorl.v2rl.learners are "
                                         "historical; register new agents with historical=False")
        if not callable(build):
            raise AgentRegistrationError(f"{info.agent_id}: build must be callable")
        for name, fn in (("load", load), ("check_config", check_config), ("config_from_mapping", config_from_mapping),
                         ("inspect_checkpoint", inspect_checkpoint)):
            if fn is not None and not callable(fn):
                raise AgentRegistrationError(f"{info.agent_id}: {name} must be callable or None")
        entry = AgentEntry(info, build, load, check_config, config_from_mapping, inspect_checkpoint)
        with self._lock:
            current = self._entries.get(info.agent_id)
            if current is not None and (not replace or current.info.historical):
                why = "a historical agent cannot be replaced" if current.info.historical else "pass replace=True"
                raise AgentRegistrationError(f"agent id {info.agent_id!r} is already registered ({why})")
            if info.agent_id in self._aliases:
                raise AgentRegistrationError(f"agent id {info.agent_id!r} is an alias of "
                                             f"{self._aliases[info.agent_id]!r}")
            for alias in info.aliases:
                owner = self._aliases.get(alias)
                if alias in self._entries or (owner is not None and owner != info.agent_id):
                    raise AgentRegistrationError(f"{info.agent_id}: alias {alias!r} is already used by "
                                                 f"{owner or alias!r}")
            if current is not None:
                self._drop_aliases(info.agent_id)
            self._entries[info.agent_id] = entry
            self._aliases.update({a: info.agent_id for a in info.aliases})
        return entry

    def _drop_aliases(self, agent_id: str) -> None:
        for alias in [a for a, owner in self._aliases.items() if owner == agent_id]:
            del self._aliases[alias]

    def unregister(self, agent_id: str) -> None:
        with self._lock:
            entry = self._entries.get(agent_id)
            if entry is None:
                raise UnknownAgentError(f"no registered agent {agent_id!r}")
            if entry.info.historical:
                raise AgentRegistrationError(f"{agent_id} is a historical agent and cannot be unregistered")
            del self._entries[agent_id]
            self._drop_aliases(agent_id)

    def resolve(self, name: str) -> str:
        if not isinstance(name, str) or not name:
            raise UnknownAgentError(f"agent identifier must be a non-empty string, got {name!r}")
        with self._lock:
            if name in self._entries:
                return name
            if name in self._aliases:
                return self._aliases[name]
            known = sorted(self._entries)
        raise UnknownAgentError(f"unknown agent {name!r}; registered agents: {known} (aliases resolve too)")

    def entry(self, name: str) -> AgentEntry:
        agent_id = self.resolve(name)
        with self._lock:
            return self._entries[agent_id]

    def ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._entries)

    def aliases(self) -> Mapping[str, str]:
        with self._lock:
            return MappingProxyType(dict(self._aliases))


#: The process-wide registry used by the module-level functions.
REGISTRY = AgentRegistry()


# ------------------------------------------------------------------------------------------------ public API
def register_agent(info: AgentInfo, *, build: Callable[..., Any], load: Callable[..., Any] | None = None,
                   check_config: Callable[..., Any] | None = None,
                   config_from_mapping: Callable[[Mapping[str, Any]], Any] | None = None,
                   inspect_checkpoint: Callable[[Path], Mapping[str, Any]] | None = None,
                   replace: bool = False) -> AgentEntry:
    """Register a new (non-historical) agent. See ``docs/guides/agents.md`` for a worked example."""
    return REGISTRY.register(info, build=build, load=load, check_config=check_config,
                             config_from_mapping=config_from_mapping, inspect_checkpoint=inspect_checkpoint,
                             replace=replace)


def unregister_agent(agent_id: str) -> None:
    """Remove a non-historical agent (and its aliases)."""
    REGISTRY.unregister(agent_id)


def resolve_agent_id(name: str) -> str:
    """The canonical identifier of an identifier or alias (``"td3s"`` -> ``"td3_struct"``)."""
    return REGISTRY.resolve(name)


def agent_id_from_run_label(label: str) -> str:
    """The agent identifier of a historical run label or evaluation group.

    Run labels have the form ``<agent>[-<options>]_<noise>_k<kappa>`` (``scripts/v2rl_train.run_name``, or an explicit
    ``--run-name``), optionally followed by ``@last`` for last-checkpoint evaluation groups:
    ``td3_clean_k10`` -> ``td3``, ``matd3-hard_min-exec_clean_k10`` -> ``matd3``, ``matd3_seqb-adj20_clean_k10`` ->
    ``matd3_seq_bounded``, ``td3s_clean_k10`` -> ``td3_struct``. Nothing is renamed or rewritten.
    """
    if not isinstance(label, str) or not label:
        raise UnknownAgentError(f"run label must be a non-empty string, got {label!r}")
    base = label.removesuffix("@last")
    m = _RUN_SUFFIX.search(base)
    if m is None:
        raise UnknownAgentError(f"{label!r} is not a run label of the form <agent>[-<options>]_<noise>_k<kappa>")
    return resolve_agent_id(base[: m.start()].split("-", 1)[0])


def list_agents() -> tuple[AgentInfo, ...]:
    """Metadata of every registered agent, in registration order (the six historical learners first)."""
    return tuple(REGISTRY.entry(i).info for i in REGISTRY.ids())


def describe_agent(agent_id: str) -> AgentInfo:
    """Metadata of one agent (identifier or alias)."""
    return REGISTRY.entry(agent_id).info


def get_agent_class(agent_id: str) -> type:
    """The implementation class of an agent (imports its module)."""
    info = describe_agent(agent_id)
    obj = import_reference(info.implementation)
    if not isinstance(obj, type):
        raise AgentRegistrationError(f"{info.agent_id}: implementation {info.implementation} is not a class")
    return obj


def check_agent_config(agent_id: str, config: Any, **context: Any) -> Any:
    """Validate ``config`` for an agent without building anything; returns it unchanged."""
    entry = REGISTRY.entry(agent_id)
    if entry.check_config is None:
        return config
    return entry.check_config(config, **context)


def agent_config_from_mapping(agent_id: str, mapping: Mapping[str, Any]) -> Any:
    """Parse a plain mapping (for example a study file's agent configuration) into the agent's configuration type."""
    entry = REGISTRY.entry(agent_id)
    if entry.config_from_mapping is None:
        raise AgentConfigError(f"{entry.info.agent_id} does not parse configurations from a mapping; build its "
                               f"configuration ({entry.info.config_schema}) in Python")
    return entry.config_from_mapping(mapping)


def build_registered_agent(agent_id: str, config: Any, seed: int, **options: Any) -> Any:
    """Build a new agent through its registered builder.

    For the historical learners this is ``Class(config, seed, max_dose, device)`` after validation, exactly the call
    made by ``learners.build_learner``. Options: ``max_dose`` (default 100.0, the constructor's own default; training
    passes ``exp.env.max_dose``), ``device`` (default ``"cpu"``) and ``observation_layout`` (an optional layout name or
    ``ObsLayout`` that the configuration must match). No setting is filled in or changed.
    """
    return REGISTRY.entry(agent_id).build(config, seed, **options)


def inspect_checkpoint(path: str | Path, agent_id: str | None = None) -> Mapping[str, Any]:
    """A checkpoint's header without building an agent. Without ``agent_id`` the historical format is assumed."""
    if agent_id is None:
        from oncorl.v2rl.agents.historical import read_v2rl_checkpoint

        return read_v2rl_checkpoint(Path(path))
    entry = REGISTRY.entry(agent_id)
    if entry.inspect_checkpoint is None:
        raise AgentCheckpointError(f"{entry.info.agent_id} registers no checkpoint inspector")
    return entry.inspect_checkpoint(Path(path))


def checkpoint_agent_id(path: str | Path) -> str:
    """The agent identifier recorded in a historical-format checkpoint (``oncorl.v2rl-learner/1``). Other formats
    carry no registry identifier, so their agent must be named explicitly."""
    return str(inspect_checkpoint(path)["agent_id"])


def load_registered_agent(path: str | Path, agent_id: str | None = None, **options: Any) -> Any:
    """Load an agent from a checkpoint through its registered loader.

    Without ``agent_id`` the checkpoint must be in the historical format, whose recorded type selects the agent. For
    the historical learners the loader is ``learners.load_learner``, preceded by a header check that the checkpoint
    belongs to the requested agent. Options: ``device`` (default ``"cpu"``).
    """
    agent_id = checkpoint_agent_id(path) if agent_id is None else agent_id
    entry = REGISTRY.entry(agent_id)
    if entry.load is None:
        raise AgentCheckpointError(f"{entry.info.agent_id} registers no checkpoint loader")
    return entry.load(Path(path), **options)


# ------------------------------------------------------------------------------------------------ option checks
def check_seed(seed: Any) -> int:
    """A non-negative integer seed (``bool`` and floats are refused; NumPy integers are accepted)."""
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise AgentConfigError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def check_max_dose(max_dose: Any) -> float:
    if isinstance(max_dose, bool) or not isinstance(max_dose, numbers.Real) or not math.isfinite(max_dose) \
            or max_dose <= 0:
        raise AgentConfigError(f"max_dose must be a finite positive number, got {max_dose!r}")
    return max_dose


def check_device(device: Any) -> Any:
    if not isinstance(device, str) and type(device).__name__ != "device":
        raise AgentConfigError(f"device must be a string or a torch.device, got {device!r}")
    return device
