"""Study specification ``oncorl.study/1``: the parsed, structurally valid form of a study file.

Parsing checks structure only: required and unknown fields, types, identifiers, enumerations, path safety and
duplicate identifiers. It never reads a referenced file, imports code, draws a patient or changes a value: what is
written is what is kept (aliases are resolved later, by validation, without rewriting the file). Cross-references
(registered agents, cohorts, configurations, checkpoints, evaluation and statistics) are checked by
:mod:`oncorl.v2rl.studies.validate`.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from oncorl.artifacts import ArtifactPathError, validate_relpath

SCHEMA = "oncorl.study/1"
STUDY_ID = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
#: arm identifiers follow the statistical design's label rule (``oncorl.v2rl.stats.design``)
ARM_ID = re.compile(r"^[A-Za-z0-9_]+$")
GROUP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")
_REFERENCE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
#: draft: a study under development; example: an illustrative study over existing materials (claims no new result);
#: template: an illustrative skeleton whose agents, configurations or checkpoints may not exist (never executable)
STATUSES = ("draft", "example", "template")
#: how a study uses a registered cohort
ROLES = ("training", "tuning", "selection", "evaluation")
PROTOCOLS = ("canonical", "external")
ARM_KINDS = ("agent", "rule")
#: provenance records a study can require of its runs
PROVENANCE_RECORDS = ("run_metadata", "checkpoint_sha256", "evaluation_plan", "evaluation_provenance",
                      "study_fingerprint")
HISTORICAL_CHECKPOINTS = ("best", "last")

_TOP_REQUIRED = ("schema", "id", "title", "status", "description", "environment", "cohorts", "arms", "evaluation",
                 "statistics", "outputs")
_TOP_OPTIONAL = ("hypothesis", "notes")


class StudySpecError(ValueError):
    """A study file is structurally invalid. The message starts with the location of the problem."""


# ------------------------------------------------------------------------------------------------ helpers
def _fail(where: str, msg: str) -> StudySpecError:
    return StudySpecError(f"{where}: {msg}" if where else msg)


def _plain(value: Any, where: str) -> Any:
    """A deep copy restricted to JSON data (str keys; finite numbers), so that fingerprints are deterministic."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _fail(where, f"non-finite number {value!r}")
        return value
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise _fail(where, f"mapping keys must be strings, got {k!r}")
            out[k] = _plain(v, f"{where}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{where}[{i}]") for i, v in enumerate(value)]
    raise _fail(where, f"unsupported value {value!r} ({type(value).__name__}); use JSON-compatible data")


def _mapping(value: Any, where: str, required: Sequence[str], optional: Sequence[str] = ()) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(where, f"expected a mapping, got {type(value).__name__}")
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        raise _fail(where, f"unknown field(s) {unknown}; allowed: {sorted({*required, *optional})}")
    missing = [k for k in required if k not in value]
    if missing:
        raise _fail(where, f"missing required field(s) {missing}")
    return dict(value)


def _text(value: Any, where: str, pattern: re.Pattern | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, "expected a non-empty string")
    if pattern is not None and not pattern.match(value):
        raise _fail(where, f"{value!r} must match {pattern.pattern}")
    return value


def _choice(value: Any, where: str, choices: Sequence[str]) -> str:
    if value not in choices:
        raise _fail(where, f"{value!r} is not one of {list(choices)}")
    return value


def _int(value: Any, where: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(where, f"expected an integer >= {minimum}, got {value!r}")
    return value


def _path(value: Any, where: str) -> str:
    """A repository-relative POSIX path without traversal (``oncorl.artifacts.validate_relpath``)."""
    if not isinstance(value, str):
        raise _fail(where, f"expected a repository-relative path, got {value!r}")
    try:
        return validate_relpath(value)
    except ArtifactPathError as exc:
        raise _fail(where, f"unsafe path: {exc}") from None


def _reference(value: Any, where: str) -> str:
    return _text(value, where, _REFERENCE)


def _list(value: Any, where: str, *, non_empty: bool = True) -> list:
    if not isinstance(value, list):
        raise _fail(where, f"expected a list, got {type(value).__name__}")
    if non_empty and not value:
        raise _fail(where, "must not be empty")
    return value


def _unique(values: Sequence[Any], where: str, what: str) -> None:
    seen: set = set()
    for v in values:
        if v in seen:
            raise _fail(where, f"duplicate {what} {v!r}")
        seen.add(v)


# ------------------------------------------------------------------------------------------------ parts
@dataclass(frozen=True)
class CohortUse:
    """One use of a registered cohort: ``patients`` is ``(start, stop)`` (half-open) or ``None`` for all patients."""

    role: str
    cohort: str
    index: int
    patients: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "cohort": self.cohort, "index": self.index}
        if self.patients is not None:
            d["patients"] = list(self.patients)
        return d


@dataclass(frozen=True)
class CheckpointRef:
    """Run directories ``<runs>/seed_<k>`` for the arm's seeds. ``checkpoint`` is ``best`` or ``last`` (the file
    ``<checkpoint>.pt`` of the historical format) or, for another format, a file name inside each run directory."""

    runs: str
    checkpoint: str = "best"

    @property
    def historical_name(self) -> bool:
        return self.checkpoint in HISTORICAL_CHECKPOINTS

    def file_name(self) -> str:
        return f"{self.checkpoint}.pt" if self.historical_name else self.checkpoint

    def run_dir(self, seed: int) -> str:
        return f"{self.runs}/seed_{seed}"

    def path(self, seed: int) -> str:
        return f"{self.run_dir(seed)}/{self.file_name()}"

    def to_dict(self) -> dict[str, Any]:
        return {"runs": self.runs, "checkpoint": self.checkpoint}


@dataclass(frozen=True)
class ArmSpec:
    """One experiment arm: a learned agent (``kind: agent``) or a rule-based policy (``kind: rule``).

    ``group`` is the evaluation group that keys the arm's episodes (for historical runs, the run folder name)."""

    id: str
    kind: str
    group: str
    description: str = ""
    agent: str | None = None
    implementation: str | None = None
    observation_layout: str | None = None
    agent_config: Mapping[str, Any] | None = None
    training_config: str | None = None
    training_entry_point: str | None = None
    seeds: tuple[int, ...] = ()
    checkpoints: CheckpointRef | None = None
    evaluation_adapter: str | None = None
    rule: str | None = None
    parameters: Mapping[str, Any] | None = None
    parameters_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "group": self.group}
        if self.description:
            d["description"] = self.description
        if self.kind == "agent":
            d.update(agent=self.agent, observation_layout=self.observation_layout, seeds=list(self.seeds))
            for key in ("implementation", "evaluation_adapter"):
                if getattr(self, key) is not None:
                    d[key] = getattr(self, key)
            if self.agent_config is not None:
                d["agent_config"] = copy.deepcopy(dict(self.agent_config))
            if self.training_config is not None or self.training_entry_point is not None:
                d["training"] = {k: v for k, v in (("config", self.training_config),
                                                    ("entry_point", self.training_entry_point)) if v is not None}
            if self.checkpoints is not None:
                d["checkpoints"] = self.checkpoints.to_dict()
        else:
            d["rule"] = self.rule
            if self.parameters is not None:
                d["parameters"] = copy.deepcopy(dict(self.parameters))
            if self.parameters_from is not None:
                d["parameters_from"] = self.parameters_from
        return d


@dataclass(frozen=True)
class EvaluationSpec:
    """How arms are evaluated. ``canonical``: by ``oncorl.v2rl.evaluation`` (an :class:`EvaluationPlan` is derived);
    ``external``: by another evaluator, declared but not executable here. Sources are historical source names or
    patient sets ``{name, cohort, start, n[, replicate]}``. Unset optional fields take the EvaluationPlan's
    documented defaults, which ``describe`` and ``plan`` display."""

    protocol: str
    sources: tuple[Any, ...]
    noise_levels: tuple[str, ...]
    tuned_rules: str | None = None
    reference_rules: bool = False
    last_checkpoint_sources: tuple[str, ...] | None = None
    keep_observation_sources: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"protocol": self.protocol, "sources": copy.deepcopy(list(self.sources)),
                             "noise_levels": list(self.noise_levels), "reference_rules": self.reference_rules}
        if self.tuned_rules is not None:
            d["tuned_rules"] = self.tuned_rules
        for key in ("last_checkpoint_sources", "keep_observation_sources"):
            if getattr(self, key) is not None:
                d[key] = list(getattr(self, key))
        return d


@dataclass(frozen=True)
class StatisticsSpec:
    """A built-in design name (``oncorl.v2rl.stats.DESIGNS``) or an inline design mapping, and an explicit calling
    rule (``oncorl.v2rl.stats.CALLING_RULES``)."""

    design: Any
    calling_rule: str

    def to_dict(self) -> dict[str, Any]:
        return {"design": copy.deepcopy(self.design), "calling_rule": self.calling_rule}


@dataclass(frozen=True)
class OutputSpec:
    dir: str
    provenance: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"dir": self.dir, "provenance": list(self.provenance)}


@dataclass(frozen=True)
class StudySpec:
    schema: str
    id: str
    title: str
    status: str
    description: str
    environment_config: str
    cohorts: tuple[CohortUse, ...]
    arms: tuple[ArmSpec, ...]
    evaluation: EvaluationSpec
    statistics: StatisticsSpec
    outputs: OutputSpec
    environment_sha256: str | None = None
    hypothesis: str = ""
    notes: str = ""

    @property
    def agent_arms(self) -> tuple[ArmSpec, ...]:
        return tuple(a for a in self.arms if a.kind == "agent")

    @property
    def rule_arms(self) -> tuple[ArmSpec, ...]:
        return tuple(a for a in self.arms if a.kind == "rule")

    def arm(self, arm_id: str) -> ArmSpec:
        for a in self.arms:
            if a.id == arm_id:
                return a
        raise KeyError(arm_id)

    def to_dict(self) -> dict[str, Any]:
        env: dict[str, Any] = {"config": self.environment_config}
        if self.environment_sha256 is not None:
            env["sha256"] = self.environment_sha256
        d = {"schema": self.schema, "id": self.id, "title": self.title, "status": self.status,
             "description": self.description, "environment": env, "cohorts": [c.to_dict() for c in self.cohorts],
             "arms": [a.to_dict() for a in self.arms], "evaluation": self.evaluation.to_dict(),
             "statistics": self.statistics.to_dict(), "outputs": self.outputs.to_dict()}
        if self.hypothesis:
            d["hypothesis"] = self.hypothesis
        if self.notes:
            d["notes"] = self.notes
        return d

    # -------------------------------------------------------------------------------------------- parsing
    @classmethod
    def from_dict(cls, data: Any) -> StudySpec:
        d = _mapping(data, "", _TOP_REQUIRED, _TOP_OPTIONAL)
        if d["schema"] != SCHEMA:
            raise _fail("schema", f"{d['schema']!r} is not supported; expected {SCHEMA!r}")
        study_id = _text(d["id"], "id", STUDY_ID)
        env = _mapping(d["environment"], "environment", ("config",), ("sha256",))
        sha = env.get("sha256")
        if sha is not None and (not isinstance(sha, str) or not _SHA256.match(sha)):
            raise _fail("environment.sha256", "expected 64 lower-case hexadecimal characters")
        arms = tuple(_arm(a, f"arms[{i}]") for i, a in enumerate(_list(d["arms"], "arms")))
        _unique([a.id for a in arms], "arms", "arm id")
        _unique([a.group for a in arms], "arms", "group")
        return cls(schema=SCHEMA, id=study_id, title=_text(d["title"], "title"),
                   status=_choice(d["status"], "status", STATUSES), description=_text(d["description"], "description"),
                   environment_config=_path(env["config"], "environment.config"), environment_sha256=sha,
                   cohorts=tuple(_cohort(c, f"cohorts[{i}]") for i, c in enumerate(_list(d["cohorts"], "cohorts"))),
                   arms=arms, evaluation=_evaluation(d["evaluation"]), statistics=_statistics(d["statistics"]),
                   outputs=_outputs(d["outputs"]),
                   hypothesis=_text(d["hypothesis"], "hypothesis") if "hypothesis" in d else "",
                   notes=_text(d["notes"], "notes") if "notes" in d else "")


def _cohort(value: Any, where: str) -> CohortUse:
    c = _mapping(value, where, ("role", "cohort", "index"), ("patients",))
    patients = None
    if "patients" in c:
        p = c["patients"]
        if not isinstance(p, list) or len(p) != 2:
            raise _fail(f"{where}.patients", "expected [start, stop) as two integers")
        start, stop = _int(p[0], f"{where}.patients[0]"), _int(p[1], f"{where}.patients[1]")
        if stop <= start:
            raise _fail(f"{where}.patients", "stop must be greater than start")
        patients = (start, stop)
    return CohortUse(_choice(c["role"], f"{where}.role", ROLES), _text(c["cohort"], f"{where}.cohort"),
                     _int(c["index"], f"{where}.index"), patients)


_AGENT_REQUIRED = ("id", "kind", "group", "agent", "observation_layout", "seeds")
_AGENT_OPTIONAL = ("description", "implementation", "agent_config", "training", "checkpoints", "evaluation_adapter")
_RULE_REQUIRED = ("id", "kind", "group", "rule")
_RULE_OPTIONAL = ("description", "parameters", "parameters_from")


def _arm(value: Any, where: str) -> ArmSpec:
    if not isinstance(value, Mapping):
        raise _fail(where, f"expected a mapping, got {type(value).__name__}")
    kind = _choice(value.get("kind"), f"{where}.kind", ARM_KINDS)
    label = f"{where} ({value.get('id')})" if isinstance(value.get("id"), str) else where
    if kind == "agent":
        a = _mapping(value, label, _AGENT_REQUIRED, _AGENT_OPTIONAL)
    else:
        a = _mapping(value, label, _RULE_REQUIRED, _RULE_OPTIONAL)
    common = dict(id=_text(a["id"], f"{label}.id", ARM_ID), kind=kind, group=_text(a["group"], f"{label}.group", GROUP),
                  description=_text(a["description"], f"{label}.description") if "description" in a else "")
    if kind == "rule":
        if ("parameters" in a) == ("parameters_from" in a):
            raise _fail(label, "a rule arm needs exactly one of 'parameters' (inline) or 'parameters_from' (a file)")
        params = None
        if "parameters" in a:
            params = _plain(a["parameters"], f"{label}.parameters")
            if not isinstance(params, dict):
                raise _fail(f"{label}.parameters", "expected a mapping")
        return ArmSpec(**common, rule=_text(a["rule"], f"{label}.rule"), parameters=params,
                       parameters_from=_path(a["parameters_from"], f"{label}.parameters_from")
                       if "parameters_from" in a else None)
    seeds = [_int(s, f"{label}.seeds[{i}]") for i, s in enumerate(_list(a["seeds"], f"{label}.seeds"))]
    _unique(seeds, f"{label}.seeds", "seed")
    training_config = entry_point = None
    if "training" in a:
        t = _mapping(a["training"], f"{label}.training", (), ("config", "entry_point"))
        if not t:
            raise _fail(f"{label}.training", "give 'config' and/or 'entry_point'")
        training_config = _path(t["config"], f"{label}.training.config") if "config" in t else None
        entry_point = _reference(t["entry_point"], f"{label}.training.entry_point") if "entry_point" in t else None
    checkpoints = None
    if "checkpoints" in a:
        c = _mapping(a["checkpoints"], f"{label}.checkpoints", ("runs",), ("checkpoint",))
        name = c.get("checkpoint", "best")
        if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
            raise _fail(f"{label}.checkpoints.checkpoint", "expected 'best', 'last' or a file name")
        checkpoints = CheckpointRef(_path(c["runs"], f"{label}.checkpoints.runs"), name)
    agent_config = None
    if "agent_config" in a:
        agent_config = _plain(a["agent_config"], f"{label}.agent_config")
        if not isinstance(agent_config, dict):
            raise _fail(f"{label}.agent_config", "expected a mapping")
    return ArmSpec(**common, agent=_text(a["agent"], f"{label}.agent"),
                   implementation=_reference(a["implementation"], f"{label}.implementation")
                   if "implementation" in a else None,
                   observation_layout=_text(a["observation_layout"], f"{label}.observation_layout"),
                   agent_config=agent_config, training_config=training_config, training_entry_point=entry_point,
                   seeds=tuple(seeds), checkpoints=checkpoints,
                   evaluation_adapter=_reference(a["evaluation_adapter"], f"{label}.evaluation_adapter")
                   if "evaluation_adapter" in a else None)


def _evaluation(value: Any) -> EvaluationSpec:
    where = "evaluation"
    e = _mapping(value, where, ("protocol", "sources", "noise_levels"),
                 ("tuned_rules", "reference_rules", "last_checkpoint_sources", "keep_observation_sources"))
    sources = []
    for i, s in enumerate(_list(e["sources"], f"{where}.sources")):
        if isinstance(s, str):
            sources.append(_text(s, f"{where}.sources[{i}]"))
        else:
            m = _mapping(s, f"{where}.sources[{i}]", ("name", "cohort", "start", "n"), ("replicate",))
            sources.append(_plain(m, f"{where}.sources[{i}]"))
    names = [s if isinstance(s, str) else s["name"] for s in sources]
    _unique(names, f"{where}.sources", "source")
    noise = [_text(n, f"{where}.noise_levels[{i}]") for i, n in enumerate(_list(e["noise_levels"],
                                                                                 f"{where}.noise_levels"))]
    _unique(noise, f"{where}.noise_levels", "noise level")
    ref = e.get("reference_rules", False)
    if not isinstance(ref, bool):
        raise _fail(f"{where}.reference_rules", "expected true or false")
    opt = {}
    for key in ("last_checkpoint_sources", "keep_observation_sources"):
        if key in e:
            opt[key] = tuple(_text(x, f"{where}.{key}[{i}]") for i, x in enumerate(_list(e[key], f"{where}.{key}",
                                                                                         non_empty=False)))
    return EvaluationSpec(protocol=_choice(e["protocol"], f"{where}.protocol", PROTOCOLS), sources=tuple(sources),
                          noise_levels=tuple(noise), reference_rules=ref,
                          tuned_rules=_path(e["tuned_rules"], f"{where}.tuned_rules") if "tuned_rules" in e else None,
                          **opt)


def _statistics(value: Any) -> StatisticsSpec:
    s = _mapping(value, "statistics", ("design", "calling_rule"))
    design = s["design"]
    if isinstance(design, str):
        design = _text(design, "statistics.design")
    else:
        design = _plain(design, "statistics.design")
        if not isinstance(design, dict):
            raise _fail("statistics.design", "expected a built-in design name or a design mapping")
    return StatisticsSpec(design, _text(s["calling_rule"], "statistics.calling_rule"))


def _outputs(value: Any) -> OutputSpec:
    o = _mapping(value, "outputs", ("dir", "provenance"))
    records = [_choice(r, f"outputs.provenance[{i}]", PROVENANCE_RECORDS)
               for i, r in enumerate(_list(o["provenance"], "outputs.provenance"))]
    _unique(records, "outputs.provenance", "record")
    return OutputSpec(_path(o["dir"], "outputs.dir"), tuple(records))


def canonical_json(obj: Any) -> str:
    """Key-sorted compact JSON (ASCII; NaN refused): the canonical text that fingerprints are computed from."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
