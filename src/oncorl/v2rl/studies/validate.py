"""Validation of a study (``oncorl.study/1``) against the registries, the cohort ledger, the referenced files and the
canonical evaluation and statistics.

Validation **only reads**. It writes no file, draws no patient, builds and trains no agent, runs no episode and
consumes no random number. Checkpoint headers are read with ``torch.load(weights_only=True)``; no learner is
constructed. Nothing in the study is changed to make it valid: every problem is reported as a :class:`Finding`.

Finding levels:

* ``error``: the study is invalid;
* ``pending``: valid so far, but not executable yet. Examples: an arm without checkpoints, an evaluation adapter that
  still has to be written, or, in a ``template``, an agent that is not registered;
* ``warning``: worth a look, for example a training environment that differs from the study environment;
* ``note``: information, for example an alias that was resolved.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oncorl.artifacts import (
    DEFAULT_ROOT,
    MANIFEST_NAME,
    ArtifactError,
    parse_manifest,
    resolve_destination,
    sha256_file,
)
from oncorl.v2rl.studies.spec import CheckpointRef, StudySpec, StudySpecError, canonical_json

FINGERPRINT_SCHEMA = "oncorl.study-fingerprint/1"
#: study outputs go here; historical result directories are never written by a study
OUTPUT_ROOT = "results/studies"
BASELINE_MANIFEST = "results/v2rl/bounded_k10/verification/baseline_manifest.json"
LEVELS = ("error", "warning", "pending", "note")
#: errors that a ``template`` reports as pending (its agents, configurations and checkpoints may not exist yet)
TEMPLATE_PENDING = frozenset({"unknown_agent", "agent_config_missing", "reference_missing", "checkpoint_missing",
                              "evaluation_interface"})
#: roles a study may give each registered cohort: the purposes recorded in docs/research/cohort_ledger.md. Every
#: other use of a registered cohort, and any unregistered cohort, needs explicit research approval.
PERMITTED_ROLES = {0: ("training", "tuning"), 1: ("selection", "evaluation")}
_COHORT_OF = {"train": 0, "validation": 1}


@dataclass(frozen=True)
class Finding:
    level: str
    code: str
    where: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "code": self.code, "where": self.where, "message": self.message}

    def __str__(self) -> str:
        return f"{self.level.upper():8s} [{self.code}] {self.where}: {self.message}"


@dataclass
class StudyReport:
    """The result of validating one study. ``ok``: no error. ``executable``: ok, nothing pending, not a template."""

    study: StudySpec | None
    path: str | None
    findings: list[Finding] = field(default_factory=list)
    fingerprint: str | None = None
    inputs: dict[str, str | None] = field(default_factory=dict)
    resolved: dict[str, Any] = field(default_factory=dict)

    def by_level(self, level: str) -> list[Finding]:
        return [f for f in self.findings if f.level == level]

    @property
    def errors(self) -> list[Finding]:
        return self.by_level("error")

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def executable(self) -> bool:
        return self.ok and not self.by_level("pending") and self.study is not None and self.study.status != "template"

    def codes(self, level: str | None = None) -> set[str]:
        return {f.code for f in self.findings if level is None or f.level == level}

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "study": None if self.study is None else self.study.id,
                "status": None if self.study is None else self.study.status, "ok": self.ok,
                "executable": self.executable, "fingerprint": self.fingerprint, "inputs": dict(self.inputs),
                "findings": [f.to_dict() for f in self.findings], "resolved": self.resolved}


# ------------------------------------------------------------------------------------------------ helpers
def episode_counts(plan, exp) -> dict[str, int]:
    """Episodes per source of an EvaluationPlan, from the patient-set definitions (no patient is drawn; equal to
    ``EvaluationPlan.episode_counts``, which builds the cohorts)."""
    n = {name: ps.n * len(exp.env.anc_sets) for name, ps in plan.patient_sets(exp).items()}
    return {k: min(v, plan.limit) for k, v in n.items()} if plan.limit else n


def task_count(plan, exp) -> int:
    """``len(plan.tasks(exp))`` without drawing patients."""
    n = episode_counts(plan, exp)
    per_noise = sum((len(plan.agents) + len(plan.rules)) * n[s] for s in map(plan.source_name, plan.sources))
    per_noise += sum(len(plan.last_checkpoint_agents()) * n[s] for s in plan.last_checkpoint_sources)
    return per_noise * len(plan.noise_levels)


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo < hi else None


def _cohort_refusal(entry, role: str) -> str:
    if entry.index == 2:
        if role in ("training", "tuning", "selection"):
            return "leakage: the held-out test cohort may never be used for training, tuning or selection"
        return ("the held-out test cohort is never built by the RL pipeline; evaluating on it needs explicit "
                "research approval")
    if entry.index == 3:
        return "the audit cohort was a pre-registered one-shot confirmation and is consumed; it is never reused"
    if entry.index == 0 and role == "evaluation":
        return "leakage: results may not be reported on training-cohort patients"
    if entry.index in PERMITTED_ROLES:
        return f"cohort {entry.index} ({entry.name}) may be used for {list(PERMITTED_ROLES[entry.index])}, not {role}"
    if entry.status.startswith("consumed"):
        return (f"cohort {entry.index} ({entry.name}) is consumed ({entry.purpose}); reusing it needs explicit "
                "research approval")
    return f"cohort {entry.index} ({entry.name}) is reserved: {entry.purpose} ({entry.status})"


# ------------------------------------------------------------------------------------------------ validator
class _Validator:
    def __init__(self, spec: StudySpec, root: Path, check_artifacts: bool):
        self.spec, self.root, self.check = spec, Path(root), bool(check_artifacts)
        self.report = StudyReport(spec, None)
        self.exp = None
        self.design = None
        self.plan = None
        self.listed: dict[str, str] = {}
        self.rule_params: dict[str, tuple[dict, str]] = {}
        self.canonical_agents: dict[str, list] = {}
        self.selection: list[tuple[str, tuple[int, int], str]] = []  # (arm, validation range, source)
        self.evaluation_ranges: list[tuple[int, tuple[int, int], str]] = []  # (cohort index, range, source)
        self.resolved_arms: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------------------------------------- utilities
    def add(self, level: str, code: str, where: str, message: str) -> None:
        if level == "error" and self.spec.status == "template" and code in TEMPLATE_PENDING:
            level = "pending"
        self.report.findings.append(Finding(level, code, where, message))

    def input(self, rel: str) -> str | None:
        """Record a referenced repository file's SHA-256 (``None`` if absent) and return it."""
        path = self.root / rel
        digest = sha256_file(path) if path.is_file() else None
        self.report.inputs[rel] = digest
        return digest

    def read_json(self, rel: str, where: str) -> Any:
        if self.input(rel) is None:
            self.add("error", "reference_missing", where, f"{rel} does not exist")
            return None
        try:
            return json.loads((self.root / rel).read_text())
        except (OSError, ValueError) as exc:
            self.add("error", "reference_invalid", where, f"{rel} cannot be read as JSON: {exc}")
            return None

    def load_experiment(self, rel: str, where: str):
        from oncorl.v2rl.config import load_experiment

        try:
            return load_experiment(self.root / rel)
        except Exception as exc:  # unreadable YAML or a configuration the frozen loader refuses
            self.add("error", "reference_invalid", where, f"{rel} is not a valid experiment configuration: {exc}")
            return None

    # ---------------------------------------------------------------------------------------- run
    def run(self) -> StudyReport:
        listed = self.root / MANIFEST_NAME
        try:
            self.listed = parse_manifest(listed) if listed.is_file() else {}
        except ArtifactError as exc:
            self.add("warning", "artifact_manifest", MANIFEST_NAME, f"cannot be parsed: {exc}")
        self.environment()
        for i, arm in enumerate(self.spec.arms):
            (self.agent_arm if arm.kind == "agent" else self.rule_arm)(arm, i)
        self.evaluation()
        self.cohorts()
        self.statistics()
        self.outputs()
        self.fingerprint()
        return self.report

    # ---------------------------------------------------------------------------------------- environment
    def environment(self) -> None:
        rel, where = self.spec.environment_config, "environment.config"
        digest = self.input(rel)
        if digest is None:
            self.add("error", "reference_missing", where, f"{rel} does not exist")
            return
        if self.spec.environment_sha256 is not None and digest != self.spec.environment_sha256:
            self.add("error", "hash_mismatch", "environment.sha256",
                     f"{rel} has SHA-256 {digest}, not the pinned {self.spec.environment_sha256}")
        exp = self.load_experiment(rel, where)
        if exp is None:
            return
        from oncorl.provenance import config_sha256
        from oncorl.v2rl.cohorts import LEDGER_MASTER_SEED

        if exp.cohort_master_seed != LEDGER_MASTER_SEED:
            self.add("error", "cohort_master_seed", where, f"cohort_master_seed {exp.cohort_master_seed} differs from "
                     f"the ledger's {LEDGER_MASTER_SEED}: the cohort references would name different patients")
        self.exp = exp
        self.report.resolved["environment"] = {"config": rel, "sha256": digest,
                                               "effective_config_sha256": config_sha256(exp.to_dict()),
                                               "max_dose": exp.env.max_dose, "anc_sets": list(exp.env.anc_sets)}

    # ---------------------------------------------------------------------------------------- agent arms
    def agent_arm(self, arm, i: int) -> None:
        from oncorl.v2rl import agents as AG
        from oncorl.v2rl.env import OBS_LAYOUTS

        where = f"arms[{i}] ({arm.id})"
        info = agent_id = None
        try:
            agent_id = AG.resolve_agent_id(arm.agent)
            info = AG.describe_agent(agent_id)
        except AG.UnknownAgentError:
            self.add("error", "unknown_agent", f"{where}.agent", f"agent {arm.agent!r} is not registered (register it "
                     "with oncorl.v2rl.agents.register_agent, and pass --plugin MODULE to the command line)")
        res: dict[str, Any] = {"agent": arm.agent, "agent_id": agent_id, "registered": info is not None,
                               "historical": bool(info and info.historical),
                               "implementation": info.implementation if info else arm.implementation,
                               "checkpoint_format": info.checkpoint_format if info else None,
                               "observation_layout": arm.observation_layout, "seeds": list(arm.seeds),
                               "doses_per_decision": info.doses_per_decision if info else None}
        self.resolved_arms[arm.id] = res
        if info is not None and arm.agent != agent_id:
            self.add("note", "alias", f"{where}.agent", f"{arm.agent!r} is an alias of {agent_id!r} (resolved; the "
                     "file is not changed)")
        if info is not None and arm.implementation is not None and arm.implementation != info.implementation:
            self.add("error", "implementation_mismatch", f"{where}.implementation", f"{arm.implementation} is not the "
                     f"registered implementation of {agent_id} ({info.implementation})")
        if info is not None and arm.observation_layout not in info.observation_layouts:
            self.add("error", "observation_layout", f"{where}.observation_layout", f"{agent_id} supports "
                     f"{list(info.observation_layouts)}, not {arm.observation_layout!r}")
        if self.spec.evaluation.protocol == "canonical" and arm.observation_layout not in OBS_LAYOUTS:
            self.add("error", "observation_layout", f"{where}.observation_layout", f"the environment provides "
                     f"{sorted(OBS_LAYOUTS)}, not {arm.observation_layout!r}")
        config = self.agent_config(arm, where, agent_id, info)
        res["config"] = None if config is None else _config_summary(config)
        self.checkpoints(arm, where, agent_id, info, config, res)
        self.agent_evaluation(arm, where, info, res)

    def agent_config(self, arm, where: str, agent_id, info):
        from oncorl.v2rl import agents as AG
        from oncorl.v2rl.cohorts import LEDGER_MASTER_SEED

        from_training = from_inline = None
        if arm.training_config is not None:
            rel = arm.training_config
            if self.input(rel) is None:
                self.add("error", "reference_missing", f"{where}.training.config", f"{rel} does not exist")
            elif info is not None and info.historical:
                exp = self.load_experiment(rel, f"{where}.training.config")
                if exp is not None:
                    from_training = exp.agent
                    if exp.agent.type != agent_id:
                        self.add("error", "agent_config", f"{where}.training.config",
                                 f"{rel} configures agent type {exp.agent.type!r}, not {agent_id!r}")
                    if exp.cohort_master_seed != LEDGER_MASTER_SEED:
                        self.add("error", "cohort_master_seed", f"{where}.training.config",
                                 f"{rel} uses cohort_master_seed {exp.cohort_master_seed}, not the ledger's "
                                 f"{LEDGER_MASTER_SEED}")
                    if self.exp is not None and (exp.env != self.exp.env or exp.noise.master_seed
                                                 != self.exp.noise.master_seed or exp.reward != self.exp.reward):
                        self.add("warning", "environment_mismatch", f"{where}.training.config",
                                 f"{rel} trains under a different environment, reward or noise seed than the study "
                                 "environment")
                    self.selection.append((arm.id, (0, exp.train.selection_patients), rel))
        if arm.agent_config is not None and info is not None:
            try:
                from_inline = AG.agent_config_from_mapping(agent_id, arm.agent_config)
            except AG.AgentRegistryError as exc:
                self.add("error", "agent_config", f"{where}.agent_config", str(exc))
        if from_training is not None and from_inline is not None and from_training != from_inline:
            self.add("error", "agent_config", f"{where}.agent_config",
                     "differs from the agent section of the training configuration")
        config = from_inline if from_inline is not None else from_training
        if config is not None and info is not None:
            try:
                AG.check_agent_config(agent_id, config, observation_layout=arm.observation_layout)
            except AG.AgentConfigError as exc:
                code = "observation_layout" if "observation layout" in str(exc) else "agent_config"
                self.add("error", code, where, str(exc))
        if arm.training_config is None and arm.agent_config is None and arm.checkpoints is None:
            self.add("error", "agent_config_missing", where,
                     "no agent configuration: give training.config, agent_config or checkpoints")
        return config

    def checkpoints(self, arm, where: str, agent_id, info, config, res: dict) -> None:
        from oncorl.v2rl import agents as AG

        ref: CheckpointRef | None = arm.checkpoints
        if ref is None:
            self.add("pending", "not_trained", where, "no checkpoints yet: the arm still has to be trained")
            res["checkpoints"] = []
            return
        res["checkpoints"] = [ref.path(s) for s in arm.seeds]
        if self.spec.evaluation.protocol == "canonical" and Path(ref.runs).name != arm.group:
            self.add("error", "group_mismatch", f"{where}.group", f"the canonical evaluator names an agent's group "
                     f"after its runs folder ({Path(ref.runs).name!r}), not {arm.group!r}")
        inspectable = info is not None and AG.REGISTRY.entry(agent_id).inspect_checkpoint is not None
        for seed in arm.seeds:
            rel, run_rel = ref.path(seed), ref.run_dir(seed)
            path = self.root / rel
            listed = self.listed.get(rel)
            present = path.is_file()
            self.report.inputs[rel] = listed if listed is not None else (sha256_file(path) if present else None)
            if info is not None and info.historical and (self.root / run_rel / "config.yaml").is_file():
                exp = self.load_experiment(f"{run_rel}/config.yaml", f"{where}.checkpoints")
                if exp is not None:  # the run's own record of its configuration
                    if exp.agent.type != agent_id:
                        self.add("error", "checkpoint_mismatch", f"{where}.checkpoints",
                                 f"{run_rel}/config.yaml records agent type {exp.agent.type!r}, not {agent_id!r}")
                    self.selection.append((arm.id, (0, exp.train.selection_patients), f"{run_rel}/config.yaml"))
            if not present:
                if self.check:
                    hint = (" (a gitignored research artifact listed in ARTIFACTS.sha256; see "
                            "docs/guides/reproducibility.md)") if listed else ""
                    self.add("error", "checkpoint_missing", f"{where}.checkpoints", f"{rel} does not exist{hint}")
                else:
                    self.add("note", "unverified", f"{where}.checkpoints", f"{rel} is absent and was not checked")
                continue
            if not self.check:
                continue
            if listed is not None and sha256_file(path) != listed:
                self.add("error", "checkpoint_corrupted", f"{where}.checkpoints",
                         f"{rel} does not match its SHA-256 in ARTIFACTS.sha256")
                continue
            if not inspectable:
                self.add("warning", "checkpoint_unchecked", f"{where}.checkpoints", f"{rel}: compatibility cannot be "
                         "checked (the agent registers no checkpoint inspector)")
                continue
            try:
                header = AG.inspect_checkpoint(path, agent_id)
            except AG.AgentCheckpointError as exc:
                self.add("error", "checkpoint_mismatch", f"{where}.checkpoints", str(exc))
                continue
            if header.get("observation_layout") != arm.observation_layout:
                self.add("error", "observation_layout", f"{where}.checkpoints", f"{rel} was trained on the "
                         f"{header.get('observation_layout')!r} layout, not {arm.observation_layout!r}")
            if self.exp is not None and "max_dose" in header and header["max_dose"] != self.exp.env.max_dose:
                self.add("error", "max_dose", f"{where}.checkpoints", f"{rel} has max_dose {header['max_dose']}, the "
                         f"environment {self.exp.env.max_dose}")
            if config is not None and "config" in header and header["config"] != config:
                self.add("error", "checkpoint_mismatch", f"{where}.checkpoints",
                         f"{rel} was trained with a different agent configuration than the arm declares")

    def agent_evaluation(self, arm, where: str, info, res: dict) -> None:
        from oncorl.v2rl import agents as AG

        if self.spec.evaluation.protocol == "external":
            self.add("note", "external_evaluation", where, "evaluated outside the canonical runner; to use the "
                     "canonical statistics, its episodes must follow the canonical episode schema "
                     "(oncorl.v2rl.evaluation.recorders)")
            res["canonical_evaluation"] = False
            return
        loadable = (info is not None and info.checkpoint_format == AG.V2RL_LEARNER_CHECKPOINT
                    and AG.AGENT_POLICY in info.evaluation_interfaces and info.doses_per_decision in (1, 2))
        ref = arm.checkpoints
        res["canonical_evaluation"] = bool(loadable)
        if loadable:
            if ref is not None and not ref.historical_name:
                self.add("error", "evaluation_interface", f"{where}.checkpoints.checkpoint", "the canonical runner "
                         "evaluates best.pt or last.pt only")
            elif ref is not None:
                from oncorl.v2rl.evaluation.plan import PlanError, PolicySpec

                try:
                    self.canonical_agents[arm.id] = [PolicySpec.agent(ref.run_dir(s), ref.checkpoint)
                                                     for s in arm.seeds]
                except PlanError as exc:
                    self.add("error", "evaluation", f"{where}.checkpoints", str(exc))
            return
        what = f"agent {arm.agent!r}" + (f" ({info.checkpoint_format or 'no checkpoint format'})" if info else "")
        if arm.evaluation_adapter is not None:
            self.add("pending", "adapter_required", f"{where}.evaluation_adapter", f"the canonical runner cannot "
                     f"evaluate {what}; the declared adapter {arm.evaluation_adapter} has to be implemented and "
                     "connected first (registration alone does not make an agent evaluable)")
        else:
            self.add("error", "evaluation_interface", where, f"the canonical runner cannot evaluate {what}: it loads "
                     "oncorl.v2rl-learner/1 checkpoints through AgentPolicy. Declare an evaluation_adapter, or use "
                     "evaluation.protocol: external")

    # ---------------------------------------------------------------------------------------- rule arms
    def rule_arm(self, arm, i: int) -> None:
        from oncorl.v2rl.evaluation.plan import PlanError, PolicySpec

        where = f"arms[{i}] ({arm.id})"
        if arm.group != arm.rule:
            self.add("error", "group_mismatch", f"{where}.group", f"rule episodes are grouped by the rule name "
                     f"({arm.rule!r}), not {arm.group!r}")
        params = arm.parameters
        if arm.parameters_from is not None:
            data = self.read_json(arm.parameters_from, f"{where}.parameters_from")
            if data is not None:
                if not isinstance(data, dict) or arm.rule not in data:
                    self.add("error", "rule", f"{where}.parameters_from", f"{arm.parameters_from} has no rule "
                             f"{arm.rule!r}")
                else:
                    params = data[arm.rule]
        self.resolved_arms[arm.id] = {"rule": arm.rule, "parameters": params}
        if params is None:
            return
        try:
            PolicySpec.rule(arm.rule, params)
        except PlanError as exc:
            self.add("error", "rule", where, str(exc))
            return
        self.rule_params[arm.rule] = (dict(params), where)

    # ---------------------------------------------------------------------------------------- evaluation
    def evaluated_rule_names(self) -> set[str]:
        if self.plan is not None:
            return {p.name for p in self.plan.rules}
        names = set(self.rule_params)
        ev = self.spec.evaluation
        if ev.tuned_rules is not None and (self.root / ev.tuned_rules).is_file():
            try:
                names |= set(json.loads((self.root / ev.tuned_rules).read_text()))
            except (OSError, ValueError, TypeError):
                pass
        return names

    def evaluation(self) -> None:
        from oncorl.v2rl.evaluation.plan import (
            EvaluationPlan,
            PatientSet,
            PlanError,
            PolicySpec,
            historical_patient_set,
            reference_rules,
            tuned_rules,
        )

        ev, where = self.spec.evaluation, "evaluation"
        sources = []
        for i, s in enumerate(ev.sources):
            try:
                ps = PatientSet(**s) if isinstance(s, dict) else (historical_patient_set(s, self.exp)
                                                                   if self.exp is not None else None)
            except (PlanError, TypeError) as exc:
                self.add("error", "evaluation", f"{where}.sources[{i}]", str(exc))
                continue
            sources.append(s if isinstance(s, str) else ps)
            if ps is not None:
                self.evaluation_ranges.append((_COHORT_OF[ps.cohort], (ps.start, ps.start + ps.n), ps.name))
        rules: dict[str, Any] = {}
        if ev.tuned_rules is not None:
            if self.input(ev.tuned_rules) is None:
                self.add("error", "reference_missing", f"{where}.tuned_rules", f"{ev.tuned_rules} does not exist")
            else:
                try:
                    rules.update({p.name: p for p in tuned_rules(self.root / ev.tuned_rules)})
                except PlanError as exc:
                    self.add("error", "evaluation", f"{where}.tuned_rules", str(exc))
        if ev.reference_rules:
            rules.update({p.name: p for p in reference_rules()})
        for name, (params, arm_where) in self.rule_params.items():
            spec = PolicySpec.rule(name, params)
            if name in rules and dict(rules[name].params) != dict(spec.params):
                self.add("error", "rule_conflict", arm_where, f"rule {name!r} has different parameters than the "
                         "evaluation's tuned or reference rules")
            rules.setdefault(name, spec)
        if ev.protocol != "canonical" or self.exp is None:
            self.report.resolved["evaluation"] = {"protocol": ev.protocol, "rules": sorted(rules)}
            return
        agents = [p for a in self.spec.agent_arms for p in self.canonical_agents.get(a.id, [])]
        opt = {k: getattr(ev, k) for k in ("last_checkpoint_sources", "keep_observation_sources")
               if getattr(ev, k) is not None}
        try:
            plan = EvaluationPlan(config=self.spec.environment_config, policies=tuple(agents + list(rules.values())),
                                  sources=tuple(sources), noise_levels=ev.noise_levels, **opt)
        except PlanError as exc:
            self.add("error", "evaluation", where, str(exc))
            self.report.resolved["evaluation"] = {"protocol": ev.protocol, "rules": sorted(rules)}
            return
        self.plan = plan
        self.report.resolved["evaluation"] = {
            "protocol": "canonical", "plan": plan.to_dict(), "episodes_per_source": episode_counts(plan, self.exp),
            "tasks": task_count(plan, self.exp), "agent_policies": len(plan.agents),
            "rules": [p.name for p in plan.rules],
            "last_checkpoint_sources": list(plan.last_checkpoint_sources),
            "keep_observation_sources": list(plan.keep_observation_sources),
            "arms_not_in_plan": [a.id for a in self.spec.agent_arms if a.id not in self.canonical_agents]}

    # ---------------------------------------------------------------------------------------- cohorts
    def cohorts(self) -> None:
        from oncorl.v2rl import cohorts as C

        declared: list[tuple[Any, Any]] = []
        resolved = []
        for i, use in enumerate(self.spec.cohorts):
            where = f"cohorts[{i}]"
            try:
                entry = C.check_registration(use.index, use.cohort)
            except C.UnregisteredCohortError:
                self.add("error", "cohort_unregistered", where, f"cohort index {use.index} ({use.cohort!r}) is not "
                         "registered. A new cohort needs explicit research approval and a ledger entry before any "
                         f"patient is drawn; the study registry never allocates one (next free index: "
                         f"{C.next_free_index()})")
                continue
            except C.CohortCollisionError as exc:
                self.add("error", "cohort_collision", where, str(exc))
                continue
            if use.role not in PERMITTED_ROLES.get(entry.index, ()):
                self.add("error", "cohort_forbidden", where, _cohort_refusal(entry, use.role))
                continue
            if use.patients is not None and use.patients[1] > entry.drawn:
                self.add("error", "cohort_extent", where, f"patients {use.patients[0]}-{use.patients[1] - 1} exceed "
                         f"the registered extent of {entry.name} (0-{entry.drawn - 1}); new patients need approval")
                continue
            declared.append((use, entry))
            resolved.append({**use.to_dict(), "purpose": entry.purpose, "status": entry.status})
        self.report.resolved["cohorts"] = resolved

        def ranges(role: str, index: int) -> list[tuple[int, int]]:
            return [u.patients or (0, e.drawn) for u, e in declared if u.role == role and e.index == index]

        roles = {(u.role, e.index) for u, e in declared}
        if self.spec.agent_arms and ("training", 0) not in roles:
            self.add("error", "cohort_declaration", "cohorts", "agent arms need a declared training cohort use "
                     "(train, index 0)")
        if self.selection and ("selection", 1) not in roles:
            self.add("error", "cohort_declaration", "cohorts", "agent arms select checkpoints on validation patients; "
                     "declare the selection use (validation, index 1)")
        if not any(u.role == "evaluation" for u, _ in declared):
            self.add("error", "cohort_declaration", "cohorts", "declare the evaluation cohort use")
        uses_tuned = self.spec.evaluation.tuned_rules is not None or any(a.parameters_from for a in self.spec.rule_arms)
        if uses_tuned and ("tuning", 0) not in roles:
            self.add("error", "cohort_declaration", "cohorts", "tuned rules were tuned on training patients "
                     "(scripts/v2rl_study.py tune: train 0-99); declare the tuning use (train, index 0)")
        first: dict[tuple[str, tuple[int, int]], str] = {}
        for a, rng, src in self.selection:
            first.setdefault((a, rng), src)
        for (arm_id, rng), src in first.items():  # every arm's selection patients are declared ...
            if ranges("selection", 1) and not any(lo <= rng[0] and rng[1] <= hi for lo, hi in ranges("selection", 1)):
                self.add("error", "cohort_declaration", "cohorts", f"arm {arm_id} selects checkpoints on validation "
                         f"patients {rng[0]}-{rng[1] - 1} ({src}), outside the declared selection patients")
        for index, rng, name in self.evaluation_ranges:  # ... and every evaluation source is a declared use
            if index != 1:
                self.add("error", "cohort_forbidden", f"evaluation.sources ({name})",
                         "leakage: results may not be reported on training-cohort patients")
            elif not any(lo <= rng[0] and rng[1] <= hi for lo, hi in ranges("evaluation", 1)):
                self.add("error", "cohort_declaration", f"evaluation.sources ({name})", f"validation patients "
                         f"{rng[0]}-{rng[1] - 1} are not inside a declared evaluation use")
        select = [(r, "declared selection") for r in ranges("selection", 1)] + \
                 [(rng, f"arm {a} selection ({src})") for (a, rng), src in first.items()]
        report = [(r, "declared evaluation") for r in ranges("evaluation", 1)] + \
                 [(rng, f"evaluation source {n}") for i, rng, n in self.evaluation_ranges if i == 1]
        seen = set()
        for (s, s_src) in select:
            for (e, e_src) in report:
                both = _overlap(s, e)
                if both and (both, s_src, e_src) not in seen:
                    seen.add((both, s_src, e_src))
                    self.add("error", "cohort_overlap", "cohorts", f"leakage: validation patients {both[0]}-"
                             f"{both[1] - 1} are used both for checkpoint selection ({s_src}) and for reporting "
                             f"({e_src})")

    # ---------------------------------------------------------------------------------------- statistics
    def statistics(self) -> None:
        from oncorl.v2rl.stats import CALLING_RULES, DesignError, StudyDesign, get_design

        st, where = self.spec.statistics, "statistics"
        if st.calling_rule not in CALLING_RULES:
            self.add("error", "statistics", f"{where}.calling_rule", f"{st.calling_rule!r} is not one of "
                     f"{sorted(CALLING_RULES)}")
        try:
            design = get_design(st.design) if isinstance(st.design, str) else StudyDesign.from_dict(st.design)
        except DesignError as exc:
            self.add("error", "statistics", f"{where}.design", str(exc))
            return
        self.design = design
        self.report.resolved["statistics"] = {"design": design.to_dict(), "calling_rule": st.calling_rule}
        agent_arms = {a.id: a for a in self.spec.agent_arms}
        for label, group in design.arms.items():
            arm = agent_arms.get(label)
            if arm is None:
                self.add("error", "statistics", f"{where}.design", f"design arm {label} ({group}) is not an agent arm "
                         "of this study")
            elif arm.group != group:
                self.add("error", "statistics", f"{where}.design", f"design arm {label} is group {group!r}, but the "
                         f"study arm's group is {arm.group!r}")
        names = self.evaluated_rule_names()
        if design.rule not in names:
            self.add("error", "statistics", f"{where}.design", f"the comparator rule {design.rule!r} is not evaluated")
        missing = [r for r in design.frontier_rules if r not in names]
        if missing:
            self.add("error", "statistics", f"{where}.design", f"the matched-toxicity frontier needs the rules "
                     f"{missing}, which are not evaluated (add evaluation.tuned_rules)")
        for arm in self.spec.rule_arms:
            if arm.id == design.rule_label and arm.rule != design.rule:
                self.add("error", "statistics", f"{where}.design", f"arm {arm.id} is the design's rule label but runs "
                         f"{arm.rule!r}, not the comparator {design.rule!r}")
        families: dict[str, set[tuple[int, ...]]] = {}
        for label, fam in design.families.items():
            if label in agent_arms:
                families.setdefault(fam, set()).add(agent_arms[label].seeds)
        for fam, seed_sets in families.items():
            if len(seed_sets) > 1:
                self.add("error", "statistics", f"{where}.design", f"arms of seed family {fam!r} must share seeds "
                         f"(paired by seed), got {sorted(seed_sets)}")
        for arm in self.spec.agent_arms:
            if arm.id not in design.arms:
                self.add("warning", "statistics", f"{where}.design", f"agent arm {arm.id} is in no contrast")
        if self.exp is not None and self.exp.reward.mode == "lagrangian" and self.exp.reward.kappa_days != design.kappa:
            self.add("warning", "statistics", f"{where}.design", f"design kappa {design.kappa} differs from the "
                     f"environment's constraint kappa_days {self.exp.reward.kappa_days}")

    # ---------------------------------------------------------------------------------------- outputs
    def outputs(self) -> None:
        out, where = self.spec.outputs, "outputs"
        if not out.dir.startswith(OUTPUT_ROOT + "/"):
            self.add("error", "output_path", f"{where}.dir", f"study outputs must go under {OUTPUT_ROOT}/ (historical "
                     "result directories are never written)")
        elif out.dir.split("/")[2] != self.spec.id:
            self.add("warning", "output_path", f"{where}.dir", f"expected {OUTPUT_ROOT}/{self.spec.id}/...")
        historical = set(self.listed)
        manifest = self.root / BASELINE_MANIFEST
        if manifest.is_file():
            try:
                historical |= set(json.loads(manifest.read_text()).get("files", {}))
            except (OSError, ValueError, AttributeError):
                pass
        clash = sorted(p for p in historical if p.startswith(out.dir + "/") or p == out.dir)
        if clash:
            self.add("error", "output_path", f"{where}.dir", f"{out.dir} contains historical research files, e.g. "
                     f"{clash[0]}")
        try:
            dest = resolve_destination(self.root, out.dir)
        except ArtifactError as exc:
            self.add("error", "output_path", f"{where}.dir", str(exc))
        else:
            if dest.exists() and not dest.is_dir():
                self.add("error", "output_path", f"{where}.dir", f"{out.dir} exists and is not a directory")
            elif dest.is_dir() and any(dest.iterdir()):
                self.add("warning", "output_exists", f"{where}.dir", f"{out.dir} already contains files; runs must "
                         "write new files (the canonical writers never overwrite)")
        need = {"study_fingerprint": True,
                "run_metadata": any(a.checkpoints is None for a in self.spec.agent_arms),
                "checkpoint_sha256": any(a.checkpoints is not None for a in self.spec.agent_arms)}
        for record, required in need.items():
            if required and record not in out.provenance:
                self.add("error", "provenance", f"{where}.provenance", f"{record!r} is required for this study")

    # ---------------------------------------------------------------------------------------- fingerprint
    def fingerprint(self) -> None:
        canonical = self.spec.to_dict()
        for arm in canonical["arms"]:
            res = self.resolved_arms.get(arm["id"], {})
            if arm["kind"] == "agent" and res.get("agent_id"):
                arm["agent"], arm["implementation"] = res["agent_id"], res["implementation"]
        if self.design is not None:
            canonical["statistics"]["design_resolved"] = self.design.to_dict()
        payload = {"schema": FINGERPRINT_SCHEMA, "study": canonical, "inputs": dict(sorted(self.report.inputs.items()))}
        self.report.fingerprint = "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
        self.report.resolved["arms"] = self.resolved_arms
        self.report.resolved["outputs"] = {"dir": self.spec.outputs.dir,
                                           "provenance": list(self.spec.outputs.provenance)}


def _config_summary(config: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(config):
        d = asdict(config)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
    return repr(config)


# ------------------------------------------------------------------------------------------------ entry points
def validate_study(spec: StudySpec, *, root: str | Path = DEFAULT_ROOT, check_artifacts: bool = True) -> StudyReport:
    """Validate a parsed study. ``check_artifacts=False`` skips reading checkpoints (absent ones become notes); the
    fingerprint is the same either way."""
    return _Validator(spec, Path(root), check_artifacts).run()


def validate_study_file(path: str | Path, *, root: str | Path = DEFAULT_ROOT,
                        check_artifacts: bool = True) -> StudyReport:
    """Read, parse and validate a study file. A structural problem is reported as one ``schema`` error. Other study
    files in the same directory with the same identifier are reported as ``duplicate_study`` errors."""
    from oncorl.v2rl.studies.registry import list_studies, read_study_file

    path = Path(path)
    try:
        spec = StudySpec.from_dict(read_study_file(path))
    except StudySpecError as exc:
        return StudyReport(None, str(path), [Finding("error", "schema", path.name, str(exc))])
    report = validate_study(spec, root=root, check_artifacts=check_artifacts)
    report.path = str(path)
    for other in list_studies(path.parent):
        if other.id == spec.id and Path(other.path).resolve() != path.resolve():
            report.findings.append(Finding("error", "duplicate_study", "id", f"study id {spec.id!r} is also used by "
                                           f"{Path(other.path).name}"))
    return report
