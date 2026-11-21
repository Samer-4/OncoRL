"""Explicit evaluation plans: patient sets, noise levels, checkpoints and policy specifications.

The reference implementation is ``cmd_evaluate`` / ``_eval_one`` in ``scripts/v2rl_coordinated.py``, the evaluator of
every study from the coordinated study onward (unchanged on disk). Its configuration was spread over module
constants (``CFG``, ``TUNED``) and a placeholder ``--runs`` argument. Here one immutable :class:`EvaluationPlan` holds
it, and nothing is read from a hard-coded path.

**Patient sets** (the ``source`` column) are the historical cohort definitions, built with ``oncorl.v2rl.data``
from the plan's experiment config (cohort master seed, ANC models, report range and noise replicate):

======== ========================================================== ==================== ========================
name     patients                                                   noise replicate      historical use
======== ========================================================== ==================== ========================
report   validation [eval.report_patient_start, +eval.report_patients) eval.noise_replicate primary reporting
confirm  validation 25-99                                           eval.noise_replicate secondary (coordinated, study)
selection validation 0 .. train.selection_patients - 1               0                    checkpoint selection set
tune     training 0-99                                              0                    rule tuning (κ = 10 study)
project  training 0-49                                              0                    schedule projection
======== ========================================================== ==================== ========================

Each patient set is crossed with every ANC model in ``env.anc_sets`` (patient-major order). Each episode's
observation noise comes from ``noise.master_seed`` keyed by (cohort, patient, ANC model, replicate). Every policy
therefore sees identical noise on an identical key: these are common random numbers. The test cohort is never built.
The one-shot audit cohort is deliberately not available.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oncorl.v2rl.config import NOISE_LEVELS, Experiment, load_experiment
from oncorl.v2rl.data import EpisodeKey, train_keys, validation_keys

#: per-visit observed features recorded by the coordinated evaluator (analysis only; never a policy input)
RECORD_FEATURES = ("n_doses_frac", "last_dose_frac", "tox_min_anc_course", "tox_n_below_severe_course",
                   "tox_n_below_1_course", "tox_below_hold", "onc_log_T_rel", "onc_log_T_trend")
HISTORICAL_SOURCES = ("report", "confirm", "selection", "tune", "project")
#: rule kinds accepted by ``oncorl.v2rl.policies.make_policy``
RULE_KINDS = ("fixed", "taper", "titrate", "two_draw_reduction", "nadir_guided", "schedule")
#: historical name -> canonical name (as in oncorl.v2rl.stats.cluster; errata N1)
POLICY_KIND_ALIASES = {"label_reduction": "two_draw_reduction"}
_FORBIDDEN_SOURCES = {"test": "the test cohort is never built", "audit": "the one-shot audit cohort is evaluated "
                      "exactly once by scripts/v2rl_audit_cohort.py and is not available here"}


class PlanError(ValueError):
    """An evaluation plan is invalid."""


# ------------------------------------------------------------------------------------------------ patients
@dataclass(frozen=True)
class PatientSet:
    """A named set of episode keys: ``cohort`` patients [start, start + n) x every ANC model.

    ``replicate=None`` means the experiment's ``eval.noise_replicate``.
    """

    name: str
    cohort: str
    start: int
    n: int
    replicate: int | None = None

    def __post_init__(self) -> None:
        if self.name in _FORBIDDEN_SOURCES:
            raise PlanError(f"patient set {self.name!r}: {_FORBIDDEN_SOURCES[self.name]}")
        if self.cohort not in ("validation", "train"):
            raise PlanError(f"patient set {self.name!r}: cohort must be 'validation' or 'train' (never 'test')")
        if self.start < 0 or self.n < 1:
            raise PlanError(f"patient set {self.name!r}: start must be >= 0 and n >= 1")

    def keys(self, exp: Experiment, noise: str) -> list[EpisodeKey]:
        rep = exp.eval.noise_replicate if self.replicate is None else self.replicate
        if self.cohort == "validation":
            return validation_keys(exp, self.start, self.n, noise, rep)
        return train_keys(exp, self.start, self.n, noise, rep)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "cohort": self.cohort, "start": self.start, "n": self.n,
                "replicate": self.replicate}


def historical_patient_set(name: str, exp: Experiment) -> PatientSet:
    """The historical definition of ``name`` for the experiment ``exp`` (see the module table)."""
    if name in _FORBIDDEN_SOURCES:
        raise PlanError(f"source {name!r}: {_FORBIDDEN_SOURCES[name]}")
    if name == "report":
        return PatientSet("report", "validation", exp.eval.report_patient_start, exp.eval.report_patients)
    if name == "confirm":
        return PatientSet("confirm", "validation", 25, 75)
    if name == "selection":
        return PatientSet("selection", "validation", 0, exp.train.selection_patients, replicate=0)
    if name == "tune":
        return PatientSet("tune", "train", 0, 100, replicate=0)
    if name == "project":
        return PatientSet("project", "train", 0, 50, replicate=0)
    raise PlanError(f"unknown source {name!r}; historical sources are {HISTORICAL_SOURCES} (or pass a PatientSet)")


# ------------------------------------------------------------------------------------------------ policies
@dataclass(frozen=True)
class PolicySpec:
    """One policy to evaluate. Use :meth:`agent` and :meth:`rule` to build specs with the historical naming."""

    kind: str
    name: str
    group: str
    params: Mapping[str, Any] = field(default_factory=dict)
    run: str | None = None
    checkpoint: str = "best"
    seed: int = -1

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", dict(self.params))
        if not self.name or not self.group:
            raise PlanError("a policy needs a name and a group")
        if self.kind == "agent":
            if not self.run:
                raise PlanError(f"agent {self.name}: no run directory")
            if self.checkpoint not in ("best", "last"):
                raise PlanError(f"agent {self.name}: checkpoint must be 'best' or 'last'")
        else:
            kind = POLICY_KIND_ALIASES.get(self.kind, self.kind)
            if kind not in RULE_KINDS:
                raise PlanError(f"policy {self.name}: unknown kind {self.kind!r} (agent or one of {RULE_KINDS})")
            object.__setattr__(self, "kind", kind)
            object.__setattr__(self, "params", {**self.params, "kind": kind})
            from oncorl.v2rl.policies import make_policy

            try:
                make_policy({**self.params, "name": self.name})
            except (KeyError, TypeError, ValueError) as exc:
                raise PlanError(f"rule {self.name}: invalid parameters {self.params}: {exc!r}") from exc

    # constructors with the coordinated evaluator's naming -------------------------------------------------
    @classmethod
    def agent(cls, run_dir: str | Path, checkpoint: str = "best") -> PolicySpec:
        """``<group>/seed_<k>`` from a run directory ``.../<group>/seed_<k>`` (``@last`` appended for last.pt)."""
        r = Path(run_dir)
        try:
            seed = int(r.name.split("_")[-1])
        except ValueError:
            raise PlanError(f"run directory {r} must be named seed_<k>") from None
        suffix = "@last" if checkpoint == "last" else ""
        return cls("agent", f"{r.parent.name}/{r.name}{suffix}", f"{r.parent.name}{suffix}", run=str(r),
                   checkpoint=checkpoint, seed=seed)

    @classmethod
    def rule(cls, name: str, params: Mapping[str, Any]) -> PolicySpec:
        if "kind" not in params:
            raise PlanError(f"rule {name}: parameters need a 'kind'")
        return cls(str(params["kind"]), name, name, params={k: v for k, v in params.items() if k != "name"})

    def with_checkpoint(self, checkpoint: str) -> PolicySpec:
        if self.kind != "agent":
            raise PlanError("only agents have checkpoints")
        if checkpoint == self.checkpoint:
            return self
        base_name, base_group = self.name.removesuffix("@last"), self.group.removesuffix("@last")
        suffix = "@last" if checkpoint == "last" else ""
        return PolicySpec("agent", base_name + suffix, base_group + suffix, run=self.run, checkpoint=checkpoint,
                          seed=self.seed)

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.run) / f"{self.checkpoint}.pt"

    def task_spec(self) -> dict[str, Any]:
        """The plain dict the historical ``_eval_one`` received for this policy (same keys, same order)."""
        if self.kind == "agent":
            d = {"kind": "agent", "run": self.run, "name": self.name, "group": self.group, "seed": self.seed}
            if self.checkpoint != "best":
                d["ckpt"] = self.checkpoint
            return d
        return {**self.params, "name": self.name}

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "agent":
            return {"kind": "agent", "run": self.run, "checkpoint": self.checkpoint, "name": self.name,
                    "group": self.group, "seed": self.seed}
        return {**self.params, "name": self.name}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PolicySpec:
        d = dict(d)
        if d.get("kind") == "agent":
            if set(d) <= {"kind", "run", "checkpoint"}:
                return cls.agent(d["run"], d.get("checkpoint", "best"))
            return cls("agent", d["name"], d["group"], run=d["run"], checkpoint=d.get("checkpoint", "best"),
                       seed=int(d.get("seed", -1)))
        if "name" not in d:
            raise PlanError(f"rule specification {d} needs a 'name'")
        return cls.rule(d.pop("name"), d)


def reference_rules() -> list[PolicySpec]:
    """The coordinated evaluator's reference policies (never tuned): no treatment, fixed 100, the two-draw rule and
    the nadir-guided rule."""
    return [PolicySpec.rule("no_treatment", {"kind": "fixed", "dose": 0.0}),
            PolicySpec.rule("fixed_100", {"kind": "fixed", "dose": 100.0}),
            PolicySpec.rule("two_draw_reduction", {"kind": "two_draw_reduction"}),
            PolicySpec.rule("nadir_guided", {"kind": "nadir_guided"})]


def tuned_rules(path: str | Path) -> list[PolicySpec]:
    """Tuned rules from a ``tuned_baselines.json`` file (read only; never re-tuned), in file order."""
    try:
        tuned = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise PlanError(f"cannot read tuned rules {path}: {exc}") from exc
    if not isinstance(tuned, dict) or not tuned:
        raise PlanError(f"{path}: expected a non-empty mapping of rule name -> parameters")
    return [PolicySpec.rule(name, params) for name, params in tuned.items()]


# ------------------------------------------------------------------------------------------------ plan
@dataclass(frozen=True)
class EvaluationPlan:
    """Everything an evaluation needs, explicitly. ``config`` is the experiment config whose environment, reward,
    noise master seed, cohorts and evaluation settings are used for every episode (the historical evaluator always
    used ``configs/v2rl/pilot.yaml``)."""

    config: str
    policies: tuple[PolicySpec, ...]
    sources: tuple[str | PatientSet, ...] = ("report", "confirm")
    noise_levels: tuple[str, ...] = ("clean", "medium")
    last_checkpoint_sources: tuple[str, ...] = ("report",)
    keep_observation_sources: tuple[str, ...] = ("report",)
    record_features: tuple[str, ...] = RECORD_FEATURES
    limit: int = 0

    def __post_init__(self) -> None:
        for attr in ("policies", "sources", "noise_levels", "last_checkpoint_sources", "keep_observation_sources",
                     "record_features"):
            object.__setattr__(self, attr, tuple(getattr(self, attr)))
        object.__setattr__(self, "config", str(self.config))
        if not self.policies:
            raise PlanError("an evaluation plan needs at least one policy")
        if not self.noise_levels or set(self.noise_levels) - set(NOISE_LEVELS):
            raise PlanError(f"noise levels must be a non-empty subset of {NOISE_LEVELS}")
        if len(set(self.noise_levels)) != len(self.noise_levels):
            raise PlanError("duplicate noise levels")
        if not isinstance(self.limit, int) or self.limit < 0:
            raise PlanError("limit must be a non-negative integer (0 = every episode)")
        names = [self.source_name(s) for s in self.sources]
        if not names or len(set(names)) != len(names):
            raise PlanError("sources must be non-empty and uniquely named")
        for s in self.sources:
            if isinstance(s, str) and s in _FORBIDDEN_SOURCES:
                raise PlanError(f"source {s!r}: {_FORBIDDEN_SOURCES[s]}")
            if isinstance(s, str) and s not in HISTORICAL_SOURCES:
                raise PlanError(f"unknown source {s!r}; historical sources are {HISTORICAL_SOURCES}")
        for attr in ("last_checkpoint_sources", "keep_observation_sources"):
            unknown = set(getattr(self, attr)) - set(names)
            if unknown:
                raise PlanError(f"{attr} {sorted(unknown)} are not among the plan's sources {names}")
        seen = set()
        for p in self.expanded_policies():
            if p.name in seen:
                raise PlanError(f"duplicate policy name {p.name!r} (names key the episode rows)")
            seen.add(p.name)

    @staticmethod
    def source_name(s: str | PatientSet) -> str:
        return s if isinstance(s, str) else s.name

    def patient_sets(self, exp: Experiment) -> dict[str, PatientSet]:
        return {self.source_name(s): (historical_patient_set(s, exp) if isinstance(s, str) else s)
                for s in self.sources}

    @property
    def agents(self) -> list[PolicySpec]:
        return [p for p in self.policies if p.kind == "agent"]

    @property
    def rules(self) -> list[PolicySpec]:
        return [p for p in self.policies if p.kind != "agent"]

    def last_checkpoint_agents(self) -> list[PolicySpec]:
        if not self.last_checkpoint_sources:
            return []
        return [a.with_checkpoint("last") for a in self.agents if a.checkpoint == "best"]

    def expanded_policies(self) -> list[PolicySpec]:
        return [*self.policies, *self.last_checkpoint_agents()]

    def load_experiment(self) -> Experiment:
        return load_experiment(self.config)

    def episode_counts(self, exp: Experiment | None = None) -> dict[str, int]:
        exp = exp or self.load_experiment()
        n = {name: len(ps.keys(exp, "clean")) for name, ps in self.patient_sets(exp).items()}
        return {k: min(v, self.limit) for k, v in n.items()} if self.limit else n

    def tasks(self, exp: Experiment | None = None) -> list[tuple[PolicySpec, str, str, int, bool]]:
        """(policy, source, noise, episode index, keep observations), in the coordinated evaluator's order:
        per noise level, per source, agents then rules; then the last-checkpoint agents on their sources."""
        n = self.episode_counts(exp)
        agents, rules, last = self.agents, self.rules, self.last_checkpoint_agents()
        keep = set(self.keep_observation_sources)
        out = []
        for noise in self.noise_levels:
            for src in map(self.source_name, self.sources):
                out += [(a, src, noise, i, src in keep) for a in agents for i in range(n[src])]
                out += [(r, src, noise, i, False) for r in rules for i in range(n[src])]
            for src in self.last_checkpoint_sources:
                out += [(a, src, noise, i, False) for a in last for i in range(n[src])]
        return out

    # serialisation ---------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"config": self.config, "policies": [p.to_dict() for p in self.policies],
                "sources": [s if isinstance(s, str) else s.to_dict() for s in self.sources],
                "noise_levels": list(self.noise_levels), "last_checkpoint_sources": list(self.last_checkpoint_sources),
                "keep_observation_sources": list(self.keep_observation_sources),
                "record_features": list(self.record_features), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], base: Path | None = None) -> EvaluationPlan:
        allowed = {"config", "policies", "tuned_rules", "reference_rules", "agents", "sources", "noise_levels",
                   "last_checkpoint_sources", "keep_observation_sources", "record_features", "limit"}
        unknown = set(d) - allowed
        if unknown:
            raise PlanError(f"unknown plan fields {sorted(unknown)}")
        if "config" not in d:
            raise PlanError("a plan needs an explicit 'config'")
        policies = [PolicySpec.from_dict(p) for p in d.get("policies", [])]
        policies += [PolicySpec.agent(r, "best") for r in d.get("agents", [])]
        if d.get("tuned_rules"):
            policies += tuned_rules(d["tuned_rules"])
        if d.get("reference_rules"):
            policies += reference_rules()
        sources = [s if isinstance(s, str) else PatientSet(**s) for s in d.get("sources", ("report", "confirm"))]
        kw = {k: tuple(d[k]) for k in ("noise_levels", "last_checkpoint_sources", "keep_observation_sources",
                                       "record_features") if k in d}
        return cls(config=d["config"], policies=tuple(policies), sources=tuple(sources),
                   limit=int(d.get("limit", 0)), **kw)

    @classmethod
    def from_file(cls, path: str | Path) -> EvaluationPlan:
        try:
            text = Path(path).read_text()
            if Path(path).suffix.lower() in (".yaml", ".yml"):
                import yaml

                data = yaml.safe_load(text)
            else:
                data = json.loads(text)
        except Exception as exc:
            raise PlanError(f"cannot read plan file {Path(path).name}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise PlanError("a plan file must hold one mapping")
        return cls.from_dict(data)


def check_checkpoints(plan: EvaluationPlan) -> dict[str, str]:
    """Fail early, before any episode runs, if a checkpoint is missing or unreadable. Returns path -> SHA-256."""
    import hashlib

    from oncorl.v2rl.learners import load_learner

    hashes = {}
    for p in plan.expanded_policies():
        if p.kind != "agent":
            continue
        path = p.checkpoint_path
        if not path.is_file():
            raise PlanError(f"agent {p.name}: checkpoint {path} does not exist")
        try:
            load_learner(path)
        except Exception as exc:  # corrupted, truncated or incompatible checkpoint
            raise PlanError(f"agent {p.name}: checkpoint {path} cannot be loaded: {exc!r}") from exc
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def plan_summary(plan: EvaluationPlan, exp: Experiment | None = None) -> dict[str, Any]:
    exp = exp or plan.load_experiment()
    sets = plan.patient_sets(exp)
    return {"episodes_per_source": plan.episode_counts(exp), "tasks": len(plan.tasks(exp)),
            "patient_sets": {k: v.to_dict() for k, v in sets.items()},
            "policies": len(plan.expanded_policies())}
