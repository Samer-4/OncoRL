"""Minimal study registry for OncoRL v2: versioned, validated experiment specifications (research only; simulated
patients; no clinical claims).

A study file (schema ``oncorl.study/1``, YAML or JSON) declares:

* the arms to compare: learned agents from the agent registry (:mod:`oncorl.v2rl.agents`) or rule-based policies;
* the environment configuration and its hash;
* each arm's observation layout, agent configuration, training reference, seeds and checkpoints;
* the uses of registered cohorts;
* the canonical evaluation protocol (:class:`~oncorl.v2rl.evaluation.EvaluationPlan`);
* the statistical design and calling rule (:mod:`oncorl.v2rl.stats`);
* the output location and the provenance records its runs must keep.

The registry is a configuration and validation layer, **not** a training or orchestration framework:

* validation only reads, and draws no patient;
* it never changes a study to make it valid;
* it never allocates a cohort.

It reuses the cohort ledger, the agent registry, the evaluation plan, the canonical statistics, provenance hashing
and artifact path safety, and duplicates none of them.

* :func:`load_study` parses a file (structure only); :func:`validate_study_file` / :func:`validate_study` check it
  and return a :class:`StudyReport` with findings, the resolved plan and a deterministic fingerprint.
* :func:`list_studies` lists a study directory (default ``configs/studies``); :func:`duplicate_ids` finds clashes.

Command line: ``python -m oncorl.v2rl.studies list | validate PATH | describe PATH | plan PATH``. Guide:
``docs/guides/studies.md``.
"""

from oncorl.v2rl.studies.registry import (
    DEFAULT_DIRECTORY,
    StudyListing,
    duplicate_ids,
    list_studies,
    load_study,
    read_study_file,
)
from oncorl.v2rl.studies.spec import (
    ARM_KINDS,
    PROTOCOLS,
    PROVENANCE_RECORDS,
    ROLES,
    SCHEMA,
    STATUSES,
    ArmSpec,
    CheckpointRef,
    CohortUse,
    EvaluationSpec,
    OutputSpec,
    StatisticsSpec,
    StudySpec,
    StudySpecError,
    canonical_json,
)
from oncorl.v2rl.studies.validate import (
    FINGERPRINT_SCHEMA,
    OUTPUT_ROOT,
    PERMITTED_ROLES,
    TEMPLATE_PENDING,
    Finding,
    StudyReport,
    episode_counts,
    task_count,
    validate_study,
    validate_study_file,
)

__all__ = [
    "ARM_KINDS", "DEFAULT_DIRECTORY", "FINGERPRINT_SCHEMA", "OUTPUT_ROOT", "PERMITTED_ROLES", "PROTOCOLS",
    "PROVENANCE_RECORDS", "ROLES", "SCHEMA", "STATUSES", "TEMPLATE_PENDING", "ArmSpec", "CheckpointRef", "CohortUse",
    "EvaluationSpec", "Finding", "OutputSpec", "StatisticsSpec", "StudyListing", "StudyReport", "StudySpec",
    "StudySpecError", "canonical_json", "duplicate_ids", "episode_counts", "list_studies", "load_study",
    "read_study_file", "task_count", "validate_study", "validate_study_file",
]
