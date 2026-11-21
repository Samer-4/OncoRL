"""Canonical evaluation for OncoRL v2 experiments (research only; simulated patients; not a dosing tool).

It is a reusable replacement for the evaluate/merge/verify code of the historical scripts. Those scripts are
unchanged, and the tests compare this package with them exactly. The reference is ``scripts/v2rl_coordinated.py``
(``evaluate``, ``merge``, ``verify``), the evaluator of every study from the coordinated study onward.

* :mod:`.plan`: an explicit :class:`EvaluationPlan` (experiment config, policies, historical patient sets, noise
  levels, checkpoints, recorded features), with no hard-coded paths and no placeholder run directories.
* :mod:`.recorders`: the historical episode and visit schemas, the units, and the agent observation recorder.
* :mod:`.runner`: :func:`run_task` and :func:`run_plan`, with common random numbers and deterministic seeds.
* :mod:`.io`: read, validate, write (never overwriting), merge and verify evaluation directories.

Command line: ``python -m oncorl.v2rl.evaluation --help``.
"""

from .io import (
    EvaluationIOError,
    EvaluationTables,
    check_output_dir,
    merge_evaluations,
    read_evaluation,
    validate_tables,
    verify_against,
    write_evaluation,
)
from .plan import (
    HISTORICAL_SOURCES,
    RECORD_FEATURES,
    EvaluationPlan,
    PatientSet,
    PlanError,
    PolicySpec,
    check_checkpoints,
    historical_patient_set,
    reference_rules,
    tuned_rules,
)
from .recorders import EPISODE_COLUMNS, EPISODE_KEY, UNITS, AgentRecorder, visit_columns
from .runner import EvaluationResult, TaskContext, build_tasks, run_plan, run_task

__all__ = [
    "EPISODE_COLUMNS", "EPISODE_KEY", "HISTORICAL_SOURCES", "RECORD_FEATURES", "UNITS", "AgentRecorder",
    "EvaluationIOError", "EvaluationPlan", "EvaluationResult", "EvaluationTables", "PatientSet", "PlanError",
    "PolicySpec", "TaskContext", "build_tasks", "check_checkpoints", "check_output_dir", "historical_patient_set",
    "merge_evaluations", "read_evaluation", "reference_rules", "run_plan", "run_task", "tuned_rules",
    "validate_tables", "verify_against", "visit_columns", "write_evaluation",
]
