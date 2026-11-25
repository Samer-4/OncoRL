"""Study registry (src/oncorl/v2rl/studies; Phase 2 Batch 7): parsing, validation and fingerprints.

Most tests validate variants of the illustrative example studies against a temporary copy of the tracked files they
reference, so the repository is never written. Tests that need the gitignored checkpoints are marked
``requires_artifacts``.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import oncorl.v2rl.studies as S
from oncorl.v2rl import agents as AG
from oncorl.v2rl.config import AgentSpec, load_experiment
from oncorl.v2rl.evaluation.plan import EvaluationPlan, PolicySpec, tuned_rules
from oncorl.v2rl.stats import StudyDesign, get_design

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "configs" / "studies"
EX_A = STUDIES / "example_td3_vs_tuned_rule_k10.yaml"
EX_B = STUDIES / "example_matd3_vs_structured_td3_k10.yaml"
TEMPLATE = STUDIES / "template_custom_multiagent.yaml"
TUNED = "results/v2rl/study_k10/tuned_baselines.json"
RUNS = {"td3": "results/v2rl/pilot/td3_clean_k10",
        "matd3_seq": "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10",
        "td3s": "results/v2rl/structured_critic/online/td3s_clean_k10"}
CKPTS_A = [f"{RUNS['td3']}/seed_{k}/best.pt" for k in range(5)]
CKPTS_B = [f"{RUNS[a]}/seed_{k}/best.pt" for a in ("matd3_seq", "td3s") for k in range(5)]
TRACKED = ["configs/v2rl/pilot.yaml", "configs/v2rl/coordinated_k10.yaml", "configs/v2rl/structured_td3_k10.yaml",
           TUNED, "ARTIFACTS.sha256", S.validate.BASELINE_MANIFEST,
           *[f"{r}/seed_{k}/config.yaml" for r in RUNS.values() for k in range(5)]]


def raw(path: Path = EX_A) -> dict:
    return yaml.safe_load(path.read_text())


@pytest.fixture
def root(tmp_path) -> Path:
    """A temporary repository root with copies of the tracked files the examples reference (no checkpoints)."""
    r = tmp_path / "repo"
    for rel in TRACKED:
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, r / rel)
    return r


def check(data: dict, root: Path, artifacts: bool = False) -> S.StudyReport:
    return S.validate_study(S.StudySpec.from_dict(data), root=root, check_artifacts=artifacts)


def codes(report: S.StudyReport, level: str = "error") -> set[str]:
    return report.codes(level)


def messages(report: S.StudyReport, level: str = "error") -> str:
    return "\n".join(f.message for f in report.by_level(level))


# ------------------------------------------------------------------------------------------------ parsing
def test_examples_parse_and_round_trip():
    listing = S.list_studies(STUDIES)
    # the three illustrative files must be present; real study files (e.g. anc_first_k10) may sit beside them
    assert {"example_matd3_vs_structured_td3_k10", "example_td3_vs_tuned_rule_k10",
            "template_custom_multiagent"} <= {i.id for i in listing}
    assert all(i.error is None for i in listing) and S.duplicate_ids(listing) == {}
    for path in (EX_A, EX_B, TEMPLATE):
        spec = S.load_study(path)
        assert S.StudySpec.from_dict(spec.to_dict()) == spec
        assert json.loads(S.canonical_json(spec.to_dict())) == spec.to_dict()
    assert {S.load_study(p).status for p in (EX_A, EX_B)} == {"example"}
    assert S.load_study(TEMPLATE).status == "template"


def _mut(fn):
    d = raw()
    fn(d)
    return d


def _arm(d, i=0):
    return d["arms"][i]


BAD = [
    (lambda d: d.update(schema="oncorl.study/2"), "schema"),
    (lambda d: d.pop("statistics"), "missing required"),
    (lambda d: d.update(extra_field=1), "unknown field"),
    (lambda d: d.update(id="Bad-ID"), "id"),
    (lambda d: d.update(status="final"), "status"),
    (lambda d: d.update(arms=[]), "must not be empty"),
    (lambda d: d["arms"].append(copy.deepcopy(d["arms"][0])), "duplicate arm id"),
    (lambda d: d["arms"].append({**copy.deepcopy(d["arms"][0]), "id": "A9"}), "duplicate group"),
    (lambda d: _arm(d, 1).update(parameters={"kind": "fixed", "dose": 75.0}), "exactly one of"),
    (lambda d: _arm(d, 1).pop("parameters_from"), "exactly one of"),
    (lambda d: _arm(d).pop("seeds"), "missing required"),
    (lambda d: _arm(d).update(seeds=[0, 0]), "duplicate seed"),
    (lambda d: _arm(d).update(seeds=[-1]), "integer >= 0"),
    (lambda d: _arm(d).update(seeds=[True]), "integer >= 0"),
    (lambda d: _arm(d).update(kind="ensemble"), "kind"),
    (lambda d: _arm(d).update(rule="x"), "unknown field"),
    (lambda d: _arm(d).update(id="A 1"), "must match"),
    (lambda d: _arm(d).update(implementation="no_colon"), "must match"),
    (lambda d: _arm(d).update(agent_config=[1, 2]), "expected a mapping"),
    (lambda d: _arm(d).update(agent_config={"lr": float("nan")}), "non-finite"),
    (lambda d: _arm(d)["checkpoints"].update(checkpoint="../best"), "file name"),
    (lambda d: _arm(d)["checkpoints"].update(runs="/abs/runs"), "unsafe path"),
    (lambda d: _arm(d)["training"].update(config="../outside.yaml"), "unsafe path"),
    (lambda d: _arm(d).update(training={}), "give 'config'"),
    (lambda d: d["environment"].update(config="configs\\v2rl\\pilot.yaml"), "unsafe path"),
    (lambda d: d["environment"].update(sha256="abc"), "64 lower-case"),
    (lambda d: d["outputs"].update(dir="results/studies/x/"), "unsafe path"),
    (lambda d: d["outputs"].update(dir="results/./studies/x"), "unsafe path"),
    (lambda d: d["outputs"].update(provenance=["everything"]), "provenance"),
    (lambda d: d["outputs"].update(provenance=["study_fingerprint", "study_fingerprint"]), "duplicate record"),
    (lambda d: d["cohorts"][0].update(role="testing"), "role"),
    (lambda d: d["cohorts"][1].update(patients=[100, 0]), "stop must be greater"),
    (lambda d: d["cohorts"][1].update(patients=[0]), "two integers"),
    (lambda d: d["evaluation"].update(protocol="manual"), "protocol"),
    (lambda d: d["evaluation"].update(sources=["report", "report"]), "duplicate source"),
    (lambda d: d["evaluation"].update(noise_levels=[]), "must not be empty"),
    (lambda d: d["evaluation"].update(reference_rules="yes"), "true or false"),
    (lambda d: d["evaluation"].update(sources=[{"name": "s", "cohort": "validation"}]), "missing required"),
    (lambda d: d["statistics"].update(design=[1]), "design name or a design mapping"),
    (lambda d: d["statistics"].pop("calling_rule"), "missing required"),
    (lambda d: d.update(description=""), "non-empty string"),
]


@pytest.mark.parametrize("mutate,match", BAD)
def test_structural_errors_are_refused_with_a_location(mutate, match):
    with pytest.raises(S.StudySpecError, match=match):
        S.StudySpec.from_dict(_mut(mutate))


def test_unreadable_and_non_mapping_files(tmp_path):
    for name, text in (("a.yaml", "schema: [unclosed"), ("b.json", "{not json"), ("c.yaml", "- a list")):
        (tmp_path / name).write_text(text)
        report = S.validate_study_file(tmp_path / name)
        assert not report.ok and codes(report) == {"schema"} and report.study is None
    with pytest.raises(S.StudySpecError, match=".yaml, .yml or .json"):
        S.load_study(tmp_path / "study.txt")
    with pytest.raises(S.StudySpecError, match="cannot be read"):
        S.load_study(tmp_path / "absent.yaml")


# ------------------------------------------------------------------------------------------------ examples
def test_examples_validate_structurally_without_artifacts(root):
    """Fresh-clone view: checkpoints are not read; absent ones are notes, never silently accepted."""
    for path in (EX_A, EX_B):
        r = check(raw(path), root)
        assert r.ok and not r.by_level("pending"), r.findings
        assert codes(r, "note") >= {"unverified"}
    r = check(raw(TEMPLATE), root)
    assert r.ok and not r.executable
    assert codes(r, "pending") == {"unknown_agent", "reference_missing", "not_trained", "adapter_required"}


@pytest.mark.requires_artifacts(*CKPTS_A, *CKPTS_B)
def test_examples_are_valid_and_executable_with_their_checkpoints():
    for path, n_ckpt in ((EX_A, 5), (EX_B, 10)):
        r = S.validate_study_file(path)
        assert r.ok and r.executable and codes(r, "warning") == set(), r.findings
        assert sum(1 for p in r.inputs if p.endswith(".pt")) == n_ckpt and all(r.inputs.values())
    r = S.validate_study_file(TEMPLATE)
    assert r.ok and not r.executable and r.inputs["contrib/comm_marl/train.yaml"] is None


def test_heterogeneous_arms_resolve_to_their_own_learner_classes(root):
    r = check(raw(EX_B), root)
    arms = r.resolved["arms"]
    assert arms["C1"]["agent_id"] == "matd3_seq" and arms["A2"]["agent_id"] == "td3_struct"
    assert arms["A2"]["agent"] == "td3s" and codes(r, "note") >= {"alias"}
    assert arms["C1"]["implementation"] != arms["A2"]["implementation"]
    assert arms["C1"]["config"]["combiner"] == "sequential" and arms["A2"]["config"]["type"] == "td3_struct"
    assert arms["C1"]["canonical_evaluation"] and arms["A2"]["canonical_evaluation"]
    assert r.resolved["arms"]["D"]["parameters"]["kind"] == "titrate"


# ------------------------------------------------------------------------------------------------ agents
def test_agent_registry_integration(root):
    d = raw()
    _arm(d).update(agent="ppo")
    assert codes(check(d, root)) >= {"unknown_agent"}
    d = raw()
    _arm(d).update(implementation="oncorl.v2rl.learners:MATD3Learner")
    assert "implementation_mismatch" in codes(check(d, root))
    d = raw()
    _arm(d).update(agent="TD3Learner")  # an alias: resolved, noted, and the file is not changed
    r = check(d, root)
    assert r.ok and "alias" in codes(r, "note") and S.StudySpec.from_dict(d).arms[0].agent == "TD3Learner"


@pytest.mark.parametrize("change,code", [
    ({"agent_config": {"type": "td3", "hidden_sizes": [64, 64]}}, "agent_config"),  # differs from training config
    ({"agent_config": {"type": "td3", "hiden": 1}}, "agent_config"),
    ({"agent_config": {"hidden_sizes": [256, 256]}}, "agent_config"),  # type must be stated
    ({"observation_layout": "history_v1"}, "observation_layout"),
    ({"observation_layout": "history_v2"}, "observation_layout"),
    ({"agent": "matd3"}, "agent_config"),  # the training configuration is a td3 configuration
])
def test_agent_configuration_and_layout_compatibility(root, change, code):
    d = raw()
    _arm(d).update(change)
    assert code in codes(check(d, root))


def test_inline_configuration_without_training_reference(root):
    d = raw()
    _arm(d).pop("training")
    _arm(d).pop("checkpoints")
    _arm(d)["agent_config"] = {"type": "matd3_seq"}
    _arm(d).update(agent="matd3_seq", group="matd3_seq-adj20_clean_k10")
    d["statistics"]["design"]["arms"] = {"A1": "matd3_seq-adj20_clean_k10"}
    assert "combiner 'sequential'" in messages(check(d, root))
    _arm(d)["agent_config"].update(combiner="sequential", critic_input="executed")
    assert codes(check(d, root)) == {"provenance"}  # an arm still to be trained must keep run_metadata
    d["outputs"]["provenance"].append("run_metadata")
    r = check(d, root)
    assert r.ok and codes(r, "pending") == {"not_trained"}
    _arm(d).pop("agent_config")
    assert "agent_config_missing" in codes(check(d, root))


class _FutureAgent:
    def __init__(self, config, seed):
        self.config, self.seed = config, seed


@pytest.fixture
def future_agent():
    def check_config(config, **_):
        if not isinstance(config, dict) or config.get("n_agents", 0) < 2:
            raise AG.AgentConfigError("needs n_agents >= 2")
        return config

    AG.register_agent(AG.AgentInfo(agent_id="future_marl", implementation="test_v2rl_studies:_FutureAgent",
                                   family="marl", variant="test", summary="test stand-in",
                                   config_schema="builtins:dict", observation_layouts=("base",),
                                   checkpoint_format="future/1", evaluation_interfaces=("observed_policy",)),
                      build=lambda c, s, **_: _FutureAgent(check_config(c), s), check_config=check_config,
                      config_from_mapping=check_config)
    yield
    AG.unregister_agent("future_marl")


def _future_study() -> dict:
    d = raw()
    d["status"] = "draft"
    d["arms"].insert(0, {"id": "X1", "kind": "agent", "agent": "future_marl", "group": "future_marl_clean_k10",
                         "observation_layout": "base", "seeds": [0, 1], "agent_config": {"n_agents": 3},
                         "evaluation_adapter": "mylab.future:make_policy"})
    d["outputs"]["provenance"].append("run_metadata")
    return d


def test_a_registered_future_agent_is_declared_not_assumed_compatible(root, future_agent):
    r = check(_future_study(), root)
    assert r.ok and not r.executable
    assert codes(r, "pending") == {"not_trained", "adapter_required"}
    assert codes(r, "warning") == {"statistics"}  # X1 is in no contrast
    assert r.resolved["evaluation"]["arms_not_in_plan"] == ["X1"]
    assert all(p.group != "future_marl_clean_k10" for p in EvaluationPlan.from_dict(r.resolved["evaluation"]["plan"])
               .policies)
    d = _future_study()
    d["arms"][0].pop("evaluation_adapter")
    assert "evaluation_interface" in codes(check(d, root))  # an error outside templates
    d["evaluation"]["protocol"] = "external"
    r = check(d, root)
    assert "external_evaluation" in codes(r, "note") and "evaluation_interface" not in codes(r)
    assert r.resolved["evaluation"]["protocol"] == "external" and "plan" not in r.resolved["evaluation"]
    d = _future_study()
    d["arms"][0]["agent_config"] = {"n_agents": 1}
    assert "needs n_agents >= 2" in messages(check(d, root))
    d = _future_study()
    d["arms"][0]["observation_layout"] = "history_v1"
    assert "observation_layout" in codes(check(d, root))


# ------------------------------------------------------------------------------------------------ cohorts
def _cohort_study(*uses) -> dict:
    d = raw()
    d["cohorts"] = [*raw()["cohorts"], *uses]
    return d


@pytest.mark.parametrize("use,code,match", [
    ({"role": "training", "cohort": "test", "index": 2}, "cohort_forbidden", "leakage: the held-out test cohort"),
    ({"role": "selection", "cohort": "test", "index": 2}, "cohort_forbidden", "leakage: the held-out test cohort"),
    ({"role": "tuning", "cohort": "test", "index": 2}, "cohort_forbidden", "leakage"),
    ({"role": "evaluation", "cohort": "test", "index": 2}, "cohort_forbidden", "explicit research approval"),
    ({"role": "evaluation", "cohort": "audit", "index": 3}, "cohort_forbidden", "one-shot"),
    ({"role": "training", "cohort": "audit", "index": 3}, "cohort_forbidden", "never reused"),
    ({"role": "evaluation", "cohort": "offline_critic", "index": 4}, "cohort_forbidden", "consumed"),
    ({"role": "evaluation", "cohort": "structured_confirm", "index": 8}, "cohort_forbidden", "consumed"),
    ({"role": "evaluation", "cohort": "showcase_demo", "index": 10}, "cohort_forbidden", "showcase"),
    ({"role": "evaluation", "cohort": "train", "index": 0}, "cohort_forbidden", "training-cohort patients"),
    ({"role": "training", "cohort": "validation", "index": 1}, "cohort_forbidden", "not training"),
    ({"role": "evaluation", "cohort": "new_cohort", "index": 11}, "cohort_unregistered", "never allocates one"),
    ({"role": "evaluation", "cohort": "train", "index": 1}, "cohort_collision", "registered as 'validation'"),
    ({"role": "evaluation", "cohort": "validation", "index": 1, "patients": [150, 250]}, "cohort_extent", "extent"),
    ({"role": "selection", "cohort": "validation", "index": 1, "patients": [0, 150]}, "cohort_overlap", "leakage"),
])
def test_cohort_restrictions(root, use, code, match):
    from oncorl.v2rl import cohorts as C

    r = check(_cohort_study(use), root)
    assert code in codes(r), r.findings
    assert match in messages(r)
    assert C.next_free_index() == 11 and 11 not in C.LEDGER  # nothing is ever allocated


@pytest.mark.parametrize("sources,code,match", [
    (["selection"], "cohort_overlap", "checkpoint selection"),
    (["tune"], "cohort_forbidden", "training-cohort patients"),
    (["test"], "evaluation", "never built"),
    (["audit"], "evaluation", "one-shot"),
    ([{"name": "held_out", "cohort": "test", "start": 0, "n": 10}], "evaluation", "never 'test'"),
    (["confirm"], "cohort_declaration", "not inside a declared evaluation use"),
])
def test_evaluation_sources_cannot_leak(root, sources, code, match):
    d = raw()
    d["evaluation"]["sources"] = sources
    r = check(d, root)
    assert code in codes(r) and match in messages(r), r.findings


def test_missing_cohort_declarations(root):
    for role in ("training", "tuning", "selection", "evaluation"):
        d = raw()
        d["cohorts"] = [c for c in d["cohorts"] if c["role"] != role]
        assert "cohort_declaration" in codes(check(d, root)), role


def test_selection_patients_come_from_the_arm_runs(root):
    """A run that selected checkpoints on 50 validation patients may not be reported on 'confirm' (25-99)."""
    cfg = root / "configs" / "selection50.yaml"
    data = yaml.safe_load((root / "configs/v2rl/pilot.yaml").read_text())
    data.setdefault("train", {})["selection_patients"] = 50
    cfg.write_text(yaml.safe_dump(data))
    d = raw()
    _arm(d)["training"]["config"] = "configs/selection50.yaml"
    d["evaluation"]["sources"] = ["report", "confirm"]
    d["cohorts"].append({"role": "evaluation", "cohort": "validation", "index": 1, "patients": [25, 100]})
    r = check(d, root)
    assert "cohort_overlap" in codes(r) and "validation patients 25-49" in messages(r)
    assert "outside the declared selection patients" in messages(r)


def test_validation_draws_no_patient_and_trains_nothing(root, monkeypatch):
    import oncorl.pmx.population as pop
    import oncorl.v2rl.data as data
    import oncorl.v2rl.evaluation.runner as runner
    import oncorl.v2rl.learners as L
    import oncorl.v2rl.train as train

    def forbidden(*a, **k):
        raise AssertionError("validation must not draw, train, evaluate or build")

    for mod, name in ((pop, "draw_patient"), (pop, "build_cohort"), (data, "cohort"), (train, "train"),
                      (runner, "run_plan"), (runner, "run_task"), (L, "build_learner"), (L, "load_learner")):
        monkeypatch.setattr(mod, name, forbidden)
    torch_state, np_state = torch.random.get_rng_state(), np.random.get_state()[1].copy()
    for path in (EX_A, EX_B, TEMPLATE):
        check(raw(path), root, artifacts=True)
        S.validate_study_file(path, check_artifacts=False)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert np.array_equal(np_state, np.random.get_state()[1])


# ------------------------------------------------------------------------------------------------ duplicates
def test_duplicate_study_ids(tmp_path):
    for name in ("one.yaml", "two.yaml"):
        shutil.copy(EX_A, tmp_path / name)
    listing = S.list_studies(tmp_path)
    assert S.duplicate_ids(listing) == {"example_td3_vs_tuned_rule_k10": [str(tmp_path / "one.yaml"),
                                                                          str(tmp_path / "two.yaml")]}
    r = S.validate_study_file(tmp_path / "one.yaml", check_artifacts=False)
    assert "duplicate_study" in codes(r) and "two.yaml" in messages(r)
    (tmp_path / "broken.yaml").write_text("id: [")
    assert next(i for i in S.list_studies(tmp_path) if i.path.endswith("broken.yaml")).error


# ------------------------------------------------------------------------------------------------ checkpoints
def test_missing_checkpoints_are_errors_when_artifacts_are_checked(root):
    r = check(raw(), root, artifacts=True)
    assert codes(r) == {"checkpoint_missing"} and len(r.errors) == 5
    assert "gitignored research artifact" in messages(r)
    d = raw()
    _arm(d)["checkpoints"]["runs"] = "results/studies/x/td3_clean_k10"  # not listed anywhere
    r = check(d, root, artifacts=True)
    assert codes(r) == {"checkpoint_missing"} and "gitignored" not in messages(r)


def _save_learner(root: Path, runs: str, seed: int, spec: AgentSpec, max_dose: float = 100.0) -> Path:
    lr = AG.build_registered_agent(spec.type, spec, seed, max_dose=max_dose)
    return lr.save(root / runs / f"seed_{seed}" / "best.pt")


def _local_runs(root: Path, spec: AgentSpec, max_dose: float = 100.0, runs: str = "results/studies/t/td3_clean_k10"):
    for k in range(5):
        _save_learner(root, runs, k, spec, max_dose)
    d = raw()
    _arm(d)["checkpoints"]["runs"] = runs
    return d


def test_checkpoint_compatibility_is_read_from_headers(root):
    pilot = load_experiment(root / "configs/v2rl/pilot.yaml").agent
    r = check(_local_runs(root, pilot), root, artifacts=True)
    assert r.ok and r.executable, r.findings
    r = check(_local_runs(root, AgentSpec(type="matd3")), root, artifacts=True)
    assert "checkpoint_mismatch" in codes(r) and "holds a matd3 learner" in messages(r)
    r = check(_local_runs(root, pilot, max_dose=60.0), root, artifacts=True)
    assert "max_dose" in codes(r)
    r = check(_local_runs(root, AgentSpec(**{**vars(pilot), "hidden_sizes": (32, 32)})), root, artifacts=True)
    assert "different agent configuration" in messages(r)
    hist = AgentSpec(**{**vars(pilot), "observation": "history_v1"})
    r = check(_local_runs(root, hist), root, artifacts=True)
    assert "observation_layout" in codes(r)
    d = _local_runs(root, pilot)
    (root / "results/studies/t/td3_clean_k10/seed_2/best.pt").write_bytes(b"garbage")
    assert "cannot be read" in messages(check(d, root, artifacts=True))


def test_corrupted_listed_checkpoints_are_detected(root):
    pilot = load_experiment(root / "configs/v2rl/pilot.yaml").agent
    d = _local_runs(root, pilot)
    rel = "results/studies/t/td3_clean_k10/seed_0/best.pt"
    with open(root / "ARTIFACTS.sha256", "a") as f:
        f.write(f"{'0' * 64}  {rel}\n")
    r = check(d, root, artifacts=True)
    assert codes(r) == {"checkpoint_corrupted"}
    assert r.inputs[rel] == "0" * 64  # the fingerprint records the listed digest


def test_agent_group_must_name_the_runs_folder(root):
    d = raw()
    _arm(d)["group"] = "td3_renamed"
    d["statistics"]["design"]["arms"] = {"A1": "td3_renamed"}
    assert "group_mismatch" in codes(check(d, root))


# ------------------------------------------------------------------------------------------------ fingerprints
def test_fingerprints_are_deterministic_and_canonical(root, tmp_path):
    a = check(raw(), root)
    assert a.fingerprint == check(raw(), root).fingerprint and a.fingerprint.startswith("sha256:")
    reordered = tmp_path / "reordered.json"
    reordered.write_text(json.dumps(dict(reversed(list(raw().items()))), indent=3))
    assert S.validate_study(S.load_study(reordered), root=root, check_artifacts=False).fingerprint == a.fingerprint
    d = raw()
    _arm(d)["agent"] = "TD3Learner"  # aliases resolve to the canonical identifier
    assert check(d, root).fingerprint == a.fingerprint
    assert set(a.inputs) == {"configs/v2rl/pilot.yaml", TUNED, *CKPTS_A}
    for change in (lambda d: d.update(description="changed"), lambda d: _arm(d).update(seeds=[0, 1, 2, 3]),
                   lambda d: d["evaluation"].update(noise_levels=["clean", "medium"]),
                   lambda d: d["statistics"].update(calling_rule="direction_consistent")):
        d = raw()
        change(d)
        assert check(d, root).fingerprint != a.fingerprint
    tuned = json.loads((root / TUNED).read_text())
    tuned["tuned_titrate_k10"]["down"] = 25.0
    (root / TUNED).write_text(json.dumps(tuned))
    assert check(raw(), root).fingerprint != a.fingerprint  # referenced files are covered


def test_fingerprint_does_not_depend_on_artifact_availability(root):
    """Listed checkpoints contribute their ARTIFACTS.sha256 digest, so a fresh clone computes the same value."""
    in_repo = S.validate_study(S.load_study(EX_A), root=ROOT, check_artifacts=False)
    assert check(raw(), root).fingerprint == in_repo.fingerprint
    assert S.validate_study(S.load_study(EX_A), root=ROOT, check_artifacts=True).fingerprint == in_repo.fingerprint


# ------------------------------------------------------------------------------------------------ references
@pytest.mark.parametrize("mutate,code", [
    (lambda d: d["outputs"].update(dir="results/v2rl/pilot"), "output_path"),
    (lambda d: d["outputs"].update(dir="docs/studies/x"), "output_path"),
    (lambda d: d["environment"].update(config="configs/v2rl/absent.yaml"), "reference_missing"),
    (lambda d: d["environment"].update(sha256="0" * 64), "hash_mismatch"),
    (lambda d: d["evaluation"].update(tuned_rules="results/absent.json"), "reference_missing"),
    (lambda d: _arm(d, 1).update(parameters_from="results/absent.json"), "reference_missing"),
    (lambda d: _arm(d, 1).update(rule="tuned_titrate_k99", group="tuned_titrate_k99"), "rule"),
    (lambda d: (_arm(d, 1).pop("parameters_from"), _arm(d, 1).update(parameters={"kind": "titrate", "start": 999})),
     "rule"),
    (lambda d: (_arm(d, 1).pop("parameters_from"), _arm(d, 1).update(parameters={"kind": "fixed", "dose": 75.0})),
     "rule_conflict"),
    (lambda d: _arm(d, 1).update(group="rule_d"), "group_mismatch"),
    (lambda d: d["evaluation"].update(sources=["reporting"]), "evaluation"),
    (lambda d: d["evaluation"].update(noise_levels=["loud"]), "evaluation"),
    (lambda d: d["evaluation"].update(last_checkpoint_sources=["confirm"]), "evaluation"),
    (lambda d: d["outputs"].update(provenance=["checkpoint_sha256"]), "provenance"),
    (lambda d: d["outputs"].update(provenance=["study_fingerprint"]), "provenance"),
])
def test_invalid_references(root, mutate, code):
    d = raw()
    mutate(d)
    assert code in codes(check(d, root))


def test_output_directory_safety(root):
    out = root / "results" / "studies"
    out.mkdir(parents=True)
    (root / "elsewhere").mkdir()
    (out / "example_td3_vs_tuned_rule_k10").symlink_to(root / "elsewhere")
    assert "output_path" in codes(check(raw(), root))
    (out / "example_td3_vs_tuned_rule_k10").unlink()
    (out / "example_td3_vs_tuned_rule_k10").mkdir()
    (out / "example_td3_vs_tuned_rule_k10" / "episodes.csv").write_text("x")
    r = check(raw(), root)
    assert r.ok and "output_exists" in codes(r, "warning")
    d = raw()
    d["outputs"]["dir"] = "results/studies/another_name"
    assert "output_path" in codes(check(d, root), "warning")


# ------------------------------------------------------------------------------------------------ statistics
@pytest.mark.parametrize("mutate,match", [
    (lambda d: (d["statistics"]["design"]["arms"].update(B1="matd3_seqb-adj20_clean_k10"),
                d["statistics"]["design"]["families"].update(B1="B")), "not an agent arm"),
    (lambda d: d["statistics"]["design"].update(arms={"A1": "td3_medium_k10"}), "group"),
    (lambda d: d["evaluation"].pop("tuned_rules"), "frontier needs"),
    (lambda d: d["statistics"].update(calling_rule="majority_vote"), "is not one of"),
    (lambda d: d["statistics"].update(design="no_such_design"), "unknown design"),
    (lambda d: d["statistics"].update(design="structured_k10"), "is not an agent arm"),
    (lambda d: d["statistics"]["design"].update(contrasts=[["D", "A1"]]), "must be an arm"),
    (lambda d: (_arm(d, 1).update(rule="tuned_titrate_k15", group="tuned_titrate_k15")), "but runs"),
])
def test_statistical_design_is_checked_against_the_study(root, mutate, match):
    d = raw()
    mutate(d)
    r = check(d, root)
    assert "statistics" in codes(r) and match in messages(r), r.findings


def test_seed_families_must_share_seeds(root):
    d = raw(EX_B)
    d["statistics"]["design"]["families"] = {"C1": "A", "A2": "A"}
    d["arms"][1]["seeds"] = [0, 1, 2]
    assert "must share seeds" in messages(check(d, root))


# ------------------------------------------------------------------------------------------------ parity
def test_evaluation_plan_and_design_equal_the_canonical_components(root):
    r = check(raw(), root)
    plan_dict = r.resolved["evaluation"]["plan"]
    direct = EvaluationPlan(config="configs/v2rl/pilot.yaml",
                            policies=(*[PolicySpec.agent(f"{RUNS['td3']}/seed_{k}") for k in range(5)],
                                      *tuned_rules(ROOT / TUNED)),
                            sources=("report",), noise_levels=("clean",), last_checkpoint_sources=(),
                            keep_observation_sources=())
    assert plan_dict == direct.to_dict() == EvaluationPlan.from_dict(plan_dict).to_dict()
    exp = load_experiment(ROOT / "configs/v2rl/pilot.yaml")
    assert r.resolved["evaluation"]["episodes_per_source"] == S.episode_counts(direct, exp) \
        == direct.episode_counts(exp)  # the canonical method draws the cohort; the study registry never does
    assert r.resolved["evaluation"]["tasks"] == S.task_count(direct, exp) == len(direct.tasks(exp))
    assert StudyDesign.from_dict(r.resolved["statistics"]["design"]) == StudyDesign.from_dict(
        raw()["statistics"]["design"])
    d = raw(EX_B)
    d["statistics"]["design"] = "structured_k10"
    report = check(d, root)
    assert report.resolved["statistics"]["design"] == get_design("structured_k10").to_dict()


def test_task_counts_match_with_last_checkpoints_and_several_sources():
    exp = load_experiment(ROOT / "configs/v2rl/pilot.yaml")
    plan = EvaluationPlan(config="configs/v2rl/pilot.yaml",
                          policies=(PolicySpec.agent(f"{RUNS['td3']}/seed_0"),
                                    PolicySpec.rule("fixed_75", {"kind": "fixed", "dose": 75.0})),
                          sources=("report", "confirm"), noise_levels=("clean", "medium"))
    assert S.task_count(plan, exp) == len(plan.tasks(exp)) and S.episode_counts(plan, exp) == plan.episode_counts(exp)


# ------------------------------------------------------------------------------------------------ side effects
_PROBE = textwrap.dedent("""
    import json, os, random, sys
    import numpy as np
    r0, n0 = random.getstate(), np.random.get_state()[1].tobytes()
    import oncorl.v2rl.studies as S
    S.list_studies(sys.argv[1])
    out = {"torch": "torch" in sys.modules, "simulator": "oncorl.pmx.population" in sys.modules,
           "train": "oncorl.v2rl.train" in sys.modules, "learners": "oncorl.v2rl.learners" in sys.modules}
    S.validate_study_file(sys.argv[2], check_artifacts=False)
    out.update(train_after="oncorl.v2rl.train" in sys.modules, learners_after="oncorl.v2rl.learners" in sys.modules,
               rng=r0 == random.getstate() and n0 == np.random.get_state()[1].tobytes())
    print("PROBE" + json.dumps(out))
""")


def _tree(*dirs: Path) -> dict:
    snap = {}
    for d in dirs:
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames[:] = [n for n in dirnames if n not in ("__pycache__", ".pytest_cache", ".ruff_cache")]
            for n in filenames:
                p = Path(dirpath) / n
                st = p.lstat()
                snap[str(p)] = (st.st_size, st.st_mtime_ns)
    return snap


def test_import_listing_and_validation_mutate_nothing(tmp_path):
    before = _tree(ROOT / "configs", ROOT / "src", ROOT / "docs", ROOT / "results" / "v2rl" / "pilot")
    studies_out = ROOT / "results" / "studies"  # may hold real study outputs; listing/validation must not touch it
    studies_before = (studies_out.exists(), _tree(studies_out))
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", _PROBE, str(STUDIES), str(EX_B)], cwd=tmp_path,
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.split("PROBE", 1)[1])
    assert out == {"torch": False, "simulator": False, "train": False, "learners": False, "train_after": False,
                   "learners_after": False, "rng": True}
    for path in (EX_A, EX_B, TEMPLATE):
        S.validate_study_file(path)
    assert _tree(ROOT / "configs", ROOT / "src", ROOT / "docs", ROOT / "results" / "v2rl" / "pilot") == before
    assert (studies_out.exists(), _tree(studies_out)) == studies_before and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------------------------------------ CLI
def _cli(*args, extra_path=None):
    path = str(ROOT / "src") + (f":{extra_path}" if extra_path else "")
    return subprocess.run([sys.executable, "-m", "oncorl.v2rl.studies", *map(str, args)], capture_output=True,
                          text=True, cwd=ROOT, env={"PYTHONPATH": path, "PATH": "/usr/bin:/bin"}, timeout=600)


def test_command_line(tmp_path):
    r = _cli("list")
    assert r.returncode == 0 and "template_custom_multiagent" in r.stdout
    assert "example_td3_vs_tuned_rule_k10" in r.stdout
    assert {s["id"] for s in json.loads(_cli("list", "--json").stdout)["studies"]} >= {
        "example_td3_vs_tuned_rule_k10", "example_matd3_vs_structured_td3_k10", "template_custom_multiagent"}
    r = _cli("validate", TEMPLATE, "--no-artifact-check")
    assert r.returncode == 0 and "VALID" in r.stdout and "executable: no" in r.stdout and "PENDING" in r.stdout
    r = _cli("describe", EX_B, "--no-artifact-check")
    assert r.returncode == 0 and "td3_struct (written 'td3s')" in r.stdout and "fingerprint: sha256:" in r.stdout
    doc = json.loads(_cli("describe", EX_A, "--no-artifact-check", "--json").stdout)
    assert doc["ok"] and doc["resolved"]["evaluation"]["plan"]["config"] == "configs/v2rl/pilot.yaml"
    r = _cli("plan", EX_A, "--no-artifact-check")
    assert r.returncode == 0 and r.stdout.startswith("DRY RUN") and "nothing is trained, evaluated or written" in \
        r.stdout and "python -m oncorl.v2rl.evaluation run --plan" in r.stdout
    r = _cli("plan", TEMPLATE, "--no-artifact-check")
    assert r.returncode == 0 and "agent arms NOT in it: ['X1']" in r.stdout and "not executable" in r.stdout
    bad = tmp_path / "bad.yaml"
    d = raw()
    d["cohorts"].append({"role": "evaluation", "cohort": "audit", "index": 3})
    bad.write_text(yaml.safe_dump(d))
    r = _cli("validate", bad, "--no-artifact-check")
    assert r.returncode == 1 and "INVALID" in r.stdout and "cohort_forbidden" in r.stdout
    assert _cli("plan", bad, "--no-artifact-check").returncode == 1
    shutil.copy(EX_A, tmp_path / "dup.yaml")
    assert _cli("list", tmp_path).returncode == 1
    r = _cli("--plugin", "no_such_plugin_xyz", "validate", EX_A)
    assert r.returncode == 2 and "cannot import plugin" in r.stderr
    (tmp_path / "plug.py").write_text(textwrap.dedent("""
        from oncorl.v2rl.agents import AgentInfo, register_agent
        register_agent(AgentInfo(agent_id="plug_marl", implementation="plug:A", family="marl", variant="plugin",
                                 summary="test plugin", config_schema="builtins:dict", observation_layouts=("base",)),
                       build=lambda c, s: None, config_from_mapping=dict)
        class A: pass
    """))
    study = _future_study()
    study["arms"][0]["agent"] = "plug_marl"
    (tmp_path / "plugdir").mkdir()
    (tmp_path / "plugdir" / "plug_study.yaml").write_text(yaml.safe_dump(study))
    r = _cli("validate", tmp_path / "plugdir" / "plug_study.yaml", "--no-artifact-check")
    assert r.returncode == 1 and "unknown_agent" in r.stdout
    r = _cli("--plugin", "plug", "validate", tmp_path / "plugdir" / "plug_study.yaml", "--no-artifact-check",
             extra_path=str(tmp_path))
    assert r.returncode == 0 and "adapter_required" in r.stdout, r.stdout
