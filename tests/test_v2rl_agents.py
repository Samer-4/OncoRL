"""Agent registry (src/oncorl/v2rl/agents) against the hash-frozen src/oncorl/v2rl/learners.py (Phase 2 Batch 6A).

The registry must add no behaviour. For every historical learner type and variant: class identity, construction
(initial weights, optimiser states, the global and private random streams, including the structured learners'
constructor side effect), actions, update outputs and checkpoints are those of direct construction, and the Batch 0
goldens are reproduced through the registry. Also covered: aliases and historical run labels, configuration
validation, registration of a future agent, the command line, and import side effects.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

import oncorl.v2rl.agents as A
from oncorl.v2rl import learners as L
from oncorl.v2rl.agents import historical as H
from oncorl.v2rl.buffer import ComponentReplay
from oncorl.v2rl.config import AGENT_TYPES, AgentSpec, load_experiment
from oncorl.v2rl.env import OBS_LAYOUTS

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "golden"
HISTORICAL = ("td3", "matd3", "matd3_seq", "matd3_seq_bounded", "td3_struct", "matd3_seq_struct")
SEQ = dict(combiner="sequential", critic_input="executed")
#: every learner type and every configuration variant used by research runs or covered by the goldens
SPECS = {
    "td3": dict(type="td3"),
    "td3_history": dict(type="td3", observation="history_v1"),
    "td3_nstep": dict(type="td3", n_step=3),
    "matd3_hard_min_raw": dict(type="matd3", combiner="hard_min", critic_input="raw_and_min"),
    "matd3_hard_min_exec": dict(type="matd3", combiner="hard_min", critic_input="executed"),
    "matd3_hard_min_gap_raw": dict(type="matd3", combiner="hard_min_gap"),
    "matd3_hard_min_gap_exec": dict(type="matd3", combiner="hard_min_gap", critic_input="executed"),
    "matd3_softmin_st": dict(type="matd3", combiner="softmin_st"),
    "matd3_softmin_st_gap": dict(type="matd3", combiner="softmin_st_gap"),
    "matd3_history": dict(type="matd3", observation="history_v1"),
    "matd3_seq": dict(type="matd3_seq", **SEQ),
    "matd3_seq_nstep": dict(type="matd3_seq", n_step=3, **SEQ),
    "matd3_seq_bounded": dict(type="matd3_seq_bounded", combiner="sequential_bounded", critic_input="executed"),
    "td3_struct": dict(type="td3_struct"),
    "matd3_seq_struct": dict(type="matd3_seq_struct", **SEQ),
}
LAM = np.array([0.2, 0.1, 0.3, 0.05])


def small(**kw) -> AgentSpec:
    return AgentSpec(hidden_sizes=(16, 16), batch_size=32, buffer_size=400, policy_delay=2, **kw)


def same(a, b, path="") -> None:
    """Recursive exact equality of state dicts, tensors, arrays and scalars (NaN equals NaN)."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a, b) or (a.is_floating_point() and torch.equal(a.isnan(), b.isnan())
                                     and torch.equal(a.nan_to_num(), b.nan_to_num())), path
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), path
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    else:
        assert a == b, path


def filled_buffer(lr) -> ComponentReplay:
    buf = ComponentReplay(lr.obs_dim, lr.n_actions, 400, 3)
    r = np.random.default_rng(5)
    for _ in range(120):
        buf.add(r.normal(size=lr.obs_dim), r.uniform(-1, 1, lr.n_actions), r.normal(0, 0.1), r.uniform(0, 1),
                r.uniform(0.5, 1), r.random() < 0.1, int(r.integers(4)), r.normal(size=lr.obs_dim))
    return buf


def exercise(lr) -> dict:
    """Six updates (with counterfactual states for structured critics), then greedy and exploratory actions and the
    action -> dose map, as in the Batch 0 learner goldens."""
    buf = filled_buffer(lr)
    if hasattr(lr, "cf_store"):
        lr.on_learning_start(buf)
        c = np.random.default_rng(9)
        for _ in range(10):
            lr.cf_add(c.normal(size=lr.obs_dim).astype(np.float32), np.sort(c.uniform(5, 100, 5)).tolist(),
                      c.normal(0, 0.2, 5).tolist(), c.uniform(0, 2, 5).tolist(), int(c.integers(4)), 40, LAM)
    infos = [lr.update(buf.sample(32), LAM) for _ in range(6)]
    obs = np.random.default_rng(11).normal(size=(16, lr.obs_dim)).astype(np.float32)
    grid = np.random.default_rng(13).uniform(-1, 1, size=(25, lr.n_actions)).astype(np.float32)
    return {"infos": infos, "actions": np.stack([lr.act(o, explore=False) for o in obs]),
            "explore": np.stack([lr.act(o, explore=True) for o in obs]),
            "to_dose": np.stack([np.asarray(lr.to_dose(a), np.float64) for a in grid]), "state": lr.state_dict()}


# ------------------------------------------------------------------------------------------------ identity
def test_registry_holds_the_six_historical_learners_as_the_frozen_classes():
    assert A.REGISTRY.ids()[:6] == HISTORICAL
    assert set(HISTORICAL) == set(AGENT_TYPES) == set(L._LEARNERS)
    assert tuple(i.agent_id for i in A.HISTORICAL_AGENTS) == HISTORICAL
    for agent_id in HISTORICAL:
        cls = L._LEARNERS[agent_id]
        assert A.get_agent_class(agent_id) is cls
        info = A.describe_agent(agent_id)
        assert info.historical and info.implementation == f"oncorl.v2rl.learners:{cls.__name__}"
        assert getattr(A, cls.__name__) is cls
    for name in A.LEARNER_EXPORTS:
        assert getattr(A, name) is getattr(L, name)
    assert Path(L.__file__).resolve() == ROOT / "src" / "oncorl" / "v2rl" / "learners.py"  # still the module


def test_metadata_matches_the_learners():
    for agent_id in HISTORICAL:
        info = A.describe_agent(agent_id)
        spec = small(type=agent_id, **H.REQUIRED_SETTINGS.get(agent_id, {}))
        lr = A.build_registered_agent(agent_id, spec, 0)
        assert info.action_components == lr.actor_names and len(info.action_components) == lr.n_actions
        dose = lr.to_dose(lr.act(np.zeros(lr.obs_dim, np.float32), explore=False))
        assert len(dose) == info.doses_per_decision
        assert info.observation_layouts == tuple(OBS_LAYOUTS)
        assert set(info.studied_layouts) <= set(info.observation_layouts)
        assert info.config_schema == "oncorl.v2rl.config:AgentSpec"
        assert A.import_reference(info.config_schema) is AgentSpec
        assert A.import_reference(info.checkpoint_loader) is L.load_learner
        assert info.checkpoint_format == A.V2RL_LEARNER_CHECKPOINT
        assert info.evaluation_interfaces == (A.AGENT_POLICY,)
        assert info.training == "oncorl.v2rl.train:train"
        assert all((ROOT / r).is_file() for r in info.references), info.references
        json.dumps(info.to_dict())  # plain data
    for agent_id, required in H.REQUIRED_SETTINGS.items():  # the requirements are the frozen AgentSpec's own
        with pytest.raises(ValueError):
            AgentSpec(type=agent_id)
        AgentSpec(type=agent_id, **required)


def test_studied_layouts_match_every_tracked_run_configuration():
    configs = sorted(ROOT.glob("results/v2rl/**/seed_*/config.yaml"))
    assert len(configs) >= 70
    for cfg in configs:
        agent = load_experiment(cfg).agent
        assert agent.observation in A.describe_agent(agent.type).studied_layouts, cfg


# ------------------------------------------------------------------------------------------------ aliases
ALIASES = {"TD3Learner": "td3", "MATD3Learner": "matd3", "SequentialMATD3Learner": "matd3_seq",
           "SequentialBoundedMATD3Learner": "matd3_seq_bounded", "TD3StructuredLearner": "td3_struct",
           "SequentialStructuredMATD3Learner": "matd3_seq_struct", "matd3_seqb": "matd3_seq_bounded",
           "td3s": "td3_struct", "matd3_seqs": "matd3_seq_struct"}


def test_aliases_resolve_to_the_canonical_identifiers():
    assert dict(A.REGISTRY.aliases()) == ALIASES
    for alias, agent_id in ALIASES.items():
        assert A.resolve_agent_id(alias) == agent_id
        assert A.describe_agent(alias) is A.describe_agent(agent_id)
        assert A.get_agent_class(alias) is L._LEARNERS[agent_id]
    for agent_id in HISTORICAL:
        assert A.resolve_agent_id(agent_id) == agent_id
        assert A.resolve_agent_id(L._LEARNERS[agent_id].__name__) == agent_id  # every checkpoint 'kind'


def test_every_historical_run_label_resolves_to_its_recorded_agent_type():
    labels = {}
    for cfg in sorted(ROOT.glob("results/v2rl/**/seed_*/config.yaml")):
        if cfg.parent.parent.name != "canary":  # results/v2rl/bounded_k10/canary/seed_0 has no run label
            labels.setdefault(cfg.parent.parent.name, set()).add(load_experiment(cfg).agent.type)
    assert len(labels) == 17 and {"td3s_clean_k10", "matd3_seqs-adj20_clean_k10", "matd3_seqb-adj20_clean_k10"} \
        <= set(labels)
    for label, types in labels.items():
        assert len(types) == 1
        assert A.agent_id_from_run_label(label) == next(iter(types)), label
        assert A.agent_id_from_run_label(label + "@last") == next(iter(types))


def test_default_run_names_and_design_groups_resolve():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from v2rl_train import run_name
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for cfg in sorted((ROOT / "configs" / "v2rl").glob("*.yaml")):
        exp = load_experiment(cfg)
        assert A.agent_id_from_run_label(run_name(exp)) == exp.agent.type, cfg
    from oncorl.v2rl.stats import DESIGNS

    expect = {"A1": "td3", "C1": "matd3_seq", "B1": "matd3_seq_bounded", "A2": "td3_struct", "C2": "matd3_seq_struct"}
    for design in DESIGNS.values():
        for label, group in design.arms.items():
            assert A.agent_id_from_run_label(group) == expect[label]


@pytest.mark.parametrize("label", ["", "td3", "td3_clean", "ppo_clean_k10", "td3_noisy_k10", "td3_clean_x10", None])
def test_malformed_or_unknown_run_labels_are_refused(label):
    with pytest.raises(A.UnknownAgentError):
        A.agent_id_from_run_label(label)


# ------------------------------------------------------------------------------------------------ construction
@pytest.mark.parametrize("name", sorted(SPECS))
def test_registry_construction_equals_direct_construction(name):
    """Same class, weights, optimiser and RNG states, the same global-RNG side effect, and identical actions, update
    outputs and checkpoints after training on the same data."""
    spec = small(**SPECS[name])
    torch.manual_seed(1234)
    g0, np0 = torch.random.get_rng_state(), np.random.get_state()[1].copy()
    direct = L.build_learner(spec, seed=7)
    g_direct = torch.random.get_rng_state()
    torch.manual_seed(1234)
    reg = A.build_registered_agent(spec.type, spec, 7)
    g_reg = torch.random.get_rng_state()
    assert type(reg) is type(direct) is L._LEARNERS[spec.type]
    assert reg.spec is spec  # the configuration is passed through, never copied or completed
    assert torch.equal(g_direct, g_reg)  # identical effect on the global torch RNG ...
    assert torch.equal(g0, g_direct) == (not spec.type.endswith("_struct"))  # ... which only the structured advance
    assert np.array_equal(np0, np.random.get_state()[1])  # NumPy's global RNG is never touched
    same(direct.state_dict(), reg.state_dict())
    same(exercise(direct), exercise(reg))


@pytest.mark.parametrize("agent_id", HISTORICAL)
def test_construction_options_are_passed_unchanged(agent_id):
    spec = small(type=agent_id, **H.REQUIRED_SETTINGS.get(agent_id, {}))
    for kw in (dict(max_dose=60.0), dict(max_dose=150), dict(device="cpu"), dict(device=torch.device("cpu"))):
        direct = L._LEARNERS[agent_id](spec, np.int64(3), kw.get("max_dose", 100.0), kw.get("device", "cpu"))
        reg = A.build_registered_agent(agent_id, spec, np.int64(3), **kw)
        assert reg.max_dose == direct.max_dose and reg.seed == direct.seed == 3
        same(direct.state_dict(), reg.state_dict())
    lr = A.build_registered_agent(agent_id, spec, 0, observation_layout=OBS_LAYOUTS["base"])
    assert lr.layout is OBS_LAYOUTS["base"]


def _single_thread(fn):
    threads = torch.get_num_threads()
    try:
        return fn()
    finally:
        torch.set_num_threads(threads)


def test_batch0_learner_goldens_are_reproduced_through_the_registry(monkeypatch):
    spec = importlib.util.spec_from_file_location("batch0_cases_registry", GOLDEN / "batch0_cases.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    calls = []

    def build(s, seed, max_dose=100.0, device="cpu"):
        calls.append(s.type)
        return A.build_registered_agent(s.type, s, seed, max_dose=max_dose, device=device)

    monkeypatch.setattr(G, "build_learner", build)
    now, ref = G.compute_learners(), np.load(GOLDEN / "learners.npz")
    assert len(calls) == len(G.LEARNER_SPECS) and set(now) == set(ref.files)
    for key in ref.files:
        if G.is_exact_platform():
            assert np.array_equal(ref[key], now[key], equal_nan=True), key
        else:
            assert np.allclose(now[key], ref[key], rtol=1e-4, atol=1e-5, equal_nan=True), key


def test_original_learner_golden_is_reproduced_through_the_registry(monkeypatch):
    spec = importlib.util.spec_from_file_location("gold_registry", ROOT / "tests" / "data" /
                                                  "make_v2rl_learner_golden.py")
    gold = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gold)
    monkeypatch.setattr(gold, "build_learner", lambda s, seed: A.build_registered_agent(s.type, s, seed))
    ref, now = np.load(ROOT / "tests" / "data" / "v2rl_learner_golden.npz"), _single_thread(gold.golden)
    for key in ref.files:
        assert np.array_equal(ref[key], now[key]), key


# ------------------------------------------------------------------------------------------------ checkpoints
@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "tests" / "data"))
    try:
        from diagnostics_smoke import smoke_run
    finally:
        sys.path.remove(str(ROOT / "tests" / "data"))
    out = tmp_path_factory.mktemp("agents_smoke")
    return {kind: _single_thread(lambda k=kind: smoke_run(out, k)) for kind in
            ("td3", "matd3_seq", "matd3_seq_bounded", "td3_struct", "matd3_seq_struct")}


@pytest.mark.parametrize("kind", ["td3", "matd3_seq", "matd3_seq_bounded", "td3_struct", "matd3_seq_struct"])
def test_smoke_trained_checkpoints_load_identically(smoke_runs, kind):
    obs = np.random.default_rng(2).normal(size=(12, 27)).astype(np.float32)
    for name in ("best.pt", "last.pt"):
        path = smoke_runs[kind] / name
        direct, by_type, auto = L.load_learner(path), A.load_registered_agent(path, kind), \
            A.load_registered_agent(path)
        assert A.checkpoint_agent_id(path) == kind
        header = A.inspect_checkpoint(path)
        assert header["format"] == A.V2RL_LEARNER_CHECKPOINT and header["defaulted_fields"] == []
        assert header["config"] == direct.spec and A.inspect_checkpoint(path, kind) == header
        for lr in (by_type, auto):
            assert type(lr) is type(direct)
            same(direct.state_dict(), lr.state_dict())
            assert lr.checkpoint_extra == direct.checkpoint_extra
            assert np.array_equal(np.stack([lr.act(o, False) for o in obs]),
                                  np.stack([direct.act(o, False) for o in obs]))
        buf = filled_buffer(direct)  # optimiser and RNG states continue identically
        same(direct.update(buf.sample(16), LAM), by_type.update(filled_buffer(by_type).sample(16), LAM))
        same(direct.state_dict(), by_type.state_dict())


@pytest.mark.parametrize("name", sorted(SPECS))
def test_saved_checkpoints_round_trip_for_every_variant(tmp_path, name):
    spec = small(**SPECS[name])
    lr = A.build_registered_agent(spec.type, spec, 4)
    exercise(lr)
    path = lr.save(tmp_path / "ck.pt", extra={"episode": 3})
    loaded = A.load_registered_agent(path)
    same(lr.state_dict(), loaded.state_dict())
    same(L.load_learner(path).state_dict(), loaded.state_dict())
    assert loaded.checkpoint_extra == {"episode": 3}


def test_older_checkpoints_load_with_the_frozen_defaults(tmp_path):
    """92 of the 160 research checkpoints predate later AgentSpec fields; they load with the defaults, as before."""
    lr = A.build_registered_agent("matd3", small(type="matd3"), 1)
    st = lr.state_dict()
    for key in ("n_step", "observation", "critic_input", "cf_weight"):
        del st["spec"][key]
    torch.save(st, tmp_path / "old.pt")
    header = A.inspect_checkpoint(tmp_path / "old.pt")
    assert {"n_step", "observation", "critic_input", "cf_weight"} <= set(header["defaulted_fields"])
    assert header["observation_layout"] == "base" and header["config"].critic_input == "raw_and_min"
    same(L.load_learner(tmp_path / "old.pt").state_dict(), A.load_registered_agent(tmp_path / "old.pt").state_dict())


def test_checkpoint_errors(tmp_path):
    lr = A.build_registered_agent("td3", small(type="td3"), 0)
    path = lr.save(tmp_path / "td3.pt")
    with pytest.raises(A.AgentCheckpointError, match="holds a td3 learner"):
        A.load_registered_agent(path, "matd3")
    with pytest.raises(A.AgentCheckpointError, match="not matd3"):
        A.inspect_checkpoint(path, "matd3")
    with pytest.raises(A.AgentCheckpointError, match="does not exist"):
        A.load_registered_agent(tmp_path / "absent.pt")
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(A.AgentCheckpointError, match="cannot be read"):
        A.checkpoint_agent_id(tmp_path / "junk.pt")
    trunc = tmp_path / "trunc.pt"
    trunc.write_bytes(path.read_bytes()[:200])
    with pytest.raises(A.AgentCheckpointError):
        A.load_registered_agent(trunc)
    torch.save({"actor": {}, "format_version": 1}, tmp_path / "v1.pt")  # the AhnChemoEnv TD3Agent format
    with pytest.raises(A.AgentCheckpointError, match="not a oncorl.v2rl-learner/1 checkpoint"):
        A.load_registered_agent(tmp_path / "v1.pt")
    st = lr.state_dict()
    st["kind"] = "MATD3Learner"
    torch.save(st, tmp_path / "kind.pt")
    with pytest.raises(A.AgentCheckpointError, match="does not match"):
        A.checkpoint_agent_id(tmp_path / "kind.pt")
    st = lr.state_dict()
    st["version"] = 2
    torch.save(st, tmp_path / "v2.pt")
    with pytest.raises(A.AgentCheckpointError, match="unsupported checkpoint version"):
        A.checkpoint_agent_id(tmp_path / "v2.pt")


RESEARCH = ["results/v2rl/pilot/td3_clean_k10", "results/v2rl/pilot/matd3-hard_min_clean_k10",
            "results/v2rl/pilot/matd3-hard_min-exec_clean_k10", "results/v2rl/pilot/matd3-hard_min_gap_clean_k10",
            "results/v2rl/pilot/matd3-hard_min_gap-exec_clean_k10", "results/v2rl/pilot/matd3-softmin_st_clean_k10",
            "results/v2rl/pilot/matd3-softmin_st_gap_clean_k10", "results/v2rl/history_k10/td3-hist_clean_k10",
            "results/v2rl/history_k10/matd3-hard_min-hist_clean_k10",
            "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10", "results/v2rl/nstep_k10/td3-n3_clean_k10",
            "results/v2rl/nstep_k10/matd3_seq-adj20-n3_clean_k10",
            "results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10",
            "results/v2rl/structured_critic/online/td3s_clean_k10",
            "results/v2rl/structured_critic/online/matd3_seqs-adj20_clean_k10"]
RESEARCH_CKPTS = [f"{r}/seed_0/best.pt" for r in RESEARCH]


@pytest.mark.requires_artifacts(*RESEARCH_CKPTS)
def test_research_checkpoints_load_through_the_registry_without_changing_outputs():
    for rel in RESEARCH_CKPTS:
        path = ROOT / rel
        agent_id = A.agent_id_from_run_label(Path(rel).parent.parent.name)
        assert A.checkpoint_agent_id(path) == agent_id, rel
        direct, reg = L.load_learner(path), A.load_registered_agent(path)
        assert type(reg) is type(direct) is A.get_agent_class(agent_id)
        same(direct.state_dict(), reg.state_dict(), rel)
        obs = np.random.default_rng(7).normal(size=(32, direct.obs_dim)).astype(np.float32)
        a_direct = np.stack([direct.act(o, False) for o in obs])
        assert np.array_equal(a_direct, np.stack([reg.act(o, False) for o in obs])), rel
        assert np.array_equal(np.stack([direct.to_dose(a) for a in a_direct]),
                              np.stack([reg.to_dose(a) for a in a_direct])), rel


@pytest.mark.requires_artifacts
def test_every_listed_research_learner_checkpoint_is_recognised():
    from conftest import listed_artifacts

    listed = [p for p in listed_artifacts() if p.startswith("results/v2rl/") and p.endswith(("/best.pt", "/last.pt"))]
    present = [p for p in listed if (ROOT / p).is_file()]
    if not present:
        pytest.skip("no research learner checkpoint is present in this checkout")
    labelled = 0
    for rel in present:
        run = (ROOT / rel).parent
        recorded = load_experiment(run / "config.yaml").agent.type  # the run's own configuration
        assert A.checkpoint_agent_id(ROOT / rel) == recorded, rel
        if run.name.startswith("seed_") and run.parent.name not in ("canary",):
            assert A.agent_id_from_run_label(run.parent.name) == recorded, rel
            labelled += 1
    assert len(present) == len(listed) == 160 and labelled == 146


# ------------------------------------------------------------------------------------------------ validation
def test_unknown_identifiers_are_refused():
    for bad in ("ppo", "TD3", "td3 ", "", None, 3):
        with pytest.raises(A.UnknownAgentError):
            A.resolve_agent_id(bad)
    with pytest.raises(A.UnknownAgentError, match="registered agents"):
        A.build_registered_agent("ppo", small(type="td3"), 0)
    for fn in (A.describe_agent, A.get_agent_class):
        with pytest.raises(A.UnknownAgentError):
            fn("ppo")
    assert isinstance(A.UnknownAgentError("x"), LookupError) and str(A.UnknownAgentError("x y")) == "x y"


@pytest.fixture
def no_construction(monkeypatch):
    """Fail if a learner class is ever requested: every invalid configuration must be refused before construction."""
    def fail(agent_id):
        raise AssertionError(f"a learner was built for an invalid request ({agent_id})")

    monkeypatch.setattr(H, "get_agent_class", fail)


def _mutated(**changes) -> AgentSpec:
    spec = AgentSpec(type="matd3_seq", **SEQ)
    for k, v in changes.items():
        setattr(spec, k, v)
    return spec


@pytest.mark.parametrize("agent_id,config,match", [
    ("td3", {"type": "td3"}, "must be an oncorl.v2rl.config.AgentSpec"),
    ("matd3", AgentSpec(type="td3"), "has type 'td3'"),
    ("td3_struct", AgentSpec(type="td3"), "has type 'td3'"),
    ("matd3_seq", _mutated(combiner="hard_min"), "requires combiner='sequential'"),
    ("matd3_seq", _mutated(critic_input="raw_and_min"), "requires critic_input='executed'"),
    ("matd3_seq", _mutated(seq_adjust_mg=-1.0), "seq_adjust_mg must be > 0"),
    ("matd3_seq", _mutated(observation="history_v2"), "observation must be one of"),
    ("matd3_seq", _mutated(n_step=0), "n_step"),
])
def test_invalid_configurations_are_refused_before_construction(no_construction, agent_id, config, match):
    with pytest.raises(A.AgentConfigError, match=match):
        A.build_registered_agent(agent_id, config, 0)
    with pytest.raises(A.AgentConfigError):
        A.check_agent_config(agent_id, config)


@pytest.mark.parametrize("kw,match", [
    (dict(seed=True), "seed"), (dict(seed=1.0), "seed"), (dict(seed=-1), "seed"), (dict(seed="0"), "seed"),
    (dict(max_dose=0), "max_dose"), (dict(max_dose=-5.0), "max_dose"), (dict(max_dose=float("nan")), "max_dose"),
    (dict(max_dose=float("inf")), "max_dose"), (dict(max_dose=True), "max_dose"), (dict(max_dose="100"), "max_dose"),
    (dict(device=5), "device"), (dict(observation_layout="history_v1"), "incompatible observation layout"),
    (dict(observation_layout=OBS_LAYOUTS["history_v1"]), "incompatible observation layout"),
    (dict(observation_layout="unknown_layout"), "incompatible observation layout"),
    (dict(observation_layout=7), "observation_layout must be"),
])
def test_invalid_construction_options_are_refused(no_construction, kw, match):
    seed = kw.pop("seed", 0)
    with pytest.raises(A.AgentConfigError, match=match):
        A.build_registered_agent("td3", small(type="td3"), seed, **kw)


def test_unexpected_construction_options_are_refused():
    with pytest.raises(TypeError):
        A.build_registered_agent("td3", small(type="td3"), 0, hidden_sizes=(8, 8))


def test_configurations_from_mappings_follow_the_experiment_loader():
    spec = A.agent_config_from_mapping("td3", {"type": "td3", "hidden_sizes": [16, 16]})
    assert spec == AgentSpec(type="td3", hidden_sizes=(16, 16))
    assert A.agent_config_from_mapping("matd3_seqs", {"type": "matd3_seq_struct", **SEQ}).type == "matd3_seq_struct"
    cases = [("td3", {"hidden_sizes": [16]}, "state type: td3 explicitly"),
             ("td3", {"type": "matd3"}, "states type 'matd3'"),
             ("td3_struct", {"type": "td3s"}, "states type 'td3s'"),
             ("td3", {"type": "td3", "hiden_sizes": [16]}, "unknown key"),
             ("matd3_seq", {"type": "matd3_seq"}, "combiner 'sequential'"),
             ("matd3", {"type": "matd3", "combiner": "softmin_st", "critic_input": "executed"}, "exact hard-min"),
             ("td3", [("type", "td3")], "must be a mapping")]
    for agent_id, data, match in cases:
        with pytest.raises(A.AgentConfigError, match=match):
            A.agent_config_from_mapping(agent_id, data)


def test_configurations_are_never_changed_by_validation():
    spec = small(type="matd3_seq", **SEQ)
    before = dict(vars(spec))
    assert A.check_agent_config("matd3_seq", spec, observation_layout="base") is spec
    A.build_registered_agent("matd3_seq", spec, 0)
    assert vars(spec) == before


# ------------------------------------------------------------------------------------------------ registration
@dataclass(frozen=True)
class ToyConfig:
    proposals: int = 3


class ToyAgent:
    """A stand-in for a future agent: its own configuration, action structure and checkpoint format."""

    def __init__(self, config: ToyConfig, seed: int):
        self.config, self.seed = config, seed

    def save(self, path: Path) -> Path:
        path.write_text(json.dumps({"format": "toy/1", "proposals": self.config.proposals, "seed": self.seed}))
        return path


def _toy_load(path, **_):
    d = json.loads(Path(path).read_text())
    if d.get("format") != "toy/1":
        raise A.AgentCheckpointError(f"{path} is not a toy/1 checkpoint")
    return ToyAgent(ToyConfig(d["proposals"]), d["seed"])


def _toy_check(config, **_):
    if not isinstance(config, ToyConfig) or config.proposals < 1:
        raise A.AgentConfigError("toy agents need a ToyConfig with proposals >= 1")
    return config


TOY = A.AgentInfo(agent_id="toy_multiagent", implementation="test_v2rl_agents:ToyAgent", family="toy",
                  variant="three proposals", summary="A test stand-in for a future multi-agent algorithm.",
                  config_schema="test_v2rl_agents:ToyConfig", observation_layouts=("base",),
                  action_components=("a", "b", "c"), checkpoint_format="toy/1", aliases=("ToyAgent", "toy"),
                  evaluation_interfaces=("custom_adapter",), limitations=("not trainable by oncorl.v2rl.train",))


@pytest.fixture
def toy():
    entry = A.register_agent(TOY, build=lambda c, s, **_: ToyAgent(_toy_check(c), s), load=_toy_load,
                             check_config=_toy_check, config_from_mapping=lambda m: _toy_check(ToyConfig(**m)))
    yield entry
    A.unregister_agent("toy_multiagent")


def test_a_future_agent_registers_without_touching_historical_code(toy, tmp_path):
    assert A.REGISTRY.ids()[-1] == "toy_multiagent" and A.REGISTRY.ids()[:6] == HISTORICAL
    info = A.describe_agent("toy")
    assert info is TOY and not info.historical and info.doses_per_decision is None
    assert A.get_agent_class("ToyAgent") is ToyAgent
    agent = A.build_registered_agent("toy_multiagent", ToyConfig(4), 9)
    assert isinstance(agent, ToyAgent) and agent.config.proposals == 4 and agent.seed == 9
    assert A.agent_config_from_mapping("toy", {"proposals": 2}) == ToyConfig(2)
    with pytest.raises(A.AgentConfigError):
        A.build_registered_agent("toy", ToyConfig(0), 0)
    path = agent.save(tmp_path / "toy.json")
    assert A.load_registered_agent(path, "toy").config == ToyConfig(4)
    with pytest.raises(A.AgentCheckpointError):  # no registry identifier in a foreign format: name the agent
        A.load_registered_agent(path)
    with pytest.raises(A.AgentCheckpointError, match="no checkpoint inspector"):
        A.inspect_checkpoint(path, "toy")
    assert "toy_multiagent" in {i.agent_id for i in A.list_agents()}


def test_registration_collisions_and_protection(toy):
    def info(**kw):
        return A.AgentInfo(**{**TOY.to_dict(), "agent_id": "other_agent", "aliases": (), **kw})

    def build(c, s, **_):
        return None

    cases = [(info(agent_id="td3"), "already registered"), (info(agent_id="toy_multiagent"), "already registered"),
             (info(agent_id="td3s"), "is an alias"), (info(aliases=("td3s",)), "already used"),
             (info(aliases=("matd3",)), "already used"), (info(aliases=("toy",)), "already used")]
    for inf, match in cases:
        with pytest.raises(A.AgentRegistrationError, match=match):
            A.register_agent(inf, build=build)
    with pytest.raises(A.AgentRegistrationError, match="historical agent cannot be replaced"):
        A.register_agent(info(agent_id="td3"), build=build, replace=True)
    with pytest.raises(A.AgentRegistrationError, match="only the six learners"):
        A.register_agent(info(historical=True), build=build)
    for agent_id in HISTORICAL:
        with pytest.raises(A.AgentRegistrationError, match="cannot be unregistered"):
            A.unregister_agent(agent_id)
    with pytest.raises(A.AgentRegistrationError, match="build must be callable"):
        A.register_agent(info(), build=None)
    with pytest.raises(A.AgentRegistrationError, match="load must be callable"):
        A.register_agent(info(), build=build, load="x")
    with pytest.raises(A.UnknownAgentError):
        A.unregister_agent("never_registered")
    replaced = A.register_agent(info(agent_id="toy_multiagent", aliases=("toy2",)), build=build, replace=True)
    assert A.resolve_agent_id("toy2") == "toy_multiagent" and replaced.info.aliases == ("toy2",)
    with pytest.raises(A.UnknownAgentError):
        A.resolve_agent_id("toy")  # the replaced entry's aliases are gone
    assert A.REGISTRY.ids()[:6] == HISTORICAL and dict(A.REGISTRY.aliases()).items() >= ALIASES.items()


@pytest.mark.parametrize("kw,match", [
    (dict(agent_id="Bad-Id"), "agent id"), (dict(agent_id="x"), "agent id"),
    (dict(implementation="no_colon"), "module:qualname"), (dict(config_schema=""), "config_schema is required"),
    (dict(family=" "), "family is required"), (dict(aliases="toy"), "sequence of non-empty strings"),
    (dict(aliases=("ok", "")), "sequence of non-empty strings"), (dict(aliases=("bad alias",)), "invalid alias"),
    (dict(aliases=("toy_multiagent",)), "invalid alias"), (dict(aliases=("a1", "a1")), "duplicate aliases"),
    (dict(doses_per_decision=3), "doses_per_decision"), (dict(historical="yes"), "historical must be a bool"),
    (dict(checkpoint_loader="pkg.mod"), "module:qualname"),
])
def test_malformed_metadata_is_refused(kw, match):
    with pytest.raises(A.AgentRegistrationError, match=match):
        A.AgentInfo(**{**TOY.to_dict(), **kw})


def test_registries_are_independent():
    reg = A.AgentRegistry()
    assert reg.ids() == ()
    reg.register(TOY, build=lambda c, s: None)
    assert reg.resolve("toy") == "toy_multiagent"
    with pytest.raises(A.UnknownAgentError):
        A.resolve_agent_id("toy")


# ------------------------------------------------------------------------------------------------ side effects
_PROBE = textwrap.dedent("""
    import json, os, random, sys
    import numpy as np
    before = sorted(os.listdir("."))
    r0, n0 = random.getstate(), np.random.get_state()[1].tobytes()
    import oncorl.v2rl.agents as A
    from oncorl.v2rl.agents.__main__ import main
    A.list_agents(); [A.describe_agent(i).to_dict() for i in A.REGISTRY.ids()]
    A.resolve_agent_id("td3s"); A.agent_id_from_run_label("matd3_seqb-adj20_clean_k10")
    main(["list"]); main(["describe", "td3_struct", "--json"])
    out = {"torch": "torch" in sys.modules, "learners": "oncorl.v2rl.learners" in sys.modules,
           "simulator": "oncorl.pmx.population" in sys.modules, "train": "oncorl.v2rl.train" in sys.modules}
    import torch
    t0 = torch.random.get_rng_state()
    cls = A.TD3Learner
    out.update(learners_after_access="oncorl.v2rl.learners" in sys.modules,
               train_after="oncorl.v2rl.train" in sys.modules,
               torch_rng=bool(torch.equal(t0, torch.random.get_rng_state())),
               rng=r0 == random.getstate() and n0 == np.random.get_state()[1].tobytes(),
               files=before == sorted(os.listdir(".")))
    print("PROBE" + json.dumps(out))
""")


def test_importing_listing_and_describing_have_no_side_effects(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-I", "-c", _PROBE], cwd=tmp_path, capture_output=True, text=True, env=env,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.split("PROBE", 1)[1])
    assert out == {"torch": False, "learners": False, "simulator": False, "train": False,
                   "learners_after_access": True, "train_after": False, "torch_rng": True, "rng": True, "files": True}
    assert list(tmp_path.iterdir()) == []


def _cli(*args, cwd=None, extra_path=None):
    path = str(ROOT / "src") + (f":{extra_path}" if extra_path else "")
    return subprocess.run([sys.executable, "-m", "oncorl.v2rl.agents", *args], capture_output=True, text=True,
                          cwd=cwd, env={"PYTHONPATH": path, "PATH": "/usr/bin:/bin"}, timeout=300)


def test_command_line(tmp_path):
    r = _cli("list")
    assert r.returncode == 0 and all(i in r.stdout for i in HISTORICAL) and "historical" in r.stdout
    r = _cli("describe", "td3s", "--json")
    assert r.returncode == 0 and json.loads(r.stdout) == A.describe_agent("td3_struct").to_dict()
    r = _cli("describe", "matd3_seqb")
    assert r.returncode == 0 and "id: matd3_seq_bounded" in r.stdout and "hard-coded" in r.stdout
    assert [i["agent_id"] for i in json.loads(_cli("list", "--json").stdout)] == list(HISTORICAL)
    r = _cli("describe", "ppo")
    assert r.returncode == 2 and "unknown agent 'ppo'" in r.stderr
    r = _cli("--plugin", "no_such_module_xyz", "list")
    assert r.returncode == 2 and "cannot import plugin" in r.stderr
    (tmp_path / "toy_plugin.py").write_text(textwrap.dedent("""
        from oncorl.v2rl.agents import AgentInfo, register_agent
        register_agent(AgentInfo(agent_id="toy_plugin_agent", implementation="toy_plugin:Agent", family="toy",
                                 variant="plugin", summary="registered by a plugin module",
                                 config_schema="toy_plugin:C"),
                       build=lambda config, seed: None)
        class Agent: pass
        class C: pass
    """))
    r = _cli("--plugin", "toy_plugin", "list", extra_path=str(tmp_path))
    assert r.returncode == 0 and "toy_plugin_agent" in r.stdout and "registered" in r.stdout
    r = _cli("--plugin", "toy_plugin", "describe", "toy_plugin_agent", extra_path=str(tmp_path))
    assert r.returncode == 0 and "historical: False" in r.stdout
