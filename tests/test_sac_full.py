"""Gates of the full-scale SAC / multi-agent SAC study (docs/sac_full_scale_specification.md §2–§5, §9).

Research only; simulated patients. The learners, trainer, evaluator and launcher are the screening sandboxes, gated
by ``tests/test_screening.py``; these tests check the study's own wiring: the arms are the unchanged Stage 3
configurations, the parity audit reads the saved configurations, evaluation and selection use disjoint patient
partitions that never reach the sealed test or audit cohorts, interventions apply only to the two-specialist arm, and
the campaign launches only Arms B and C.
"""

from __future__ import annotations

import json
import sys

import pytest
import yaml

import oncorl.v2rl.contrib.screening  # noqa: F401  (registers the agents)
from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for
from oncorl.v2rl.contrib.sac_full import plan
from oncorl.v2rl.contrib.sac_full.__main__ import jobs_for
from oncorl.v2rl.contrib.screening.config import load_config
from oncorl.v2rl.evaluation.plan import historical_patient_set

BASE = "configs/v2rl/pilot.yaml"


def test_arms_are_the_unchanged_stage3_configurations():
    assert set(plan.ARMS) == {"B", "C"}
    for arm, sandbox in (("B", "S1"), ("C", "S3")):
        a = plan.ARMS[arm]
        raw = yaml.safe_load(open(a.config))
        assert a.config == f"configs/screening/stage3/{sandbox.lower()}.yaml"
        assert raw["sandbox"] == sandbox and raw["group"] == a.group
        assert set(raw) == {"sandbox", "group", "base_config", "base_overrides"}  # only the schedule is set
        assert raw["base_overrides"] == {"train.episodes": 3000, "train.warmup_episodes": 100,
                                         "train.eval_every_episodes": 250, "train.checkpoint_every_episodes": 250}
        cfg = load_config(a.config)
        assert cfg.multi_agent == a.multi == (sandbox == "S3")
        assert cfg.algorithm == "sac"
    assert plan.SEEDS == (0, 1, 2, 3, 4)
    assert plan.ARM_A["config"] == "configs/screening/stage3/s0.yaml"


def test_arm_a_schedule_overrides_equal_the_historical_defaults():
    s0 = load_config(plan.ARM_A["config"]).lexmarl_config()
    lxn = yaml.safe_load(open("configs/lexmarl/lex_noise_k10.yaml"))
    e_new = load_experiment(s0.base_config, s0.base_overrides)
    e_old = load_experiment(lxn["base_config"])
    assert e_new == e_old
    assert s0.arm == lxn["arm"] and s0.train_noise == lxn["train_noise"] and s0.preact_bound == lxn["preact_bound"]


def test_parity_audit_reads_saved_configurations():
    from oncorl.v2rl.contrib.sac_full.parity import COLUMNS, audit, differences

    df = audit()
    assert list(df.columns) == list(COLUMNS)
    same = df.drop(differences(df).index)
    for row in ("cohort master seed (patient generation)", "training episodes", "warm-up episodes",
                "selection cadence (episodes)", "γ per 21-day cycle", "evaluation (reporting)", "noise master seed",
                "batch / buffer", "τ", "networks (actors / critics)", "seeds"):
        assert row in same.index, row
    assert df.loc["training episodes"].tolist() == [3000] * 5
    assert set(differences(df).index) == {
        "training observation noise", "toxicity objective", "tumour objective", "agents / coordination",
        "learning rates (actor / critic)", "exploration", "target smoothing / policy delay", "pre-activation bound",
        "checkpoint selection (primary)", "critics", "actor parameters"}


def test_partitions_are_disjoint_and_never_reach_sealed_cohorts():
    exp = load_experiment(BASE)
    report = historical_patient_set("report", exp).keys(exp, "medium")
    confirm = historical_patient_set("confirm", exp).keys(exp, "medium")
    sel = selection_keys_for(exp, "mixture", ("clean", "low", "medium", "high"))
    ids = {name: {k.draw.patient_id for k in keys} for name, keys in
           (("report", report), ("confirm", confirm), ("selection", sel))}
    assert len(report) == 400 and len(confirm) == 300 and len(sel) == 100
    assert not (ids["report"] & ids["confirm"]) and not (ids["report"] & ids["selection"])
    assert not (ids["confirm"] & ids["selection"])
    # every key comes from the validation cohort (spawn key 1); the sealed sources are refused by the plan
    from oncorl.v2rl.evaluation.plan import PatientSet, PlanError

    assert {k.draw.spawn_key[0] for k in report + confirm + sel} == {PatientSet("x", "validation", 0, 1).keys(
        exp, "clean")[0].draw.spawn_key[0]}
    for forbidden in ("test", "audit"):
        with pytest.raises(PlanError):
            historical_patient_set(forbidden, exp)
    assert set(plan.SOURCES) == {"report", "confirm"} and plan.SECONDARY_SOURCES == ("report",)
    assert plan.PROBE_SOURCE == "report"


def _fake_runs(tmp_path, monkeypatch, arm, pls=1249, hist=999):
    monkeypatch.setattr(plan, "STUDY", tmp_path)
    for s in plan.SEEDS:
        d = arm.run_dir(s)
        d.mkdir(parents=True)
        (d / "selection_choice.json").write_text(json.dumps({"pls_episode": pls, "historical_episode": hist}))


def test_eval_and_intervention_tasks(tmp_path, monkeypatch):
    arm = plan.ARMS["C"]
    _fake_runs(tmp_path, monkeypatch, arm)
    main, last, hist = plan.eval_specs(arm, 3)
    assert [s["ckpt"] for s in main + last + hist] == ["ep_1249", "last", "ep_0999"]
    assert {s["seed"] for s in main + last + hist} == {3} and all(s["kind"] == "screening" for s in main)
    assert [s["group"] for s in main + last + hist] == [arm.group, arm.group + "@last", arm.group + "@hist"]
    tasks = plan.eval_tasks(arm, 3, BASE)
    by = {}
    for _, spec, src, noise, _ in tasks:
        by.setdefault((spec["group"], src, noise), 0)
        by[(spec["group"], src, noise)] += 1
    assert by == {(arm.group, "report", "clean"): 400, (arm.group, "report", "medium"): 400,
                  (arm.group, "confirm", "clean"): 300, (arm.group, "confirm", "medium"): 300,
                  (arm.group + "@last", "report", "clean"): 400, (arm.group + "@last", "report", "medium"): 400,
                  (arm.group + "@hist", "report", "clean"): 400, (arm.group + "@hist", "report", "medium"): 400}
    cf = plan.counterfactual_tasks(arm, 3, BASE)
    modes = {(t[1]["group"], t[1].get("o_mode", "learned"), t[1].get("x_mode", "learned"), t[3]) for t in cf}
    assert modes == {(f"{arm.group}~o_ceiling", "ceiling", "learned", n) for n in ("clean", "medium")} | \
        {(f"{arm.group}~x_100", "learned", "fixed100", n) for n in ("clean", "medium")}
    assert all(t[1]["ckpt"] == "ep_1249" and t[2] == "report" for t in cf)


def test_same_checkpoint_rules_share_rows(tmp_path, monkeypatch):
    arm = plan.ARMS["B"]
    _fake_runs(tmp_path, monkeypatch, arm, pls=2249, hist=2249)
    main, last, hist = plan.eval_specs(arm, 0)
    assert hist == [] and main[0]["ckpt"] == "ep_2249"
    with pytest.raises(ValueError):
        plan.counterfactual_tasks(arm, 0, BASE)


def test_campaign_launches_only_arms_b_and_c():
    jobs = jobs_for("train", sys.executable)
    assert len(jobs) == 10
    cfgs = {j.cmd[j.cmd.index("--config") + 1] for j in jobs}
    assert cfgs == {"configs/screening/stage3/s1.yaml", "configs/screening/stage3/s3.yaml"}
    assert all(j.cmd[2] == "oncorl.v2rl.contrib.screening" and j.cmd[3] == "train" for j in jobs)
    outs = {j.cmd[j.cmd.index("--out") + 1] for j in jobs}
    assert outs == {str(plan.STUDY / "runs" / "s1_lex_sac_stage3"), str(plan.STUDY / "runs" / "s3_lex_masac_stage3")}
    assert len(jobs_for("post", sys.executable)) == 10 and len(jobs_for("probe", sys.executable)) == 10


def test_primary_family_and_claim_levels_match_the_specification():
    from oncorl.v2rl.contrib.sac_full import report as R

    assert R.PRIMARY == (("P1", "MASAC", "D"), ("P2", "MASAC", "LXn"), ("P3", "MASAC", "SAC"),
                         ("P4", "SAC", "LXn"), ("P5", "SAC", "D"))
    assert R.K_PRIMARY == 5 and R.PRIMARY_VIEW == "pls/report/medium"
    assert R.ACHIEVEMENTS == {"A": "P1", "B": "P2", "C": "P3"}
    assert len({R.FAMILIES[x] for x in ("LXn", "SAC", "MASAC")}) == 3  # independent seed families (Welch)
    base = {"called": "higher", "verdict": "higher", "bonf_direction": "higher", "dense_tuned_called": "higher",
            "hindsight_envelope_called": "higher"}
    assert R.claim_level(base)[0] == "established"
    assert R.claim_level({**base, "bonf_direction": "none"})[0] == "supported but sensitive"
    lvl, why = R.claim_level({**base, "hindsight_envelope_called": "no difference"})
    assert lvl == "supported but sensitive" and "hindsight" in why
    assert R.claim_level({**base, "called": "lower", "verdict": "lower"})[0] == "contradicted"
    lvl, why = R.claim_level({**base, "called": "no difference", "verdict": "inconclusive"})
    assert lvl == "not established" and "not equivalence" in why
    assert "equivalent" in R.claim_level({**base, "called": "no difference",
                                          "verdict": "equivalent within ±0.05"})[1]


def test_seed_interval_matches_welch_and_one_sample_constructions():
    import numpy as np
    import pandas as pd
    from scipy import stats as sps

    from oncorl.v2rl.contrib.sac_full.report import seed_interval

    ps = pd.DataFrame({"arm": ["SAC"] * 5 + ["MASAC"] * 5, "seed": list(range(5)) * 2,
                       "adj": [0.01, 0.03, 0.02, 0.05, 0.00, 0.06, 0.02, 0.09, 0.04, 0.05]})
    m, lo, hi, kind = seed_interval(ps, "MASAC", "SAC", 0.95)
    a, b = ps[ps.arm == "MASAC"].adj.to_numpy(), ps[ps.arm == "SAC"].adj.to_numpy()
    t = sps.ttest_ind(a, b, equal_var=False)
    ci = t.confidence_interval(0.95)
    assert kind == "Welch t (seeds)" and np.isclose(m, a.mean() - b.mean())
    assert np.isclose(lo, ci.low) and np.isclose(hi, ci.high)
    m, lo, hi, kind = seed_interval(ps, "SAC", "D", 0.99)
    ci = sps.ttest_1samp(b, 0.0).confidence_interval(0.99)
    assert kind == "one-sample t vs rule" and np.isclose(lo, ci.low) and np.isclose(hi, ci.high)
