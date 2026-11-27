"""Gates of the root-cause investigation tooling (docs/root_cause_report.md). Research only; simulated patients.

The diagnostic replica must reproduce ``DosingEnv`` (open-loop plans and closed-loop titration rules, with noise and
missing labs); the closed-form tumour response must match the simulator; the boundary actor must pick the largest
feasible grid action; the hierarchical oracle with full allocation must equal greedy maximum feasible dosing; the
planner sees only measured information.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.contrib.rootcause import boundary, envaudit, oracle, planner
from oncorl.v2rl.contrib.rootcause import fastsim as F
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.evaluation.plan import historical_patient_set
from oncorl.v2rl.policies import make_policy
from oncorl.v2rl.rollout import run_episode

BASE = "configs/v2rl/pilot.yaml"


def _keys(noise, n):
    exp = load_experiment(BASE)
    return exp, historical_patient_set("confirm", exp).keys(exp, noise)[:n]


def test_replica_matches_env_on_random_plans():
    for noise in ("clean", "medium"):
        exp, keys = _keys(noise, 4)
        rows = F.validate(keys, exp, n_plans=2, seed=5)
        assert max(r["d_tc"] for r in rows) < 1e-12 and max(r["d_dsn"] for r in rows) == 0.0
        assert all(r["same_doses"] and r["same_forced"] for r in rows)


def test_replica_matches_env_on_closed_loop_rules():
    exp, keys = _keys("high", 4)
    env = DosingEnv(exp.env, exp.reward)
    pol = make_policy({"kind": "titrate", "start": 100, "down": 20, "up": 10})
    for key in keys:
        out, _ = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
        r = F.simulate_rule(F.fast_patient(key.draw, key.anc_set), F.RULE_TITRATE, (100, 20, 10, 25.0, 1.0),
                            key.noise(exp.noise.master_seed))
        assert abs(r["tumour_control"] - out["tumour_control"]) < 1e-12 and r["dsn_days"] == out["dsn_days"]
        assert abs(r["cum_dose"] - out["cum_dose"]) < 1e-9


def test_tumour_control_closed_form_and_monotone():
    exp, keys = _keys("clean", 2)
    rng = np.random.default_rng(0)
    for key in keys:
        fp = F.fast_patient(key.draw, key.anc_set)
        req = rng.uniform(20, 90, F.MAX_VISITS)
        r = F.simulate_plan(fp, req)
        assert abs(envaudit.closed_form_tc(fp, r.doses, r.days) - r.tc) < 1e-12
        bumped = envaudit.closed_form_tc(fp, r.doses + np.eye(len(r.doses))[2] * 5.0, r.days)
        assert bumped > r.tc  # more dose at fixed timing -> more tumour control


def test_boundary_action_is_largest_feasible_grid_point():
    grid = boundary.GRID_ACT

    def dhat(o, a):  # infeasible above 60.25 mg/m2 for row 0 (between grid points), everything infeasible for row 1
        dose = 50.0 * (a.squeeze(-1) + 1.0)
        return torch.where(o[:, 0] > 0, (dose > 60.25).float() * 5.0, 5.0 + dose * 0.0) + 0.0

    o = torch.tensor([[1.0], [-1.0]])
    a, ok, _ = boundary.boundary_actions(o, dhat, 1.0, grid)
    assert bool(ok[0]) and abs(50.0 * (float(a[0]) + 1.0) - 60.0) < 1e-4
    assert not bool(ok[1])


def test_hierarchical_full_allocation_equals_greedy():
    exp, keys = _keys("clean", 1)
    fp = F.fast_patient(keys[0].draw, keys[0].anc_set)
    g = oracle.greedy(fp, 10.0)
    h = oracle.hierarchical_plan(fp, 10.0, np.ones(10))
    assert abs(F.simulate_plan(fp, g).tc - F.simulate_plan(fp, h).tc) < 1e-12


def test_planner_uses_only_measured_inputs():
    src = inspect.getsource(planner.run_episode)
    for forbidden in ("anc_true", "sim.anc", "_s.anc", "sld_true", "individualize", "env.sim"):
        assert forbidden not in src
    assert "fast_patient(key.draw" in src and 'variant == "privileged"' in src  # privileged only in that variant
