"""Critic probes and action-direction metrics (src/oncorl/v2rl/diagnostics/critic_probe.py) against the scripts.

At max_dose = 100 (every historical run) the canonical functions must equal ``v2rl_coordinated.critic_values`` and
``v2rl_audit._both_q`` bit for bit, for every learner type, on real observations. Other dose ranges are NEW behaviour
(the scripts hard-coded dose / 50 - 1) and are tested separately. The direction metrics must reproduce the saved
deviation and intervention summaries from their saved rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl.config import AgentSpec, load_experiment
from oncorl.v2rl.data import validation_keys
from oncorl.v2rl.diagnostics import critic_probe as CP
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.policies import make_policy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_audit as AU  # noqa: E402
import v2rl_coordinated as CO  # noqa: E402

EXP = load_experiment(ROOT / "configs" / "v2rl" / "pilot.yaml")
SMALL = {"hidden_sizes": (16, 16)}
SPECS = {
    "td3": dict(type="td3"),
    "matd3_raw": dict(type="matd3", combiner="hard_min", critic_input="raw_and_min"),
    "matd3_executed": dict(type="matd3", combiner="hard_min", critic_input="executed"),
    "matd3_seq": dict(type="matd3_seq", combiner="sequential", critic_input="executed"),
    "matd3_seq_bounded": dict(type="matd3_seq_bounded", combiner="sequential_bounded", critic_input="executed"),
    "td3_struct": dict(type="td3_struct"),
    "matd3_seq_struct": dict(type="matd3_seq_struct", combiner="sequential", critic_input="executed"),
    "td3_history": dict(type="td3", observation="history_v1"),
}
DOSES = (None, 5.0, 23.4210789, 37.3, 64.0, 99.5, 100.0)


def _observations(layout: str, n_patients: int = 2) -> list[np.ndarray]:
    out = []
    for key in validation_keys(EXP, 30, n_patients, "medium", 0):
        env = DosingEnv(EXP.env, EXP.reward)
        env.reset(key.draw, key.anc_set, key.noise(EXP.noise.master_seed))
        pol, done = make_policy({"kind": "titrate", "start": 85.0, "down": 15.0, "up": 10.0}), False
        pol.reset()
        while not done:
            out.append(env.observation(layout))
            _, _, done, _ = env.step(*pol.act(env)[:2])
    return out


OBS = {"base": _observations("base"), "history_v1": _observations("history_v1")}


def _learner(name: str, seed: int = 3, max_dose: float = 100.0):
    lr = build_learner(AgentSpec(**{**SPECS[name], **SMALL}), seed=seed, max_dose=max_dose)
    if hasattr(lr, "stats_set"):  # structured critics: give the head a non-trivial standardisation
        obs = np.stack(OBS[lr.layout.name])
        for c in (lr.critic1, lr.critic2):
            c.head.mu.copy_(torch.as_tensor(obs.mean(0)))
            c.head.sd.copy_(torch.as_tensor(obs.std(0) + 1e-6))
    return lr


def _params(lr) -> list[bytes]:
    return [p.detach().numpy().tobytes() for m in (lr.critic1, lr.critic2, *lr.actors) for p in m.state_dict().values()]


# ------------------------------------------------------------------------------------------------ historical parity
@pytest.mark.parametrize("name", sorted(SPECS))
def test_critic_values_equal_the_scripts_at_max_dose_100(name):
    lr = _learner(name)
    before = _params(lr)
    for o in OBS[lr.layout.name]:
        for dose in DOSES:
            assert CP.critic_values(lr, o, dose) == CO.critic_values(lr, o, dose), (name, dose)
            assert CP.critic_pair(lr, o, dose) == AU._both_q(lr, o, dose), (name, dose)
    assert _params(lr) == before  # probing changes nothing


@pytest.mark.requires_artifacts("results/v2rl/pilot/td3_clean_k10/seed_0/best.pt",
                                "results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/best.pt",
                                "results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10/seed_0/best.pt",
                                "results/v2rl/structured_critic/online/td3s_clean_k10/seed_0/best.pt",
                                "results/v2rl/structured_critic/online/matd3_seqs-adj20_clean_k10/seed_0/best.pt",
                                "results/v2rl/pilot/matd3-hard_min_clean_k10/seed_0/best.pt")
def test_critic_values_equal_the_scripts_on_trained_research_checkpoints():
    for run in ("pilot/td3_clean_k10", "coordinated_k10/matd3_seq-adj20_clean_k10",
                "bounded_k10/matd3_seqb-adj20_clean_k10", "structured_critic/online/td3s_clean_k10",
                "structured_critic/online/matd3_seqs-adj20_clean_k10", "pilot/matd3-hard_min_clean_k10"):
        lr = load_learner(ROOT / "results" / "v2rl" / run / "seed_0" / "best.pt")
        assert lr.max_dose == 100.0
        for o in OBS[lr.layout.name][:6]:
            for dose in DOSES:
                assert CP.critic_values(lr, o, dose) == CO.critic_values(lr, o, dose), (run, dose)
                assert CP.critic_pair(lr, o, dose) == AU._both_q(lr, o, dose), (run, dose)


def test_dose_scaling_is_the_historical_constant_at_max_dose_100():
    for d in np.r_[np.linspace(0.0, 100.0, 1001), [23.4210789, 99.99999]]:
        assert CP.dose_to_action(float(d), 100.0) == float(d) / 50.0 - 1.0


def test_unsupported_learners_and_bad_inputs_are_refused():
    class Odd:
        n_actions, max_dose = 3, 100.0
        spec = AgentSpec(type="td3")

        def actions(self, o):
            return torch.zeros((1, 3))
    for fn in (CP.critic_values, CO.critic_values):
        with pytest.raises(ValueError, match="unsupported learner"):
            fn(Odd(), OBS["base"][0], 50.0)
    lr = _learner("td3")
    with pytest.raises(RuntimeError):
        CP.critic_values(lr, OBS["base"][0][:-1], 50.0)  # wrong observation length


# ------------------------------------------------------------------------------------------------ new behaviour
@pytest.mark.parametrize("max_dose", [60.0, 150.0, 200.0])
def test_nondefault_dose_ranges_new_behaviour(max_dose):
    """NEW behaviour (no historical reproduction exists): the requested dose maps to the action the learner itself
    converts back to that dose. The scripts' fixed /50 would not, for any max_dose other than 100."""
    for d in (5.0, 0.4 * max_dose, max_dose):
        a = CP.dose_to_action(d, max_dose)
        assert -1.0 <= a <= 1.0
        assert float(_learner("td3", max_dose=max_dose).to_dose(np.array([a]))[0]) == pytest.approx(d, abs=1e-12)
    for name in ("td3", "matd3_seq", "matd3_seq_bounded", "matd3_executed"):
        lr = _learner(name, max_dose=max_dose)
        o, d = OBS["base"][3], 0.4 * max_dose
        x = CP.critic_input(lr, o, d)
        assert float(x[0, -1]) == pytest.approx(CP.dose_to_action(d, max_dose), abs=1e-7)
        with torch.no_grad():
            expected = float(lr.critic1(x))
        assert CP.critic_values(lr, o, d)[0] == expected
        assert CP.critic_values(lr, o, None) == CO.critic_values(lr, o, None)  # own action: no scaling involved
        assert CP.critic_values(lr, o, d) != CO.critic_values(lr, o, d)  # the historical /50 mis-scales here


# ------------------------------------------------------------------------------------------------ direction metrics
@pytest.mark.parametrize("run", ["deviations", "deviations_b1"])
def test_direction_metrics_reproduce_the_saved_deviation_summary(run):
    d = ROOT / "results" / "v2rl" / "bounded_k10" / "audit" / run
    rows = pd.read_csv(d / "deviation_rows.csv", low_memory=False)
    saved = pd.read_csv(d / "deviation_summary.csv")
    v = CP.direction_rows(rows)
    assert len(v) == int(saved.n.sum())
    new = CP.deviation_summary(v)
    assert list(new.columns) == list(saved.columns)
    assert new[["arm", "deviation", "n"]].astype(str).equals(saved[["arm", "deviation", "n"]].astype(str))
    for c in saved.columns[3:]:  # saved with 5 significant digits, recomputed from rows saved with 6
        np.testing.assert_allclose(new[c].to_numpy(float), saved[c].to_numpy(float), rtol=2e-4, atol=1e-6, err_msg=c)
    assert v.rank_correct_material.isna().sum() == (~v.material).sum()
    assert (v.abs_err >= 0).all()


def test_direction_metrics_reproduce_the_saved_intervention_summary():
    d = ROOT / "results" / "v2rl" / "coordinated_k10" / "intervention"
    rows = pd.read_csv(d / "intervention_rows.csv", low_memory=False)
    saved = pd.read_csv(d / "intervention_summary.csv")
    el = rows[rows.eligible]
    np.testing.assert_allclose(CP.objective_change(el.d_tc, el.d_dsn, el.lam_ckpt), el.d_G, rtol=1e-5, atol=2e-6)
    s = saved[saved.subset_kind == "all"]
    assert len(s) > 0
    for _, r in s.iterrows():
        g = el[(el.arm == r.arm) & (el.timepoint == r.timepoint)]
        assert len(g) == r.n
        assert CP.sign_agreement_pct(g.dQ1, g.d_G) == pytest.approx(r.pct_critic_sign_matches_realised, rel=1e-4)


def test_direction_metrics_reproduce_the_saved_nstep_intervention_rows():
    """The n-step study's three-dose (down < own < up) intervention uses the same objective and sign definitions."""
    rows = pd.read_csv(ROOT / "results/v2rl/nstep_k10/intervention/intervention_rows.csv", low_memory=False)
    el = rows[rows.eligible]
    for tag in ("up", "down"):
        v = el[el[f"{tag}_valid"] == True]  # noqa: E712
        np.testing.assert_allclose(CP.objective_change(v[f"{tag}_d_tc"], v[f"{tag}_d_dsn"], v.lam_ckpt),
                                   v[f"{tag}_d_G"], rtol=1e-5, atol=2e-6)
        assert len(v) > 1000
    up, down = el[el.up_valid == True], el[el.down_valid == True]  # noqa: E712
    assert CP.direction_correct(up.up_dQ1, up.up_d_G).equals(up.rank_up_vs_own_correct)
    assert CP.direction_correct(-down.down_dQ1, -down.down_d_G).equals(down.rank_own_vs_down_correct)


def test_direction_definitions_on_edge_cases():
    dq, dg = np.array([0.1, -0.1, 0.0, 0.2, -0.3]), np.array([0.2, 0.1, 0.0, -1e-9, -0.001])
    assert CP.direction_correct(dq, dg).tolist() == [True, False, True, False, True]
    assert CP.is_material(np.array([0.005, -0.005, 0.0049999, -1.0])).tolist() == [True, True, False, True]
    assert CP.objective_change(0.1, 7.0, 0.5) == pytest.approx(0.1 - 0.5)
    rows = pd.DataFrame({"valid": [True, False, np.nan], "dQ1": [0.1, 0.2, 0.3], "d_G": [0.001, 0.2, 0.3]})
    v = CP.direction_rows(rows)
    assert len(v) == 1 and np.isnan(v.rank_correct_material.iloc[0]) and bool(v.rank_correct.iloc[0])
    assert CP.sign_agreement_pct(dq, dg) == 60.0
