"""Counterfactual dose comparisons (src/oncorl/v2rl/diagnostics/counterfactual_eval.py) against the validated script.

The canonical tasks are compared with ``scripts/v2rl_offline_critic.gen_task`` (unchanged) on smoke-trained learners
(tests/data/diagnostics_smoke.py, temporary directories), and reproduce rows of the cached research datasets:
fixed-100 reference outcomes of cohorts 4-9 (no artifacts needed) and, when the checkpoint is present, the
counterfactual rows of a cohort-4 patient.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import cohorts as C
from oncorl.v2rl import counterfactual as frozen
from oncorl.v2rl.config import experiment_from_dict, load_experiment
from oncorl.v2rl.diagnostics import counterfactual_eval as CF
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.learners import load_learner
from oncorl.v2rl.policies import AgentPolicy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2rl_offline_critic as oc  # noqa: E402

_spec = importlib.util.spec_from_file_location("diagnostics_smoke_cf", ROOT / "tests" / "data" / "diagnostics_smoke.py")
SMOKE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SMOKE)

EXP = load_experiment(ROOT / oc.CFG)
DRAWS4 = C.draw_validated(4, "offline_critic", 8).by_index
A1_RUN = "results/v2rl/pilot/td3_clean_k10/seed_0"


def _same(a, b) -> bool:
    """Exact equality of records: same keys in the same order, same values and types (NaN equals NaN)."""
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b and type(a) is type(b)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke_cf")
    return {k: SMOKE.smoke_run(out, k) for k in ("td3", "matd3_seq", "td3_struct")}


@pytest.fixture
def script_worker(monkeypatch):
    """The script's worker state, set directly (no pool, no deadline); restored afterwards."""
    def setup(learners: dict):
        monkeypatch.setattr(oc, "_W", {"deadline": float("inf"), "exp": EXP, "draws": DRAWS4, "lr": dict(learners)})
    return setup


# ------------------------------------------------------------------------------------------------ doses
def test_candidate_doses_equal_the_script_and_the_frozen_doses():
    grid = np.r_[np.round(np.arange(0.0, 100.01, 0.1), 10), [4.6, 5.4, 9.75, 95.3, 99.7, 99.51, 23.4210789]]
    for d0 in grid:
        d0 = float(d0)
        new = CF.candidate_doses(d0)
        assert new == oc.candidate_doses(d0), d0
        assert [x for _, x in new] == [x for _, x in frozen.candidate_doses(d0)]
        assert all(type(x) is float for _, x in new)


# ------------------------------------------------------------------------------------------------ continuation
def _mid_episode(lr, pidx=2, steps=2):
    env = DosingEnv(EXP.env, EXP.reward)
    key = CF._key(DRAWS4[pidx], pidx)
    env.reset(key.draw, key.anc_set, key.noise(EXP.noise.master_seed))
    pol = AgentPolicy(lr, "x")
    for _ in range(steps):
        env.step(*pol.act(env)[:2])
    return env, pol


@pytest.mark.parametrize("kind", ["td3", "matd3_seq"])
def test_continuation_equals_the_script_and_its_parts_equal_the_frozen_function(runs, kind):
    lr = load_learner(runs[kind] / "best.pt")
    lam = float(lr.checkpoint_extra["lam_mean"])
    env, pol = _mid_episode(lr)
    for dose in (None, 5.0, 35.0, 100.0):
        new = CF.continue_from(copy.deepcopy(env), pol, lam, dose)
        assert _same(new, oc.continue_from(copy.deepcopy(env), pol, lam, dose))
        part = frozen.continue_from(copy.deepcopy(env), pol, dose)
        assert all(new[k] == part[k] for k in ("G_tumour", "G_cost", "n_steps", "first_dose", "first_held"))
        assert abs((part["G_tumour"] - lam * part["G_cost"]) - new["G"]) < 1e-12  # equal to rounding only


def test_decision_states_and_reward_to_go():
    steps = [{"dose": d, "held": d == 0.0, "r": r, "disc": 0.9} for d, r in
             [(80.0, 0.1), (0.0, 0.0), (70.0, 0.2), (60.0, -0.1), (60.0, 0.05), (55.0, 0.0), (50.0, 0.3)]]
    admin, states = CF.decision_states(steps, 7)
    assert admin == [0, 2, 3, 4, 5, 6] and states[0] == ("course2", 2) and states[1][0] == "later"
    assert states[1][1] in admin[2:] and CF.decision_states(steps, 7) == (admin, states)  # reproducible
    picks = {CF.decision_states(steps, p)[1][1][1] for p in range(40)}
    assert len(picks) > 1  # the later state depends on the simulation id
    assert CF.decision_states(steps[:1], 0) == ([0], [])
    rtg = CF.reward_to_go(steps)
    assert rtg[-1] == 0.3 and rtg[0] == pytest.approx(0.1 + 0.9 * rtg[1])


# ------------------------------------------------------------------------------------------------ task parity
@pytest.mark.parametrize("kind,pidxs", [("td3", (1, 4)), ("matd3_seq", (6,)), ("td3_struct", (3,))])
def test_policy_task_equals_the_script_on_smoke_learners(runs, script_worker, kind, pidxs):
    run = str(runs[kind])
    lr = load_learner(runs[kind] / "best.pt")
    script_worker({run: lr})
    n_rows = 0
    for pidx in pidxs:
        new = CF.policy_task(EXP, DRAWS4[pidx], pidx, lr, kind, run)
        old = oc.gen_task(("policy", kind, run, pidx))
        assert old["status"] == "ok", old.get("error")
        assert _same(new["rows"], old["rows"]), (kind, pidx)
        assert (new["n_admin"], new["n_visits"]) == (old["n_admin"], old["n_visits"])
        own = [r for r in new["rows"] if r["tag"] == "own"]
        # the snapshot continuation reproduces the base trajectory (forward vs backward sums: equal to rounding)
        assert own and all(r["restore_err"] < 1e-9 for r in own)
        n_rows += len(new["rows"])
    assert n_rows > 0


def test_reference_task_equals_the_script(script_worker):
    script_worker({})
    for pidx in (0, 5):
        new = CF.reference_task(EXP, DRAWS4[pidx], pidx)
        old = oc.gen_task(("fixed100", None, None, pidx))
        assert {k: old[k] for k in ("dsn_fixed100", "tc_fixed100", "patient_id", "anc_set", "n_steps")} == new


def test_policy_task_is_reproducible_across_fresh_learners(runs):
    run = str(runs["td3"])
    a = CF.policy_task(EXP, DRAWS4[2], 2, load_learner(runs["td3"] / "best.pt"), "td3", run)
    b = CF.policy_task(EXP, DRAWS4[2], 2, load_learner(runs["td3"] / "best.pt"), "td3", run)
    assert _same(a, b)


# ------------------------------------------------------------------------------------------------ refusals
def test_other_dose_ranges_and_incomplete_checkpoints_are_refused(runs):
    lr = load_learner(runs["td3"] / "best.pt")
    d = EXP.to_dict()
    d["env"]["max_dose"] = 120.0
    with pytest.raises(CF.CounterfactualError, match="5.0-100.0"):
        CF.policy_task(experiment_from_dict(d), DRAWS4[0], 0, lr, "td3", str(runs["td3"]))
    lr.checkpoint_extra = {k: v for k, v in lr.checkpoint_extra.items() if k != "lam_mean"}
    with pytest.raises(KeyError):  # as the script: a checkpoint without its multiplier is not usable
        CF.policy_task(EXP, DRAWS4[0], 0, lr, "td3", str(runs["td3"]))


# ------------------------------------------------------------------------------------------------ cached datasets
DATASETS = {4: "results/v2rl/offline_critic/dataset_rows.csv.gz",
            5: "results/v2rl/offline_critic_diff/dataset_rows.csv.gz",
            6: "results/v2rl/critic_fix/offline/confirmation_rows.csv.gz",
            7: "results/v2rl/structured_critic/new_cohort_rows.csv.gz",
            8: "results/v2rl/structured_critic/new_cohort_rows.csv.gz",
            9: "results/v2rl/structured_critic/online/posttrain/posttrain_rows.csv.gz"}


@pytest.mark.parametrize("index", sorted(DATASETS))
def test_reference_outcomes_reproduce_the_cached_datasets(index):
    """Cohort draws -> simulation: the fixed-100 outcomes saved with every cached dataset are reproduced."""
    name = C.LEDGER[index].name
    cols = ["patient_id", "anc_set", "dsn_fixed100", "tc_fixed100"]
    saved = pd.read_csv(ROOT / DATASETS[index], usecols=cols).drop_duplicates()
    saved = saved[saved.patient_id.str.startswith(name + "-")]
    assert saved.patient_id.is_unique and len(saved) > 0
    for _, r in saved.head(2).iterrows():
        i = int(r.patient_id.rsplit("-", 1)[1])
        (draw,) = C.draw_validated(index, name, 1, start=i).patients
        assert CF.anc_set_of(i) == r.anc_set  # simulation ids were offset by multiples of 4
        new = CF.reference_task(EXP, draw, i)
        assert new["patient_id"] == r.patient_id
        np.testing.assert_allclose([new["dsn_fixed100"], new["tc_fixed100"]], [r.dsn_fixed100, r.tc_fixed100],
                                   rtol=1e-8, atol=1e-9)


@pytest.mark.requires_artifacts(A1_RUN + "/best.pt")
def test_policy_rows_reproduce_the_cached_offline_critic_dataset():
    pidx = 1
    saved = pd.read_csv(ROOT / DATASETS[4])
    saved = saved[(saved.arm == "A1") & (saved.seed == 0) & (saved.pidx == pidx)].reset_index(drop=True)
    new = CF.policy_task(EXP, DRAWS4[pidx], pidx, load_learner(ROOT / A1_RUN / "best.pt"), "A1", A1_RUN)
    df = pd.DataFrame(new["rows"]).sort_values(["state_kind", "dose"]).reset_index(drop=True)
    assert len(df) == len(saved) > 0
    for c in ("arm", "run", "patient_id", "anc_set", "split", "inner", "state_kind", "tag"):
        assert df[c].tolist() == saved[c].tolist(), c
    for c in ("seed", "pidx", "visit", "course", "n_steps"):
        assert df[c].tolist() == saved[c].astype(int).tolist(), c
    assert df.first_held.tolist() == saved.first_held.astype(bool).tolist()
    num = [c for c in saved.columns if c not in df.columns or df[c].dtype.kind == "f"]
    num = [c for c in num if c in df.columns]
    np.testing.assert_allclose(df[num].to_numpy(float), saved[num].to_numpy(float), rtol=1e-8, atol=1e-9)
