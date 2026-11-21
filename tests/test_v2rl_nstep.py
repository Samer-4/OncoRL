"""n-step critic targets (agent.n_step): buffer aggregation against hand-computed trajectories, terminal and
truncated episode ends, variable elapsed-time discounts, the learner's actual target, resume, and n = 1 identity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from oncorl.v2rl.buffer import ComponentReplay, NStepReplay, make_replay
from oncorl.v2rl.config import AgentSpec, experiment_from_dict
from oncorl.v2rl.env import JOINT_DIM
from oncorl.v2rl.learners import build_learner, load_learner
from oncorl.v2rl.train import train

D = JOINT_DIM


def _episode(rng, length: int, config: int, discounts=None):
    """Synthetic episode: obs_t has a recognisable first coordinate t; obs_{t+1} = next_obs_t."""
    obs = [np.r_[float(t), rng.normal(size=D - 1)].astype(np.float32) for t in range(length + 1)]
    steps = []
    for t in range(length):
        d = 1.0 if discounts is None else discounts[t]
        steps.append(dict(obs=obs[t], actions=rng.uniform(-1, 1, 2).astype(np.float32), tumour=float(rng.normal(0, .1)),
                          cost=float(rng.uniform(0, 1)), discount=float(d), done=(t == length - 1), config=config,
                          next_obs=obs[t + 1]))
    return steps


def _manual(steps, t, n):
    """Hand calculation of the n-step quantities for transition t of one episode."""
    m = min(n, len(steps) - t)
    T = C = 0.0
    disc = 1.0
    for k in range(m):
        T += disc * steps[t + k]["tumour"]
        C += disc * steps[t + k]["cost"]
        disc *= steps[t + k]["discount"]
    return T, C, disc, steps[t + m - 1]["done"], steps[t + m - 1]["next_obs"]


def _fill(buf, steps):
    for s in steps:
        buf.add(s["obs"], s["actions"], s["tumour"], s["cost"], s["discount"], s["done"], s["config"], s["next_obs"])


# --------------------------------------------------------------------------- aggregation
def test_n1_is_the_original_buffer():
    assert type(make_replay(D, 1, 100, 0, 1)) is ComponentReplay
    assert isinstance(make_replay(D, 1, 100, 0, 3), NStepReplay)
    with pytest.raises(ValueError):
        NStepReplay(D, 1, 100, 0, 1)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_nstep_rows_match_hand_calculation_with_variable_discounts(n):
    rng = np.random.default_rng(0)
    steps = _episode(rng, 8, config=2, discounts=[1.0, 0.9, 1.0, 0.8, 0.95, 1.0, 0.7, 0.85])
    buf = NStepReplay(D, 2, 100, 0, n)
    _fill(buf, steps)
    assert len(buf) == len(steps) and not buf.pending
    for t in range(len(steps)):
        T, C, disc, done, nxt = _manual(steps, t, n)
        assert buf.inner.obs[t][0] == t and np.array_equal(buf.inner.actions[t], steps[t]["actions"])
        assert buf.inner.tumour[t, 0] == pytest.approx(T, rel=1e-6, abs=1e-7)
        assert buf.inner.cost[t, 0] == pytest.approx(C, rel=1e-6, abs=1e-7)
        assert buf.inner.discount[t, 0] == pytest.approx(disc, rel=1e-6)
        assert bool(buf.inner.done[t, 0]) == done
        assert np.array_equal(buf.inner.next_obs[t], nxt)
        assert buf.inner.config[t] == 2
    # the last n transitions reach the terminal (no bootstrap); earlier ones bootstrap from o_{t+n}
    assert buf.inner.done[: len(steps), 0].tolist() == [0.0] * (len(steps) - n) + [1.0] * n
    assert all(buf.inner.next_obs[t][0] == t + n for t in range(len(steps) - n))


def test_windows_never_span_episodes_and_raw_rows_align():
    rng = np.random.default_rng(1)
    e1, e2 = _episode(rng, 8, config=0), _episode(rng, 10, config=3)
    buf = NStepReplay(D, 2, 100, 0, 3)
    _fill(buf, e1)
    _fill(buf, e2)
    assert len(buf) == len(buf.raw) == 18
    for j, s in enumerate(e1 + e2):  # row j of the n-step buffer starts at raw row j
        assert np.array_equal(buf.inner.obs[j], s["obs"]) and np.array_equal(buf.raw.obs[j], s["obs"])
        assert buf.raw.tumour[j, 0] == pytest.approx(s["tumour"])
    T, C, disc, done, nxt = _manual(e2, 0, 3)
    assert buf.inner.tumour[8, 0] == pytest.approx(T, rel=1e-6) and buf.inner.config[8] == 3
    assert not buf.inner.done[8, 0] and np.array_equal(buf.inner.next_obs[8], nxt)


def test_truncated_episode_end_bootstraps_from_last_state():
    rng = np.random.default_rng(2)
    steps = _episode(rng, 5, config=1, discounts=[1.0, 0.9, 0.9, 1.0, 0.8])
    steps[-1]["done"] = False  # pretend the episode was cut off by a time limit
    buf = NStepReplay(D, 2, 100, 0, 3)
    _fill(buf, steps)
    assert len(buf) == 3 and len(buf.pending) == 2
    buf.end_episode(truncated=True)
    assert len(buf) == 5
    for t in (3, 4):
        T, C, disc, _, nxt = _manual(steps, t, 3)
        assert not buf.inner.done[t, 0]  # a truncation is not a terminal: the target still bootstraps
        assert buf.inner.discount[t, 0] == pytest.approx(disc, rel=1e-6)
        assert np.array_equal(buf.inner.next_obs[t], steps[-1]["next_obs"])


def test_checkpoint_refused_mid_episode_and_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    steps = _episode(rng, 8, config=0)
    buf = NStepReplay(D, 2, 100, 0, 3)
    _fill(buf, steps[:4])
    with pytest.raises(RuntimeError):
        buf.save(tmp_path / "b.npz")
    _fill(buf, steps[4:])
    buf.save(tmp_path / "b.npz")
    assert (tmp_path / "b_raw.npz").exists()
    b2 = NStepReplay(D, 2, 100, 0, 3)
    b2.load(tmp_path / "b.npz")
    assert len(b2) == len(buf) and np.array_equal(b2.inner.tumour, buf.inner.tumour)
    assert len(b2.raw) == len(buf.raw)


# --------------------------------------------------------------------------- the learner's actual target
class _ConstValue(torch.nn.Module):
    """Stand-in target critic: V(x) = 0.5 * first observation coordinate (known by construction)."""

    def forward(self, x):
        return 0.5 * x[:, :1]


@pytest.mark.parametrize("agent", [dict(type="td3"),
                                   dict(type="matd3_seq", combiner="sequential", critic_input="executed")])
def test_learner_target_equals_hand_computed_nstep_return(monkeypatch, agent):
    import oncorl.v2rl.learners as L

    rng = np.random.default_rng(4)
    lr = build_learner(AgentSpec(hidden_sizes=(8, 8), policy_noise=0.0, n_step=3, **agent), seed=0)
    lr.critic1_t, lr.critic2_t = _ConstValue(), _ConstValue()
    steps = _episode(rng, 8, config=1, discounts=[1.0, 0.9, 1.0, 1.0, 0.8, 1.0, 1.0, 0.9])
    for s in steps:
        s["actions"] = s["actions"][: lr.n_actions]
    buf = NStepReplay(D, lr.n_actions, 100, 0, 3)
    _fill(buf, steps)
    batch = {k: getattr(buf.inner, k)[: len(buf)] for k in ("obs", "actions", "tumour", "cost", "discount", "done",
                                                            "config", "next_obs")}
    lam = np.array([0.0, 0.3, 0.0, 0.0])
    seen = []
    real = L.F.mse_loss
    monkeypatch.setattr(L.F, "mse_loss", lambda q, y: (seen.append(y.detach().clone()), real(q, y))[1])
    lr.update(batch, lam)
    y = seen[0][:, 0].numpy()
    for t in range(len(steps)):
        T, C, disc, done, nxt = _manual(steps, t, 3)
        expected = (T - 0.3 * C) + disc * (0.0 if done else 0.5 * float(nxt[0]))
        assert y[t] == pytest.approx(expected, rel=1e-5, abs=1e-6), t


# --------------------------------------------------------------------------- configuration and training
def test_config_validation_and_run_name():
    import importlib.util
    from pathlib import Path

    with pytest.raises(ValueError):
        AgentSpec(n_step=0)
    with pytest.raises(ValueError):
        AgentSpec(n_step=2.5)
    assert AgentSpec(n_step=3).n_step == 3
    spec = importlib.util.spec_from_file_location("t", Path(__file__).resolve().parents[1] / "scripts" /
                                                  "v2rl_train.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    exp = experiment_from_dict({"name": "x", "output_dir": "o", "agent": {"type": "td3", "n_step": 3}})
    assert t.run_name(exp) == "td3-n3_clean_k10"
    exp = experiment_from_dict({"name": "x", "output_dir": "o", "agent": {"type": "td3"}})
    assert t.run_name(exp) == "td3_clean_k10"


def _tiny(agent: dict, out: str):
    return experiment_from_dict({
        "name": "tiny", "output_dir": out, "env": {"anc_sets": ["hansson_2010", "friberg_2002"]},
        "noise": {"level": "medium"}, "reward": {"dual_every_episodes": 2},
        "agent": {"hidden_sizes": [16, 16], "batch_size": 8, "buffer_size": 500, **agent},
        "train": {"episodes": 6, "warmup_episodes": 2, "updates_per_step": 1, "eval_every_episodes": 3,
                  "checkpoint_every_episodes": 3, "selection_patients": 1}})


@pytest.mark.slow
@pytest.mark.parametrize("agent", [{"type": "td3", "n_step": 3},
                                   {"type": "matd3_seq", "combiner": "sequential", "critic_input": "executed",
                                    "n_step": 3}])
def test_nstep_training_smoke_and_resume_is_bit_identical(tmp_path, agent):
    exp = _tiny(agent, str(tmp_path))
    train(exp, seed=4, run_dir=tmp_path / "full", log=lambda *_: None)
    train(exp, seed=4, run_dir=tmp_path / "split", log=lambda *_: None, stop_after_episodes=3)
    train(exp, seed=4, run_dir=tmp_path / "split", resume=True, log=lambda *_: None)
    a, b = load_learner(tmp_path / "full" / "last.pt"), load_learner(tmp_path / "split" / "last.pt")
    assert a.spec.n_step == 3
    for pa, pb in zip(a.critic1.parameters(), b.critic1.parameters()):
        assert torch.equal(pa, pb)
    ea, eb = pd.read_csv(tmp_path / "full" / "episodes.csv"), pd.read_csv(tmp_path / "split" / "episodes.csv")
    cols = [c for c in ea.columns if c != "elapsed_s"]
    pd.testing.assert_frame_equal(ea[cols], eb[cols])
    z, zr = np.load(tmp_path / "full" / "last_buffer.npz"), np.load(tmp_path / "full" / "last_buffer_raw.npz")
    assert int(z["size"]) == int(zr["size"])  # one n-step row per raw transition
    assert np.array_equal(z["obs"][: int(z["size"])], zr["obs"][: int(zr["size"])])
