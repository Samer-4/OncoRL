"""OncoRL v2: no NaN observation can silently reach a learning agent."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    ENCODED_OBSERVATION_SIZE,
    SIGNAL_KEYS,
    CycleConfig,
    SimulatorConfig,
    TreatmentCycleInterface,
    encode_observation,
)


@pytest.mark.parametrize("key", sorted(ANC_PARAMETER_SETS))
def test_encoded_observation_is_finite_at_every_visit_and_flags_unavailable(key):
    cfg = SimulatorConfig(anc_set=key, circ0=5.0 if key == "ozawa_2007" else None, scan_noise=True, seed=0)
    it = TreatmentCycleInterface(cfg, CycleConfig(horizon_days=168.0))
    signals, _ = it.reset(seed=0)
    seen_nan = set()
    done = False
    actions = [0, it.hold_action, 1, 2, 0, 0, 0, 0, 0, 0]
    k = 0
    while True:
        obs = encode_observation(signals)
        assert obs.shape == (ENCODED_OBSERVATION_SIZE,) and np.isfinite(obs).all()
        np.testing.assert_array_equal(obs, it.encoded_observation())
        flags = obs[len(SIGNAL_KEYS):]
        for i, name in enumerate(SIGNAL_KEYS):
            is_nan = math.isnan(signals[name])
            assert flags[i] == (0.0 if is_nan else 1.0)
            if is_nan:
                seen_nan.add(name)
                assert obs[i] == 0.0
        if done:
            break
        signals, _, done = it.step(actions[k % len(actions)])
        k += 1
    # every NaN-capable signal was exercised, and I/N stayed unavailable to the end
    assert {"I", "N", "R", "dT_dt", "days_since_dose"} <= seen_nan
    assert flags[SIGNAL_KEYS.index("I")] == 0.0 and flags[SIGNAL_KEYS.index("N")] == 0.0


def test_encoder_rejects_infinite_values_unknown_keys_and_bad_fill():
    it = TreatmentCycleInterface()
    signals, _ = it.reset()
    bad = dict(signals, ANC=float("inf"))
    with pytest.raises(ValueError):
        encode_observation(bad)
    with pytest.raises(KeyError):
        encode_observation({**signals, "extra": 1.0})
    with pytest.raises(KeyError):
        encode_observation({k: v for k, v in signals.items() if k != "T"})
    with pytest.raises(ValueError):
        encode_observation(signals, fill_value=float("nan"))


def test_original_rl_stack_is_not_wired_to_the_v2_simulator():
    # The original AhnChemoEnv RL stack (agents, training, policies, experiment, envs, evaluation) must never import
    # oncorl.pmx. Since the v2 RL phase, only the separate oncorl.v2rl package may consume the v2 simulator.
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "oncorl"
    offenders = [
        str(p.relative_to(root)) for p in root.rglob("*.py")
        if not {"pmx", "v2rl"} & set(p.parts) and "pmx" in p.read_text()
    ]
    assert offenders == []
