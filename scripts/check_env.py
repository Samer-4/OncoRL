#!/usr/bin/env python
"""Phase 1 check: build the original upstream AhnChemoEnv, reset it, take valid actions and finish episodes.

Prints provenance (pinned commit, installed-file hash, package versions), the spaces and noise settings,
and for every requested env id runs complete episodes with a constant dose (0.5) and uniformly random
valid doses, checking every observation against the observation space. Also confirms that the upstream
env rejects an out-of-bounds action. Exits non-zero on any failure.

    python scripts/check_env.py                      # all continuous AhnChemoEnv variants
    python scripts/check_env.py --env-id AhnChemoEnv-continuous-setting3 --seed 7
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from oncorl.envs import CONTINUOUS_ENV_IDS, env_settings, full_state_from_info, make_env, provenance
from oncorl.policies import ConstantDosePolicy, RandomDosePolicy


def run_one(env, policy, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)
    assert env.observation_space.contains(obs), f"initial obs {obs} outside observation space"
    first_state = full_state_from_info(info)
    total, steps = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs)
        assert env.action_space.contains(action), f"invalid action {action}"
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs), f"obs {obs} outside observation space"
        assert np.isfinite(reward), "non-finite reward"
        total += reward
        steps += 1
    last_state = full_state_from_info(info)
    return {
        "policy": policy.name,
        "steps": steps,
        "days": steps * env.unwrapped.Simulator.time_interv,
        "return": round(total, 3),
        "terminated(death)": bool(terminated),
        "truncated(time limit)": bool(truncated),
        "initial_state[N,T,I,B]": np.round(first_state, 4).tolist(),
        "final_state[N,T,I,B]": np.round(last_state, 6).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-id", action="append", choices=CONTINUOUS_ENV_IDS, help="repeatable; default: all")
    parser.add_argument("--seed", type=int, default=0, help="patient seed passed to env.reset")
    args = parser.parse_args()
    env_ids = args.env_id or list(CONTINUOUS_ENV_IDS)

    prov = provenance()
    print("== Upstream simulator provenance ==")
    print(json.dumps(prov, indent=2))
    if not prov["upstream_source_check"]["match"]:
        print("ERROR: installed DTRGym/ahn_chemo_env.py does not match the pinned commit", file=sys.stderr)
        return 1

    failures = 0
    for env_id in env_ids:
        print(f"\n== {env_id} ==")
        try:
            env = make_env(env_id)
            print(json.dumps(env_settings(env), indent=2))
            for policy in (ConstantDosePolicy(env.action_space, 0.5), RandomDosePolicy(env.action_space, seed=0)):
                print(json.dumps(run_one(env, policy, args.seed)))
            env.reset(seed=args.seed)
            try:
                env.step(np.array([1.5], dtype=np.float32))
                print("ERROR: upstream env accepted an out-of-bounds action", file=sys.stderr)
                failures += 1
            except ValueError as exc:
                print(f"out-of-bounds action correctly rejected by upstream env: {exc}")
            env.close()
        except Exception as exc:  # noqa: BLE001  report and continue with the next env id
            failures += 1
            print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"\n{len(env_ids) - failures}/{len(env_ids)} environment variants passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
