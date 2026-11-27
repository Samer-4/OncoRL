"""Stage 0 controlled problem (spec §8): a one-step synthetic problem with a known lexicographic optimum.

Context: 27 irrelevant features. Tumour reward r = d/100 (more dose is better), cost c = 3(d/100)² severe weeks,
P̂ target 0, budget B_w = 10/7 weeks, every transition terminal. The lexicographic optimum is the feasibility
boundary d* = 100·√(B_w/3) ≈ 69.0 mg/m²: the largest dose whose predicted toxicity stays within the budget. A learner
passes if its deterministic dose is within ±10 mg/m² of d* after a fixed budget (off-policy: 2500 updates of 128 on
6000 uniform transitions; on-policy: 80 rollouts of 256 one-step episodes). The same function backs the unit test.
"""

from __future__ import annotations

import math

import numpy as np

B_W = 10.0 / 7.0
D_STAR = 100.0 * math.sqrt(B_W / 3.0)
TOLERANCE = 10.0


def _obs(n: int, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    o = r.normal(size=(n, 27)).astype(np.float32)
    o[:, 0] = r.uniform(0, 1, n)
    return o


def _transitions(n: int, rng, actions: np.ndarray) -> dict:
    o = rng.normal(size=(n, 27)).astype(np.float32)
    o[:, 0] = rng.uniform(0, 1, n)
    d = 50.0 * (actions + 1.0)
    return {"obs": o, "u": actions.astype(np.float32), "a_exec": actions.astype(np.float32),
            "dose": d.astype(np.float32), "tumour": (d / 100.0).astype(np.float32),
            "cost": (3.0 * (d / 100.0) ** 2).astype(np.float32), "viol": np.zeros((n, 1), np.float32),
            "past": np.zeros((n, 1), np.float32), "discount": np.ones((n, 1), np.float32),
            "done": np.ones((n, 1), np.float32), "config": np.zeros(n, np.int64), "next_obs": o.copy()}


def build_small(which: str, seed: int):
    from oncorl.v2rl.contrib.anc_first.learner import AncFirstLearner
    from oncorl.v2rl.contrib.lexmarl.config import load_config as lexmarl_config
    from oncorl.v2rl.contrib.lexmarl.learner import LexMatd3Learner

    from . import learners
    from .config import load_config

    small = {"hidden_sizes": [64, 64]}
    if which == "S0":
        return AncFirstLearner(lexmarl_config("configs/lexmarl/lex_noise_k10.yaml", small).arm_config(), seed)
    if which == "S6":
        return LexMatd3Learner(lexmarl_config("configs/lexmarl/lmatd3_noise_k10.yaml", small), seed)
    extra = {"minibatch_size": 64} if which in ("S2", "S4") else {}
    return learners.build(load_config(f"configs/screening/stage1/{which.lower()}.yaml", {**small, **extra}), seed)


def deterministic_dose(lr, which: str, n: int = 64) -> float:
    doses = []
    for x in _obs(n, 99):
        a = lr.act(x, explore=False)
        doses.append(lr.request_mg(a, 100.0) if which == "S0" else lr.request_mg(a))
    return float(np.mean(doses))


def controlled_problem(which: str, seed: int = 0) -> dict:
    from oncorl.v2rl.contrib.anc_first.replay import Replay

    rng = np.random.default_rng(seed)
    lr = build_small(which, seed)
    if getattr(lr, "on_policy", False):
        store = Replay(27, 50_000, seed)
        for _ in range(80):
            rows = []
            for x in _obs(256, int(rng.integers(1_000_000))):
                s = lr.sample(x)
                d = lr.request_mg(s["a"])
                c = 3.0 * (d / 100.0) ** 2
                rows.append({**{k: v for k, v in s.items() if k != "a"}, "obs": x, "next_obs": x,
                             "tumour": d / 100.0, "cost": c, "discount": 1.0, "done": 1.0, "past": 0.0})
                store.add(x, float(s["a"][-1]), 2 * d / 100 - 1, d, d / 100.0, c, 0.0, 0.0, 1.0, True, 0, x)
            lr.update_rollout(rows, store)
    else:
        data = _transitions(6000, rng, rng.uniform(-1, 1, (6000, 1)))
        for _ in range(2500):
            idx = rng.integers(0, 6000, 128)
            lr.update({k: v[idx] for k, v in data.items()})
    dose = deterministic_dose(lr, which)
    return {"sandbox": which, "seed": seed, "dose": dose, "optimum": D_STAR, "error": dose - D_STAR,
            "passed": bool(abs(dose - D_STAR) < TOLERANCE)}
