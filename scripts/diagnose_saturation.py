#!/usr/bin/env python
"""Diagnose TD3 actor saturation on a few reference observations.

For each training seed, prints the actor's pre-tanh output, the tanh derivative (the factor that scales
every actor gradient), the critic slope dQ1/da at the actor's action, and Q1 on a grid of actions. A
pre-tanh magnitude around 10 means tanh' is about 1e-8, so the actor cannot move whatever the critic says.

    python scripts/diagnose_saturation.py --config configs/ahn_setting1.yaml --checkpoint last
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from oncorl.agents import TD3Agent
from oncorl.evaluation.rollout import run_episode
from oncorl.experiment import discover_td3_runs, experiment_test_seeds, load_experiment, make_experiment_env
from oncorl.policies import ConstantDosePolicy

STEPS = (0, 8, 40, 120, 300, 599)  # reference time indices on a constant-dose (0.5) trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="last", choices=["best", "last"])
    parser.add_argument("--output", help="also write the report to this file")
    args = parser.parse_args()
    cfg = load_experiment(args.config)
    env = make_experiment_env(cfg)
    ref = run_episode(env, ConstantDosePolicy(env.action_space, 0.5), experiment_test_seeds(cfg)[0])
    idx = [i for i in STEPS if i < len(ref.observations)]
    obs = torch.as_tensor(ref.observations[idx])
    grid = torch.linspace(-1, 1, 5)
    lines = [f"Reference observations: test patient {ref.episode_seed}, constant dose 0.5, steps {idx}",
             "Q1 grid columns: normalised action -1, -0.5, 0, 0.5, 1 (= dose 0, .25, .5, .75, 1)"]
    for seed, run_dir in discover_td3_runs(cfg).items():
        agent = TD3Agent.load(run_dir / "checkpoints" / f"{args.checkpoint}.pt")
        extra = agent.checkpoint_extra
        lines.append(f"\nseed {seed} ({args.checkpoint}.pt @ step {extra.get('step')}, "
                     f"validation return {extra.get('val_return_mean', float('nan')):.1f})")
        with torch.no_grad():
            pre = agent.actor.net(obs).squeeze(-1)
        for k, i in enumerate(idx):
            a = agent.actor(obs[k : k + 1]).detach().clone().requires_grad_(True)
            slope = torch.autograd.grad(agent.critic1(obs[k : k + 1], a).sum(), a)[0].item()
            with torch.no_grad():
                q = agent.critic1(obs[k : k + 1].repeat(len(grid), 1), grid[:, None]).squeeze(-1).numpy()
            p = pre[k].item()
            dose, dtanh = (np.tanh(p) + 1) / 2, 1 - np.tanh(p) ** 2
            lines.append(f"  step {i:>3}: dose={dose:.3f} pre-tanh={p:7.2f} tanh'={dtanh:.1e} "
                         f"dQ1/da={slope:7.3f} Q1={np.round(q.astype(np.float64), 1).tolist()}")
    text = "\n".join(lines)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n")


if __name__ == "__main__":
    main()
