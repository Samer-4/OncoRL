#!/usr/bin/env python
"""Figures for the action-boundary report that do not need the five-seed experiment (research only).

    python scripts/v2rl_bounded_figures.py --out results/v2rl/bounded_k10/figures

1. fig_composition.png      requested dose vs oncology output a_O for fixed toxicity proposals: original clamp vs
                            headroom-scaled composition (the plateau where both actors' gradients are exactly zero)
2. fig_canary_vs_original.png  seed 0, first 1000 episodes, same initial weights and training patients: share of
                            training-batch states with an exactly zero actor gradient, and share of requests at the
                            ceiling, original coordinated MATD3 (C1) vs the bounded canary (descriptive, one seed)
3. fig_critic_direction.png critic direction accuracy at the 2nd administered dose for TD3 and coordinated MATD3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2rl_bounded_report as R  # noqa: E402
from oncorl.v2rl.config import load_experiment  # noqa: E402
from oncorl.v2rl.learners import build_learner  # noqa: E402

RAMP = {50: "#86b6ef", 90: "#2a78d6", 98: "#104281"}  # ordinal blue steps (validated ramp; >= 2:1 on surface)


def fig_composition(out: Path) -> None:
    old = build_learner(load_experiment("configs/v2rl/coordinated_k10.yaml").agent, 0)
    new = build_learner(load_experiment("configs/v2rl/bounded_k10.yaml").agent, 0)
    a_o = np.linspace(-1, 1, 401)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, lr, title in ((axes[0], old, "original: D = clip(D_tox + 20·a_O, 0, 100)"),
                          (axes[1], new, "bounded: D = D_tox + a_O·min(20, headroom)")):
        for d_tox, col in RAMP.items():
            a_x = d_tox / 50.0 - 1.0
            acts = np.stack([a_o, np.full_like(a_o, a_x)], 1)
            ax.plot(a_o, lr.to_dose(acts), color=col, lw=2.0, label=f"D_tox = {d_tox} mg/m²")
            if lr is old and d_tox + 20 > 100:
                lo = (100 - d_tox) / 20.0
                ax.axvspan(lo, 1.0, color=col, alpha=0.08, lw=0)
        ax.set_xlabel("oncology actor output a_O")
        ax.set_title(title, fontsize=8, loc="left")
    axes[0].annotate("shaded: request clipped at 100,\n∂D/∂a_O = ∂D/∂a_X = 0", (0.13, 93.0), fontsize=7,
                     color=R.INK2, va="top")
    axes[0].set_ylabel("requested dose (mg/m²)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Composition of the two actors' outputs (toxicity proposal fixed)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_composition.png", dpi=160)
    plt.close(fig)


def fig_canary(out: Path) -> None:
    c = pd.read_csv("results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/updates.csv")
    b = pd.read_csv("results/v2rl/bounded_k10/canary/seed_0/updates.csv")
    c, b = c[(c.episode >= 100) & (c.episode < 1000)], b[b.episode >= 100]
    cb, bb = c.groupby(c.episode // 100).mean(numeric_only=True), b.groupby(b.episode // 100).mean(numeric_only=True)
    x = (cb.index + 0.5) * 100
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    axes[0].plot(x, cb.frac_clip_high + cb.frac_clip_low, color=R.COLOR["C1"], label="C1 original (clipped requests)")
    axes[0].plot(x, bb[["frac_zero_grad_oncology", "frac_zero_grad_toxicity"]].max(axis=1), color=R.COLOR["B1"],
                 label="B1 bounded canary (either actor)")
    axes[0].set_ylabel("share of batch states")
    axes[0].set_title("Exactly zero actor gradient", fontsize=8, loc="left")
    axes[1].plot(x, cb.frac_clip_high, color=R.COLOR["C1"], label="C1: clipped at 100 mg/m² (zero gradient)")
    axes[1].plot(x, bb.frac_request_ge99, color=R.COLOR["B1"], label="B1: request ≥ 99 mg/m² (gradient > 0)")
    axes[1].set_title("Requests at the dose ceiling", fontsize=8, loc="left")
    for ax in axes:
        ax.set_ylim(0, 0.4)
        ax.set_xlabel("training episode")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Seed 0, first 1000 episodes, same initial weights and training patients (descriptive, one seed)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_canary_vs_original.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/v2rl/bounded_k10/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    R._style()
    fig_composition(out)
    fig_canary(out)
    cs = R.critic_slope()
    cs.to_csv(out / "critic_direction.csv", index=False, float_format="%.5g")
    R.fig_critic(cs, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
