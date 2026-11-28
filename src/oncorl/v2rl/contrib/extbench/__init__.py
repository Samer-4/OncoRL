"""External literature benchmark (docs/research/external_benchmark_specification.md). Research only; simulated
patients.

Competitors adapted from the literature to the unmodified OncoRL docetaxel simulator (faithful adaptations, never
reproductions): Bayesian data assimilation + MCTS (Maier et al. 2021, :mod:`.mcts`), recurrent TD3 (Kiram et al.
2026 / Ni et al. 2022, :mod:`.rtd3`), nominal and nearest-neighbour optimal control (Eastman et al. 2021,
:mod:`.optctrl`); the frozen champion and the optimised rule (:mod:`.rules`); the privileged reference
(:mod:`.oracle`); patient sets including the one-shot held-out cohort (:mod:`.patients`); the evaluation harness
(:mod:`.evaluate`) and the statistics (:mod:`.stats`).
"""
