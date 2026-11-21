"""OncoRL v2 reinforcement-learning pipeline: single-agent TD3 and two-actor MATD3 on the pharmacometric
docetaxel simulator (``oncorl.pmx``).

Research only. The simulator, the synthetic patients and every learned policy are NOT clinically validated, and
the continuous dose range [0, 100] mg/m² is exploratory, not a dosing recommendation. The original AhnChemoEnv
benchmark (``oncorl.envs``, ``oncorl.agents``) is untouched. This package only imports its generic network and
target-update helpers. See ``docs/v2_rl_architecture.md``.
"""
