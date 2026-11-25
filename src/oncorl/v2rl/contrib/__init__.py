"""Contributed agents and experiments (research only; simulated patients).

Each sub-package is self-contained, registers its agents with :mod:`oncorl.v2rl.agents` when imported, and never edits
the hash-frozen historical modules (``learners.py``, ``config.py``, ``train.py``) or the simulator.
"""
