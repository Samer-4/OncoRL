"""Reusable research diagnostics, extracted from the historical scripts (research only; simulated patients).

* :mod:`~oncorl.v2rl.diagnostics.critic_probe`: critic values at a requested dose, and the action-direction metrics
  that compare a critic's predicted change with the realised change.
* :mod:`~oncorl.v2rl.diagnostics.intervention`: the single-visit dose override, its paired episodes and the
  coordinated study's intervention rows.
* :mod:`~oncorl.v2rl.diagnostics.counterfactual_eval`: patient-paired counterfactual dose comparisons from
  environment snapshots (the generator of the offline-critic datasets).

Every function reproduces the historical script it came from (the scripts themselves are unchanged); the tests
compare them directly. Nothing here changes a learner, a policy, the simulator or the environment.
"""
