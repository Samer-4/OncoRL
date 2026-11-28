"""PRIVILEGED full-information reference (research only; simulated patients). Not a deployable policy.

The root-cause oracle (``oncorl.v2rl.contrib.rootcause.oracle.greedy``): knowing the patient's parameters and the
exact dynamics, at every visit request the highest dose on a 0.5 mg/m2 grid for which the plan with no further dose
keeps DSN <= B (front-loaded maximum feasible dosing; it matched a differential-evolution optimiser in every
development pair, ``docs/root_cause_report.md`` §5). The plan is computed once per episode from the TRUE patient and
replayed open loop through ``DosingEnv``. It is reported as an upper reference, separated from every fair comparison.
"""

from __future__ import annotations

from oncorl.v2rl.policies import Policy


class OraclePolicy(Policy):
    status = "privileged reference"

    def __init__(self, key, exp, budget: float = 10.0, name: str = "ORACLE"):
        from oncorl.v2rl.contrib.rootcause import fastsim as F
        from oncorl.v2rl.contrib.rootcause.oracle import greedy

        if key is None:
            raise ValueError("the oracle needs the episode key (privileged)")
        fp = F.fast_patient(key.draw, key.anc_set, exp.env.ozawa_circ0)
        self.plan = greedy(fp, budget)
        self.name, self.k = name, 0

    def reset(self):
        self.k = 0

    def act(self, env):
        d = float(self.plan[self.k]) if self.k < len(self.plan) else 0.0
        self.k += 1
        return d, None, {}
