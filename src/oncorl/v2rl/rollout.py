"""Run one evaluation episode and collect outcome and per-visit records."""

from __future__ import annotations

from typing import Any

from oncorl.v2rl.data import EpisodeKey
from oncorl.v2rl.env import DosingEnv
from oncorl.v2rl.policies import Policy


def run_episode(env: DosingEnv, policy: Policy, key: EpisodeKey, noise_master_seed: int,
                kappa_days: float | None = None, lam: float = 0.0, record_features: tuple[str, ...] = ()
                ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``record_features``: observed (base or history) features to store per visit as ``obs_<name>``, taken before the
    policy acts. Analysis only; the policy's own input is unaffected."""
    env.reset(key.draw, key.anc_set, key.noise(noise_master_seed))
    policy.reset()
    visits, done, ret_t, ret_c = [], False, 0.0, 0.0
    while not done:
        if record_features:
            f = {**env.features(), **env.history_features()}
            rec = {f"obs_{k}": f[k] for k in record_features}
        onc, cap, diag = policy.act(env)
        _, comps, done, info = env.step(onc, cap)
        ret_t += comps["tumour"]
        ret_c += comps["cost"]
        visits.append({"visit": len(visits), **{k: info[k] for k in (
            "visit_day", "dt_days", "oncology_proposal", "ceiling", "request", "dose", "held", "hold_reason",
            "ceiling_binding", "anc_visit_measured", "anc_visit_true", "severe_days")}, "tumour_r": comps["tumour"],
            "cost": comps["cost"], **(rec if record_features else {})})
    out = env.outcome(kappa_days)
    out.update(policy=policy.name, tumour_return=ret_t, cost_return=ret_c, lagrangian_return=ret_t - lam * ret_c,
               n_visits=len(visits), override_rate=(sum(v["ceiling_binding"] for v in visits) / len(visits))
               if visits[0]["ceiling"] is not None else float("nan"))
    for v in visits:
        v.update(policy=policy.name, patient_id=out["patient_id"], anc_set=out["anc_set"], noise=out["noise"])
    return out, visits
