"""Critic values at a requested dose, and action-direction metrics (research only; simulated patients).

Extracted from ``scripts/v2rl_coordinated.py`` (``critic_values``), ``scripts/v2rl_audit.py`` (``_both_q`` and the
deviation metrics of ``cmd_deviations``) and the intervention summary of ``v2rl_coordinated.cmd_intervene``. The
scripts are unchanged.

**Critic values.** Each learner's critics are evaluated with that learner's own critic-input convention:

* sequential learners (original, bounded and structured): the executed-dose critic ``Q(o, m)``, where ``m`` is the
  learner's own executed request, or the requested dose;
* single-actor learners (TD3, structured TD3): ``Q(o, a)`` with ``a`` the policy's action or the requested dose;
* hard-min MATD3: both proposals set to the requested dose, so the executed minimum equals it.

A requested dose is converted to the normalised action ``dose / (max_dose / 2) - 1`` using the learner's own
``max_dose``. The scripts hard-coded ``dose / 50 - 1``, which is the same number only when ``max_dose = 100`` (every
historical run). At ``max_dose = 100`` the results are bit-identical to the scripts (tested). For other dose ranges
the scaling is **new behaviour**, not a historical reproduction: it maps a dose to the action the learner itself
would convert back to that dose.

**Action direction.** For a dose change at a decision state, the realised objective change is
``d_G = d_tc - lambda * d_dsn / 7`` (tumour control minus the dual price per week of severe neutropenia), and the
critic's predicted change is ``dQ`` (critic 1 at the new dose minus at the policy's own action). The direction is
correct when ``sign(dQ) == sign(d_G)``. A realised change counts as *material* when ``|d_G| >= 0.005``: below that,
its sign is not treated as reliable ground truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

#: |d_G| below which a realised sign is not treated as reliable ground truth (audit F1; offline critic MATERIAL)
MATERIAL_DG = 0.005
#: days per week, in d_G = d_tc - lambda * d_dsn / 7
DAYS_PER_WEEK = 7.0


def dose_to_action(dose: float, max_dose: float) -> float:
    """The normalised action in [-1, 1] for ``dose`` mg/m^2 (inverse of the learners' ``to_dose`` inside the box)."""
    return dose / (0.5 * max_dose) - 1.0


def _obs_tensor(obs) -> torch.Tensor:
    return torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))


def critic_input(lr, obs, dose: float | None) -> torch.Tensor:
    """The critics' input at observation ``obs`` for the requested ``dose`` (None = the policy's own action)."""
    o = _obs_tensor(obs)
    with torch.no_grad():
        acts = lr.actions(o)
        if hasattr(lr, "executed"):  # sequential learners (original, bounded, structured): executed-dose critic Q(o, m)
            m = lr.executed(acts) if dose is None else torch.full_like(acts[:, :1], dose_to_action(dose, lr.max_dose))
            return torch.cat([o, m], dim=-1)
        if dose is not None:
            a_dose = torch.full_like(acts[:, :1], dose_to_action(dose, lr.max_dose))
            if lr.n_actions == 1:
                acts = a_dose
            elif getattr(lr.spec, "type", "") == "matd3" and lr.spec.critic_input in ("executed", "raw_and_min"):
                acts = torch.cat([a_dose, a_dose], dim=-1)  # both proposals at the dose -> min = dose
            else:
                raise ValueError("unsupported learner for critic values at a fixed dose")
        return lr.critic_input(o, acts)


def critic_pair(lr, obs, dose: float | None) -> tuple[float, float]:
    """(Q1, Q2) at ``obs`` for the requested ``dose`` (None = the policy's own action); ``v2rl_audit._both_q``."""
    x = critic_input(lr, obs, dose)
    with torch.no_grad():
        return float(lr.critic1(x)), float(lr.critic2(x))


def critic_values(lr, obs, dose: float | None) -> tuple[float, float]:
    """(Q1, min(Q1, Q2)) at ``obs`` for the requested ``dose`` (None = the policy's own action);
    ``v2rl_coordinated.critic_values``."""
    x = critic_input(lr, obs, dose)
    with torch.no_grad():
        q1, q2 = lr.critic1(x), lr.critic2(x)
    return float(q1), float(torch.minimum(q1, q2))


# ------------------------------------------------------------------------------------------------ direction
def objective_change(d_tc, d_dsn, lam):
    """Realised change of the Lagrangian objective, ``d_tc - lam * d_dsn / 7`` (scalars, arrays or Series)."""
    return d_tc - lam * d_dsn / DAYS_PER_WEEK


def direction_correct(dq, dg):
    """True where the critic's predicted change has the sign of the realised change (``sign(dq) == sign(dg)``)."""
    return np.sign(dq) == np.sign(dg)


def is_material(dg, threshold: float = MATERIAL_DG):
    return np.abs(dg) >= threshold


def direction_rows(rows: pd.DataFrame, dq: str = "dQ1", dg: str = "d_G") -> pd.DataFrame:
    """The valid deviation rows with the per-row direction columns of ``v2rl_audit.cmd_deviations``:
    ``rank_correct``, ``material``, ``rank_correct_material`` (NaN where not material) and ``abs_err``."""
    if "valid" in rows:
        v = rows[rows["valid"] == True].copy()  # noqa: E712  (as the script; missing values count as invalid)
    else:
        v = rows.copy()
    v["rank_correct"] = direction_correct(v[dq], v[dg])
    v["material"] = is_material(v[dg])
    v["rank_correct_material"] = np.where(v.material, v.rank_correct, np.nan)
    v["abs_err"] = (v[dq] - v[dg]).abs()
    return v


def deviation_summary(v: pd.DataFrame, by: tuple[str, ...] = ("arm", "deviation")) -> pd.DataFrame:
    """``deviation_summary.csv`` of ``v2rl_audit.cmd_deviations`` from :func:`direction_rows` output."""
    return v.groupby(list(by)).agg(
        n=("d_G", "size"), mean_step_mg=("step_mg", "mean"), realised_dG=("d_G", "mean"), critic_dQ1=("dQ1", "mean"),
        rank_accuracy=("rank_correct", "mean"), rank_accuracy_material=("rank_correct_material", "mean"),
        share_material=("material", "mean"), mean_abs_error=("abs_err", "mean"),
        disagreement_new=("disagree_new", "mean"), disagreement_own=("disagree_own", "mean"),
        coverage_new=("cover_new", "mean"), coverage_own=("cover_own", "mean")).reset_index()


def sign_agreement_pct(dq, dg) -> float:
    """Percentage of rows where the critic's sign matches the realised sign (``pct_critic_sign_matches_realised`` of
    ``v2rl_coordinated.cmd_intervene``; zero counts as its own sign, as ``np.sign`` does)."""
    return float(100 * direction_correct(np.asarray(dq), np.asarray(dg)).mean())
