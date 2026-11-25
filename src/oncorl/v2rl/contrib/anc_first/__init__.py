"""ANC-first formulations at κ = 10 (research only; simulated patients; see docs/anc_first_k10_specification.md).

Importing this package registers four agents with :mod:`oncorl.v2rl.agents`
(``--plugin oncorl.v2rl.contrib.anc_first``):

* ``td3_lex``: arm A, thresholded lexicographic TD3 (patient-level feasibility first, then tumour control);
* ``td3_patient_constrained``: arm B, TD3 with separate tumour and violation critics and one multiplier on the
  patient-level violation E[(DSN − B)+] <= ε;
* ``td3_sepcrit``: ablation B0, separate tumour and cost critics with the historical pooled constraint;
* ``td3_shield``: arm C, tumour-oriented TD3 acting inside a predictive ANC shield's feasible dose set;

and one post-hoc policy wrapper, ``td3_rate_limited`` (arm D), which limits upward dose changes of an existing trained
historical learner. None is trainable by the frozen ``oncorl.v2rl.train``; training is ``.train:train`` and
evaluation is ``.evaluate`` (an evaluation adapter; the canonical runner loads only ``oncorl.v2rl-learner/1``).
"""

from __future__ import annotations

from oncorl.v2rl.agents import AgentConfigError, AgentInfo, register_agent, resolve_agent_id

from .config import AGENT_IDS, ArmConfig, load_arm_config

_PKG = "oncorl.v2rl.contrib.anc_first"
_SUMMARIES = {
    "lex": ("lexicographic", "Thresholded lexicographic TD3: predicted final patient DSN <= B first, then tumour "
                             "control (gated actor, no multiplier)."),
    "pcc": ("patient_constrained", "TD3 with separate tumour and violation critics; one Lagrange multiplier on the "
                                   "patient-level violation E[(DSN - B)+] <= eps."),
    "sep": ("separate_critics", "Ablation: TD3 with separate tumour and cost critics and the historical pooled "
                                "constraint E[DSN] <= kappa."),
    "shield": ("predictive_shield", "Tumour-oriented TD3 acting as a fraction of a predictive ANC shield's ceiling "
                                    "(monotone Poisson ensemble, remaining patient budget spread over remaining "
                                    "cycles)."),
}
_LIMITS = ("not trainable by the frozen oncorl.v2rl.train; use oncorl.v2rl.contrib.anc_first.train:train",
           "evaluated through the contrib adapter oncorl.v2rl.contrib.anc_first.evaluate, not the canonical runner",
           "research only; simulated patients; no clinical claims")


def _check(arm: str):
    def check(config, **_):
        if not isinstance(config, ArmConfig) or config.arm != arm:
            raise AgentConfigError(f"{AGENT_IDS[arm]} needs an ArmConfig with arm={arm!r}")
        return config
    return check


def _build(arm: str):
    def build(config, seed, max_dose=100.0, device="cpu", **_):
        from .learner import AncFirstLearner

        return AncFirstLearner(_check(arm)(config), seed, max_dose=max_dose, device=device)
    return build


def _load(path, device="cpu", **_):
    from .learner import AncFirstLearner

    return AncFirstLearner.load(path, device)


def _inspect(path):
    from .learner import read_header

    return read_header(path)


def _register() -> None:
    try:
        resolve_agent_id(AGENT_IDS["lex"])
        return  # already registered in this process
    except LookupError:
        pass
    for arm, agent_id in AGENT_IDS.items():
        variant, summary = _SUMMARIES[arm]
        register_agent(
            AgentInfo(agent_id=agent_id, implementation=f"{_PKG}.learner:AncFirstLearner", family="td3",
                      variant=variant, summary=summary, config_schema=f"{_PKG}.config:ArmConfig",
                      config_requirements=(f"arm={arm!r}", "base_config = a historical experiment config with the "
                                           "base observation layout"),
                      observation_layouts=("base",), action_components=("dose",),
                      action_space="u in [-1, 1]" + (" (fraction of the shield ceiling)" if arm == "shield" else ""),
                      dose_mapping=("d = (u + 1)/2 * c(o), c = shield ceiling" if arm == "shield"
                                    else "d = 50 (u + 1) mg/m2"),
                      doses_per_decision=None if arm == "shield" else 1,
                      checkpoint_format="oncorl.v2rl.contrib.anc_first/1",
                      checkpoint_loader=f"{_PKG}.learner:AncFirstLearner.load", evaluation_interfaces=(),
                      training=f"{_PKG}.train:train", limitations=_LIMITS,
                      references=("docs/anc_first_k10_specification.md",)),
            build=_build(arm), load=_load, check_config=_check(arm),
            config_from_mapping=lambda m, arm=arm: _check(arm)(ArmConfig.from_dict(dict(m))),
            inspect_checkpoint=_inspect)
    register_agent(
        AgentInfo(agent_id="td3_rate_limited", implementation=f"{_PKG}.policy:RateLimitedPolicy", family="td3",
                  variant="post_hoc_rate_limit", summary="Arm D: an existing trained historical learner with "
                  "upward dose changes limited to the last administered dose + delta_up (no retraining).",
                  config_schema=f"{_PKG}.policy:RateLimitConfig",
                  config_requirements=("a historical oncorl.v2rl-learner/1 checkpoint", "delta_up >= 0 mg/m2"),
                  observation_layouts=("base",), action_components=("dose",),
                  action_space="the wrapped learner's action", dose_mapping="min(base request, last dose + delta_up)",
                  doses_per_decision=1, checkpoint_format="oncorl.v2rl-learner/1 (wrapped, unchanged)",
                  evaluation_interfaces=(), training="", limitations=_LIMITS[1:] + (
                      "post-training intervention only; says nothing about retraining with the limit",),
                  references=("docs/anc_first_k10_specification.md",)),
        build=lambda config, seed=0, **_: (_ for _ in ()).throw(AgentConfigError(
            "td3_rate_limited wraps an existing checkpoint; use policy.RateLimitedPolicy")),
        config_from_mapping=_rate_limit_config)


def _rate_limit_config(m):
    from .policy import RateLimitConfig

    try:
        return RateLimitConfig(**dict(m))
    except (TypeError, ValueError) as exc:
        raise AgentConfigError(f"td3_rate_limited: {exc}") from exc


_register()

__all__ = ["AGENT_IDS", "ArmConfig", "load_arm_config"]
