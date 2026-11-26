"""Lexicographic multi-agent dosing at κ = 10 (research only; simulated patients; docs/lexmarl_specification.md).

Importing this package registers two agents with :mod:`oncorl.v2rl.agents` (``--plugin oncorl.v2rl.contrib.lexmarl``):

* ``lex_matd3``: Lexicographic MATD3. A toxicity specialist (actor on shared + toxicity features; toxicity critics and
  the past-toxicity estimator) sets a dose ceiling by tracking the patient-level feasibility boundary
  P̂(o) + max Q_C(o, c) <= B; an oncology specialist (actor on shared + oncology features and the ceiling; tumour
  critics) chooses the fraction of the ceiling that maximises tumour control. Executed request d = f·c.
* ``lex_sdc``: the single-agent decomposed control: one network on the full observation with both heads, the same
  objectives, critics and composition (capacity- and information-matched).

The single-agent lexicographic learner (``td3_lex``) is the unchanged ANC-first agent, registered by
``oncorl.v2rl.contrib.anc_first``. Training is ``.train:train`` (and ``.frozen:train_chunked`` for the κ = 4 TD3
control); evaluation is the adapter ``.evaluate``.
"""

from __future__ import annotations

import oncorl.v2rl.contrib.anc_first  # noqa: F401  (registers td3_lex, used by the LX arms)
from oncorl.v2rl.agents import AgentConfigError, AgentInfo, register_agent, resolve_agent_id

from .config import AGENT_IDS, LexMarlConfig, load_config

_PKG = "oncorl.v2rl.contrib.lexmarl"
_SUMMARIES = {
    "lmatd3": ("lexicographic_matd3", "Lexicographic MATD3: toxicity specialist sets the ceiling at the patient-"
                                      "level feasibility boundary; oncology specialist chooses the fraction of it "
                                      "(d = f*c)."),
    "sdc": ("single_agent_decomposed", "Single-agent decomposed control: one full-observation network with ceiling "
                                       "and fraction heads and the lexicographic MATD3 objectives (one optimiser)."),
}
_LIMITS = ("not trainable by the frozen oncorl.v2rl.train; use oncorl.v2rl.contrib.lexmarl.train:train",
           "evaluated through the contrib adapter oncorl.v2rl.contrib.lexmarl.evaluate, not the canonical runner",
           "research only; simulated patients; no clinical claims")


def _check(arm: str):
    def check(config, **_):
        if not isinstance(config, LexMarlConfig) or config.arm != arm:
            raise AgentConfigError(f"{AGENT_IDS[arm]} needs a LexMarlConfig with arm={arm!r}")
        return config
    return check


def _build(arm: str):
    def build(config, seed, max_dose=100.0, device="cpu", **_):
        from .learner import LexMatd3Learner

        return LexMatd3Learner(_check(arm)(config), seed, max_dose=max_dose, device=device)
    return build


def _load(path, device="cpu", **_):
    from .learner import LexMatd3Learner

    return LexMatd3Learner.load(path, device)


def _inspect(path):
    from .learner import read_header

    return read_header(path)


def _register() -> None:
    try:
        resolve_agent_id(AGENT_IDS["lmatd3"])
        return
    except LookupError:
        pass
    for arm in ("lmatd3", "sdc"):
        variant, summary = _SUMMARIES[arm]
        register_agent(
            AgentInfo(agent_id=AGENT_IDS[arm], implementation=f"{_PKG}.learner:LexMatd3Learner",
                      family="matd3" if arm == "lmatd3" else "td3", variant=variant, summary=summary,
                      config_schema=f"{_PKG}.config:LexMarlConfig",
                      config_requirements=(f"arm={arm!r}", "base_config = a historical experiment config with the "
                                           "base observation layout"),
                      observation_layouts=("base",), action_components=("ceiling", "fraction"),
                      action_space="(a_c, a_f) in [-1, 1]^2: ceiling c = 50(a_c + 1), fraction f = (a_f + 1)/2",
                      dose_mapping="d = f * c mg/m2 (one request; mandatory protocol applied after)",
                      doses_per_decision=1, checkpoint_format="oncorl.v2rl.contrib.lexmarl/1",
                      checkpoint_loader=f"{_PKG}.learner:LexMatd3Learner.load", evaluation_interfaces=(),
                      training=f"{_PKG}.train:train", limitations=_LIMITS,
                      references=("docs/lexmarl_specification.md",)),
            build=_build(arm), load=_load, check_config=_check(arm),
            config_from_mapping=lambda m, arm=arm: _check(arm)(LexMarlConfig.from_dict(dict(m))),
            inspect_checkpoint=_inspect)


_register()

__all__ = ["AGENT_IDS", "LexMarlConfig", "load_config"]
