"""Isolated architecture screening (research only; simulated patients; docs/screening_specification.md).

Importing this package registers five agents with :mod:`oncorl.v2rl.agents`
(``--plugin oncorl.v2rl.contrib.screening``):

* ``lex_sac`` (S1), ``lex_ppo`` (S2): single-agent lexicographic SAC and PPO;
* ``lex_masac`` (S3), ``lex_mappo`` (S4), ``lex_maddpg`` (S5): two-specialist lexicographic multi-agent SAC, MAPPO and
  MADDPG with the ``lexmarl`` ceiling × fraction coordination.

S0 (noise-trained lexicographic TD3) and S6 (noise-trained lexicographic MATD3) are the unchanged ``td3_lex`` and
``lex_matd3`` agents. Training is ``.train:train``; evaluation is the adapter ``.evaluate``; campaigns run through the
resource-aware ``.launcher``.
"""

from __future__ import annotations

import oncorl.v2rl.contrib.lexmarl  # noqa: F401  (registers td3_lex and lex_matd3, the reference sandboxes)
from oncorl.v2rl.agents import AgentConfigError, AgentInfo, register_agent, resolve_agent_id

from .config import AGENT_IDS, SANDBOXES, ScreenConfig, load_config

_PKG = "oncorl.v2rl.contrib.screening"
_IMPL = {"sac": "offpolicy:LexSACLearner", "maddpg": "offpolicy:LexMADDPGLearner", "ppo": "ppo:LexPPOLearner"}
_LIMITS = ("not trainable by the frozen oncorl.v2rl.train; use oncorl.v2rl.contrib.screening.train:train",
           "evaluated through the contrib adapter oncorl.v2rl.contrib.screening.evaluate",
           "screening implementation (Stage 1); research only; simulated patients; no clinical claims")


def _check(sandbox: str):
    def check(config, **_):
        if not isinstance(config, ScreenConfig) or config.sandbox != sandbox:
            raise AgentConfigError(f"{AGENT_IDS[sandbox]} needs a ScreenConfig with sandbox={sandbox!r}")
        return config
    return check


def _build(sandbox: str):
    def build(config, seed, max_dose=100.0, device="cpu", **_):
        from .learners import build as _b

        return _b(_check(sandbox)(config), seed, max_dose, device)
    return build


def _load(path, device="cpu", **_):
    from .learners import load

    return load(path, device)


def _inspect(path):
    from .learners import read_header

    return read_header(path)


def _register() -> None:
    try:
        resolve_agent_id(AGENT_IDS["S1"])
        return
    except LookupError:
        pass
    for sandbox, agent_id in AGENT_IDS.items():
        algo, multi, desc = SANDBOXES[sandbox]
        register_agent(
            AgentInfo(agent_id=agent_id, implementation=f"{_PKG}.{_IMPL[algo]}", family=algo,
                      variant=("multi_agent" if multi else "single_agent"), summary=f"{sandbox}: {desc}.",
                      config_schema=f"{_PKG}.config:ScreenConfig",
                      config_requirements=(f"sandbox={sandbox!r}", "base_config with the base observation layout"),
                      observation_layouts=("base",),
                      action_components=("ceiling", "fraction") if multi else ("dose",),
                      action_space="(a_c, a_f) in [-1, 1]^2" if multi else "a in [-1, 1]",
                      dose_mapping="d = f * c (ceiling x fraction)" if multi else "d = 50 (a + 1) mg/m2",
                      doses_per_decision=1, checkpoint_format="oncorl.v2rl.contrib.screening/1",
                      checkpoint_loader=f"{_PKG}.learners:load", evaluation_interfaces=(),
                      training=f"{_PKG}.train:train", limitations=_LIMITS,
                      references=("docs/screening_specification.md",)),
            build=_build(sandbox), load=_load, check_config=_check(sandbox),
            config_from_mapping=lambda m, s=sandbox: _check(s)(ScreenConfig.from_dict(dict(m))),
            inspect_checkpoint=_inspect)


_register()

__all__ = ["AGENT_IDS", "SANDBOXES", "ScreenConfig", "load_config"]
