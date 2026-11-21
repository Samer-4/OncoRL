"""Explicit study designs for the canonical statistics (no module-level configuration is ever mutated).

The historical statistics module ``scripts/v2rl_bounded_stats.py`` (hash-frozen) is configured through module
globals: ``ARMS``, ``FAMILY``, ``CONTRASTS``, ``NAMES``, ``RULE`` and ``TITRATE``. The structured-critic report adapts
it to new arms by rewriting those globals in memory (``configure_stats``). Here the same information is one immutable
:class:`StudyDesign` value, passed explicitly to :class:`~oncorl.v2rl.stats.panel.Panel`.

Built-in designs reproduce the two historical configurations exactly:

* ``bounded_k10``: the registered configuration of ``scripts/v2rl_bounded_stats.py`` (A1, C1, B1 and the
  titrate-κ10 rule D). It is also the design pre-registered for the one-shot audit cohort (alias ``audit_cohort_k10``).
* ``structured_k10``: the configuration applied by ``scripts/v2rl_structured_report.configure_stats`` (A1, C1, A2,
  C2 and D).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

#: the episode key: one row per patient x ANC model (and per seed for learned arms)
KEY = ["patient_id", "anc_set"]
#: the tuned ANC-titration rules whose points define the matched-toxicity frontier (CURRENT method)
TITRATE_RULES = ("tuned_titrate_k5", "tuned_titrate_k10", "tuned_titrate_k15", "tuned_titrate_k20")
#: the deterministic comparator rule (label ``D``); it lies on the frontier, so adj(D) = 0
REFERENCE_RULE = "tuned_titrate_k10"
RULE_LABEL = "D"
METRICS = ("tc", "dsn", "adj")
#: default bootstrap seed of the historical module
DEFAULT_SEED = 20261115
_LABEL = re.compile(r"^[A-Za-z0-9_]+$")
_FIELDS = {"name", "arms", "families", "contrasts", "names", "rule", "frontier_rules", "rule_label", "kappa",
           "description"}


class DesignError(ValueError):
    """A study design is inconsistent."""


@dataclass(frozen=True)
class StudyDesign:
    """Arms, seed families, contrasts and frontier of one study (immutable; validated on construction).

    ``arms`` maps an arm label (``A1``) to the evaluation ``group`` name (``td3_clean_k10``); its order is the order in
    which arms consume bootstrap random numbers, exactly as the historical module. ``families`` maps every arm to a
    seed family. Arms of one family share seed indices (seed k of each was trained from the same initial weights and
    training-patient sequence), so the bootstrap resamples their seeds together and the seed-level interval is a
    paired t. ``contrasts`` lists ``(x, y)`` pairs reported as ``x - y``; ``y`` may be the rule label.
    """

    name: str
    arms: Mapping[str, str]
    families: Mapping[str, str]
    contrasts: tuple[tuple[str, str], ...]
    names: Mapping[str, str] = field(default_factory=dict)
    rule: str = REFERENCE_RULE
    frontier_rules: tuple[str, ...] = TITRATE_RULES
    rule_label: str = RULE_LABEL
    kappa: float = 10.0
    description: str = ""

    def __post_init__(self) -> None:
        for attr in ("arms", "families", "names"):
            value = getattr(self, attr)
            if not isinstance(value, Mapping):
                raise DesignError(f"{attr} must be a mapping")
            object.__setattr__(self, attr, MappingProxyType(dict(value)))
        object.__setattr__(self, "contrasts", tuple(tuple(c) for c in self.contrasts))
        object.__setattr__(self, "frontier_rules", tuple(self.frontier_rules))
        object.__setattr__(self, "kappa", float(self.kappa))
        self._validate()

    def _validate(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise DesignError("a design needs a non-empty name")
        if not self.arms:
            raise DesignError(f"design {self.name}: no arms")
        labels = list(self.arms)
        for label in [*labels, self.rule_label]:
            if not isinstance(label, str) or not _LABEL.match(label):
                raise DesignError(f"design {self.name}: label {label!r} must match [A-Za-z0-9_]+")
        if self.rule_label in self.arms:
            raise DesignError(f"design {self.name}: arm label {self.rule_label!r} is reserved for the rule")
        groups = list(self.arms.values())
        if any(not isinstance(g, str) or not g for g in groups) or len(set(groups)) != len(groups):
            raise DesignError(f"design {self.name}: arm groups must be distinct non-empty strings")
        if set(self.families) != set(labels):
            raise DesignError(f"design {self.name}: families must name exactly the arms {labels}")
        if any(not isinstance(f, str) or not f for f in self.families.values()):
            raise DesignError(f"design {self.name}: family names must be non-empty strings")
        if len(self.frontier_rules) < 2 or len(set(self.frontier_rules)) != len(self.frontier_rules):
            raise DesignError(f"design {self.name}: the frontier needs at least two distinct rules")
        if self.rule not in self.frontier_rules:
            raise DesignError(f"design {self.name}: the comparator rule {self.rule!r} must be a frontier rule "
                              "(it is reported as lying on the frontier)")
        if set(self.frontier_rules) & set(groups):
            raise DesignError(f"design {self.name}: a group cannot be both an arm and a frontier rule")
        if not self.contrasts:
            raise DesignError(f"design {self.name}: no contrasts")
        if len(set(self.contrasts)) != len(self.contrasts):
            raise DesignError(f"design {self.name}: duplicate contrasts")
        for c in self.contrasts:
            if len(c) != 2:
                raise DesignError(f"design {self.name}: contrast {c!r} is not a pair")
            x, y = c
            if x not in self.arms:
                raise DesignError(f"design {self.name}: contrast {x}-{y}: {x!r} must be an arm "
                                  f"(the rule {self.rule_label!r} can only be the second element)")
            if y != self.rule_label and y not in self.arms:
                raise DesignError(f"design {self.name}: contrast {x}-{y}: unknown arm {y!r}")
            if x == y:
                raise DesignError(f"design {self.name}: contrast {x}-{y} compares an arm with itself")
        if not self.kappa > 0:
            raise DesignError(f"design {self.name}: kappa must be positive")

    # ------------------------------------------------------------------------------------------------ helpers
    def display_name(self, label: str) -> str:
        return self.names.get(label, self.arms.get(label, label))

    def seed_interval_kind(self, x: str, y: str) -> str:
        """The seed-level interval used for ``x - y`` (same rule as the historical ``seed_t``)."""
        if y == self.rule_label:
            return "one-sample t vs rule"
        return "paired t (seeds)" if self.families[x] == self.families[y] else "Welch t (seeds)"

    def with_group_suffix(self, suffix: str) -> StudyDesign:
        """The same design on differently named groups, e.g. ``"@last"`` for last-checkpoint evaluations."""
        return StudyDesign(**{**self.to_dict(), "arms": {k: v + suffix for k, v in self.arms.items()}})

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arms": dict(self.arms), "families": dict(self.families),
                "contrasts": [list(c) for c in self.contrasts], "names": dict(self.names), "rule": self.rule,
                "frontier_rules": list(self.frontier_rules), "rule_label": self.rule_label, "kappa": self.kappa,
                "description": self.description}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StudyDesign:
        if not isinstance(data, Mapping):
            raise DesignError("a design must be a mapping")
        unknown = set(data) - _FIELDS
        if unknown:
            raise DesignError(f"unknown design fields: {sorted(unknown)}")
        missing = {"name", "arms", "families", "contrasts"} - set(data)
        if missing:
            raise DesignError(f"design is missing required fields: {sorted(missing)}")
        contrasts = data["contrasts"]
        if not isinstance(contrasts, Sequence) or isinstance(contrasts, str):
            raise DesignError("contrasts must be a list of [x, y] pairs")
        return cls(**{**data, "contrasts": tuple(tuple(c) for c in contrasts)})

    @classmethod
    def from_file(cls, path: str | Path) -> StudyDesign:
        """Load a design from a JSON or YAML file (one mapping with the fields of :class:`StudyDesign`)."""
        try:
            text = Path(path).read_text()
            if Path(path).suffix.lower() in (".yaml", ".yml"):
                import yaml

                data = yaml.safe_load(text)
            else:
                data = json.loads(text)
        except Exception as exc:  # unreadable file, invalid JSON or YAML
            raise DesignError(f"cannot read design file {Path(path).name}: {exc}") from exc
        return cls.from_dict(data)


#: names of the historical module (``NAMES``), extended exactly as ``configure_stats`` extends them
_NAMES = {"A1": "TD3, n=1", "C1": "coordinated MATD3, n=1", "B1": "bounded coordinated MATD3, n=1",
          "A2": "TD3 + structured critic", "C2": "coordinated MATD3 + structured critic", "D": "titrate-κ10 rule"}

BOUNDED_K10 = StudyDesign(
    name="bounded_k10",
    arms={"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10", "B1": "matd3_seqb-adj20_clean_k10"},
    families={"A1": "A", "C1": "C", "B1": "C"},
    contrasts=(("B1", "C1"), ("B1", "A1"), ("B1", "D"), ("C1", "A1"), ("C1", "D"), ("A1", "D")),
    names={k: _NAMES[k] for k in ("A1", "C1", "B1", "D")},
    description="Action-boundary study at kappa 10: the registered configuration of scripts/v2rl_bounded_stats.py, "
                "also pre-registered for the audit cohort.")

STRUCTURED_K10 = StudyDesign(
    name="structured_k10",
    arms={"A1": "td3_clean_k10", "C1": "matd3_seq-adj20_clean_k10", "A2": "td3s_clean_k10",
          "C2": "matd3_seqs-adj20_clean_k10"},
    families={"A1": "A", "A2": "A", "C1": "C", "C2": "C"},
    contrasts=(("A2", "A1"), ("C2", "C1"), ("C2", "A2"), ("A2", "D"), ("C2", "D"), ("C1", "A1"), ("A1", "D"),
               ("C1", "D")),
    names={k: _NAMES[k] for k in ("A1", "C1", "A2", "C2", "D")},
    description="Structured dose-effect critic study at kappa 10: the configuration applied by "
                "scripts/v2rl_structured_report.configure_stats.")

DESIGNS: Mapping[str, StudyDesign] = MappingProxyType(
    {"bounded_k10": BOUNDED_K10, "audit_cohort_k10": BOUNDED_K10, "structured_k10": STRUCTURED_K10})


def get_design(name: str) -> StudyDesign:
    try:
        return DESIGNS[name]
    except KeyError:
        raise DesignError(f"unknown design {name!r}; built-in designs: {sorted(DESIGNS)}") from None
