"""Provenance labels for every numerical value used by the OncoRL v2 pharmacometric simulator.

Each parameter carries *where it came from* and *how much we trust that we read it correctly*, so that
published values are never confused with integration assumptions made by this project.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Status(str, Enum):
    """How a value entered the simulator."""

    #: Read verbatim in the primary article (main text, table or the authors' published model code).
    PUBLISHED = "published"
    #: Primary values read in an authors' own reprint (thesis copy of the paper, or a same-group paper
    #: that re-tabulates them). The typeset original was not accessible.
    PUBLISHED_REPRINT = "published-reprint"
    #: Arithmetic on published values only (e.g. unit conversion, mg/m2 x BSA).
    DERIVED = "derived"
    #: Not printed in the source; inferred by us (e.g. a unit or a table-column assignment).
    INFERRED = "inferred"
    #: An integration assumption introduced by OncoRL v2. Not published anywhere.
    PROPOSED = "proposed"


@dataclass(frozen=True)
class Param:
    """A scalar with unit and provenance."""

    value: float
    unit: str
    status: Status
    source: str
    note: str = ""

    def __float__(self) -> float:
        return float(self.value)
