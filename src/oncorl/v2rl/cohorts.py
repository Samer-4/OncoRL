"""Machine-readable cohort ledger and validated cohort drawing (research only; synthetic patients).

Every synthetic patient is ``oncorl.pmx.population.draw_patient(master_seed, cohort_name, cohort_index, i)``. The
cohort index enters the NumPy ``SeedSequence`` spawn key, so two different indices never share a random stream, and
reusing an index silently reuses patients. :data:`LEDGER` is the machine-readable form of
``docs/research/cohort_ledger.md``. That document stays the human-readable historical record and is not edited by
this module; a test checks that the two agree.

:func:`draw_validated` draws and validates patients of a **registered** cohort exactly as every research script did
(``population.build_cohort``'s rule: individualise under every ANC parameter set with the NONMEM CV convention, the
default lesions and the scenario baseline ANC 5.0; invalid draws are excluded explicitly and never resampled). It
refuses:

* an index registered under a different name, or a name registered under a different index (a collision);
* an index that is not in the ledger (a new cohort must be added to the ledger before any patient is drawn);
* the held-out ``test`` cohort (index 2), which RL code never builds;
* patients beyond the registered extent of a cohort (they would be new patients under an existing index).

Importing this module draws nothing. Drawing happens only when :func:`draw_validated` is called.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from oncorl.pmx import population as pop

#: Patient master seed of every registered cohort (``cohort_master_seed`` in every ``configs/v2rl/*.yaml``).
LEDGER_MASTER_SEED = 20261112
#: Observation-noise master seed (``noise.master_seed``): an independent stream keyed by cohort, patient, ANC model
#: and replicate. Recorded for reference; this module draws no noise.
NOISE_MASTER_SEED = 7000001
#: Validation rule of every research cohort (``population.build_cohort`` defaults, as the scripts call it).
VALIDATION_CONVENTION = "nonmem"
VALIDATION_CIRC0 = 5.0
LEDGER_DOCUMENT = Path("docs") / "research" / "cohort_ledger.md"
AUDIT_REGISTRATION = Path("results") / "v2rl" / "bounded_k10" / "audit_cohort" / "preregistration.json"


class CohortError(ValueError):
    """A cohort request that would break the ledger's rules."""


class CohortCollisionError(CohortError):
    """An index or name is registered to a different cohort."""


class UnregisteredCohortError(CohortError):
    """The index is not in the ledger: add it to the ledger before drawing any patient."""


class CohortExtentError(CohortError):
    """Patients outside the registered extent of a cohort were requested."""


@dataclass(frozen=True)
class CohortEntry:
    """One ledger row.

    ``drawn`` is the registered extent: the defining code drew patient indices ``0 .. drawn - 1``. ``patients`` is
    the ledger's own description of how many were used (for example ``"48"`` of 120 drawn)."""

    index: int
    name: str
    drawn: int
    patients: str
    defined_in: str
    purpose: str
    status: str
    rl_buildable: bool = True


def _e(index, name, drawn, patients, defined_in, purpose, status, rl_buildable=True) -> tuple[int, CohortEntry]:
    return index, CohortEntry(index, name, drawn, patients, defined_in, purpose, status, rl_buildable)


#: The registered cohorts (docs/research/cohort_ledger.md). Extents come from the defining scripts and their records.
LEDGER: Mapping[int, CohortEntry] = MappingProxyType(dict([
    _e(0, "train", 1000, "1000", "src/oncorl/pmx/population.py", "RL training; rule tuning on patients 0-99",
       "in use"),
    _e(1, "validation", 200, "200", "src/oncorl/pmx/population.py",
       "0-24 checkpoint selection; 25-99 confirmation; 100-199 reporting", "in use"),
    _e(2, "test", 200, "200", "src/oncorl/pmx/population.py", "held-out test cohort",
       "never built by the RL pipeline", rl_buildable=False),
    _e(3, "audit", 200, "200", "scripts/v2rl_audit_cohort.py",
       "pre-registered one-shot confirmation of the action-boundary study", "consumed"),
    _e(4, "offline_critic", 120, "48", "scripts/v2rl_offline_critic.py", "offline critic benchmark", "consumed"),
    _e(5, "offline_critic2", 120, "80 kept (120 planned)", "scripts/v2rl_offline_critic_diff.py",
       "difference-supervised critic", "consumed"),
    _e(6, "critic_fix_confirm", 60, "60", "scripts/v2rl_critic_fix.py", "critic-fix offline gate (confirmation)",
       "consumed"),
    _e(7, "structured_dev", 32, "32", "scripts/v2rl_structured_critic.py",
       "structured-critic development (selection only)", "consumed"),
    _e(8, "structured_confirm", 60, "60", "scripts/v2rl_structured_critic.py",
       "structured-critic offline gate (confirmation)", "consumed"),
    _e(9, "structured_posttrain", 24, "24", "scripts/v2rl_structured_posttrain.py",
       "critic decision quality after online training", "consumed"),
    _e(10, "showcase_demo", 60, "60 screened, 12 exported", "showcase/export_demo_data.py",
       "Hugging Face showcase demo patients", "showcase only; not research evidence"),
    _e(11, "external_benchmark_test", 200, "200", "src/oncorl/v2rl/contrib/extbench/patients.py",
       "external literature benchmark: pre-registered one-shot held-out test cohort",
       "registered 2026-11-28; evaluated once after the freeze manifest"),
    _e(12, "bayes_lex_test", 200, "200", "src/oncorl/v2rl/contrib/bayeslex/patients.py",
       "Bayesian-informed lexicographic TD3: pre-registered one-shot test cohort",
       "registered 2026-11-29; evaluated once after the freeze manifest"),
]))


def next_free_index(ledger: Mapping[int, CohortEntry] = LEDGER) -> int:
    """The next cohort index to register: one past the largest registered index (gaps are never reused)."""
    return max(ledger) + 1 if ledger else 0


def index_of(name: str, ledger: Mapping[int, CohortEntry] = LEDGER) -> int | None:
    for i, e in ledger.items():
        if e.name == name:
            return i
    return None


def check_registration(index: int, name: str, ledger: Mapping[int, CohortEntry] = LEDGER) -> CohortEntry:
    """The ledger entry for ``(index, name)``; raises unless both refer to the same registered cohort."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise CohortError(f"cohort index must be a non-negative int, got {index!r}")
    if not isinstance(name, str) or not name:
        raise CohortError(f"cohort name must be a non-empty string, got {name!r}")
    registered = ledger.get(index)
    if registered is not None and registered.name != name:
        raise CohortCollisionError(f"cohort index {index} is registered as {registered.name!r}, not {name!r}; "
                                   "reusing it would silently reuse its patients")
    other = index_of(name, ledger)
    if other is not None and other != index:
        raise CohortCollisionError(f"cohort name {name!r} is registered under index {other}, not {index}")
    if registered is None:
        raise UnregisteredCohortError(f"cohort index {index} is not in the ledger; register it (next free index: "
                                      f"{next_free_index(ledger)}) before drawing any patient")
    return registered


@dataclass(frozen=True)
class ValidatedCohort:
    """Validated draws of ``entry`` for patient indices ``start .. start + n - 1``."""

    entry: CohortEntry
    start: int
    n: int
    draws: tuple[tuple[int, pop.PatientDraw], ...]  # (patient index, draw), valid draws only, in index order
    excluded: tuple[Mapping[str, object], ...]  # {"patient_index", "patient_id", "reason"}, in index order

    @property
    def patients(self) -> list[pop.PatientDraw]:
        """Valid draws in index order (``scripts/v2rl_audit_cohort.audit_draws`` form)."""
        return [d for _, d in self.draws]

    @property
    def by_index(self) -> dict[int, pop.PatientDraw]:
        """Valid draws keyed by patient index (``draws5`` / ``draws6`` form)."""
        return dict(self.draws)

    def aligned(self) -> list[pop.PatientDraw | None]:
        """One slot per requested index, ``None`` where the draw was excluded (``v2rl_offline_critic`` form)."""
        valid = self.by_index
        return [valid.get(i) for i in range(self.start, self.start + self.n)]


def validate_draw(d: pop.PatientDraw) -> str | None:
    """None if the draw individualises under every ANC parameter set; otherwise the exclusion reason."""
    try:
        for key in pop.ANC_PARAMETER_SETS:
            pop.individualize(d, key, pop.DEFAULT_LESIONS, VALIDATION_CONVENTION, circ0_scenario=VALIDATION_CIRC0)
    except pop.InvalidDrawError as exc:
        return f"invalid: {exc}"
    return None


def draw_validated(index: int, name: str, n: int, start: int = 0, *,
                   ledger: Mapping[int, CohortEntry] = LEDGER) -> ValidatedCohort:
    """Draw and validate patients ``start .. start + n - 1`` of the registered cohort ``(index, name)``."""
    entry = check_registration(index, name, ledger)
    if not entry.rl_buildable:
        raise CohortError(f"cohort {index} ({name!r}) is the held-out test cohort; RL code never builds it")
    for label, v in (("n", n), ("start", start)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise CohortError(f"{label} must be a non-negative int, got {v!r}")
    if start + n > entry.drawn:
        raise CohortExtentError(f"patients {start}..{start + n - 1} of cohort {index} ({name!r}) exceed its registered "
                                f"extent 0..{entry.drawn - 1}; drawing them would create new patients")
    draws, excluded = [], []
    for i in range(start, start + n):
        d = pop.draw_patient(LEDGER_MASTER_SEED, name, index, i)
        reason = validate_draw(d)
        if reason is None:
            draws.append((i, d))
        else:
            excluded.append(MappingProxyType({"patient_index": i, "patient_id": d.patient_id, "reason": reason}))
    return ValidatedCohort(entry, start, n, tuple(draws), tuple(excluded))


def cohort_hash(draws: Sequence[pop.PatientDraw]) -> str:
    """SHA-256 of the patient deviates, exactly as ``scripts/v2rl_audit_cohort.cohort_hash`` (and the Batch 0 golden)
    compute it."""
    h = hashlib.sha256()
    for d in draws:
        h.update(json.dumps([d.patient_id, d.spawn_key, sorted(d.z.items()), d.z_lesion, d.z_iov]).encode())
    return h.hexdigest()


@dataclass(frozen=True)
class HashCheck:
    index: int
    name: str
    registration: str
    registered: str
    computed: str
    patients_included: int
    excluded: int

    @property
    def ok(self) -> bool:
        return self.registered == self.computed


def verify_registered_hashes(root: str | Path) -> list[HashCheck]:
    """Recompute every cohort hash recorded in a registration file.

    Only the audit cohort (index 3) registered a hash of its patient deviates. The other cohorts recorded their
    index, name, size and (empty) exclusion lists; those are reproduced by drawing (see the tests)."""
    root = Path(root)
    reg = json.loads((root / AUDIT_REGISTRATION).read_text())["cohort"]
    if reg["master_seed"] != LEDGER_MASTER_SEED:
        raise CohortError(f"{AUDIT_REGISTRATION}: master seed {reg['master_seed']} != {LEDGER_MASTER_SEED}")
    c = draw_validated(reg["cohort_index"], reg["cohort_name"], reg["patients_drawn"])
    return [HashCheck(reg["cohort_index"], reg["cohort_name"], str(AUDIT_REGISTRATION),
                      reg["sha256_patient_deviates"], cohort_hash(c.patients), len(c.patients), len(c.excluded))]


# ------------------------------------------------------------------------------------------------ the document
_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|")
_NEXT = re.compile(r"Next free cohort index:\s*(\d+)")


def ledger_document_differences(text: str, ledger: Mapping[int, CohortEntry] = LEDGER) -> list[str]:
    """Differences between the ledger document's table (index, name, patients) and :data:`LEDGER`, and between the
    document's stated next free index and :func:`next_free_index`. Empty when they agree."""
    rows = {int(m.group(1)): (m.group(2), m.group(3)) for m in map(_ROW.match, text.splitlines()) if m}
    out = []
    for i in sorted(set(rows) | set(ledger)):
        if i not in rows:
            out.append(f"index {i} is in LEDGER but not in the document")
        elif i not in ledger:
            out.append(f"index {i} is in the document but not in LEDGER")
        elif rows[i] != (ledger[i].name, ledger[i].patients):
            out.append(f"index {i}: document {rows[i]} != LEDGER {(ledger[i].name, ledger[i].patients)}")
    m = _NEXT.search(text)
    if m is None:
        out.append("the document states no next free cohort index")
    elif int(m.group(1)) != next_free_index(ledger):
        out.append(f"document next free index {m.group(1)} != {next_free_index(ledger)}")
    return out
