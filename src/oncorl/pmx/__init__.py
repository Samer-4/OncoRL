"""OncoRL v2: a research-only pharmacometric docetaxel simulator (Architecture A).

* **Not clinically validated.** It combines published models (Ozawa 2007 PK; Friberg-type ANC models
  with Hansson 2010, Friberg 2002, Kloft 2006 or Ozawa 2007 parameters; Krishnan 2021 lesion TGI) through
  integration assumptions that have never been validated jointly. See ``docs/pharmacometric_v2.md``.
* **Independent of the original benchmark.** The historical AhnChemoEnv benchmark lives in
  ``oncorl.envs`` and is not imported or modified here.
* **No immune dynamics,** and no relabelling of marrow progenitors as Ahn's healthy-cell population:
  signals ``I`` and ``N`` are reported as unavailable (NaN).
"""

from oncorl.pmx.anc import FribergANC
from oncorl.pmx.cycle import CycleConfig, TreatmentCycleInterface
from oncorl.pmx.parameters import ANC_PARAMETER_SETS, KRISHNAN_2021, OZAWA_2007_PK
from oncorl.pmx.pk import ThreeCompartmentPK
from oncorl.pmx.population import (
    IndividualParameters,
    InvalidDrawError,
    PatientDraw,
    build_cohort,
    build_cohorts,
    draw_patient,
    individualize,
)
from oncorl.pmx.provenance import Param, Status
from oncorl.pmx.reference import reference_solution
from oncorl.pmx.signals import (
    ENCODED_OBSERVATION_SIZE,
    SIGNAL_KEYS,
    SIGNAL_SPEC,
    UNAVAILABLE_SIGNALS,
    encode_observation,
    signal_vector,
)
from oncorl.pmx.simulator import IntervalRecord, PharmacometricSimulator, SimulatorConfig
from oncorl.pmx.tumor import KrishnanTGI

__all__ = [
    "ANC_PARAMETER_SETS",
    "ENCODED_OBSERVATION_SIZE",
    "encode_observation",
    "KRISHNAN_2021",
    "OZAWA_2007_PK",
    "SIGNAL_KEYS",
    "SIGNAL_SPEC",
    "UNAVAILABLE_SIGNALS",
    "CycleConfig",
    "IndividualParameters",
    "InvalidDrawError",
    "PatientDraw",
    "build_cohort",
    "build_cohorts",
    "draw_patient",
    "individualize",
    "FribergANC",
    "IntervalRecord",
    "KrishnanTGI",
    "Param",
    "PharmacometricSimulator",
    "SimulatorConfig",
    "Status",
    "ThreeCompartmentPK",
    "TreatmentCycleInterface",
    "reference_solution",
    "signal_vector",
]
