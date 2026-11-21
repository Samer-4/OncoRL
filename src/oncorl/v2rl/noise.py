"""Observation noise and missingness (observation layer only; the simulator's dynamics are never perturbed).

Each *measured* quantity is perturbed at its source and every derived feature is recomputed from the perturbed
measurements, so dependencies are respected. For example, the tumour trend is the change between two noisy
scans, and the "lowest ANC since the last dose" is the minimum of noisy lab draws. Independent noise is never
injected into derived features.

Measurement models:

* **Tumour scan.** Each target lesion's observed diameter is true_LD × exp(σ_scan·ε), with ε ~ N(0, 1) i.i.d. per
  lesion. The observed SLD is the sum. This is the Krishnan 2021 residual-error structure (additive on log LD,
  SD 0.205, which defines the "medium" level).
* **ANC lab draw.** The observed value is true_ANC × exp(σ_anc·ε). Interim draws (days 7 and 14 of a course) may be
  missing with probability p_lab_missing. The pre-dose visit draw is never missing, because the label's mandatory
  pre-dose count must exist before dosing.
* **Scheduled scan.** It may be missing with probability p_scan_missing. The baseline scan is never missing.

Common random numbers: noise is indexed by *calendar day* (labs) and *scan index* (scans), not by the order of
measurements. Two policies evaluated on the same patient, configuration and noise seed therefore see the same
perturbation whenever they measure on the same day. This makes policy comparisons paired.

All levels except the anchor are PROPOSED research settings, not estimates of clinical measurement error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_DAYS = 400  # index range for per-day noise (episodes end at day 189)
MAX_SCANS = 8
MAX_LESIONS = 10


@dataclass(frozen=True)
class NoiseLevel:
    name: str
    scan_log_sd: float
    anc_log_sd: float
    p_lab_missing: float
    p_scan_missing: float
    note: str


NOISE_TABLE: dict[str, NoiseLevel] = {
    "clean": NoiseLevel("clean", 0.0, 0.0, 0.0, 0.0, "exact measurements, no missingness"),
    "low": NoiseLevel("low", 0.10, 0.10, 0.05, 0.0, "PROPOSED: half the published scan residual"),
    "medium": NoiseLevel(
        "medium", 0.205, 0.20, 0.10, 0.05,
        "scan SD = Krishnan 2021 residual error (published); ANC SD and missingness PROPOSED",
    ),
    "high": NoiseLevel("high", 0.41, 0.35, 0.25, 0.15, "PROPOSED: twice the published scan residual"),
}


class NoiseRealization:
    """Pre-drawn standard-normal and uniform variates for one (patient, configuration, replicate) episode."""

    def __init__(self, level: str, seed_sequence: np.random.SeedSequence):
        if level not in NOISE_TABLE:
            raise ValueError(f"unknown noise level {level!r}")
        self.level = NOISE_TABLE[level]
        rng = np.random.default_rng(seed_sequence)
        # Fixed draw order and sizes -> realisations do not depend on the noise level or on the policy.
        self._anc_eps = rng.standard_normal(MAX_DAYS)
        self._lab_u = rng.random(MAX_DAYS)
        self._scan_eps = rng.standard_normal((MAX_SCANS, MAX_LESIONS))
        self._scan_u = rng.random(MAX_SCANS)

    @staticmethod
    def _day_index(day: float) -> int:
        d = int(round(day))
        if abs(day - d) > 1e-6 or not 0 <= d < MAX_DAYS:
            raise ValueError(f"lab draws must fall on whole days in [0, {MAX_DAYS}); got {day}")
        return d

    def anc(self, true_anc: float, day: float, interim: bool) -> float | None:
        """Measured ANC on ``day``, or ``None`` if an interim draw is missing."""
        i = self._day_index(day)
        if interim and self._lab_u[i] < self.level.p_lab_missing:
            return None
        return float(true_anc * np.exp(self.level.anc_log_sd * self._anc_eps[i]))

    def scan(self, true_lesions: np.ndarray, scan_index: int) -> float | None:
        """Observed SLD at scheduled scan ``scan_index`` (0 = baseline, never missing), or ``None`` if missing."""
        if not 0 <= scan_index < MAX_SCANS:
            raise ValueError("scan index out of range")
        lesions = np.asarray(true_lesions, dtype=float)
        if lesions.size > MAX_LESIONS:
            raise ValueError("too many lesions")
        if scan_index > 0 and self._scan_u[scan_index] < self.level.p_scan_missing:
            return None
        return float(np.sum(lesions * np.exp(self.level.scan_log_sd * self._scan_eps[scan_index, : lesions.size])))


def noise_seed_sequence(master_seed: int, cohort_index: int, patient_index: int, config_index: int,
                        replicate: int) -> np.random.SeedSequence:
    """Noise stream keyed by (noise master seed, cohort, patient, ANC configuration, replicate).

    It is independent of the patient-generation seed (a different master seed) and of training seeds.
    """
    return np.random.SeedSequence(entropy=int(master_seed),
                                  spawn_key=(int(cohort_index), int(patient_index), int(config_index), int(replicate)))
