"""The 11 candidate signals, with an explicit validity status for each.

Statuses:

* ``valid`` -- a state or output of a published model in this simulator.
* ``derived`` -- computed from valid quantities by a definition chosen by OncoRL v2.
* ``bookkeeping`` -- a counter or clock (no biology).
* ``substitute`` -- a different quantity from the AhnChemoEnv signal of the same name; flagged.
* ``unavailable`` -- no valid counterpart. The value is NaN and the mask is False. Nothing is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SignalSpec:
    key: str
    group: str
    unit: str
    status: str
    definition: str
    note: str = ""


SIGNAL_SPEC: tuple[SignalSpec, ...] = (
    SignalSpec(
        "T", "oncology", "mm", "valid",
        "Sum of diameters of the simulated target lesions at the most recent scan (Krishnan 2021 lesion model).",
        "Not AhnChemoEnv's normalised tumour-cell count. Updated only at scans (AVADO schedule).",
    ),
    SignalSpec(
        "dT_dt", "oncology", "mm/day", "derived",
        "(T at latest scan - T at previous scan) / days between them.",
        "NaN until two scans exist. Definition proposed by OncoRL v2.",
    ),
    SignalSpec(
        "I", "oncology", "-", "unavailable",
        "None. No published docetaxel immune-cell model exists among the sources used.",
        "Always NaN (masked). Immune dynamics are deliberately not invented.",
    ),
    SignalSpec(
        "R", "oncology", "-", "valid",
        "Krishnan 2021 resistance factor exp(-lambda * time since first dose).",
        "NaN before the first dose. Uses the simulated patient's lambda, which is not clinically observable.",
    ),
    SignalSpec(
        "days_since_scan", "oncology", "day", "bookkeeping", "Days since the most recent scan (baseline at t=0)."
    ),
    SignalSpec(
        "ANC", "toxicity", "1e9/L", "valid",
        "Circulating neutrophils of the Friberg-type model (selected published parameter set).",
        "Noise-free model value, available every interval. That is more frequent than clinical sampling.",
    ),
    SignalSpec(
        "N", "toxicity", "-", "unavailable",
        "None. AhnChemoEnv's normalised healthy-cell population has no counterpart in this simulator.",
        "Always NaN (masked). Marrow progenitors (Prol) are NOT relabelled as N.",
    ),
    SignalSpec(
        "B", "toxicity", "mg/L", "substitute",
        "Total plasma docetaxel concentration from the Ozawa 2007 three-compartment PK.",
        "A different quantity, in different units, from AhnChemoEnv's normalised drug variable B.",
    ),
    SignalSpec("cumulative_dose", "toxicity", "mg/m2", "bookkeeping", "Sum of administered doses."),
    SignalSpec(
        "cumulative_auc", "toxicity", "mg*h/L", "derived",
        "Integral of the plasma concentration since t=0 (exact, from the linear PK solution).",
    ),
    SignalSpec(
        "days_since_dose", "toxicity", "day", "bookkeeping",
        "Days since the start of the most recent infusion.", "NaN before the first dose.",
    ),
)

SIGNAL_KEYS: tuple[str, ...] = tuple(s.key for s in SIGNAL_SPEC)
UNAVAILABLE_SIGNALS: tuple[str, ...] = tuple(s.key for s in SIGNAL_SPEC if s.status == "unavailable")


def signal_vector(signals: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, mask)`` in ``SIGNAL_KEYS`` order. ``mask`` is True where a value is available.

    ``values`` may contain NaN (unavailable signals). **Do not feed it to a learning agent; use
    ``encode_observation``.**
    """
    if set(signals) != set(SIGNAL_KEYS):
        raise KeyError(f"signals must have exactly the keys {SIGNAL_KEYS}")
    values = np.array([float(signals[k]) for k in SIGNAL_KEYS], dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("infinite signal value: " + ", ".join(np.array(SIGNAL_KEYS)[np.isinf(values)]))
    return values, np.isfinite(values)


#: Length of the agent-safe observation produced by ``encode_observation``.
ENCODED_OBSERVATION_SIZE = 2 * len(SIGNAL_KEYS)


def encode_observation(signals: dict[str, float], fill_value: float = 0.0) -> np.ndarray:
    """Agent-safe observation, guaranteed finite.

    It contains the 11 signal values with unavailable entries (NaN) replaced by ``fill_value``, followed by
    the 11 availability flags (1.0 available, 0.0 unavailable). An unavailable signal therefore always
    arrives with an explicit flag and never as a silent NaN. Raises on infinite values or unknown keys.
    """
    if not np.isfinite(fill_value):
        raise ValueError("fill_value must be finite")
    values, mask = signal_vector(signals)
    obs = np.concatenate([np.where(mask, values, fill_value), mask.astype(np.float64)])
    if not np.isfinite(obs).all():  # defensive; unreachable given the checks above
        raise RuntimeError("non-finite value in encoded observation")
    return obs
