"""Patient sets of the external literature benchmark (research only; simulated patients).

Every set is built from the registered cohorts of ``docs/research/cohort_ledger.md``; nothing here can reach the
held-out ``test`` cohort (index 2), which RL code never builds.

=============  ==========================================  ===========================================================
set            patients                                    use
=============  ==========================================  ===========================================================
``train``      train cohort (index 0), sampled per run     training of learned competitors (``TrainSampler``)
``tune``       train 0-99 x 4 ANC models                   rule tuning (historical) and planner hyper-parameters
``selection``  validation 0-24 x 4 ANC models              checkpoint selection (training noise condition)
``dev``        validation 25-99 x 4 ANC models             Stage 2 screening / pilot diagnostics only
``validation`` validation 100-199 x 4 ANC models           Stage 3 validation analysis (reused across studies)
``heldout``    ``external_benchmark_test`` (index 11),     Stage 4: one-shot evaluation after the freeze manifest
               patients 0-199 x 4 ANC models               exists (:func:`heldout_keys` refuses otherwise)
=============  ==========================================  ===========================================================
"""

from __future__ import annotations

import json
from pathlib import Path

from oncorl.v2rl import cohorts as C
from oncorl.v2rl.config import Experiment
from oncorl.v2rl.data import EpisodeKey, train_keys, validation_keys

HELDOUT_INDEX = 11
HELDOUT_NAME = "external_benchmark_test"
HELDOUT_N = 200
STUDY = Path("results/studies/external_benchmark")
FREEZE = STUDY / "heldout" / "preregistration.json"

SETS = ("tune", "selection", "dev", "validation", "heldout")


class FreezeError(RuntimeError):
    """The held-out cohort was requested before the protocol was frozen."""


def heldout_draws():
    """Validated draws of the held-out benchmark cohort (exclusions explicit, never resampled)."""
    return C.draw_validated(HELDOUT_INDEX, HELDOUT_NAME, HELDOUT_N)


def heldout_keys(exp: Experiment, noise: str, *, freeze_file: Path = FREEZE) -> list[EpisodeKey]:
    """Episode keys of the held-out cohort. Refuses unless the pre-registration (freeze manifest) exists."""
    if not Path(freeze_file).exists():
        raise FreezeError(f"{freeze_file} does not exist: the held-out cohort is evaluated only after every "
                          "configuration and checkpoint has been frozen (`extbench heldout register`)")
    reg = json.loads(Path(freeze_file).read_text())
    vc = heldout_draws()
    got = C.cohort_hash(vc.patients)
    if reg["cohort"]["sha256_patient_deviates"] != got:
        raise FreezeError("held-out cohort hash differs from its registration")
    return [EpisodeKey(d, k, noise, 0) for d in vc.patients for k in exp.env.anc_sets]


def keys(exp: Experiment, name: str, noise: str, *, n_patients: int | None = None) -> list[EpisodeKey]:
    """Episode keys (patient-major, ANC-model-minor) of a named set. ``n_patients`` truncates (pilots only)."""
    if name == "tune":
        out = train_keys(exp, 0, 100, noise, replicate=0)
    elif name == "selection":
        out = validation_keys(exp, 0, exp.train.selection_patients, noise, replicate=0)
    elif name == "dev":
        out = validation_keys(exp, 25, 75, noise, exp.eval.noise_replicate)
    elif name == "validation":
        out = validation_keys(exp, exp.eval.report_patient_start, exp.eval.report_patients, noise,
                              exp.eval.noise_replicate)
    elif name == "heldout":
        out = heldout_keys(exp, noise)
    else:
        raise ValueError(f"unknown patient set {name!r}; choose from {SETS}")
    if n_patients is not None:
        out = out[: n_patients * len(exp.env.anc_sets)]
    return out


#: the historical source name of each set whose stored evaluations can be reused (identical keys and noise)
HISTORICAL_SOURCE = {"dev": "confirm", "validation": "report"}
