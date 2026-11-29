"""Patient sets of the Bayesian-informed lexicographic TD3 study (research only; simulated patients).

Every set comes from a registered cohort of ``docs/research/cohort_ledger.md``. Nothing here can reach the ledger's
``test`` cohort (index 2), which RL code never builds, or the external benchmark's examined held-out cohort (index 11).

=============  ==========================================  ===========================================================
set            patients                                    use
=============  ==========================================  ===========================================================
``train``      train cohort (index 0), sampled per run     agent training (``TrainSampler``); filter prior 500-749
``tune``       train 0-199 x 4 ANC models                  dense rule-frontier tuning (training patients only)
``selection``  validation 0-24 x 4 ANC models              checkpoint selection (training noise condition)
``dev``        validation 25-99 x 4 ANC models             development: smoke checks, frontier coverage check
``validation`` validation 100-199 x 4 ANC models           validation analysis (secondary; reused across studies)
``test``       ``bayes_lex_test`` (index 12),              one-shot confirmatory evaluation after the freeze manifest
               patients 0-199 x 4 ANC models               exists (:func:`test_keys` refuses otherwise)
=============  ==========================================  ===========================================================
"""

from __future__ import annotations

import json
from pathlib import Path

from oncorl.v2rl import cohorts as C
from oncorl.v2rl.config import Experiment
from oncorl.v2rl.data import EpisodeKey, train_keys, validation_keys

TEST_INDEX = 12
TEST_NAME = "bayes_lex_test"
TEST_N = 200
STUDY = Path("results/studies/bayes_lex")
FREEZE = STUDY / "test" / "preregistration.json"
TUNE_PATIENTS = (0, 200)

SETS = ("tune", "selection", "dev", "validation", "test")


class FreezeError(RuntimeError):
    """The test cohort was requested before the protocol was frozen."""


def test_draws():
    """Validated draws of the test cohort (exclusions explicit, never resampled)."""
    return C.draw_validated(TEST_INDEX, TEST_NAME, TEST_N)


def test_keys(exp: Experiment, noise: str, *, freeze_file: Path = FREEZE) -> list[EpisodeKey]:
    """Episode keys of the test cohort. Refuses unless the pre-registration (freeze manifest) exists and matches."""
    if not Path(freeze_file).exists():
        raise FreezeError(f"{freeze_file} does not exist: the test cohort is evaluated only after every configuration "
                          "and checkpoint has been frozen (`bayeslex test-register`)")
    reg = json.loads(Path(freeze_file).read_text())
    vc = test_draws()
    if reg["cohort"]["sha256_patient_deviates"] != C.cohort_hash(vc.patients):
        raise FreezeError("test cohort hash differs from its registration")
    return [EpisodeKey(d, k, noise, 0) for d in vc.patients for k in exp.env.anc_sets]


def keys(exp: Experiment, name: str, noise: str, *, n_patients: int | None = None) -> list[EpisodeKey]:
    """Episode keys (patient-major, ANC-model-minor) of a named set. ``n_patients`` truncates (smoke only)."""
    if name == "tune":
        out = train_keys(exp, TUNE_PATIENTS[0], TUNE_PATIENTS[1] - TUNE_PATIENTS[0], noise, replicate=0)
    elif name == "selection":
        out = validation_keys(exp, 0, exp.train.selection_patients, noise, replicate=0)
    elif name == "dev":
        out = validation_keys(exp, 25, 75, noise, exp.eval.noise_replicate)
    elif name == "validation":
        out = validation_keys(exp, exp.eval.report_patient_start, exp.eval.report_patients, noise,
                              exp.eval.noise_replicate)
    elif name == "test":
        out = test_keys(exp, noise)
    else:
        raise ValueError(f"unknown patient set {name!r}; choose from {SETS}")
    if n_patients is not None:
        out = out[: n_patients * len(exp.env.anc_sets)]
    return out
