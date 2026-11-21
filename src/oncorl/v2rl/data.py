"""Cohorts, episode sampling and the three independent seed streams.

There are three independent seed streams:

* **Patients:** ``oncorl.pmx.population`` cohorts from ``cohort_master_seed`` (train 1000 / validation 200 / test
  200). The test cohort is never built by this package.
* **Training randomness:** network initialisation, exploration, replay sampling and the episode sampler are all
  derived from the run seed.
* **Observation noise:** ``NoiseSpec.master_seed``, keyed by (cohort, patient, ANC configuration, replicate), via
  ``noise.noise_seed_sequence``.

Validation patients ``0 .. selection_patients-1`` select checkpoints. Patients
``report_patient_start .. +report_patients-1`` report results. The two sets are disjoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from oncorl.pmx import population as pop
from oncorl.v2rl.config import Experiment
from oncorl.v2rl.env import CONFIG_INDEX
from oncorl.v2rl.noise import NoiseRealization, noise_seed_sequence

TRAIN_SIZE = 1000
VALIDATION_SIZE = 200


@lru_cache(maxsize=4)
def cohort(name: str, master_seed: int) -> tuple[pop.PatientDraw, ...]:
    if name not in ("train", "validation"):
        raise ValueError("the RL pipeline only builds the train and validation cohorts (never 'test')")
    size = TRAIN_SIZE if name == "train" else VALIDATION_SIZE
    c = pop.build_cohort(name, size, master_seed=master_seed)
    if c.excluded:
        raise RuntimeError(f"{len(c.excluded)} excluded draws in {name}; handle explicitly before RL use")
    return tuple(c.draws)


@dataclass(frozen=True)
class EpisodeKey:
    draw: pop.PatientDraw
    anc_set: str
    noise_level: str
    replicate: int

    def noise(self, master_seed: int) -> NoiseRealization:
        ci, pi = self.draw.spawn_key
        return NoiseRealization(self.noise_level,
                                noise_seed_sequence(master_seed, ci, pi, CONFIG_INDEX[self.anc_set], self.replicate))


class TrainSampler:
    """Uniform over training patients and enabled ANC configurations. Reproducible and resumable."""

    def __init__(self, exp: Experiment, seed: int):
        self.exp = exp
        self.draws = cohort("train", exp.cohort_master_seed)
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(11,)))
        self.seed = int(seed)

    def sample(self, episode: int) -> EpisodeKey:
        i = int(self.rng.integers(len(self.draws)))
        k = self.exp.env.anc_sets[int(self.rng.integers(len(self.exp.env.anc_sets)))]
        # replicate keyed by run seed and episode -> fresh noise every episode, disjoint across runs
        return EpisodeKey(self.draws[i], k, self.exp.noise.level, replicate=1_000_000 * (self.seed + 1) + episode)

    def state(self) -> dict:
        return self.rng.bit_generator.state

    def set_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state


def validation_keys(exp: Experiment, start: int, n: int, noise_level: str, replicate: int = 0) -> list[EpisodeKey]:
    draws = cohort("validation", exp.cohort_master_seed)[start: start + n]
    if len(draws) != n:
        raise ValueError("not enough validation patients")
    return [EpisodeKey(d, k, noise_level, replicate) for d in draws for k in exp.env.anc_sets]


def selection_keys(exp: Experiment) -> list[EpisodeKey]:
    return validation_keys(exp, 0, exp.train.selection_patients, exp.noise.level, replicate=0)


def report_keys(exp: Experiment, noise_level: str) -> list[EpisodeKey]:
    return validation_keys(exp, exp.eval.report_patient_start, exp.eval.report_patients, noise_level,
                           exp.eval.noise_replicate)


def train_keys(exp: Experiment, start: int, n: int, noise_level: str, replicate: int = 0) -> list[EpisodeKey]:
    """Training-cohort episodes for tuning rule-based baselines (never validation-report or test patients)."""
    draws = cohort("train", exp.cohort_master_seed)[start: start + n]
    if len(draws) != n:
        raise ValueError("not enough training patients")
    return [EpisodeKey(d, k, noise_level, replicate) for d in draws for k in exp.env.anc_sets]
