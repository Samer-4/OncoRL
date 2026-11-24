# Reproducibility guide

> **Simulation only.** Reproducing these experiments reproduces simulator outputs. It does not produce clinical
> evidence.

**The short version.** From a clean clone you can install the environment, run the test suite, run the simulators and
baselines, and retrain any reported agent from scratch. You **cannot** recompute the reported v2 statistics without the
trained checkpoints and per-episode evaluation tables. The ten tests that need them are skipped. Those artifacts are
gitignored and **not currently publicly available** (§6).

## Status labels

| label | meaning |
|---|---|
| **Verified** | Run successfully on 2026-11-20 against tag `v2rl-snapshot-2026-11-20`, on Apple M1 (8 cores, CPU only), macOS 14.3, Python 3.10.20, packages exactly as `requirements-lock.txt`. Outputs were written to a scratch directory. |
| **Verified (Phase 2)** | Same machine and environment, run on branch `phase2-refactor` on 2026-11-20 or 2026-11-21 at the commit named in the row. |
| **Inferred** | Expected to work from reading the source code and the study reports, but not run during documentation. |
| **Not available** | Needs artifacts that are not published. |

## 1. Install

```bash
git clone https://github.com/Samer-4/OncoRL.git && cd OncoRL
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt && uv pip install -e . --no-deps
```

- **Where the v2 work lives.** The v2 simulator, RL pipeline and documentation are on branch `oncorl-v2-pmx` (tag
  `v2rl-snapshot-2026-11-20`). At the time of writing that branch exists only locally and has not been published to
  GitHub; the public `main` branch contains the v1 benchmark.
- **Python 3.10 is required.** DTRGym 0.1.0 declares `python_requires == 3.10.*`.
- The lock installs DTRGym from a pinned GitHub commit, so the install needs network access to GitHub. Why each pin
  exists: `docs/upstream_environment.md`.
- **Status:** the installed research environment was verified to match `requirements-lock.txt` exactly, package for
  package. The commands themselves are those documented in `docs/v1_ahn_benchmark.md` §2 and were not re-run from an
  empty environment.
- The showcase uses its own environment. See `showcase/README.md` ("Run, test and check locally").

## 2. Tests

| command | status | result |
|---|---|---|
| `python -m pytest -q` (working copy with all 937 artifacts present) | Verified (Phase 2) | after Batch 0 (`a9cab91`): **484 passed**. After Batch 1 (tests as of `d90936e`): **565 passed**. After Batch 2: **754 passed**. After Batch 3: **854 passed**. After Batch 4: **908 passed**. After Batch 5: **1018 passed**. After Batch 6A: **1123 passed**. After Batch 7: **1238 passed**. |
| `python -m pytest -q` in a fresh clone (no artifacts) | Verified (Phase 2) | after Batch 0: **474 passed, 10 skipped**. After Batch 1: **555 passed, 10 skipped**. After Batch 2: **741 passed, 13 skipped**. After Batch 3: **838 passed, 16 skipped**. After Batch 4: **892 passed, 16 skipped**. After Batch 5: **1000 passed, 18 skipped**. After Batch 7 (with 6A): **1217 passed, 21 skipped**. The skips are the `requires_artifacts` tests listed below. |
| `python -m pytest -q` at tag `v2rl-snapshot-2026-11-20` | Verified | 344 passed with artifacts. In a fresh clone, 337 passed and 7 **failed** with `FileNotFoundError`; Phase 2 Batch 0 made them skip instead. |
| `python -m pytest -q tests/test_pmx_*.py` (simulator only) | Inferred | subset of the verified run |
| `cd showcase/huggingface_space && ../.venv/bin/python -m pytest -q tests` | Verified | 32 passed (showcase environment) |

**These counts are observations, not guarantees.** They hold for the verified environment and the commits named.
They change whenever tests are added, and on other platforms the exact-only golden comparisons are skipped (see
"Golden regression tests" below). A full run takes several minutes; the slowest tests are marked `slow`.

**The `requires_artifacts` marker.** A test that needs gitignored files declares them with
`@pytest.mark.requires_artifacts("path", ...)` (`tests/conftest.py`). Before the test runs:

- if any declared file is **absent**, the test is **skipped**, and the skip reason names the files;
- if a declared file is **present but its SHA-256 differs** from `ARTIFACTS.sha256`, the test **fails**. A corrupted
  artifact is never silently skipped.

Three integrity tests in `tests/test_frozen_files.py` also need artifacts:

- the ten pinned checkpoints, declared as paths;
- the gitignored part of the 779-file manifest;
- every file in `ARTIFACTS.sha256`.

The last two carry the marker without paths and check availability themselves. They first verify every file that is
present, then skip only if some are absent. These three tests and the seven below make up the ten skips of a fresh
clone before Batch 2. Batch 2 adds three more, which compare the canonical statistics with saved report tables and need
the gitignored evaluation tables of the bounded, structured and pilot studies
(`tests/test_v2rl_stats_saved_outputs.py`; [statistics guide](statistics.md) §3). Batch 3 adds three more, which
reproduce saved evaluation rows from the gitignored checkpoints and tables (`tests/test_v2rl_evaluation_saved.py`;
[evaluation guide](evaluation.md) §3). Batch 5 adds two more, which compare the canonical diagnostics with the scripts
on trained research checkpoints (`tests/test_v2rl_diagnostics_critic_probe.py`,
`tests/test_v2rl_diagnostics_counterfactual.py`; [diagnostics guide](diagnostics.md)). Batch 6A adds two, which load
research checkpoints through the agent registry (`tests/test_v2rl_agents.py`; [agent guide](agents.md) §7), and
Batch 7 adds one, which validates the example studies with their checkpoints (`tests/test_v2rl_studies.py`;
[study guide](studies.md) §9).

The seven research tests that need unavailable artifacts load `results/v2rl/pilot/td3_clean_k10/seed_0/best.pt` or
`results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/best.pt`:

- `tests/test_v2rl_offline_critic.py::test_snapshot_restore_equals_full_replay`
- `tests/test_v2rl_offline_critic_diff.py::test_bellman_targets_equal_learners_own_update_target`
- `tests/test_v2rl_structured_critic.py::test_decomposition_value_at_reference_and_differences_from_head_only`
- `tests/test_v2rl_structured_critic.py::test_action_gradient_is_analytic_and_independent_of_the_value_network`
- `tests/test_v2rl_structured_critic.py::test_gradient_flow_to_both_parts_and_no_imposed_sign`
- `tests/test_v2rl_structured_critic.py::test_inputs_are_the_policy_observation_layout_only`
- `tests/test_v2rl_structured_online.py::test_counterfactual_helpers_equal_the_validated_offline_versions`

**Golden regression tests.** `tests/test_golden_*.py` recompute recorded cases and compare them with fixtures in
`tests/data/golden/`: learner updates, training traces, rule policies, evaluation, statistics and cohorts. The fixtures
come from the unmodified implementation. `metadata.json` records the platform they were generated on.

- **Exact mode.** If OS, machine, Python, PyTorch, NumPy, SciPy and pandas all match `metadata.json` (macOS 14.3
  arm64, Python 3.10.20, PyTorch 2.1.2, NumPy 1.25.2, SciPy 1.11.1, pandas 2.0.3), every comparison is exact.
- **Portable mode** applies automatically on any other platform. Simulator, statistics and learner outputs are
  compared within numerical tolerances, and training traces get behavioural checks. Those traces are chaotic under
  floating-point differences, so the exact trace and cohort-hash comparisons are skipped. On the verified machine,
  `ONCORL_GOLDEN_PORTABLE=1 python -m pytest -q tests/test_golden_*.py` forces portable mode: 105 passed, 9 skipped.
  Expect those 9 extra skips on other platforms.

`ruff check scripts src tests` reports 55 pre-existing style findings. They are left unfixed because three are in the
hash-frozen `src/oncorl/v2rl/learners.py` ([`docs/research/integrity.md`](../research/integrity.md) §4).

## 3. Simulator checks

| command | status | notes |
|---|---|---|
| `python scripts/check_env.py` | Verified (10 s) | v1: provenance plus reset/step on all six upstream variants ("6/6 environment variants passed") |
| `python scripts/pmx_validation_report.py --out <scratch>` | Verified (about 4 min) | v2: PK/ANC/tumour numerical checks; it also runs the full test suite. Regenerated tables matched the committed `results/pmx_v2/` to floating-point precision (max relative difference 1.4×10⁻⁸, timing columns excluded). The report labels every non-pmx test, including the v2 RL tests, as "Original AhnChemoEnv benchmark tests". |
| `python scripts/pmx_population_report.py --out <scratch>` | Inferred | builds the train/validation/test cohorts and simulates the test cohort under a fixed regimen |

**Always pass `--out <scratch>`.** Both pmx report scripts default to writing into the tracked `results/pmx_v2/`.

## 4. Baseline evaluations

| command | status | notes |
|---|---|---|
| `python scripts/run_baselines.py --config configs/ahn_setting3.yaml --output-dir <scratch>` | Verified with `--smoke` (7 s) | v1 baselines on held-out patients; the full run takes about 1 minute per setting (`docs/v1_ahn_benchmark.md` §4) |
| `python scripts/v2rl_evaluate.py --config configs/v2rl/pilot.yaml --out <scratch> --workers 8` | Verified with `configs/v2rl/smoke.yaml` (12 s); full command inferred | with no `--runs` it evaluates only the reference baselines (fixed doses, `two_draw_reduction`, `nadir_guided`) on validation patients 100–199 × 4 ANC models, clean and medium noise |
| `python scripts/v2rl_coordinated.py evaluate --part rules --runs placeholder/seed_0 --out <scratch> --limit 1` | Verified (6 s) | evaluates the 12 tuned rules plus 4 references. **`--runs` is required even with `--part rules`**: a placeholder works, and omitting it exits with an error. Remove `--limit` for the full patient sets. |
| `python -m oncorl.v2rl.evaluation run --config configs/v2rl/pilot.yaml --tuned-rules results/v2rl/study_k10/tuned_baselines.json --reference-rules --limit 1 --out <scratch>` | Verified (Phase 2, 15 s with `--workers 4`) | canonical evaluator (Batch 3): the same rule evaluation with no placeholder; its `episodes.csv` is byte-identical to the historical command's ([evaluation guide](evaluation.md)) |

## 5. Smoke and full training runs

| command | status | notes |
|---|---|---|
| `python scripts/run_baselines.py`, `train_td3.py`, `evaluate.py` with `--config configs/ahn_setting1.yaml --smoke --output-dir <scratch>` | Verified (about 20 s in total) | v1 end-to-end smoke chain |
| `python scripts/v2rl_train.py --config configs/v2rl/smoke.yaml --seed 0 --set output_dir=<scratch>` | Verified (7 s) | v2 end-to-end smoke training |
| `bash scripts/reproduce_all.sh` | Inferred | full v1 reproduction, measured at 2 h 16 min on 8 cores (`docs/v1_ahn_benchmark.md` §5). **It overwrites the tracked `results/ahn_setting*`**, so run it in a separate clone. |
| `python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0 --set output_dir=<scratch>` | Inferred | retrains TD3 arm A1, seed 0 (run name `td3_clean_k10`). Each run is single-threaded and took about 35–41 minutes when several ran in parallel (`train_summary.json` wall time; `docs/v2_rl_pilot_report.md` §1). |
| `python scripts/v2rl_train.py --config configs/v2rl/coordinated_k10.yaml --seed 0 --set output_dir=<scratch>` | Inferred | coordinated MATD3 (C1) |
| `python scripts/v2rl_train.py --config configs/v2rl/structured_td3_k10.yaml --seed 0 --run-name td3s_clean_k10 --set output_dir=<scratch>` | Inferred | TD3 with the structured critic (A2); about 2.1× the simulation of a standard run |

**Never run v2 training without `--set output_dir=<scratch>` in a working copy that holds the original runs.**
`train()` empties existing `episodes.csv`, `updates.csv` and `selection.csv` in its run directory, and overwrites
`best.pt` and `last.pt` (`src/oncorl/v2rl/train.py`). The shell launchers in `scripts/` write to the original
directories by design.

**Determinism.** Training is deterministic on CPU for a given seed and software stack. The engineering audit reports
that the original TD3 and coordinated runs reproduce value by value from their saved configs (130 episodes), and that
saved evaluations reproduce to CSV rounding (`docs/v2_rl_engineering_audit.md`, "Verified correct"). Bit-for-bit
equality across platforms or library versions is not expected. The per-study shell launchers
(`scripts/v2rl_*_k10.sh`, `scripts/v2rl_structured_online.sh`) record the exact training invocations, and every run
directory stores its resolved `config.yaml`.

### Run provenance (`run_metadata.json`)

Implemented 2026-11-20 (Phase 2 Batch 1). Every run directory created by `scripts/v2rl_train.py` also receives
`run_metadata.json`, schema `oncorl.run-metadata/1`. Each invocation records one session. A fresh run starts a new
record, as it also rewrites the other outputs; a `--resume` run appends to the existing one. A session holds:

- the provenance record (`oncorl.provenance/1`): git commit, branch, `git describe`, dirty state (changed tracked
  paths and an untracked-file count), Python, OS and machine, versions of the relevant packages, the SHA-256 of the
  configuration file and of the training source files (the script, `seeding.py`, and the `v2rl`, `pmx` and `agents`
  packages), the SHA-256 of the effective configuration after `--set` overrides, the command, and a UTC timestamp;
- start and finish times, and the SHA-256 and size of every output file as left on disk.

Guarantees, and how they were checked:

- **Additive.** The record is collected before training without using random numbers, and written after it. The
  smoke run was compared with provenance, with `--no-provenance`, and with the original script. `config.yaml`,
  `selection.csv`, `updates.csv`, `trainer_state.json`, `best.pt` and `last.pt` were byte-identical in all three.
  `episodes.csv` was identical apart from its wall-clock `elapsed_s` column, the replay-buffer arrays were identical,
  and `train_summary.json` was identical apart from `wall_s` and `run_dir`. `tests/test_v2rl_train_provenance.py`
  repeats this check.
- **Complete or nothing.** If any part cannot be collected, for example outside a git checkout, the script exits
  before training with an error naming the problem. `--no-provenance` trains exactly as before, without the file.
- **Privacy.** Paths inside the repository are recorded relative to its root. Paths outside it are recorded by file
  name only, the home directory is shown as `~`, and no user or host names are recorded.
- Runs made before 2026-11-20, including every reported study run, have no `run_metadata.json`. Their record is the
  saved `config.yaml`, the study reports and the registered hashes.

A stand-alone record for any files and configuration (the CLI hashes the YAML as loaded, without training defaults):

```bash
python -m oncorl.provenance --config configs/v2rl/smoke.yaml --out <scratch>/provenance.json
python -m oncorl.provenance --file <path> --file <path>     # prints to stdout; exit 2 if incomplete
```

## 6. Checkpoints and other artifacts

`ARTIFACTS.sha256` lists every gitignored research artifact: **937 files, 1.59 GB**. They exist on the author's machine
and in a local backup, but **are not publicly hosted** (the hosting decision is pending).

| category | files | size |
|---|---|---|
| v2 run checkpoints (`best.pt`, `last.pt`; 80 runs) | 160 | 662 MB |
| v2 evaluation tables (`episodes.csv`, `visits.csv.gz` under `eval*/` and `study_k10/`) | 34 | 281 MB |
| v1 checkpoints (incl. smoke and `_pilot` runs) | 62 | 190 MB |
| replay buffers (`last_buffer*.npz`) | 90 | 174 MB |
| per-update / per-episode training logs | 164 | 137 MB |
| offline critic checkpoints | 80 | 45 MB |
| evaluation observation arrays (`obs_*.npz`) | 32 | 41 MB |
| v1 trajectory archives, scratch runs, screenshots, other logs | 315 | 63 MB |

**What needs artifacts:**

| task | needs |
|---|---|
| recompute report statistics (`scripts/v2rl_*_report.py`, `scripts/v2rl_bounded_stats.py`) | v2 evaluation tables, which later studies merge with earlier ones |
| diagnostics on trained agents (`scripts/v2rl_audit.py`, `v2rl_coordinated.py probe`, `v2rl_nstep.py calibrate`) | v2 checkpoints and evaluation tables |
| the 7 research tests in §2 (skipped without them) | two `best.pt` files |
| the 779-file baseline manifest check | the files it lists |

The one-shot audit-cohort and canary episode tables **are** in git, because by design they cannot be regenerated.

### Artifact commands

`python -m oncorl.artifacts` (Phase 2 Batch 1) uses `ARTIFACTS.sha256` as the authoritative list of files and hashes.

| command | status | what it does |
|---|---|---|
| `python -m oncorl.artifacts status` | Verified (Phase 2, `d90936e`): 937 listed, 937 matching | Puts every listed artifact in one of four groups: **matching**; **missing**; **corrupted**, meaning present with a different SHA-256; or **unsafe**, meaning a symbolic link, under a symlinked directory, or not a regular file. Add `--show missing` (or `corrupted`, `unsafe`, `matching`) to list files, or `--json` for machine-readable output. |
| `python -m oncorl.artifacts verify` | Verified (Phase 2): `verify: OK` | Same check. Exits 1 if anything is corrupted or unsafe, and with `--require-all` also if anything is missing. Exits 2 if the manifest is malformed. |
| `python -m oncorl.artifacts fetch --bundle NAME --source FILE` | Implemented and tested with local test bundles only. No real bundle exists. | Installs one bundle listed in `artifacts/bundles.json` from a local `tar.gz` archive (`--dry-run` verifies without placing). |

**What `fetch` checks**, in order, before anything is placed:

1. The archive's SHA-256 and size match the registry, which catches partial downloads and corruption.
2. Destinations: no symlinked path component, and no existing file with different content. Identical existing files
   are reported as already present. A conflict aborts the fetch before extraction.
3. Members: each must be a regular file with a normalised relative path, listed in the bundle entry and in
   `ARTIFACTS.sha256`. Absolute paths, `..`, duplicates, unexpected or missing members, symlinks, hard links and
   devices are rejected.
4. Each member is extracted to a staging directory inside the repository, and must match its SHA-256 in
   `ARTIFACTS.sha256`.
5. Only then are files placed, by hard link, which never overwrites an existing file. The staging directory is
   always removed.

**Not implemented: remote hosting.** `artifacts/bundles.json` (schema `oncorl.artifact-bundles/1`) lists **no bundles
and no download URLs**. `fetch` never accesses the network. Without `--source`, or given a URL, it refuses and exits 1.
How and where the artifacts will be hosted is still undecided. Until then the artifacts cannot be obtained from this
repository.

**Verifying artifacts** once they are obtained:

```bash
python -m oncorl.artifacts verify --require-all
shasum -a 256 -c --quiet ARTIFACTS.sha256     # equivalent manual check
```

## 7. Pitfalls checklist

- Use a scratch output directory for every command that writes results (§3–§5).
- `scripts/v2rl_coordinated.py evaluate` needs `--runs` even for rules only (the canonical
  `python -m oncorl.v2rl.evaluation run` does not).
- Run nothing that rewrites the hash-frozen files ([`integrity.md`](../research/integrity.md) §4), including
  `ruff format`.
- Pre-audit reports use bootstrap-only intervals, and some values were later corrected
  ([`docs/research/errata.md`](../research/errata.md)).
