# Reproducibility guide

> **Simulation only.** Reproducing these experiments reproduces simulator outputs. It does not produce clinical
> evidence.

**The short version.** From a clean clone you can install the environment, run the test suite, run the simulators and
baselines, and retrain any reported agent from scratch. You **cannot** recompute the reported v2 statistics, or run
seven of the 344 tests, without the trained checkpoints and per-episode evaluation tables. Those are gitignored and
**not currently publicly available** (§6).

## Status labels

| label | meaning |
|---|---|
| **Verified** | Run successfully on 2026-11-20 against tag `v2rl-snapshot-2026-11-20`, on Apple M1 (8 cores, CPU only), macOS 14.3, Python 3.10.20, packages exactly as `requirements-lock.txt`. Outputs were written to a scratch directory. |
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
| `python -m pytest -q` (with the local artifacts present) | Verified | **344 passed** in about 5–6 minutes |
| `python -m pytest -q` in a fresh clone (no artifacts) | Verified | **337 passed, 7 failed.** All 7 fail with `FileNotFoundError` for two gitignored checkpoints (listed below). |
| `python -m pytest -q tests/test_pmx_*.py` (simulator only) | Inferred | subset of the verified run |
| `cd showcase/huggingface_space && ../.venv/bin/python -m pytest -q tests` | Verified | 32 passed (showcase environment) |

The seven tests that need unavailable artifacts load `results/v2rl/pilot/td3_clean_k10/seed_0/best.pt` or
`results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_0/best.pt`:

- `tests/test_v2rl_offline_critic.py::test_snapshot_restore_equals_full_replay`
- `tests/test_v2rl_offline_critic_diff.py::test_bellman_targets_equal_learners_own_update_target`
- `tests/test_v2rl_structured_critic.py::test_decomposition_value_at_reference_and_differences_from_head_only`
- `tests/test_v2rl_structured_critic.py::test_action_gradient_is_analytic_and_independent_of_the_value_network`
- `tests/test_v2rl_structured_critic.py::test_gradient_flow_to_both_parts_and_no_imposed_sign`
- `tests/test_v2rl_structured_critic.py::test_inputs_are_the_policy_observation_layout_only`
- `tests/test_v2rl_structured_online.py::test_counterfactual_helpers_equal_the_validated_offline_versions`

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
| the 7 tests above | two `best.pt` files |
| the 779-file baseline manifest check | the files it lists |

The one-shot audit-cohort and canary episode tables **are** in git, because by design they cannot be regenerated.

**Verifying artifacts** once they are obtained (the retrieval method is not yet available):

```bash
shasum -a 256 -c --quiet ARTIFACTS.sha256
```

## 7. Pitfalls checklist

- Use a scratch output directory for every command that writes results (§3–§5).
- `scripts/v2rl_coordinated.py evaluate` needs `--runs` even for rules only.
- Run nothing that rewrites the hash-frozen files ([`integrity.md`](../research/integrity.md) §4), including
  `ruff format`.
- Pre-audit reports use bootstrap-only intervals, and some values were later corrected
  ([`docs/research/errata.md`](../research/errata.md)).
