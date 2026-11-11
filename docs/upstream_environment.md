# Upstream environment: provenance, installation and compatibility

## Identity of the simulator

| Item | Value |
|---|---|
| Repository | https://github.com/GilesLuo/DTRGym (MIT licence, © 2024 Luo Zhiyao) |
| Commit | `1f4fed49769b371c01d90959d2e012154068b3be` (tag `v0.1.0`, 2024-03-19; latest commit on `main` when checked on 2026-11-02) |
| Environment file | `DTRGym/ahn_chemo_env.py`, sha256 `0c0232520f67f0b7cdbddbed3400a4bcc3f6e124914457277205e9362e2b5a0e` |
| PyPI equivalent | `DTRGym==0.1.0`. The wheel `DTRGym-0.1.0-py3-none-any.whl` (sha256 `4c67825f…6fe86d`) was compared file by file: `ahn_chemo_env.py`, `base.py`, `utils.py` and `__init__.py` are byte-identical to the commit. |
| Environments used | `AhnChemoEnv-continuous-setting1` … `-setting5` (and the generic `AhnChemoEnv-continuous`) |
| Companion benchmark | https://github.com/GilesLuo/DTR-Bench @ `0af35a757b68b7d6bfc48a546a35ee76abcbc381` (mirrored at `AI4DH/DTR-Bench`). It has no licence file. It was **read only** to compare its TD3 configuration and baselines; none of its code is used. |
| Paper | Luo et al. (2024), *DTR-Bench*, arXiv:2405.18610 (under review; no peer-reviewed venue found) |

## How it is integrated

- DTRGym is a regular dependency, pinned to the commit in `pyproject.toml`
  (`DTRGym @ git+https://github.com/GilesLuo/DTRGym.git@1f4fed4…`).
- `oncorl.envs.make_env` imports DTRGym, which registers its environments with gymnasium, and then
  calls `gymnasium.make(env_id, max_t=…)`. Creating the env through `gym.make` is required: upstream
  `reset()` writes `self.spec.reward_threshold`, and `spec` exists only for registered environments.
- **No upstream source is modified, patched or monkey-patched.** The dynamics, reward, termination,
  observation noise and missingness are exactly upstream's.
- `oncorl.envs.verify_upstream_source()` hashes the installed `ahn_chemo_env.py` and compares it with
  the pinned digest. `scripts/check_env.py` fails if they differ, every training run records the
  result in `metadata.json`, and `tests/test_env.py` asserts the match.

## Dependency chain and why each pin exists

`import DTRGym` imports **all four** DTRGym environments (Ahn, Ghaffari, Oberst, SimGlucose), even
when only AhnChemoEnv is used. Each pulls in its own dependencies:

```
DTRGym/__init__.py
 ├─ ahn_chemo_env.py ─ base.py ─ tianshou==0.5.0, torch
 │                   └ utils.py ─ numba            (imported but not declared by DTRGym; installed via tianshou)
 └─ simglucose_env.py ─ simglucose==0.2.3 ─ gym==0.9.4 ─ pkg_resources (setuptools)
```

| Pin | Reason |
|---|---|
| Python `3.10.*` | DTRGym declares `python_requires == 3.10.*` |
| `numpy==1.25.2` | DTRGym requires `numpy==1.25.*`, and simglucose 0.2.3 pins `1.25.2`. Upstream also relies on converting a shape-(1,) array to `float`, which NumPy deprecates (see below). |
| `gymnasium==0.29.1`, `scipy==1.11.1`, `pandas==2.0.3`, `matplotlib==3.7.2`, `pytest==7.4.0`, `gym==0.9.4`, … | exact pins in simglucose 0.2.3's metadata (about 35 packages) |
| `torch==2.1.2` | simglucose pins `typing-extensions==4.7.1`, and torch ≥ 2.2 needs ≥ 4.8. 2.1.2 is therefore the newest torch that resolves. |
| `setuptools<82` | **compatibility fix, see below** |
| `numba 0.68.1` (resolved) | DTR-Bench's `requirements.txt` pins `numba==0.57.0`, which requires `numpy<1.25` and so conflicts with DTRGym's `numpy==1.25.*`. The resolver picks a compatible numba. AhnChemoEnv never calls numba. |

The exact verified environment is frozen in `requirements-lock.txt`.

## Compatibility problems found, and their fixes

1. **`ModuleNotFoundError: No module named 'pkg_resources'` on `import DTRGym`.**
   `gym==0.9.4` (pulled in by simglucose) runs `import pkg_resources` in `gym/envs/registration.py`.
   setuptools removed `pkg_resources` in **82.0.0**. We checked that 81.0.0 still provides it and
   82.0.0 does not. *Fix:* `setuptools<82` is declared as a runtime dependency. No code change.
2. **Import-time warning noise, plus a process-wide filter change by tianshou.**
   - The import emits `DeprecationWarning` (distutils, from gym 0.9.4), `UserWarning`
     ("pkg_resources is deprecated") and `DeprecationWarning` (`declare_namespace`).
   - tianshou 0.5.0 also calls `warnings.simplefilter("once", DeprecationWarning)` at import time.
   - *Fix:* `import_dtrgym()` records the warnings raised during the import and re-emits all except
     those three known messages. Leaving the `catch_warnings` context also discards tianshou's
     global filter change.
3. **A NumPy `DeprecationWarning` on every step.**
   - Source: `ahn_chemo_env.py:44`, where `float(reward)` is applied to a shape-(1,) array. NumPy
     says this "will error in future".
   - *Fix:* a filter scoped to that message and to `DTRGym.*` modules hides it.
   - This is also why NumPy must not be upgraded independently.
4. **Out-of-bounds actions raise `ValueError`.** Upstream also requires actions to be array-like,
   because it reads `action[0]`. *Fix:* every policy output passes through `ActionScaler` or the
   baseline's own float32 clipping, and `run_episode` checks `action_space.contains(action)`.
5. **The global RNG is re-seeded from OS entropy by `reset(seed=None)`.** *Fix:* OncoRL always
   passes explicit patient seeds and keeps agent-side randomness in private generators
   (`docs/architecture.md`).

None of these fixes changes simulator behaviour. No toy or substitute simulator is used anywhere.

## Upstream quirks that are preserved

Each item was found by reading the code and, where marked, is checked in `tests/test_env.py`.

- The reward for action *u_t* uses the **pre-transition** state *(N_t, T_t)* (tested). The −100
  death penalty depends on *N_{t+1}*.
- A death on the **last** step is reported as `truncated=True` with no −100 (L219–L226).
- The code's reward has **no immune term**. The DTR-Bench paper's Eq. (9) has `+I(t)`. The paper's
  Eq. (8) also has typos (`q − e^{−B}`; a d*I*/d*t* line with `−c₃TN − a₁(1−e^{−B})T`) that the code
  does not have.
- Process noise is redrawn inside the ODE right-hand side at every solver evaluation. This is not a
  well-defined SDE, and it vanishes at equilibria.
- The README's noise percentages are not the realised widths. "10 % PK/PD" is a uniform ±5 % per
  parameter. "20 % / 50 % observation noise" is a uniform ±10 % / ±25 % multiplicative noise.
- Continuous setting 5 uses `missing_rate = 0.5`; discrete setting 5 uses `0.75`.
- `env_info["reward_range"] = (0, 4)` and `spec.reward_threshold = 4` do not reflect actual rewards.
  DTR-Bench's early-stopping helper compares mean test reward against this threshold.
- `Simulator.cur_time` is never reset. The ODE is autonomous, so this has no effect.
- The upstream docstring cites Padmanabhan et al. (2017). The authors' later chapter reproducing
  that model uses linear drug-kill terms. The code's saturating term matches de Pillis & Radunskaya
  (2001).

## Verified platform

macOS 14 (Darwin 23.3.0), Apple M1 (8 cores, 8 GB RAM), CPython 3.10.20 managed by `uv`
0.11.18, CPU-only PyTorch 2.1.2. On Linux, `torch==2.1.2` from PyPI pulls CUDA wheels. Use the
CPU index (`--index-url https://download.pytorch.org/whl/cpu`) if a smaller install is wanted. The
algorithms do not need a GPU.
