> **Historical record, preserved verbatim.** This is the repository's root `README.md` as it stood at tag
> `v2rl-snapshot-2026-11-20` (the v1 README of commit `515e66d`, 2026-11-10, plus one documentation row for the v2
> simulator added in commit `2d7c7f9`). It describes only the v1 AhnChemoEnv + TD3 benchmark. The text below is
> unchanged; the only edit is a `../` prefix on relative link targets so that they resolve from `docs/`. Test counts,
> "remaining work" and "deferred" items describe that date (for example, multi-agent RL has since been studied in
> OncoRL v2). The current project overview is the root [`README.md`](../README.md); the v2 studies are indexed in
> [`docs/research/index.md`](research/index.md).

# OncoRL — TD3 baseline for chemotherapy dosing in simulated patients

OncoRL is a reproducible, end-to-end reinforcement-learning baseline for **chemotherapy dosing in the
published AhnChemoEnv simulator from DTRGym** (Luo et al., DTR-Bench, 2024). It uses **Twin Delayed
Deep Deterministic Policy Gradient (TD3)**. It is a Northeastern University CS5180 research project.

> **Simulation only.** OncoRL is not a clinical decision-support system and makes no claim of
> clinical validity or medical safety. The underlying model is, in its originators' words,
> "qualitative, rather than quantitative".

What is here:

- **Phase 1.** The original upstream simulator, pinned to an exact commit and integrated
  *unmodified*. A runtime hash check confirms the installed file matches the commit.
- **Phase 2.** Patient simulations under six baseline policies: no treatment, constant 0.25,
  constant 0.5, maximum dose, uniform random, and a tumour-feedback heuristic.
- **Phase 3.** A from-scratch PyTorch TD3, plus a CLI with smoke and full modes, parallel seeds and
  checkpointing.
- **Phase 4.** A paired evaluation of TD3 and the baselines on identical held-out test patients,
  with per-seed variability reported.
- **Phases 5–6.** Docs, a pytest suite that runs against the real simulator, and generated results
  for all five upstream settings.

Documentation:

| Document | Contents |
|---|---|
| [`docs/mathematical_model.md`](../docs/mathematical_model.md) | the equations, parameters, reward, spaces, noise model and termination rule *as implemented upstream*, with sources |
| [`docs/td3_explained.md`](../docs/td3_explained.md) | TD3 equations, the code map, how TD3 interacts with this environment, hyperparameters |
| [`docs/architecture.md`](../docs/architecture.md) | repository layout, execution and data flow, seeding, outputs |
| [`docs/upstream_environment.md`](../docs/upstream_environment.md) | provenance, dependency pins, compatibility fixes, preserved upstream quirks |
| [`docs/pharmacometric_v2.md`](../docs/pharmacometric_v2.md) | **OncoRL v2** (`oncorl.pmx`): research-only docetaxel PK / ANC / lesion-TGI simulator, separate from the unchanged AhnChemoEnv benchmark. Not clinically validated. Validation report: `python scripts/pmx_validation_report.py` |

---

## 1. Upstream simulator

| | |
|---|---|
| Repository | https://github.com/GilesLuo/DTRGym (MIT) |
| Commit used | **`1f4fed49769b371c01d90959d2e012154068b3be`** (tag `v0.1.0`). The PyPI `DTRGym==0.1.0` wheel is byte-identical for the used modules. |
| Environment | `AhnChemoEnv-continuous-setting{1..5}`: state (*N, T, I, B*), observation `[T, I, B]` (normal cells *N* hidden), action = dose rate *u* ∈ [0, 1], 6-hour steps, 600 steps (150 days) |
| Reward (code) | *N_t/N₀ − T_t/T₀ − u_t*, or −100 when *N* < 0.7·*N₀* (death, which terminates the episode) |
| Modifications | **none** to dynamics, reward, termination or observations. The only fix needed to *install* it is the runtime pin `setuptools<82` (details in `docs/upstream_environment.md`). |

The five settings add, in turn:

1. nothing (deterministic, every patient identical);
2. ±5 % inter-patient PK/PD variation;
3. moderate process and observation noise;
4. large noise;
5. 50 % missing observations.

## 2. Setup

Requires **Python 3.10** (DTRGym 0.1.0 declares `python_requires == 3.10.*`) and git. No GPU is needed.

```bash
git clone https://github.com/Samer-4/OncoRL.git && cd OncoRL

# Option A (recommended, what was verified): uv
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
# exact verified versions instead:  uv pip install -r requirements-lock.txt && uv pip install -e ".[dev]" --no-deps

# Option B: plain pip
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

This installs DTRGym from the pinned commit, together with its own exact pins: numpy 1.25.2,
gymnasium 0.29.1, scipy 1.11.1, torch 2.1.2, tianshou 0.5.0 and simglucose 0.2.3. See
`docs/upstream_environment.md` for why each pin exists.

## 3. Quick start

```bash
python scripts/check_env.py      # Phase 1: provenance + reset/step/complete episodes on all 6 variants
python -m pytest                 # 78 tests against the real simulator (~1 min)

# End-to-end smoke test (30–45 s total; writes to results/smoke/, git-ignored)
python scripts/run_baselines.py --config configs/ahn_setting1.yaml --smoke
python scripts/train_td3.py     --config configs/ahn_setting1.yaml --smoke
python scripts/evaluate.py      --config configs/ahn_setting1.yaml --smoke
```

## 4. Running the experiments

There is one config per upstream setting: `configs/ahn_setting{1..5}.yaml`. Each config defines
the environment, TD3 hyperparameters, training budget, validation and test patient seeds, and the
baselines. All three scripts read the same file, so TD3 and the baselines always use matched
settings and identical test patients.

```bash
# Phase 2 — baseline patient simulations (100 test patients x 6 policies, ~1 min per setting)
python scripts/run_baselines.py --config configs/ahn_setting3.yaml

# Phase 3 — TD3 training: 5 seeds x 200k env steps; --jobs trains seeds in parallel processes
python scripts/train_td3.py --config configs/ahn_setting3.yaml --jobs 5
python scripts/train_td3.py --config configs/ahn_setting3.yaml --seeds 0 1 --total-steps 50000   # custom

# Phase 4 — evaluate every seed's best/last checkpoint vs the baselines on the same test patients
python scripts/evaluate.py --config configs/ahn_setting3.yaml

# Cross-setting table + figure, and an actor-saturation diagnostic
python scripts/aggregate_results.py
python scripts/diagnose_saturation.py --config configs/ahn_setting1.yaml

# Everything, all settings
bash scripts/reproduce_all.sh
```

Patients are defined by episode seeds. Training run *s* uses `1,000,000·(s+1) + k`; validation
uses 10,000+, which selects `best.pt`; testing uses 20,000+. These ranges are disjoint, and the test
patients are never used for training or model selection.

## 5. Results

All numbers below were produced by the commands in §4. Logs are in `results/logs/`. The tables are
copied from `results/summary_all_settings.md`, which `scripts/aggregate_results.py` generates from
the per-setting reports in `results/ahn_setting{N}/evaluation/summary.md`.

**Protocol (identical in every setting).**
- **Baselines:** the 6 baselines are run on the test patients.
- **TD3 training:** 5 seeds × 200,000 environment steps each (190,000 gradient updates).
- **Validation:** every 5,000 steps the deterministic actor is evaluated on 20 validation patients.
  `best` = the checkpoint with the highest mean validation return; `last` = the final weights.
- **Test:** every policy is then evaluated on the **same 100 held-out test patients**. Returns are
  undiscounted.

**Measured compute.**
- Hardware: Apple M1 (8 cores, 8 GB RAM), CPU only, 5 seeds in parallel.
- Training time: 18–29 minutes per seed per setting.
- All five settings, training plus evaluation: 2 h 16 min wall-clock
  (`results/logs/chain_progress.log`).
- The smoke pipeline takes 30–45 s.

### 5.1 TD3 vs the best baseline (tumour feedback in every setting)

How to read the seed columns:
- Each training seed is compared with the baseline on the same 100 patients (a paired
  difference).
- *beating*: mean paired difference > 0.01.
- *CI > 0* / *CI < 0*: the seed's bootstrap 95% CI over patients lies entirely above / below 0.

In setting 1 every patient is identical, so those CIs collapse to points. There, only the seed
counts carry information.

| setting | TD3 ckpt | TD3 return, mean ± std over seeds | worst / best seed | TD3 death rate | tumour-feedback return | its death rate | TD3 − baseline (paired, avg over seeds) | seeds beating | CI > 0 | CI < 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | best | 250.9 ± 188.0 | 27.4 / 394.8 | 0.00 | 353.3 | 0.00 | −102.3 | 3/5 | 3/5 | 2/5 |
| 1 | last | 145.3 ± 281.7 | −163.2 / 364.3 | 0.40 | 353.3 | 0.00 | −207.9 | 1/5 | 1/5 | 4/5 |
| 2 | best | 236.1 ± 37.8 | 173.6 / 264.6 | 0.29 | 203.2 | 0.18 | +32.9 | 4/5 | 3/5 | 0/5 |
| 2 | last | 205.1 ± 39.3 | 160.5 / 248.8 | 0.36 | 203.2 | 0.18 | +1.9 | 3/5 | 1/5 | 0/5 |
| 3 | best | 111.1 ± 31.7 | 88.7 / 156.5 | 0.50 | 199.3 | 0.17 | −88.2 | 0/5 | 0/5 | 3/5 |
| 3 | last | 90.7 ± 4.5 | 88.6 / 98.7 | 0.55 | 199.3 | 0.17 | −108.6 | 0/5 | 0/5 | 5/5 |
| 4 | best | 126.0 ± 47.5 | 91.3 / 202.2 | 0.49 | 189.8 | 0.17 | −63.8 | 1/5 | 0/5 | 3/5 |
| 4 | last | 91.6 ± 2.4 | 88.7 / 95.3 | 0.57 | 189.8 | 0.17 | −98.2 | 0/5 | 0/5 | 5/5 |
| 5 | best | 184.0 ± 56.1 | 91.3 / 240.2 | 0.38 | 189.8 | 0.17 | −5.8 | 3/5 | 1/5 | 1/5 |
| 5 | last | 103.5 ± 9.6 | 91.3 / 111.3 | 0.54 | 189.8 | 0.17 | −86.3 | 0/5 | 0/5 | 5/5 |

### 5.2 All policies: mean test return (death rate)

| policy | setting 1 | setting 2 | setting 3 | setting 4 | setting 5 |
|---|---|---|---|---|---|
| td3_best (5 seeds pooled) | 250.9 (0.00) | 236.1 (0.29) | 111.1 (0.50) | 126.0 (0.49) | 184.0 (0.38) |
| td3_last (5 seeds pooled) | 145.3 (0.40) | 205.1 (0.36) | 90.7 (0.55) | 91.6 (0.57) | 103.5 (0.54) |
| no_treatment | −163.2 (1.00) | 84.6 (0.57) | 88.7 (0.58) | 91.3 (0.58) | 91.3 (0.58) |
| constant_0.25 | −445.6 (0.00) | 59.0 (0.44) | 60.1 (0.43) | 61.5 (0.43) | 61.5 (0.43) |
| constant_0.5 | 64.9 (0.00) | 26.7 (0.28) | 22.2 (0.28) | 13.7 (0.27) | 13.7 (0.27) |
| max_dose | −135.1 (0.00) | −174.4 (0.18) | −178.3 (0.17) | −184.6 (0.17) | −184.6 (0.17) |
| random_uniform | 63.3 (0.00) | 24.4 (0.28) | 22.5 (0.29) | 15.0 (0.30) | 15.0 (0.30) |
| **tumor_feedback** | **353.3 (0.00)** | **203.2 (0.18)** | **199.3 (0.17)** | **189.8 (0.17)** | **189.8 (0.17)** |

![Mean test return per policy and setting](../results/summary_all_settings.png)

### 5.3 What the results show, and what they do not

1. **The tumour-feedback heuristic is the strongest baseline in every setting.** It returns 353.3 in
   setting 1 and 189.8–203.2 in settings 2–5. It also has the lowest baseline death rate, 0.17–0.18.
   Max dose has the same rate, which suggests this is roughly the fraction of patients who die
   whatever dose is given.
2. **TD3 with reference hyperparameters does not reliably outperform that heuristic.**
   - *Setting 1 (deterministic).*
     - 3 of 5 seeds learn a "maximum dose, then taper" schedule that beats the heuristic
       (best checkpoints 375.7–394.8 vs 353.3).
     - The other 2 seeds collapse to zero dose. Their final policies let every patient die
       (return −163.2), and their `best` checkpoint is the untrained initial actor from step 5,000.
   - *Setting 2 (PK/PD variation only).*
     - This is the one setting where most best checkpoints beat the heuristic on return: 4 of 5
       seeds higher, 3 of 5 with a CI above zero, mean paired difference +32.9 ± 37.8.
     - They do it with **a higher death rate (0.29 vs 0.18) and less than half the drug**
       (cumulative dose 15.8 vs 35.0).
     - The last checkpoints are on par with the heuristic (+1.9 ± 39.3).
   - *Settings 3–4 (process and observation noise).*
     - TD3 is worse: −88.2 and −63.8 for best checkpoints, with 3 of 5 seeds significantly worse.
       All 5 last checkpoints are significantly worse.
     - Most runs effectively reproduce no treatment, with a death rate of about 0.5.
   - *Setting 5 (plus 50 % missing observations).*
     - Best checkpoints are indistinguishable from the heuristic on average (−5.8 ± 56.1; one seed
       significantly better, one significantly worse).
     - Their death rate is higher (0.38 vs 0.17).
     - All 5 last checkpoints are significantly worse.
3. **The main TD3 failure mode is collapse to the zero-dose bound.** In 19 of 25 runs the policy fell
   to zero dose right after warm-up, and 11 of 25 were still there after 200k steps. The diagnostics
   show actor tanh saturation (tanh′ ≈ 10⁻⁸) and a Q^π that is almost flat along the action. In some
   seeds the critic even points toward higher doses while the actor cannot move. See
   [`docs/td3_explained.md` §8](../docs/td3_explained.md).
4. **A higher return is not a safer policy.** Wherever TD3 matches or beats the heuristic's return
   (settings 2 and 5), it uses less drug and more patients die. Under the upstream reward, saved dose
   cost can outweigh the −100 death penalty.
5. **Model selection matters.**
   - Validation-selected `best` checkpoints are better than `last` in every setting, because many
     runs peak early and then collapse.
   - `best` is chosen on validation patients that are disjoint from the test patients, so the test
     numbers are not selection-biased.
   - The `last` numbers show what training alone delivers.
6. **What is not shown.**
   - Nothing here generalises beyond this simulator, these untuned reference hyperparameters,
     200k steps and 5 seeds.
   - The TD3 pooled CIs in the figure cover patients, not seeds; between-seed spread is in the tables
     and the per-seed ticks.
   - Nothing here has clinical meaning.

### 5.4 Figures and artefacts

Each figure has a CSV table view next to it.

| What | Path (N = setting 1–5) |
|---|---|
| Cross-setting comparison | `results/summary_all_settings.png`, `.md`, `.csv` |
| Baselines, one patient: normal/tumour/immune cells, drug, dose, cumulative dose, reward | `results/ahn_settingN/baselines/figures/example_patient_20000.png` |
| Baselines across 100 patients: survival curve, median/IQR trajectories, cumulative dose and return | `results/ahn_settingN/baselines/figures/population.png` |
| Baseline outcome distributions | `results/ahn_settingN/baselines/figures/metric_distributions.png` |
| TD3 learning curves (validation + training episodes) | `results/ahn_settingN/evaluation/figures/learning_curves.png` |
| Test outcome distributions: return, death, cumulative dose, normal-cell nadir, final tumour | `results/ahn_settingN/evaluation/figures/test_metric_distributions.png` |
| Per-seed means | `results/ahn_settingN/evaluation/figures/seed_means.png` |
| TD3 vs baselines, one illustrative patient (median-performing seed) | `results/ahn_settingN/evaluation/figures/example_patient_20000.png` |
| TD3 vs baselines across patients (survival, trajectories, cumulative dose) | `results/ahn_settingN/evaluation/figures/population.png` |
| Dose schedules, every TD3 seed + baselines | `results/ahn_settingN/evaluation/figures/dose_schedules.png` |
| Reports and per-episode data | `results/ahn_settingN/evaluation/{summary.md, episodes.csv, paired_differences.csv, …}` |
| Actor-saturation diagnostics | `results/ahn_setting{1,3}/evaluation/actor_saturation_last.txt` |
| TD3 checkpoints (git-ignored, ~3.3 MB each) | `results/ahn_settingN/td3/seed_S/checkpoints/{best,last}.pt` |


## 6. Tests

`python -m pytest` runs 78 tests in about a minute, against the real upstream environment, with no
simulator mocks. They cover:

- **environment** (`test_env.py`):
  - pinned-source hash; reset/step API on all 6 variants;
  - action and observation spaces and bounds;
  - the observation is exactly `[T, I, B]` (hidden *N*) in the noise-free setting;
  - out-of-bounds actions are rejected; same seed → identical trajectory;
  - truncation at 600 steps; no-treatment death at step 73 with −100;
  - reward = *N_t/N₀ − T_t/T₀ − u_t* from the pre-transition state; `max_t` override;
- **baselines** (`test_baselines.py`): valid actions; reproducible random policy that does not touch
  the global RNG; feedback rule; complete episodes; the policy receives only the observation;
- **replay buffer**: shapes, dtypes, transition alignment, circular overwrite, seeded sampling, RNG
  isolation;
- **networks**: actor/critic forward shapes, tanh bounds, independent critics;
- **TD3** (`test_td3.py`):
  - action scaling, and scaled actions are always accepted by the env;
  - exploration noise;
  - clipped double-Q target (minimum of the two critics), terminal masking, clipped smoothing noise;
  - delayed actor/target updates, exact Polyak averaging, finite diagnostics;
  - a functional bandit check that TD3 learns a known optimum;
- **checkpoints** (`test_checkpoint.py`): exact round trip; bit-identical continued training after
  reload; safe `weights_only` loading;
- **seeding** (`test_seeding.py`): disjoint patient-seed ranges; validation rollouts do not perturb
  the training noise stream (and would without the guard);
- **metrics and config**: metric values, bootstrap CIs, paired and across-seed statistics, all
  shipped configs load, unknown keys are rejected;
- **end-to-end** (`test_end_to_end.py`): smoke training writes all artefacts and is deterministic
  per seed; the CLI pipeline (baselines → parallel training → evaluation) runs and evaluates every
  policy on identical patients.

## 7. Limitations and deviations

- **Simulator.**
  - The model is qualitative and normalised.
  - Several statements in the DTR-Bench paper do not match the code. The paper's reward has `+I(t)`
    and its Eq. (8) has typos. We follow the code exactly.
  - Upstream quirks are preserved and listed in `docs/upstream_environment.md`:
    - the reward uses the pre-transition state;
    - a death on the last step is reported as truncation;
    - process noise is injected inside the ODE right-hand side.
- **Partial observability is not addressed.** TD3 uses a memoryless policy on the current
  observation. The hidden normal-cell count, the unknown patient parameters, noise and missing data
  all limit any memoryless policy.
- **No hyperparameter tuning.** TD3 uses the Fujimoto et al. reference defaults with a 10k-step
  warm-up. DTR-Bench tuned each setting with 100 Optuna trials and a different architecture
  (4×256, γ = 0.95, τ = 0.001), so our numbers are not directly comparable to theirs.
- **Statistics.**
  - Five training seeds give a coarse estimate of between-seed variability.
  - Bootstrap CIs over patients do not include it; it is reported separately.
  - In setting 1 every patient is identical, so only seed variability is informative.
- **Platform.** Verified on macOS/Apple M1 with CPU PyTorch. Bit-for-bit determinism is guaranteed
  only for the same software stack and hardware.
- **Checkpoints are not committed.** They are about 3.3 MB each; `results/**/checkpoints/` is
  git-ignored. Regenerate them with the training commands.

## 8. Remaining work (prioritised)

1. **Fix or work around the TD3 zero-dose collapse before tuning anything else.** See
   `docs/td3_explained.md` §8. Candidates, each to be judged on validation patients only:
   - longer warm-up, or delaying actor updates until the critic has learned delayed effects;
   - temporally correlated or larger exploration noise;
   - a small penalty on the actor's pre-tanh activation, to avoid saturation;
   - initialising the actor by behaviour cloning of `tumor_feedback`.
2. **Validation-based hyperparameter search**, as DTR-Bench did with 100 Optuna trials per setting:
   learning rates, γ, network size, exploration noise, policy delay. Selection must use the
   validation patients; the test patients stay held out.
3. **Partial observability.** Try history-dependent policies (observation stacking or recurrent
   actor/critic) for the noisy and missing-data settings. The `Policy` interface and the paired
   evaluation harness are the intended integration points for the teammate's multi-agent
   architecture.
4. **Statistics.** Use more training seeds (≥ 10). Add hierarchical (seed × patient) bootstrap or
   interquartile-mean summaries, and run a pre-registered comparison against the strongest baseline.
5. **Stronger references.**
   - Tuned DDPG/SAC under the same harness.
   - An optimal-control or model-predictive reference that uses the true model, as an upper
     bound (in the spirit of de Pillis & Radunskaya, 2001).
   - A tuned version of the feedback heuristic.
6. **Upstream follow-ups.** Ask the DTRGym authors about:
   - the `+I(t)` reward term in the paper vs the code;
   - the source of the 0.7·*N₀* death threshold;
   - the death-on-final-step truncation;
   - the typos in Eq. (8).
   Record the answers in `docs/upstream_environment.md`.
7. **Engineering.** CI (GitHub Actions, Linux, CPU torch) running `pytest` and one smoke pipeline;
   a licence for this repository (none has been chosen); optional Git LFS for checkpoints.
8. **Deferred by request.** Multi-agent RL (pending the teammate's architecture) and synthetic
   patient-recovery observations.

## 9. References

- Luo, Z., Zhu, M., Liu, F., Li, J., Pan, Y., Zhou, J., Zhu, T. (2024). *DTR-Bench: An in silico
  Environment and Benchmark Platform for Reinforcement Learning Based Dynamic Treatment Regime.*
  arXiv:2405.18610. Code: https://github.com/GilesLuo/DTRGym, https://github.com/GilesLuo/DTR-Bench
- Ahn, I., Park, J. (2011). *Drug scheduling of cancer chemotherapy based on natural actor-critic
  approach.* BioSystems 106(2–3):121–129. doi:10.1016/j.biosystems.2011.07.005
- Padmanabhan, R., Meskin, N., Haddad, W. M. (2017). *Reinforcement learning-based control of drug
  dosing for cancer chemotherapy treatment.* Mathematical Biosciences 293:11–20.
  doi:10.1016/j.mbs.2017.08.004
- de Pillis, L. G., Radunskaya, A. (2001). *A mathematical tumor model with immune resistance and
  drug therapy: an optimal control approach.* Journal of Theoretical Medicine 3(2):79–100.
  doi:10.1080/10273660108833067
- de Pillis, L. G., Radunskaya, A. (2003). *The dynamics of an optimally controlled tumor model: A
  case study.* Mathematical and Computer Modelling 37(11):1221–1244.
  doi:10.1016/S0895-7177(03)00133-X
- Fujimoto, S., van Hoof, H., Meger, D. (2018). *Addressing Function Approximation Error in
  Actor-Critic Methods.* ICML 2018, PMLR 80:1587–1596. arXiv:1802.09477. Reference code:
  https://github.com/sfujim/TD3
- Pardo, F., Tavakoli, A., Levdik, V., Kormushev, P. (2018). *Time Limits in Reinforcement
  Learning.* ICML 2018.
