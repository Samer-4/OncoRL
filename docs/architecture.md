# Architecture

## Repository layout

```
OncoRL/
├── pyproject.toml            # package metadata, pinned dependencies (incl. upstream DTRGym commit), pytest/ruff config
├── requirements-lock.txt     # exact versions of the verified environment (uv pip freeze)
├── configs/
│   └── ahn_setting{1..5}.yaml  # one experiment per upstream setting: env, TD3, training, evaluation, baselines
├── src/oncorl/
│   ├── envs/ahn_chemo.py     # adapter around the unmodified upstream AhnChemoEnv (+ provenance checks)
│   ├── policies/
│   │   ├── base.py           # Policy interface: act(obs) -> action   (observation only, never info/state)
│   │   └── baselines.py      # no-treatment / constant / random / tumour-feedback policies
│   ├── agents/
│   │   ├── action_scaling.py # [-1, 1] <-> env Box bounds, with float32 clipping
│   │   ├── networks.py       # Actor (tanh head), Critic Q(o, a)
│   │   ├── replay_buffer.py  # uniform circular replay buffer with a private RNG
│   │   └── td3.py            # TD3Agent (update rules, checkpointing) and TD3Policy wrapper
│   ├── evaluation/
│   │   ├── rollout.py        # run_episode -> EpisodeRecord (observations and full state kept separately)
│   │   ├── metrics.py        # per-episode metrics, bootstrap CIs, paired and across-seed statistics
│   │   ├── plotting.py       # matplotlib figures
│   │   └── report.py         # Markdown evaluation report
│   ├── config.py             # typed YAML config (unknown keys rejected), smoke-mode overrides
│   ├── seeding.py            # global seeding, patient-seed scheme, global-RNG isolation
│   ├── training.py           # TD3 training loop with validation-based checkpoint selection
│   └── experiment.py         # orchestration helpers shared by the scripts
├── scripts/
│   ├── check_env.py          # Phase 1: provenance + reset/step/episode checks on every variant
│   ├── run_baselines.py      # Phase 2: simulate patients under the baselines, plots
│   ├── train_td3.py          # Phase 3: train TD3 (--smoke, --seeds, --jobs, --total-steps)
│   ├── evaluate.py           # Phase 4: TD3 checkpoints vs baselines on matched test patients
│   ├── aggregate_results.py  # cross-setting table + figure from the per-setting reports
│   ├── diagnose_saturation.py# actor pre-tanh / critic-slope diagnostic (zero-dose collapse)
│   └── reproduce_all.sh      # every command above, for all settings
├── tests/                    # pytest suite (runs against the real upstream simulator)
├── results/                  # generated outputs (checkpoints are git-ignored)
└── docs/                     # this file, mathematical_model.md, td3_explained.md, upstream_environment.md
```

## Execution flow

```
configs/ahn_settingN.yaml ──► config.load_config ──► ExperimentConfig (env / td3 / train / eval / baselines)
                                                   │
      ┌────────────────────────────────────────────┼─────────────────────────────────────────────┐
      ▼                                            ▼                                             ▼
scripts/run_baselines.py                 scripts/train_td3.py                          scripts/evaluate.py
  make_env(env_id)                         for each seed (optionally in parallel):       discover td3/seed_*/checkpoints
  test seeds 20000..                        train_td3(cfg, seed)                         make_env(env_id), test seeds 20000..
  run_policies(baselines, seeds)              ├─ make_env ×2 (train, validation)         run_policies(baselines, seeds)
  metrics_frame / summarize                   ├─ TD3Agent, ReplayBuffer                  TD3Agent.load(best|last) → TD3Policy
  plots → results/<exp>/baselines/            ├─ loop: act → env.step → buffer → update   evaluate_policy(TD3Policy, seeds)
                                              ├─ every eval_interval: validation         summarize / across-seed / paired diffs
                                              │   (seeds 10000.., global RNG preserved)  plots + summary.md
                                              └─ checkpoints best.pt / last.pt, CSV logs   → results/<exp>/evaluation/
                                                → results/<exp>/td3/seed_<n>/
```

Every script has a `--smoke` flag. It keeps the environment and algorithm unchanged, shrinks the
budget to seconds, and writes to `results/smoke/<exp>/`.

## Data flow: observations vs. full state

```
                    env.step(action)
upstream env ──► obs  [T, I, B] (noisy / clipped / possibly stale) ──► Policy.act(obs) ──► action
             └─► info["state"] {N, T, I, B} (noise-free, includes hidden N) ──► EpisodeRecord.states ──► metrics, plots
```

`run_episode` (in `evaluation/rollout.py`) is the only place that calls a policy during evaluation.
It passes a *copy* of `obs` and nothing else. The TD3 training loop likewise feeds only `obs` to the
agent and stores only `(obs, action, reward, next_obs, terminated)` in the replay buffer. The full
state is used for metrics (normal-cell nadir, death margin, final tumour burden) and for plots,
where it is labelled as true state. Noisy observations are overlaid separately as "observed by
agent". `tests/test_baselines.py::test_policy_receives_only_the_observation` checks this.

## Seeding and matched comparisons

- Each training run calls `set_global_seeds(seed)` and builds its agent with private generators:
  network initialisation, target-smoothing noise (`torch.Generator`), and behaviour/warm-up noise
  (`np.random.Generator`). The replay buffer has its own generator as well.
- The simulator's randomness comes entirely from NumPy's global RNG, which upstream re-seeds in
  every `reset(seed)`. A patient is therefore identified by its episode seed:
  - training episode *k* of run *s* uses `1,000,000·(s+1) + k`;
  - validation patients use `10,000 + i`;
  - test patients use `20,000 + i`.
  These ranges are disjoint (`tests/test_seeding.py`).
- Validation rollouts run inside `preserved_global_numpy_rng()`, so they do not change the noise
  stream of the training episode they interrupt. The test checks both that the guarded version
  leaves the trajectory identical and that the unguarded version would change it.
- Evaluation rolls out every policy (each baseline, and each TD3 seed × checkpoint) on the same
  test seeds. Differences between policies are therefore paired, patient by patient.
- Training is deterministic for a given seed on the same machine and software stack. Two runs of
  the same configuration produce identical validation curves and weights
  (`tests/test_end_to_end.py`).

## Outputs

```
results/<experiment>/
├── baselines/        episodes.csv, summary.csv, example_patient_trajectories.csv, run_info.json,
│                     trajectories.npz (git-ignored), figures/{example_patient_<seed>,population,metric_distributions}.png
├── td3/
│   ├── training_summary.csv
│   └── seed_<n>/     config.yaml, metadata.json (versions, upstream commit, env settings, timing),
│                     train_episodes.csv, validation.csv, checkpoints/{best,last}.pt (git-ignored)
└── evaluation/       episodes.csv (one row per policy × checkpoint × train seed × test patient),
                      summary_pooled.csv, td3_per_seed.csv, td3_across_seeds.csv, paired_differences.csv,
                      summary.md, run_info.json, figures/*.png (+ CSV table view per figure)
```

## Extension points

- **New policies.** Subclass `oncorl.policies.Policy` (`act(obs)`, optional `reset(seed)`). Any
  policy can then be passed to `run_policies` / `evaluate_policy` and compared on the same test
  patients.
- **New agents.** Follow `TD3Agent`/`TD3Policy`. The rollout and metrics code is agent-agnostic.
- **Observation processing / history.** Wrap the policy (e.g. stack past observations) without
  touching the environment adapter. The adapter's job is to keep the upstream simulator unmodified.
- **Multi-agent or other architectures** are intentionally *not* implemented yet. The `Policy`
  interface and the paired evaluation harness are the intended integration points.
