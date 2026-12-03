# OncoRL

### Reinforcement learning for chemotherapy dosing in simulated cancer patients

![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?logo=pytorch&logoColor=white)
![Research simulation](https://img.shields.io/badge/status-research%20simulation-6c757d)
![Not clinically validated](https://img.shields.io/badge/clinical%20use-not%20validated-b02a37)

> **Research simulation only.** The patients are synthetic and the integrated simulator is not clinically validated.
> Nothing in this repository is a dosing recommendation or evidence about real-world safety or efficacy.

OncoRL asks whether reinforcement learning can learn better chemotherapy dosing than simple clinical-style rules, using
a simulator built from published pharmacometric models.

At each 21-day clinic visit, an agent chooses a docetaxel dose for a synthetic patient with metastatic breast cancer.
Higher doses shrink tumours more, but they also cause **severe neutropenia**: dangerously low neutrophil counts. The
effects are delayed, patients differ, and the agent sees only lab draws and scans. That makes dosing a constrained,
partially observable sequential decision problem, which is the setting reinforcement learning is designed for.

| | |
|---|---|
| **Problem** | choose a dose per visit (0–100 mg/m², an exploratory simulated range) to maximise tumour shrinkage at day 189, subject to at most 10 days of severe neutropenia on average |
| **Simulator** | Ozawa 2007 plasma PK driving Friberg-type neutrophil models (four published parameter sets); a separate Krishnan 2021 lesion tumour model with its own K-PD exposure; synthetic patients with published variability |
| **RL methods** | TD3; multi-agent MATD3 with oncology and toxicity actors (hard-min, sequential and bounded coordination); structured dose-effect critics; Lagrangian constraint handling |
| **Comparators** | fixed doses, label-inspired rules, and ANC-guided titration rules tuned on training patients |
| **Evidence standard** | five seeds per arm; identical synthetic patients for every policy; pre-registered gates; from the engineering audit onward, a difference is called only when both a bootstrap and a seed-level interval exclude zero |
| **Showcase** | [**interactive demo on Hugging Face**](https://huggingface.co/spaces/Samer17/OncoRL-Chemotherapy-Dosing): replay Bayesian LexTD3 and other frozen strategies on the same synthetic patient, plus the held-out S22 and S21 results (rebuild on branch `showcase/bayesian-lextd3-demo`; see [showcase/README.md](showcase/README.md)) |

## What the experiments showed

Tumour control is −log(SLD₁₈₉ / SLD₀), where SLD is the sum of lesion diameters. A difference of 0.05 corresponds to a
roughly 5% smaller tumour at day 189 (geometric mean). "Matched toxicity" compares policies at equal days of severe
neutropenia.

1. **No learned policy outperformed a tuned ANC-guided titration rule at matched toxicity** (up to the structured-critic
   study; see items 5–9 for the exploratory ANC-first, lexicographic multi-agent, screening, full-scale SAC and root-cause studies; item 9 revises several rule comparisons).
   - The best agent, TD3 with a structured critic, was +0.024 relative to the rule: bootstrap 95% [−0.005, +0.057],
     seed-level t [−0.007, +0.056]. That is no detectable difference.
   - Bounded MATD3 was called lower than the rule (−0.030, both intervals exclude zero).
   - On a pre-registered, one-shot audit cohort, all three learners tested were called lower than the rule.
   - Sources: [structured critic](docs/v2_rl_structured_critic.md), [action boundary](docs/v2_rl_action_boundary_report.md).
2. **The critics could not tell which way the dose should move.** At the policies' own second dose, a higher dose truly
   improved the training objective in about 82% of states. The learned critics picked the better direction only 48–51%
   of the time, which is chance level. That helps explain why changing the architecture did not help.
   [Engineering audit, F1](docs/v2_rl_engineering_audit.md)
3. **A structured dose-effect critic improved TD3 relative to the original TD3, at a toxicity cost.**
   - The gain was +0.067 at matched toxicity: bootstrap [+0.040, +0.102], seed-level t [+0.035, +0.099].
   - More patients had prolonged severe neutropenia: 14.2% vs 11.0% for the original TD3, and 7.8% under the rule.
   - It needed about twice the simulation.
   - [Structured critic report](docs/v2_rl_structured_critic.md)
4. **MATD3 never outperformed TD3.**
   - Every hard-min MATD3 variant reached 0.05–0.07 lower tumour control than TD3 (κ = 10 study; bootstrap intervals).
   - Sequential coordinated MATD3 closed that gap but showed no demonstrable difference from TD3: +0.027 at matched
     toxicity, bootstrap [−0.024, +0.076], seed-level t [−0.035, +0.088].
   - The structured critic did not help MATD3.
   - Sources: [κ = 10 study](docs/v2_rl_k10_study_report.md), [coordinated MATD3](docs/v2_rl_coordinated_matd3_report.md),
     [errata E2](docs/research/errata.md).
5. **Exploratory: putting patient-level neutropenia feasibility first beat the rule on clean observations.**
   - Lexicographic TD3 keeps each patient's predicted severe-neutropenia days within a 10-day budget before optimising
     tumour control. It reached the rule's tumour control at fewer severe days: +0.121 at matched toxicity, both
     intervals exclude zero.
   - It still beat the rule (+0.081) against a hindsight frontier that favours the rules.
   - It shrank under noisy observations, did not reduce prolonged neutropenia, and lowered tumour control in sensitive
     patients.
   - It is confounded with a lower operating point.
   - [ANC-first report](docs/anc_first_k10_report.md)
6. **Exploratory: a two-agent lexicographic MATD3 did not beat single-agent lexicographic TD3; noise-aware training
   did help.**
   - A toxicity specialist (dose ceiling) and an oncology specialist (fraction of the ceiling) reached −0.035 relative
     to lexicographic TD3 at matched toxicity, called lower. The toxicity specialist withheld treatment in 25% of
     decisions on pessimistic feasibility estimates.
   - Lexicographic TD3 trained under a mixture of observation-noise levels gained +0.041 under noisy measurements,
     called, at no cost on clean observations.
   - Lexicographic TD3 also beat population-constrained TD3 run at similar toxicity (κ = 4) by +0.052, so its earlier
     gain was not just a lower operating point.
   - [Lexicographic multi-agent report](docs/lexmarl_report.md)
7. **Exploratory: an isolated architecture-screening platform, with a 300-episode screen of seven architectures.**
   - Lexicographic TD3, SAC, PPO, multi-agent SAC, MAPPO, MADDPG and MATD3 share the problem, the noise-trained
     lexicographic foundation and one coordination mechanism, in isolated processes. All passed 50 correctness and
     isolation gates.
   - Multi-agent SAC was the most encouraging (both specialists contributed, no excessive withholding); MADDPG was
     unpromising. No difference from the reference was established with three seeds.
   - [Architecture screening report](docs/screening_report.md)
8. **Exploratory: at full scale, neither lexicographic SAC nor multi-agent SAC improved on noise-trained
   lexicographic TD3.**
   - Five seeds × 3000 episodes under noisy observations. Multi-agent SAC was −0.058 relative to noise-trained
     lexicographic TD3, and single-agent SAC −0.056. Both differences were called lower, and both survived a
     Bonferroni correction, two alternative rule frontiers, every checkpoint rule and every ANC model.
   - Multi-agent SAC versus single-agent SAC: −0.003, within ±0.05. Multi-agent SAC versus the tuned rule: +0.021,
     not established.
   - The toxicity specialist was useful. The oncology specialist added nothing over always dosing at the ceiling.
     Withholding fell relative to lexicographic MATD3 but stayed well above the single-agent arms.
   - [Full-scale SAC report](docs/sac_full_scale_report.md)
9. **Root-cause investigation: the oncology decision is redundant by construction, and the published rule frontier
   was too weak.**
   - **Tumour response.** Tumour control is an increasing, concave function of the dose vector. A full-information
     oracle never improved on front-loaded maximum feasible dosing (100 of 100 development pairs). The only real
     decision is how much toxicity each patient can take, so ceiling × fraction and hierarchical budget allocation are
     redundant.
   - **Headroom.** The oracle reaches 0.50 tumour control at 2.8 severe days with no patient over budget, against 0.32
     at 3.4 days for the best learner. Every policy, the rule included, under-doses patients who tolerate full doses.
   - **The bottleneck is patient-level toxicity prediction from measured labs, not the tumour critic.** Removing the
     tumour critic (two pre-registered corrections) did not help.
   - **Rule frontier.** A properly tuned escalating rule removes several earlier "above the rule" calls. Noise-trained
     lexicographic TD3 under noisy observations survives (+0.052).
   - [Root-cause report](docs/root_cause_report.md)
10. **External literature benchmark: no published competitor beat noise-trained lexicographic TD3, but its advantage
   is confined to low-toxicity efficiency and is not confirmed against the optimised rule.**
   - **Competitors.** Faithful adaptations, none exact: Bayesian data assimilation + MCTS (Maier et al. 2021),
     recurrent TD3 (Kiram et al. 2026), and nominal / nearest-neighbour optimal control (Eastman et al. 2021). They
     were evaluated with the frozen champion, standard TD3 and the optimised rule on a new pre-registered one-shot
     held-out cohort.
   - **Support.** The champion operates below the pre-registered frontier's toxicity range (DSN 3.8 days), so the
     primary endpoint withholds its claims.
   - **Supported comparison.** On a post hoc extended frontier it beats recurrent TD3 (+0.158), standard TD3 (+0.144)
     and both optimal-control adaptations (+0.077, +0.065). It is not significantly above the rule (+0.041) or the
     Bayesian planner (+0.066).
   - **Mechanisms.** Bayesian filtering halves the toxicity-prediction error, but its planner only reaches the rule
     frontier. Recurrence adds nothing.
   - [External benchmark report](docs/research/external_benchmark_report.md)
11. **Bayesian-informed lexicographic TD3: the Bayesian belief did not measurably improve the champion.**
   - **Design.** The S21 particle filter's posterior was added as 16 measured-only observation features (nadir and
     severe-day predictions at reference doses, sensitivity, remaining budget) to noise-aware lexicographic TD3 and to
     noise-aware standard TD3: a 2 × 2 factorial, 5 seeds × 3000 episodes per new arm. Evaluation used a dense rule
     frontier and a new pre-registered one-shot test cohort.
   - **Result.** Matched-toxicity tumour control +0.014 for Bayesian LexTD3 over LexTD3 (not established) at
     comparable toxicity. Slightly more dose for tolerant patients, protection of sensitive ones kept. The features
     help standard TD3 more (+0.088, not called).
   - **Frontier.** With a frontier that reaches the champion's toxicity, the champion is equivalent to tuned rules at
     matched toxicity.
   - [Bayesian lexicographic TD3 report](docs/research/bayes_lex_report.md)

<p align="center">
  <img src="results/v2rl/structured_critic/online/report/fig_contrasts.png" width="720"
       alt="Matched-toxicity contrasts with bootstrap and seed-level 95% intervals for TD3, coordinated MATD3, their structured-critic versions, and the tuned titration rule">
</p>
<p align="center"><sub>Matched-toxicity contrasts on validation patients 100–199 (A = TD3, C = coordinated MATD3,
1 = original critic, 2 = structured critic, D = tuned titration rule). A difference is called only if both intervals
exclude zero. Source: <code>results/v2rl/structured_critic/online/report/</code>.</sub></p>

**Before v2.** On the published DTRGym AhnChemoEnv benchmark, reference TD3 did not reliably beat a tumour-feedback
heuristic, and most runs collapsed to zero dose ([v1 benchmark](docs/v1_ahn_benchmark.md)).

## How it works

```mermaid
flowchart LR
  P["Synthetic patient<br/>published variability"] --> SIM["Pharmacometric simulator<br/>PK to neutrophils; K-PD to tumour"]
  SIM -->|"lab draws and scans<br/>noisy, sometimes missing"| OBS["Measured observations"]
  OBS --> AG["Policy<br/>TD3, MATD3 or rule"]
  AG -->|"requested dose"| HOLD{"Measured ANC below 1.5<br/>or dose below 5 mg/m2?"}
  HOLD -->|"no: dose given, next visit in 21 days"| SIM
  HOLD -->|"yes: hold, re-check in 7 days"| SIM
  SIM -->|"true tumour change and<br/>severe-neutropenia days"| R["Reward and constraint<br/>training only"]
  R --> AG
```

- **Simulation.** The simulator advances in 6-hour steps.
  - Plasma pharmacokinetics drive the neutrophil model.
  - A separate K-PD exposure state drives tumour shrinkage, with resistance growing over time.
  - Tumour and neutrophil trajectories do not interact.
  - Combining the published models is a research integration assumption, not a validated model.
- **What policies see.** Only measured labs, observed scans and their own dosing history. The reward uses the hidden
  true state, during training only.
- Details: [architecture guide](docs/guides/architecture.md) · [algorithms](docs/guides/rl_algorithms.md) ·
  [baselines](docs/guides/baselines.md).

## Repository

```
src/oncorl/
  pmx/        v2 docetaxel simulator: PK, neutrophil (ANC) and tumour models, synthetic cohorts, provenance
  v2rl/       v2 RL: dosing environment, measurement noise, TD3/MATD3 learners, training, baselines;
              stats/: canonical statistics (frontier, intervals, calling rules, contrasts);
              evaluation/: canonical evaluator (plans, recorders, runner, validated I/O)
  envs/ agents/ policies/ training.py evaluation/ …   v1 TD3 benchmark on DTRGym AhnChemoEnv (frozen)
  provenance.py artifacts.py   run metadata; artifact status, verification and local bundle install
configs/      v1 settings (ahn_setting*.yaml) and v2 experiments (v2rl/*.yaml)
scripts/      training, evaluation, gates, diagnostics and report scripts for every study
results/      summaries, figures and gate records (large artifacts listed in ARTIFACTS.sha256)
artifacts/    bundles.json: versioned artifact-bundle registry (no bundles published yet)
docs/         guides, research index, errata, integrity records and the historical study reports
showcase/     Hugging Face showcase: data export, static front end and build, tests
tests/        unit, golden-regression, integrity and end-to-end tests
```

## Quick start

Requires Python 3.10 (DTRGym's requirement). These commands were verified on 2026-11-20, and the `oncorl.artifacts`
line on 2026-11-21.

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt && uv pip install -e . --no-deps

python -m pytest -q             # without the unpublished artifacts, 10 tests are skipped (reproducibility guide §2)
python -m oncorl.artifacts status   # which artifacts listed in ARTIFACTS.sha256 are present and intact
python scripts/check_env.py     # v1: checks the pinned upstream simulator
python scripts/v2rl_train.py --config configs/v2rl/smoke.yaml --seed 0 --set output_dir=/tmp/oncorl_smoke
python scripts/v2rl_evaluate.py --config configs/v2rl/smoke.yaml --out /tmp/oncorl_eval   # rule baselines only
```

Full experiments, run times and the commands that are *inferred* rather than verified are in the
[reproducibility guide](docs/guides/reproducibility.md). Always write outputs to a scratch directory: the default
output paths are the original result folders.

## Research timeline

| | study | result |
|---|---|---|
| v1 | TD3 on DTRGym AhnChemoEnv | did not reliably beat a tumour-feedback heuristic |
| S1–S2 | docetaxel simulator; reward design | constrained objective chosen: tumour control subject to mean DSN ≤ κ |
| S3–S4 | pilot; TD3 vs four MATD3 variants (κ = 10) | MATD3 below TD3 |
| S5–S6 | history features; MATD3 diagnostics | no benefit; agents under-dose patients who tolerate full dose |
| S7–S8 | coordinated MATD3; n-step targets | MATD3 deficit closed, not better than TD3; n-step unstable |
| S9–S10 | engineering audit; clamp-free MATD3 + audit cohort | critics at chance; no gain; rule unbeaten |
| S11–S13 | offline critic experiments | ranking barely improved; the critic memorises its training patients |
| S14 | structured dose-effect critic | TD3 better than the original TD3, not better than the rule |

The full index, with configs, scripts, results and caveats for every study, is
[docs/research/index.md](docs/research/index.md).

## Reproducibility and research integrity

- **Version control.** Every study's code, configuration, gate records and summary results are in git, under tag
  `v2rl-snapshot-2026-11-20`.
- **Artifacts.** Trained checkpoints and per-episode evaluation tables (937 files, 1.59 GB) are listed with SHA-256 in
  `ARTIFACTS.sha256`, but are **not yet publicly hosted**. Without them, the reported v2 statistics cannot be
  recomputed from a clean clone. The tests that need them are marked `requires_artifacts` and are skipped. A
  present but corrupted artifact fails its test instead of being skipped.
- **Artifact tooling.** `python -m oncorl.artifacts status` and `verify` check local copies against
  `ARTIFACTS.sha256`. `fetch` installs a registered bundle from a **local** archive, with hash, path and
  overwrite checks. Remote hosting is **not implemented**: the registry `artifacts/bundles.json` lists no bundles or
  URLs, and nothing is downloaded.
- **Run provenance.** New runs of `scripts/v2rl_train.py` write `run_metadata.json`: git commit and dirty state,
  environment and package versions, configuration and source-file hashes, and output-file hashes. It changes no other
  output, and `--no-provenance` turns it off. Runs made before 2026-11-20 have no such file.
- **Tests.** In the verified environment, after Phase 2 Batch 0: **484 passed** in the working copy with every
  artifact present, and **474 passed with 10 expected skips** in a fresh clone. After Batch 1, which added provenance
  and artifact tests: 565 passed, and 555 passed with 10 skips. After Batch 2, which added the canonical statistics
  tests: 754 passed, and 741 passed with 13 skips. After Batch 3 (canonical evaluation, calling modes): 854 passed,
  and 838 passed with 16 skips. After Batch 4 (measured-only policy interface): 908 passed, and 892 passed with 16
  skips. After Batch 5 (cohort ledger and research diagnostics): 1018 passed, and 1000 passed with 18 skips. After
  Batches 6A and 7 (agent and study registries): 1238 passed, and 1217 passed with 21 skips. These are observed counts,
  not permanent guarantees.
  They change as tests are added, and other platforms skip some exact-only golden comparisons
  ([details](docs/guides/reproducibility.md#2-tests)).
- **Safeguards.** Pre-registered gates, a one-shot audit cohort, a test cohort never used by the RL pipeline,
  hash-frozen statistics and configs, every seed reported, and failed seeds never replaced.
- **Corrections** are published in [docs/research/errata.md](docs/research/errata.md). The integrity record is in
  [docs/research/integrity.md](docs/research/integrity.md).

## Limitations

- Synthetic patients and a jointly unvalidated model. Severe-neutropenia days are a haematological surrogate; there is
  no febrile neutropenia, G-CSF or survival modelling.
- The ANC parameter sets disagree considerably. The tumour model's resistance clock may reward front-loading for
  model-specific reasons.
- Five seeds per arm make the studies exploratory. Intervals that include zero are not evidence of equivalence.
- Agents were trained on clean observations, so noisy-observation results are off-distribution.

Full list: [docs/limitations.md](docs/limitations.md).

## Documentation

| | |
|---|---|
| [docs/index.md](docs/index.md) | documentation map by audience |
| [Architecture](docs/guides/architecture.md) · [Algorithms](docs/guides/rl_algorithms.md) · [Baselines](docs/guides/baselines.md) | how the system works |
| [Agent registry](docs/guides/agents.md) · [Study registry](docs/guides/studies.md) | adding agents and declaring comparisons (with a contribution checklist) |
| [Reproducibility](docs/guides/reproducibility.md) · [Evaluation](docs/guides/evaluation.md) · [Statistics](docs/guides/statistics.md) · [Diagnostics](docs/guides/diagnostics.md) · [Limitations](docs/limitations.md) | running it, evaluating and analysing it, and what it cannot show |
| [Research index](docs/research/index.md) · [Errata](docs/research/errata.md) · [Integrity](docs/research/integrity.md) · [Cohort ledger](docs/research/cohort_ledger.md) | the research record |
| [Pharmacometric simulator](docs/pharmacometric_v2.md) · [v1 benchmark](docs/v1_ahn_benchmark.md) | model and benchmark references |
| [showcase/README.md](showcase/README.md) | showcase developer notes |

## Project status

The research phase reported here was completed on 2026-11-16 and preserved on 2026-11-20. Trained artifacts are not
yet published, and the repository has no licence yet (see below).

## References

- **Simulator sources:** Ozawa et al. 2007 (*Cancer Sci* 98:1985–92; PK and a neutrophil model); Friberg et al. 2002
  (*J Clin Oncol* 20:4713–21); Hansson et al. 2010 (*Cancer Chemother Pharmacol* 65:839–48); Kloft et al. 2006
  (*Clin Cancer Res* 12:5481–90, as reprinted in Netterberg et al. 2017); Krishnan et al. 2021 (*CPT Pharmacometrics
  Syst Pharmacol* 10:511–21). Provenance of every parameter: `src/oncorl/pmx/parameters.py`,
  [docs/pharmacometric_v2.md](docs/pharmacometric_v2.md).
- **v1 benchmark:** Luo et al. 2024, *DTR-Bench* (arXiv:2405.18610); Ahn & Park 2011, *BioSystems* 106:121–129.
- **TD3:** Fujimoto, van Hoof & Meger 2018, ICML (arXiv:1802.09477).

## Acknowledgements and licence

Northeastern University CS5180 research project. A teammate contributed research on the multi-agent architecture.

**No licence has been chosen for this repository yet**, so default copyright applies. The showcase app code in
`showcase/huggingface_space/` and `showcase/static_src/` has its own MIT licence file.
