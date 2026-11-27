# Full-scale lexicographic SAC and multi-agent SAC: experimental specification

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness.

- Study id: `sac_full_scale`. Branch `research/sac-full-scale`, started from `130f856` (the completed
  `research/architecture-screening`; `main` = `origin/main` = `58022d8`, untouched).
- Written and committed before any full-scale training. Later changes are listed in the report under "deviations".
- Code: the unchanged screening sandboxes (`src/oncorl/v2rl/contrib/screening/`) plus a thin study package
  (`src/oncorl/v2rl/contrib/sac_full/`: parity audit, campaign definition, report). Outputs:
  `results/studies/sac_full_scale/`.

## 1. Question and post-screening protocol decision

**Question.** At full scale (5 seeds × 3000 episodes), does lexicographic multi-agent SAC beat the tuned ANC-guided
rule, noise-trained lexicographic TD3 and single-agent lexicographic SAC at matched toxicity?

**Shortlist (a post-screening protocol decision, directed by the investigator).** S0 (noise-trained lexicographic TD3),
S1 (lexicographic SAC) and S3 (lexicographic multi-agent SAC) continue.
- These are the three sandboxes classified PROMISING by the pre-specified Stage 1 rule
  (`results/studies/screening_stage1/report/classification.csv`).
- The Stage 1 rule also recommended S4 (MAPPO) and S6 (MATD3) for extended training, as INCONCLUSIVE with a positive
  trend. They are **not** continued here, by the investigator's decision:
  - S6's full-scale behaviour is already known from `lexmarl_k10` (MAn);
  - S4's toxicity specialist was inert under its flagged state-level gate.
- PPO, MAPPO, MADDPG and MATD3 implementations and results are preserved unchanged. No further resources are
  allocated to them.
- Stage 2 (1000 episodes) is skipped, as directed. The Stage 3 configurations prepared during screening are used
  unchanged.

**Selection bias disclosed.** S1 and S3 were shortlisted from results on validation 25–99 (the screening partition).
Their results on that partition are therefore **not** an independent replication. The primary analysis uses
validation 100–199, which the screening did not touch. It has, however, been reused by every earlier study (audit F7),
so this study is exploratory and its reporting-set results are not independent confirmation.

## 2. Arms

| arm | sandbox | configuration | runs |
|---|---|---|---|
| A | S0 noise-trained lexicographic TD3 | `configs/screening/stage3/s0.yaml` ≡ `configs/lexmarl/lex_noise_k10.yaml` | **reused**: `results/studies/lexmarl_k10/runs/lex_noise_k10` (LXn), seeds 0–4 |
| B | S1 lexicographic SAC | `configs/screening/stage3/s1.yaml` (unchanged) | new, seeds 0–4, 3000 episodes |
| C | S3 lexicographic multi-agent SAC | `configs/screening/stage3/s3.yaml` (unchanged) | new, seeds 0–4, 3000 episodes |

**Arm A reuse, verified before this commit** (`python -m oncorl.v2rl.contrib.sac_full verify-arm-a` →
`results/studies/sac_full_scale/verification/arm_a_reuse.json`, `reuse_justified: true`).
- **Configuration.** The S0 Stage 3 configuration differs from the LXn runs' saved configuration only in the group name
  and in schedule overrides equal to the historical defaults; the effective experiment is identical.
- **Integrity.** All five LXn runs completed 3000 episodes with a checkpoint selection, and all 93 LXn artifacts
  (runs, evaluation rows, probe rows) match `lexmarl_k10/ARTIFACTS.sha256`.
- **Selection inputs.** The rule's metrics on the mixture selection set are identical in both studies.
- **Bit-identical reproduction.** A fresh S0 Stage 3 run of seed 0 reproduces LXn's first 250 episodes, its first
  selection evaluation and its episode-249 snapshot (70 network, target-network and generator tensors) exactly.
- **Reused outputs.** LXn's selection (patient-level rule) and its evaluation rows (`lexmarl_k10/eval_parts/lex_noise`:
  reporting and confirmation sets, clean and medium, last.pt, historical rule) are reused, as is its critic probe.

**Arms B and C** start fresh from the pre-specified Stage 3 configurations. No screening checkpoint is continued. All
completed seeds are reported.

## 3. Historical configuration parity

Read from the saved run configurations and code constants (`python -c "from oncorl.v2rl.contrib.sac_full.parity import
audit"`; `results/studies/sac_full_scale/parity/`).

**Identical across historical coordinated MATD3 (C1), historical noise-trained lexicographic MATD3 (MAn) and Arms A–C:**
- cohort master seed 20261112 and training patients (train cohort 0, `TrainSampler`);
- the four ANC models; horizon 168 / outcome day 189; cycle 21 / hold recheck 7 days;
- dose range 0–100 mg/m², minimum administered 5; mandatory hold if measured ANC < 1.5; lab draws on days 7 and 14;
- Ozawa circ0 5; resistance scale 1; base observation layout; noise master seed 7000001;
- 3000 episodes, warm-up 100, 2 updates per step, selection every 250 episodes on validation 0–24 × 4 ANC models;
- γ = 1 per cycle; seeds 0–4; critics on the executed request;
- 256×256 networks, batch 256, buffer 200 000, τ 0.005;
- evaluation on validation 100–199, noise replicate 0;
- the same simulator code (unchanged since the historical runs; frozen-file tests).

**Differences, each justified:**

| setting | C1 | MAn | Arm A | Arm B | Arm C | justification |
|---|---|---|---|---|---|---|
| training observation noise | clean | mixture | mixture | mixture | mixture | the shortlist trains under the noise mixture (screening §3); C1 is a clean-trained comparator, labelled as such |
| toxicity objective | pooled Lagrangian E[DSN] ≤ 10 | lexicographic patient budget 10 days | same | same, gate on a sampled action | same, gate on a sampled ceiling | the ANC-first lexicographic foundation; C1 uses the historical pooled objective (a different formulation) |
| tumour objective | tumour − λ·cost | Q_T (min) | Q_T (min) | soft Q_T (entropy) | soft Q_T (oncology entropy only) | SAC's maximum-entropy objective (algorithm-required) |
| agents / coordination | 2, sequential ±20 mg/m² | 2, ceiling × fraction | 1 | 1 | 2, ceiling × fraction | architecture under study; C1's coordination differs |
| exploration | Gaussian 0.15 | Gaussian 0.15/√2 each | Gaussian 0.15 | policy sampling, auto-α | policy sampling, auto-α per specialist | algorithm-required |
| target smoothing / policy delay | 0.2 / 2 | 0.2/√2 / 2 | 0.2 / 2 | stochastic target action / 1 | stochastic / 1 | algorithm-required (SAC updates the policy every step) |
| pre-activation bound | none | 3 | none | n/a (log σ clipped) | n/a | MATD3-specific saturation fix; SAC bounds log σ instead |
| learning rates | 3e-4 | 3e-4 | 3e-4 | 3e-4 (+ α 3e-4) | 3e-4 (+ α 3e-4 each) | SAC temperature (algorithm-required) |
| checkpoint selection | historical rule, clean set | patient-level rule (α = 0.10), mixture set | same as MAn | same | same | the lexicographic arms' pre-specified rule; C1's historical rule is kept as its own |
| critics | Q×2 on the Lagrangian reward | Q_T×2, Q_C×2, P̂ | same | soft Q_T×2, Q_C×2, P̂ | same, centralised | formulation |
| actor parameters | 141,570 | 141,570 | 73,217 | 73,474 | 142,084 | architecture; no capacity-matched control in this sprint (§8) |

No hyper-parameter was tuned for this experiment, and none on the reporting patients. Simulator experience is matched
in episodes and simulated patient-days (189 per episode). Transitions and gradient updates differ, because holds add
7-day recheck visits and the algorithms differ. Both are recorded and reported.

## 4. Isolation, cohorts and leakage

The screening sandbox guarantees apply unchanged:
- one OS process per run, owning its environment, RNG streams, networks, optimisers, replay, estimator, checkpoints
  and output directory;
- no shared mutable state, and no observation normalisation;
- evaluation never updates a learner.

| role | patients |
|---|---|
| training | train cohort 0 |
| checkpoint selection | validation 0–24 (mixture assignment) |
| screening partition | validation 25–99. Used for the shortlist; here a non-independent replication only |
| **primary evaluation** | validation 100–199 |
| sealed test / audit | refused |

No evaluation patient influences any gradient, estimator or selection. The screening gates
(`tests/test_screening.py`), including the leakage, isolation and cross-sandbox contamination tests, and the full
regression suite are rerun before training.

## 5. Evaluation

**Arms B and C.** Primary checkpoint by the patient-level rule. Validation 100–199 and 25–99, clean and medium.
last.pt and the historical-rule checkpoint on validation 100–199 as sensitivity analyses (the historical rule is
recorded as `best.pt` by the trainer).

**Comparators, all evaluated by the same evaluator on the same keys and noise realisations:**

| label | arm | training noise / objective | source |
|---|---|---|---|
| D | tuned titration κ10 rule (frontier: κ5–κ20 rules) | — | `results/v2rl/structured_critic/online/eval` |
| A1 | original TD3 | clean / pooled Lagrangian | same |
| A2 | structured-critic TD3 | clean / pooled Lagrangian | same |
| HM | hard-min MATD3 (executed critic) | clean / pooled Lagrangian | same |
| C1 | coordinated (sequential) MATD3 | clean / pooled Lagrangian | same |
| CB | bounded coordinated MATD3 | clean / pooled Lagrangian | same |
| CS | structured-critic coordinated MATD3 | clean / pooled Lagrangian | same |
| LXh | lexicographic TD3, historical selection | clean / lexicographic | `anc_first_k10/eval_parts/lex_k10` |
| LX | lexicographic TD3, patient-level selection | clean / lexicographic | `lexmarl_k10/eval_parts/lex_clean` |
| MA | lexicographic MATD3 | clean / lexicographic | `lexmarl_k10/eval_parts/lmatd3_clean` |
| MAn | lexicographic MATD3, noise-trained | mixture / lexicographic | `lexmarl_k10/eval_parts/lmatd3_noise` |
| A = LXn | lexicographic TD3, noise-trained (Arm A) | mixture / lexicographic | `lexmarl_k10/eval_parts/lex_noise` |
| B = SAC | lexicographic SAC | mixture / lexicographic | new |
| C = MASAC | lexicographic multi-agent SAC | mixture / lexicographic | new |

- **Excluded:** the medium-noise-trained historical TD3/MATD3 runs (`results/v2rl/pilot/*_medium_k10`). Their stored
  evaluation uses an older, incompatible schema.
- **Interpretation:** comparisons with clean-trained or pooled-Lagrangian arms do **not** isolate architecture. They
  are labelled with their training noise and objective.

**Endpoints:**
- matched-toxicity TC (adj; polyline through the tuned κ5–κ20 rules on the same patients and noise), with the dense
  and hindsight frontiers (method of `lexmarl`);
- mean DSN; share of patient-episodes with DSN > 10 and mean excess; prolonged severe neutropenia; nadir < 0.2;
- ANC recovery (share of visits with true pre-dose ANC ≥ 1.5, mandatory holds);
- cumulative dose, and dose and TC by sensitivity group; mean |Δdose|;
- voluntary and mandatory holds; premature discontinuation;
- critic dose-direction accuracy (probe of ANC-first §7: validation 100–149, clean, second administered dose,
  d0 ± 10/20 mg/m²; Arms B and C new, Arm A reused);
- seed-level results, results per ANC model, clean versus medium, and compute.

## 6. Primary contrasts, multiplicity and claims

**Primary family** (validation 100–199, medium noise, patient-level-rule checkpoints, adj):

| id | contrast |
|---|---|
| P1 | MASAC − D |
| P2 | MASAC − LXn |
| P3 | MASAC − SAC |
| P4 | SAC − LXn |
| P5 | SAC − D |

- A contrast is **called** when the hierarchical paired-patient bootstrap and the seed-level t 95% intervals both
  exclude zero (errata E2). Arms are independent seed families (Welch t), since their initial weights differ.
- **Multiplicity:** Bonferroni over the five, with the seed-level t at 1 − 0.05/5 = 99%.
- **Frontier robustness:** each primary contrast is also computed against the dense and the hindsight frontiers.
- **Secondary:** the same five on clean observations; every contrast in the replication views (validation 25–99, which
  is not independent for B and C, last.pt, and the historical rule); each new arm against every comparator.
- **Claim levels** for each of Achievement A (P1), B (P2) and C (P3), evaluated independently:
  - **established within this exploratory study**: called, Bonferroni-robust, and called under both alternative
    frontiers;
  - **supported but sensitive**: called at 95% but not robust to Bonferroni or to an alternative frontier (which ones is
    stated);
  - **not established**: not called. This is not equivalence: equivalence is declared only if both intervals lie
    within ±0.05;
  - **contradicted**: called in the opposite direction.
- **Safety trade-offs** are reported with every claim:
  - share of patients over budget, prolonged neutropenia, nadirs, sensitive-patient TC;
  - simulated budget satisfaction is not a clinical safety guarantee.

## 7. Multi-agent diagnostics (Arm C)

- **Decisions:** ceilings, fractions and executed doses; dose at the ceiling (f > 0.98); oncology dose more than
  5 mg/m² below the ceiling.
- **Holds and feasibility:** toxicity-specialist and oncology-specialist holds; executed infeasibility.
- **Patient specificity:** ceilings by sensitivity group, and the rank correlation of patient-mean ceiling with
  fixed-100 DSN.
- **Training statistics:** specialist gradient norms, temperatures, entropies and saturation.
- **Paired interventions** (validation 100–199, clean and medium, primary checkpoints):
  - oncology := ceiling (f ≡ 1) asks whether the oncology specialist adds value beyond always giving the maximum
    permitted dose;
  - toxicity := 100 asks whether the toxicity specialist adds value.
- **Comparison with historical MATD3** (MA, MAn: `lexmarl_k10` report) and with Stage 1 screening.

## 8. Attribution control: specified, not run in this sprint

A claim that specialization itself causes any advantage of Arm C needs a **single-agent decomposed SAC (SAC-SDC)**:
- one squashed-Gaussian network on the full 27-feature observation, with two heads (ceiling a_c and fraction a_f);
- the same composition d = f·c, critics, targets and toxicity and oncology objectives;
- a single entropy temperature on the joint (a_c, a_f) density with target entropy −2;
- one optimiser, with the tumour term normalised as in the `lexmarl` SDC (ŝ_O);
- about 142k actor parameters (hidden 362×362);
- 5 seeds × 3000 episodes under the same noise mixture and selection;
- primary contrast MASAC − SAC-SDC (medium).

A capacity-matched single-agent SAC (hidden 362×362, about 142k parameters) separates capacity from decomposition.
Neither is implemented or run in this sprint.

## 9. Gates before training

- `tests/test_screening.py` (50 gates, including the SAC and multi-agent SAC density, target, temperature, gradient,
  isolation, controlled-problem, resume, contamination, concurrency and regression tests) and the full suite pass;
- the parity audit is produced;
- the Arm A reproduction check passes;
- a 50-episode smoke run of each new arm with the Stage 3 configuration (seed 99) is checked.

Outcome before this commit (`results/studies/sac_full_scale/gates.json`): 57 screening gates and study tests
passed, the full suite passed (1368 tests), the Arm A reuse verification passed, and both smoke runs completed
50 finite episodes. No defect was found.

A defect found here is fixed and documented before training. From the start of training, arms, hyper-parameters,
selection and decision rules are frozen.

## 10. Resources

- **Launcher:** the screening launcher (memory-level gating, SIGSTOP/SIGCONT pauses, PID locks, failure detection,
  resource log, `caffeinate`), at most 4 concurrent training jobs.
- **Accounting:** episodes, transitions, simulated patient-days, critic and actor updates, wall time and pauses, per
  run.
