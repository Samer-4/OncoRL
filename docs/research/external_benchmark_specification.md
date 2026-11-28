# External literature benchmark: pre-registered specification

> **Simulation only.** Synthetic patients from published population models; no clinical claim. Committed **before**
> any comparative result was generated (branch `research/external-literature-benchmarking`, from
> `research/root-cause-investigation` at `6d792fc`). Deviations are recorded in the report, never edited in here.

## 1. Research questions

- **RQ1 (primary).** Does the frozen noise-aware lexicographic TD3 (LXn) achieve higher matched-toxicity tumour control
  than published chemotherapy optimisation algorithms, adapted to the OncoRL docetaxel simulator under equal
  information?
- **RQ2.** Does any published competitor beat LXn?
- **RQ3.** Where does the strongest optimised adaptive rule stand?
- **RQ4.** What does each approach cost in computation?
- **RQ5 (mechanism).** Does Bayesian inference improve patient-specific toxicity prediction? Does recurrence extract
  useful history? Do planners benefit from mechanistic simulator knowledge? Are tolerant patients under-dosed and
  sensitive patients over-exposed?
- **RQ6 (Track B, exploratory).** How do TD3 and recurrent TD3 behave in the published AhnChemoEnv, and does the
  lexicographic mechanism transfer?

## 2. Hypotheses

- **H1 (primary):** for each deployable competitor X, adj(LXn) − adj(X) > 0 (held-out cohort, medium noise).
- **H2:** adj(LXn) − adj(RULE) > 0. Prior evidence (root-cause report §4: +0.052 on validation 100–199) is
  exploratory, because LXn was chosen as the foundation on that partition.
- **H3:** the full-information oracle exceeds every deployable arm (headroom exists).
- **H4 (secondary):** recurrent TD3 beats its feed-forward control (same code, objective, noise training and budget).
- **H5 (secondary):** the common-objective DA-MCTS beats the published-objective DA-MCTS on adj.

No hypothesis is directional in favour of LXn beyond H1/H2. Negative and null results are reported equally.

## 3. Arms (Track A, OncoRL docetaxel simulator, unmodified)

| label | arm | status | seeds | checkpoint / budget |
|---|---|---|---|---|
| LXn | noise-aware lexicographic TD3, **frozen** (`results/studies/lexmarl_k10/runs/lex_noise_k10`) | champion | 0–4 | patient-level rule (`selection_choice.json`: ep 2999, 2499, 2749, 1499, 1999) |
| TD3 | standard population-constrained (Lagrangian) TD3, **frozen** (`results/v2rl/pilot/td3_clean_k10`, A1), clean training | repository baseline | 0–4 | `best.pt` (historical rule) |
| RULE | strongest optimised adaptive rule: generalised titration `T_s90_d30_u20_th1.5` (root-cause `TN` family, κ = 10, tuned on training patients 0–99) | baseline | — | deterministic |
| RTD3 | recurrent TD3 (Kiram et al. 2026; Ni et al. 2022 architecture), faithful adaptation | literature B | 0–4 | `best.pt` (historical rule, the criterion of its scalar objective); patient-level rule as sensitivity |
| FF | feed-forward control of RTD3 (identical code with `rnn = none`) | control for H4 | 0–4 | as RTD3 |
| MCTS-G | Bayesian DA + MCTS (Maier et al. 2021, DA-RL Algorithm 1), **published grade objective** | literature A | planner seed 0 | 400 simulations / decision, M = 1000 particles |
| MCTS-T | the same planner with the **common objective** (TC − μ·(DSN − 10)⁺), μ ∈ {0.05, 0.2} selected in Stage 2 | literature A | planner seed 0 | as MCTS-G |
| OC-N | open-loop optimal control for the nominal patient (Eastman et al. 2021), joint DSN ≤ 10 under all four ANC models | literature C | — | deterministic |
| OC-NN | nearest-neighbour trajectory optimal control (Eastman et al. NTNOC): library of oracle trajectories of training patients 200–449, matched on measured observations | literature C | — | deterministic |
| ORACLE | privileged full-information greedy maximum feasible dosing (root-cause oracle), B = 10 | **reference only** | — | deterministic |

**Excluded:** the DDQN agent of Eastman et al. It is trained on the nominal patient only, and its contribution is
covered by the two optimal-control comparators. Maier's MAP-guided, DA-guided and PK-guided comparators are also out:
the DA component is kept inside DA-RL, and PK sampling is not observable in OncoRL. Exclusion reasons are in the
literature file.

Inclusion criterion for a literature method: published methodology accessible, and reconstructable in OncoRL without
inventing core components. Every adaptation is labelled "faithful adaptation", never "reproduction".

## 4. Method-specific settings (pre-registered)

### A. Maier DA-MCTS

Settings, with deviations from Maier:

- **Particle filter:** M = 1000 particles. They are training patients 500–749 under every one of the four ANC models,
  each with its own simulator state. Likelihood: ANC log-SD 0.20 and scan log-SD 0.205, fixed whatever the evaluation
  noise. Multinomial resampling when ESS < M/2.
  - *Deviation:* no rejuvenation, and each particle keeps its own between-occasion deviates.
- **Offline UCT table:** training patients 750–999 under the four ANC models. Grade-history states. 17 actions: hold,
  then 25–100 mg/m² in steps of 5. c_UCT = 3, uniform rollouts.
  - *Deviation:* 10⁵ episodes, against Maier's 10⁶.
- **Online PUCT:** c = 30 × the offline constant; priors from a kernel-smoothed Boltzmann (τ = 1); ε = 0.1 greedy
  rollouts on the table.
  - *Deviation:* 400 simulations per decision, against Maier's 2500–4500. This is an explicit compute reduction.
- **First decision:** taken from the offline table.
- **Objectives:**
  - grade: rewards −1 / +1 / −2, γ = 0.5;
  - tc: TC − μ(DSN − 10)⁺, γ = 1.
- **Stage 2:**
  - Choose μ by the highest adj on development patients (validation 25–49 × 4 ANC models, medium noise).
  - Planning-budget curve: 100 / 400 / 1000 simulations per decision on the same episodes, if compute allows.

### B. Recurrent TD3

Starting configuration:

- **Architecture:** LSTM with 128 units; embeddings of 32 (observation) and 16 (action); [256, 256] actor head and
  twin critic heads; embedded shortcut of the current observation.
- **Optimisation:** learning rate 3e-4; batch of 64 whole episodes; τ 0.005; policy noise 0.2, clip 0.5; delay 2;
  exploration 0.1; gradient clip 10.
- **Protocol:** 3000 episodes, 100 warm-up episodes, 2 updates per step, selection every 250 episodes. Training
  observation noise is the champion's mixture.
- **Objective:** the standard Lagrangian of standard TD3.
- **History input:** (a_{t−1}, o_t). The preprint's r_t is omitted for information parity, because OncoRL rewards use
  the true tumour and the true ANC.

**Stage 2 tuning:** 4 configurations × seeds {0, 1} × 1000 episodes.

- C0 = default; C1 = learning rate 1e-3; C2 = GRU; C3 = exploration 0.15.
- Criterion: the mean over seeds of the best historical selection score, measured on the selection episodes (validation
  0–24 × 4 ANC models, training-noise mixture).
- Ties go to C0. The winner is trained for seeds 0–4 × 3000 episodes.
- FF uses the same winner with `rnn = none`, and is not tuned separately. This is disclosed as a possible disadvantage
  for FF.

### C. Optimal control (Eastman)

- **OC-N:** greedy maximum feasible dosing, 0.5 mg/m² grid, for the nominal patient (all random effects zero), feasible
  under all four ANC models.
- **OC-NN:** 1-nearest-neighbour on standardised measured base features.
  - Library: the greedy-oracle trajectories of training patients 200–449 × 4 ANC models (1000 trajectories).
  - Library episodes are simulated under the training-noise mixture.

## 5. Information parity

- Every deployable arm decides from the measured record only: `MeasuredView`, or the champion's measured observation
  vector, which is computed from it.
- No deployable arm reads true parameters, true states, the ANC-model identity, noise realisations or future
  measurements.
- Planners know the simulator **structure** and the population distribution (model-based access). This is disclosed as
  an advantage distinct from patient-specific leakage.
- ORACLE uses the true patient and is reported separately, never in a contrast family.
- Constraints are identical for every arm, because they are enforced by `DosingEnv`: dose range [0, 100], holds below
  5 mg/m², the mandatory ANC < 1.5 hold, 21-day courses or 7-day rechecks, labs on days 7 and 14, scans on days
  63/126/189, and the 168-day horizon.

## 6. Patient sets

All cohorts come from `docs/research/cohort_ledger.md`.

| set | patients | use |
|---|---|---|
| train | cohort 0 (sampler) | learned arms |
| tune / priors | train 0–99 (rules), 200–449 (OC-NN library), 500–749 (DA particles), 750–999 (offline table) | method construction |
| selection | validation 0–24 × 4 | checkpoint selection, RTD3 tuning |
| dev | validation 25–99 (25–49 for screening) | Stage 2 only |
| validation | validation 100–199 × 4 | Stage 3 validation analysis (secondary; reused across studies, LXn chosen on it) |
| **heldout** | **new cohort 11 `external_benchmark_test`**, patients 0–199 × 4 | **Stage 4 primary**, one-shot |

The ledger's `test` cohort (index 2) is never built by RL code (repository rule). The benchmark's held-out cohort is
therefore a new pre-registered cohort, following the precedent of the one-shot audit cohort (index 3). It is
registered before any patient is drawn.

Its evaluation runs once, after `results/studies/external_benchmark/heldout/preregistration.json` freezes:

- every checkpoint hash;
- every rule and planner parameter;
- the cohort hash;
- the analysis code hash.

The code refuses otherwise. If the freeze cannot be reached in the compute budget, the held-out cohort stays
untouched.

## 7. Observation conditions

- **Primary:** medium noise.
- **Secondary:** clean noise.
- **Robustness:** low and high noise, for learned arms and rules only (planner cost).
- Noise is common-random-number coupled: it is indexed by calendar day and scan index for each patient × ANC model, so
  identical lab days get identical perturbations under any schedule (`oncorl.v2rl.noise`).

## 8. Metrics

- **Primary:** adj = TC − F(DSN). F is the piecewise-linear frontier through the 10 tuned TN rules (κ 4–20), evaluated
  on the same episodes. **Common toxicity support** is the frontier's DSN range; an arm whose mean DSN falls outside
  is flagged unsupported, and no claim is made from extrapolation.
- **Secondary:**
  - TC; final relative SLD; DSN; budget violation share P(DSN > 10); mean excess days; ANC nadir; prolonged severe
    neutropenia;
  - cumulative dose; relative dose intensity (cumulative dose / 800); holds (forced and requested);
  - adj against the published titration frontier;
  - subgroups: tolerant vs sensitive (fixed 100 mg/m² keeps DSN ≤ 10 or not), and tumour-sensitivity tertiles of the
    true drug-effect parameter (post hoc labels, never used by a policy);
  - seed stability; training cost (transitions, updates, parameters, wall time); decision latency; simulator calls.

## 9. Statistical analysis

The canonical method of `oncorl.v2rl.stats` applies:

- `Panel` with patient × ANC-model rows;
- a hierarchical bootstrap that resamples patients with all their ANC rows, crossed with seeds (2000 replicates);
- a seed-level t interval.

Deterministic arms are replicated over the champion's five seed labels in their own family. This equals the
canonical one-sample treatment against a fixed comparator.

**Confirmatory family:** LXn − X for X in {RULE, TD3, RTD3, MCTS-G, MCTS-T, OC-N, OC-NN} (m = 7), on adj, held-out,
medium noise.

- **Bonferroni:** each test uses two-sided 1 − 0.05/7 intervals.
- **Superior / inferior:** both the bootstrap and the t interval exclude 0 on the same side.
- **Equivalent:** both 1 − 2·0.05/7 intervals lie inside ±0.05 (TOST).
- **Inconclusive:** otherwise.

**Practical significance:** |Δadj| ≥ 0.05.

Unadjusted 95% calls are reported as secondary. Secondary contrasts (H4, H5, other conditions) are descriptive with 95%
intervals. Thousands of episodes are never treated as independent runs: the seed is the unit for training variability,
and the patient for patient variability.

## 10. Execution stages and stopping

1. **Smoke:** every arm trains or plans, produces valid actions and finite metrics, and saves and reloads.
2. **Screening (Stage 2):** RTD3 tuning (§4B) and MCTS μ / budget (§4A), on selection and dev data only.
3. **Full scale:** RTD3 and FF at 5 seeds × 3000 episodes; validation evaluation of every arm (medium; clean where
   affordable). Stored LXn, TD3 and RULE rows are reused only after a bit-identity spot check.
4. **Freeze, then held-out:** run in the priority order below.

Held-out priority:

1. LXn, RULE, TD3, ORACLE;
2. RTD3, FF;
3. MCTS-G and MCTS-T (medium);
4. OC-N and OC-NN;
5. clean for all;
6. low and high (learned arms and rules).

An arm is reported on the held-out cohort only if its shard is complete. Unfinished work is labelled unfinished.

Track B starts only if Track A Stage 4 is running, and is reported separately.

## 11. Track B (AhnChemoEnv, exploratory)

- **Environment:** the pinned upstream DTRGym AhnChemoEnv (`src/oncorl/envs/ahn_chemo.py`, commit `1f4fed4`), with
  dynamics and reward unmodified.
- **Plan:** reproduce TD3 (S0 protocol) and recurrent TD3 on the preprint-like partially observed setting. Upstream
  setting 4 is used, because the preprint's custom noise levels are unreported.
- **Lexicographic mapping:** only if time remains. Toxicity is normal-cell depletion; priority 1 is to keep
  N ≥ 0.7·N₀ (the environment's death boundary) with a patient-level chance constraint; priority 2 is the remaining
  reward terms.
- No OncoRL budget or number is transferred.
