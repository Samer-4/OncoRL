# External literature benchmark: literature extraction

> **Simulation only; no clinical claim.** This file records what each candidate publication states, what only its
> code shows, what is missing, and how each method was adapted to the OncoRL docetaxel simulator. Extraction was
> done on 2026-11-28 from the sources listed below. Verbatim quotes, equations and file and line references are kept
> in the working extraction notes, which are not redistributed here. Downloaded third-party code was **read, never
> executed**.
>
> Source tags:
> - **[P]** paper
> - **[S]** supplement
> - **[A]** arXiv version
> - **[C]** official code
> - **[D]** derived by us
>
> Status labels:
> - *exact reproduction*: never claimed here;
> - *faithful adaptation*: the published method's essential components, re-expressed for OncoRL;
> - *approximate*: core components substituted;
> - *not reconstructed*.

## Summary

| | publication | accessible | official code | used as | label |
|---|---|---|---|---|---|
| A | Maier et al. 2021, *CPT:PSP* | paper, supplement, arXiv; publisher PDF 403 (XML used) | Zenodo 3967011 (MATLAB, 912 MB; 3 called functions missing) | MCTS-G, MCTS-T | faithful adaptation, with reduced planning budget |
| B | Kiram et al. 2026, arXiv:2605.02552 / ICECET 2026 | arXiv HTML, TeX, PDF; IEEE version paywalled | **none found** | RTD3 (+ FF control) | faithful adaptation, with hyperparameters from the cited architecture (Ni et al. 2022) |
| C | Eastman et al. 2021, *Sci Rep* 11:17882 | full article and supplement; bioRxiv preprint blocked (HTTP 429) | **none** ("requests for materials") | OC-N, OC-NN | faithful adaptation of the two optimal-control comparators; the DDQN agent is not reconstructed |
| — | AhnChemoEnv (DTRGym v0.1.0, `1f4fed4`) | source read | GitHub GilesLuo/DTRGym | Track B environment | pinned upstream (already used by OncoRL S0) |

## A. Maier et al. 2021: Bayesian data assimilation and reinforcement learning

**Citation.** Maier C, Hartung N, Kloft C, Huisinga W, de Wiljes J. Reinforcement learning and Bayesian data
assimilation for model-informed precision dosing in oncology. *CPT Pharmacometrics Syst Pharmacol*
2021;10(3):241–254. doi:10.1002/psp4.12588; PMID 33470053; PMC7965840; CC BY-NC 4.0. Code: doi:10.5281/zenodo.3967011.

### Published set-up

- **Indication and drug [P]:** paclitaxel-induced neutropenia in NSCLC, a paclitaxel-only model. The drug is given
  as a 3-hour infusion every 21 days for 6 cycles, with one dose decision per cycle.
- **Model [P][S][C]:**
  - PK: a three-compartment PK with nonlinear elimination and distribution (Joerger/Henrich), with covariates BSA,
    sex, age and bilirubin, and inter-occasion variability.
  - PD: the bone-marrow-exhaustion neutropenia model of Henrich et al. 2017.
  - Residual error: log-additive, σ² = 0.2652.
- **Observations [P][C]:** ANC on day 0 and day 15 of each cycle.
- **Action space [S][C]:** 39 doses, 60–250 mg/m² in 5 mg/m² steps.
- **State for RL [P]:** covariates plus the history of neutropenia grades. There are 32 covariate classes.
- **Reward [A][S][C]:** −1 for grade 0, +1 for grades 1–3, −2 for grade 4 (CTCAE thresholds 2.0 / 1.5 / 1.0 /
  0.5 ×10⁹/L, applied to the noise-free model nadir), with γ = 0.5. The published XML prints −1 for grades 1–3; the
  arXiv version, the supplement and the code all use +1, so we treat the XML as a typesetting error. The tumour is
  not modelled; neutropenia acts as the efficacy surrogate.
- **Offline RL-guided dosing [P Eq. 11–15][S 6.1][C `MCTS_Main1.m`]:**
  - Search: MCTS with UCT on grade-history states, with
    q + ε_c·√N(s)/(N(s,d)+1) and ε_c = 3·√(Σ γ^{k−1}(b−a)²), a = −2, b = 1.
  - Expansion and rollout: unvisited actions are tried first; uniform random rollouts run to the end of therapy; one
    node is expanded per episode; the backup is a running mean.
  - Patients: a fresh virtual patient per episode.
  - Scale: 10⁶ episodes per covariate class.
  - Deployment: a greedy look-up table.
- **Bayesian data assimilation [P Eq. 16–17][S §5][C]:**
  - Filter: a particle filter on an augmented state (model states plus parameters), with a covariate-adjusted prior
    drawn by log-normal Latin hypercube sampling.
  - Weights: a Gaussian likelihood on log-ANC.
  - Resampling: multinomial, triggered when ESS < M/2; duplicated particles get a tiny parameter jitter
    (rejuvenation, about 1e-5 relative).
  - Variability and smoothing: inter-occasion variability is redrawn each cycle; past paths are smoothed by
    resampling.
  - Size: M = 100 for DA-guided dosing and M = 1000 for DA-RL.
- **DA-RL [P Eq. 19, Algorithm 1][C `useDAMCTSDosing.m`, `runMCTS.m`]:**
  - Cycle 1 dose: taken from the offline table.
  - Later cycles: a fresh MCTS with PUCT, using prior probabilities from a kernel-smoothed Boltzmann distribution
    (τ = 1) of the offline values, and c = 30 × the offline constant [C].
  - Simulation: one posterior particle sampled per simulation; rollouts ε-greedy (ε = 0.1) on the offline table [C].
  - Budget: 4500 / 4000 / 3500 / 3000 / 2500 episodes for cycles 2–6 [C].
  - Root state: the grade of the posterior log-mean nadir; the dose is the greedy root action.
- **Comparators [P]:**
  - standard dosing (200 mg/m², −20% after an observed grade 4);
  - Joerger's PK-guided table;
  - MAP-guided dosing (utility −nadir² + 3·nadir, in the code only);
  - DA-guided dosing (minimise ⅔·P(g4) + ⅓·P(g0) for the next cycle).
- **Evaluation [P][C]:** one fixed virtual population of N = 1000. The metric is the percentage with grade 0 or grade
  4 per cycle. There are no confidence intervals, no repeated training runs, and no common noise across methods.
- **Results:** the paper prints no Figure 6 numbers. Our extraction recomputed them from the authors' released result
  files and checked them against the archived figure [D]. Pooled grade 4: standard 42.5%, PK-guided 25.9%, RL
  11.2%, MAP 14.7%, DA 4.2%, DA-RL 5.6%. Pooled grade 0: 10.2 / 23.5 / 12.7 / 15.0 / 16.0 / 9.9%.
- **Computational cost:** none reported. One released result file implies about 21,600 s (about 6 h) for the DA-RL
  treatment of one patient, on unknown hardware [D].
- **Gaps:**
  - `def_stateMatrixMCTS5`, `myEvent` and the `*Day15` evaluators are missing from the archive.
  - The offline training state is the noise-free nadir while deployment uses a noisy sample [C].
  - Table S2 variance scales differ from the code.

### Differences from OncoRL and adaptation (MCTS-G / MCTS-T)

| element | Maier et al. | OncoRL adaptation | kind |
|---|---|---|---|
| drug / model | paclitaxel; Henrich bone-marrow exhaustion; no tumour | docetaxel; Ozawa PK + four Friberg-type ANC parameter sets + Krishnan tumour model (unmodified simulator) | environment |
| decisions | 6 cycles; doses 60–250 mg/m² | visits before day 168 (8–24 with holds); hold + 25–100 mg/m² in 5 mg/m² steps (17 actions); holds and mandatory ANC < 1.5 holds enforced by the environment | adaptation |
| observations | ANC on days 0 and 15 | ANC at the visit plus interim days 7 and 14 (may be missing), scans on days 63/126/189 (`MeasuredView`) | environment |
| prior | covariate-adjusted NLME, LHS | particles are training-cohort patients 500–749 × all four ANC models (prior samples of the population model; the ANC model is unknown to the clinic). There are no covariate classes, because all OncoRL patients share the scenario baseline ANC | adaptation |
| particle filter | M = 1000; log-normal likelihood σ² = 0.2652; ESS < M/2 multinomial resampling; tiny jitter; IOV redrawn per cycle | M = 1000; log-normal likelihood with the anchor ANC SD 0.20 and the published scan SD 0.205, **fixed whatever the evaluation noise**; ESS < M/2 multinomial resampling; **no jitter**; each particle keeps its own between-occasion deviates | faithful, with two documented simplifications |
| tumour data | — | scans assimilated (an extension; needed for the common objective) | extension |
| offline table | UCT, 10⁶ episodes per class | UCT, **10⁵** episodes (training patients 750–999 × 4 ANC models), one class | reduced budget |
| online search | PUCT, c = 30×, Boltzmann + KDE priors, ε = 0.1 rollouts, 2500–4500 episodes per decision | identical rules, **400** simulations per decision (planning-budget curve in Stage 2) | reduced budget |
| objective | grade reward (−1 / +1 / −2), γ = 0.5 | **MCTS-G:** the same (published-method fidelity). **MCTS-T:** OncoRL common objective TC − μ(DSN − 10)⁺, γ = 1 | both evaluated |
| simulator access | the planner uses its own model; no misspecification | the planner uses the noise-free replica of each particle (bit-identical dynamics): structural knowledge disclosed as model-based access; no evaluation-patient parameter | disclosed advantage |

**Not reconstructed:**

- DA-guided dosing as a separate arm (the same DA inside DA-RL);
- MAP-guided dosing;
- PK-guided dosing, because OncoRL has no PK sampling;
- covariate classes, because there are no informative covariates.

## B. Kiram et al. 2026: recurrent TD3 under partial observability

**Citation.** Kiram FME, Youkana I, Saouli R, Susto GA, Kahloul L. Recurrent Deep Reinforcement Learning for
Chemotherapy Control under Partial Observability. arXiv:2605.02552v1 (submitted 2026-05-04; cs.LG; CC BY 4.0).
Published at ICECET 2026 (Rome), doi:10.1109/ICECET65726.2026.11632482; the IEEE version was not accessed.

### Published method [P]

- **Architecture:** follows Ni et al. 2022 (arXiv:2110.05038): separate LSTM history encoders for the actor and the
  critic, twin critics and target networks.
- **Inputs:** the history input is (a_{t−1}, r_t, o_t). The actor also receives o_t through a shortcut; the critic
  receives (o_t, a_t).
- **Replay:** whole episodes are stored; overlapping 32-step chunks are sampled with a zero initial hidden state, no
  burn-in, and masking at episode boundaries.
- **Training:** 4×10⁵ environment steps, 10 seeds. Evaluation runs 25 episodes every 5×10³ steps.
- **Partial observability:** the normal-cell count N is hidden; observation noise is multiplicative uniform; ODE
  derivatives get multiplicative Gaussian noise; PK/PD parameters are held fixed. The noise levels are **not
  reported**, and the preprint's configuration matches none of DTRGym's registered settings.
- **Not reported:** network sizes, learning rates, batch size, γ, τ, the TD3 noise parameters, delay, buffer,
  warm-up, the implementation used, and how "final performance" is computed.
- **Baselines:** feed-forward TD3, SAC and recurrent PPO (Stable-Baselines3). There is no rule baseline and no
  statistical test.
- **Table I (mean ± SD over 10 seeds):**

  | method | full observation | POMDP |
  |---|---|---|
  | rTD3 | 388.8 ± 4.6 | 380.4 ± 12.2 |
  | rPPO | — | 308.4 ± 37.0 |
  | TD3 | 367.7 ± 7.2 | −49.8 ± 252.2 |
  | SAC | 348.0 ± 4.4 | −154.1 ± 219.7 |

- **Official code:** none found. The paper, TeX and PDF contain no repository link, and searches of the authors'
  GitHub accounts, GitHub code search, Hugging Face and CatalyzeX found nothing.

### Defaults of the cited architecture

Source: Ni et al. 2022, ICML (arXiv:2110.05038v3, appendix), and pomdp-baselines commit `e7c19c3`.

- **RNN:** LSTM or GRU with 128 units (GRU was best on PyBullet).
- **Embeddings:** 32 / 16 / 16 for observation / action / reward.
- **Heads and optimisation:** [256, 256] policy and twin-critic heads; learning rate 3e-4; 64 sequences of length
  64; γ 0.99; τ 0.005.
- **TD3 constants:** exploration 0.1; target noise 0.2 / clip 0.5; **no policy delay** in their code.
- **Shortcuts:** an embedded current-observation shortcut for the actor, and an embedded observation-action shortcut
  for the critic.

None of these values can be attributed to the preprint itself.

### Adaptation (RTD3) and control (FF)

| element | published / cited | OncoRL | kind |
|---|---|---|---|
| encoder | LSTM, separate actor and critic RNNs | LSTM 128 units, separate; twin heads on one critic RNN (as in Ni's code) | faithful |
| history input | (a_{t−1}, r_t, o_t) | **(a_{t−1}, o_t)**: OncoRL rewards are computed from the *true* tumour size and *true* ANC, so feeding r_t would leak hidden state no other arm receives | information parity |
| observation | [T, I, B] (Ahn) | the champion's 27 measured base features | environment |
| chunks | 32 steps, zero initial state, no burn-in, masked | whole episodes (8–24 decisions < 32), zero initial state, padded and masked | faithful |
| sizes / learning rate / batch | not reported → Ni defaults | embeddings 32 / 16, heads [256, 256], learning rate 3e-4, 64 episodes per batch | cited defaults |
| TD3 constants | "TD3" | Fujimoto defaults (exploration 0.1, noise 0.2 / 0.5, delay 2) | faithful to TD3 |
| objective | the environment's scalar reward | the repository's standard scalar objective (tumour − λ·cost with dual ascent to E[DSN] ≤ 10, as standard TD3) | adaptation |
| budget | 4×10⁵ steps | the established OncoRL protocol: 3000 episodes, 100 warm-up, 2 updates per step; champion's noise-mixture training; Stage 2 tuning of 4 configurations | protocol |
| control | — | FF: identical code with `rnn = none` (isolates recurrence) | added control |

## C. Eastman et al. 2021: reinforcement learning versus classical optimal control

**Citation.** Eastman B, Przedborski M, Kohandel M. Reinforcement learning derived chemotherapeutic schedules for
robust patient-specific therapy. *Sci Rep* 2021;11:17882. doi:10.1038/s41598-021-97028-6.

### Published set-up [P][S]

- **Model:** the Panetta two-compartment proliferative/quiescent ODE. Cancer parameters come from a paclitaxel
  modelling paper. Toxicity is a separate bone-marrow copy of the same ODE (γ 1.470, δ 0, α 5.643, β 0.480,
  λ 0.164 d⁻¹). There is no PK model, no neutrophil model, and no noise.
- **Patient variability:** the four non-zero bone-marrow parameters are scaled by U[1−k, 1+k] factors (Latin
  hypercube), with k = 0.15, 0.20, 0.25.
- **Control problem:** maximise ∫(P_bm + Q_bm − (b/2)(1−f)²) over 21 daily decisions, with 11 dose levels and no
  toxicity constraint. The tumour is not in the objective. **s and b are not reported.**
- **RL (deep double Q-learning):**
  - Input: a 10-day window of relative bone-marrow mass plus the day index.
  - Network and optimisation: MLP 64/96, learning rate 0.003809, batch 96, discount 0.9553 (from 100 Bayesian
    optimisation trials).
  - Training: 5000 warm-up steps, ε annealed over 25k steps; trained on the nominal patient only.
- **Optimal control (GEKKO / APOPT, discretised):**
  1. The **nominal OC**: the open-loop optimum for the nominal patient, replayed for every patient.
  2. A per-patient optimum, used only to normalise scores (score 1 = optimal).
  3. **NTNOC**: the optimal trajectories of 1000 training patients, with the dose of the training state nearest to
     the current 10-day window applied.
- **Results (200 test patients per k):**
  - RL medians are 0.991 / 0.992 / 0.991. Nominal-OC medians are 0.976 / 0.962 / 0.940 (means 0.941 / 0.902 /
    0.879).
  - Wilcoxon tests favour RL over nominal OC at all k.
  - NTNOC beats RL at k = 15% (mean difference ≈ −0.007) and loses at 20% and 25%.
- **"Robust" and "patient-specific":**
  - "Robust" means empirical insensitivity of the normalised score to parameter perturbations; there is no
    robust-control formulation.
  - "Patient-specific" means closed-loop feedback; parameters are never estimated.
- **Inconsistencies:** the stated input dimension does not match the state vector, and text medians differ from the
  figure captions.

### Adaptation (OC-N, OC-NN)

| element | published | OncoRL | kind |
|---|---|---|---|
| nominal OC | open-loop optimum for the nominal patient, discretised (GEKKO) | open-loop greedy maximum feasible dosing (0.5 mg/m² grid). It equals a differential-evolution optimum in every root-cause development pair (TC is monotone and concave in dose, root-cause M1). Nominal patient = all random effects zero, feasible (DSN ≤ 10) under **all four** ANC models | faithful |
| objective | bone marrow − dose penalty, unconstrained | max TC s.t. DSN ≤ 10 (the OncoRL problem the OC must solve) | adaptation |
| NTNOC | 1000 training optima; nearest 10-day window | 1000 privileged-oracle trajectories (training patients 200–449 × 4 ANC models), simulated under the training noise mixture; 1-NN on the 27 standardised measured features | faithful |
| DDQN agent | nominal-patient training | **not reconstructed:** its contribution, robustness of feedback over open-loop control, is represented by OC-NN versus OC-N and by the learned arms; s and b are unreported | excluded |

## D. AhnChemoEnv (Track B)

Source: DTRGym v0.1.0, GitHub GilesLuo/DTRGym at `1f4fed4`, byte-identical to PyPI. Pinned and unmodified in
`src/oncorl/envs/ahn_chemo.py` since OncoRL v1 (S0).

- **Dynamics:**
  - States: four ODE states N, T, I, B, integrated with solve_ivp RK45 over 0.25-day steps and clamped at 0.
  - Parameters: r1 = 1.5, r2 = 1, b1 = b2 = 1, c1 = 1, c2 = 0.5, c3 = c4 = 1, a1 = 0.2, a2 = 0.3, a3 = 0.1, d1 = 0.2,
    d2 = 1, s = 0.33, α = 0.3, ρ = 0.01.
  - Episodes: 600 steps (150 days).
- **Action and observation:**
  - Action: in [0, 1]; out-of-range actions raise an error.
  - Observation: [T, I, B], noised and clipped. **N is hidden in every variant.** Missing data repeats the last value
    with no indicator.
- **Reward:** N/N₀ − T/T₀ − u, on the pre-step state. Death (N < 0.7·N₀) gives −100 and terminates the episode.
- **Variability:** all 16 parameters are redrawn each reset within ±pkpd_noise/2. Initial state is about (0.9, 0.2,
  0.005, 0).
- **Settings 1–5:**

  | setting | obs | state | pkpd | missing |
  |---|---|---|---|---|
  | 1 | 0 | 0 | 0 | 0 |
  | 2 | 0 | 0 | 0.1 | 0 |
  | 3 | 0.2 | 0.1 | 0.1 | 0 |
  | 4 | 0.5 | 0.2 | 0.1 | 0 |
  | 5 | 0.5 | 0.2 | 0.1 | 0.5 |

- **Toxicity proxy:** normal-cell depletion only (the drug-kill term on N and the death boundary). There is no
  neutrophil variable and no formal constraint, so the OncoRL DSN budget **does not transfer**.

## E. Other relevant published work (verified existence; not implemented)

| citation | method | relevance |
|---|---|---|
| Maier et al. 2020, *CPT:PSP* 9:153–164, doi:10.1002/psp4.12492 | sequential Bayesian DA vs MAP for neutropenia | the inference layer of A |
| Wallin, Friberg, Karlsson 2009, *Comput Methods Programs Biomed* 93:283–291, doi:10.1016/j.cmpb.2008.10.011; and 2010, *Basic Clin Pharmacol Toxicol* 106:234–242, doi:10.1111/j.1742-7843.2009.00520.x | MAP-Bayesian neutrophil-guided dose adaptation | classical model-based individualisation |
| Netterberg et al. 2017, *Cancer Chemother Pharmacol* 80:343–353, doi:10.1007/s00280-017-3366-x | docetaxel myelosuppression forecasting from frequent ANC | docetaxel + Friberg forecasting |
| Lombard et al. 2021, *Br J Clin Pharmacol* 87:2053–2063, doi:10.1111/bcp.14614 | docetaxel dose individualisation from neutropenia | docetaxel individualisation |
| Zhu et al. 2015, *J Biomed Inform* 57:20–27, doi:10.1016/j.jbi.2015.06.021 | optimal control with PK + tumour + myelosuppression | OC with toxicity |
| Jayachandran et al. 2014, *PLoS One* 9:e109623, doi:10.1371/journal.pone.0109623 | individualised nonlinear MPC with leukopenia | MPC comparator |
| Luo et al. 2024, DTR-Bench, arXiv:2405.18610 | benchmark incl. AhnChemoEnv with RNN variants | Track B environment source |
| Rahimi & Samadi 2025, *Sci Rep* 15:43510, doi:10.1038/s41598-025-25060-x | delay-aware online critic vs MPC (code on Zenodo) | recent learned controller |

These were not implemented: the three candidates already cover planning-based, learned and optimal-control families.
The root-cause measured-information planner (S20) and the tuned rules cover MAP-style and rule-based
individualisation.
