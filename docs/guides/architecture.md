# OncoRL architecture

> **Simulation only.** The v2 simulator combines published pharmacometric models through integration assumptions that
> have never been validated jointly. It is a research tool, not a clinical model.

This is the current, maintained description of the whole repository (as of tag `v2rl-snapshot-2026-11-20`). The
historical design records are `docs/architecture.md` (v1 benchmark) and `docs/v2_rl_architecture.md` (v2 RL pipeline,
2026-11-15). Both are kept as written.

## 1. Overview

OncoRL has two independent generations and one public showcase:

- **v1:** a TD3 benchmark on the published, *unmodified* DTRGym `AhnChemoEnv`.
- **v2:** a docetaxel pharmacometric simulator (`oncorl.pmx`), and a constrained-RL pipeline built on it
  (`oncorl.v2rl`): TD3 and multi-agent MATD3 variants compared with rule-based baselines.
- **Showcase:** a static Hugging Face Space that replays frozen v2 policies on a few synthetic patients.

```mermaid
flowchart LR
  subgraph V1["v1 · Ahn benchmark (frozen)"]
    DTR["DTRGym AhnChemoEnv<br/>pinned commit 1f4fed4"] --> ENVS["oncorl.envs<br/>adapter + source-hash check"]
    ENVS --> V1RL["oncorl.agents (TD3Agent)<br/>oncorl.policies (baselines)"]
    V1RL --> V1EV["oncorl.training<br/>oncorl.evaluation"]
  end
  subgraph PMX["v2 biology · oncorl.pmx"]
    PAR["parameters + provenance"] --> SIM["PharmacometricSimulator<br/>PK, ANC, tumour"]
    POP["population<br/>IIV / IOV cohorts"] --> SIM
  end
  subgraph V2["v2 RL · oncorl.v2rl"]
    DATA["data<br/>cohorts, samplers"] --> ENV["DosingEnv<br/>visits, holds, measured features"]
    NOISE["noise<br/>measurement noise"] --> ENV
    ENV --> LRN["learners<br/>TD3, MATD3 variants"]
    LRN --> TRAIN["train<br/>Lagrangian, selection"]
    POL["policies<br/>rules, AgentPolicy"] --> ROLL["rollout.run_episode"]
  end
  SIM --> ENV
  V1RL -. "mlp, soft_update, _frozen" .-> LRN
  SCR["scripts/v2rl_*<br/>study drivers, gates, statistics"] --> RES[("results/v2rl")]
  TRAIN --> RES
  ROLL --> RES
  RES --> DOCS["docs/ study reports"]
  RES --> EXP["showcase/export_demo_data.py"]
  EXP --> SPACE["static Hugging Face Space"]
```

## 2. Packages

| package / module | responsibility |
|---|---|
| `oncorl.envs` (`ahn_chemo.py`) | v1: creates the upstream environment through `gymnasium.make` and checks the installed upstream file against its pinned SHA-256 |
| `oncorl.agents`, `oncorl.policies`, `oncorl.training`, `oncorl.evaluation`, `oncorl.experiment`, `oncorl.config`, `oncorl.seeding` | v1: TD3, baselines, training loop, paired evaluation, typed config, the patient-seed scheme |
| `oncorl.pmx.parameters`, `oncorl.pmx.provenance` | every numerical value with unit, source and status (`published`, `published-reprint`, `derived`, `inferred`, `proposed`) |
| `oncorl.pmx.pk` | Ozawa 2007 three-compartment plasma PK, solved exactly (matrix exponential) |
| `oncorl.pmx.anc` | Friberg-type neutrophil (ANC) model, integrating factor + RK4 substeps |
| `oncorl.pmx.tumor` | Krishnan 2021 lesion tumour-growth inhibition with a K-PD exposure state, closed-form solution |
| `oncorl.pmx.simulator` | `PharmacometricSimulator`: one dose record, 6-hour intervals, AVADO scan schedule |
| `oncorl.pmx.population` | seeded synthetic patients with published inter-individual and inter-occasion variability; fixed cohorts |
| `oncorl.pmx.reference` | independent Radau reference solution (verification only) |
| `oncorl.pmx.cycle`, `oncorl.pmx.signals` | pre-RL discrete visit interface (true-ANC hold, label dose levels, no reward). Used by the pmx reports and tests, **not** by the RL pipeline. |
| `oncorl.v2rl.env` | `DosingEnv`: the visit-based continuous-dose decision process, measured features, reward components, outcomes |
| `oncorl.v2rl.noise` | measurement noise and missingness with common random numbers |
| `oncorl.v2rl.data` | train/validation cohorts, episode sampler, selection/report keys. It refuses to build the test cohort. |
| `oncorl.v2rl.learners`, `combiner`, `buffer`, `counterfactual` | TD3 / MATD3 learners, action combiners, component replay (1-step and n-step), counterfactual store |
| `oncorl.v2rl.policies`, `rollout`, `train`, `analysis`, `config` | baselines and agent wrapper, episode runner, training loop, paired statistics, typed config |
| `oncorl.v2rl.cohorts` | machine-readable cohort ledger, `next_free_index()`, validated drawing that refuses index collisions (Phase 2 Batch 5) |
| `oncorl.v2rl.diagnostics` | critic probes, single-visit interventions, counterfactual dose comparisons, replay and manifest integrity, extracted from the scripts with exact parity ([`diagnostics.md`](diagnostics.md)) |
| `oncorl.v2rl.agents` | agent registry: stable identifiers, metadata, validated construction and checkpoint loading for the six historical learners (re-exported from the frozen `learners.py`) and for agents registered later ([`agents.md`](agents.md); Phase 2 Batch 6A) |
| `oncorl.v2rl.studies` | study registry: versioned study files (`configs/studies/`) with heterogeneous arms, validated against the agent registry, cohort ledger, evaluation plan and statistics; deterministic fingerprints; reads only ([`studies.md`](studies.md); Phase 2 Batch 7) |

## 3. Biological simulation and dose response

```mermaid
flowchart TD
  Z["patient deviates z<br/>population.draw_patient"] --> IND["individualize(draw, ANC model)"]
  IND -->|"CL, V1"| PK
  IND -->|"Circ0, MTT, Slope, IOV"| ANC
  IND -->|"kGROW, kDRUG, lambda, kKPD, LD0"| TGI
  DOSE["executed dose D in mg/m2, times BSA"] --> INF["1-hour zero-order infusion"]
  DOSE --> KPD["K-PD bolus: A += D x BSA"]
  INF --> PK["Ozawa 2007 three-compartment PK<br/>exact matrix exponential"]
  PK -->|"plasma concentration C(t), AUC"| ANC["Friberg-type ANC model<br/>Prol, Tr1-Tr3, Circ with feedback"]
  KPD -->|"A(t) decays with kKPD"| TGI["Krishnan 2021 lesion model<br/>growth kGROW, kill kDRUG x A x exp(-lambda tau)"]
  ANC --> ANCT["true ANC every 6 h<br/>(hidden)"]
  TGI --> SLD["true sum of lesion diameters<br/>(hidden)"]
  ANCT -->|"lab draws: visit, day 7, day 14"| OBS["measured observations<br/>noise and missingness"]
  SLD -->|"scans: days 0, 63, 126, 189"| OBS
  ANCT --> DSN["cost: days with ANC below 0.5"]
  SLD --> TC["tumour control: -log(SLD189 / SLD0)"]
```

**Two exposure pathways that share only the dose record** (`src/oncorl/pmx/simulator.py`, module docstring):

- **Toxicity is driven by plasma PK.** Every executed dose becomes a 1-hour infusion into the Ozawa 2007
  three-compartment PK model. Its plasma concentration and exact AUC increments drive the Friberg-type ANC model. The
  PK model is Ozawa 2007 under **all four** ANC parameter sets (Hansson 2010, Friberg 2002, Kloft 2006, Ozawa 2007;
  `build_models`).
  - Hansson 2010 fixes a 7-hour circulating half-life and adds between-course variability.
  - The Ozawa 2007 set adds a dexamethasone-related input at each dose (a PROPOSED multi-cycle extension).
  - Under the Hansson configuration, PK inter-individual variability is not applied, because Hansson fitted with
    typical PK (`src/oncorl/pmx/population.py` docstring).
- **Tumour response is driven by a separate K-PD exposure state.** The Krishnan 2021 model does not use plasma
  concentration. The same dose amount (D × BSA, with BSA fixed at 1.64 m²) is added as a bolus to a virtual K-PD
  compartment that decays with rate kKPD. That amount drives the kill term of each lesion, attenuated by a resistance
  factor exp(−λ·time since the first dose).
- **Using one dose record for both published models is a PROPOSED integration assumption.** The two exposure models
  come from different publications and have never been validated together. Combining them is a research design choice,
  not clinical validation (`docs/pharmacometric_v2.md` §1 and §6).
- **Tumour and neutrophil trajectories do not interact.** ANC does not affect tumour growth, and tumour burden does not
  affect ANC. They are linked only because both respond to the same doses.
- **Numerics.** Time advances in 6-hour intervals. PK is exact, with a breakpoint at the infusion end. ANC uses 1-hour
  substeps, refined fourfold during the 48 hours after a dose. The tumour model uses its closed-form solution. These
  integrators are checked against an independent Radau reference (`oncorl.pmx.reference`;
  `results/pmx_v2/validation_report.md`). That is numerical verification, not scientific validation.
- **What is not modelled:** immune dynamics, G-CSF, febrile neutropenia, non-haematological or cumulative toxicity, new
  lesions and survival (`docs/pharmacometric_v2.md` §8).

## 4. Measured observations versus hidden simulator state

The RL environment separates what a clinic could measure from the simulator's internal state (`src/oncorl/v2rl/env.py`;
`docs/v2_rl_architecture.md` §3).

| | content |
|---|---|
| **Observed by policies** | 27 base features, or 34 with the `history_v1` layout. They are built only from measured visit and interim ANC draws, observed scans (each lesion measured with noise and the sum taken; scans can be missing) and the clinic's own dosing record: time, doses so far, cumulative and last dose, days since dose, hold flags, tumour size relative to baseline and its trend, ANC level, course minimum and counts below thresholds. Unavailable values are 0 with explicit flags. |
| **Hidden (never observed)** | patient parameters; the resistance factor; true SLD between scans; true or 6-hourly ANC; plasma concentration and AUC; which ANC parameter set generated the patient; any future value |
| **Used only for reward and outcomes** | true SLD (tumour reward) and true 6-hourly ANC (severe-neutropenia cost). This is a privileged training signal that actors never see. |

Two MATD3 actors see different slices: the oncology actor sees shared and oncology features, the toxicity actor shared
and toxicity features. TD3 and all critics see the union. Measurement noise has four levels (`clean`, `low`, `medium`,
`high`). Only the medium scan residual (log-SD 0.205, Krishnan 2021) is published; the other levels are PROPOSED
(`src/oncorl/v2rl/noise.py`).

**How this is enforced.** Tests check five things:

- observations do not depend on future actions (`tests/test_v2rl_env.py`);
- history features do not read hidden state (`tests/test_v2rl_history.py`);
- the mandatory hold uses the *measured* visit count (`tests/test_v2rl_env.py`);
- agent, environment and training sources contain no analysis-only labels (`tests/test_v2rl_integrity.py`);
- rule policies decide from a `MeasuredView` (`src/oncorl/v2rl/observation.py`, Phase 2 Batch 4). That is an
  immutable snapshot of the measured records dated on or before the visit, with no reference to the environment.
  The tests walk its object graph to check that no simulator, noise realization, patient draw or true value is
  reachable (`tests/test_v2rl_observation.py`, `tests/test_v2rl_policies_measured.py`). Learned agents
  (`AgentPolicy`) are unchanged and read only `env.observation()`.

Rule-based policies, however, receive the whole environment object and read its measured records by convention. The
interface itself does not prevent access to hidden state.

## 5. RL environment interaction

```mermaid
sequenceDiagram
  participant P as Policy or learner
  participant E as DosingEnv
  participant S as PharmacometricSimulator
  participant N as NoiseRealization
  E->>P: observation (27 or 34 measured features)
  P->>E: dose request in mg/m2 (TD3, sequential MATD3) or proposal and ceiling (hard-min MATD3)
  Note over E: hard-min MATD3: request = min(proposal, ceiling)
  alt measured visit ANC below 1.5 x 10^9/L
    E->>E: mandatory hold, re-check in 7 days
  else request below 5 mg/m2
    E->>E: hold, re-check in 7 days
  else otherwise
    E->>S: administer(dose), next visit in 21 days
  end
  loop 6-hour steps until the next visit (the last transition runs to day 189)
    E->>S: advance()
    S-->>E: true ANC, true SLD, scan taken
    E->>N: measure interim labs (days 7 and 14) and scans
  end
  E-->>P: next observation, reward parts (tumour, cost, discount), done only at day 189
```

- **Decisions** happen at visits strictly before day 168 (8 × 21 days). The transition that crosses day 168 continues
  without treatment to the fixed evaluation day, 189 (the week-27 scan). No episode ends early, and progression is an
  outcome, not a termination.
- **Hold rules apply to every policy.** A dose is withheld if the *measured* pre-dose ANC is below 1.5 ×10⁹/L (the
  label rule), or if the request is below 5 mg/m² (PROPOSED). A zero dose and a skipped dose are the same event.
- **Reward components per transition:** tumour = −Δ log SLD_true; cost = days with true ANC < 0.5 ×10⁹/L, divided by
  7; discount = γ^(Δt / 21 d) with γ = 1. The learner forms r = tumour − λ·cost at sampling time, so λ can change
  without leaving stale rewards in the replay buffer.

## 6. Training and evaluation pipeline

```mermaid
flowchart LR
  CFG["configs/v2rl/*.yaml<br/>plus --set overrides"] --> TR["scripts/v2rl_train.py<br/>train()"]
  COH["training cohort<br/>1000 patients x 4 ANC models"] --> TR
  TR --> RB["replay of reward parts<br/>tumour, cost, discount"]
  RB --> UPD["learner.update<br/>r = tumour - lambda x cost"]
  UPD --> TR
  TR --> DUAL["dual update every 20 episodes<br/>constraint E[DSN] at most kappa"]
  TR --> SEL["selection every 250 episodes<br/>validation patients 0-24"]
  SEL --> CK[("best.pt and last.pt<br/>gitignored")]
  CK --> EV["scripts/v2rl_coordinated.py evaluate"]
  RULES["tuned rules<br/>tuned_baselines.json"] --> EV
  KEYS["validation 100-199 report, 25-99 confirm<br/>clean and medium noise, same noise seeds"] --> EV
  EV --> EP[("episodes.csv and visits.csv.gz<br/>gitignored")]
  EP --> MRG["merge with earlier study evaluations"]
  MRG --> ST["scripts/v2rl_bounded_stats.py<br/>piecewise frontier, bootstrap and seed-level t"]
  ST --> REP["report tables and figures<br/>docs/ study reports"]
  AUD["audit cohort, evaluated once"] -.-> ST
```

- **Training** (`src/oncorl/v2rl/train.py`): 3000 episodes per run (100 uniform-random warm-up), 2 updates per
  transition, Lagrangian dual ascent on mean training DSN every 20 episodes, and checkpoint selection every 250
  episodes. `best.pt` is the best *feasible* checkpoint by mean tumour control on validation patients 0–24. A resumed
  run is bit-identical to an uninterrupted one (`tests/test_v2rl_train.py`).
- **Seed streams:** patients (cohort master seed), training randomness (run seed) and observation noise (noise master
  seed) are independent ([`docs/research/cohort_ledger.md`](../research/cohort_ledger.md)). New cohorts are drawn
  through `oncorl.v2rl.cohorts.draw_validated`, which refuses an index registered under another name
  ([`diagnostics.md`](diagnostics.md) §1).
- **Evaluation:** every policy runs on identical patients, ANC models and noise seeds, so comparisons are paired. The
  test cohort is never built. From the coordinated study onward, `scripts/v2rl_coordinated.py evaluate` and `merge` are
  the evaluator. The pilot used `scripts/v2rl_evaluate.py`, and the κ = 10 study used `scripts/v2rl_study.py evaluate`.
  For new work, `src/oncorl/v2rl/evaluation/` is an exact, tested port of the coordinated evaluator with explicit plans
  ([`evaluation.md`](evaluation.md)).
- **Statistics:** `scripts/v2rl_bounded_stats.py` (hash-frozen) implements the piecewise frontier, the hierarchical
  bootstrap and seed-level t intervals ([`docs/research/integrity.md`](../research/integrity.md) §5). The
  canonical package `src/oncorl/v2rl/stats/` is an exact, tested port with an explicit study design, for new work
  ([`statistics.md`](statistics.md)).
- **What is in git:** run configs, selection logs, summaries, figures, gate records and the one-shot audit and canary
  episode tables. Checkpoints, replay buffers and per-episode evaluation tables are not; they are listed with hashes in
  `ARTIFACTS.sha256` ([`reproducibility.md`](reproducibility.md)).

## 7. The v1 benchmark

`AhnChemoEnv` (Ahn & Park 2011, as implemented in DTRGym) models normal, tumour and immune cell populations and a drug
concentration in normalised units, with 6-hour steps over 150 days. OncoRL integrates it **unmodified**, at a pinned
commit, with a runtime source-hash check. The v1 layout, data flow and seeding are described in `docs/architecture.md`.
The model equations are in `docs/mathematical_model.md`, and the upstream provenance in
`docs/upstream_environment.md`.

## 8. Dependencies and extension points

- **Isolation.** `oncorl.pmx` imports neither v1 nor v2rl code and never touches NumPy's global RNG, which the upstream
  v1 environment owns (`tests/test_pmx_sensitivity_and_isolation.py`, `tests/test_pmx_observation_safety.py`).
  `oncorl.v2rl` imports three helpers from v1: `oncorl.agents.networks.mlp`, and `soft_update` and `_frozen` from
  `oncorl.agents.td3`, plus `oncorl.seeding.configure_torch`. No import cycles exist in `src/oncorl`.
- **New learner.** Write it in a new module and register it with `oncorl.v2rl.agents.register_agent`
  ([`agents.md`](agents.md) §5, with a contribution checklist). Do not edit `src/oncorl/v2rl/learners.py`,
  `_LEARNERS` or `AGENT_TYPES` in `src/oncorl/v2rl/config.py`: both files are hash-frozen by the structured-critic
  registration. Registration does not make a new agent trainable by `oncorl.v2rl.train` or evaluable by the canonical
  runner; those need the agent's own entry point or an adapter. A checkpoint records the learner's class name as its
  `kind`, so existing classes must never be renamed.
- **New comparison.** Declare it as a study file in `configs/studies/` and validate it with
  `python -m oncorl.v2rl.studies validate` ([`studies.md`](studies.md)); only approved cohorts and output directories
  under `results/studies/` are accepted.
- **New baseline.** Subclass `oncorl.v2rl.policies.ObservedPolicy` and implement `act_observed(view)` →
  `(dose, ceiling or None, diagnostics)`. The `MeasuredView` holds only measured labs, observed scans, the dosing
  record, the visit day, protocol constants and the measured-only features. The inherited `act(env)` adapter keeps
  the policy usable by `run_episode` and every evaluator.
- **New drug, toxicity model or population.** The simulator and environment are docetaxel-specific: q3w cycles, label
  hold rule and feature scalings. Extending them means new modules with their own validation; the frozen files must not
  be edited.
- **Scripts.** Several study scripts import helpers from other scripts via `sys.path`, for example
  `scripts/v2rl_offline_critic.py` and `scripts/v2rl_coordinated.py`. Do not rename or move scripts: registrations,
  reports and tests refer to their paths.
