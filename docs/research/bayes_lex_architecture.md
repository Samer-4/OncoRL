# Bayesian-informed lexicographic TD3: architecture (S22)

Research only; simulated patients. Specification: `docs/research/bayes_lex_specification.md`. Code:
`src/oncorl/v2rl/contrib/bayeslex/`. The study is isolated in this package: frozen learners, the simulator and the
S21 filter are imported, never modified.

## Data flow at one clinic visit

```mermaid
flowchart LR
  env["DosingEnv (unmodified)"] -->|"env.observation('base')<br/>27 measured features"| cat["concatenate"]
  env -->|"MeasuredView.from_env<br/>(labs, scans, dosing record up to t)"| tr["BeliefTracker"]
  tr -->|"assimilate interval since last visit<br/>(DedupBelief = S21 particle filter)"| post["posterior over 1000<br/>prior particles"]
  post -->|"16 belief features"| cat
  cat -->|"43-dim observation"| learner["frozen learner class<br/>(lex TD3 or Lagrangian TD3)"]
  learner -->|"requested dose"| env
```

## Components

| module | role |
|---|---|
| `belief.py` | Contains the `DedupBelief` class: the S21 `ParticleBelief` with exact de-duplicated propagation and a leave-one-out prior. It also holds the numba kernel `predict_next`, which predicts the next course at the reference doses. `prior_tables` builds per-particle population tables from the prior alone. `BeliefTracker` drives one episode, view by view, and produces the features. |
| `learners.py` | `BayesLexLearner` (subclass of `AncFirstLearner`) and `BayesTD3Learner` (subclass of `TD3Learner`). Each builds its networks on the 43-dimensional layout `bayes_v1` (base features first). The frozen constructors read the layout through `obs_layout`, and that one call is redirected during construction, so every network, optimiser and RNG stream is the frozen code. |
| `policy.py` | `BayesAgentPolicy` is the deterministic evaluation policy. `ShadowBelief` runs a tracker beside any policy, for analysis only. `view_seed` derives the filter's resampling seed from the measured baseline values. |
| `train.py` | The training loop. Arm `lex` copies the champion's loop (`lexmarl.train`) step for step; arm `td3` copies the historical loop (`oncorl.v2rl.train`) step for step, with the noise mixture added. The belief features are appended at reset and after every step. |
| `frontier.py` | The dense rule grid (675 rules), tuned on training patients 0–199 at each noise level. It handles κ and α selection, and checks the frontier's coverage and density on development patients. |
| `arms.py`, `stage.py` | The arm registry and the checkpoint choices (each family keeps its own selection rule); the freeze manifest for the test cohort. |
| `evaluate.py` | The resumable evaluation harness with common random numbers. It scores the belief's nadir predictions against a replica of the true patient, and that replica is used for scoring only. |
| `analysis.py` | Canonical statistics, tables and figures. |

## The particle filter (unchanged mathematics)

**Prior.** M = 1000 particles: training patients 500–749 × the four ANC models. Each particle carries the full replica
state (PK, the neutrophil chain, Dex, the tumour lesions, and the accrued severe days) plus its parameter vector.

**Propagation.** At each visit, the interval since the last visit is propagated under the executed dose, with stops
at every measured lab and observed scan.

**Reweighting.** Weights are multiplied by log-normal likelihoods: sd 0.20 on ln ANC, and sd 0.205 on ln relative SLD.

**Resampling.** Multinomial, when ESS < M/2. There is no rejuvenation, so the posterior collapses onto a few prior
patients within about three courses. This is visible in `bel_ess_frac`: about 20–200 distinct particles after the
first course, and 2–30 by the end.

**De-duplication is exact.** After resampling, copies of a particle share their prior row and their state, because
propagation is deterministic. `DedupBelief.advance` propagates one representative per distinct row and scatters the
result back. The likelihood and resampling code is verbatim from S21. The test feeds identical views to both filters
and asserts that states, log-weights, particle indices, the ESS log and the resampling count are bit-identical.

**Leave-one-out.** In about 25% of training episodes the training patient is one of the 250 prior patients. The four
particles of that patient start at log-weight −∞, so they can never be resampled. Without this, the posterior during
training would collapse onto the patient's own parameters, a precision that is unavailable at evaluation, where
patients are never in the prior.

## The 16 belief features (spec §3)

**Next-course prediction at reference doses.** For each distinct particle with non-zero weight, at reference doses
25, 50, 75 and 100 mg/m²:

- copy the current state;
- administer the dose (no hold logic);
- advance one visit interval: 21 days, or to day 189 for the last course;
- record the interval-minimum ANC and the severe days of that interval.

The posterior means of ln(nadir), divided by 3, and of severe days, divided by 7, give 8 features. They form a
posterior dose-response curve for the decision about to be taken. **The agent's own pending action is never an
input to the belief.**

**First visit.** At the first visit every particle is in its prior baseline state, so the predictions come from a
per-particle cache. The cache is exact (tested against the kernel).

**Other features:**

- the posterior sd of ln nadir at 100 mg/m²;
- the patient's chemotherapy sensitivity: the posterior mean and sd of each particle's baseline first-course ln nadir
  at 100 mg/m²;
- P(the particle tolerates 100 mg/m² at every visit within 10 severe days);
- the posterior mean tumour response under that schedule;
- the posterior mean accrued severe days, and the remaining budget (10 − accrued)+;
- the effective number of distinct particles, as a fraction of M.

**Causality.** The tracker accepts one `MeasuredView` per visit, strictly in time order. It refuses any measurement
dated after the visit. A fresh tracker fed views 0..k reproduces the incremental features at visit k exactly (test).

During training, the transition that ends an episode repeats the last features as its masked next observation, so
measurements after the horizon (the day-189 scan) are never assimilated.

**No patient-specific access.** A test replaces the patient-individualisation functions with functions that raise.
The tracker then observes a whole episode and predicts a dose without calling them.

## Learners and training

- **BLX:** the champion's learner, built with an input of 27 + 16. Unchanged:
  - the toxicity critics Q_C (max-of-twins target) and the past-toxicity estimator P̂;
  - the gate: descend Q_C where P̂ + Q_C > B, otherwise ascend Q_T;
  - the gradient-scale normalisers;
  - the hyper-parameters: [256, 256], learning rates 3e-4, τ 0.005, policy noise 0.2/0.5, delay 2, exploration
    0.15, batch 256, buffer 200k, grad clip 10.
- **BTD3:** the historical Lagrangian TD3 with input 27 + 16. Its reward is tumour − λ·cost, with the pooled dual
  update every 20 episodes (step 0.05, starting λ 0.2).
- **TD3n:** the same learner on the 27 base features. This is the base-observation control. It is new, because no
  full-scale noise-trained standard TD3 existed.
- **Protocol for all three:** 3000 episodes; seeds 0–4; warm-up of 100 episodes; 2 updates per step; the
  noise-mixture levels drawn by `training_level`; a selection run every 250 episodes on validation 0–24 × 4.
  Snapshots are kept, and runs are resumable (tested bit for bit for both Bayesian arms).

**Reproduction.** With the belief off, both loops reproduce the historical runs bit for bit: arm `lex` (mixture)
matches `lex_noise_k10` seed 0, and arm `td3` (clean) matches `td3_clean_k10` seed 0.

## Additional model access and compute

**Model access.** The Bayesian arms additionally use:

- the simulator structure, through the bit-identical replica;
- a population prior of 250 training patients × 4 ANC models;
- fixed filter noise sds.

This is the same model access as the S21 tree-search planner. Neither the base arms nor the rule uses it.

**Compute.** The filter costs about 1–2.5 s per episode on one core:

- the first interval propagates all 1000 particles (about 0.65 s);
- the predictions after the first course cost 0.3–0.6 s;
- later visits cost tens of milliseconds, because few distinct particles remain.

Training cost and decision latency are reported in the report (§ compute).
