# Isolated architecture screening (Stage 1): experimental specification

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness.

- Study id: `screening_stage1`. Branch `research/architecture-screening`, started from `7ff6298` (the completed
  `research/lexicographic-multiagent`; `main` = `origin/main` = `58022d8`, untouched).
- Written and committed before any screening code. Later changes are listed in the report under "deviations".
- Code: `src/oncorl/v2rl/contrib/screening/`. Configurations: `configs/screening/`, `configs/studies/screening_stage1.yaml`.
  Outputs: `results/studies/screening_stage1/`.
- Scope of this sprint: framework, verification gates and **Stage 1 only**. Stage 2 (1000 episodes) and Stage 3 (3000
  episodes, 5 seeds) are configured but not run; they need review of the Stage 1 report.

## 1. Purpose

A screening stage is a *triage* instrument, not a comparison that can establish superiority. It asks which
architectures are correctly implemented, learn something sensible inside OncoRL within a small budget, keep the
patient-level toxicity priority, and deserve the cost of extended training. It also separates the RL algorithm from the
multi-agent coordination mechanism, which the previous study could not do.

## 2. Starting point (verified against the artifacts)

From `docs/lexmarl_report.md` and `results/studies/lexmarl_k10/report/` (validation 100–199):
- Reference: noise-trained lexicographic TD3 (LXn), patient-level checkpoint selection; adj +0.119 (clean),
  +0.079 (medium), no reliability flag.
- Lexicographic MATD3 (ceiling × fraction) was below LX (−0.035, called). Its toxicity specialist learned
  patient-specific ceilings; its oncology specialist added no matched-toxicity value; it withheld treatment in 25% of
  decisions on pessimistic feasibility estimates (predicted 11.2 vs realised 8.7 days).
- Tumour critics are at chance in every arm (balanced 0.43–0.52).
- That result concerns **one coordination mechanism with one learning algorithm**. It is not evidence about
  multi-agent RL in general.

## 3. Fixed elements (shared by every sandbox)

- **Problem.** `configs/v2rl/pilot.yaml`: 21-day cycles, 7-day hold rechecks, horizon 168 days, outcome at day 189,
  requests in [0, 100] mg/m², requests below 5 are holds, mandatory hold if measured ANC < 1.5, four ANC models.
  The simulator, environment and patient generation are imported, never modified.
- **Objectives.** Tumour reward r^T (Σ r^T = TC); cost c = severe weeks per transition (7Σc = DSN); patient budget
  B = 10 days (B_w = 10/7 weeks); past-toxicity estimator P̂(o) ≥ 0 regressed on the true C_<t (training label only).
- **Transition semantics.** Variable-duration transitions (21 days after a dose, 7 days after a hold) with the
  per-transition discount γ^{Δt/21} supplied by the environment (γ = 1, so the discount is 1). `done` is a true
  termination: the horizon is part of the problem and the elapsed time is in the observation, so there is no
  time-limit truncation and no bootstrap after `done`.
- **Observation.** The 27-feature `base` layout (measured labs, observed scans, the clinic's dosing record). No
  observation normalisation in any sandbox (features are already scaled); nothing is fitted to evaluation data.
- **Training noise.** Every sandbox trains under the noise mixture of `lexmarl` §8: per-episode level uniform over
  {clean, low, medium, high}, drawn statelessly from SeedSequence(seed, (31, episode)).
- **Protocol.** The environment's mandatory holds act after the request in every sandbox.
- **Cohorts and partitions** (all existing; no new index; the sealed test and consumed audit cohorts are refused by
  the patient-set code):

  | role | patients | prior use |
  |---|---|---|
  | training | train cohort 0 (`TrainSampler`) | all earlier studies |
  | checkpoint selection | validation 0–24 × 4 ANC models, mixture assignment | selection in all earlier studies |
  | **screening evaluation** | validation 25–99 × 4 ANC models (300 episodes), clean and medium | confirmation set of S1–S17 |
  | reserved | validation 100–199 | primary reporting set of earlier studies; **not used in screening**, kept for later stages |

  Screening uses the confirmation partition so that screening decisions do not consume the primary reporting
  partition further. Both have been reused before (audit F7); screening results are exploratory.

## 4. Sandboxes and the lexicographic translation

| id | architecture | learner | agents | critics / value functions | coordination | lexicographic semantics |
|---|---|---|---|---|---|---|
| S0 | lexicographic TD3, noise-trained (reference) | `anc_first` `AncFirstLearner` (unchanged) via `lexmarl.train` | 1 | Q_T×2 (min), Q_C×2 (max), P̂ | — | reference |
| S1 | lexicographic SAC | new | 1 | Q_T×2 soft (min), Q_C×2 (max), P̂ | — | equivalent (sampled-action gate) |
| S2 | lexicographic PPO | new | 1 | V_T, V_C, P̂ | — | **different formulation** (state-level gate) |
| S3 | lexicographic multi-agent SAC | new | 2 | centralised Q_T×2 soft (min), Q_C×2 (max), P̂ | ceiling × fraction | equivalent (sampled ceiling) |
| S4 | lexicographic MAPPO | new | 2 | centralised V_T, V_C, P̂ | ceiling × fraction | **different formulation** (state-level gate) |
| S5 | lexicographic MADDPG | new | 2 | centralised Q_T, Q_C (single), P̂ | ceiling × fraction | equivalent except single (not max-of-twins) cost critic |
| S6 | lexicographic MATD3, noise-trained (reference) | `lexmarl` `LexMatd3Learner` (unchanged) via `lexmarl.train` | 2 | Q_T×2 (min), Q_C×2 (max), P̂ | ceiling × fraction | reference |

Notation: D̂(o, a) = P̂(o) + max_i Q_Ci(o, a) (S5: the single Q_C); g = 1[D̂ > B_w] computed without gradient;
ŝ_T, ŝ_C are exponential moving averages (rate 0.01) of mean |∂Q_T1/∂a|, |∂Q_C1/∂a| (the LX device); a_exec =
2d/100 − 1 is the executed request; all critics take a_exec. Squashed Gaussian: u ~ N(μ, σ²), a = tanh(u),
log π(a) = log N(u; μ, σ²) − Σ log(1 − tanh² u), computed stably as 2(log 2 − u − softplus(−2u)) (Haarnoja et al.
2018b, App. C). Stochastic actions are drawn from a learner-owned, checkpointed generator.

### S0 — noise-trained lexicographic TD3 (reference)
LX exactly as in `docs/anc_first_k10_specification.md` §4 (gated actor: g·Q_C1/ŝ_C − (1 − g)·Q_T1/ŝ_T at the deterministic
action), trained by `lexmarl.train` with `train_noise = mixture`. Only the schedule (§6) differs from the 3000-episode
runs; the learner and trainer code are unchanged (regression gate §8).

### S1 — lexicographic SAC (Haarnoja et al. 2018a, 2018b)
- Policy π(a|o): squashed Gaussian, network 27 → 256 → 256 → (μ, log σ), log σ clipped to [−20, 2].
- Soft tumour critics: y_T = r^T + γ^{Δt/21}(1 − done)[min_i Q'_Ti(o', a') − α log π(a'|o')], a' ~ π(·|o').
- Cost critics (no entropy term: entropy is a bonus of the tumour objective, not a cost):
  y_C = c + γ^{Δt/21}(1 − done) max_i Q'_Ci(o', a'), same a'.
- Actor (reparameterised a ~ π(·|o)): L = mean[g·(ŝ_T/ŝ_C)·Q_C1(o, a) − (1 − g)·Q_T1(o, a) + α log π(a|o)],
  g = 1[D̂(o, a) > B_w] on the *sampled* action. The cost term is rescaled into tumour-reward units by ŝ_T/ŝ_C (LX's
  normalisation multiplied by the positive constant ŝ_T), so α stays in reward units, consistent with the soft target.
- Temperature: automatic, J(α) = E[−α(log π(a|o) + H̄)], H̄ = −1, log α learned (Adam 3e-4), α₀ = 0.1.
- Difference from LX: the gate is evaluated on a sampled action (a stochastic policy has no single action), and an
  entropy bonus is added. The priority ordering (toxicity first where infeasible, tumour where feasible) is kept.

### S2 — lexicographic PPO (Schulman et al. 2017; GAE: Schulman et al. 2016)
- Policy: squashed Gaussian, mean network 27 → 256 → 256 → μ, state-independent log σ (initial 0). The pre-squash
  sample u and its log-probability are stored at collection; the update recomputes log π from the stored u (no
  inverse tanh), so the likelihood ratio refers exactly to the sampled action.
- Value functions V_T(o), V_C(o) (27 → 256 → 256 → 1) and P̂.
- Advantages: GAE with per-transition discounts δ_t = x_t + γ_t(1 − done_t)V(o_{t+1}) − V(o_t),
  A_t = δ_t + γ_t λ(1 − done_t)A_{t+1}, λ = 0.95, separately for x = r^T (A^T) and x = c (A^C); value targets A + V.
- Lexicographic gate (**state level**): g_t = 1[P̂(o_t) + V_C(o_t) > B_w] with the pre-update networks; gated
  advantage Â_t = (1 − g_t)·Ã^T_t − g_t·Ã^C_t, with Ã the batch-standardised advantages (the LX scale device).
- Clipped surrogate L = −mean[min(ρ_t Â_t, clip(ρ_t, 1 ± 0.2) Â_t)], ρ_t = exp(log π_new(u_t) − log π_old(u_t)).
- **Formulation difference (flagged):** PPO has no action-value cost critic. Its gate asks whether the *current policy
  on average* keeps the patient within budget from this state (V_C), whereas LX asks it of a specific action (Q_C).
  S2 is therefore a different formulation; S2 − S0 is not a pure algorithm comparison.

### Coordination mechanism for S3–S6 (reference: `lexmarl` ceiling × fraction)
Toxicity specialist X (actor on shared + toxicity features, 19) chooses a_c, ceiling c = 50(a_c + 1); oncology
specialist O (actor on shared + oncology features and c/100, 16) chooses a_f, fraction f = ½(a_f + 1); executed request
d = f·c; critics see only a_exec. X owns the cost critics and P̂, O owns the tumour critics. Warm-up (off-policy):
a_c = 1, a_f ~ U(−1, 1). The composition is a separate module (`coordination.py`) behind a small interface
(`compose`, `warmup_action`, `override`), so later studies can plug in residual adjustment, feasible-action masking,
hierarchical or budget-allocation mechanisms without changing the learners. **This sprint uses only ceiling ×
fraction.**

### S3 — lexicographic multi-agent SAC
- CTDE "MASAC": decentralised squashed-Gaussian specialists, centralised critics on (o, a_exec) (as in MADDPG-style
  centralised critics, with SAC's maximum-entropy actors; Haarnoja et al. 2018b; Lowe et al. 2017).
- X (reparameterised a_c ~ π_X): L_X = mean[(2g − 1)·a_c + α_X log π_X(a_c|o_X)], g = 1[D̂(o, a_c) > B_w] at the
  sampled ceiling (the `lexmarl` boundary-tracking step, entropy-regularised).
- O (reparameterised a_f ~ π_O(·|o_O, c), with a_c ~ π_X detached): L_O = mean[−Q_T1(o, a_exec) + α_O log π_O(a_f|·)].
- Soft tumour target includes **only O's entropy**: y_T = r^T + γ(1 − done)[min Q'_T(o', a'_exec) − α_O log π_O(a'_f|·)],
  a'_c ~ π_X, a'_f ~ π_O(·|o'_O, c'). Q_C target: c + γ(1 − done) max Q'_C(o', a'_exec). X's entropy regularises X's own
  objective only, so the tumour critic does not value the toxicity specialist's exploration (no shared reward).
- Separate temperatures α_X, α_O, each with target −1 and α₀ = 0.1.

### S4 — lexicographic MAPPO (Yu et al. 2022)
- Decentralised squashed-Gaussian specialists (state-independent log σ), centralised value functions V_T(o), V_C(o)
  on the full observation, GAE as S2.
- Joint likelihood (sequential factorisation): log π(a_c, a_f | o) = log π_X(a_c|o_X) + log π_O(a_f|o_O, c); each
  specialist has its own ratio and clipped surrogate (MAPPO's per-agent clipping), its own optimiser.
- O's advantage: Ã^T in every state (O doses inside the region).
- X's advantage: Â^X_t = (1 − g_t)·standardise(a_c,t − tanh μ_X(o_t)) − g_t·Ã^C_t, g_t the state-level gate of S2. In
  feasible states this is the score-function estimator of ∇E[a_c] ("raise the ceiling", the `lexmarl` X semantics);
  in infeasible states X is credited with the cost advantage of the joint action (MAPPO's shared-advantage credit).
- **Formulation difference (flagged):** state-level gate (as S2) instead of the ceiling-level gate of S6.

### S5 — lexicographic MADDPG (Lowe et al. 2017)
- Deterministic specialists and composition exactly as S6; centralised **single** critics Q_T(o, a_exec),
  Q_C(o, a_exec) (the joint action enters through the composition, so no unexecuted proposal reaches a critic).
- DDPG updates: y = x + γ(1 − done)Q'(o', a'_exec(μ'_X, μ'_O)) with target actors and **no** target smoothing; actors
  updated after every critic update (no delay); soft targets τ = 0.005 every update.
- Difference from S6 (MATD3; Ackermann et al. 2019): exactly the three TD3 modifications (twin critics with min/max,
  target smoothing, delayed actor updates). Consequence for the lexicographic semantics: D̂ uses the single Q_C, so the
  feasibility estimate is not pessimistic by construction. This is flagged; it is the MADDPG/MATD3 difference itself.

### S6 — noise-trained lexicographic MATD3 (reference)
`LexMatd3Learner` (arm `lmatd3`, `train_noise = mixture`) as in `docs/lexmarl_specification.md` §6, unchanged.

## 5. Hyper-parameters (pre-specified)

| | S0 / S6 | S1 / S3 (SAC) | S5 (MADDPG) | S2 / S4 (PPO) |
|---|---|---|---|---|
| networks | 256×256 (historical) | 256×256 | 256×256 | 256×256 |
| learning rates | 3e-4 | 3e-4 (actor, critics, α) | 3e-4 | 3e-4, Adam ε 1e-5 |
| batch / buffer | 256 / 200k | 256 / 200k | 256 / 200k | rollout 10 episodes, minibatch 32, 10 epochs |
| updates | 2 per env step | 2 per env step | 2 per env step | per rollout |
| τ | 0.005 | 0.005 | 0.005 | — |
| exploration | Gaussian (σ 0.15; S6 σ/√2 each) | policy entropy (auto α) | Gaussian σ 0.15/√2 each | policy sampling |
| other | delay 2, smoothing 0.2/0.5 | H̄ = −1 per agent, α₀ 0.1 | no delay, no smoothing | clip 0.2, λ 0.95, grad-norm 0.5, entropy coef 0 |
| pre-activation bound | S0 none (historical), S6 3 | n/a (log σ clipped) | 3 (as S6) | n/a |
| warm-up | 30 episodes uniform | 30 episodes uniform | 30 episodes uniform | none (on-policy) |

- Two updates per environment step is the OncoRL off-policy convention (S0, S6); it is kept for S1, S3, S5 so the
  off-policy sandboxes share the gradient budget. PPO uses its own algorithm-specific schedule (Andrychowicz et al.
  2021 defaults, scaled to the tiny rollout budget). Optimiser settings are not forced to be identical across
  algorithm families.
- P̂: 64×64, Adam 1e-3, pre-fit for 1000 steps on the first data before first use (off-policy: end of warm-up; PPO:
  first rollout), then trained with every update.

## 6. Budget and schedule

**Stage 1 (this sprint).** 7 sandboxes × seeds {0, 1, 2} × 300 training episodes = 6,300 episodes. Checkpoints and
selection evaluations at episodes 100, 200 and 300 (validation 0–24, mixture assignment); all checkpoints kept.
Stage 0 smoke runs (30 episodes, seed 99) precede it. Simulator experience is recorded per run: episodes,
transitions, simulated patient-days, gradient updates (critic, actor), rollout sizes and wall time.

**Stage 2 / Stage 3 (configured, not run).** 1000 episodes × 3 seeds (checkpoints every 250); 3000 episodes × 5 seeds
(historical schedule: warm-up 100, checkpoints every 250).

## 7. Isolation and leakage requirements

- One operating-system process per (sandbox, seed) training job; each owns its environment, simulator state, RNG
  streams, networks, optimisers, replay or rollout buffers, exploration process, P̂, checkpoints, logs and output
  directory. No sandbox loads another's parameters, buffers or auxiliary predictions.
- Evaluation builds its own environment and policy, never updates weights, buffers, optimiser or estimator state,
  and reads only `env.observation("base")`.
- Simulator-derived quantities (r^T, c, C_<t, done, discount) are training targets only, never observations.
- Automated tests (§8) check all of this, including a cross-sandbox contamination test and a concurrency test.

## 8. Correctness gates (before Stage 1)

For every new learner (S1–S5): loss and target definitions against hand computations; gradient flow (finite
differences where the loss is smooth; isolation of specialist parameters; critics not updated by actor losses);
terminal handling (no bootstrap after `done`) and per-transition discounts; action transformations and the
proposed/executed consistency; protocol enforcement; replay/rollout integrity; checkpoint round trip and bit-identical
resume; deterministic evaluation (mean action) and stochastic sampling from the learner's generator; observation and
cohort isolation; noise reproducibility.
- SAC/MASAC: squashed-Gaussian log-density checked against the change-of-variables density; soft target contains
  −α log π of the correct agent; temperature update direction.
- PPO/MAPPO: stored log-probabilities equal the policy's log-probability of the stored samples at collection; ratio
  exactly 1 before the first step; GAE against a hand-computed example with mixed discounts and terminations;
  clipping zeroes the gradient outside the trust region; MAPPO joint log-likelihood = sum of specialist terms.
- Multi-agent: specialist observation isolation, centralised critic inputs (executed request only), zero
  cross-gradients, both specialists receive non-zero gradients, no-freedom states counted separately.
- **Controlled problem:** a one-step synthetic problem (27-dimensional irrelevant context, tumour reward d/100, cost
  3(d/100)² weeks, P̂ = 0) whose lexicographic optimum is the feasibility boundary d* = 100·√(B_w/3) ≈ 69.0 mg/m².
  Every learner must bring its deterministic dose within ±10 mg/m² of d* within a fixed update budget.
- Regression: S0 and S6 sandboxes equal `lexmarl.train` bit for bit (short run); the adapter reproduces stored
  original-TD3 evaluation rows exactly.
- Isolation: cross-sandbox contamination test; two sandboxes trained concurrently in separate processes equal the
  same runs trained sequentially; evaluation leaves every state hash unchanged.
- Stage 0 smoke runs (30 episodes, seed 99) in OncoRL, checked for non-finite values, collapse, saturation and
  proposed/executed mismatch.

A sandbox with an unresolved defect is marked INVALID and excluded from screening; the others proceed.

## 9. Screening evaluation and diagnostics

- Every checkpoint (100, 200, 300) of every run on the screening set (validation 25–99 × 4 ANC models), clean and
  medium noise: 21 runs × 3 checkpoints × 600 = 37,800 episodes. The primary checkpoint per run is chosen by the
  patient-level rule (`lexmarl` §7, α = 0.10, rule metrics on the mixture selection set).
- Endpoints: TC, adj (frontier of the tuned κ5–κ20 rules on the same patients and noise), dense and hindsight frontier
  sensitivity, DSN, share DSN > 10, mean excess, prolonged severe neutropenia, nadir < 0.2, cumulative dose and TC by
  sensitivity group, mean |Δdose|, voluntary and mandatory holds, premature discontinuation, seed variability,
  learning curves (selection and screening adj over checkpoints), experience and compute.
- Q-critic sandboxes (S0, S1, S3, S5, S6): critic dose-direction probe (method of ANC-first §7) on validation 25–49 ×
  4 ANC models (100 states per seed), tumour and cost critics.
- Value-function sandboxes (S2, S4): explained variance and mean bias of V_T and V_C against realised returns-to-go
  on the screening episodes (no action-value claim is made for a state-value function).
- Multi-agent sandboxes (S3–S6): specialist decisions, specialist gradient statistics, binding frequency (dose at the
  ceiling), X-holds, executed infeasibility, and paired interventions O := ceiling and X := 100 at the primary
  checkpoint (screening set, clean).

## 10. Screening classification (pre-specified)

Primary screening metric: adj on the screening set under **medium** noise at the primary checkpoint (the reference is
noise-trained); the clean value is reported alongside. With three seeds no superiority is claimed; intervals are
descriptive.

- **INVALID** — any unresolved gate failure, non-finite training, proposed/executed mismatch or isolation defect.
- **Constraint satisfaction** (needed for PROMISING) — share of patient-episodes with DSN > 10 not above the κ10
  rule's on the same patients and noise, voluntary holds ≤ 25% of decisions, and no zero-dose, maximum-dose or
  toxicity-specialist-collapse flag on a majority of seeds.
- **Trend** — Δ = adj(300) − adj(100) on the screening set, medium noise, mean over seeds; "improving" if Δ > 0 in at
  least 2 of 3 seeds.
- **PROMISING** — valid, constraint satisfaction, and either (a) mean adj ≥ adj(S0) − 0.03, or (b) improving trend with
  mean adj > 0 (above the rule frontier).
- **UNPROMISING** — valid, mean adj < adj(S0) − 0.06, every seed below S0's mean, and not improving.
- **INCONCLUSIVE** — everything else (including slow but improving learners).
- S0 is classified by the same rule with "(a)" read as satisfied.
- Extended training (Stage 2) is recommended for PROMISING and, where the trend is positive, INCONCLUSIVE sandboxes.

**Pre-specified paired comparisons (descriptive):** S1 − S0, S2 − S0, S3 − S1 (multi-agent SAC vs SAC), S4 − S2
(MAPPO vs PPO), S5 − S6 (MADDPG vs MATD3), S6 − S0, S3 − S6 and S5 − S6 (algorithm under fixed coordination), each
arm − rule. Multi-agent specialist contributions are judged by the paired interventions.

## 11. Resources and execution

- Launcher: bounded worker pool (default 3), one process per job, thread limits (OMP/MKL/torch = 1), lock files with
  PID (no duplicate job), resumable atomic checkpoints, failure detection from exit codes and logs, start gating on
  the kernel's free-memory level (`kern.memorystatus_level` ≥ 20%), pausing the newest job (SIGSTOP) when the level
  falls below 10% or the pressure level is critical and resuming it when memory recovers, a resource log (load, free
  memory, pressure, compressor, swap, thermal sleeps) every 30 s, and `caffeinate -is` for the campaign's duration.
- Resource incidents and actual costs are reported.
