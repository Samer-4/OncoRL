# RL algorithms in OncoRL

> **Simulation only.** These agents were trained and evaluated on synthetic patients in a research simulator. None is a
> clinical decision tool, and none was shown to outperform the tuned ANC-guided titration rule
> ([`docs/research/index.md`](../research/index.md)).

## 1. The decision problem the learners solve (v2)

- **Formulation.** A constrained, partially observable, finite-horizon decision process with variable-length steps
  (`docs/reward_design_study.md` §1.1; `docs/v2_rl_architecture.md` §1–§2):

  > maximise E[tumour control at day 189] subject to E[days of severe neutropenia] ≤ κ (κ = 10 days, a research threshold)

- **Lagrangian reward.** Per transition, r = tumour − λ·cost. Tumour = −Δ log SLD_true; cost = severe-neutropenia days
  / 7. The discount is γ^(Δt / 21 d) with γ = 1.
- **Dual update.** λ is updated by dual ascent every 20 training episodes:
  λ ← clip(λ + 0.05·(mean DSN − κ)/κ, 0, 5), pooled over ANC models (`src/oncorl/v2rl/train.py`, `Multipliers`).
- **Actions.** Continuous, normalised to [−1, 1], and mapped to a requested dose of 0–100 mg/m² (an exploratory
  simulated range). The environment then applies the mandatory hold rules (see `architecture.md` §5).

## 2. Algorithms

| agent type (`agent.type`) | class (`src/oncorl/v2rl/learners.py`) | actors | critic input | used in |
|---|---|---|---|---|
| `td3` | `TD3Learner` | one actor on all 27 (or 34) features | (o, a) | S3–S14 |
| `matd3` + combiner `hard_min` / `hard_min_gap` / `softmin_st` / `softmin_st_gap` | `MATD3Learner` | oncology actor (shared + oncology features) and toxicity actor (shared + toxicity features) | (o, a_O, a_X, min) with `raw_and_min`, or (o, min) with `executed` | S3–S5 |
| `matd3_seq` + `sequential` | `SequentialMATD3Learner` | toxicity actor proposes D_tox; oncology actor, conditioned on D_tox, adds ±20 mg/m² | (o, executed request) | S7, S8 |
| `matd3_seq_bounded` + `sequential_bounded` | `SequentialBoundedMATD3Learner` | as above, with a headroom-scaled (clamp-free) composition | (o, executed request) | S10 |
| `td3_struct` | `TD3StructuredLearner` | as `td3` | structured dose-effect critic | S14 |
| `matd3_seq_struct` + `sequential` | `SequentialStructuredMATD3Learner` | as `matd3_seq` | structured dose-effect critic | S14 |

The v1 benchmark uses a separate, from-scratch TD3: `TD3Agent` and `TD3Policy` in `src/oncorl/agents/td3.py`, explained
in `docs/td3_explained.md`.

### 2.1 TD3 (Fujimoto et al. 2018)

Both TD3 implementations follow the authors' reference:

- twin critics with a clipped double-Q target;
- target-policy smoothing: noise σ = 0.2 clipped to ±0.5;
- delayed actor and target updates (every 2 critic updates);
- Polyak averaging τ = 0.005.

`d = 1` only at true terminations: patient death in v1, and day 189 in v2. A time-limit truncation bootstraps.

### 2.2 MATD3 with a min combiner

- **Execution.** The executed request is m = min(a_O, a_X): the toxicity actor's output acts as a ceiling on the
  oncology proposal (`src/oncorl/v2rl/combiner.py`, `hard_min`).
- **Actor update.** Both actors take one joint gradient step on −Q₁.
- **Variants:**
  - `*_gap` adds β·((a_O − a_X)/2)², with β = 0.05;
  - `softmin_st` keeps the hard-min value in the forward pass but uses log-sum-exp soft-min gradient shares
    (τ = 5 mg/m²). This is a declared surrogate gradient;
  - `critic_input: executed` gives the critic only the executed request, which removes the raw-proposal channel.
- **Why it struggled** (`docs/v2_rl_matd3_diagnostics.md` F2–F4): the non-binding actor receives a gradient only
  through the critic's raw-input partial derivative, which is ≈ 0 for a correct critic. Taking the min of two
  independently noised actions also biases exploration toward lower doses.

### 2.3 Sequential (toxicity-led) coordinated MATD3

The toxicity actor proposes a reference dose D_tox = 50(a_X + 1). The oncology actor sees its own features plus
c = D_tox/100 and outputs an adjustment ΔD = 20·a_O mg/m². The request is D_req = clip(D_tox + ΔD, 0, 100).

- **Critics** are executed-dose critics Q(o, D_req). The two proposals never enter the critic.
- **Exploration** noise is added to each actor in turn: the oncology actor sees the toxicity actor's *noisy* proposal.
- **Known defect (audit F2):** wherever the clip is active, both actors' gradients are exactly zero. With n = 3 targets,
  this region became absorbing in 2 of 5 seeds (`docs/v2_rl_nstep_report.md` §3.8).

The ±20 mg/m² bound is an experimental design choice, not a safety margin.

### 2.4 Bounded (clamp-free) coordinated MATD3

The composition is m = a_X + a_O·r, where the headroom r = min(k, 1 − a_X) when increasing and min(k, 1 + a_X) when
decreasing (k = 20/50). The request is therefore bounded by construction and strictly increasing in both actors. It is
identical to the sequential map whenever 20 ≤ D_tox ≤ 80 mg/m² (`SequentialBoundedMATD3Learner` docstring).

### 2.5 Structured dose-effect critic (`*_struct`)

Q(s, a) = V(s) + g(s, a) − g(s, a_ref):

- V(s) is the original critic evaluated at a reference action a_ref: the last administered dose, or 75 mg/m² before the
  first dose.
- g(s, a) = u(s)·a + v(s)·a², with (u, v) linear in the standardised observation (`DoseEffectHead`).

**Counterfactual supervision** (`src/oncorl/v2rl/counterfactual.py`, `train.py`):

- On every 4th learning episode, one decision state is snapshotted: the 2nd administered dose, or, with probability
  1/2, a later one.
- From that snapshot, the policy's own dose, ±5, ±10 and ±20 mg/m², and 100 mg/m² are replayed, with the current
  deterministic policy continuing afterwards.
- A class-balanced dose-difference loss (weight 1.0) is added to the variance-normalised Bellman loss.
- The counterfactual outcomes are critic targets only; they never enter an observation.
- This costs about 2.1× (TD3) and 2.3× (MATD3) the simulator steps of a standard run.

### 2.6 Options shared by all v2 learners

- **`agent.n_step`:** n-step targets through `NStepReplay` (`src/oncorl/v2rl/buffer.py`). n = 3 was studied (S8). There
  is no off-policy correction.
- **`agent.observation`:** `base` (27 features) or `history_v1` (34). The history layout appends seven causal
  treatment-response features (S5).

## 3. Hyperparameters

v2 values are from `configs/v2rl/pilot.yaml`, shared by every κ = 10 arm. v1 values are from
`configs/ahn_setting{1..5}.yaml`.

| setting | v1 TD3 | v2 learners |
|---|---|---|
| networks | 256 × 256, ReLU | 256 × 256, ReLU |
| actor / critic learning rate | 3e-4 / 3e-4 | 3e-4 / 3e-4 |
| discount | γ = 0.99 per 6-hour step | γ = 1 per 21 days (finite horizon) |
| τ, policy noise, noise clip, policy delay | 0.005, 0.2, 0.5, 2 | 0.005, 0.2, 0.5, 2 |
| exploration noise (normalised) | 0.1 | 0.15 |
| batch / buffer | 256 / 1,000,000 | 256 / 200,000 |
| gradient clipping | none | global norm 10 |
| budget | 200,000 steps, 10,000 warm-up, 1 update per step | 3000 episodes, 100 warm-up, 2 updates per transition |
| checkpoint selection | every 5000 steps on 20 validation patients | every 250 episodes on validation patients 0–24 × 4 ANC models (best feasible) |
| seeds per arm | 5 | 5 (the pilot used 2) |

The v2 structured critics add the `cf_*`, `head_l2` and `ref_default_mg` settings in `AgentSpec`
(`src/oncorl/v2rl/config.py`). They were not tuned.

## 4. Checkpoints

- **v2:** `best.pt` and `last.pt` store the networks, optimisers, RNG states, the full `AgentSpec`, and a `kind` equal to
  the learner's class name. `load_learner` (`src/oncorl/v2rl/learners.py`) rebuilds the learner from the spec, with safe
  `weights_only` loading. Resuming also uses `last_buffer.npz` and `trainer_state.json`.
- **v1:** `TD3Agent.save` / `load` with `CHECKPOINT_FORMAT_VERSION = 1`.
- Checkpoints are not in git; they are listed in `ARTIFACTS.sha256` ([`reproducibility.md`](reproducibility.md)).

## 5. Limitations of the learned methods

| method | documented limitation | source |
|---|---|---|
| all v2 learners | Critics choose the better dose direction 48–51% of the time, although a higher dose is truly better in about 82% of states | `docs/v2_rl_engineering_audit.md` F1 |
| all v2 learners | The constraint acts on the *exploring* policy, so deployed deterministic policies land at DSN 7.7–11.1 days | audit F5 |
| all v2 learners | Checkpoint selection on 25 patients adds variance without measurable benefit; the critic estimates a smoothed, pessimistic value | audit F6, F8 |
| all v2 learners | Missingness inputs never train under clean training; medium-noise evaluation is off-distribution | `docs/v2_rl_architecture.md` §3b |
| all v2 learners | Front-loading may exploit the Krishnan resistance clock, a phenomenological model property | `docs/v2_rl_pilot_report.md` §3; `docs/reward_design_study.md` §0 |
| v1 TD3 | Collapse to the zero-dose bound in most runs; actor tanh saturation | `docs/v1_ahn_benchmark.md` §5.3; `docs/td3_explained.md` §8 |
| hard-min MATD3 | Lower tumour control than TD3 by 0.05–0.07 (bootstrap intervals); flat gradients for the non-binding actor; downward exploration bias | `docs/v2_rl_k10_study_report.md`; `docs/v2_rl_matd3_diagnostics.md` |
| sequential MATD3 | Zero-gradient plateaus at the clip; still undervalues higher doses; no demonstrable difference from TD3 | audit F2; `docs/v2_rl_coordinated_matd3_report.md` |
| bounded MATD3 | No reliability or tumour-control gain; oncology actor at its tanh limit more often (34% vs 24% of states) | `docs/v2_rl_action_boundary_report.md` |
| n-step targets | No critic-accuracy gain; TD3's critic became more sharply peaked at its own action | `docs/v2_rl_nstep_report.md` |
| structured critic | Improves TD3 relative to the original TD3, not relative to the rule; more prolonged severe neutropenia (14.2% vs 11.0%); about twice the simulation; no gain for MATD3 (one failed seed); the critic's best-dose pick is no better than always choosing the highest dose | `docs/v2_rl_structured_critic.md` |
| all comparisons | Five seeds per arm; intervals that include zero are not evidence of equivalence | [`docs/research/integrity.md`](../research/integrity.md) §5 |
