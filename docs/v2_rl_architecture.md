# OncoRL v2 RL pipeline: architecture, reward and observation design

> **Research only.** The simulator, the synthetic patients and every learned policy are **not** clinically
> validated. The continuous dose range [0, 100] mg/m² is an *exploratory simulated* range, not a dosing
> recommendation. The original AhnChemoEnv benchmark (`oncorl.envs`, `oncorl.agents`, `configs/ahn_*`,
> `results/ahn_*`) is untouched. The new package `oncorl.v2rl` only imports two generic helpers from it
> (`mlp`, `soft_update`/`_frozen`).
>
> Pilot results: `docs/v2_rl_pilot_report.md`. The background reasoning is in `docs/reward_design_study.md` (RDS).

## 0. Decisions taken in this phase and how they relate to the earlier proposal

`docs/rl_environment_spec.md` (proposal, not implemented) recommended discrete label doses and a single agent. The
project lead then **locked** a continuous two-actor architecture with a min combiner. That is RDS §7.5 variant 2
(shield/cap), not the multiplicative rule analysed as degenerate in RDS §7.1–7.3. Differences from the proposal:

| Topic | Earlier proposal | Implemented (reason) |
|---|---|---|
| Action | Discrete {100, 75, 55, hold} | Continuous [0, 100] mg/m². Doses < 55 mg/m² are outside every source's calibration (Krishnan: 100 mg/m² only; Ozawa PK: mostly 60). The tumour model's linear dose effect is extrapolated there |
| Agents | Single agent | TD3 (single) and MATD3 (two actors, hard-min combiner), as locked by the project lead |
| ANC < 1.5 rule | Action mask | Mandatory override with full logging. Masks are not natural for continuous actions, and the hold indicator `tox_below_hold` is observed, so the override is a deterministic, learnable function of the observation |
| ANC observation | 6-hourly, noise-free | Measured lab draws only: the pre-dose visit count plus interim counts on days 7 and 14 of each course, with optional noise and missingness. This is more realistic and removes the privileged 6-hourly signal |
| Exposure observation | Encoded signals incl. concentration B, AUC, R | Dose record only (cumulative dose, last dose, days since dose). Plasma concentration and AUC depend on the hidden clearance and are not routinely measured. R is a hidden patient parameter (latent resistance) and is excluded |
| Constraint | Robust per-configuration multipliers | Implemented (`per_config_multiplier: true`). The pilot uses one **pooled** multiplier, because 2 seeds × 3000 episodes are too few to estimate four multipliers |

## 1. Decision process (`oncorl/v2rl/env.py`)

- **Episode.** One synthetic patient (training cohort for training, validation cohort for selection and
  reporting) × one of the four published ANC configurations. The test cohort is never built
  (`data.cohort("test")` raises).
- **Visits.**
  - At t₀ = 0, then +21 d after a dose (label q3w) and +7 d after a hold [PROPOSED re-check].
  - Decisions occur only at visits with t < 168 d.
  - The transition that crosses day 168 continues **without treatment to day 189**, the fixed evaluation day
    (week-27 scan). Episodes always end at day 189, so no early termination exists that a policy could exploit.
  - Progression is an outcome, not a terminal event.
- **Simulation.** Continuous between decisions. The wrapper calls `PharmacometricSimulator.administer/advance`.
  No equation is re-implemented.
- **Executed dose:**

  ```
  request = oncology_proposal                       (TD3)
  request = min(oncology_proposal, toxicity_ceiling) (MATD3, hard-min, computed in the env)
  if measured pre-dose ANC < 1.5e9/L  -> hold ("anc_below_threshold", label, mandatory)
  elif request < 5 mg/m2              -> hold ("below_min_dose", PROPOSED)
  else                                -> administer request
  ```

  A zero dose and a skipped dose are the same event: no drug, 7-day revisit, the same observation update
  (tested).
- **Discounting.** The per-transition factor is γ^{Δt/21 d}, with γ = 1 by default (finite horizon). Variable
  interval lengths are therefore handled in time, not in visits. `done = 1` only at day 189, the true end of the
  finite-horizon objective.

## 2. Reward (`env.step` components; `learners.py` combines them)

Per transition k (t_k → t_{k+1}):

```
tumour_k = −[ log SLD_true(t_{k+1}) − log SLD_true(t_k) ]        (dimensionless; normalised by baseline)
cost_k   = (days with true ANC < 0.5e9/L in (t_k, t_{k+1}], 6-h resolution) / 7 d
r_k      = tumour_k − λ · cost_k
```

- **No double counting.** Σ tumour_k = −log(SLD(189)/SLD(0)) exactly (tested). The tumour reward uses the *true*
  SLD (privileged training signal), so scans neither add nor remove reward.
- **Toxicity over the whole interval.** Toxicity is integrated over every 6-h interval of the transition, and
  over the follow-up for the last one.
- **No bonuses or arbitrary penalties.** There is no +50/−100 bonus and no cumulative-dose penalty.
- **Shared objective.** Both MATD3 actors optimise the same shared Q. No agent-specific auxiliary loss is enabled,
  except the explicitly separated action-gap regulariser in ablations B and D.
- **λ:**
  - `mode: fixed` sweeps preferences.
  - `mode: lagrangian` sweeps constraints, with E[DSN₀–₁₈₉] ≤ κ and κ ∈ {5, 10, 15, 20} d (research
    thresholds). Dual ascent runs every 20 learning episodes:
    λ ← clip(λ + 0.05·(mean DSN − κ)/κ, 0, 5).
  - The warm-up episodes do not drive λ.
- **Normalisation.** The buffer stores (tumour, cost) separately, and r is formed at sampling time with the
  *current* λ, so stored rewards never go stale (tested). λ₀ = 0.2 per severe-neutropenia week is chosen from RDS
  §5 (empirical shadow price 0.1–0.3).

## 3. Observations (`env.features`)

All features come from measurements available at the visit. Unavailable values are filled with 0 and carry
explicit flags.

| Group | Features | Seen by |
|---|---|---|
| Shared history | time/168; doses/8; cumulative dose/800; last dose/100; days since dose/21; has-dosed flag; last-was-hold flag | both actors and TD3 |
| Oncology | log(T_last/T₀); log(T_last/T_prev) + flag; log(T_nadir/T₀); scan age/63; number of scans; last scan missing; log(T₀/60 mm) | oncology actor and TD3 |
| Toxicity | visit ANC/5; log(ANC/ANC₀); below-1.5 flag; lowest measured ANC this course; number of draws < 0.5 and < 1.0 this course; missing-draw fraction; previous-course minimum + flag; ANC trend; courses with a measured value < 0.5; log(ANC₀/5) | toxicity actor and TD3 |

- **Never observed:** patient parameters, the resistance factor R, true SLD between scans, true or 6-hourly ANC,
  concentration, AUC, the ANC configuration, and any future value. Feature names are audited by a test, and a
  test shows that observations depend only on past actions.
- **TD3** receives the union of the two actors' observations. The **MATD3 critics** receive that union too, plus
  both raw proposals.

### 3a. Optional history layout `history_v1` (added 2026-11-15; `agent.observation`)

The default layout (`base`, the 27 features above) is unchanged, byte for byte, and was verified against a golden
record: `tests/data/v2rl_base_observations.npz`. Every run before 2026-11-15 uses it. The `history_v1` layout
appends 7 features built only from dated measured labs, observed scans and the dosing record:

| Feature | Definition | Unavailable (→ 0) when | Seen by |
|---|---|---|---|
| `hist_prev_dose_frac` | dose of the course before the latest one / 100 | < 2 doses | both actors and TD3 |
| `hist_last_delay_frac` | (gap between the last two doses − 21 d) / 21 d | < 2 doses | both actors and TD3 |
| `toxh_depth_last` | log(lowest measured draw since the last dose / measured pre-dose count that day) | no dose yet | toxicity actor and TD3 |
| `toxh_depth_prev` | the same, for the previous course | < 2 doses | toxicity actor and TD3 |
| `toxh_nadir_day_last` | date of that lowest measured draw relative to the dose / 21 | no dose yet | toxicity actor and TD3 |
| `toxh_recovery_per_week` | log rise from the lowest to the latest measured draw per week (actual draw dates) | no dose yet; 0 if the lowest draw is the latest | toxicity actor and TD3 |
| `onch_dose_between_scans` | dose given between the last two observed scans / 300 | < 2 observed scans | oncology actor and TD3 |

- **No new mask inputs.** Whether each feature is available is already encoded exactly by an existing base feature
  (`n_doses_frac`, `has_dosed`, `tox_has_prev_course`, `onc_has_trend`); this is tested.
- **Missing interim draws.** These features use whichever draws were measured. So with a missing day-7 draw, the
  "nadir" is the lowest of the remaining draws: shallower, and dated later.
- **Terminal state.** In the terminal observation after the last transition, every draw of the final course can be
  missing. The `*_last` features are then 0; they are never used for a decision.
- **Exclusions.** The true (between-draw) nadir and every hidden simulator state are excluded. A test removes the
  simulator, corrupts all true quantities, and shows the observation is unchanged.

### 3b. Known issue: missingness inputs are untrained under clean training (found 2026-11-15)

`tox_missing_frac_course` and `onc_last_scan_missing` are identically 0 when training uses clean observations, as all
κ = 10 runs did.
- **What this means.** An input that is always 0 gives its first-layer weights a zero gradient, so those weights stay
  exactly at their random initial values. The trained TD3 seed 0 and MATD3 hard-min seed 0 checkpoints were checked:
  max |W − W_init| = 0.0 for both columns.
- **Effect at evaluation.** Under medium/high-noise evaluation, a missing draw or scan therefore feeds a random,
  untrained weight vector into the actor. This is one possible contributor to the clean→medium degradation reported
  for every clean-trained agent. It affects all clean-trained agents equally.
- **Status.** Documented, not fixed. Fixing it would change the original baselines. Options for a later, separately
  approved change: train with observation noise, or drop or zero the indicators.

## 4. Observation noise (`oncorl/v2rl/noise.py`)

| Level | Scan log-SD per lesion | ANC log-SD | P(interim lab missing) | P(scan missing) |
|---|---|---|---|---|
| clean | 0 | 0 | 0 | 0 |
| low | 0.10 | 0.10 | 0.05 | 0 |
| medium | **0.205 (Krishnan 2021 residual, published)** | 0.20 | 0.10 | 0.05 |
| high | 0.41 | 0.35 | 0.25 | 0.15 |

Everything except the published scan residual is PROPOSED.

- **Where noise enters.** Noise is applied to *measurements* (each lesion at each scan, each lab draw), and
  derived features are recomputed from them. Simulator dynamics are never touched (tested: with a fixed action
  sequence, true outcomes are identical across levels).
- **What is never missing.** The pre-dose visit count is never missing (mandatory before dosing). The baseline
  scan is never missing.
- **Effect on the hold rule.** The ANC hold rule uses the *measured* count, as a clinic would. Noise can
  therefore trigger or miss a hold. This applies to every policy equally.
- **Common random numbers.** Noise is indexed by calendar day and scan number, so all policies see identical
  perturbations whenever they measure on the same day.
- **Three independent seed streams.** Patients (cohort master seed), training (run seed) and noise
  (`noise.master_seed`, keyed by cohort, patient, configuration and replicate).

## 5. Learners (`oncorl/v2rl/learners.py`)

**TD3.** Fujimoto et al. 2018: twin critics, clipped double-Q, delayed actor updates (every 2 critic updates),
target-policy smoothing (σ = 0.2, clip 0.5), Polyak τ = 0.005, Gaussian exploration σ = 0.15 in normalised units.

**MATD3.**
- **Actors.** Two deterministic actors on role-specific observation slices.
- **Critics.** Centralised twin critics Q(o_joint, a_O, a_X, m), with m = min(a_O, a_X). They use the same TD3
  machinery, and smoothing noise is applied to each target action.
- **Actor update.** L = −mean Q₁(o, π_O(o_O), π_X(o_X), m) [+ β·gap]. The joint backward pass gives each actor
  the gradient of Q with respect to its own action, with the partner held at its current policy.

**Coordination ablations** (`agent.combiner`):

| | Combiner | Actor-gradient path to the *non-binding* actor |
|---|---|---|
| A | `hard_min` | only via the critic's raw-input partial ∂Q/∂a, which should be ≈ 0: the flat-gradient problem. Logged as \|∂Q/∂a\| per actor |
| B | `hard_min_gap` | plus β·((a_O − a_X)/2)², β = 0.05: pulls the two proposals together |
| C | `softmin_st` | straight-through soft-min: **forward value = hard-min** (no negative or below-min doses, critic always evaluated at the executed value). **Backward** = log-sum-exp gradients σ((a_X − a_O)/τ) and σ((a_O − a_X)/τ), which are positive, monotone and sum to 1. τ = 5 mg/m² = 0.1 normalised units. The train/execution mismatch is confined to the gradient: the non-binding actor receives the share σ(−\|gap\|/τ) of ∂Q/∂m, which the real environment would not give it |
| D | `softmin_st_gap` | C + B |

**What centralised critics do not solve.** A centralised critic cannot create a gradient that the environment
does not have. Under the hard-min, the non-binding proposal has *no* effect on the outcome. Its gradient is
therefore pure critic noise, and that actor drifts (§7 of RDS). The pilot measures this directly with |∂Q/∂a| per
actor, saturation fractions and the override rate.

### 5a. Sequential (toxicity-led) coordinated MATD3 (`agent.type = matd3_seq`, added 2026-11-15; experimental)

A separate learner class (`SequentialMATD3Learner`, checkpoint kind of the same name). The existing learners are
unchanged: two internal hooks were factored out of the base class (`_make_actors`, `_smoothed_target_actions`),
and a golden record (`tests/data/v2rl_learner_golden.npz`) pins every pre-existing learner's initial weights, updates
and actions bit-for-bit.

**Composition.** Normalised actions a = (a_O, a_X), each in [−1, 1]:

| step | quantity |
|---|---|
| toxicity actor (shared + toxicity features, unchanged partition) | a_X = π_X(o_X); reference dose D_tox = 50 (a_X + 1) mg/m² |
| conditioning input | c = (a_X + 1)/2 = D_tox / 100 (the toxicity actor's current proposal) |
| oncology actor (shared + oncology features, unchanged partition, plus c) | a_O = π_O(o_O, c); adjustment ΔD = R a_O, R = `seq_adjust_mg` = 20 mg/m² |
| request sent to the environment | D_req = clip(D_tox + ΔD, 0, 100) ⇔ m = clamp(a_X + k a_O, −1, 1), k = R/50 |
| environment (unchanged) | measured visit ANC < 1.5 → no dose; D_req < 5 mg/m² → hold |

R is an experimental design choice, not a clinically validated safety margin.

**Critics.** Executed-dose twin critics Q_i(o_joint, m), exactly as `critic_input = executed`: the two proposals never
enter the critic. Here m is the request before the environment's hold rules, as for the existing executed-dose critic.
Those rules depend only on the observed visit ANC and on the request itself.
Target: y = r + γ^{Δt/21}(1 − done) min_i Q′_i(o′, m′). The target actors act sequentially, with smoothing:
a_X′ = clip(π′_X(o′) + ε_X), then a_O′ = clip(π′_O(o′, (a_X′ + 1)/2) + ε_O), where ε = clip(N(0, 0.2²), ±0.5).

**Actor loss** (one joint Adam step every 2 critic updates; critic 1 frozen; the conditioning input is not
detached): L(θ_X, θ_O) = − mean Q₁(o, m(o; θ_X, θ_O)). With Q_m = ∂Q₁/∂m and I = 1[|a_X + k a_O| < 1]:

- ∂L/∂θ_O = − Q_m · I · k · ∂a_O/∂θ_O
- ∂L/∂θ_X = − Q_m · I · (1 + k ∂a_O/∂a_X) · ∂a_X/∂θ_X, with ∂a_O/∂a_X = ½ ∂π_O/∂c. This is the direct path plus
  the path through the oncology actor's response.

**Zero gradients.**

- **Clipping:** both gradients are exactly zero while the request is clipped at 0 or 100.
- **Saturation:** a saturated tanh attenuates the gradient of the affected actor.
- **Hold states:** holds act after the request. In a forced-hold state the true value of the request is flat, and the
  critic has to learn that flatness. The gradient there is diagnosed, not masked, as for the comparator.

**Exploration.** The oncology actor observes the toxicity actor's actual, noisy proposal:
a_X = clip(π_X + ε_X), then a_O = clip(π_O(o_O, (a_X + 1)/2) + ε_O), where ε ~ N(0, 0.15²) per actor. The request's
exploration standard deviation is therefore about √(7.5² + 3²) ≈ 8 mg/m², if the oncology actor does not
compensate. TD3's is 7.5 mg/m².

**Information.** Together, the two actors see the same 27 patient features as TD3, plus c, which is a function of
the toxicity features. TD3 therefore receives no less observable patient information.

**Tests:** `tests/test_v2rl_coordinated.py`.

### 5b. n-step critic targets (`agent.n_step`, added 2026-11-15; default 1 = original)

**Implementation.** `oncorl.v2rl.buffer.NStepReplay` combines consecutive transitions of one episode before they enter
the component replay. `make_replay` returns the original `ComponentReplay` for n = 1, so the n = 1 code path is
unchanged. For transition t, with m = min(n, transitions left in the episode):

| stored field | n-step value |
|---|---|
| tumour, cost | Σ_{k<m} (Π_{j<k} d_{t+j}) · component_{t+k} |
| discount | Π_{j<m} d_{t+j}, where d = γ^{Δt/21 d} handles variable elapsed time |
| done | done_{t+m−1}: true when the window reaches the terminal day-189 transition |
| o′ | o_{t+m} |

**Effect on the learners.** The learners' existing target y = (T − λC) + discount·(1 − done)·min Q′(o′, π′(o′)) is
then the n-step target, so neither learner changed. λ is applied to the summed components at sampling time. This is
exact, because the reward is linear in λ and every transition of an episode has one ANC configuration.

**Episode ends.**

- **Terminal:** a terminal episode end is flushed without bootstrapping.
- **Truncation:** a truncated end would bootstrap from the last observed state. The training loop never truncates:
  every episode runs to day 189.

**Off-policy bias.** No off-policy correction is applied, as in standard uncorrected n-step DDPG/TD3. The intermediate
n − 1 rewards therefore come from the behaviour policy at collection time.

**Diagnostics.** The raw 1-step transitions are kept in `last_buffer_raw.npz`, which is never sampled.

**Context for γ = 1.** Episodes have 8–24 transitions (mean ≈ 8.3) and γ = 1. About 64% of 3-step targets bootstrap,
against 88% of 1-step targets.

**Tests:** `tests/test_v2rl_nstep.py`, which checks the buffer and the learner's real target against hand-computed
trajectories.

### 5c. Bounded (clamp-free) coordinated MATD3 (`agent.type = matd3_seq_bounded`, added 2026-11-15; experimental)

A subclass of 5a, `SequentialBoundedMATD3Learner`, with checkpoint kind of the same name, `agent.combiner =
sequential_bounded` and run name `matd3_seqb-adj20_…`. Only the composition of the two actors' outputs changes. In
normalised units, with k = R/50:

- r_up = min(k, 1 − a_X) and r_down = min(k, 1 + a_X): the available headroom, capped at the ±R bound.
- m = a_X + a_O·r_up if a_O ≥ 0; otherwise m = a_X + a_O·r_down. The request is D_req = 50(m + 1).

Properties:

- **Bounded by construction:** m ∈ [−1, 1], with no clamp in the training path. `to_dose` keeps an execution-only
  guard; it never corrects by more than float32 rounding (2.4×10⁻⁶ mg).
- **Unchanged in the interior:** identical to the original map wherever 20 ≤ D_tox ≤ 80 mg/m².
- **No zero-gradient plateau:** continuous, piecewise linear and strictly increasing in both actors everywhere in the
  open box. Gradients still shrink toward the physical bounds and through tanh saturation; both are logged.
- **Holds unchanged:** the mandatory ANC hold, and requests below 5 mg/m² treated as holds, work exactly as before.

Additional per-update diagnostics: request ≥ 99 / ≤ 1 / < 5 mg shares, oncology-induced holds, exactly-zero
actor-gradient shares, min ∂m/∂a, pre-activation size and saturation, and Q-policy quantiles.

**Config:** `configs/v2rl/bounded_k10.yaml`, which differs from `coordinated_k10.yaml` only in name, output_dir,
agent.type and agent.combiner.

**Tests:** `tests/test_v2rl_bounded.py`. Motivation and status: `docs/v2_rl_engineering_audit.md` (F2) and
`docs/v2_rl_action_boundary_report.md`.

### 5d. Engineering gates (added 2026-11-15)

Run these before any new learner is trained:

- `scripts/v2rl_preflight.py` checks Gates 1–5: baseline integrity, numerical, temporal and biological/observation
  integrity, and integration. It writes `preflight_report.{json,md}` and exits non-zero on failure.
- `scripts/v2rl_canary.py` runs a pre-registered fixed-seed canary with immutable registration. It refuses to rerun,
  and any failed criterion halts the pipeline.
- `scripts/v2rl_audit_cohort.py` handles a pre-registered disjoint synthetic audit cohort (population cohort index 3),
  evaluated exactly once.

Tests: `tests/test_v2rl_preflight.py`, `tests/test_v2rl_canary.py`, `tests/test_v2rl_audit_cohort.py`,
`tests/test_v2rl_integrity.py`, `tests/test_v2rl_gradients.py`.

## 6. Training, selection and evaluation

- **Training.** Uniform over the 1000 training patients × 4 configurations, with fresh noise each episode at the
  run's training noise level. There are 100 warm-up episodes with uniform random proposals, then 2 updates per
  transition.
- **Checkpoint selection.** Validation patients 0–24 × 4 configurations, every 250 episodes. The rule is the best
  *feasible* (mean DSN ≤ κ) tumour control, otherwise the smallest violation.
- **Reporting.** Validation patients 100–199 × 4 configurations, disjoint from the selection patients, at every
  evaluation noise level, with identical noise seeds for all policies.
- **Baselines.** `no_treatment`, `fixed_55/75/100`, `label_reduction` and `nadir_guided`.
  - `two_draw_reduction` (named `label_reduction` in the pilot outputs) is a PROPOSED rule *inspired by* the label
    §2.7 neutrophil trigger: ≥ 2 measured weekly draws < 0.5 in a course stand in for "neutrophils <500 for more than
    1 week". It is not the label's exact rule, whose duration criterion cannot be observed with weekly counts.
  - Both rules use measured draws only.
- **Checkpoints and resume.** `best.pt`, `last.pt` and `last_buffer.npz`, plus `trainer_state.json` (all RNG
  states, λ, counters). A resumed run is bit-identical to an uninterrupted one (tested).
- **Logs:**
  - `episodes.csv`: per episode. Outcome, λ, mean proposal, ceiling, request and executed dose, override rate,
    disagreement, safety holds.
  - `updates.csv`: per-episode means of critic and actor losses, Q means, gradient norms, |∂Q/∂a| per actor,
    action saturation.
  - `selection.csv`.

## 7. Commands

```bash
# tests and lint
python -m pytest -q && ruff check scripts src tests
# seconds-long smoke run
python scripts/v2rl_train.py --config configs/v2rl/smoke.yaml --seed 0 --set agent.type=matd3
# pilot (8 runs in parallel, ~40 min on 8 cores), then evaluation
bash scripts/v2rl_pilot.sh
python scripts/v2rl_evaluate.py --config configs/v2rl/pilot.yaml \
    --runs results/v2rl/pilot/*/seed_* --out results/v2rl/pilot/eval --workers 8
# extra constant doses (frontier), summary figures, gradient probe
python scripts/v2rl_evaluate.py --config configs/v2rl/pilot.yaml --no-baselines --extra-fixed 60 65 70 \
    --out results/v2rl/pilot/eval_fixed_frontier --workers 8
python scripts/v2rl_pilot_figures.py --pilot results/v2rl/pilot
python scripts/v2rl_gradient_probe.py --runs results/v2rl/pilot/matd3-*/seed_* --out results/v2rl/pilot/eval
# ablations B/C/D (example)
python scripts/v2rl_train.py --config configs/v2rl/pilot.yaml --seed 0 --set agent.type=matd3 \
    --set agent.combiner=softmin_st
# full experiment (NOT run): configs/v2rl/full.yaml, 5 seeds, all noise levels, sweep reward.kappa_days
```

Changed existing test: `tests/test_pmx_observation_safety.py::test_no_rl_code_consumes_the_v2_simulator_yet` was a
milestone guard ("no RL wired to `oncorl.pmx` *yet*"). It is renamed and narrowed to its lasting intent: the
original Ahn RL stack must never import `oncorl.pmx`, and only `oncorl.v2rl` may. The v2 configs live in
`configs/v2rl/` so that the existing Ahn-config test (`configs/*.yaml`) stays unchanged.

## 8. Extrapolation and modelling caveats specific to RL

- **Doses below 55 mg/m².** These are outside the label and the calibration range of all source models. The
  Krishnan dose effect is linear by assumption (it was fitted at 100 mg/m²), and Ozawa PK is linear.
- **Resistance clock.** The resistance term decays with time since the *first* dose, whatever the dose size, so
  any small first dose starts it (RDS Proposition 2). Policies that stop early because of this term exploit a
  phenomenological model property.
- **Extreme tumour growth.** The k_GROW tail produces biologically implausible growth (RDS §3.1). The log-scale
  reward keeps policy differences well behaved. Absolute returns of a few patients are extreme.
- **Toxicity scope.** DSN is a haematological surrogate only: there is no fever, infection, G-CSF or
  non-haematological toxicity.
