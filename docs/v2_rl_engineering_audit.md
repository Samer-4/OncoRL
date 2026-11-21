# OncoRL v2 learning pipeline: engineering and mathematical audit (2026-11-15)

**Simulation only.** Synthetic patients drawn from published population models. This is not a clinically validated
population, and nothing here is a claim about real-world dosing safety or efficacy. The κ = 10 days-of-severe-
neutropenia (DSN) threshold and the ±20 mg/m² adjustment bound are research design choices.

**Scope.** This audit covers the learners (TD3, hard-min MATD3, coordinated sequential MATD3), the replay and n-step
buffers, the training loop and dual update, the environment interface, checkpoint selection, evaluation and the
statistics used in the κ = 10 reports. Every finding below comes with evidence that can be re-run. Nothing here
changes simulator biology, the reward or the toxicity objective. No historical result file changed: 779 files,
0.99 GB, verified against a SHA-256 manifest frozen before any change
(`results/v2rl/bounded_k10/verification/baseline_manifest.json`).

## Plain-English summary

The plumbing is sound. On every training episode of the original runs, rewards add up to the logged outcomes.
Stored actions reproduce the doses that were given, holds behave as specified, and gradients are computed
correctly. The original runs reproduce value by value. The problems are in what the learners learn, and in parts of
how earlier results were summarised:

1. **The critics cannot tell which way the dose should move** (critical, scientific). At the policies' own 2nd
   dose, the true training objective improves with a higher dose in about 82% of states. The critics pick the better
   direction only 48–51% of the time, which is chance, for TD3 and for coordinated MATD3. The actors climb the
   critics' gradient, so their dose updates carry almost no reliable directional signal. This explains why
   architecture changes (history features, coordination, n-step targets) have not moved results.
2. **The coordinated MATD3 composition switches its own gradient off** (high, fixed). Clipping the composed request
   at 0 or 100 mg/m² zeroes both actors' gradients. In the original n = 1 runs this hit 30–66% of training-batch
   states at some point in every seed, and it drove the n = 3 collapses. A clamp-free composition removes it (see
   `docs/v2_rl_action_boundary_report.md`).
3. **Two earlier reports overstated some numbers** (high and medium; errata below). The n-step report extrapolated
   the rule frontier beyond its support, overstating coordinated-n = 3 deficits about fourfold. The five-seed
   hierarchical bootstrap is 20–25% narrower than a seed-level t interval, so one "excludes zero" claim in the
   coordinated report does not survive a second interval.

## Findings ranked by severity

Severity: **critical**, a training signal or reported conclusion is invalid; **high**, materially affects learning
or a reported quantitative claim; **medium**, affects precision or interpretation by a measurable but bounded
amount; **low**, hygiene or negligible measured effect.

| id | severity | finding | status |
|---|---|---|---|
| F1 | critical | Critics rank dose changes at chance at the policies' operating points; true objective favours higher dose in ~82% of states | open: needs a critic-learning decision (not authorised) |
| F2 | high | Clamp in the coordinated composition creates exact zero-gradient plateaus (both actors) at 0 and 100 mg/m² | fixed in new learner `matd3_seq_bounded`; preflight passed; five-seed test blocked (see boundary report) |
| F3 | high | n-step report extrapolated the κ10–κ15 frontier line beyond its support | erratum E1 |
| F4 | medium | Five-seed hierarchical bootstrap ~20–25% narrower than seed-level Welch t | erratum E2; both intervals now required |
| F5 | medium | Toxicity constraint enforced on the exploring policy; deployed deterministic DSN ranges 7.7–11.1 | documented |
| F6 | medium | Checkpoint selection on 25 patients adds variance without measurable benefit | documented |
| F7 | medium | Repeated decisions on the same validation patients (100–199) across studies | mitigated: disjoint audit cohort pre-registered, not yet used |
| F8 | medium | Critic targets estimate a smoothed, pessimistic value, not the deployed policy's value | measured, by design |
| F9 | low | λ re-weights replayed rewards with the current multiplier (moving target) | documented |
| F10 | low | Matched-toxicity `adj` is non-linear in (TC, DSN): seed-level t centre can differ from arm-level point | documented in the frozen stats module |
| F11 | low | Forced-hold states: the critic sees a request that cannot affect the outcome | measured, negligible |
| F12 | low | Heavy-tailed hand-scaled features, no normalisation | documented |
| F13 | low | float32 tanh saturates to an exact zero gradient for pre-activation ≳ 9.1 | monitored |
| F14 | low | Straight-through soft-min MATD3 trains on a declared surrogate gradient | by design, documented |
| F15 | low | Analysis scripts matched learner classes by exact name (subclass would be mis-handled) | fixed, behaviour-preserving |
| F16 | low | Canary evaluator mis-parsed `sel_feasible` (always "infeasible") | fixed; canary halted per protocol (boundary report) |

## F1 (critical): critic action-ranking at the operating point

**Method** (`scripts/v2rl_audit.py deviations`; `results/v2rl/bounded_k10/audit/deviations/`). This covers every
seed of TD3 n = 1 (A1) and coordinated MATD3 n = 1 (C1), best.pt, on validation patients 100–199 × 4 ANC models,
clean observations. At the policy's 2nd administered dose, the episode is re-run with that one dose changed by
−20, −10, +10, +20 or +40 mg/m², or set to 100 mg/m², all bounded to [5, 100]. The policy acts as usual afterwards,
with identical noise seeds. The realised change in the **exact** training objective
G = Σ tumour log-kill − λ_ckpt · DSN / 7 (γ = 1) is compared with the critic's predicted change ΔQ1 at the same
state. With clean observations the simulator is deterministic, so each realised ΔG is exact for that patient, not
an estimate.

| | TD3 (A1) | coordinated MATD3 (C1) |
|---|---|---|
| states where +10 mg is truly better than −10 mg | 82.4% | 81.6% |
| critic says +10 mg is better than −10 mg | 48.7% | 49.8% |
| **critic picks the better direction** (±10 mg / ±20 mg) | **48.3% / 50.5%** | **48.5% / 49.2%** |
| same, per seed (±10 mg) | 40–53% | 40–54% |
| Spearman(ΔQ1, ΔG) across states, within each deviation | −0.14 to +0.04 | −0.15 to +0.02 |
| critic \|ΔQ1\| ÷ realised \|ΔG\| | 7.0–9.1× | 5.5–7.3× |
| mean realised ΔG for +10 / +20 / +40 mg | +0.012 / +0.020 / +0.031 | +0.013 / +0.023 / +0.033 |
| mean critic ΔQ1 for +10 / +20 / +40 mg | −0.052 / −0.133 / −0.248 | −0.034 / −0.088 / −0.177 |

States per deviation: 1,761–1,997 per arm.

- The critics predict that every deviation from the policy's action is worse. They are peaked at the action the
  actor already takes, as actor–critic training makes them. Realised returns instead rise with dose in 82% of
  states.
- The error does **not** come from extrapolation into unvisited actions. Direction accuracy is no better in the
  quartile of states whose changed dose is best covered by training replay (A1 0.51 / 0.45 / 0.44 / 0.47 from
  lowest to highest coverage; C1 0.50 / 0.51 / 0.42 / 0.47). Twin-critic disagreement tracks the size of the error
  (top quartile mean absolute error 0.39 vs 0.20 in A1) but not its sign.
- Consequence: the actor update follows the critic's local slope, which is at chance here, so the deployed policies
  stay below the dose their own objective prefers. This matches the earlier diagnostics (critics undervalue higher
  doses) and explains why neither coordination, history features nor 3-step targets changed outcomes.
- Limits: one decision point (the 2nd administered dose), finite steps of 10–40 mg, the best.pt checkpoint, clean
  observations.
- Status: open. Fixing it means changing how the critic learns, which is outside the authorised scope.

## F2 (high): zero-gradient plateaus in the coordinated composition

The original composition is D_req = clip(D_tox + 20·a_O, 0, 100). Wherever the clip is active, ∂D_req/∂a_O =
∂D_req/∂a_X = 0, so neither actor receives a gradient (proved analytically, and tested in
`tests/test_v2rl_coordinated.py::test_no_actor_gradient_when_every_request_is_clipped`).

| original coordinated n = 1 (C1), per seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| max over 100-episode blocks: share of batch states with exactly zero actor gradient | 0.35 | **0.66** | 0.495 | 0.44 | 0.30 |
| mean over the last 500 episodes: share clipped at 100 mg/m² | 0.14 | 0.27 | 0.17 | 0.24 | 0.22 |

- In seed 0's first 1,000 episodes, 21% of batch states on average had zero gradient: 10.1% clipped at the ceiling
  and 10.8% at the floor.
- At n = 3 the same mechanism became absorbing in 2 of 5 seeds: 100% of requests clipped, zero gradient, λ driven
  to the cap (`docs/v2_rl_nstep_report.md`).
- Fixed by the headroom-scaled composition (`SequentialBoundedMATD3Learner`). Over 50,000 actions, including the
  exact corners of the action box, every request stays in [0, 100] without the clip acting. The request is
  strictly increasing in both actors everywhere in the open box. In the canary (seed 0, 1,000 episodes), the
  zero-gradient share was 0.06% (oncology) and 0.15% (toxicity) of batch states, against 21% for the same seed under
  the original composition. Details and the halted five-seed test are in `docs/v2_rl_action_boundary_report.md`.

## F3 (high) and erratum E1: frontier extrapolation in the n-step report

The matched-toxicity metric compares an arm with the tuned ANC-titration rules at the same DSN. The κ = 10 reports
used the straight line through the κ = 10 and κ = 15 rules (DSN 6.9–11.1 on validation patients 100–199). Coordinated
MATD3 n = 3 sits at DSN 14.0–15.2, beyond that line's support, where the κ = 15 → κ = 20 rules bend the frontier.
`scripts/v2rl_audit.py frontier` (`results/v2rl/bounded_k10/audit/frontier/frontier_support.csv`) recomputes every
reported value with the full piecewise-linear frontier (κ = 5, 10, 15, 20), which covers DSN 4–20:

| coordinated MATD3 n = 3 (validation 100–199) | DSN | reported (κ10–κ15 line) | polyline (in support) |
|---|---|---|---|
| clean, best.pt (primary) | 14.49 | −0.111 | **−0.026** |
| clean, last.pt | 14.36 | −0.118 | −0.036 |
| medium, best.pt | 15.23 | −0.117 | −0.038 |
| medium, last.pt | 15.03 | −0.121 | −0.047 |
| validation 25–99, clean / medium | 14.02 / 14.61 | −0.141 / −0.111 | −0.031 / −0.039 |

Corrected primary contrasts, recomputed with `scripts/v2rl_bounded_stats.py`: polyline frontier, 2,000-replicate
hierarchical bootstrap, seed-level t.

| contrast (clean, best.pt) | reported | corrected | bootstrap 95% | seed-level t 95% | verdict |
|---|---|---|---|---|---|
| E_MAT = C3 − C1 | −0.096 [−0.265, +0.058] | **−0.010** | [−0.041, +0.059] | [−0.042, +0.085] | no detectable difference (unchanged) |
| C3 − titrate-κ10 rule | −0.111 [−0.255, +0.016] | **−0.026** | [−0.044, +0.016] | [−0.006, +0.017]† | no detectable difference (unchanged) |
| INT = E_MAT − E_TD3 (point) | −0.079 | **+0.006** | | | |
| E_TD3 = A3 − A1 | (in support) | −0.017 | [−0.047, +0.010] | [−0.056, +0.023] | no detectable difference |
| A3 − rule | −0.059 [−0.103, −0.022] | −0.059 | [−0.101, −0.021] | [−0.107, −0.011] | lower than the rule (both intervals) |

† Centred on the mean of per-seed adj (+0.006), not on the arm-level point (see F10).

The qualitative conclusions stand: no critic-accuracy gain from n = 3, no detectable n = 3 benefit, and 2 of 5
coordinated seeds collapsed. The size of the coordinated-n = 3 deficit at matched toxicity was overstated about
fourfold. In the history study, only four ablation rows lay outside the κ10–κ15 support. Its main comparisons, and
the coordinated report's, were within support; the largest change is TD3-history "no-tox": −0.193 → −0.128.

## F4 (medium) and erratum E2: bootstrap intervals vs seed-level intervals

With five seeds, the hierarchical percentile bootstrap (patients and seeds resampled) is about 20–25% narrower than a
seed-level Welch t interval. Percentile bootstraps are known to under-cover with very few clusters.

| contrast (coordinated report, clean, best.pt) | bootstrap (reported) | seed-level Welch t |
|---|---|---|
| P1 C − B, matched-toxicity TC | +0.055 [+0.007, +0.101] | [−0.003, +0.113] |
| P1 C − B, raw TC | +0.060 [+0.023, +0.101] | [+0.016, +0.104] |
| P2 C − A, matched-toxicity TC | +0.027 [−0.024, +0.076] | [−0.035, +0.088] |

Erratum E2: under a both-intervals rule, the coordinated report's raw-TC advantage of C over B (hard-min MATD3)
stands. Its matched-toxicity advantage is "positive in every setting, but not excluded from zero by the seed-level
interval". From now on a difference is called only if **both** intervals exclude zero (`scripts/v2rl_bounded_stats.py`).

## F5 (medium): the constraint acts on the exploring policy

The dual update uses the DSN of training episodes, which run with exploration noise (σ = 0.15). Over the last 500
training episodes that DSN sits at κ (A1 9.4–10.8, C1 9.6–10.2 per seed). The deterministic policies that are
evaluated land elsewhere: 7.7–10.7 days at best.pt and 8.1–11.1 days at last.pt on validation 100–199. The deployed
policy's toxicity therefore depends on how exploration noise shifts DSN, and varies by ±2 days across seeds. This is
a design property, not a bug, and part of why matched-toxicity comparisons are needed at all.

## F6 (medium): checkpoint selection on 25 patients

best.pt is the checkpoint with the best mean tumour control among feasible selection evaluations (validation patients
0–24 × 4 ANC models; ties keep the first). On validation 100–199, best.pt is not reliably better than simply taking
last.pt:

| best − last, matched-toxicity TC, per seed | mean |
|---|---|
| A1: −0.039, −0.008, −0.042, +0.051, −0.021 | −0.012 |
| C1: +0.022, +0.022, −0.049, −0.007, +0.078 | +0.013 |

DSN differences between the two checkpoints reach ±3.5 days. Selection adds variance, mostly in toxicity, without a
measurable gain. Primary reporting keeps best.pt as pre-specified, with last.pt as a sensitivity analysis.

## F7 (medium): repeated use of the same validation patients

Validation patients 100–199 have informed decisions in the history, coordinated, n-step and boundary studies, which
risks adaptive overfitting of conclusions, though no tuning used them. Mitigation: a disjoint synthetic **audit
cohort** was pre-registered before any bounded model existed (`results/v2rl/bounded_k10/audit_cohort/preregistration.json`):
- 200 patients, built with the population module's own generator: master seed 20261112, cohort index 3, which is
  unused (train 0, validation 1, test 2).
- Disjoint from train and validation: 0 shared seed streams, 0 shared IDs, nearest patient-deviate distance > 1.17.
- The held-out test cohort is never built.
- Policies, rules, metrics, contrasts, the statistics module (by SHA-256) and the decision rule are all frozen.
- It is evaluated exactly once; the script refuses a second evaluation. It has **not** been evaluated yet.

## F8 (medium): what the critic estimates

The TD3 target is r + min(Q′₁, Q′₂)(o′, π′(o′) + clip(N(0, 0.2²), ±0.5)): the value of a noise-smoothed continuation
under a pessimistic twin minimum, not the deterministic policy's value. Re-running every validation episode with that
smoothing noise added to each decision (`scripts/v2rl_audit.py smoothing`) measures the gap in the exact objective:

| | deterministic G | smoothed-continuation G | gap (patient bootstrap 95%) |
|---|---|---|---|
| A1 | 0.137 | 0.119 | −0.018 [−0.024, −0.012] |
| C1 | 0.146 | 0.131 | −0.015 [−0.021, −0.010] |

This is a small level bias, an order of magnitude below the critics' action-ranking errors in F1. It does not
explain them.

## F9–F16 (low)

- **F9** The Lagrangian reward r = tumour − λ·cost is formed at sampling time with the *current* λ, for old and new
  transitions alike. The critic therefore tracks a moving objective. λ stays small in healthy runs (final 0.02–0.07),
  so the effect is bounded.
- **F10** adj = TC − F(DSN) with a piecewise-linear F. The seed-level t interval is built on per-seed adj, whose mean
  differs from the arm-level adj when seeds straddle a frontier vertex, for example collapsed seeds at DSN 24. Both
  centres are reported, and requiring both intervals makes the rule conservative. The statistics module is frozen by
  hash in the audit-cohort pre-registration, so this is documented rather than changed.
- **F11** At a forced (ANC < 1.5) hold the request cannot affect the outcome, yet the critic is still asked to value
  it. The measured spurious gradient is about 0.1 per 10 mg in 2–3 states per seed: negligible.
- **F12** Observations are hand-scaled with no learned normalisation, which also means no leakage. Some log features
  are heavy-tailed in training replay: onc_log_T_rel up to 13.2 under resistant regrowth; tox_log_anc_rel down to
  −12.1, Ozawa model only. This could affect critic conditioning; it is not a bug.
- **F13** In float32, tanh(u) rounds to ±1 for |u| ≳ 9.1, so its gradient is exactly 0
  (`tests/test_v2rl_gradients.py`). Pre-activations are now logged. In the canary, 5.6% (oncology) and 0.16%
  (toxicity) of batch states had |u| > 5 over the last 200 episodes.
- **F14** The straight-through soft-min MATD3 variant trains on a surrogate gradient (finite difference −0.0034 vs
  surrogate −0.0013 in the test). This is by design and is declared in the gradient test's SURROGATE set.
- **F15** `scripts/v2rl_coordinated.py` selected code paths by exact class name. For the bounded subclass,
  `critic_values` would have raised, and the probe's replay-coverage dose would have been computed as
  min(a_O, a_X), which is meaningless for it. Both now use `hasattr(lr, "executed")`. On 512 states, outputs for TD3,
  hard-min MATD3 and coordinated MATD3 are identical before and after the edit.
- **F16** The canary evaluator parsed `sel_feasible` (stored as 1.0/0.0) as the string "true", so C6 could never
  pass. It is fixed, with a regression test. The canary as run is recorded as failed, and the pipeline was halted
  (boundary report).

## Verified correct (no defect found)

| area | evidence |
|---|---|
| actor gradients | the real `_actor_step` gradient equals autograd for every learner, and central finite differences in float64 along random directions for every non-surrogate learner (`tests/test_v2rl_gradients.py`, `tests/test_v2rl_bounded.py`) |
| update isolation | critic losses never reach actor parameters; the actor step never changes the critics; targets move exactly by the Polyak average; target actions depend only on target networks |
| reward and time accounting on real training data | on every one of the 3,000 training episodes of the original TD3 (24,623 transitions) and coordinated (25,519) seed-0 runs: Σ rewards = logged tumour control and DSN; discount = γ^(Δt/21) with γ = 1; terminal flags and 21-day / 7-day intervals follow the dose/hold rule; next_obs[i] = obs[i+1]; the stored action reproduces the administered dose (max error 3×10⁻⁶ mg); forced and requested hold counts equal the logs (`scripts/v2rl_preflight.py replay_integrity`; corruption is detected, `tests/test_v2rl_preflight.py`) |
| holds | mandatory ANC < 1.5 holds fire for every ANC model, at the maximum request any learner can make |
| biology and observations | simulator golden record unchanged (3 patients × 4 ANC models × 3 schedules); interim labs at +7/+14 days, scans on days 0/63/126/189; no hidden-state reads; no dependence on future actions; actor inputs equal the declared partitions; no analysis-only labels in agent code |
| cohorts | the RL pipeline cannot build the test cohort |
| reproducibility | the original TD3 and coordinated training runs reproduce value by value from their saved configs (130 episodes, including the first updates); saved evaluations of both and of the titration rule reproduce to CSV rounding (4.6×10⁻⁶ relative, 400 episodes each) |

## Re-running this audit

```bash
.venv/bin/python scripts/v2rl_preflight.py --config configs/v2rl/bounded_k10.yaml   # Gates 1-5 (~9 min)
.venv/bin/python scripts/v2rl_audit.py deviations --runs A1=results/v2rl/pilot/td3_clean_k10/seed_0 ... \
    --out results/v2rl/bounded_k10/audit/deviations                                 # F1 (~22 min, 8 workers)
.venv/bin/python scripts/v2rl_audit.py smoothing  --runs ... --out results/v2rl/bounded_k10/audit/smoothing   # F8
.venv/bin/python scripts/v2rl_audit.py frontier --eval results/v2rl/nstep_k10/eval results/v2rl/history_k10/eval \
    results/v2rl/coordinated_k10/eval --out results/v2rl/bounded_k10/audit/frontier # F3
.venv/bin/python -m pytest tests/test_v2rl_*.py                                     # full v2rl regression suite
```

Run lists are in `results/v2rl/bounded_k10/audit/`. The original n = 1 runs were never modified.
