# Proposed RL environment specification: `DocetaxelDosing-v0` (NOT IMPLEMENTED)

> **Status: proposal for review.** Nothing in this document is implemented. No agent, reward or training code
> exists. The existing simulator (`oncorl.pmx`, commit `7ef2bc3`) and the AhnChemoEnv benchmark are not changed by
> this proposal. The environment would be a new wrapper module, and the simulator would be used through its
> public API only. Research only: the synthetic patients and the combined model are **not clinically validated**.
> The reasoning behind every choice is in `docs/reward_design_study.md` (abbreviated *RDS* below), and its numbers
> are in `results/pmx_v2/reward_study/`.

Labels: **[PUBLISHED]** a published definition or rule; **[DERIVED]** follows mathematically from the published
models; **[PROPOSED]** a design choice made here; **[OPEN]** must be decided by the project team or needs evidence.

## 1. Decision process

A finite-horizon, partially observable, constrained semi-Markov decision process (RDS §1).

| Element | Specification | Status |
|---|---|---|
| Episode | one synthetic patient θ ~ cohort, one ANC configuration | [PROPOSED] |
| Decision epochs | clinic visits t₀ = 0 < t₁ < …; t_{k+1} − t_k = 21 d after a dose, 7 d after a hold | label q3w [PUBLISHED]; 7-d re-check [PROPOSED] |
| Treatment horizon | H = 168 d (8 × 21 d). No decision at or after H | [PROPOSED], as in `CycleConfig` |
| Evaluation follow-up | F = 21 d without treatment after H, ending at the day-189 (week-27) scan. It is simulated inside the last transition, so no decision is made during it | [PROPOSED] (RDS §3.6) |
| Action space | `Discrete(4)`: {100, 75, 55 mg/m², hold} | levels [PUBLISHED] |
| Admissible actions | `action_mask` in `info`: when ANC(t_k) < 1.5 ×10⁹/L, only *hold* is admissible | rule [PUBLISHED]; masking instead of silent override [PROPOSED] |
| Dynamics | `oncorl.pmx` (Ozawa PK → Friberg-type ANC; Krishnan TGI), deterministic given θ, apart from scan noise | existing |
| Discount | γ = 1 (finite horizon, ≤ 25 decisions). If a discount is needed for learning, use γ^{Δt/21 d} per transition, never a per-visit γ | [PROPOSED] (RDS §3.5) |

**Masking replaces silent override.** The existing `TreatmentCycleInterface` replaces a dose request at ANC < 1.5
with a hold. In an RL environment, a silent override makes the requested action have no effect, which adds
credit-assignment noise. The proposed environment exposes the mask. A masked action that is still requested is
executed as a hold, and `info["mask_violation"] = True` is reported.

## 2. Observation

`Box(shape=(22 + 6,))`, always finite:

1. `encode_observation(signals)`: the 11 candidate signals with NaN replaced by 0, followed by the 11
   availability flags. This is the existing function. I and N are always unavailable; B is a flagged substitute.
2. Six history features [PROPOSED], computed only from past observable signals:
   - nadir of ANC since the last dose (×10⁹/L);
   - days with ANC < 0.5 since the last dose;
   - longest run with ANC < 0.5 since the last dose (d);
   - number of doses given;
   - the last administered dose divided by 100;
   - days since the start of the episode divided by H.

   These make the observation a sufficient summary of what the label-style rules use, so that heuristic and RL
   policies see the same information.

Not observable, and never in the observation: θ (all patient parameters), true SLD between scans, Prol, PK
compartments, the K-PD amount, and the ANC configuration name.

**Privileged-information caveat [OPEN].** The ANC signal is noise-free and available every 6 h. That is more
information than clinical practice provides. A variant with weekly, noisy ANC belongs in a later robustness study
(RDS §9).

## 3. Reward, cost and terminal outcome (recommended formulation R3, RDS §8)

Let y(t) = log(SLD_true(t) / SLD_true(0)) be the log-ratio of the true sum of lesion diameters, and let
C[a, b] = ∫ₐᵇ 1{ANC(s) < 0.5} ds be the number of days with severe neutropenia.

Per transition k (visit t_k to t_{k+1}; the last transition also covers the follow-up):

```
reward_k = −( y(t_{k+1}) − y(t_k) )                         # dimensionless; potential-based, telescopes
cost_k   =   C[t_k, t_{k+1}] / 7 d                          # severe-neutropenia weeks
```

| Quantity | Episode sum | Status |
|---|---|---|
| Σ reward_k | −y(H + F): the terminal tumour log-ratio, exactly | [DERIVED] (telescoping) |
| Σ cost_k | total days with ANC < 0.5 from 0 to H + F, divided by 7 | 0.5 threshold = CTCAE grade 4 [PUBLISHED]; DSN as cost [PROPOSED] |

The learning problem is

```
maximise_π  E_θ,c,π[ −y(H+F) ]   subject to   E_θ,π[ Σ_k cost_k | c ] ≤ κ / 7 d   for every ANC configuration c
```

It is solved with a Lagrangian with one multiplier per configuration,
L(π, μ) = E[Σ reward_k − μ_c·(Σ cost_k − κ/7 d)], μ_c ≥ 0, using dual ascent. The constraint is robust over
configurations because the policy cannot observe which ANC model generated the episode (RDS §8.2).

- **No fixed toxicity weight and no dose penalty.** μ is learned, and κ is the only toxicity parameter.
- **κ is swept, not fixed [OPEN].** Report the frontier of E[−y] against E[C] over κ, together with the
  reference schedules (RDS §8.3). The value judgement of an acceptable κ cannot be derived from the simulator.
- **Required secondary constraint report:** P(longest run of ANC < 0.5 > 7 d), the label's dose-reduction trigger
  [PUBLISHED], for every evaluated policy.

`info` per step: `reward_components` (tumour Δy), `cost`, `dose_given`, `action_mask`, `mask_violation`,
`anc_visit`, `days_below_0.5`, `days_below_1.0`, `scan_taken`, and the observed and true SLD at scans.

**The reward uses the true SLD.** This is privileged training information, as in asymmetric actor–critic methods.
Scan-only rewards are sparse: about 2 non-zero events per 168 days (RDS §3.3). The *policy* never receives the
true SLD.

## 4. Termination

- `terminated = False` always. There is no death or terminal clinical event in the model.
- `truncated = True` when the time reaches H, after the follow-up has been simulated and folded into the last
  transition.
- Bootstrapping: none at the end (the follow-up already accounts for post-horizon effects).

## 5. Data protocol

| Cohort | Use | Status |
|---|---|---|
| train (n = 1000) | training, and estimation of the constraint during training | existing cohorts |
| validation (n = 200) | model and hyper-parameter selection, choice of κ points, early stopping | existing |
| test (n = 200) | one final evaluation per frozen policy; never used for any selection | existing |

- **ANC configuration [PROPOSED].** Sample the configuration uniformly per episode from the four published sets
  during training (a model-uncertainty ensemble). Report every metric per configuration. A policy that satisfies
  the constraint under one configuration only is reported as such.
- Seeds: patient draws are fixed by `pop.DEFAULT_MASTER_SEED`. Learning seeds ≥ 5 per method, with bootstrap CIs
  over patients (project reporting standard).

## 6. Mandatory baselines for any RL result

These are evaluated in RDS §4: `no_treatment`, `fixed_100`, `fixed_75`, `fixed_55`, `label_reduction`,
`nadir_guided`, `nadir_titrate` and `fixed_100_x4`. A per-patient constant-dose **oracle** (latent θ, not
implementable) bounds the headroom.

## 7. Explicitly out of scope until reviewed

- TD3, MATD3 or any agent; any training run.
- The two-agent product action rule. The RDS §7 analysis recommends against it. If a multi-agent design is still
  required, RDS §7.5 lists the formulations that avoid the identified degeneracies.
- Rewards on ANC *level* (exploitable rebound, RDS §3.6), dose penalties without an evidence-based coefficient,
  and binary RECIST-like rewards.
