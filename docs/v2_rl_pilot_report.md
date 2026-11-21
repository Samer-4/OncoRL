# OncoRL v2 RL pilot: TD3 vs MATD3 (bounded pilot, not a result)

> **Research only, small pilot.** The results come from 2 training seeds per main arm, 1 seed per ablation,
> 3000 training episodes each, one constraint level (κ = 10 d), and evaluation on 100 validation patients × 4 ANC
> models. They indicate *behaviour*; they do not establish superiority. Nothing here is clinically valid or a
> dosing recommendation. The test cohort was not used.
>
> **Naming note (added in the follow-up study).** `label_reduction` in the pilot outputs is the PROPOSED two-draw
> rule (≥ 2 measured draws < 0.5 in a course), now named `two_draw_reduction`. It is *inspired by* the label's
> "neutrophils <500 cells/mm³ for more than 1 week" trigger. It is not the label's exact rule.
>
> Design: `docs/v2_rl_architecture.md`. Data: `results/v2rl/pilot/` (logs, run directories, `eval*/`).

## 1. What was run

| Arm | Runs | Training noise |
|---|---|---|
| TD3 (union observation, one dose) | seeds 0, 1 | clean |
| TD3 | seeds 0, 1 | medium |
| MATD3, hard-min (A) | seeds 0, 1 | clean |
| MATD3, hard-min (A) | seeds 0, 1 | medium |
| MATD3 + gap regulariser (B) | seed 0 | clean |
| MATD3 + straight-through soft-min (C) | seed 0 | clean |
| MATD3 + both (D) | seed 0 | clean |

- **Common settings.** Lagrangian reward, κ = 10 d of expected severe neutropenia (research threshold), pooled
  multiplier, γ = 1, 3000 episodes (100 of them warm-up), 2 updates per transition, 256×256 networks.
- **Run time.** About 41 min per run with 8 runs in parallel on 8 CPU cores.
- **Checkpoint selection.** Validation patients 0–24 × 4 ANC models: the best feasible checkpoint, evaluated every
  250 episodes.
- **Evaluation.**
  - Patients: validation patients 100–199 × 4 ANC models = 400 episodes per policy and noise level.
  - Noise: clean and medium evaluation observations, with identical noise seeds for every policy.
  - Statistics: agents are averaged over their training seeds per episode; comparisons are paired on identical
    episodes, with patient-cluster bootstrap 95% CIs.
- **Baselines:**
  - no treatment;
  - constant doses of 55, 60, 65, 70, 75 and 100 mg/m², to trace the constant-dose frontier;
  - `label_reduction`;
  - `nadir_guided`.

## 2. Results (pooled over ANC models, clean evaluation observations unless stated)

Mean tumour control is −log(SLD189/SLD0), where higher means more shrinkage. DSN is the number of days with
ANC < 0.5 over days 0–189.

| Policy | Mean tumour control | Mean DSN (d) | > 7 d severe run | Mean cumulative dose |
|---|---|---|---|---|
| no_treatment | −0.439 | 0 | 0% | 0 |
| fixed_55 / 60 / 65 / 70 / 75 | 0.027 / 0.068 / 0.110 / 0.151 / 0.192 | 7.0 / 8.7 / 10.5 / 12.3 / 14.0 | 1–7% | 440–600 |
| fixed_100 | 0.394 | 22.9 | 15% | 799 |
| nadir_guided (proposed rule) | 0.309 | 12.7 | 13% | 673 |
| **TD3, clean training** (s0 / s1) | 0.167 / 0.224 | 9.8 / 9.2 | 9–13% | 538 / 558 |
| **TD3, medium training** (s0 / s1) | 0.229 / 0.201 | 9.2 / 7.4 | 11–12% | 555 / 502 |
| **MATD3 hard-min, clean training** (s0 / s1) | 0.109 / 0.132 | 7.2 / 8.6 | 7–12% | 447 / 527 |
| **MATD3 hard-min, medium training** (s0 / s1) | 0.096 / 0.194 | 9.0 / 9.3 | 8–11% | 532 / 526 |
| MATD3 B (gap) / C (soft-min) / D (both), s0 | 0.170 / 0.137 / 0.106 | 9.3 / 8.4 / 8.7 | 9–13% | 548 / 483 / 486 |

- **Constraint.** Every learned policy keeps mean DSN near or below κ = 10 d. The largest value is 10.3 d, for TD3
  clean seed 1 under medium observations.
- **Training dynamics.** λ ended at about 0.01–0.13 per severe-neutropenia week. There was no Q-value
  divergence: critic loss was about 0.07–0.11, and the Q mean tracked the target mean.

**Paired comparisons** (seed-averaged, clean; `eval/paired_all.csv`, `eval/paired_vs_constant_frontier.csv`):

| A vs B | Δ tumour control [95% CI] | Δ DSN days [95% CI] |
|---|---|---|
| TD3-clean vs fixed_65 (matched toxicity) | **+0.086 [0.057, 0.118]** | −0.94 [−2.22, 0.30] |
| TD3-medium vs fixed_65 | **+0.106 [0.068, 0.149]** | −2.21 [−3.81, −0.70] |
| MATD3-hm-clean vs fixed_65 | +0.011 [−0.006, 0.028] | −2.56 [−3.97, −1.31] |
| MATD3-hm-medium vs fixed_65 | +0.035 [0.018, 0.055] | −1.34 [−2.52, −0.31] |
| **MATD3-hm-clean vs TD3-clean** | **−0.075 [−0.103, −0.050]** | −1.62 [−2.37, −0.84] |
| **MATD3-hm-medium vs TD3-medium** | **−0.070 [−0.100, −0.045]** | +0.87 [0.14, 1.62] |
| MATD3-B vs MATD3-hm-clean | +0.049 [0.034, 0.067] | +1.41 [0.73, 2.16] |
| MATD3-C vs MATD3-hm-clean | +0.016 [0.000, 0.033] | +0.53 [−0.09, 1.13] |
| MATD3-D vs MATD3-hm-clean | −0.015 [−0.033, 0.003] | +0.77 [0.19, 1.36] |

**Noise robustness** (medium minus clean evaluation observations, paired, per run; `eval/noise_degradation.csv`):

| | Δ tumour control | Δ DSN |
|---|---|---|
| TD3 | −0.031 to −0.004 | +0.2 to +1.1 d |
| MATD3 hard-min | −0.017 to +0.009 | −0.4 to +0.7 d |
| Constant-dose baselines | ≈ 0, by construction | ≈ 0 |

Training on medium noise did not clearly change robustness for either architecture. With 2 seeds there is **no
evidence that MATD3 is more robust than TD3**.

## 3. Interpretation

1. **Both architectures learned non-trivial behaviour, and TD3 learned more.** Both sit above the constant-dose
   frontier at matched toxicity. TD3 does so clearly (+0.09 to +0.11 log-units versus `fixed_65`). Hard-min MATD3
   does so marginally (+0.01 to +0.04).
   - **Doses vary between episodes.** The SD of executed doses across episodes at visits 1–6 is 23–30 mg/m², so
     the policies are not a constant dose.
   - **Front-loading.** TD3 trained on medium noise front-loads its doses (mean 83 → 55 mg/m² from visit 0 to 7).
     That is the pattern the reward-design study predicted from the Krishnan resistance term (RDS Proposition 2).
     Part of the gain may therefore be exploitation of a phenomenological model property rather than clinically
     meaningful personalisation.
   - **Unknown driver.** The executed dose barely correlates with the measured visit ANC (|r| ≤ 0.15). What drives
     the per-patient variation still needs analysis.
2. **MATD3 did not outperform TD3 in this pilot.** At similar toxicity it achieved 0.05–0.095 log-units less
   tumour control. Its trade-off point is below TD3's, not a different point on the same curve: the
   constant-dose frontier slope is about 0.023 log-units per DSN day, and 1.6 DSN days do not account for a 0.075
   loss.
3. **Neither architecture beat the proposed `nadir_guided` rule on efficiency.** That rule (DSN 12.7, tumour
   control 0.31) lies above every agent's trade-off. It violates κ = 10, so it is not a feasible competitor at
   this κ. A κ-tuned heuristic, such as `nadir_guided` with a lower start dose, is the necessary next baseline
   before any RL claim.
4. **No collapse.** No agent collapsed to zero or to the maximum dose:
   - **TD3:** ≥ 95 mg/m² on 18–26% of visits, holds on 0.6–3.6%.
   - **MATD3 oncology proposal:** at maximum on 18–39% of visits, at zero on ≤ 1.5%.
   - **MATD3 ceiling:** at maximum on 5–32%, at zero on ≤ 3.5%.
   - **Unusual patterns.** MATD3 hard-min clean seed 0 alternated high and low doses in early visits (80, 40,
     76, 40 mg/m² mean) and made 1 requested hold per episode. Its selected checkpoint was from episode 249,
     early in training.
5. **Coordination.**
   - The ceiling binds on 50–66% of visits in the hard-min arms.
   - The mean disagreement between proposal and ceiling is 22–35 mg/m².
   - The gap regulariser (B) halved the disagreement (17–21 mg/m²) and gave the best MATD3 variant (+0.049 versus
     hard-min). That is a single seed and is confounded with seed variation.

## 4. Did the gradients behave correctly?

- **Learner mechanics: yes.**
  - Unit tests verify gradient flow to both actors, Polyak target updates, the delayed actor step and λ relabelling.
  - All network parameters, losses and gradients stayed finite in every run. The NaN/Inf checks never fired.
  - Grad-norm clipping (10) was never the binding constraint in late training: critic grad-norm ≈ 1.5–2.7.
- **Combiner gradients: as designed, and the tests caught a real bug.** The first straight-through soft-min also
  passed the hard-min gradient (binding share 2 instead of 1). The fixed version is verified: forward value =
  hard-min, gradient shares = σ(±gap/τ), positive and summing to 1.
- **Critic credit assignment: NOT as a correct critic would give** (`eval/gradient_probe.csv`).
  - **The ignored action still gets gradient.** Under the hard-min, the non-binding proposal has no effect on the
    executed dose, so its true ∂Q/∂a is zero. The trained centralised critics still give it **0.27–0.41** of
    |∂Q/∂a₁| on average, against **0.37–0.70** for the binding proposal.
  - **Spurious, not flat.** The problem in this pilot is not a flat gradient. It is a *spurious* gradient,
    learned through the raw-proposal critic inputs, which pushes the non-binding actor on noise.
  - **Soft-min barely helps here.** The straight-through soft-min changes this by < 0.05, because the typical gap
    (18–35 mg/m²) is much larger than τ = 5 mg/m². At those gaps the soft weights are ≈ hard.
  - **Gap regulariser.** It roughly halved the gap (18 mg/m²), but the non-binding gradients remained
    (0.27–0.41).
  - **Conclusion.** Centralised critics conditioned on raw proposals do not, by themselves, learn the invariance of
    the hard-min.

## 5. Limitations

- **Small sample.** 2 seeds (1 for ablations), 3000 episodes and one κ value. Seed variation is large: TD3 clean
  seeds differ by 0.057 in tumour control, MATD3 medium seeds by 0.098. None of the architecture differences
  should be considered established.
- **Checkpoint selection.** It uses 25 patients × 4 models. One selected checkpoint is from episode 249.
- **Heavy-tailed outcomes.** The heavy tumour-growth tail makes absolute means noisy (e.g. no treatment −0.44,
  CI ±0.13). Only paired differences are reliable.
- **Simulator limitations inherited by every result:**
  - resistance term (front-loading incentive);
  - linear dose effect extrapolated below 55 mg/m²;
  - DSN is a haematological surrogate only;
  - Ozawa PK drives all four ANC models;
  - no covariates.
- **Unvalidated proposed settings.** The noise levels other than the published scan residual, the 2-draw
  operationalisation of the label rule, the 5 mg/m² minimum dose and the interim lab days are proposed and
  unvalidated.

## 6. Recommended next experiments (not run)

1. **κ-tuned non-RL baselines.** Run `nadir_guided` and `label_reduction` variants with lower start doses, and a
   simple ANC-titration rule tuned on the selection patients. Then ask whether *any* RL arm beats the best
   feasible heuristic at each κ.
2. **Seeds and κ sweep.** At least 5 seeds per arm and the κ sweep {5, 10, 15, 20}. Report each arm's frontier
   with seed-level CIs.
3. **Resistance sensitivity.** Rerun TD3 with λ_resistance fixed and with resistance removed, to measure how much
   of the RL gain comes from front-loading against the resistance term.
4. **Critic design for the min combiner.** Ablate the raw-proposal inputs: give the critic m only, or use
   (m, binding indicator). Re-probe the non-binding gradient. Use τ comparable to the observed gaps (e.g.
   20–30 mg/m²) if soft-min is to have any effect.
5. **Robust multipliers and noise.** Per-configuration robust multipliers. Evaluation on low and high noise, and
   training on high noise.
