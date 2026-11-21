# OncoRL v2: TD3 vs MATD3 at κ = 10, five seeds (research only)

> **Later re-analysis notice (added 2026-11-20; the report body below is unchanged).** This report called differences
> with a hierarchical bootstrap only. The engineering audit later found that interval about 20–25% narrower than a
> seed-level t interval, and adopted a stricter rule: a difference is called only if both intervals exclude zero
> (erratum E2). Under that rule, original TD3 versus the tuned titration rule at matched toxicity is −0.042, bootstrap
> [−0.086, −0.009], seed-level t [−0.089, +0.004]: **not called** on clean observations, and called lower with medium
> noise (−0.074) (`docs/v2_rl_structured_critic.md` §6.1 and §6.3). The MATD3 − TD3 contrasts below were not recomputed
> with seed-level intervals. Details: [`docs/research/errata.md`](research/errata.md), entries E2 and R1.

> **Simulation only.** Synthetic patients drawn from published population models (not a clinically validated
> population). The combined model is not clinically validated. The 0–100 mg/m² range is an exploratory simulated
> dose range, not a dosing recommendation. Nothing here makes a claim about real-world dosing safety or efficacy.

## Question

Can two specialised continuous-action agents give a better tumour-control/toxicity tradeoff than a single TD3 agent?
The agents are an oncology actor that proposes a dose and a toxicity actor that sets a ceiling; the executed request
is min(proposal, ceiling), and the mandatory ANC < 1.5 hold always applies. Rule-based baselines tuned on training
data are included as references. No prior expectation that MATD3 should win was assumed.

**Answer at κ = 10 (this study): no.** Every MATD3 variant reached lower tumour control than TD3 (by 0.05–0.07 in
−log(SLD189/SLD0); 95% CIs exclude 0 on clean observations). At matched DSN, all MATD3 variants were also further
below the tuned ANC-titration frontier than TD3 was. The executed-dose critic removed the spurious gradient exactly as
intended, but this did not change performance. A simple tuned ANC-guided titration rule beat **every** learned agent,
including TD3, at matched toxicity.

## Design

| item | setting |
|---|---|
| objective | maximise E[−log(SLD189/SLD0)] s.t. E[DSN] ≤ κ = 10 days (Lagrangian), pooled over the 4 ANC models |
| training | 3000 episodes per run; training cohort; clean observations; 5 seeds per arm (0–4) |
| checkpoint selection | validation patients 0–24 × 4 ANC models |
| reporting | validation patients 100–199 × 4 ANC models = 400 paired episodes per policy per noise level; identical patients and noise seeds for every policy |
| test cohort | never built |
| evaluation noise | clean, and medium (scan log-SD 0.205, ANC 0.20, lab missing 10%, scan missing 5%) |
| uncertainty | hierarchical bootstrap (1000 replicates): patients (all ANC rows of a patient together) × seeds; for learned-vs-learned contrasts, both arms' seeds are resampled independently |

**Arms** (all MATD3 use the hard-min combiner at execution):

| arm | critic input | actor loss |
|---|---|---|
| TD3 | (o, a) | Q |
| MATD3 hard-min | (o, a_O, a_X, min) | Q through hard-min |
| MATD3 + gap | (o, a_O, a_X, min) | Q + gap penalty |
| MATD3 exec-critic | (o, min(a_O, a_X)) | Q through hard-min |
| MATD3 exec + gap | (o, min(a_O, a_X)) | Q + gap penalty |

Pilot seeds were reused: TD3 0–1, hard-min 0–1 and gap 0. The current code reproduces them bit-for-bit over the
first 160 episodes.

**Tuned rule baselines.** These were tuned on **training** patients 0–99 × 4 ANC models (clean), separately for
each κ ∈ {5, 10, 15, 20}. Each family's best mean tumour control with mean DSN ≤ κ was kept
(`results/v2rl/study_k10/tuned_baselines.json`):

| family | κ = 5 | κ = 10 | κ = 15 | κ = 20 |
|---|---|---|---|---|
| fixed dose | 42.5 | 55 | 67.5 | 77.5 |
| time-only taper `start·ratio^(t/21 d)` | 70, 0.80 | 100, 0.80 | 100, 0.85 | 100, 0.92 |
| ANC titration (start, −down if any draw < 0.5, +up if all ≥ 1.0, floor 25) | 50, −10, +0 | 80, −20, +0 | 100, −20, +10 | 100, −10, +10 |

The κ = 5 and κ = 10 taper picks sit at the steepest ratio in the grid (0.80). A wider grid could make the taper
stronger.

## Results (validation patients 100–199)

### Pooled over ANC models

Values are the mean over seeds × 400 episodes. CIs on absolute levels are wide because patient-to-patient
heterogeneity is large; the paired contrasts below are much tighter.

| policy | clean TC | clean DSN | medium TC | medium DSN | seeds meeting κ (clean / medium) | % episodes > 7 d ANC < 0.5 |
|---|---|---|---|---|---|---|
| **TD3** | **0.215** | 9.43 | **0.204** | 10.41 | 4/5 · 2/5 | 11.0 |
| MATD3 hard-min | 0.149 | 7.95 | 0.159 | 9.10 | 5/5 · 4/5 | 10.8 |
| MATD3 + gap | 0.164 | 9.12 | 0.147 | 8.96 | 5/5 · 5/5 | 9.7 |
| MATD3 exec-critic | 0.165 | 8.77 | 0.155 | 9.40 | 5/5 · 5/5 | 10.4 |
| MATD3 exec + gap | 0.152 | 8.73 | 0.140 | 8.86 | 5/5 · 4/5 | 10.0 |
| tuned titrate κ10 | 0.177 | 6.94 | 0.174 | 6.83 | — | 7.8 |
| tuned taper κ10 | 0.152 | 7.32 | 0.152 | 7.32 | — | 12.8 |
| tuned fixed κ10 (55) | 0.027 | 7.03 | 0.027 | 7.00 | — | 1.2 |
| tuned titrate κ15 | 0.310 | 11.05 | 0.316 | 11.70 | — | 13.0 |
| nadir_guided | 0.309 | 12.72 | 0.308 | 12.64 | — | 13.0 |
| fixed 100 | 0.394 | 22.87 | 0.394 | 22.86 | — | 15.0 |
| no treatment | −0.439 | 0 | −0.439 | 0 | — | 0 |

TC = tumour control, −log(SLD189/SLD0). The DSN constraint is pooled over ANC models, so per-model DSN varies widely.
For TD3 on clean observations it is 5.1 (Friberg) to 13.2 (Kloft).

### MATD3 − TD3 (paired; both arms' seeds resampled)

| arm | clean ΔTC [95% CI] | clean ΔDSN | medium ΔTC | medium ΔDSN |
|---|---|---|---|---|
| hard-min | −0.067 [−0.116, −0.017] | −1.49 [−2.92, −0.01] | −0.045 [−0.098, 0.005] | −1.31 [−2.88, 0.03] |
| + gap | −0.051 [−0.106, −0.002] | −0.31 [−1.51, 0.94] | −0.058 [−0.109, −0.006] | −1.45 [−2.94, −0.19] |
| exec-critic | −0.050 [−0.092, −0.011] | −0.67 [−1.75, 0.44] | −0.050 [−0.102, −0.002] | −1.01 [−2.38, 0.26] |
| exec + gap | −0.063 [−0.114, −0.015] | −0.70 [−2.11, 0.72] | −0.065 [−0.126, −0.011] | −1.55 [−3.12, −0.16] |

MATD3 used somewhat less DSN, so a raw ΔTC alone does not settle the comparison. The DSN-matched comparison below
does: TD3 is closer to the rule frontier than any MATD3 variant. The sign of ΔTC is the same in every ANC model
(`arm_differences.csv`; per-model ΔTC ranges from −0.028 to −0.079).

### DSN-matched comparison with the tuned titration frontier

The reference is a randomised mixture of the tuned titration rules for κ = 10 and κ = 15. Its mixing weight w is set
so that the mixture's expected DSN equals the agent's (ΔDSN ≡ 0). w is set on the reporting patients; this matches
toxicity only, and no rule parameter is re-tuned.

| arm | clean ΔTC vs titrate frontier | medium ΔTC |
|---|---|---|
| TD3 | −0.042 [−0.072, −0.015] | −0.074 [−0.115, −0.037] |
| MATD3 hard-min | −0.061 [−0.102, −0.024] | −0.081 [−0.115, −0.049] |
| MATD3 + gap | −0.083 [−0.130, −0.040] | −0.089 [−0.127, −0.057] |
| MATD3 exec-critic | −0.071 [−0.099, −0.043] | −0.094 [−0.128, −0.060] |
| MATD3 exec + gap | −0.083 [−0.127, −0.044] | −0.094 [−0.144, −0.047] |

Against the time-only taper frontier, TD3 is +0.014 [−0.024, 0.055] and MATD3 is −0.018 to −0.033 (CIs include 0
on clean). Against the fixed-dose frontier, every agent is better by 0.085 to 0.132. On a per-ANC-model basis, the
titration frontier is ahead of TD3 in three of four models. Under the Ozawa model, TD3 − frontier is +0.018
[−0.011, 0.057], with a CI that includes 0.

### Does the agent use patient feedback? (clean)

Each check compares the agent with a variant of itself: its open-loop projection (its mean request by visit day on
training patients 0–49, replayed as a time-only schedule) and evaluation-time feature ablations (features replaced
by the run's replay-buffer means).

| arm | agent − open-loop projection: ΔTC | ΔDSN |
|---|---|---|
| TD3 | +0.061 [0.029, 0.103] | −1.24 [−2.69, 0.17] |
| MATD3 hard-min | +0.032 [−0.005, 0.077] | −1.43 [−3.47, 0.65] |
| MATD3 + gap | +0.019 [−0.010, 0.055] | −1.96 [−3.47, −0.64] |
| MATD3 exec-critic | +0.020 [−0.006, 0.046] | −1.69 [−3.61, 0.06] |
| MATD3 exec + gap | +0.014 [−0.010, 0.038] | −2.24 [−3.39, −1.29] |

- **TD3** beats its own time-only schedule on tumour control at no greater DSN, so it uses patient feedback.
  - Removing toxicity features lowers TC by 0.097 [0.032, 0.182] and raises DSN.
  - Removing oncology features lowers TC by 0.084 [0.018, 0.167] and lowers DSN.
  - So TD3 uses both feature groups in the expected directions.
- **MATD3**'s feedback mainly lowers toxicity (ΔDSN −1.4 to −2.2). Its tumour-control gain over its own open-loop
  schedule is small, and the CIs include 0.
- **Exec-critic ablations** have very wide CIs. In two exec-critic seeds the oncology actor almost never binds: on
  replay states it is the minimum 0% and 0.9% of the time. That leaves the toxicity actor as the effective single
  dosing policy.

### Gradient diagnostics (actor gradients |∂Q1/∂a| on 4096 replay states, last checkpoint)

`results/v2rl/study_k10/gradient_probe.csv`

| arm | oncology actor non-binding | toxicity actor non-binding | oncology binding share | mean gap (mg/m²) |
|---|---|---|---|---|
| hard-min (raw + min critic) | 0.36 (0.28–0.48) | 0.35 (0.19–0.50) | 0.45 (0.24–0.80) | 25.6 |
| + gap | 0.36 (0.27–0.45) | 0.35 (0.32–0.41) | 0.51 (0.41–0.58) | 19.8 |
| exec-critic | 0.010 (0–0.026) | 0 | 0.30 (0.00–0.69) | 31.8 |
| exec + gap | 0.0004 (0–0.002) | 0 | 0.46 (0.33–0.55) | 19.1 |

Binding-actor gradients are 0.26–0.57 in all arms. With the executed-dose critic, the non-binding actor's gradient is
exactly 0. The small residual values come entirely from exact ties: both actors saturated at the tanh bound in 0–8%
of states, where the hard-min splits the gradient 0.5/0.5. This is the intended behaviour, and the unit tests check
it analytically and numerically. **Removing the spurious credit did not improve the policy** (exec-critic − hard-min
ΔTC ≈ +0.016, within seed noise). The exec-critic arms instead show the opposite failure: an actor that never binds
gets no learning signal, so it can drift until it never binds (seeds 0 and 3).

### Resistance sensitivity (clean; `resistance_sensitivity.csv`)

This is a sensitivity analysis only. The published Krishnan resistance rate λ is scaled; `oncorl.pmx` is untouched.

| λ scale | TD3 − titrate κ10: ΔTC | ΔDSN | best MATD3 − titrate κ10: ΔTC |
|---|---|---|---|
| 0.001 | +0.259 [0.173, 0.352] | +4.9 | +0.023 |
| 0.5 | +0.079 [0.035, 0.129] | +3.2 | −0.011 |
| 1 (published) | +0.038 [0.006, 0.070] | +2.5 | −0.012 |
| 2 | +0.016 [−0.005, 0.037] | +1.6 | −0.003 |

When resistance is weaker, the agents (trained at scale 1) dose more and gain more. These comparisons are **not
DSN-matched**, and the rules were not re-tuned for each scale, so they show direction only. The ordering TD3 >
MATD3 holds at every scale.

## Limitations

- **Checkpoint selection.** It uses 25 validation patients, one of whom is an extreme fast-progressing outlier
  (log-ratio ≈ −10 untreated and at 100 mg/m²). As a result, selection-set means sit about 0.6 below the
  training/reporting means, and the selection score is noisy; `best_episode` ranges from 249 to 2999. This affects
  all arms equally, but it may favour arms with less seed-to-seed variance.
- **Feasibility is by mean.** TD3's mean DSN exceeded κ in 1/5 seeds on clean and 3/5 on medium; 30–39% of
  individual episodes exceed 10 DSN in every arm.
- **Training data.** Agents were trained on clean observations only. The medium-noise rows test robustness to
  evaluation-time noise, not training under noise.
- **Single κ.** Only κ = 10 was run; other budgets could rank differently.
- **Tuning grids.** The taper grid is bounded at ratio 0.80, which was hit at κ = 5 and κ = 10.
- **Mixture weight.** The DSN-matched mixture weight is set on the reporting patients.
- **Open-loop projections.** A defect in the first version was found before any result was read: it averaged
  executed doses, which counts holds twice when the schedule is replayed. The projections were regenerated from
  mean requests, and the reported numbers use the corrected version.
- **Validity.** Synthetic, unvalidated model combination; see the banner above.

## Compute

| step | cost on this machine (8 cores, 4P + 4E, 8 GB) |
|---|---|
| one 3000-episode training run | 38–45 min wall at 8 jobs in parallel (mean 41 min) |
| 20 new runs at κ = 10 | ≈ 2 h wall |
| baseline tuning (79 rules × 400 episodes, all κ) | ≈ 2 h on 2 workers (contended); needed once |
| evaluation (111,200 episodes incl. ablations, projections, 3 extra resistance scales) | 1 h 48 min on 7 workers (~17 ep/s) |
| report | < 1 min |

**Estimate for the remaining κ ∈ {5, 15, 20}** (5 arms × 5 seeds each = 75 runs, no reusable seeds):

- training: 75 runs ≈ 51 CPU-h ≈ 6.5–7 h wall at 8 parallel;
- evaluation without resistance sensitivity: ≈ 73k episodes per κ ≈ 1.2 h each, 3.5 h in total;
- tuning: already done;
- **total ≈ 10–11 h wall.**

Reduced option: TD3 + MATD3 exec-critic only (30 runs) ≈ 2.7 h training + ≈ 1.5 h evaluation ≈ 4–4.5 h. **Not
launched; awaiting approval.**

## Recommendations

1. **Don't run the full MATD3 matrix as the next step.** At κ = 10, all four MATD3 variants lose to TD3 and to a
   tuned rule. The gradient fix worked mechanically but did not help. Running 75 more runs mainly to confirm this at
   other κ is poor value.
2. **If more budget points are wanted**, run the reduced matrix: TD3 + exec-critic MATD3 at κ ∈ {5, 15, 20}.
   Exec-critic is the variant with the cleanest credit assignment.
3. **The higher-value question is why TD3 trails the tuned titration rule.** Candidate causes:
   - checkpoint selection noise from the n = 25 outlier-dominated selection set (enlarge it or use robust scoring);
   - 3000 episodes may be too few;
   - the observation may lack the per-course nadir summary that the titration rule uses directly.

   These are cheaper to test than the MATD3 matrix.
4. **Keep the tuned titration family as the reference baseline** for any further RL claim, and report results
   DSN-matched.

## Repository hygiene (reviewed)

- **Guard test.** `tests/test_pmx_observation_safety.py::test_original_rl_stack_is_not_wired_to_the_v2_simulator` excludes
  `oncorl/pmx` and `oncorl/v2rl` and fails if any other source file references `pmx`. The original Ahn RL stack stays
  separate, and the Ahn config test is unchanged.
- **`.gitignore`.** It ignores, under `results/v2rl/**`: checkpoints (`*.pt`), `last_buffer.npz`, `visits.csv.gz`,
  raw `episodes.csv` / `updates.csv`, `trainer_state.json` and `logs/`. Tracked results are only configs,
  `selection.csv`, `train_summary.json`, tuning/projection/probe summaries and report CSV/PNG files: about 3.9 MB.
  Regenerate the ignored evaluation rows with `scripts/v2rl_study.py evaluate`.

## Reproduce

```bash
bash scripts/v2rl_k10_study.sh                                    # training (pilot seeds reused)
python scripts/v2rl_study.py tune     --config configs/v2rl/pilot.yaml --out results/v2rl/study_k10
python scripts/v2rl_study.py project  --config configs/v2rl/pilot.yaml --out results/v2rl/study_k10 --runs <25 run dirs>
python scripts/v2rl_study.py evaluate --config configs/v2rl/pilot.yaml --out results/v2rl/study_k10 --runs <25 run dirs> \
       --resistance 1.0 0.5 2.0 0.001
python scripts/v2rl_gradient_probe.py --runs results/v2rl/pilot/matd3-*_clean_k10/seed_* --out results/v2rl/study_k10
python scripts/v2rl_study_report.py   --study results/v2rl/study_k10 --kappa 10
```
