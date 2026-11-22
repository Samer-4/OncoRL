# Baseline policies

> **Simulation only.** These rules are research comparators in a simulator. The "label-inspired" rules are **not** the
> docetaxel label's exact dose-modification rules, and none of them is a dosing recommendation.

Every reported RL result is compared, on identical synthetic patients, with non-learning baselines. In every v2 study
the strongest comparator was an **ANC-guided titration rule tuned on training patients**, and no learned agent was
shown to outperform it at matched toxicity ([`docs/research/index.md`](../research/index.md)).

## 1. v1 baselines (AhnChemoEnv; action = normalised dose rate in [0, 1])

Defined in `src/oncorl/policies/baselines.py` and listed in each `configs/ahn_setting*.yaml`.

| name | rule |
|---|---|
| `no_treatment` | constant 0 |
| `constant_0.25`, `constant_0.5` | constant dose rate |
| `max_dose` | constant 1 |
| `random_uniform` | uniform random dose, reproducible per patient seed |
| `tumor_feedback` | proportional feedback on *observed* tumour burden: clip(T_obs / 0.2, 0, 1). The strongest v1 baseline in every setting (`docs/v1_ahn_benchmark.md` §5.3). |

## 2. v2 reference policies (`src/oncorl/v2rl/policies.py`)

Every policy reads only measured labs, observed scans and its own dosing record. The environment applies the mandatory
hold (measured pre-dose ANC < 1.5 ×10⁹/L) and treats requests below 5 mg/m² as holds, identically for every policy.

Since Phase 2 Batch 4, the rule policies below (all except the agent-based rows) are `ObservedPolicy` subclasses.
They decide in `act_observed(view)` from an immutable `MeasuredView`, which cannot reach the environment or hidden
state, and the historical `act(env)` entry point is an adapter. Their decisions are identical to the original
implementations: a verbatim copy is kept in `tests/data/legacy_v2rl_policies.py` and compared episode by episode.

| name | class | rule | status |
|---|---|---|---|
| `no_treatment`, `fixed_55`, `fixed_75`, `fixed_100` (and other fixed doses) | `FixedDose` | the same dose at every visit | reference |
| `two_draw_reduction` (named `label_reduction` in pilot outputs) | `LabelReductionObserved` | ≥ 2 measured draws < 0.5 in a course → step down 100 → 75 → 55 mg/m², then stop | PROPOSED; *inspired by* the label's "<500 cells/mm³ for more than 1 week" trigger, which weekly counts cannot observe exactly |
| `nadir_guided` | `NadirGuidedObserved` | any measured draw < 0.5 in a course → one level down (floor 55), no re-escalation | PROPOSED |
| `taper_<start>_<ratio>` | `TimeTaper` | dose(t) = start · ratio^(t / 21 d), clipped to [0, 100]; uses no patient measurement | tuned family |
| `titrate_<start>_d<down>_u<up>` | `ANCTitrate` | after each course: any measured draw < 0.5 → −down; all measured draws ≥ 1.0 → +up; dose kept in [25, 100] | tuned family (PROPOSED) |
| schedule projections | `ScheduleByDay` | an agent's mean request by visit day, replayed open-loop | diagnostic only |
| ablated agents | `AblatedAgentPolicy` | selected observation features replaced by training means | diagnostic only |

The pre-RL reward-design study used a separate discrete interface and its own reference schedules, such as
`fixed_100_x4` (`scripts/pmx_reward_study.py`; `docs/reward_design_study.md` §2).

## 3. Tuned rule families

**Protocol** (`scripts/v2rl_study.py tune`; `docs/v2_rl_k10_study_report.md`, Design):

- Each family was tuned on **training** patients 0–99 × 4 ANC models, with clean observations, separately for
  κ ∈ {5, 10, 15, 20}.
- The selected parameters maximise mean tumour control subject to mean DSN ≤ κ.
- Feasibility was then checked on validation selection patients 0–24.
- The reporting patients (100–199) and the test cohort were never used for tuning.

Selected parameters, read from `results/v2rl/study_k10/tuned_baselines.json`:

| family | κ = 5 | κ = 10 | κ = 15 | κ = 20 |
|---|---|---|---|---|
| fixed dose (mg/m²) | 42.5 | 55 | 67.5 | 77.5 |
| time-only taper (start, ratio) | 70, 0.80 | 100, 0.80 | 100, 0.85 | 100, 0.92 |
| ANC titration (start, −down, +up; floor 25) | 50, −10, +0 | **80, −20, +0** | 100, −20, +10 | 100, −10, +10 |

- **`tuned_titrate_k10`** (start 80 mg/m², −20 after any measured draw < 0.5, never below 25) is the rule labelled "D"
  in later reports, and the "ANC-guided titration rule" in the showcase.
- **Information parity.** The titrate-κ10 rule is an exact function of the agents' base observation: 0 mismatches in
  3,207 decisions (`docs/v2_rl_history_study_report.md`, Limitations). Its advantage does not come from extra
  information.
- **Grid limit.** The κ = 5 and κ = 10 taper picks sit at the steepest ratio in the grid, so a wider grid could make
  the taper stronger (`docs/v2_rl_k10_study_report.md`).

## 4. The matched-toxicity frontier

Learned agents and rules usually land at different DSN, so raw tumour control alone cannot settle a comparison. Reports
therefore use **matched-toxicity tumour control**, `adj` = TC − F(DSN), where F interpolates the tuned titration rules:

- **Before the engineering audit:** a straight line through the κ = 10 and κ = 15 rules (support DSN 6.9–11.1).
- **From the audit onward:** a piecewise-linear frontier through κ = 5, 10, 15 and 20 (support DSN 4–20)
  ([`docs/research/errata.md` E1](../research/errata.md#e1-frontier-extrapolation)).

`adj` depends on the frontier's slope, so reports also give raw TC and DSN contrasts.

## 5. What the comparisons showed

| comparison | result | source |
|---|---|---|
| tuned titration (κ = 10) vs fixed dose, clean, patients 100–199 | TC 0.177 at DSN 6.94, vs 0.027 at DSN 7.03 for tuned fixed 55 mg/m² | `docs/v2_rl_k10_study_report.md` |
| TD3 + structured critic vs the rule | +0.024 adj, bootstrap [−0.005, +0.057], t [−0.007, +0.056]: no detectable difference | `docs/v2_rl_structured_critic.md` §6.1 |
| bounded coordinated MATD3 vs the rule | −0.030 adj, both intervals exclude 0: lower | `docs/v2_rl_action_boundary_report.md` |
| original TD3 vs the rule (re-analysis) | −0.042 adj: not called on clean observations; called lower with medium noise | [`errata.md` R1](../research/errata.md#r1-original-td3-versus-the-tuned-titration-rule) |
| toxicity profile | prolonged severe neutropenia (> 7 days): rule 7.8%; original TD3 11.0%; TD3 + structured critic 14.2% | `docs/v2_rl_structured_critic.md` |

**Interpretation.** In this simulator, a simple rule using measured counts set a frontier that the learned agents did
not exceed. The reports attribute the gap mainly to critic learning, not to missing information
(`docs/v2_rl_history_study_report.md`, Interpretation 4; `docs/v2_rl_engineering_audit.md` F1).
