# Research index

> **Simulation only.** Every result here describes synthetic patients in a research simulator. The integrated models
> are not clinically validated, the 0–100 mg/m² range is an exploratory simulated range, and nothing here is a dosing
> recommendation or evidence about real-world safety or efficacy.

This page maps every study to its question, configuration, scripts, results, findings and caveats. Verdicts are quoted
or condensed from each study's own report; the report is the authority. Corrections made after a report was written are
in [`errata.md`](errata.md). Integrity records are in [`integrity.md`](integrity.md). Cohort indices are in
[`cohort_ledger.md`](cohort_ledger.md).

**Reading tip.** Studies from S9 onward call a difference only if both the hierarchical bootstrap and the seed-level t
interval exclude zero. Earlier reports used the bootstrap alone ([E2](errata.md#e2-bootstrap-intervals-narrower-than-seed-level-intervals)).

## Timeline

| id | date | study | one-line verdict | report |
|---|---|---|---|---|
| S0 | 2026-11-02 | v1 TD3 benchmark on DTRGym AhnChemoEnv | TD3 did not reliably beat a tumour-feedback heuristic; frequent collapse to zero dose | [`v1_ahn_benchmark.md`](../v1_ahn_benchmark.md) |
| S1 | 2026-11-12 | pmx docetaxel simulator and cohorts | simulator, numerical verification, variability report | [`pharmacometric_v2.md`](../pharmacometric_v2.md) |
| S2 | 2026-11-13 | reward-design study (no agent) | constrained formulation E[DSN] ≤ κ recommended | [`reward_design_study.md`](../reward_design_study.md) |
| S3 | 2026-11-13 | RL pilot (2 seeds) | MATD3 did not outperform TD3; "not a result" | [`v2_rl_pilot_report.md`](../v2_rl_pilot_report.md) |
| S4 | 2026-11-13 | κ = 10: TD3 vs four MATD3 variants | every MATD3 variant below TD3 in tumour control | [`v2_rl_k10_study_report.md`](../v2_rl_k10_study_report.md) |
| S5 | 2026-11-15 | treatment-history features | no detectable benefit | [`v2_rl_history_study_report.md`](../v2_rl_history_study_report.md) |
| S6 | 2026-11-15 | MATD3 diagnostics (no training) | agents under-dose tolerant patients; critics undervalue higher doses | [`v2_rl_matd3_diagnostics.md`](../v2_rl_matd3_diagnostics.md) |
| S7 | 2026-11-15 | sequential coordinated MATD3 | recovers MATD3's deficit; no demonstrable difference from TD3 | [`v2_rl_coordinated_matd3_report.md`](../v2_rl_coordinated_matd3_report.md) |
| S8 | 2026-11-15 | n-step (n = 3) critic targets | no critic-accuracy gain; 2 of 5 coordinated seeds collapsed | [`v2_rl_nstep_report.md`](../v2_rl_nstep_report.md) |
| S9 | 2026-11-15 | engineering and mathematical audit | critics rank dose changes at chance; errata E1/E2 | [`v2_rl_engineering_audit.md`](../v2_rl_engineering_audit.md) |
| S10 | 2026-11-15 | action-boundary fix + audit cohort | zero gradients removed; no reliability or tumour-control gain | [`v2_rl_action_boundary_report.md`](../v2_rl_action_boundary_report.md) |
| S11 | 2026-11-15/16 | offline critic benchmark | INCONCLUSIVE (critics at chance) | [`v2_rl_offline_critic_benchmark.md`](../v2_rl_offline_critic_benchmark.md) |
| S12 | 2026-11-16 | difference-supervised critic (offline) | GO by registered criteria; gain is a dose-lean correction | [`v2_rl_offline_critic_difference.md`](../v2_rl_offline_critic_difference.md) |
| S13 | 2026-11-16 | critic root cause + class-balanced fix | NO-GO: the critic memorises its training patients | [`v2_rl_critic_root_cause_and_fix.md`](../v2_rl_critic_root_cause_and_fix.md) |
| S14 | 2026-11-16 | structured dose-effect critic, online | TD3 improved vs original TD3, not vs the rule; MATD3 no gain | [`v2_rl_structured_critic.md`](../v2_rl_structured_critic.md) |
| S15 | 2026-11-16 | Hugging Face showcase | educational display of 12 selected patients; not evidence | [`showcase/README.md`](../../showcase/README.md) |
| S16 | 2026-11-24 | ANC-first formulations (lexicographic, patient-constrained, shield, rate limit) | exploratory: lexicographic TD3 above the rule on clean observations (+0.121; +0.081 vs a hindsight frontier), not robust to noise | [`anc_first_k10_report.md`](../anc_first_k10_report.md) |
| S17 | 2026-11-25/26 | lexicographic MATD3, κ = 4 TD3 control, noise-aware training | exploratory: MATD3 below lexicographic TD3 (−0.035, called); noise-trained lexicographic TD3 restores robustness (+0.041); LX not explained by a lower operating point | [`lexmarl_report.md`](../lexmarl_report.md) |
| S18 | 2026-11-26/27 | isolated architecture screening, Stage 1 (TD3, SAC, PPO, MASAC, MAPPO, MADDPG, MATD3) | triage: all seven pass the gates; MASAC, SAC and TD3 promising; MADDPG unpromising; no superiority established | [`screening_report.md`](../screening_report.md) |
| S19 | 2026-11-27 | full-scale lexicographic SAC and multi-agent SAC (5 seeds × 3000 episodes) | exploratory: both below noise-trained lexicographic TD3 (MASAC −0.058, SAC −0.056, called, robust); MASAC ≈ SAC; not established against the rule | [`sac_full_scale_report.md`](../sac_full_scale_report.md) |
| S20 | 2026-11-27 | root-cause investigation (environment audit, fairness, screening reversal, rule frontier, oracle, measured planner, identifiability, decomposition, two corrections) | the oncology decision is redundant (monotone tumour response); the headroom is patient-level toxicity information; the published rule frontier was too weak (several earlier calls removed); both corrections not supported | [`root_cause_report.md`](../root_cause_report.md) |
| S21 | 2026-11-28 | external literature benchmark (Maier DA-MCTS, Kiram recurrent TD3, Eastman optimal control; new one-shot held-out cohort 11) | champion outside the pre-registered frontier's support (claims withheld); on a post hoc extended frontier above recurrent / standard TD3 and optimal control, not established vs the rule or Bayesian MCTS; no competitor above the champion | [`external_benchmark_report.md`](external_benchmark_report.md) |
| S22 | 2026-11-29 | Bayesian-informed lexicographic TD3 (S21 particle-filter belief as observation features; 2 × 2 factorial with noise-aware standard TD3; dense rule frontier; new one-shot test cohort 12) | Bayesian LexTD3 vs LexTD3 +0.014 adj, not established (toxicity comparable); Bayesian information helps standard TD3 more (+0.088, not called); on the dense frontier the champion is equivalent to tuned rules at matched toxicity | [`bayes_lex_report.md`](bayes_lex_report.md) |

Dates come from the reports where they state one; otherwise from the timestamps of the results files. S0's runs date
from 2026-11-02 (v1 README), committed in `515e66d`.

## How the studies depend on each other

```mermaid
flowchart LR
  S0["S0 v1 TD3 benchmark"] --> S1["S1 pmx simulator"]
  S1 --> S2["S2 reward design"]
  S2 --> S3["S3 RL pilot"]
  S3 --> S4["S4 kappa = 10 study"]
  S4 --> S5["S5 history features"]
  S5 --> S6["S6 MATD3 diagnostics"]
  S6 --> S7["S7 coordinated MATD3"]
  S7 --> S8["S8 n-step targets"]
  S8 --> S9["S9 engineering audit"]
  S9 --> S10["S10 action boundary + audit cohort"]
  S9 --> S11["S11 offline critic benchmark"]
  S11 --> S12["S12 difference-supervised critic"]
  S12 --> S13["S13 critic root cause"]
  S13 --> S14["S14 structured critic"]
  S14 --> S15["S15 showcase"]
  S14 --> S16["S16 ANC-first formulations"]
  S16 --> S17["S17 lexicographic multi-agent"]
  S17 --> S18["S18 architecture screening"]
  S18 --> S19["S19 full-scale SAC / MASAC"]
  S17 -. "reuses LXn runs (Arm A)" .-> S19
  S19 --> S20["S20 root-cause investigation"]
  S20 --> S21["S21 external literature benchmark"]
  S21 --> S22["S22 Bayesian-informed lexicographic TD3"]
  S4 -. "reuses TD3 runs (A1)" .-> S7
  S7 -. "reuses coordinated runs (C1)" .-> S14
```

The canonical TD3 arm used by every later study (A1, `results/v2rl/pilot/td3_clean_k10`) was trained by the pilot
(seeds 0–1) and the κ = 10 study (seeds 2–4) from `configs/v2rl/pilot.yaml`. That is why it lives under
`results/v2rl/pilot/`.

## Studies

### S0 · v1 TD3 benchmark on DTRGym AhnChemoEnv

- **Question:** can reference-hyperparameter TD3 beat simple baselines across the five upstream settings?
- **Config / scripts:** `configs/ahn_setting{1..5}.yaml`; `scripts/reproduce_all.sh`, which runs `check_env.py`,
  `run_baselines.py`, `train_td3.py`, `evaluate.py`, `aggregate_results.py` and `diagnose_saturation.py`.
- **Results:** `results/ahn_setting*/`, `results/summary_all_settings.md`.
- **Finding:** the tumour-feedback heuristic was the strongest baseline in every setting. TD3 did not reliably
  outperform it. The main failure mode was collapse to the zero-dose bound (19 of 25 runs right after warm-up). Where
  TD3 matched or beat the heuristic's return, more patients died (`docs/v1_ahn_benchmark.md` §5.3).
- **Limitations:** qualitative upstream model; untuned hyperparameters; memoryless policy; 5 seeds
  (`docs/v1_ahn_benchmark.md` §7).

### S1 · pmx docetaxel simulator and cohorts

- **Scripts:** `scripts/pmx_validation_report.py`, `scripts/pmx_population_report.py`.
- **Results:** `results/pmx_v2/validation_report.md`, `results/pmx_v2/population/`.
- **Content:** Ozawa 2007 PK driving a Friberg-type ANC model (four published parameter sets), and a separate Krishnan
  2021 K-PD lesion tumour model. Exact or verified integrators, provenance-labelled parameters, and synthetic patients
  with published variability (`docs/pharmacometric_v2.md`).
- **Limitations:** numerical verification is not clinical validation. Variability is partial. The ANC parameter sets
  disagree (typical cycle-1 nadir 0.23–0.93 ×10⁹/L). See `docs/pharmacometric_v2.md` §8.

### S2 · Reward-design study (no agent trained)

- **Script / results:** `scripts/pmx_reward_study.py`; `results/pmx_v2/reward_study/`.
- **Findings** (`docs/reward_design_study.md` §0):
  - a tumour-only reward is maximised by the maximum dose;
  - the Krishnan resistance term makes later courses less effective, so cost-weighted rewards learn to stop early;
  - weighted rewards have sharp phase transitions;
  - a product two-agent rule is degenerate;
  - recommendation: maximise tumour control subject to E[DSN] ≤ κ.
- **Note:** `docs/rl_environment_spec.md` is the proposal from this stage. It is marked NOT IMPLEMENTED and was
  superseded by the locked continuous design (`docs/v2_rl_architecture.md` §0).

### S3 · RL pilot (2 seeds; "not a result")

- **Config / scripts:** `configs/v2rl/pilot.yaml`; `scripts/v2rl_pilot.sh`, `v2rl_evaluate.py`,
  `v2rl_pilot_figures.py`, `v2rl_gradient_probe.py`.
- **Results:** `results/v2rl/pilot/eval/`, `eval_ablations/`, `eval_fixed_frontier/`.
- **Finding:** both architectures learned non-trivial behaviour. "MATD3 did not outperform TD3 in this pilot": 0.05–0.095
  less tumour control at similar toxicity. Neither beat the `nadir_guided` rule on efficiency
  (`docs/v2_rl_pilot_report.md` §3).
- **Caveats:** 2 seeds; renamed baseline and non-regenerable paired table ([N1](errata.md#n1-renamed-baseline-and-analysis-code-drift)).

### S4 · κ = 10: TD3 vs MATD3, five seeds

- **Config / scripts:** `configs/v2rl/pilot.yaml` with overrides (`scripts/v2rl_k10_study.sh`);
  `scripts/v2rl_study.py` (`tune`, `project`, `evaluate`), `scripts/v2rl_study_report.py`.
- **Results:** `results/v2rl/study_k10/` (tuned rules in `tuned_baselines.json`); runs in `results/v2rl/pilot/`.
- **Finding:** every MATD3 variant (hard-min, + gap, executed-dose critic, executed + gap) reached lower tumour control
  than TD3, by 0.05–0.07 (bootstrap 95% CIs exclude 0 on clean observations). The executed-dose critic removed the
  spurious gradient but did not change performance.
- **Caveats:** bootstrap-only intervals. Under the later both-intervals rule, original TD3 versus the tuned titration
  rule is **not called** on clean observations, and is called lower with medium noise
  ([R1](errata.md#r1-original-td3-versus-the-tuned-titration-rule)). One κ, clean training only.

### S5 · Treatment-history features

- **Config / scripts:** `pilot.yaml` with `agent.observation=history_v1` (`scripts/v2rl_history_k10.sh`);
  `scripts/v2rl_history_report.py`.
- **Results:** `results/v2rl/history_k10/`.
- **Finding:** no detectable benefit. TD3 Δadj +0.015 [−0.018, +0.052]; MATD3 +0.006 [−0.039, +0.048];
  MATD3-history − TD3-history −0.027 [−0.061, +0.005]. The agents use the features, but behaviour changed and outcomes
  did not.
- **Caveats:** exploratory (minimum detectable effect about 0.07). Errata [E1](errata.md#e1-frontier-extrapolation)
  (ablation rows), [E2](errata.md#e2-bootstrap-intervals-narrower-than-seed-level-intervals) and
  [R1](errata.md#r1-original-td3-versus-the-tuned-titration-rule). Missingness inputs are untrained under clean training.

### S6 · MATD3 diagnostics (no training)

- **Script / results:** `scripts/v2rl_matd3_diagnostics.py`; `results/v2rl/history_k10/diagnostics/`.
- **Findings F1–F7** (`docs/v2_rl_matd3_diagnostics.md`):
  - every agent under-doses patients who tolerate full dose, and the critics value the maximum dose below the current
    dose there;
  - the hard-min gives the non-binding actor misleading gradients;
  - taking the min of two noisy actions biases exploration downward.
- **Caveat:** the code line numbers in that report are stale ([D1](errata.md#d1-stale-references-in-historical-documents)).

### S7 · Sequential (toxicity-led) coordinated MATD3

- **Config / scripts:** `configs/v2rl/coordinated_k10.yaml`; `scripts/v2rl_coordinated_k10.sh`,
  `scripts/v2rl_coordinated.py` (`repro`, `intervene`, `evaluate`, `merge`, `verify`, `probe`),
  `scripts/v2rl_coordinated_report.py`.
- **Results:** `results/v2rl/coordinated_k10/`.
- **Findings:**
  - vs hard-min MATD3 with the executed-dose critic: +0.060 raw tumour control [+0.023, +0.101];
  - vs TD3: no demonstrable difference (+0.010 [−0.025, +0.049]);
  - vs the tuned rule: C did not beat it. Matched toxicity −0.016 [−0.064, +0.023] in the primary setting; −0.030 to
    −0.080, excluding 0, with medium noise, patients 25–99 or the final checkpoint;
  - a pre-registered single-visit intervention showed every critic predicting a loss where a higher dose truly helped.
- **Caveat:** [E2](errata.md#e2-bootstrap-intervals-narrower-than-seed-level-intervals). The +0.055 matched-toxicity
  advantage over hard-min MATD3 is not excluded from zero by the seed-level t interval.

### S8 · n-step (n = 3) critic targets

- **Config / scripts:** `pilot.yaml` / `coordinated_k10.yaml` with `agent.n_step=3` (`scripts/v2rl_nstep_k10.sh`,
  `scripts/v2rl_nstep_pipeline.sh`); `scripts/v2rl_nstep.py`, `v2rl_nstep_report.py`, `v2rl_nstep_figures.py`.
- **Results:** `results/v2rl/nstep_k10/`.
- **Finding:** n = 3 did not improve critic accuracy or TD3. Coordinated MATD3 collapsed irrecoverably in 2 of 5 seeds
  (the clipped composition has an absorbing zero-gradient region).
- **Caveat:** [E1](errata.md#e1-frontier-extrapolation). The coordinated n = 3 matched-toxicity deficits were overstated
  about fourfold (C3 − C1 −0.096 → −0.010; C3 − rule −0.111 → −0.026).

### S9 · Engineering and mathematical audit

- **Scripts:** `scripts/v2rl_audit.py` (`deviations`, `smoothing`, `frontier`), `scripts/v2rl_preflight.py`.
- **Results:** `results/v2rl/bounded_k10/audit/`, `results/v2rl/bounded_k10/verification/baseline_manifest.json`.
- **Findings:**
  - **F1:** at the policies' own 2nd dose, the true training objective favours a higher dose in about 82% of states;
    the critics pick the better direction 48–51% of the time (TD3 and coordinated MATD3).
  - **F2:** clamp zero-gradient plateaus.
  - Errata E1 and E2, and adoption of the both-intervals rule.
  - The pipeline plumbing was verified correct ("Verified correct" table).

### S10 · Action-boundary fix (bounded MATD3) and audit cohort

- **Config / scripts:** `configs/v2rl/bounded_k10.yaml`; `scripts/v2rl_bounded_k10.sh`, `v2rl_canary.py`,
  `v2rl_audit_cohort.py`, `v2rl_bounded_report.py`, `v2rl_bounded_stats.py`, `v2rl_bounded_figures.py`.
- **Results:** `results/v2rl/bounded_k10/`.
- **Finding:** zero-gradient states were mostly removed, but training was not measurably more reliable.
  - Matched-toxicity tumour control vs coordinated MATD3: −0.014, bootstrap [−0.058, +0.039], t [−0.090, +0.062].
  - All three learners' point estimates stayed below the tuned titration rule. Bounded − rule is −0.030, bootstrap
    [−0.054, −0.009], t [−0.050, −0.010]: called lower. On the audit cohort, all three learners were called lower than
    the rule.
- **Integrity:** the canary failed as run because of an evaluator defect; the continuation was user-authorised
  ([C1](errata.md#c1-canary-evaluator-parser-defect)).

### S11 · Offline critic benchmark

- **Script / results:** `scripts/v2rl_offline_critic.py`; `results/v2rl/offline_critic/`.
- **Finding:** **INCONCLUSIVE.** Existing critics rank dose pairs correctly 49% of the time; the ranking-trained
  candidate scores 54% on held-out patients. The registered rule returned GO, but the author did not follow it, for
  reasons given in the report.
- **Caveat:** the script changed after registration ([P1](errata.md#p1-scripts-modified-after-their-registered-plans)).

### S12 · Difference-supervised critic (offline)

- **Script / results:** `scripts/v2rl_offline_critic_diff.py`; `results/v2rl/offline_critic_diff/`.
- **Finding:** **GO** by the pre-registered criteria: pairwise ranking 56.5% vs 50.5%. Post-hoc caveat: the gain is a
  corrected lean toward higher doses, and balanced accuracy is unchanged (54.7% vs 55.0%).

### S13 · Critic root cause and class-balanced fix

- **Scripts / results:** `scripts/v2rl_critic_diagnosis.py`, `scripts/v2rl_critic_fix.py`; `results/v2rl/critic_fix/`.
- **Finding:** **NO-GO** on fresh patients; online training was not run. The critic memorises (81% on training
  patients, 56% on new ones), while a 32-parameter logistic model on the same observations reaches 74.5% balanced
  accuracy.
- **Caveat:** [P1](errata.md#p1-scripts-modified-after-their-registered-plans).

### S14 · Structured dose-effect critic (offline gate → online, five seeds)

- **Configs:** `configs/v2rl/structured_{td3,matd3}_{canary,k10}.yaml`.
- **Scripts:** `scripts/v2rl_structured_critic.py` (offline gate), `v2rl_structured_online.{py,sh}`,
  `v2rl_structured_eval.sh`, `v2rl_structured_report.py`, `v2rl_structured_posttrain.py`,
  `v2rl_structured_posttrain_ci.py`, `v2rl_structured_supplement.py`.
- **Results:** `results/v2rl/structured_critic/`.
- **Findings** (both intervals):
  - offline gate GO: 73.7% vs 53.3% balanced accuracy;
  - TD3 + structured − original TD3: **+0.067** [+0.040, +0.102] · [+0.035, +0.099];
  - coordinated MATD3: no detectable difference (+0.012); seed 2 failed;
  - vs the tuned rule: TD3 +0.024 [−0.005, +0.057] · [−0.007, +0.056], not called;
  - prolonged severe neutropenia 14.2% vs 11.0% (rule 7.8%);
  - 2.1× (TD3) and 2.3× (MATD3) the simulator steps.
- **Caveats:** the primary endpoint matches toxicity on DSN only. The secondary toxicity analysis is post hoc.

### S15 · Hugging Face showcase

- **Scripts / data:** `showcase/export_demo_data.py`, `showcase/build_static_space.py`;
  `showcase/huggingface_space/data/`.
- **What it is:** an educational "dosing race" between the tuned titration rule, TD3 with the structured critic and
  coordinated MATD3, on 12 synthetic patients deliberately selected from cohort 10. Its averages are **not** a
  performance estimate (`showcase/huggingface_space/README.md`, Limitations).
- **2026-12-03 rebuild** (branch `showcase/bayesian-lextd3-demo`): the same 12 patients replayed under the frozen S22
  checkpoints (Bayesian LexTD3, LexTD3, Bayesian/noise-trained/clean-trained TD3, the optimized rule), the S21
  adaptations and the v1 agents, with the population view taken from the frozen S22 and S21 tables. Still a
  demonstration, not evidence ([`showcase/README.md`](../../showcase/README.md)).

### S16 · ANC-first formulations

- **Specification / report:** [`anc_first_k10_specification.md`](../anc_first_k10_specification.md) (pre-registered,
  commit `1d204c8`); [`anc_first_k10_report.md`](../anc_first_k10_report.md).
- **Code / config / data:** `src/oncorl/v2rl/contrib/anc_first/`, `configs/anc_first/`,
  `configs/studies/anc_first_k10.yaml`, `scripts/anc_first_k10.sh`; `results/studies/anc_first_k10/`.
- **Cohorts:** train 0 and validation 1 only (no new index).
- **Findings** (validation 100–199, clean, best.pt):
  - lexicographic TD3 vs the rule: +0.121, called; vs a post-hoc hindsight frontier: +0.081;
  - patient-constrained TD3 vs the rule: +0.070;
  - all patient-level arms beat original TD3.
  - The shield withholds treatment under noise. The post-hoc rate limit removes fluctuations but does not exceed the
    rule.
- **Caveats:**
  - exploratory, on reused validation patients;
  - the gains shrink under medium noise;
  - prolonged neutropenia is not reduced;
  - confounded with a lower operating point (no population-constrained TD3 at κ ≈ 4);
  - the historical selection rule picks early checkpoints for patient-level arms.

### S17 · Lexicographic multi-agent study

- **Specification / report:** [`lexmarl_specification.md`](../lexmarl_specification.md) (pre-registered, commit
  `6d88ef3`; amendment A1 before full training); [`lexmarl_report.md`](../lexmarl_report.md).
- **Code / config / data:** `src/oncorl/v2rl/contrib/lexmarl/`, `configs/lexmarl/`, `configs/studies/lexmarl_k10.yaml`,
  `scripts/lexmarl_k10.sh`; `results/studies/lexmarl_k10/`.
- **Cohorts:** train 0 and validation 1 only (no new index).
- **Findings** (validation 100–199, patient-level-rule checkpoints):
  - lexicographic MATD3 − lexicographic TD3: −0.035, called lower (multi-agent hypothesis refuted). The toxicity
    specialist is useful; the oncology specialist adds no matched-toxicity value.
  - noise-trained lexicographic TD3 − lexicographic TD3 under medium noise: +0.041, called, no clean cost;
  - lexicographic TD3 − population-constrained TD3 at κ = 4: +0.052, called (robust to the frontier choice).
  - Foundation by the pre-registered rule: noise-trained lexicographic TD3.
- **Caveats:**
  - exploratory, on reused validation patients;
  - tumour critics still at chance;
  - severity (prolonged neutropenia, nadirs) not improved;
  - the withholding mechanism is supported by decision-level evidence but was not isolated by a training intervention.

### S18 · Isolated architecture screening (Stage 1)

- **Specification / report:** [`screening_specification.md`](../screening_specification.md) (pre-registered, commit
  `6fc8227`); [`screening_report.md`](../screening_report.md).
- **Code / config / data:** `src/oncorl/v2rl/contrib/screening/`, `configs/screening/` (Stages 1–3),
  `configs/studies/screening_stage1.yaml`, `scripts/screening_stage1.sh`; `results/studies/screening_stage1/`.
- **Cohorts:** train 0; validation 0–24 (selection) and 25–99 (screening); validation 100–199 not used.
- **Findings** (3 seeds × 300 episodes, medium noise):
  - all seven sandboxes pass 50 correctness and isolation gates;
  - PROMISING: TD3 (reference), SAC, multi-agent SAC. INCONCLUSIVE: PPO, MAPPO, MATD3. UNPROMISING: MADDPG.
  - Under the same ceiling × fraction coordination, withholding depends on the algorithm: deterministic toxicity
    specialists withhold, the entropy-regularised one does not.
- **Caveats:**
  - screening only; no contrast against the reference is called;
  - the reference itself is far from its 3000-episode level;
  - PPO and MAPPO use a flagged different (state-level) formulation;
  - Stage 2 was skipped by decision; Stage 3 of S0, S1 and S3 became S19 (S0 by verified reuse).

### S19 · Full-scale lexicographic SAC and multi-agent SAC

- **Specification / report:** [`sac_full_scale_specification.md`](../sac_full_scale_specification.md) (pre-registered,
  commit `7fc3194`); [`sac_full_scale_report.md`](../sac_full_scale_report.md).
- **Code / config / data:** `src/oncorl/v2rl/contrib/sac_full/` (parity audit, reuse verification, campaign,
  evaluation plan, probe, report) with the unchanged screening sandboxes and `configs/screening/stage3/s1.yaml`,
  `s3.yaml`; `configs/studies/sac_full_scale.yaml`, `scripts/sac_full_scale.sh`; `results/studies/sac_full_scale/`.
- **Cohorts:** train 0; validation 0–24 (selection), 25–99 (not independent: it chose the shortlist), 100–199
  (primary). No new index.
- **Design:**
  - Arm A (noise-trained lexicographic TD3) reuses the S17 LXn runs. The reuse was verified by configuration
    equivalence, 93 artifact hashes and a bit-identical 250-episode reproduction.
  - Arms B (SAC) and C (MASAC) are fresh runs, 5 seeds × 3000 episodes each.
- **Findings** (medium noise, validation 100–199, patient-level-rule checkpoints):
  - MASAC − LXn −0.058 and SAC − LXn −0.056: called lower, Bonferroni-robust, robust to the dense and hindsight
    frontiers, every checkpoint rule and every ANC model;
  - MASAC − SAC −0.003, within ±0.05; MASAC − rule +0.021 and SAC − rule +0.023, not established;
  - the toxicity specialist is useful (+0.15 over a fixed 100 ceiling);
  - the oncology specialist adds no matched-toxicity value beyond dosing at the ceiling;
  - withholding is lower than lexicographic MATD3's but higher than the single-agent arms';
  - tumour critics remain at chance for dose direction.
- **Caveats:**
  - exploratory, on reused validation patients;
  - checkpoint selection is noisy (MASAC seed 2's primary checkpoint is episode 249);
  - the attribution control (capacity- and decomposition-matched single-agent SAC) is specified but was not run.

### S20 · Root-cause investigation

- **Specification / report:** [`root_cause_specification.md`](../root_cause_specification.md) (corrections
  pre-registered, commit `da3ae95`); [`root_cause_report.md`](../root_cause_report.md).
- **Code / data:** `src/oncorl/v2rl/contrib/rootcause/` (bit-identical Numba replica of the environment for
  optimisation, audits, oracle, planner, identifiability, corrections), `scripts/root_cause.sh`,
  `tests/test_rootcause.py`; `results/studies/root_cause/`.
- **Cohorts:** training patients (tuning, priors, supervised models), validation 0–24 (selection), 25–99
  (development). Stored validation 100–199 evaluations are re-scored only. No new index.
- **Findings:**
  - the environment is numerically correct and identical across architectures;
  - tumour control is increasing and concave in dose, so the oncology decision is redundant;
  - the full-information oracle (greedy maximum feasible dosing) shows large headroom concentrated in tolerant
    patients;
  - patient-level toxicity information is the bottleneck: removing the tumour critic did not help, and a measured
    planner's belief was over-confident;
  - the published rule frontier is dominated by a tuned escalating rule;
  - the screening reversal is "TD3 kept improving, MASAC did not";
  - hierarchical budget allocation recreates the original problem.
- **Caveats:** exploratory on development patients; the oracle is approximate (not a proven bound); the planner is
  one simple estimator.

### S21 · External literature benchmark

- **Specification / literature / report:** [`external_benchmark_specification.md`](external_benchmark_specification.md)
  (pre-registered, commit `77ca78d`); [`external_benchmark_literature.md`](external_benchmark_literature.md);
  [`external_benchmark_report.md`](external_benchmark_report.md).
- **Code / data:** `src/oncorl/v2rl/contrib/extbench/`, `configs/extbench/`, `scripts/external_benchmark.sh`,
  `tests/test_extbench.py`; `results/studies/external_benchmark/`.
- **Cohorts:** training patients (training, tuning, priors, NTNOC library), validation 0–24 (selection), 25–99
  (screening), 100–199 (secondary), **new index 11** `external_benchmark_test` (one-shot held-out, freeze manifest
  `07ea924` + addendum `48a6707`).
- **Findings** (held-out, medium noise):
  - The frozen champion (LXn, DSN 3.76) operates below the pre-registered frontier, so its matched-toxicity claims are
    withheld.
  - On a post hoc extended frontier: LXn − RTD3 +0.158, − TD3 +0.144, − nominal OC +0.077, − NTNOC +0.065 (all called
    with Bonferroni m = 7). LXn − rule +0.041 and LXn − MCTS-T +0.066 are not established.
  - No competitor above LXn. Bayesian MCTS (common objective) sits on the rule frontier. The published grade objective
    is ultra-conservative (DSN 2.1, no tumour control).
  - Bayesian filtering halves next-course nadir prediction error. Recurrence adds nothing (RTD3 ≈ FF).
- **Caveats:** adaptations, not reproductions; MCTS on 100 held-out patients at a reduced planning budget; the support
  analysis is post hoc; Track B unfinished.

### S22 · Bayesian-informed lexicographic TD3

- **Specification / architecture / report:** [`bayes_lex_specification.md`](bayes_lex_specification.md)
  (pre-registered, commit `a10a823`); [`bayes_lex_architecture.md`](bayes_lex_architecture.md);
  [`bayes_lex_report.md`](bayes_lex_report.md).
- **Code / data:** `src/oncorl/v2rl/contrib/bayeslex/`, `configs/bayeslex/`, `scripts/bayes_lex.sh`,
  `tests/test_bayeslex.py`; `results/studies/bayes_lex/`.
- **Cohorts:** training patients (training; filter prior 500–749; rule tuning 0–199), validation 0–24 (selection),
  25–99 (development, frontier coverage), 100–199 (secondary), **new index 12** `bayes_lex_test` (one-shot test,
  freeze manifest `f119145`).
- **Findings** (test, medium noise, dense frontier; every arm inside its support):
  - Bayesian LexTD3 vs LexTD3: +0.014 adj (inconclusive, Bonferroni m = 4); raw TC +0.030 (not established); toxicity
    comparable (ΔDSN +0.24 d, ΔP(DSN > 10) −1 point).
  - More dose for tolerant patients (+45 mg/m², not established), protection of sensitive patients kept; tolerant
    patients still far below the rule's dosing.
  - Bayesian information helps standard TD3 more (+0.088 adj, not called; interaction −0.073).
  - With a frontier that reaches its toxicity, the champion is equivalent to tuned rules at matched toxicity (+0.002).
- **Caveats:** five seeds; the S21 filter (no rejuvenation, fixed noise sds, prior-level first-course prediction);
  one simulator; standard TD3 checkpoints under noise are early and low-dose in several seeds.

## Glossary

**Arm codes** (letters were reused across reports, so the run directory is the identifier):

| code | meaning | run directory |
|---|---|---|
| A1 | TD3, n = 1 | `results/v2rl/pilot/td3_clean_k10` |
| "B" (coordinated report) | hard-min MATD3, executed-dose critic | `results/v2rl/pilot/matd3-hard_min-exec_clean_k10` |
| C1 | sequential coordinated MATD3, n = 1 | `results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10` |
| A3 / C3 | TD3 / coordinated MATD3 with n = 3 | `results/v2rl/nstep_k10/td3-n3_clean_k10`, `.../matd3_seq-adj20-n3_clean_k10` |
| B1 (boundary report) | bounded coordinated MATD3 | `results/v2rl/bounded_k10/matd3_seqb-adj20_clean_k10` |
| A2 / C2 | TD3 / coordinated MATD3 with the structured critic | `results/v2rl/structured_critic/online/td3s_clean_k10`, `.../matd3_seqs-adj20_clean_k10` |
| D | tuned ANC-titration rule for κ = 10 | `tuned_titrate_k10` in `results/v2rl/study_k10/tuned_baselines.json` |

**Metrics:**

- **TC:** −log(SLD₁₈₉/SLD₀), using the true sum of lesion diameters.
- **DSN:** days with true ANC < 0.5 ×10⁹/L.
- **κ:** the research threshold on mean DSN (10 days in all RL studies); it is not a safety limit.
- **adj:** matched-toxicity tumour control. See [`integrity.md` §5](integrity.md#5-statistical-conventions-used-in-the-reports).
