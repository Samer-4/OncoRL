# External literature benchmark: report

> **Simulation only.** These are synthetic patients from published population models. Passing software tests is not
> clinical validity, and nothing here is a dosing recommendation.
>
> Branch `research/external-literature-benchmarking`, from `research/root-cause-investigation` at `6d792fc`.
> Specification `docs/research/external_benchmark_specification.md` was committed in `77ca78d` before any comparative
> result. Literature extraction is in `docs/research/external_benchmark_literature.md`. Outputs are in
> `results/studies/external_benchmark/`. Nothing was pushed, and `main` is untouched.

## 0. Executive summary

**Bottom line.**

- **Primary endpoint:** the pre-registered primary analysis cannot adjudicate LXn's superiority. On the held-out
  cohort, the frozen noise-aware lexicographic TD3 (LXn) operates at a lower toxicity (mean DSN 3.76 days) than any
  rule on the pre-registered frontier (lowest point 4.22 days). Its matched-toxicity score is therefore an
  extrapolation, and the protocol withholds claims from extrapolation.
- **Supported comparison:** a post hoc frontier extension (rules selected on training patients at κ = 3 and 3.5) puts
  LXn inside the common support. There, LXn exceeds:
  - standard TD3 by +0.144;
  - recurrent TD3 by +0.158;
  - Eastman's nominal open-loop optimal control by +0.077;
  - nearest-neighbour optimal control (NTNOC) by +0.065.

  All four calls survive the Bonferroni-adjusted two-interval rule. Against the optimised rule (+0.041) and the
  Maier-style Bayesian MCTS with the common objective (+0.066, 100 patients), the differences are positive but not
  significant after adjustment.
- **No competitor beat LXn** in any analysis.
- **LXn's character:** it is the most conservative arm. It has the lowest tumour control of all except MCTS-G (by
  0.09–0.24) and the lowest toxicity (P(DSN > 10) = 9.7% vs 31–43%). It under-doses tolerant patients, exactly as the
  root-cause study found.

| # | question | answer |
|---|---|---|
| 1 | Which published algorithms were reproduced or adapted? | None is an exact reproduction. **Faithful adaptations:** Maier et al. 2021 Bayesian data assimilation + MCTS, DA-RL Algorithm 1 (published grade objective MCTS-G and common objective MCTS-T; planning budget reduced); Kiram et al. 2026 recurrent TD3 (no official code; Ni et al. 2022 architecture defaults); Eastman et al. 2021 nominal and nearest-neighbour optimal control. **Not reconstructed:** Eastman's DDQN agent, Maier's MAP-, PK- and DA-only comparators. |
| 2 | Which experiments were completed? | Stage 1 smoke; Stage 2 tuning; full-scale RTD3 and FF (5 seeds × 3000 episodes); held-out cohort 11 at medium noise for every arm (MCTS-G, MCTS-T and the oracle on patients 0–99 only, D4); clean noise for LXn, TD3, RTD3, FF, the rule (frontier with 9 of 10 rules, D12) and the oracle (patients 0–99); validation for LXn, TD3, OC_N, OC_NN and the rule; the Bayesian-prediction diagnostic. **Unfinished:** MCTS clean / low / high; low / high for all arms; OC, FIXED100 and published-frontier clean shards; RTD3 / FF validation (3 of 5 seeds) and the patient-level-checkpoint sensitivity arms; the MCTS planning-budget curve; Track B (stopped after 15k of 50k steps). See D12–D13. |
| 3 | Did LXn outperform the published competitors at matched toxicity? | Pre-registered primary: **not adjudicable** (LXn outside common support; claims withheld). Post hoc supported analysis: **yes** against recurrent TD3, standard TD3 and both optimal-control adaptations; **not established** against Bayesian MCTS (common objective) or the optimised rule. Secondary, clean observations: LXn is inside the pre-registered support, and LXn − RTD3 +0.136 and LXn − TD3 +0.112 are called superior; LXn − RULE +0.022 [−0.003, 0.052] is inconclusive. Against MCTS-G, no matched-toxicity comparison is possible: it operates at DSN 2.1, outside even the extended support. |
| 4 | Statistically supported? | With the extended frontier, yes for TD3, RTD3, OC-N and OC-NN: Bonferroni-adjusted bootstrap and seed-t intervals both exclude 0, and all four |Δadj| ≥ 0.05 (the pre-registered practical margin). LXn − RULE: 95% intervals exclude 0 (bootstrap [0.015, 0.071], t [0.007, 0.078]) but the adjusted seed-t does not. The difference is not established at the confirmatory level. |
| 5 | Did any competitor outperform LXn? | **No.** No contrast was called in a competitor's favour. MCTS-T sits on the rule frontier (adj −0.015 [−0.044, 0.017]). |
| 6 | How did the optimised rule perform? | It defines the frontier (adj 0). It beats standard, recurrent and feed-forward TD3 (adj −0.103, −0.117, −0.094, all called inferior to the rule). It is marginally above both optimal-control adaptations (−0.036, −0.024) and level with MCTS-T. It reaches higher tumour control than LXn (0.383 vs 0.225) at more than twice the toxicity (DSN 8.17 vs 3.76). |
| 7 | Computational cost? | Per decision (held-out, under heavy machine load): rule 0.2 ms; TD3 0.7 ms; FF 0.6 ms; RTD3 1.3 ms; NTNOC 1.5 ms; LXn 3.2 ms; Bayesian MCTS **≈ 10 s** (1000-particle filter + 400 simulations; about 2 s unloaded). Training: LXn and TD3 about 25k transitions / 49k updates; RTD3 about 25.7k / 49.7k at 516k parameters (3.3 h under load) against 234k for FF (1.6 h). §8. |
| 8 | What did we learn about patient-specific toxicity inference? | The Maier particle filter **does** learn patient-specific toxicity: next-course nadir RMSE (log) falls from 1.02 (prior) to 0.51 (posterior), and to 0.21 by course 7; grade-4 Brier score 0.217 → 0.114. Better inference did not translate into better matched-toxicity dosing within MCTS's reduced budget and objective. Recurrence (RTD3 − FF, adj −0.024 [−0.074, 0.027]) extracted no useful history. |
| 9 | What limits stronger conclusions? | LXn's operating point lies below the pre-registered frontier; the supported comparison is post hoc. Five seeds limit the seed-t intervals. MCTS was evaluated on 100 held-out patients at a reduced planning budget. All results come from one simulator with no model misspecification for planners. Track B is unfinished. The machine was CPU- and memory-bound. |
| 10 | Next experiment? | Pre-register a frontier dense in the low-toxicity region (κ 2–5), and compare LXn and the measured-information planners at matched operating points: tune each to a common target DSN, rather than relying on frontier interpolation. Then combine the Maier posterior (which demonstrably improves toxicity prediction) with LXn's lexicographic gate. §11. |

### Comparison table

Held-out cohort 11, medium noise. adj is measured against the pre-registered TN frontier and, in parentheses, against
the post hoc extended frontier. Intervals are 95% hierarchical bootstrap.

| arm | label | seeds | TC | DSN | P(DSN > 10) | adj (pre-registered) | adj (extended) | in support | status |
|---|---|---|---|---|---|---|---|---|---|
| LXn | frozen champion | 5 | 0.225 [0.101, 0.340] | 3.76 [3.15, 4.39] | 0.097 | +0.070 [0.029, 0.156] | +0.041 [0.015, 0.071] | no (yes extended) | full scale |
| RULE | optimised rule | — | 0.383 [0.254, 0.510] | 8.17 [7.06, 9.45] | 0.309 | 0 | 0 | yes | full scale |
| TD3 | standard (Lagrangian) | 5 | 0.342 [0.206, 0.476] | 10.57 [8.81, 12.55] | 0.371 | −0.103 [−0.141, −0.073] | −0.103 | yes | full scale (reused frozen) |
| RTD3 | Kiram et al., adapted | 5 | 0.316 [0.181, 0.446] | 9.66 [8.19, 11.28] | 0.370 | −0.117 [−0.158, −0.068] | −0.117 | yes | full scale |
| FF | control of RTD3 | 5 | 0.338 [0.208, 0.469] | 9.61 [8.06, 11.31] | 0.348 | −0.094 [−0.120, −0.058] | −0.094 | yes | full scale |
| OC_N | Eastman nominal OC | — | 0.461 [0.326, 0.596] | 15.34 [13.14, 17.87] | 0.405 | −0.036 [−0.047, −0.026] | −0.036 | yes | full scale |
| OC_NN | Eastman NTNOC | — | 0.449 [0.318, 0.580] | 12.94 [11.19, 14.92] | 0.428 | −0.024 [−0.035, −0.015] | −0.024 | yes | full scale |
| MCTS_T | Maier DA-MCTS, common objective | planner seed 0 | 0.142 [−0.058, 0.326] | 6.40 [5.15, 7.81] | 0.272 | −0.015 [−0.044, 0.017] | −0.015 | yes | **100 patients** |
| MCTS_G | Maier DA-MCTS, published grade objective | planner seed 0 | −0.006 [−0.199, 0.168] | 2.11 [1.25, 3.13] | 0.072 | (+0.273, extrapolated) | (+0.010, extrapolated) | **no** | **100 patients** |
| ORACLE | privileged reference | — | 0.269 [0.073, 0.457] | 5.33 [4.62, 6.06] | 0.003 | +0.156 [+0.112, +0.254] | — | — | reference, 100 patients |

MCTS rows come from the paired 100-patient view (patients 0–99), in which the comparator rule has TC 0.215 at DSN
7.82 and LXn has TC 0.077 at DSN 3.61.

### Confirmatory family

LXn − X on adj, held-out medium noise, Bonferroni m = 7:

| contrast | Δadj, pre-registered frontier | adjusted bootstrap / t | pre-registered claim | Δadj, extended frontier (post hoc) | adjusted bootstrap / t | call |
|---|---|---|---|---|---|---|
| LXn − RULE | +0.070 | [0.016, 0.254] / [0.033, 0.107] | **withheld** (LXn extrapolated) | +0.041 | [0.005, 0.078] / [−0.022, 0.107] | inconclusive |
| LXn − TD3 | +0.173 | [0.107, 0.357] / [0.090, 0.253] | **withheld** | +0.144 | [0.091, 0.210] / [0.063, 0.225] | superior |
| LXn − RTD3 | +0.188 | [0.109, 0.367] / [0.075, 0.288] | **withheld** | +0.158 | [0.088, 0.229] / [0.053, 0.256] | superior |
| LXn − OC_N | +0.106 | [0.052, 0.289] / [0.069, 0.143] | **withheld** | +0.077 | [0.041, 0.118] / [0.014, 0.143] | superior |
| LXn − OC_NN | +0.094 | [0.038, 0.282] / [0.057, 0.131] | **withheld** | +0.065 | [0.028, 0.104] / [0.002, 0.131] | superior |
| LXn − MCTS_T (100 patients) | +0.159 | bootstrap unstable [−6.8, 10.3] / [0.091, 0.226] | **withheld** | +0.066 | [0.018, 0.128] / [−0.006, 0.141] | inconclusive |
| LXn − MCTS_G (100 patients) | −0.130 | unstable / [−0.197, −0.062] | **withheld** (both extrapolated) | +0.041 | [−0.004, 0.087] / [−0.031, 0.115] | withheld (MCTS-G outside extended support) |

**Raw outcomes.** LXn's tumour control is lower than every competitor's:

- RULE −0.158, TD3 −0.117, RTD3 −0.090, OC-N −0.236, OC-NN −0.224 (95% bootstrap intervals all below 0);
- its DSN is lower by 4.4–11.6 days.

Any matched-toxicity advantage is therefore about efficiency at low toxicity, not about more tumour control.

## 1. Question and scope

The question: does the frozen noise-aware lexicographic TD3 (LXn, the S17 foundation, unchanged since S17) achieve
better tumour control at comparable toxicity than chemotherapy optimisation algorithms from the literature, under equal
information, constraints and evaluation?

- **Track A** adapts the published methods to the unmodified OncoRL docetaxel simulator.
- **Track B** (exploratory) was to run recurrent TD3 in the published AhnChemoEnv.
## 2. What was benchmarked

| label | arm | provenance | label of fidelity |
|---|---|---|---|
| LXn | noise-aware lexicographic TD3 | frozen: `results/studies/lexmarl_k10/runs/lex_noise_k10`, patient-level checkpoints ep 2999 / 2499 / 2749 / 1499 / 1999 (SHA-256 prefixes 24970a2c, 8c819644, 3305b470, ba83812b, d66cf24f); config `configs/lexmarl/lex_noise_k10.yaml`; trained at commit of S17 | champion (unchanged) |
| TD3 | standard population-constrained (Lagrangian) TD3, clean training | frozen: `results/v2rl/pilot/td3_clean_k10`, `best.pt` | repository baseline (unchanged) |
| RULE | generalised ANC titration `T_s90_d30_u20_th1.5` | root-cause `TN` selection at κ = 10 (training patients 0–99) | strongest optimised rule (unchanged) |
| RTD3 | recurrent TD3 | Kiram et al. 2026 with Ni et al. 2022 architecture; Stage 2 winner C3 | faithful adaptation |
| FF | feed-forward control of RTD3 | identical code, `rnn = none` | control (added) |
| MCTS_G | Bayesian DA + MCTS, grade objective | Maier et al. 2021 DA-RL Algorithm 1 | faithful adaptation, reduced planning budget |
| MCTS_T | Bayesian DA + MCTS, common objective | same planner, TC − μ(DSN − 10)⁺ | adaptation of the objective |
| OC_N | nominal open-loop optimal control | Eastman et al. 2021 | faithful adaptation |
| OC_NN | nearest-neighbour trajectory optimal control (NTNOC) | Eastman et al. 2021 | faithful adaptation |
| ORACLE | full-information greedy maximum feasible dosing | root-cause oracle | privileged reference, never a competitor |

**No arm is an exact reproduction.** No official code exists for recurrent TD3 or for Eastman et al.; Maier et al.'s
MATLAB code targets a different drug and model and is incomplete (three called functions are missing).

## 3. Protocol as executed

The protocol is `docs/research/external_benchmark_specification.md`, committed in `77ca78d` before any comparative
result.

| item | value |
|---|---|
| simulator | unmodified `DosingEnv` (Ozawa PK, four Friberg-type ANC parameter sets, Krishnan tumour); every arm through the same evaluation harness (`extbench/evaluate.py`) |
| information | every deployable arm decides from `MeasuredView` or the champion's measured observation vector; planners know the simulator structure and the population distribution (disclosed); the oracle alone sees the true patient |
| constraints | identical (environment-enforced): dose range [0, 100], holds below 5 mg/m², mandatory ANC < 1.5 hold, 21-day courses or 7-day rechecks, labs on days 7 and 14, scans on days 63/126/189, horizon 168 days |
| noise | common random numbers keyed by patient × ANC model × calendar day (test `test_observation_noise_is_coupled_across_policies_with_different_schedules`) |
| training budget (learned) | 3000 episodes, 100 warm-up, 2 updates per transition, selection every 250 episodes on validation 0–24 × 4 ANC models (training-noise mixture); 5 seeds |
| planning budget | MCTS: M = 1000 particles, 400 simulations per decision, offline table of 10⁵ episodes |
| primary endpoint | adj = TC − F(DSN), F = TN rule frontier of the same episodes; held-out cohort 11, medium noise |
| statistics | canonical hierarchical bootstrap (2000 replicates) and seed-level t; Bonferroni m = 7; TOST ±0.05 |

## 4. Verification

- **Tests:**
  - `tests/test_extbench.py`: 18 tests;
  - the updated cohort and study tests;
  - the full repository suite (§13).
- **What the tests cover:**
  - patient sets equal the historical sets, are disjoint, and the held-out cohort is guarded by the freeze manifest;
  - the optimised rule's `DosingEnv` policy equals the frozen `ANCTitrate` (θ = 1) and the replica's rule (θ = 1.5)
    to 1e−12;
  - the benchmark statistics equal the canonical bootstrap and t interval, and the deterministic-arm treatment equals
    the canonical one-sample t against a fixed comparator;
  - the comparator has adj = 0 on its own frontier;
  - recurrent TD3: causality (future inputs cannot change past actions), step-wise acting equals the sequence pass,
    hidden-state reset, padding / masking / action shift, padded steps cannot change the loss, checkpoint round trip;
  - Maier filter: the posterior concentrates on the generating particle;
  - MCTS: decides from measured information only (source inspection), plans valid actions, records one decision per
    visit;
  - optimal control: the nominal plan is feasible for every nominal ANC model; NTNOC returns the library action at a
    library state;
  - the harness reproduces the stored champion evaluation (|ΔTC| < 1e−5, ΔDSN = 0);
  - the oracle respects its budget;
  - observation noise is coupled across schedules.
- **Stage 1 smoke** (`results/studies/external_benchmark/smoke/`): every arm on 2 development patients × 4 ANC models
  produced finite metrics, requests in range, valid doses, respected mandatory holds and the horizon.
## 5. Stage 2: screening on selection and development patients only

### 5.1 Recurrent TD3 configuration

Four configurations × seeds 0–1 × 1000 episodes, scored by the best historical selection score on the selection
episodes (validation 0–24 × 4 ANC models, training-noise mixture). Selection-episode TC is negative for every policy,
because these patients' tumours progress under any feasible schedule. Only the ranking matters.

| config | change from C0 | seed 0 best score (ep) | seed 1 best score (ep) | mean | selection DSN (s0 / s1) |
|---|---|---|---|---|---|
| C0 | — (Ni et al. defaults; exploration 0.1) | −0.547 (749) | −0.602 (249) | −0.575 | 9.55 / 6.54 |
| C1 | learning rate 1e-3 | −0.550 (999) | −0.729 (249) | −0.640 | 9.64 / 7.60 |
| C2 | GRU | −0.525 (499) | −0.666 (499) | −0.595 | 9.46 / 9.72 |
| **C3** | exploration 0.15 (the repository protocol value) | −0.522 (249) | −0.551 (499) | **−0.536** | 8.59 / 9.75 |

C3 won by the pre-registered rule. The feed-forward control uses C3 with `rnn = none`, untuned.

### 5.2 MCTS-T penalty μ

Measured on development patients 25–49 × 4 ANC models (100 episodes), medium noise, with the TN frontier of the same
episodes.

| μ | TC | DSN | P(DSN > 10) | adj | decision time (ms, under load) |
|---|---|---|---|---|---|
| **0.05** | 0.375 | 7.22 | 0.31 | **−0.054** | 5470 |
| 0.20 | 0.277 | 6.25 | 0.24 | −0.131 | 7924 |

μ = 0.05 was selected.

**Context on the same 100 development episodes:**

- The TN rules span TC 0.268–0.601 at DSN 4.57–16.24. The comparator `T_s90_d30_u20_th1.5` reaches TC 0.471 at DSN
  8.06.
- LXn (seeds 0–1) reaches TC 0.296 at DSN 3.96, below the frontier's lowest DSN.

**Not run:**

- The optional MCTS-G development screening was stopped after its first chunk had started. No decision depends on it,
  and it competed with training for CPU.
- The planning-budget curve (100 / 1000 simulations) was not run, for compute reasons (§12).

## 6. Stage 4: held-out cohort (primary)

Held-out cohort 11 `external_benchmark_test`: 200 patients drawn after the freeze, 0 exclusions, deviate hash
`3278219180ffc61e…`. Every arm is evaluated on patients × 4 ANC models, with medium observation noise. MCTS-G, MCTS-T
and the oracle use patients 0–99 only (D4).

### 6.1 Matched toxicity and common support

Figures: `report/figures/tradeoff_heldout_medium.png` and `forest_heldout_medium{,_extended}.png`.

- **Frontier range.** The pre-registered TN frontier spans mean DSN 4.22–16.79 days on the held-out episodes (4.35–15.93
  on patients 0–99).
- **LXn is below it.** LXn's mean DSN is 3.76 (seeds 3.09–4.29; three of five seeds lie below the lowest rule). Its
  pre-registered adj (+0.070) therefore rests on extrapolating the first frontier segment.
- **The extrapolation is unstable.** In the 100-patient view the bootstrap interval of LXn's pre-registered adj is
  [−0.61, 1.46]. Whenever resampling makes the two lowest rules nearly equal in DSN, the extrapolated slope explodes.
  This is exactly why the protocol withholds claims outside the support.
- **The post hoc extension.** It adds the rules that the same training-patient selection picks for κ = 3 and 3.5
  (`T_s50_d30_u20_th2`: TC 0.007 at DSN 2.93; `T_s50_d30_u20_th1.5`: TC 0.035 at DSN 3.91, both on patients 0–99).
  This extends the support below LXn, whose extended adj is +0.041 [0.015, 0.071] and in support.
- **MCTS-G remains outside.** At DSN 2.11 it is below even the extended range (2.93), so no matched-toxicity statement is
  made for it.

### 6.2 Arms

See the comparison table in §0. All learned scalar-objective arms (TD3, RTD3, FF) lie below the rule frontier:

| arm | adj | adj intervals (bootstrap / t) | P(DSN > 10) |
|---|---|---|---|
| TD3 | −0.103 | [−0.141, −0.073] / [−0.151, −0.052] | 0.35–0.37 |
| RTD3 | −0.117 | [−0.158, −0.068] / [−0.174, −0.049] | 0.35–0.37 |
| FF | −0.094 | [−0.120, −0.058] / [−0.133, −0.043] | 0.35–0.37 |

The two optimal-control adaptations dose aggressively, with the highest TC (0.46, 0.45) and the highest toxicity (DSN
15.3, 12.9). They sit slightly below the frontier (−0.036, −0.024). MCTS-T lies on the frontier.

### 6.3 Tail and severity metrics (held-out, medium)

| arm | P(DSN > 10) | mean excess days | DSN p90 | P(DSN > 20) | prolonged severe | ANC nadir mean / p10 | cum. dose (RDI) | requested holds |
|---|---|---|---|---|---|---|---|---|
| LXn | 0.097 | 0.38 | 10.0 | 0.007 | 0.066 | 0.77 / 0.063 | 463 (0.58) | 0.36 |
| RULE | 0.309 | 3.72 | 24.5 | 0.144 | 0.081 | 0.75 / 0.054 | 631 (0.79) | 0 |
| TD3 | 0.371 | 5.83 | 31.5 | 0.212 | 0.100 | 0.74 / 0.042 | 564 (0.70) | 0.32 |
| RTD3 | 0.370 | 4.90 | 27.8 | 0.180 | 0.102 | 0.75 / 0.041 | 541 (0.68) | 0.82 |
| FF | 0.348 | 4.98 | 28.5 | 0.186 | 0.092 | 0.76 / 0.045 | 543 (0.68) | 0.11 |
| OC_N | 0.405 | 10.27 | 45.6 | 0.319 | 0.125 | 0.69 / 0.035 | 655 (0.82) | 0 |
| OC_NN | 0.428 | 7.71 | 38.5 | 0.270 | 0.115 | 0.69 / 0.036 | 676 (0.85) | 0 |
| MCTS_T (100 patients) | 0.272 | 2.00 | 16.5 | 0.060 | 0.100 | 0.76 / 0.045 | 539 (0.67) | 0.75 |
| MCTS_G (100 patients) | 0.072 | 0.59 | 6.5 | 0.020 | 0.028 | 0.97 / 0.221 | 462 (0.58) | 0.31 |

LXn has the best tail profile of every arm except MCTS-G. MCTS-G achieves its profile by giving up tumour control
(TC −0.006, i.e. no net shrinkage), as its published neutropenia-grade objective intends: it targets nadir grades 1–3
and never sees the tumour.

### 6.4 Subgroups (held-out, medium; post hoc labels)

*Tolerant* means fixed 100 mg/m² keeps DSN ≤ 10, which holds for 45% of patient × ANC-model pairs.

| arm | tolerant: TC / DSN / dose | sensitive: TC / DSN / P(DSN > 10) / dose | TC by tumour-sensitivity tertile (low / mid / high) |
|---|---|---|---|
| LXn | 0.298 / 0.13 / 602 | 0.165 / 6.78 / 0.18 / 347 | 0.038 / 0.137 / 0.506 |
| RULE | 0.428 / 0.17 / 769 | 0.346 / 14.81 / 0.57 / 517 | 0.140 / 0.280 / 0.735 |
| TD3 | 0.313 / 0.18 / 621 | 0.366 / 19.21 / 0.68 / 516 | 0.089 / 0.229 / 0.714 |
| RTD3 | 0.291 / 0.14 / 603 | 0.336 / 17.56 / 0.68 / 489 | 0.081 / 0.209 / 0.663 |
| OC_NN | 0.462 / 0.37 / 784 | 0.438 / 23.39 / 0.78 / 587 | 0.175 / 0.340 / 0.839 |

**Tolerant patients are under-dosed by every learned arm.** LXn gives 602 mg/m² against the rule's 769 and NTNOC's 784,
and loses 0.13–0.16 TC relative to them at essentially zero toxicity. Every arm except LXn over-exposes sensitive
patients: 57–78% exceed 10 days against LXn's 18%. LXn's matched-toxicity advantage comes from protecting sensitive
patients; its main deficit is in tolerant patients.

## 7. Secondary conditions

### 7.1 Clean observations (held-out)

| arm | seeds | TC | DSN | P(DSN > 10) | adj (pre-registered) | in support | adj (extended) | in support (ext.) |
|---|---|---|---|---|---|---|---|---|
| LXn | 5 | 0.244 [0.116, 0.370] | 3.44 [2.90, 3.99] | 0.067 | +0.022 [-0.003, +0.052] | yes | +0.022 | yes |
| TD3 | 5 | 0.348 [0.214, 0.483] | 9.71 [8.05, 11.46] | 0.339 | -0.090 [-0.125, -0.060] | yes | -0.090 | yes |
| RTD3 | 5 | 0.317 [0.185, 0.443] | 9.21 [7.74, 10.80] | 0.353 | -0.113 [-0.154, -0.070] | yes | -0.113 | yes |
| FF | 5 | 0.343 [0.209, 0.473] | 8.97 [7.46, 10.56] | 0.326 | -0.084 [-0.109, -0.047] | yes | -0.084 | yes |
| RULE | 5 | 0.369 [0.240, 0.495] | 7.09 [6.02, 8.28] | 0.242 | -0.000 [-0.000, +0.000] | yes | -0.000 | yes |

LXn − X on the extended frontier (post hoc; Bonferroni m = 7): LXn-RULE +0.022 (95% bootstrap [-0.003, +0.052]; adjusted call: inconclusive); LXn-TD3 +0.112 (95% bootstrap [+0.076, +0.159]; adjusted call: superior); LXn-RTD3 +0.136 (95% bootstrap [+0.086, +0.185]; adjusted call: superior).

Secondary contrasts (pre-registered frontier, 95%): RTD3-FF -0.029 [-0.077, +0.015]; TD3-RULE -0.090 [-0.125, -0.060]; RTD3-RULE -0.113 [-0.154, -0.070]; FF-RULE -0.084 [-0.109, -0.047].

Clean held-out, 200 patients. MCTS arms were not run clean (D5).

### 7.2 Validation patients 100–199 (secondary; reused across studies; LXn was chosen on this partition)

**Medium noise:**

| arm | seeds | TC | DSN | P(DSN > 10) | adj (pre-registered) | in support | adj (extended) | in support (ext.) |
|---|---|---|---|---|---|---|---|---|
| LXn | 5 | 0.120 [-0.060, 0.287] | 3.93 [3.16, 4.69] | 0.105 | +0.052 [+0.024, +0.123] | no | +0.047 | yes |
| TD3 | 5 | 0.204 [0.014, 0.380] | 10.41 [8.12, 12.78] | 0.387 | -0.096 [-0.135, -0.063] | yes | -0.096 | yes |
| OC_N | 5 | 0.304 [0.114, 0.484] | 16.42 [12.92, 19.95] | 0.405 | -0.042 [-0.063, -0.025] | yes | -0.042 | yes |
| OC_NN | 5 | 0.312 [0.117, 0.493] | 13.23 [10.77, 15.68] | 0.440 | -0.013 [-0.020, -0.006] | yes | -0.013 | yes |
| RULE | 5 | 0.247 [0.061, 0.427] | 8.59 [6.96, 10.28] | 0.325 | +0.000 [-0.000, +0.000] | yes | +0.000 | yes |

LXn − X on the extended frontier (post hoc; Bonferroni m = 7): LXn-RULE +0.047 (95% bootstrap [+0.020, +0.070]; adjusted call: inconclusive); LXn-TD3 +0.143 (95% bootstrap [+0.098, +0.185]; adjusted call: superior); LXn-OC_N +0.089 (95% bootstrap [+0.057, +0.120]; adjusted call: superior); LXn-OC_NN +0.060 (95% bootstrap [+0.032, +0.085]; adjusted call: superior).

Secondary contrasts (pre-registered frontier, 95%): TD3-RULE -0.096 [-0.135, -0.063]; OC_N-RULE -0.042 [-0.063, -0.025]; OC_NN-RULE -0.013 [-0.020, -0.006].



**Clean:**

| arm | seeds | TC | DSN | P(DSN > 10) | adj (pre-registered) | in support | adj (extended) | in support (ext.) |
|---|---|---|---|---|---|---|---|---|
| LXn | 5 | 0.140 [-0.047, 0.314] | 3.56 [2.83, 4.29] | 0.053 | +0.028 [+0.002, +0.056] | yes | +0.028 | yes |
| TD3 | 5 | 0.215 [0.022, 0.393] | 9.43 [7.29, 11.60] | 0.343 | -0.078 [-0.108, -0.045] | yes | -0.078 | yes |
| OC_N | 5 | 0.304 [0.114, 0.484] | 16.41 [12.91, 19.95] | 0.405 | -0.045 [-0.066, -0.028] | no | -0.045 | no |
| OC_NN | 5 | 0.312 [0.120, 0.500] | 12.26 [9.93, 14.58] | 0.425 | -0.006 [-0.013, +0.002] | yes | -0.006 | yes |
| RULE | 5 | 0.240 [0.055, 0.416] | 7.39 [5.84, 8.94] | 0.258 | +0.000 [-0.000, +0.000] | yes | +0.000 | yes |

LXn − X on the extended frontier (post hoc; Bonferroni m = 7): LXn-RULE +0.028 (95% bootstrap [+0.002, +0.056]; adjusted call: inconclusive); LXn-TD3 +0.105 (95% bootstrap [+0.062, +0.149]; adjusted call: superior); LXn-OC_N +0.072 (95% bootstrap [+0.039, +0.111]; adjusted call: withheld (outside common toxicity support)); LXn-OC_NN +0.034 (95% bootstrap [+0.007, +0.063]; adjusted call: inconclusive).

Secondary contrasts (pre-registered frontier, 95%): TD3-RULE -0.078 [-0.108, -0.045]; OC_N-RULE -0.045 [-0.066, -0.028]; OC_NN-RULE -0.006 [-0.013, +0.002].


Validation results are secondary: LXn was selected as the foundation on this partition (S17), so they favour LXn by construction.

### 7.3 Robustness to observation noise and training-seed variability

- **Noise.** Low and high noise were not evaluated (D5). The clean-versus-medium comparison is in §7.1 and
  `report/figures/noise_heldout.png`.
- **LXn seeds** (held-out, medium; pre-registered frontier): adj 0.049–0.088; DSN 3.09–4.29; TC 0.188–0.282.
- **Other learned arms:**
  - TD3: −0.167 to −0.061;
  - RTD3: −0.178 to −0.041;
  - FF: −0.121 to −0.033 (`report/seeds_heldout_medium.csv`, `figures/seeds_heldout_medium.png`).
- **Spread versus effect.** Seed spread (about 0.04–0.14) is comparable to the effects of interest. This is why the
  seed-level t intervals, with df = 4, decide several calls.

## 8. Computational cost

| arm | training: episodes / transitions / gradient updates (mean per seed) | trainable parameters | training wall time per seed | decision latency (ms, held-out, under load) | other |
|---|---|---|---|---|---|
| LXn | 3000 / 25,351 / 49,008 (historical) | 373,126 (actor 73k; twin tumour and twin toxicity critics 294k; P̂ 6k) | 61 min (historical run) | 3.2 | — |
| TD3 | 3000 / 25,203 / 48,708 (historical) | 220,163 | 43 min (historical run) | 0.7 | — |
| RTD3 | 3000 / 25,691 / 49,684 | 515,939 (actor 200k, critic 316k) | 199 min (contended) | 1.3 | + Stage 2: 8 runs × 1000 episodes |
| FF | 3000 / 25,206 / 48,715 | 233,507 | 99 min (contended) | 0.6 | uses the RTD3 tuning |
| RULE | tuning on 100 training patients (root cause) | 5 rule parameters | — | 0.2 | — |
| OC_N | 1 nominal greedy optimisation (4 ANC models) | plan of 24 doses | 4 s | 0.02 | — |
| OC_NN | 1000 oracle trajectories (training patients) | 8011 library states | 21 min (4 workers) | 1.5 | — |
| MCTS_G / MCTS_T | offline UCT table: 10⁵ simulated episodes each (28 min, contended) | about 49k tree nodes × 17 actions | — | **≈ 10,000** (2,000 in the unloaded smoke test at 50 simulations) | per decision: 1000 particle propagations of one interval + 400 simulations to day 189 |
| ORACLE | per patient: greedy search over a 0.5 mg/m² grid (privileged) | — | about 5 s per episode | — | reference |

**Contention.** Wall times were measured on an 8-GB Apple M1 shared by up to 25 processes. Learned-arm training was
roughly 2–4× slower than when run alone, and the historical LXn/TD3 times come from their own (also parallel)
campaigns. Equal episodes did not mean equal compute: RTD3 cost about 2× FF per run, and MCTS costs about 10⁴× a
learned policy at decision time.

## 9. Root-cause analysis (why each algorithm performs as observed)

1. **Does Bayesian inference improve patient-specific toxicity prediction?** Yes, substantially.
   - Method (`report/da_prediction_summary_dev_medium.csv`): the Maier particle filter (M = 1000, unchanged from the
     MCTS arms) shadowed the optimised rule on 8 development patients × 4 ANC models (32 episodes, 256 predicted
     courses, medium noise). Its next-course nadir predictions were compared with the true patient's
     replica-simulated nadir, used for scoring only.

   | metric | prior | posterior |
   |---|---|---|
   | RMSE of log nadir, all courses | 1.02 | 0.51 |
   | RMSE, course 3 / 5 / 7 | 1.02 / 0.99 / 0.99 | 0.37 / 0.25 / 0.21 |
   | grade-4 Brier score | 0.217 | 0.114 |
   | grade accuracy | 0.30 | 0.63 (0.72 by course 7) |

   - Before any lab, the two are equal: course-1 RMSE is 1.10 vs 1.13.
   - The replica of the true patient tracked `DosingEnv` exactly in every episode (DSN match 32 / 32).
   - The inference layer that the root-cause study identified as the bottleneck therefore works when it is a proper
     Bayesian filter. The deficit lies in how the planners turn it into doses.
2. **Why did Bayesian MCTS not beat the rule or LXn?**
   - **Its objectives are not the evaluation objective.** The published grade objective rewards nadir grades 1–3
     regardless of tumour response. MCTS-G therefore becomes the most cautious arm (DSN 2.1, TC −0.006), which has no
     matched-toxicity meaning here. The common objective's soft penalty (μ = 0.05 per excess day) lets 27% of patients
     exceed 10 days: a population trade-off, not LXn's patient-level budget.
   - **The search is shallow.** Its search over grade-history states at 400 simulations per decision, against Maier's
     2500–4500, with a 10⁵-episode offline prior, discards most of the posterior's information. Tree nodes are keyed
     by coarse grades, and returns are noisy single-particle rollouts.
   - **Result.** It reached the rule frontier (adj −0.015), not beyond it.
3. **Does recurrent TD3 extract useful history?** No.
   - RTD3 − FF = −0.024 (95% bootstrap [−0.074, 0.027]; t [−0.089, 0.042]), and recurrence cost about 2.2× the
     parameters and 2× the training time.
   - The champion's base observation already summarises the measured history (last dose, course minimum ANC, trends).
     With rewards excluded (information parity), the LSTM adds no information beyond it.
   - Both RTD3 and FF lie 0.09–0.12 below the rule frontier, like standard TD3.
4. **Does LXn's advantage come from objective prioritisation or from better toxicity prediction?** Mostly
   prioritisation, plus the operating point it implies.
   - FF has the same feed-forward observation as LXn, the same noise-mixture training and the same budget, but a scalar
     Lagrangian objective. It lands at DSN 9.6 with adj −0.094. LXn, with the patient-level lexicographic budget, lands
     at DSN 3.8 with extended adj +0.041.
   - The objective, not the information or the architecture, separates them. LXn's gate makes it decline doses once
     its estimated patient budget is at risk, which cuts the sensitive-patient tail (P(DSN > 10) 18% vs 64% for FF
     among sensitive patients).
   - Its toxicity *prediction* is not better than the planners'. It under-doses tolerant patients (602 vs 769 mg/m²
     for the rule), the signature of conservative, not accurate, estimation.
5. **Do model-based methods benefit from mechanistic simulator knowledge?**
   - The planners have exact dynamics and the true population distribution; nothing else does. That advantage is large
     only when patient parameters are known: the privileged oracle reaches TC 0.269 at DSN 5.33 with P(DSN > 10) = 0.003 on held-out patients 0–99 (adj +0.156, against MCTS-T -0.015 and the rule 0).
   - With measured information, the same knowledge produced at best rule-level performance (MCTS-T, OC-NN). Knowledge
     of the simulator structure is not the bottleneck; turning noisy posteriors into doses is.
6. **Under-dosing and over-exposure.**
   - Every learned arm, and the rule, under-doses tolerant patients relative to NTNOC and the oracle.
   - Every arm except LXn and MCTS-G over-exposes sensitive patients: 57–78% exceed 10 days.
7. **Does any improvement remain after matching toxicity?**
   - For LXn against the scalar-objective learners and the optimal-control adaptations: yes, with the extended
     frontier (+0.065 to +0.158).
   - Against the rule and MCTS-T: a positive but not confirmatory margin (+0.041, +0.066).
8. **Are differences explained by compute?** No. The most expensive method (Bayesian MCTS, about 10⁴× the decision
   compute) is the weakest supported deployable arm after the scalar learners. The cheapest (the rule, 0.2 ms) defines
   the frontier. RTD3's extra parameters and training time bought nothing over FF.

## 10. Track B: AhnChemoEnv (exploratory, unfinished)

- **Built:** a recurrent TD3 for the pinned DTRGym `AhnChemoEnv-continuous-setting4` (`extbench/trackb.py`). It uses
  overlapping 32-step chunks, LSTM 128, and the reward input on (faithful) or off (parity).
- **Smoke test:** passed.
- **Runs:** reward input on/off × seeds 0–1 were launched twice: at 200k steps (the S0 protocol), then 50k steps. Both
  were stopped for compute, the second after 15k steps (5k learning updates), so Track A could finish.
- **Observation (preliminary; not evidence of final performance).** At that point all four runs had collapsed to zero
  dose: validation return 131.9 with 55% deaths, the no-treatment outcome on the validation patients. This is the
  failure mode S0 documented for feed-forward TD3 (19 of 25 runs collapsed right after warm-up).
- **Analytical finding.** In AhnChemoEnv the reward r = N/N₀ − T/T₀ − u is computed from the *hidden* normal-cell count
  N. A policy that receives r_{t−1} (as the preprint's recurrent TD3 does) can recover N/N₀ = r + T/T₀ + u from
  observed quantities, so the preprint's recurrent-versus-feed-forward comparison is confounded by an information
  channel the feed-forward agent lacks. The planned reward-input on/off comparison would measure that effect. It
  remains the recommended Track B experiment.
- **Not done:** no lexicographic mapping was trained, and no Track B number is combined with Track A.

## 11. Limitations and next experiment

**Limitations.**

1. **Support.**
   - LXn's operating point (DSN about 3.8) lies below the pre-registered frontier, so the primary endpoint withholds
     every LXn claim.
   - The supported comparison uses a post hoc extension. Its rules were chosen by the pre-registered selection rule on
     training patients and fixed before any held-out result, but the decision to add them was taken after seeing
     validation outcomes (D7).
2. **Power.**
   - Five training seeds give df = 4 seed-level intervals, which decide the LXn − RULE and LXn − MCTS-T calls.
   - MCTS was evaluated on 100 held-out patients.
3. **Fidelity.**
   - All literature methods are adaptations.
   - MCTS ran at about 10–15% of Maier's planning budget, and the offline table at 10% of its episodes.
   - Recurrent TD3's hyperparameters come from Ni et al., because the preprint reports none.
   - Eastman's objective was replaced by the OncoRL problem.
4. **One simulator.** Planners, learners and evaluation share one model family, with no misspecification for the
   planners. This flatters model-based methods. They still did not win.
5. **Unfinished:** MCTS under clean, low and high noise; low and high noise for all arms; the planning-budget curve;
   Track B.
6. **Compute environment.** Heavy contention on an 8-GB machine made wall times noisy. Latencies are relative, not
   absolute.

**Recommended next experiment (needs approval).**

1. **Matched operating points.**
   - Pre-register a dense low-toxicity frontier (κ ∈ {2, 2.5, 3, 3.5, 4, 5}, training patients only).
   - Tune every deployable method to a common patient-level target, e.g. P(DSN > 10) ≤ 10%: LXn's budget B, MCTS's
     penalty μ or chance constraint, and the rule's κ. Compare TC at equal violation rates instead of extrapolating.
2. **Posterior-gated LXn** (a new method, not a modification of the frozen champion). Feed the Maier posterior's
   predicted next-course nadir distribution into a lexicographic gate, which this study shows improves toxicity
   prediction 2–5×. The aim is to dose tolerant patients up to their budget. Benchmark it against frozen LXn, the
   rule, MCTS-T with a chance constraint, and the oracle.
3. **Track B:** finish the reward-input on/off recurrent TD3 comparison in AhnChemoEnv at the S0 budget (200k steps,
   5 seeds), to test whether the published recurrent gain is an information leak.

## 12. Deviations from the specification and from the brief (all decided before the affected results were seen)

| id | what | why | effect |
|---|---|---|---|
| D1 | The held-out test is the new cohort 11, not the ledger's `test` cohort (index 2) | Repository rule: RL code never builds cohort 2, and its use "needs explicit research approval" (`studies/validate.py`). Cohort 11 follows the one-shot audit-cohort precedent. Pre-registered (spec §6); a deviation only from the brief's wording "existing held-out split" | none on validity; cohort 2 remains sealed |
| D2 | Staged freeze: part A (`07ea924`) before RTD3/FF finished training; their checkpoint hashes in an addendum | compute: training was 2× slower than planned under contention. RTD3/FF configuration and checkpoint rule were frozen in part A; no held-out output was inspected before the addendum; code refuses their held-out evaluation without it | none expected; documented |
| D3 | MCTS-G development screening stopped after its first chunk; planning-budget curve not run | no decision depended on them; CPU | no MCTS budget-sensitivity evidence |
| D4 | **MCTS-G, MCTS-T and the oracle evaluated on held-out patients 0–99 (400 episodes), not 0–199** | at the observed rate (≈ 55 s per episode per worker under contention), 800 episodes per MCTS arm would not finish. Decided at 09:34 from chunk counts, before any held-out MCTS outcome was read | wider intervals for MCTS contrasts; contrasts are paired on the same 100 patients; the m = 7 family is unchanged |
| D5 | MCTS clean / low / high on held-out, and MCTS and the oracle on validation, not run | compute (pre-registered priority order) | MCTS robustness to noise unmeasured |
| D6 | Validation rows for LXn, TD3, the TN and published rules and FIXED100 reused from stored evaluations | spec §10 permits reuse after a bit-identity spot check: LXn (12 episodes) and TD3 (6 episodes) reproduce to CSV rounding with identical DSN; the rules to 1e−16 | none |
| D7 | **Post hoc:** an extended frontier adds the rules selected by the same training-patient rule at κ = 3 and 3.5 | on validation-medium, LXn's mean DSN (3.93) lies below the pre-registered frontier's lowest point, so its adj there is an extrapolation; the extension gives a supported comparison. Reported only as a sensitivity analysis; the primary decision uses the pre-registered frontier | interpretive only |
| D8 | Bayesian-prediction diagnostic: first run had a flawed prior baseline (uniform weights over the *resampled* particle set, which is itself a posterior); corrected with an independent, never-updated prior copy; flawed output kept in `logs/` | bug found on inspection | corrected numbers reported; 8 development patients (32 episodes) instead of 25, for compute |
| D9 | Track B not completed: launched at 200k steps (S0 protocol), relaunched at 50k steps, both stopped (the second after 15k steps) to finish Track A | compute | only the collapse observation and the analytical reward-leak finding are reported |
| D10 | Full repository test suite interrupted twice (memory pressure: swap 9.3 of 10 GB) and run at the end | machine has 8 GB RAM and 4 performance + 4 efficiency cores | none |
| D11 | Post-freeze code edits limited to `analysis.py`, `diagnostics.py`, `arms.py` (extension-rule constants only) and `__main__.py` (CLI aliases); the modules that define every frozen arm's behaviour are hash-identical to the part-A manifest (verified, §13) | reporting needs | none on arm behaviour |
| D12 | Clean held-out matched-toxicity analysis uses 9 of the 10 TN rules: the κ = 20 rule's clean shard did not finish before the 13:10 compute cutoff | compute (throughput collapsed under memory pressure) | the missing rule (DSN ≈ 16–17) does not enter the frontier at any clean arm's operating point (all ≤ 9.7 days), so point estimates are unaffected and bootstrap replicates only approximately |
| D13 | Not run at the cutoff: OC_N / OC_NN / FIXED100 / published-frontier clean shards; RTD3 and FF validation (RTD3 3 of 5 seeds, FF none); the patient-level-checkpoint sensitivity arms (RTD3pls, FFpls) | compute | RTD3 / FF validation and checkpoint-rule sensitivity unavailable; held-out results unaffected |

## 13. Files, commits and tests

**Commits** on `research/external-literature-benchmarking`, local only (not pushed):

| commit | content |
|---|---|
| `77ca78d` | specification (pre-registration); cohort 11 registered; benchmark tooling and tests |
| `6b0eff4` | literature extraction; master script; Stage 1 smoke; Stage 2 recurrent TD3 tuning |
| `954ea32` | Stage 2 choices; staged-freeze tooling; noise-coupling test |
| `07ea924` | held-out pre-registration part A |
| `6f5ca8e` | RTD3 / FF full-scale runs and checkpoint choices |
| `48a6707` | held-out pre-registration addendum |
| the results / report commit after `48a6707` (see `git log`) | results, report, figures, index / README, manifest |

**Created:**

- `docs/research/external_benchmark_{specification,literature,report}.md`
- `src/oncorl/v2rl/contrib/extbench/`: `__init__`, `__main__`, `analysis`, `arms`, `diagnostics`, `evaluate`, `mcts`,
  `optctrl`, `oracle`, `patients`, `rtd3`, `rules`, `stage2`, `stats`, `trackb`
- `configs/extbench/{rtd3,arms}.yaml`
- `scripts/external_benchmark.sh`
- `tests/test_extbench.py`
- `results/studies/external_benchmark/`:
  - README;
  - `smoke/`, `stage2/`, `runs/*` (configs, selection logs, choices, summaries), `heldout/` (freeze manifests),
    `report/` (tables and figures), `mcts/*.json`, `optctrl/nominal_plan_B10.npy`, `trackb/*/seed_*/validation.csv`;
  - `ARTIFACTS.sha256` (the gitignored raw rows, checkpoints, planner tables and library).

**Modified:**

- `src/oncorl/v2rl/cohorts.py` and `docs/research/cohort_ledger.md`: cohort 11 registered.
- `tests/test_v2rl_cohorts.py` and `tests/test_v2rl_studies.py`: next free index 12.
- `.gitignore`: benchmark raw outputs.
- `README.md` and `docs/research/index.md`: S21.

**Tests:**

- `tests/test_extbench.py`: 18 passed.
- Updated cohort and study tests: passed.
- Full suite: 1394 passed, 1 warning (1 h 25 min, run alongside the experiments); after the final analysis-code edits, tests/test_extbench.py plus the cohort and study tests were re-run (163 passed); 50 / 50 frozen arm specifications verified identical to the freeze manifests; ruff clean.
## 14. Reproduction

Environment: Python 3.10 virtual environment (`requirements-lock.txt`); PyTorch on CPU with one thread per process;
Numba for the replica and planner kernels; DTRGym 0.1.0 (pinned) for Track B. Hardware used: Apple M1 (4 performance
+ 4 efficiency cores), 8 GB RAM.

```bash
scripts/external_benchmark.sh tests          # benchmark gates
scripts/external_benchmark.sh smoke          # Stage 1
scripts/external_benchmark.sh construct      # MCTS offline tables, NTNOC library, nominal plan
scripts/external_benchmark.sh tune           # Stage 2: RTD3 C0-C3
scripts/external_benchmark.sh screen         # Stage 2: MCTS-T mu (development patients)
scripts/external_benchmark.sh stage2-select  # choices.json, rtd3_winner.yaml
scripts/external_benchmark.sh train          # RTD3 + FF, 5 seeds x 3000 episodes
scripts/external_benchmark.sh select         # patient-level checkpoint choice (sensitivity arms)
python -m oncorl.v2rl.contrib.extbench heldout-register    # part A (once)
python -m oncorl.v2rl.contrib.extbench heldout-addendum    # after RTD3 / FF training (once)
scripts/external_benchmark.sh heldout        # held-out evaluation (pre-registered order)
python -m oncorl.v2rl.contrib.extbench evaluate --arms MCTS_G,MCTS_T,ORACLE --set heldout --noise medium --n-patients 100
python -c "from oncorl.v2rl.contrib.extbench import analysis as A; A.import_validation()"   # stored validation rows
python -c "from oncorl.v2rl.contrib.extbench import diagnostics as D; D.run('dev','medium',8,2)"
python -m oncorl.v2rl.contrib.extbench trackb-train --reward-input {0,1} --seed {0,1} --total-steps 50000
python -m oncorl.v2rl.contrib.extbench trackb-eval
scripts/external_benchmark.sh analyze        # tables and figures in results/studies/external_benchmark/report
scripts/external_benchmark.sh manifest       # ARTIFACTS.sha256
```

The held-out cohort can be evaluated only once per registration. A re-run reproduces the stored shards bit for bit:
the policies are deterministic given their seed, and noise uses common random numbers.
