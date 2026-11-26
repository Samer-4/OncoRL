# Lexicographic multi-agent dosing at κ = 10: experimental specification

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness.

- Study id: `lexmarl_k10`. Branch `research/lexicographic-multiagent`, started from `0153a24` (the completed
  `research/anc-first`; `main` = `origin/main` = `58022d8`, untouched).
- Written and committed before any experiment code. Later changes are listed in the report under "deviations".
- Code: `src/oncorl/v2rl/contrib/lexmarl/`. Configurations: `configs/lexmarl/`, `configs/studies/lexmarl_k10.yaml`.
  Outputs: `results/studies/lexmarl_k10/`. ANC-first code and results are reused read-only.

## 1. Questions

**Primary.** Does explicit multi-agent specialization, with a toxicity specialist that sets the patient's feasible
dose region and an oncology specialist that doses inside it, improve on single-agent lexicographic TD3 (LX) while
keeping patient-specific toxicity priority?

**Secondary.**
1. Was LX's earlier advantage due to the priority ordering, or to operating at a lower toxicity level?
2. Does training under observation noise recover the performance lost under noisy measurements?
3. Does specialization improve patient-level allocation, critic learning and toxicity management?

A null or negative answer is a valid outcome. Success criteria are fixed in §9 and are not changed after results.

## 2. Previous findings, re-verified against the artifacts

Verified from `results/studies/anc_first_k10/report/` (`contrasts.csv`, `arms.csv`, `patient_level.csv`,
`primary_bonferroni.csv`) on 2026-11-25:

- LX − rule on validation 100–199, clean, best.pt: **+0.121** [bootstrap +0.078, +0.171; seed-t +0.094, +0.148],
  called, Bonferroni-robust (98.75% t: +0.078, +0.163). PC − rule +0.070, not Bonferroni-robust.
- Mean DSN: LX 4.13, rule 6.94, original TD3 9.43. Share of patient-episodes with DSN > 10: LX 0.092, rule 0.230,
  TD3 0.342.
- **Medium noise, precisely:** LX − rule was *called* on the reporting patients (+0.044 [+0.008, +0.082]), but not on
  the confirmation patients (+0.012, inconclusive). Under the post-hoc dense or hindsight frontiers the reporting value
  is also inconclusive (+0.027, +0.026).
- Tumour critics at chance (balanced 0.45–0.49); tolerant patients under-dosed (657 against 800 mg/m² tolerated);
  prolonged neutropenia and nadirs below 0.2 slightly *higher* than the rule; fluctuation 16–17 mg/m².
- Neither LX nor PC met every diagnostic criterion: each has one seed flagged for critic overestimation, both on
  episode-249 checkpoints chosen by the historical selection rule.
- Every result is exploratory: validation patients 100–199 have been reused across studies (audit F7). Nothing in
  this study is independent confirmation either.

## 3. Fixed elements (unchanged from `docs/anc_first_k10_specification.md` §2)

- Environment, reward components, protocol: `configs/v2rl/pilot.yaml` (21-day visits, 7-day holds, horizon 168 days,
  outcome day 189, doses 0–100 mg/m², requests below 5 mg/m² are holds, mandatory hold if *measured* ANC < 1.5, lab
  draws on days 7 and 14, four ANC models).
- Endpoints: TC = −log(SLD₁₈₉/SLD₀); DSN = days of true ANC < 0.5 at 6-hour resolution; prolonged severe
  neutropenia = longest run > 7 days.
- TD3 hyper-parameters (historical): 256×256 networks, learning rates 3e-4, τ 0.005, target smoothing 0.2 / clip 0.5,
  policy delay 2, exploration 0.15, batch 256, buffer 200 000, gradient clip 10, 3000 episodes, 100 warm-up
  episodes, 2 updates per step, γ = 1 per 21-day cycle.
- Observation: the 27-feature `base` layout (measured labs, observed scans, the clinic's own dosing record). No
  feature is added. No agent or auxiliary model sees hidden simulator parameters, true or future ANC, future
  observations or patient identifiers; true quantities enter only as training labels (rewards, C_<t).
- Cohorts: training = train cohort 0 (`TrainSampler`); selection = validation 0–24 × 4 ANC models; reporting =
  validation 100–199 (primary) and 25–99 (confirmation). No new cohort index is allocated. The test cohort and the
  consumed audit cohort are not touched.
- Seeds 0–4 for every trained arm. All completed seeds are reported; none is replaced or excluded.
- Patient budget **B = 10 days** per patient-episode (B_w = 10/7 weeks).

**Notation.** o: 27-feature observation; o_X = shared + toxicity features (19); o_O = shared + oncology features (15).
r^T_t: tumour reward; c_t: severe weeks in the interval after decision t; C_<t = Σ_{k<t} c_k (true, label only).
P̂(o) ≥ 0: past-toxicity estimator (weeks). a_exec = 2d/100 − 1 for an executed request d (mg/m²).
D̂(o, a) = P̂(o) + max_i Q_Ci(o, a): predicted final patient DSN (weeks) if a is executed now and the policy
continues. All critics are evaluated on executed requests.

## 4. Evidence on the structure of the feasible set

The candidate coordination is "toxicity specialist sets a ceiling, oncology specialist doses below it". That is only
justified if the set of acceptable doses is a lower interval. Evidence collected before design (training patients and
the earlier probe only; no reporting-set simulation):

1. **Immediate toxicity is monotone in dose.** Training patients 0–49 × 4 ANC models (200 states at the 2nd
   administered dose of the tuned κ10 rule), doses 5–100 mg/m² in steps of 5: severe days in the next interval
   *never* decreased with dose (0 of 3,800 adjacent steps; mean 0.0, 0.94 and 3.64 days at 5, 50 and 100 mg/m²).
2. **Predicted total DSN under a reacting continuation is not monotone.** With the rule continuing, 3.3% of adjacent
   steps decreased total DSN by more than 0.25 day and 50% of states had at least one such decrease. In the earlier
   probe (seven policies continuing), a higher dose gave lower total DSN in 23–25% of material pairs. The reason is
   closed-loop: a higher dose now triggers holds or cuts later.

**Consequence for the design.** {a : D̂(o, a) ≤ B_w} need not be an interval, so a learned ceiling is *not* claimed to
be exact or safe. The ceiling is adopted as a deliberate, documented restriction to a downward-closed feasible set,
justified by (1): lowering the current dose never raises the current interval's toxicity, and every later dose is
re-gated by the toxicity specialist with the updated spent budget. The residual risk is measured: the share of
executed decisions whose own predicted D̂ exceeds B_w ("executed infeasibility"), and the realised patient-level
violation share.

## 5. Arms

| arm | label | formulation | trainer | observation noise in training | primary checkpoint |
|---|---|---|---|---|---|
| Control 1 | **K4** | original population-constrained TD3, κ = 4 (pooled λ on E[DSN] ≤ 4) | frozen `oncorl.v2rl.train` (chunked resume) | clean | historical rule (mean DSN ≤ 4) |
| Control 2 | **LX** | LX exactly as in `anc_first` (unchanged learner), retrained with snapshots | `lexmarl.train` | clean | patient-level rule (§7) |
| Arm A | **MA** | Lexicographic MATD3 (§6) | `lexmarl.train` | clean | patient-level rule |
| Attribution | **SDC** | single-agent decomposed control (§6.6) | `lexmarl.train` | clean | patient-level rule |
| Arm B | **LXn** | LX | `lexmarl.train` | mixture (§8) | patient-level rule |
| Arm C | **MAn** | Lexicographic MATD3 | `lexmarl.train` | mixture (§8) | patient-level rule |

Reused comparators (evaluation rows read unchanged): **D** tuned titration κ10 rule; **A1** original TD3 κ10;
**A2** structured TD3; **C1** coordinated MATD3 (`results/v2rl/structured_critic/online/eval`); **LXh** the
historical LX checkpoints with the historical selection rule (`results/studies/anc_first_k10/eval_parts/lex_k10`).

**Control 1 (K4).** Exactly the original TD3 algorithm and trainer (`oncorl.v2rl.learners.TD3Learner`,
`oncorl.v2rl.train`), with `reward.kappa_days = 4` and nothing else changed (`configs/lexmarl/td3_k4.yaml`). κ = 4
matches LX's realised mean DSN (4.13 on the reporting set; 2.6–4.9 on the selection set). The frozen trainer keeps
only best.pt and last.pt, so it is run in 250-episode chunks with its own bit-identical resume, and last.pt is copied
after each chunk. This adds no simulation and changes no computation.

**Control 2 (LX).** The ANC-first LX learner, imported unchanged, trained by the `lexmarl` trainer, which saves every
selection-point checkpoint. For clean training it must reproduce the historical `anc_first` runs bit for bit (gate
§12). It is therefore both a reproduction of LXh and the source of checkpoints for the patient-level rule.

## 6. Lexicographic MATD3

### 6.1 Agents, observations and decisions

| | toxicity specialist X | oncology specialist O |
|---|---|---|
| observes (actor) | o_X (19 features) | o_O (15 features) and X's ceiling c/100 |
| decides | ceiling c = 50(a_c + 1) ∈ (0, 100) mg/m², a_c = tanh(z_c) | fraction f = (a_f + 1)/2 ∈ (0, 1), a_f = tanh(z_f) |
| actor network | 19 → 256 → 256 → 1 | 16 → 256 → 256 → 1 |
| owns (centralised, full o) | toxicity critics Q_C1, Q_C2 (cost), P̂ | tumour critics Q_T1, Q_T2 (tumour reward) |
| objective | largest ceiling whose predicted final DSN stays within B | tumour control inside [0, c] |
| reward | none shared; X's critics learn c_t only | O's critics learn r^T_t only |

**Composition.** Executed request d = f·c, a_exec = f(a_c + 1) − 1. Then the environment's mandatory protocol (measured
ANC < 1.5 → hold; d < 5 mg/m² → hold), then the simulator. Hence d ≤ c always: O cannot override X. A ceiling below
5 mg/m² is a toxicity hold (X-hold); d < 5 ≤ c is an oncology hold (O-hold); both are logged separately from
mandatory holds. Critics are centralised (full o, executed request), actors decentralised (own partition), which is
the standard CTDE arrangement: at evaluation only the two actors run.

### 6.2 Critic targets (centralised, executed action only)

- Target actions with smoothing per agent (σ_t = 0.2/√2, clip 0.5/√2, so that the executed-dose perturbation at
  f ≈ 1, c ≈ 100 equals TD3's): a'_c = clip(tanh z'_c(o'_X) + ε_c, ±1); a'_f = clip(tanh z'_f(o'_O, (a'_c + 1)/2) + ε_f,
  ±1); a'_exec = ½(a'_f + 1)(a'_c + 1) − 1.
- y_T = r^T + γ^{Δt/21}(1 − done)·min_i Q'_Ti(o', a'_exec) (TD3 clipped double-Q).
- y_C = c + γ^{Δt/21}(1 − done)·max_i Q'_Ci(o', a'_exec) (pessimistic for a cost, as in LX).
- Both critic pairs value the same joint target policy. P̂ is regressed (MSE) on the realised C_<t, as in LX.

### 6.3 Actor objectives and their gradients

**X (feasibility-boundary tracking).** g_i = 1[D̂(o_i, a_c,i) > B_w], computed without gradient, with D̂ evaluated at
the ceiling (the question X answers is "would dosing at c keep the patient within budget?").

  L_X(θ_X) = (1/N) Σ_i (2g_i − 1)·a_c,i + w·mean(relu(|z_c| − 3)²)

  ∂L_X/∂θ_X = (1/N) Σ_i (2g_i − 1)(1 − tanh² z_c,i) ∂z_c,i/∂θ_X (+ penalty term).

The ceiling rises where it is predicted feasible and falls where it is not. The stable point in each state is a
down-crossing of D̂(o, ·) through B_w; with a monotone D̂ that is the boundary of the feasible interval, with a
non-monotone D̂ it is a local boundary (§4). Properties:
- the step never depends on ∂Q_C/∂a, so a flat or wrongly sloped toxicity critic (balanced accuracy only 0.55 earlier)
  cannot starve or reverse it;
- X does not minimise dose: it *raises* the ceiling wherever the budget allows, so its objective is the largest
  feasible treatment opportunity;
- if no dose is feasible (D̂ > B_w at every ceiling, e.g. a spent budget), c falls to its lower bound and the visit is
  an X-hold. This is the lexicographic fallback (minimum excess = hold under monotone immediate toxicity), measured
  as premature discontinuation (§10), not hidden.

**O (tumour ascent inside the feasible region).** With a_c from the current X actor, *detached*:

  L_O(θ_O) = −(1/N) Σ_i Q_T1(o_i, a_exec,i) + w·mean(relu(|z_f| − 3)²),  a_exec = ½(a_f + 1)(a_c + 1) − 1

  ∂L_O/∂θ_O = −(1/N) Σ_i ∂Q_T1/∂a|_{a_exec,i} · (c_i/100) · (1 − tanh² z_f,i) ∂z_f,i/∂θ_O (+ penalty term).

- No min, no clip in the composition: ∂d/∂f = c > 0 whenever a positive dose is allowed, so the hard-min plateau and
  the sequential absorbing clip of earlier MATD3 cannot occur.
- Where c ≈ 0 O has no decision freedom; such states are counted ("no-freedom share") and separated from starvation.
- Cross-gradients are exactly zero: ∂L_O/∂θ_X = 0 (a_c detached in O's input and in the composition) and ∂L_X/∂θ_O = 0.
- Separate Adam optimisers; one actor step per agent every policy-delay critic updates; soft target updates as TD3.
- Pre-activation bound 3 (w = 1) on both actors: the earlier shield arm showed that a ceiling- or fraction-type actor
  whose optimum lies on the action bound saturates tanh exactly (zero gradient). With the bound, c ∈ [0.25, 99.75].

### 6.4 Exploration and warm-up

- Learning episodes: ε_1, ε_2 ~ N(0, (0.15/√2)²) independently; a_c = clip(tanh z_c + ε_1, ±1); O observes the
  *actual* noisy ceiling: a_f = clip(tanh z_f(o_O, (a_c + 1)/2) + ε_2, ±1). The executed-dose standard deviation is
  7.5 mg/m² at f ≈ 1, c ≈ 100 (TD3: 7.5) and about 6 mg/m² elsewhere.
- Multiplicative composition with independent zero-mean noise is unbiased before clipping (E[f̃c̃] = fc), unlike the
  hard-min, whose expectation under independent noise lies below the minimum. Clipping at f = 1 or c = 100 biases
  training doses downwards exactly as clipping at 100 mg/m² does for TD3; the mean training-time gap between executed
  and deterministic requests is logged.
- Warm-up (episodes 0–99): a_c = 1 (c = 100, no learned decision) and a_f = u ~ U(−1, 1) from the same RNG call as
  TD3/LX, so d = 50(u + 1) has exactly the LX/TD3 warm-up distribution.

### 6.5 Historical MATD3 failures and how each is addressed

| failure | where seen | here |
|---|---|---|
| hard-min gradient starvation | hard-min MATD3 | no min: d = f·c, ∂d/∂f = c, X's step is critic-slope-free |
| phantom credit from unexecuted actions | raw-proposal critics | critics see only a_exec; proposals stored for diagnostics only |
| non-binding actor gradients | hard-min MATD3 | each specialist has its own objective, both always active (except O in no-freedom states, counted) |
| actor saturation | shield arm, F13 | pre-activation bound on both actors; saturation logged |
| sequential clipping | coordinated MATD3 (absorbing clip) | no additive clip; product of two open intervals |
| proposed/executed inconsistency | earlier audits | replay stores c, f, request, administered dose; hard assertion that the environment received d = f·c |
| downward bias from independent noise | hard-min MATD3 | multiplicative composition, unbiased before clipping; split noise σ/√2 |
| shared reward obscuring responsibilities | all earlier MATD3 | no shared scalar: X learns cost, O learns tumour reward |
| incorrect critic action derivatives | — | gradients derived above and tested by finite differences and isolation tests (§12) |

### 6.6 Single-agent decomposed control (SDC)

One network φ: o (27) → 362 → 362 → (z_c, z_f) with two linear heads, so one agent sees everything and decides both
quantities with shared parameters. Same composition, critics, targets, exploration, warm-up, pre-activation bound and
objectives as MA:

  L = L_X + L_O/ŝ_O + penalties, one Adam optimiser,

with ŝ_O an exponential moving average (rate 0.01) of mean |∂L_O,i/∂a_f| = mean |∂Q_T1/∂a · (a_c + 1)|, so that the two
objectives contribute comparable per-sample steps to the shared trunk (the same device LX uses). Actor parameters:
SDC 142,268; MA 141,570 (X 71,169 + O 70,401); LX 73,217. Critic set identical in all three (Q_T × 2, Q_C × 2, P̂).

### 6.7 Mathematical differences between MA and LX

| element | LX | MA |
|---|---|---|
| feasibility criterion | D̂(o, a) ≤ B_w, D̂ = P̂ + max Q_C | identical |
| where it is tested | at the executed action π(o) | at the ceiling c ≥ d |
| infeasible update | descend Q_C1 (slope-dependent, scale-normalised) | lower c by a unit-signed step (slope-free) |
| feasible update | ascend Q_T1 on d | raise c (unit-signed) and ascend Q_T1 on f inside [0, c] |
| no feasible dose | local descent of Q_C (typically towards a hold) | c → lower bound (hold) |
| actor observation | all 27 features | X: 19; O: 15 + c |
| actor parameters | 73,217 | 141,570 |
| critics, targets, γ, B, warm-up, experience, selection | — | identical |
| pre-activation bound | none (historical) | 3 |
| exploration | σ 0.15 on d | σ 0.15/√2 on each of c and f |

SDC differs from MA only in specialization (shared parameters, full observation, one optimiser); MA − SDC isolates
specialization, SDC − LX isolates the decomposition (ceiling/fraction objectives) together with capacity.

## 7. Checkpoint selection

Both rules are applied to every new arm; all checkpoints (every 250 episodes) are saved.

- **Historical rule (H).** Best mean TC among checkpoints with mean DSN ≤ κ on the selection episodes, otherwise the
  smallest violation (κ = 10; κ = 4 for K4). Recorded as best.pt by the trainers.
- **Patient-level rule (PLS), primary for every new arm except K4.** On the arm's selection episodes:
  1. exclude trivially safe checkpoints: requested holds > 25% of visits, or mean cumulative dose below 50% of the
     tuned κ10 rule's on the same selection episodes;
  2. patient-level feasibility as a chance constraint: share of patient-episodes with DSN > B at most α = 0.10;
  3. among feasible checkpoints, the highest mean TC (ties: the later checkpoint);
  4. if none is feasible, the smallest violation share (ties: smaller mean excess, then higher TC).
- α = 0.10 is fixed here. It is informed by LX's earlier reporting-set share (0.092) and lies well below the rule's
  (0.230); this is disclosed because the earlier value came from the reporting patients.
- Selection episodes are the historical selection patients under each arm's *training* observation condition: clean
  for clean-trained arms, the training mixture for noise-trained arms (§8).
- K4's primary checkpoint is its own historical rule (the original algorithm as specified); K4 under PLS is reported.
- Without retraining: PLS is applied to the logged selection metrics of the ANC-first runs; where the chosen
  checkpoint is best.pt or last.pt it can be evaluated, otherwise this is reported as unavailable. LX's retraining
  makes every LX checkpoint available.

## 8. Noise-aware training

- **Training distribution.** Each training episode's observation-noise level is drawn uniformly from the simulator's
  four supported levels {clean, low, medium, high} (`oncorl.v2rl.noise.NOISE_TABLE`; medium's scan error is the
  published Krishnan 2021 residual; the others are the simulator's proposed settings). The draw is stateless and
  deterministic: SeedSequence(entropy = seed, spawn_key = (31, episode)). The episode's noise realisation is the
  historical one (replicate keyed by seed and episode). The evaluation level (medium) is interior to the training
  range, and clean episodes keep clean competence.
- **Selection episodes for noise-trained arms.** Selection patient p ∈ 0–24 with ANC model index k ∈ 0–3 uses level
  [clean, low, medium, high][(p + k) mod 4] (25 episodes per level, balanced over ANC models).
- Same patients, initial weights and replay RNG as the clean-trained arm with the same seed; only observations differ.

## 9. Endpoints, contrasts, hypotheses and success criteria

**Primary endpoint.** adj = TC − F(DSN), F the polyline through the tuned titration rules κ5, κ10, κ15, κ20 evaluated on
the same patients and noise level. A difference is **called** only if the hierarchical bootstrap and the seed-level t
95% intervals both exclude zero; **equivalent** only if both lie within ±0.05; otherwise **inconclusive**. Seed
families (paired seeds): {A1, A2, K4} (same TD3 initialisation), {LX, LXh, LXn}, {MA, MAn and MA's counterfactual
variants}, {SDC and its variants}, C1.

**Views.** report/clean/PLS (V1), report/medium/PLS (V2), confirm/clean and confirm/medium (PLS), report clean and
medium at last.pt, report clean and medium with the historical rule.

**Primary contrasts (family of seven; Bonferroni sensitivity = seed-level t at 1 − 0.05/7).**

| id | contrast | view | question |
|---|---|---|---|
| P1 | LXh − K4 | report/clean, each arm's original selection | operating-point confound |
| P2 | MA − LX | V1 | multi-agent vs single-agent, clean |
| P3 | LXn − LX | V2 | noise-aware training, single agent |
| P4 | MAn − LXn | V2 | multi-agent beyond noise-aware training |
| P5 | MA − D | V1 | new architecture vs rule frontier |
| P6 | LXn − D | V2 | " |
| P7 | MAn − D | V2 | " |

**Key secondary.** MA − SDC (specialization), SDC − LX (decomposition + capacity), K4 − D, LX − K4 under PLS, P1 under
the dense and hindsight frontiers (method of the ANC-first post-hoc analysis, now pre-specified), MAn − MA and
LXn − LX on clean (cost of noise training), every primary contrast in every replication view, specialist
counterfactuals (§10), patient-level metric contrasts (§10).

**Hypotheses and decision rules.**

- **H1, operating point (Q1).** *Not explained by lower toxicity* if P1 is called positive. *Explained* if P1 is
  called negative or equivalent within ±0.05. Otherwise inconclusive. If |DSN(K4) − DSN(LXh)| > 1.5 days the frontier
  dependence is stated and the dense/hindsight sensitivity decides the wording.
- **H2, multi-agent specialization (primary).**
  - *Supported* only if all hold: (a) P2 called positive; (b) none of share DSN > B, mean excess, prolonged severe
    neutropenia, nadir < 0.2 is called worse for MA than LX (V1); (c) at least 4 of 5 MA seeds have adj above LX's mean
    seed adj (V1); (d) both specialists contribute: MA − MA[O := ceiling] and MA − MA[X := 100] each called positive
    on adj, or for X alternatively a called reduction of the violation share; (e) P4 not called negative.
  - *Strongly supported* if also MA − SDC is called positive and P2 is Bonferroni-robust.
  - *Not supported* if P2 is equivalent within ±0.05 or inconclusive; *refuted* if P2 is called negative.
  - Beating original TD3 or the rule is never sufficient.
- **H3, noise-aware training (Q5).** *Restored* if P3 and P6 are both called positive; *partly* if one is; *not
  restored* otherwise. The clean-observation cost (LXn − LX on V1) is reported.
- **H4, multi-agent robustness beyond noise training (Q6).** Supported if P4 is called positive.
- **H5, critic dose-effect learning (Q7).** For each MA/SDC/LXn/MAn critic, the balanced direction accuracy minus
  LX's corresponding critic, patient-cluster bootstrap 95% CI: improved if it excludes 0 upwards.
- **H6, severity and stability (Q8).** MA vs LX and LXn vs LX on prolonged severe neutropenia, nadir < 0.2 and mean
  |Δdose|: improved if called lower.
- **Foundation rule (Q10).** Among LX, LXn, MA, MAn and SDC: a multi-agent arm is preferred over its single-agent
  counterpart only if H2 (clean) or H4 (noise) is supported; otherwise the single-agent arm is preferred. The
  noise-trained version is preferred if H3 is at least partly met and LXn − LX on clean is not called negative. A seed
  flagged for non-finite values, zero- or maximum-dose collapse, actor saturation, vanishing specialist gradient or
  toxicity-specialist collapse disqualifies the arm; critic overestimation is reported but does not disqualify. If no
  arm qualifies, the report says so.

**Interpretation limits.** Exploratory, on reused validation patients. The selection rule α and several
architecture constants are design choices, not tuned on reporting patients. A Bonferroni-robust result is
"robust within this study", not confirmation.

## 10. Diagnostics, interventions and flags

**Logged per update-episode.** Critic losses, TD errors, twin gaps (Q_T, Q_C); P̂ error; per-actor loss, gradient norm,
pre-activation statistics and saturation; X's ceiling mean, infeasible share at the ceiling, ceiling saturation; O's
fraction mean, share f > 0.98 ("at ceiling"), share f < 0.05, ∂Q_T/∂a, no-freedom share; executed request; for SDC
ŝ_O.

**Per evaluation decision.** Ceiling, fraction, request, D̂ at the ceiling and at the executed request (executed
infeasibility), the critic-grid boundaries (largest grid dose with all lower grid doses feasible; largest feasible
grid dose) on 5–100 mg/m² in steps of 5, X-holds, O-holds, mandatory holds.

**Patient-level outcomes** (per patient × ANC model): share DSN > B, mean (DSN − B)⁺, DSN, prolonged severe
neutropenia, nadir < 0.2, ANC recovery (share of visits whose true pre-dose ANC is ≥ 1.5, and mandatory holds per
episode; the simulator's outcome record has no later ANC time point), cumulative dose and TC by sensitivity group (fixed-100 DSN:
tolerant 0, intermediate 0–15, sensitive ≥ 15), mean |Δdose|, requested and mandatory holds, premature discontinuation
(the policy holds every remaining decision from some visit with at least two dosing opportunities left).

**Specialist counterfactuals** (evaluation only, PLS checkpoints, report clean and medium, paired seeds):
MA[O := ceiling] (f ≡ 1), MA[X := 100] (no toxicity specialist), MA[X := rule] (the tuned κ10 titration dose as the
ceiling), and, clean only, MA[X := critic grid] (X's own critic boundary instead of its actor). The same for MAn;
SDC[O := ceiling].

**Critic probe.** As ANC-first §7: second administered dose, validation 100–149 × 4 ANC models, clean, d0 ± 10 and
± 20 mg/m² with the policy continuing; tumour critics against tumour return and toxicity critics against cost; LX,
LXn, MA, MAn, SDC at PLS checkpoints and K4's combined critic.

**Automatic flags** (per seed; never used to exclude a seed):

| flag | condition |
|---|---|
| zero-dose collapse | selected checkpoint's selection mean cumulative dose < 100 mg/m², or ≥ 50% of visits held on request |
| maximum-dose collapse | ≥ 90% of requests ≥ 99 mg/m² in the final 250 training episodes |
| actor saturation | mean share of \|a\| > 0.98 above 0.5 for any actor in the final 20% of updates |
| vanishing specialist gradient | any actor's gradient norm < 1e-7 in > 25% of late update-episodes |
| toxicity-specialist collapse | evaluation mean ceiling < 30 mg/m², or X-holds > 25% of decisions |
| oncology at ceiling | share of dosed decisions with f > 0.98 above 0.95 (a responsibility finding, not a defect) |
| premature budget exhaustion | premature discontinuation in > 20% of patient-episodes |
| excessive voluntary holds | requested holds > 25% of visits |
| critic overestimation | mean first-visit Q_T − realised tumour return > 0.1 |
| non-finite | hard stop |
| proposed/executed mismatch | hard assertion |

## 11. Experience and compute

Every trained arm uses 3000 training episodes, as TD3. P̂ and all critics learn from each arm's own replay. Selection
evaluations equal the historical count (12 × 100 episodes). Additional evaluation-only simulation (PLS evaluation of
K4's snapshots, rule on the selection sets, counterfactuals, probe) is counted and reported, as is wall time per run.
No arm uses counterfactual training simulation.

## 12. Correctness gates before full training

Automated tests (`tests/test_lexmarl.py`) and the existing suite:
- objective consistency: Σ r^T = TC, 7Σc = DSN; D̂ and the gate computed as specified;
- specialist observation isolation: X's output does not change when any non-X feature changes; O's output depends on
  o_O and c only; policies read only `env.observation("base")`;
- replay integrity and action semantics: d = f·c ≤ c, a_exec consistent, the environment receives d;
- gradients: finite-difference check of ∂L_O/∂θ_O and ∂L_X/∂θ_X; zero cross-gradients; critic losses leave actors
  unchanged; both actors receive non-zero gradients in a smoke run;
- feasible construction and protocol: d ∈ [0, c], mandatory holds still applied;
- checkpoint round trip, bit-identical resume, deterministic evaluation;
- noise: the training level draw and the selection mixture are deterministic and reproducible;
- regression: LX through `lexmarl.train` equals `anc_first.train` bit for bit (short run); the frozen trainer in
  chunks equals an uninterrupted run; the adapter reproduces stored original-TD3 evaluation rows exactly;
- a bounded 400-episode pre-launch run of MA and SDC (seed 99) checked against the flags of §10.

Defects found by the gates are fixed before full training and listed as deviations. From the start of full training,
arm definitions, hyper-parameters, selection rules and decision rules are frozen.

## Amendment A1 (pre-launch, 2026-11-26, before any full training)

Found by the §12 pre-launch run (MA and SDC, seed 99, 400 episodes; `results/studies/lexmarl_k10/prelaunch/`).

- **Observation.** No defect in the learners: no exactly-zero actor gradient, no pre-activation beyond 9, both
  specialists received gradients throughout. But the ceiling actor rested at its pre-activation bound in 47% (upper)
  and 13% (lower) of late updates, which is the correct optimum where every dose is feasible or none is.
- **Defect in the flag, not the learner.** The §10 "actor saturation" flag (share of |a| > 0.98) was written for the
  historical unbounded actors (exact tanh saturation, zero gradient; audit F13). With the bound 3, |a| can reach
  0.995 with a live gradient, so |a| > 0.98 cannot separate a bounded actor at its optimum from saturation.
- **Amendment.** Both versions are reported for every arm: (i) the flag as written; (ii) a bound-aware flag, the
  mean share of pre-activations more than one unit beyond the bound (|z| > 4) above 0.5 in the final 20% of updates,
  together with the unchanged vanishing-gradient flag. For the bounded actors (MA, MAn, SDC) the foundation rule's
  disqualification uses (ii); the result under (i) is stated next to it. Nothing else changes: arms,
  hyper-parameters, selection rules, contrasts and decision rules are as above.
- Also seen, not changed (training is only 400 of 3000 episodes): the deterministic selection policy held on
  request at 31% (MA) and 39% (SDC) of visits at episode 399 (LX's episode-249 checkpoints also held heavily before
  falling to 1–2%). The trivial-safety exclusion of §7 and the hold flags of §10 apply as written.
