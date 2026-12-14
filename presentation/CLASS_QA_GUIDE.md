# Class Q&A guide

Concise, technically accurate answers to the questions a reinforcement learning faculty audience is most likely to
ask. Every number comes from `data/research.json` (frozen S22 and S21 tables, the frozen code and configuration) or
from the named report; `npm run verify:data` checks the key ones. The deck has 13 slides and no backups: point to
the related slide where one exists, and to the reports in `docs/research/` for detail.

Ground rules: say what we built, what we observed, what we can statistically establish, and what is future work,
and keep them apart. Simulation only; no clinical claims.

## Motivation and formulation

**1. Why RL instead of supervised learning?**
There are no labels of the optimal dose to learn from, and dosing is sequential: each dose changes the neutrophil and
tumor state the next decision faces, and its toxicity appears days later. RL optimizes the outcome of the whole
course from simulated interaction. Supervised learning can still personalize; in fact our Bayesian filter is a
model-based predictor, and the policy uses its predictions. Imitating the optimized rule would at best reproduce the
rule.

**2. Why TD3 instead of DQN, PPO, SAC or classical optimal control?**
The action is a continuous dose in [0, 100] mg/m², so DQN would need a discretization; TD3's deterministic policy
gives reproducible evaluation, and off-policy replay reuses expensive simulated episodes (Bayesian training took
about 4.3 hours per seed). Empirically: our screening study (S18) ran TD3, SAC, PPO, MASAC, MAPPO, MADDPG and MATD3;
at full scale (S19) lexicographic SAC and multi-agent SAC were both below lexicographic TD3 at matched toxicity
(−0.056 and −0.058, called). Classical optimal control needs the patient's model and parameters; nominal and
nearest-neighbor optimal control, adapted from Eastman et al. 2021, were below our earlier LexTD3 at matched toxicity
in S21 (post hoc).

**3. Why is this a POMDP?**
The simulator has a Markov state, but the agent cannot see it: it sees noisy, sometimes missing blood counts, scans
on fixed days, and its own dosing record. The patient's parameters (drug sensitivity, neutrophil model, tumor
growth) are never observed, so the same observation can come from patients who need different doses.

**4. What exactly are the hidden states and observations?** (slide 7; `src/oncorl/v2rl/env.py`)
Hidden: three PK compartment amounts and the tumor's drug exposure; the neutrophil chain (proliferating cells, three
transit compartments, circulating cells); lesion diameters; the resistance clock; accrued severe time; and the
patient's parameter vector, including which of four neutrophil models applies. Observed: measured ANC at every visit
(never missing) and on days 7 and 14 of a course (10% missing at medium noise, log-normal sd 0.20); scans on days 0,
63, 126 and 189 (5% missing, sd 0.205); the clinic's own doses and holds; the time.

**5. How do you generate virtual patient variability?**
Each patient is a seeded draw from published population models with between-patient (and between-course)
variability in the PK, neutrophil and tumor parameters. Each training episode pairs one of 1,000 unique training
patients with one of four published neutrophil parameter sets (4,000 combinations), and draws an observation-noise
level from clean, low, medium and high. The test cohort is 200 different patients under the four models.

**6. What makes the simulation pharmacologically grounded?** (slide 5; `docs/pharmacometric_v2.md`)
Every component is a published model with provenance-labelled parameters: Ozawa 2007 three-compartment docetaxel PK,
a Friberg-type neutrophil model with four published parameter sets (Hansson 2010, Friberg 2002, Kloft 2006, Ozawa
2007), and Krishnan 2021's lesion-level tumor model with resistance. The mandatory hold below 1.5 × 10⁹/L follows the
docetaxel label. It is numerically verified against an independent solver. It is **not** clinically validated: the
coupling of the published models through one dose record is our assumption, and the tumor model was fitted at a
single dose level, so its linear dose effect is an assumption too.

## The Bayesian filter and the features

**7. How does the particle filter work?** (slides 8 and 9; `docs/research/bayes_lex_architecture.md`)
Prior: 1,000 particles, 250 training patients × 4 neutrophil models, each with its full simulator state. Between
visits each particle is propagated by an exact simulator replica under the dose actually administered. Each measured
ANC and scan multiplies the weights by a log-normal likelihood (sd 0.20 and 0.205). When the effective sample size
falls below M/2 the particles are resampled multinomially. The 16 features are posterior expectations computed at
each visit. No neural network is trained by the filter, and it never identifies the true parameters.

**8. Why Bayesian estimation instead of an LSTM?**
Evidence from S21: an adapted recurrent TD3 (LSTM encoders following Ni et al. 2022) did no better than its
feed-forward twin (−0.024 at matched toxicity, not significant), so recurrence extracted no useful history beyond our
measured features, whereas the particle filter halved the next-course nadir prediction error (log RMSE 1.02 to
0.51). The filter also gives explicit uncertainty. The trade-off: it uses extra model access (the simulator's
structure and a population prior), which a real deployment would have to earn.

**9. How is partial observability handled?**
Twice. The 27 measured features already summarize the history (course minima, trends, previous-course minimum,
counts of low draws, missing-data flags). The 16 belief features add a posterior over who the patient is, including
predicted toxicity at reference doses and its uncertainty.

**10. What are all 43 features?** (slide 9; `src/oncorl/v2rl/env.py`, `bayeslex/belief.py`)
27 measured: 7 treatment-record (time, doses given, cumulative and last dose, days since dose, has dosed, last visit
was a hold), 8 tumor (relative scan size, trend, nadir, timing, scan count, missing scan, baseline size), 12 neutrophil
(visit count, relative count, below-hold flag, course minimum, low-draw counts, missing share, previous-course minimum,
trend, courses with severe draws, baseline). 16 belief: predicted next-course nadir at 25/50/75/100 mg/m² (4),
predicted severe days at those doses (4), nadir uncertainty at 100 (1), sensitivity mean and sd (2), P(tolerates 100
mg/m² every visit within 10 days) (1), expected tumor control under that schedule (1), estimated accrued days and
remaining budget (2), effective particle diversity (1).

## Objective and learning

**11. How are rewards and toxicity costs formulated?**
Per transition, from the true simulator state (training signals, never actor inputs): tumor reward
r_T = −(ln SLD(t+1) − ln SLD(t)), which sums to the tumor-control score −ln(SLD₁₈₉/SLD₀); toxicity cost c = severe
days in the interval ÷ 7 (weeks); γ = 1 (finite horizon, fixed outcome day 189). Standard TD3 maximizes r_T − λc with
one pooled Lagrange multiplier updated to keep mean severe days at or below 10. Lexicographic TD3 keeps the two
signals in separate critics.

**12. How does the lexicographic gate work?** (slide 9; `anc_first/learner.py`)
P̂(s) estimates the severe days already accrued (trained on the true past days; training only). The predicted total
is P̂(s) + max(Q_C1, Q_C2)(s, μφ(s)). If it exceeds B = 10 days, the actor's loss descends Q_C1; otherwise it ascends
Q_T1; each gradient is normalized by a running mean of |∂Q/∂a| (rate 0.01). The max is used for the toxicity target
and the gate, the pessimistic choice for a cost.

**13. Why a 10-day toxicity budget?**
It is the threshold from our reward-design study, which swept 5, 10, 15 and 20 days (values bracketing reference
schedules: a fixed 55 mg/m² gives about 4 to 10 days, a fixed 100 mg/m² about 13 to 31), used as the population
constraint in the early studies and then moved to the individual patient. Using the same number isolated the level
at which the constraint applies.

**14. Is that budget clinically established?**
No. It is a research value judgement over a 189-day course, not a clinical limit. Clinical practice grades neutropenia
(grade 4 = ANC below 0.5 × 10⁹/L) but does not define a budget of severe days.

**15. Does lexicographic optimization guarantee safety?**
No. It is a training objective built on learned critics and a learned P̂; there is no gate at evaluation and no
formal constraint-satisfaction or lexicographic-optimality guarantee. On the test cohort 7.55% of cases still exceeded
the budget. The only hard rule at evaluation is the protocol hold.

**16. How does your architecture differ from conventional TD3?**
Same TD3 machinery (twin critics, target smoothing, delayed actor, soft targets, same hyperparameters). Differences:
two critic pairs (tumor with a min target, toxicity with a max target), a past-toxicity estimator, a gated and
normalized actor loss instead of a scalar reward, a 43-dimensional input with 16 belief features, noise-mixture
training, and a patient-level checkpoint rule.

**17. What happens during evaluation versus training?**
Training: exploration noise (σ 0.15), replay, critic and P̂ updates, the gate, leave-one-out prior. Evaluation: the
actor's weights are frozen and deterministic; no critics, no gate, no exploration; the belief still updates at every
visit; the protocol hold still applies; all methods see the same patients and noise draws.

**18. How do you prevent hidden-state leakage?**
The actor's inputs are measured-only. The belief reads a measured-only view (measurements dated on or before the
visit, executed doses), refuses later measurements, and repeats its last features on the terminal transition. Tests
replace the patient-individualization functions with functions that raise, and the tracker still runs. In training,
a patient who is in the prior has its particles excluded. The true state appears only in the rewards and in P̂'s
training target. The test cohort was drawn after a freeze manifest hashed every checkpoint.

**19. How did you select checkpoints?** (`docs/research/bayes_lex_specification.md` §6)
A snapshot every 250 episodes, evaluated on 25 validation patients × 4 models. Lexicographic arms use the
patient-level rule fixed in advance: exclude trivially safe checkpoints, then take the highest tumor control with at
most 10% of cases over budget (all five Bayesian LexTD3 picks were feasible). Standard TD3 arms keep their historical
rule (highest tumor control with mean severe days at most 10). The other rule is reported as a sensitivity analysis.

## Results and statistics

**20. What are the ablation results?** (slide 11 summarizes them)
Test cohort, medium noise. Standard TD3: TC 0.266, 8.93 severe days, 33.65% over budget.
Bayesian TD3: 0.321, 8.34, 32.88%. LexTD3: 0.220, 3.71, 8.58%. Bayesian LexTD3: 0.251, 3.95, 7.55%.
Optimized rule: 0.364, 8.35, 30.25%.

**21. Did adding Bayesian inference significantly improve performance?**
No. Bayesian LexTD3 − LexTD3 at matched toxicity: +0.014, Bonferroni-adjusted interval [−0.027, +0.060],
inconclusive. Raw tumor control +0.030 [−0.020, +0.075], not established; toxicity comparable by the pre-registered
criterion (+0.24 days). The belief helped standard TD3 more (+0.088, not established after correction), and that gain
depends on the checkpoint rule.

**22. Why does your method achieve lower tumor control?**
It gives less drug: 496 vs 632 mg/m² on average. The gate shifts training toward reducing toxicity whenever a
patient's predicted total exceeds the budget, the toxicity critics are pessimistic, and the first-course belief is at
prior level. Tolerant patients are under-dosed relative to the rule (650 vs 766 mg/m²; TC 0.41 vs 0.50).

**23. Why compare methods at matched toxicity?**
Tumor control increases with dose, so any method can buy tumor control with toxicity. Raw comparisons mix the
operating point with efficiency. We compare each method's tumor control with the frontier of tuned rules at the same
severe-day level: adj = TC − F(DSN), F built from 675 rules tuned on training patients.

**24. Does your method outperform optimized dosing rules?**
Not established. It had 53% fewer mean severe days (3.95 vs 8.35) and 7.55% vs 30.25% over budget, but lower tumor
control (0.251 vs 0.364). At matched toxicity: +0.016, inconclusive; LexTD3 is equivalent to the rules within ±0.05.
It is a different, safer operating point, not a better frontier.

**25. How reliable are the statistical conclusions?**
Pre-registered design and analysis (commit a10a823); one-shot test cohort drawn after the freeze manifest (f119145);
hierarchical bootstrap over patients and seeds (2,000 replicates) plus a seed-level t interval, and a call needs both;
Bonferroni m = 4 for the confirmatory family. Limits: five seeds per method (wide seed-level intervals), one
simulator whose population model also supplies the belief's prior, secondary analyses unadjusted, and the
susceptible-subgroup result is exploratory.

**26. What are the limitations of the published-method comparisons?**
S21 is a separate cohort with our earlier LexTD3. The methods were adapted, not reproduced (no official code for
two of the three papers). Tree search ran on 100 of 200 patients with 400 simulations per decision versus 2,500 to
4,500 published. The pre-registered frontier did not reach LexTD3's toxicity, so its claims were withheld; the calls
come from a post hoc extended frontier. Planners knew the simulator's structure.

**27. How could the research be clinically validated?**
Future work, in order: calibrate and externally validate the coupled PK/PD simulator against patient-level trial or
registry data; model what we omit (G-CSF, febrile neutropenia, dose delays, other toxicities); evaluate policies
retrospectively with off-policy evaluation on observational data; review with oncologists; only then consider a
prospective, ethically approved study. Nothing here supports clinical use today.

## Quick facts

- Severe neutropenia: ANC below 0.5 × 10⁹/L (our metric). Febrile neutropenia: low neutrophils with fever (not modeled).
- Clinical statistic: about 2.6% in-hospital mortality among US breast-cancer hospitalizations for febrile
  neutropenia, 2009 to 2011 (Pathak et al., Support Care Cancer 2015).
- G-CSF: recommended as prophylaxis when febrile-neutropenia risk is about 20% or higher (ASCO guideline, Smith et al.
  2015); bone pain is its most relevant adverse effect (Lambertini et al. 2014). We don't model it and claim nothing
  about it.
- Counts: 1,000 unique training patients; 4,000 patient-model combinations; 3,000 episodes per run; 5 seeds; 25
  validation patients; 200 test patients (800 configurations); prior 1,000 particles = 250 patients × 4 models.
