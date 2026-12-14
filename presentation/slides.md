---
theme: default
title: 'OncoRL: Learning to Personalize Chemotherapy Dosing'
info: |
  CS5180 Reinforcement Learning final presentation. Samer Ahmed and Akashdeep Madhusudhan,
  Khoury College of Computer Sciences, Northeastern University. Faculty advisor: Prof. Yifan Hu.
  Research simulation only. Every research number is read from data/research.json (see README).
author: Samer Ahmed and Akashdeep Madhusudhan
favicon: /favicon.svg
colorSchema: light
canvasWidth: 1280
aspectRatio: 16/9
routerMode: hash
transition: fade
download: false
record: false
monaco: false
selectable: false
contextMenu: false
drawings:
  enabled: false
fonts:
  provider: none
  sans: Atkinson Hyperlegible Next
  local: Atkinson Hyperlegible Next
duration: 13min
timer: countdown
defaults:
  layout: stage
layout: stage
clicks: 1
full: true
section: Project
---

<TitleSlide />

<!--
⏱ 0:20 · total 0:20 · SAMER · title slide

Hi everyone, I'm Samer, this is Akash, and this is OncoRL: learning to personalize chemotherapy dosing. Our question: can reinforcement learning learn dosing strategies that balance tumor control against toxicity?

[click] (status marks) Up front: this is simulation research, built on published pharmacology and never tested clinically.

→ Transition: To keep the problem well defined, we fixed one cancer and one drug.
-->

---
clicks: 3
section: Focus
kicker: Our clinical focus
heading: One cancer. One drug.
badge: concept
---

<ClinicalFocus />

<!--
⏱ 0:20 · total 0:40 · SAMER · illustration

[click] (the cancer spreads) We focus on HER2-negative metastatic breast cancer,

[click] (the infusion) treated with docetaxel, a standard chemotherapy whose main dose-limiting toxicity is neutropenia.

[click] (why so narrow) Why so narrow? Published models exist for docetaxel's pharmacokinetics, its effect on neutrophils and tumor response, so every part of our simulator rests on published work.

(If asked: the tumor model was fitted on the docetaxel arm of the AVADO trial at 100 mg/m² every three weeks; for one of the four neutrophil parameter sets the HER2 status of the source trial is not reported.)

→ Transition: So what makes dosing hard?
-->

---
clicks: 3
section: Problem
kicker: The clinical dosing problem
heading: Same dose, different patients
badge: mixed
badgeText: Illustration + published statistic
source: 'Statistic: Pathak R et al., Support Care Cancer 2015;23:615-7'
---

<ClinicalProblem />

<!--
⏱ 0:35 · total 1:15 · SAMER · illustration + one published statistic

Oncologists already personalize: a protocol, adjusted by blood counts, scans, earlier responses and judgment.

[click] (dose dial) Too little drug and the tumor isn't controlled; too much and neutrophils, the cells that fight infection, are suppressed.

[click] (two patients) And the same dose can be fine for one patient and cause severe neutropenia in another.

[click] (definitions) Severe neutropenia, a count below 0.5 × 10⁹ per liter, is what we measure. Febrile neutropenia adds fever and is an emergency we don't model. A US study of breast-cancer hospitalizations for febrile neutropenia reported about 2.6% in-hospital mortality.

(Skip if behind: supportive drugs such as G-CSF lower febrile-neutropenia risk in high-risk regimens, but have side effects, most often bone pain, and costs. We don't model them and make no claim about them.)

Source: Pathak et al., Support Care Cancer 2015 (US Nationwide Inpatient Sample, 2009 to 2011). Kuderer 2006 also has a 2.6% figure, but for patients without major comorbidities across all cancers; don't mix them.

→ Transition: Why is this a reinforcement learning problem, not just prediction?
-->

---
clicks: 3
section: Why RL
kicker: Why reinforcement learning?
heading: The best dose now may not be the best course
badge: concept
badgeText: Conceptual illustration, not simulated data
---

<WhyRL />

<!--
⏱ 0:30 · total 1:45 · SAMER · conceptual illustration, not data

A conceptual picture, not data.

[click] (course A) Course A starts aggressively: fast shrinkage, but a deep neutrophil dip, a hold at the next visit, and lower doses afterwards.

[click] (course B) Course B starts moderately and ends ahead on day 189.

[click] (message) The best immediate decision isn't always the best long-term one. Each dose changes the next state, consequences are delayed, and there are no labels of the optimal dose. So we learn a policy from simulated interaction that maximizes the whole course.

(Skip if behind: we're not saying supervised or model-based methods can't personalize; RL matches the sequential structure, and we compared against optimal control in S21.)

Likely question, why not supervised learning: no labels of optimal doses exist, and a one-step predictor ignores what a dose does to later decisions.

→ Transition: To learn from interaction, we need a patient to interact with.
-->

---
clicks: 4
section: Simulator
kicker: Building the virtual patient
heading: Three published models, one simulator
badge: mixed
badgeText: Illustration + published model equations
footLeft: 'Research simulation only.'
source: 'Published models: Ozawa 2007 · Friberg 2002 · Kloft 2006 · Hansson 2010 · Krishnan 2021'
---

<VirtualPatientPKPD />

<!--
⏱ 0:25 · total 2:10 · SAMER · curve shapes illustrative; equations are the implemented model structures

Our virtual patient couples three published models.

[click] (equations) The equations at the bottom are the implemented model structures.

[click] (PK) Pharmacokinetics, Ozawa 2007: how docetaxel distributes and is eliminated.

[click] (PD) Two pharmacodynamic processes: a Friberg-type neutrophil chain with four published parameter sets, and Krishnan's tumor model, with resistance that weakens later courses.

[click] (coupling) Coupling them is our assumption: the simulator is numerically verified, not clinically validated.

(Full equations: backup 2. The four neutrophil parameter sets disagree with each other, so we train across all four.)

→ Transition: One patient is not enough.
-->

---
clicks: 3
section: Population
kicker: Creating the virtual patient population
heading: From one patient to many
badge: mixed
badgeText: Illustration + actual cohort sizes
source: 'Counts: cohort ledger, configs/v2rl/pilot.yaml, S22 specification §7, via data/research.json'
---

<PatientPopulation />

<!--
⏱ 0:25 · total 2:35 · SAMER · figures illustrative; counts are real

[click] (dials) We vary drug processing, tumor response and neutropenia susceptibility,

[click] (crowd) giving a population with genuinely different responses.

[click] (split) We train on 1,000 unique virtual training patients, each with one of four neutrophil models: 4,000 patient-model combinations, 3,000 episodes per run, five seeds per method. 25 other patients select checkpoints. The final test uses 200 virtual patients never seen in training: 800 configurations, evaluated once.

(Seeds, episodes and neutrophil models are not extra patients: 800 configurations are 200 patients.)

→ Transition: Now we can state the RL problem precisely.
-->

---
clicks: 4
section: POMDP
kicker: Formulating the RL problem
heading: A partially observable decision problem
badge: actual
badgeText: As implemented in the environment
source: 'src/oncorl/v2rl/env.py · configs/v2rl/pilot.yaml'
---

<POMDPFormulation />

<!--
⏱ 0:50 · total 3:25 · SAMER · as implemented (env.py, pilot.yaml)

[click] (state vs observation) The simulator's state, drug amounts, neutrophil chain, tumor and patient parameters, is hidden. The agent sees noisy, partly missing blood counts, scans on fixed days and its own dosing record. So it's a POMDP.

[click] (action, protocol) The actor requests a continuous dose from 0 to 100 mg/m². The protocol holds it if the measured count is below 1.5 or the request is under 5, so requested and administered doses differ.

[click] (transition) A dose advances 21 days, a hold 7. Everyone is scored on day 189. Training signals come from the true state: tumor shrinkage and severe days, undiscounted.

[click] (thresholds) Keep three numbers apart: 0.5 defines severe neutropenia, 1.5 is the protocol hold, and 10 days is our research budget, not a clinical standard.

(Skip if behind: decisions run until day 168; the final transition runs untreated to day 189 so every episode is scored on the same day.)

Likely question, is it really Markov: the simulator's full state is; the observation is not, which is why we add a belief (slide 10).

→ Transition: We didn't start here; it took a series of studies.
-->

---
clicks: 3
section: Journey
kicker: Our research journey
heading: How we arrived at the final architecture
badge: actual
badgeText: Documented study verdicts
source: 'docs/research/index.md (23 studies, S0 to S22) and each study report'
---

<ResearchJourney />

<!--
⏱ 0:30 · total 3:55 · SAMER · documented verdicts (docs/research/index.md)

[click] (stages 1, 2) Standard TD3 with a Lagrangian constraint didn't beat a tuned dosing rule, and multi-agent TD3 scored below single-agent TD3.

[click] (stages 3, 4) An audit found critics ranking dose changes at chance. Then lexicographic TD3 put each patient's toxicity budget first, and with noise-aware training became our foundation.

[click] (stages 5, 6) Other algorithms didn't do better; a root-cause study pointed to patient-level toxicity information; and a particle filter halved prediction error. Hence the final design: give LexTD3 the filter's posterior.

(Skip if behind: 23 documented studies, S0 to S22; the later ones pre-registered their analysis. Backup 13. A structured critic helped TD3 by +0.067, but not against the rule.)

→ Transition: Everything is built on TD3, so a quick recap.
-->

---
clicks: 4
section: TD3
kicker: Our reinforcement learning foundation
heading: Twin Delayed DDPG (TD3)
badge: mixed
badgeText: Diagram + actual hyperparameters
source: 'Fujimoto, van Hoof & Meger 2018 · configs/v2rl/pilot.yaml · src/oncorl/v2rl/contrib/anc_first/learner.py'
---

<TD3Architecture />

<!--
⏱ 0:40 · total 4:35 · SAMER · diagram + actual hyperparameters

Why TD3: the dose is continuous, the policy is deterministic for evaluation, and replay reuses expensive simulations.

[click] (acting) The actor proposes a dose plus exploration noise; transitions go into a replay buffer.

[click] (critics) Twin critics regress to a target that takes the minimum of two target critics, against overestimation, with smoothing noise on the target action.

[click] (actor) The actor updates every second step along the gradient of Q1, and targets track slowly.

[click] (our change) Our change: two critic pairs. Tumor critics use the min; toxicity critics use the max, pessimistic about future severe days. The actor follows one of them per state.

(Numbers: networks 256-256, Adam 3e-4, batch 256, buffer 200,000, policy delay 2, exploration 0.15, target noise 0.2 clipped at 0.5, tau 0.005, gamma 1. Backup 8.)

Likely question, why not SAC or PPO: we screened both plus multi-agent variants; at full scale SAC and MASAC were below lexicographic TD3 (S19).

→ Transition: TD3 alone sees only measured features; the patient's sensitivity is hidden.
-->

---
clicks: 4
section: Bayes
kicker: Bayesian inference under partial observability
heading: Who is this patient?
badge: concept
badgeText: Illustration of the actual filter mechanism
source: 'docs/research/bayes_lex_architecture.md · src/oncorl/v2rl/contrib/bayeslex/belief.py'
---

<ParticleFilter />

<!--
⏱ 0:45 · total 5:20 · SAMER · illustration of the real filter mechanism (toy particles, real arithmetic)

How can the agent understand a patient whose parameters are hidden? With a particle filter.

[click] (prior) The prior: 1,000 candidate profiles, 250 training patients under four neutrophil models.

[click] (predict) After a dose, each candidate simulates its own neutrophil course under the executed dose.

[click] (compare) Measured counts arrive; candidates far from them lose likelihood.

[click] (posterior) Reweighting gives the posterior, proportional to likelihood times prior, with resampling when the effective sample size falls below half. Nothing is trained here, and the exact parameters stay unknown.

HANDOFF: So the filter turns noisy blood counts into a belief about who this patient is. Akash will show what that gives the agent, and the full architecture.

(Toy particles; the arithmetic is the filter's own. Log-normal likelihood sd 0.20 on ANC, 0.205 on scans; no rejuvenation. Backup 6.)

→ Hand over to Akash.
-->

---
clicks: 4
section: Features
kicker: What the Bayesian filter gives the agent
heading: 27 measured + 16 belief features
badge: mixed
badgeText: Actual feature layout + cached belief of P02
source: 'src/oncorl/v2rl/env.py · bayeslex/belief.py · demo episode cache P02 (Hansson 2010, medium noise, seed 0)'
---

<BeliefFeatures />

<!--
⏱ 0:35 · total 5:55 · AKASH · actual feature layout + real cached belief of P02

Thanks, Samer. The actor sees 43 inputs.

[click] (measured) 27 measured features: treatment record, scans and neutrophil counts.

[click] (belief) 16 belief features: predicted nadir and severe days at four reference doses, uncertainty, sensitivity, the probability of tolerating full dose, expected tumor response, and the estimated budget used.

[click] (P02) This is P02's real cached belief. Before treatment: a 45% chance of tolerating full dose; after one course, 15%; by day 63, under 1%. The reference doses only probe the posterior; any dose can be requested.

[click] (concatenate) Together: 43 inputs, computed before each action.

(Normalization: ln nadir ÷ 3, severe days ÷ 7, accrued days ÷ 10. Full list: backup 5.)

→ Transition: How is the actor trained to use this?
-->

---
clicks: 4
section: Lex
kicker: Lexicographic optimization
heading: Toxicity first, then tumor control
badge: mixed
badgeText: Illustration + the implemented update rule
source: 'src/oncorl/v2rl/contrib/anc_first/learner.py (_actor_step) · docs/anc_first_k10_specification.md'
---

<LexGate />

<!--
⏱ 0:45 · total 6:40 · AKASH · example states illustrative; the rule is the implemented one

During training we estimate the patient's total severe days: P-hat, the learned days so far, plus the larger toxicity critic, the predicted future.

[click] (below) Below the budget B of 10 days, the actor ascends the tumor critic.

[click] (above) Above it, as for this susceptible patient, it descends the toxicity critic instead. Never both.

[click] (rule) The gate uses the max of the twin toxicity critics, and each gradient is normalized by a running scale.

[click] (comparison) A scalar Lagrangian, as in our TD3 baselines, prices toxicity the same for every patient; the gate is per patient and per state. It only shapes training, there's no gate at evaluation, and no guarantee.

Likely question, why 10 days: the threshold from our reward-design sweep (5, 10, 15, 20), moved from a population average to each patient. A research value judgement, not a clinical limit.

→ Transition: Here is how the pieces fit together.
-->

---
clicks: 4
section: Architecture
kicker: The complete architecture
heading: Bayesian Lexicographic TD3
badge: actual
badgeText: As implemented
source: 'docs/research/bayes_lex_architecture.md · bayeslex/train.py · bayeslex/policy.py'
---

<FullArchitecture />

<!--
⏱ 0:35 · total 7:15 · AKASH · as implemented

[click] (decision path) At each visit, measured history feeds the filter's 16 belief features and the 27 measured features; together they drive the actor's requested dose.

[click] (environment) The protocol may hold it; the patient advances; new measurements return.

[click] (training) Training only: replay, tumor and toxicity critic pairs and P-hat feed the lexicographic gate, which picks the actor's gradient.

[click] (evaluation) At evaluation the actor is frozen; only the belief keeps updating. The filter gives context, the gate sets priorities, TD3 learns and executes the policy.

Likely question, hidden-state leakage: the belief uses measured data and executed doses only, refuses future measurements, never calls the patient-specific constructors (tested), and excludes training patients that are in its prior.

→ Transition: Let's watch it on one patient.
-->

---
clicks: 3
section: Example
kicker: A real simulated patient trajectory
heading: One virtual patient, one course of treatment
badge: actual
badgeText: Actual cached simulation data
source: 'Demo episode cache: P02 · Hansson 2010 · medium noise · seed 0'
---

<TreatmentTimeline />

<!--
⏱ 0:30 · total 7:45 · AKASH · real cached course; one example, not evidence

Real cached data for P02, a susceptible patient.

[click] (first courses) Dots are measured counts the agent sees; the line is the hidden true count. After one course the dose drops from 93 to 44, and after a very low count it is cut sharply on day 63.

[click] (full course) P02 had 7.75 severe days, shaded, and the tumor shrank by 63%.

[click] (rule) The rule: 12 severe days, 72% shrinkage. One example, not evidence.

(Skip if behind: on a fixed full dose every visit, the simulation gives P02 41 severe days. Every dose here was administered as requested: no holds.)

→ Transition: How do we turn behavior into evidence?
-->

---
clicks: 4
section: Method
kicker: Experimental methodology
heading: Train, select, freeze, test once, compare
badge: actual
badgeText: Pre-registered protocol (S22)
source: 'docs/research/bayes_lex_specification.md §5-10 (pre-registered at a10a823; freeze manifest f119145)'
---

<Methodology />

<!--
⏱ 0:35 · total 8:20 · AKASH · the pre-registered S22 protocol

[click] (stages) Train with a noise mixture and five seeds; select checkpoints on separate patients by fixed rules; freeze everything before drawing the test cohort; test once on 200 new patients; compare with paired, corrected contrasts.

[click] (benchmarks) Benchmarks: an optimized rule and a frontier of 675 tuned rules for matched toxicity.

[click] (metrics) Tumor control is minus log of final over initial lesion size, not a percentage; toxicity is days with true ANC below 0.5.

[click] (fairness) Same patients and noise for all; the Bayesian methods also use the simulator's structure and a prior.

(Statistics: hierarchical bootstrap over patients and seeds plus a seed-level t interval; a call needs both. Backup 9.)

→ Transition: First, the ablation.
-->

---
clicks: 4
section: Ablation
kicker: Ablation study
heading: Separating the Bayesian and lexicographic parts
badge: actual
source: 'S22 test cohort 12, medium noise: arms_test_medium.csv, contrasts_test_medium.csv, via data/research.json'
---

<Ablation2x2 />

<!--
⏱ 0:25 · total 8:45 · AKASH · actual S22 results, held-out test, medium noise

[click] (top row) Standard TD3: 0.266 tumor control, 8.93 severe days; with beliefs, 0.321.

[click] (bottom row) LexTD3: 3.71 days; Bayesian LexTD3: 0.251 and 3.95 days. The rule: 0.364 and 8.35.

[click] (effects) The lexicographic objective more than halved severe days; beliefs raised raw tumor control.

[click] (statistics) But at matched toxicity, Bayesian minus plain LexTD3 is +0.014, inconclusive. We can't claim the Bayesian part causes a gain.

(Over budget: 33.65%, 32.88%, 8.58%, 7.55%; rule 30.25%. Toxicity comparable by the pre-registered criterion, +0.24 days. Beliefs helped standard TD3 more, +0.088, also not established.)

→ Transition: Now the main comparison.
-->

---
clicks: 7
section: Results
kicker: Main results and statistical interpretation
heading: Much less toxicity, lower tumor control
badge: actual
source: 'S22 test cohort 12, medium noise: frozen report tables, via data/research.json'
---

<ResultsStory />

<!--
⏱ 0:45 · total 9:30 · AKASH · actual S22 results, held-out test, medium noise

[click] Top-left is better.

[click] The rule and the standard TD3 variants.

[click] Our lexicographic methods, far left.

[click] The dense rule frontier: the best tuned rule at each toxicity.

[click] (toxicity) Bayesian LexTD3 had 53% fewer severe-neutropenia days than the rule, 3.95 versus 8.35, and 7.55% versus 30.25% over budget, a 75% relative reduction.

[click] (susceptible) For susceptible cases, defined without any learned policy: 57% over budget under the rule, 14% under ours.

[click] (statistics) But tumor control is lower, 0.251 versus 0.364, and at matched toxicity none of four confirmatory comparisons was established. We found a safer operating point, not a better frontier, and severe days aren't infections or deaths.

(Details: susceptible = more than 10 severe days under a fixed full dose, 425 of 800 cases, exploratory. Matched-toxicity difference vs the frontier +0.016, interval spans zero. Secondary: both lexicographic methods beat noise-trained TD3 at matched toxicity. Both 75% figures coincide because every over-budget case is susceptible.)

→ Transition: What about published methods?
-->

---
clicks: 4
section: External
kicker: Comparison against published approaches
heading: A separate benchmark with an earlier model
badge: actual
badgeText: Actual results, separate study (S21)
source: 'S21 held-out cohort 11, medium noise: external_benchmark report tables, via data/research.json'
---

<ExternalBenchmark />

<!--
⏱ 0:30 · total 10:00 · AKASH · actual results, separate study S21

A separate study, S21: different cohort, our earlier LexTD3, not the Bayesian model.

[click] (methods) Adapted recurrent TD3, optimal control and Bayesian tree search.

[click] (matched toxicity) We compare tumor control at matched toxicity, against tuned rules.

[click] (contrasts) Post hoc, LexTD3 beat recurrent TD3, standard TD3 and both optimal-control methods; versus the rule and tree search, inconclusive; one tree search, withheld.

[click] (caveats) Adaptations, a reduced tree-search budget, and a post hoc analysis.

(Tree search ran on 100 patients with about a tenth of the published planning budget; the published-objective tree search sat outside common support. Do not merge S21 with S22.)

→ Transition: Which brings us to what we haven't solved.
-->

---
clicks: 4
section: Limits
kicker: Limitations and future work
heading: What we have not solved
badge: concept
badgeText: Summary of documented limitations
source: 'docs/research/bayes_lex_report.md §10-11 · docs/limitations.md'
---

<LimitationsFuture />

<!--
⏱ 0:25 · total 10:25 · AKASH · summary of documented limitations

[click] (clinical) No clinical validation, no real patients, no G-CSF or infection modeling.

[click] (algorithmic) Lower tumor control, unproven Bayesian gain, particle collapse, no formal guarantee.

[click] (future) Next: improve the frontier, the belief, constrained RL comparisons and clinical validation.

[click] (conclusion) Bottom line: severe neutropenia roughly halved against a strong rule, at lower tumor control; beating tuned rules at matched toxicity remains open.

(Particle collapse: about 11 distinct particles by the end of an episode, no rejuvenation.)

→ Transition: To wrap up, and the demo.
-->

---
clicks: 1
section: Demo
kicker: Conclusion and demonstration
heading: What we built, observed and established
badge: actual
badgeText: Live demo · real screenshot
---

<DemoTransition />

<!--
⏱ 0:15 + demo 1:15 · total 10:40 · AKASH · the demo opens in a new tab; the deck stays open

We built a grounded simulator, framed dosing as a POMDP, developed Bayesian Lexicographic TD3, and saw much lower simulated toxicity, with the tumor trade-off unresolved.

[click] (demo card) The demo replays cached outputs of our trained agents; nothing runs live in the browser.

→ Open the demo (button or QR) for 60 to 90 seconds: DEMO_GUIDE.md. Then: "Thank you; we're happy to take questions." Backups start at slide 21.
-->

---
section: Backup
kicker: Backup 1 · Architecture
heading: 'Bayesian LexTD3: the actual components'
badge: backup
source: 'docs/research/bayes_lex_architecture.md · src/oncorl/v2rl/contrib/bayeslex · src/oncorl/v2rl/contrib/anc_first/learner.py'
---

<ArchitectureDetail />

<!--
Backup, for technical questions.
- Deployed path: 27 measured features plus 16 belief features (43 inputs) into a deterministic TD3 actor; the protocol hold (measured ANC below 1.5) can still withhold the dose.
- Training only: twin tumor critics (min target), twin toxicity critics (max-of-twins target), and P-hat, the estimate of severe days so far. The gate compares P-hat plus the larger toxicity critic with the 10-day budget and picks which objective the actor follows in that state.
- The belief uses measured observations and executed doses only, never future observations or hidden parameters (tested). Its prior is 250 training patients × 4 neutrophil models.
- Extra model access: the Bayesian arms use a simulator replica and a population prior. The rule and the base arms do not.
-->

---
section: Backup
kicker: Backup 2 · Pharmacology
heading: The complete differential equations
badge: backup
source: 'docs/pharmacometric_v2.md §2 · src/oncorl/pmx/pk.py, anc.py, tumor.py'
---

<EquationsDetail />

<!--
Backup, for questions about the mathematics.
- Three published models, coupled through one dose record: PK gives the plasma concentration C, which drives the neutrophil chain; a separate kinetic exposure A drives tumor shrinkage, with a resistance term that weakens later courses.
- Parameter values vary between patients (published between-patient and between-course variability), which is what makes the population.
-->

---
section: Backup
kicker: Backup 3 · Simulator and protocol
heading: The pharmacological simulator
badge: backup
source: 'docs/guides/architecture.md §3-4 · configs/v2rl/pilot.yaml · README simulator sources'
---

<SimulatorDetail />

<!--
Backup, for questions about the simulator.
- PK: Ozawa 2007, three compartments, exact solution. Neutrophils: Friberg-type chain with four published parameter sets. Tumor: Krishnan 2021 lesion model with its own exposure state and a resistance term.
- Using one dose record for both published models is a research assumption. Numerical verification is not clinical validation.
- Not modeled: G-CSF, febrile neutropenia, infection, hospitalization, survival.
-->

---
section: Backup
kicker: Backup 4 · Formulation
heading: The exact POMDP
badge: backup
source: 'src/oncorl/v2rl/env.py · src/oncorl/v2rl/config.py · configs/v2rl/pilot.yaml · src/oncorl/v2rl/noise.py'
---

<POMDPDetail />

<!--
Backup, the exact decision problem.
- Hidden state, action, protocol, transition, observation model, signals and objectives as implemented; every constant from the configuration.
- Requested vs administered: the actor and the critics work with the requested dose; the environment administers 0 after a protocol hold.
- gamma = 1: a finite horizon with a fixed outcome day, so nothing is discounted.
-->

---
section: Backup
kicker: Backup 5 · Observation
heading: All 43 policy inputs
badge: backup
source: 'src/oncorl/v2rl/env.py (features) · src/oncorl/v2rl/contrib/bayeslex/belief.py (FEATURES)'
---

<FeatureTable />

<!--
Backup, all 43 inputs.
- Names are parsed from the code (env.py and belief.py); definitions show the normalization.
- Measured-only: nothing reads the true state. The belief features are posterior expectations at the visit, before the action.
-->

---
section: Backup
kicker: Backup 6 · Particle filter
heading: Propagation, likelihood, ESS and resampling
badge: backup
source: 'src/oncorl/v2rl/contrib/extbench/mcts.py (ParticleBelief) · bayeslex/belief.py (DedupBelief, BeliefTracker)'
---

<FilterDetail />

<!--
Backup, the particle filter.
- Prior 1,000 particles = 250 training patients × 4 neutrophil models; leave-one-out in training.
- Propagation with the executed dose by an exact replica; log-normal likelihoods (0.20 ANC, 0.205 scans); multinomial resampling below ESS M/2; no rejuvenation.
- Accuracy: RMSE of ln nadir 1.38 in course 1 (prior level), 0.45 in course 2.
- Why not an LSTM? A recurrent TD3 in S21 extracted no useful history beyond our features (RTD3 ≈ feed-forward), while the filter halved prediction error. The filter adds model access (simulator structure and prior).
-->

---
section: Backup
kicker: Backup 7 · Learning rules
heading: TD3 targets, objective critics and the lexicographic step
badge: backup
source: 'src/oncorl/v2rl/learners.py (TD3Learner.update) · src/oncorl/v2rl/contrib/anc_first/learner.py (update, _actor_step)'
---

<LearningEquations />

<!--
Backup, the update rules.
- Standard TD3: Lagrangian reward with one pooled multiplier, clipped double-Q target, delayed actor.
- Lexicographic: tumor critics with the min target, toxicity critics with the max target, P-hat fitted to the true severe weeks so far (training only), gate on P-hat + max Q_C vs B/7, normalized gradients.
- These lines are checked against the source code by the data build.
-->

---
section: Backup
kicker: Backup 8 · Configuration
heading: Networks, hyperparameters and compute
badge: backup
source: 'configs/v2rl/pilot.yaml · anc_first/config.py · lexmarl/selection.py · bayes_lex_report.md §3, §9'
---

<Hyperparameters />

<!--
Backup, configuration and compute.
- Same TD3 hyperparameters for every learned arm; only the input width (27 vs 43) and the objective differ.
- Checkpoints: lexicographic arms by the patient-level rule (all five Bayesian LexTD3 picks feasible), standard TD3 arms by the historical rule.
- The belief is most of the cost: about 4.3 hours per seed vs 0.6 for noise-trained TD3.
-->

---
section: Backup
kicker: Backup 9 · Full results
heading: S22 results with 95% intervals
badge: backup
source: 'results/studies/bayes_lex/report: arms, contrasts, frontier_points (test, medium) · docs/research/bayes_lex_report.md §5'
---

<FullResults />

<!--
Backup, for statistical questions.
- Primary endpoint: matched-toxicity tumor control against the pre-registered dense rule frontier. Confirmatory family of four with Bonferroni correction; both the bootstrap and the seed-level adjusted intervals must exclude zero.
- None of the four is established. H2 (BLX minus Bayesian TD3) is positive before correction only.
- Secondary: Bayesian LexTD3 and LexTD3 beat noise-trained TD3 at matched toxicity; LexTD3 is equivalent to the rule within ±0.05.
- The gray line is the rule frontier: what tuned dosing rules reach at each toxicity level. Bayesian LexTD3 sits close to it.
- If asked about the matched violation-rate analysis (secondary, unadjusted): Bayesian LexTD3 is above the rule there (+0.078). It is not a confirmatory result.
-->

---
section: Backup
kicker: Backup 10 · Subgroups
heading: Susceptible vs tolerant cases
badge: backup
source: 'results/studies/bayes_lex/report/subgroups_test_medium.csv · docs/research/bayes_lex_report.md §6'
---

<SubgroupDetail />

<!--
Backup, for questions about personalization.
- Susceptible cases (425): Bayesian LexTD3 14.2% over budget vs 56.9% for the rule, 7.10 vs 15.41 severe days, but tumor control 0.11 vs 0.24.
- Tolerant cases (375): nobody goes over budget; the rule gives more drug (766 vs 650 mg/m²) and more tumor control (0.50 vs 0.41).
- The subgroup is defined by the same patient under a fixed 100 mg/m² schedule, not by any learned policy's outcome.
- Consistent with adaptive dosing; not evidence of better personalization than the rule. Descriptive only.
-->

---
section: Backup
kicker: Backup 11 · Inside the agent
heading: What the agent believed about patient P02
badge: backup
source: 'Showcase episode cache: P02 belief records (the demo belief panel), via data/research.json'
---

<BeliefDetail />

<!--
Backup, for questions about the Bayesian part.
- Before treatment the agent gives P02 a 45% chance of tolerating full-dose treatment within the budget. After the first course of blood tests: 15%, and it lowers the dose from 93 to 44. After three courses and the first scan: under 1%.
- In the simulation, P02 really is susceptible: 41 severe days on a fixed full-dose schedule.
- Day 42 is not shown: there the dose went back up to 77 before the next low blood count.
-->

---
section: Backup
kicker: Backup 12 · External benchmark
heading: S21 in detail
badge: backup
source: 'docs/research/external_benchmark_report.md §0-3 · results/studies/external_benchmark/report'
---

<ExternalDetail />

<!--
Backup, S21 in detail.
- Separate cohort 11, earlier LexTD3, adapted methods. Tree search on 100 patients at a reduced planning budget.
- Called on the post hoc extended frontier: above recurrent TD3, standard TD3 and both optimal-control methods. Inconclusive vs the rule and tree search; published-objective tree search withheld (outside support).
- Not comparable with S22.
-->

---
section: Backup
kicker: Backup 13 · Research process
heading: All 23 studies, S0 to S22
badge: backup
source: 'docs/research/index.md (verdicts condensed from each report; the report is the authority)'
---

<StudyTimeline />

<!--
Backup, the research process.
- 23 documented studies. Verdicts condensed from docs/research/index.md; each report is the authority, and errata record later corrections.
-->

---
section: Backup
kicker: Backup 14 · Limitations
heading: Limitations in detail
badge: backup
---

<Limitations />

<!--
Backup, the honest summary.
- Simulation only; lower absolute tumor control than the rule; Bayesian superiority at matched toxicity unproven.
- The filter's prior is small and has no rejuvenation, so its first-course predictions are at prior level.
- No G-CSF, no alternative drugs, and no demonstrated reduction in infection, hospitalization or mortality.
-->

---
section: Backup
kicker: Backup 15 · References
heading: Clinical, modeling and method references
badge: backup
---

<References />

<!--
Backup, references.
- The 2.6% figure: Pathak et al. 2015 (breast cancer, febrile-neutropenia hospitalizations, US Nationwide Inpatient Sample 2009 to 2011), verified against the abstract.
- G-CSF: ASCO guideline (Smith et al. 2015) and the bone-pain review (Lambertini et al. 2014). We do not model G-CSF and make no claim about its use.
-->
