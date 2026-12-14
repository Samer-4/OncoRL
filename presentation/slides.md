---
theme: default
title: 'OncoRL: Learning to Personalize Chemotherapy Dosing'
info: |
  CS5180 Reinforcement Learning final presentation. Samer Ahmed and Akashdeep Madhusudhan,
  CS5180 Reinforcement Learning (Prof. Yifan Hu), Khoury College of Computer Sciences, Northeastern University.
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
duration: 11min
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
⏱ 0:25 · total 0:25 · SAMER

Hi, I'm Samer, this is Akash, and this is OncoRL. We built a reinforcement learning agent that learns to personalize chemotherapy dosing: deciding how much drug each patient should get, visit by visit.

[click] Everything here is simulation-based research. It's built on published pharmacology, and it has not been tested on real patients.

→ So what problem are we solving?
-->

---
clicks: 1
section: Problem
kicker: What is the problem?
heading: Too little or too much
badge: concept
---

<ClinicalProblem part="problem" />

<!--
⏱ 0:40 · total 1:05 · SAMER

We focus on HER2-negative metastatic breast cancer, treated with a chemotherapy called docetaxel. Oncologists adjust each dose using blood tests, tumor scans, and how the patient responded to earlier doses.

[click] The difficulty is that there are two competing risks. Give too little and the tumor isn't controlled. Give too much and the drug wipes out neutrophils, the white blood cells that fight infection. That's severe neutropenia, and it raises the risk of serious infection.

→ And the right balance is different for every patient.
-->

---
clicks: 2
section: Objective
kicker: What are we trying to solve?
heading: Same dose, different patients
badge: concept
---

<ClinicalProblem part="objective" />

<!--
⏱ 0:30 · total 1:35 · SAMER

Here are two patients receiving exactly the same dose.

[click] Patient A tolerates it well. Patient B loses most of their neutrophils: severe toxicity.

[click] So our objective is to learn a personalized dosing policy: one agent that balances tumor control and toxicity across different patients, instead of one fixed schedule for everyone.

→ Why use reinforcement learning for that?
-->

---
clicks: 3
section: Why RL
kicker: Why reinforcement learning?
heading: Each dose shapes the next decision
badge: concept
badgeText: Conceptual illustration, not simulated data
---

<WhyRL />

<!--
⏱ 0:45 · total 2:20 · SAMER

Chemotherapy is given over many cycles, and each decision changes the next one. This is a conceptual picture, not data.

[click] Course A starts aggressively: the tumor shrinks fast, but neutrophils crash, the next dose has to be held, and later doses are lower.

[click] Course B starts moderately and ends up ahead by day 189.

[click] So the best immediate decision isn't always the best long-term one. That's exactly what RL is for: sequential decisions, delayed consequences, no labels telling us the optimal dose sequence, and the ability to explore strategies safely in simulation while optimizing the whole course. Supervised learning would need those missing labels, and fixed or rule-based dosing follows preset adjustments. RL isn't automatically better; it just fits the structure of the problem.

→ To explore safely, we need a simulated patient.
-->

---
clicks: 4
section: Environment
kicker: How did we build the environment?
heading: A virtual patient from published models
badge: mixed
badgeText: Illustration + published model equations
footLeft: 'Research simulation only.'
source: 'Published models: Ozawa 2007 · Friberg 2002 · Kloft 2006 · Hansson 2010 · Krishnan 2021'
---

<VirtualPatientPKPD />

<!--
⏱ 0:40 · total 3:00 · SAMER

Our environment simulates three biological processes using published differential equations.

[click] These are the model equations; the full set is in our backup slides.

[click] Pharmacokinetics: how docetaxel moves through the body and is eliminated, from Ozawa 2007.

[click] Then what the drug does: neutrophils are suppressed and recover, using a Friberg-type model with four published parameter sets; and the tumor shrinks, with resistance building up, using Krishnan's model.

[click] Combining these published models is our own modeling choice, so the integrated simulator has not been clinically validated.

→ One virtual patient isn't enough.
-->

---
clicks: 3
section: Patients
kicker: Creating virtual patients
heading: From one patient to many
badge: mixed
badgeText: Illustration + actual cohort sizes
source: 'Counts: cohort ledger and S22 test cohort, via data/research.json'
---

<PatientPopulation />

<!--
⏱ 0:35 · total 3:35 · SAMER

[click] We vary the biology between patients: how fast they process the drug, how strongly the tumor responds, and how susceptible they are to neutropenia and how quickly they recover.

[click] That gives a population of patients who respond very differently to the same treatment.

[click] We train on 1,000 virtual training patients, each simulated under four published neutrophil models. We test on 200 different patients the agent never saw, which gives 800 patient-model configurations.

(If asked: that is 1,000 unique virtual training patients and 4,000 patient-model combinations; 3,000 episodes per training run, five seeds per method; 25 other patients used only to pick checkpoints. The 800 test configurations are 200 virtual patients, not 800.)

→ Now the RL problem itself.
-->

---
clicks: 3
section: RL loop
kicker: How did we formulate the RL problem?
heading: Observation, action, feedback
badge: concept
---

<AgentLoop />

<!--
⏱ 0:40 · total 4:15 · SAMER

The environment is the simulated patient.

[click] At each visit the agent observes blood counts, tumor scans, and its own dose history and timing.

[click] Its action is a continuous chemotherapy dose.

[click] The simulator plays out the biology until the next visit, and the agent gets feedback on tumor control and toxicity. One important point: the problem is partially observable. The agent never sees the patient's true biological parameters, only noisy measurements. Treatment runs over a 189-day course.

(Details if asked, backups: a dose is held if the measured count is below 1.5 or the request is under 5 mg/m²; a dose advances 21 days, a hold 7; severe neutropenia means a count below 0.5; our toxicity budget is 10 severe days.)

HANDOFF: "So that's the problem and the environment. Akash will walk you through the agent we built to solve it."

→ Hand over to Akash.
-->

---
clicks: 4
section: Agent
kicker: What agent did we build, and why?
heading: Bayesian Lexicographic TD3
badge: concept
---

<AgentIdeas />

<!--
⏱ 0:45 · total 5:00 · AKASH

Thanks, Samer.

[click] We start from TD3. The dose is continuous, and TD3 is an off-policy actor-critic method designed for continuous control, so it can learn the long-term value of dosing decisions.

[click] But plain TD3 runs into two problems. First, the patient's biology is hidden. So we add Bayesian filtering: the agent keeps a set of candidate patients and reweights them as blood tests come in, so it gets a better estimate of how sensitive this patient is.

[click] Second, tumor control and toxicity compete. So during training we use a lexicographic priority: when predicted toxicity is too high, the agent learns to reduce it first; otherwise it focuses on tumor control.

[click] Put together, that's Bayesian Lexicographic TD3.

(If asked: we also tried multi-agent, SAC and other designs over 23 studies; see the research-journey backup.)

→ Here's how the pieces fit.
-->

---
clicks: 4
section: How it works
kicker: How does our agent work?
heading: One architecture, four steps
badge: actual
badgeText: As implemented
source: 'docs/research/bayes_lex_architecture.md · bayeslex/train.py · bayeslex/policy.py'
---

<FullArchitecture />

<!--
⏱ 1:20 · total 6:20 · AKASH

[click] First, Bayesian filtering. The filter takes the blood tests, tumor scans, and doses actually given, updates its belief about the patient's sensitivity, and predicts how the patient would respond to different doses. Those 16 belief features join the 27 measured features: 43 inputs.

[click] Second, lexicographic optimization, and this happens only during training. We estimate the toxicity so far plus the predicted future toxicity. If that exceeds our 10-day research budget, the training signal says: reduce toxicity. Otherwise: improve tumor control.

[click] Third, TD3. The actor learns the continuous dosing policy, guided by whichever critic the gate selected; the critics evaluate the consequences of each dose.

[click] Finally, evaluation. All the training machinery is gone and the actor is frozen. At each visit, new measurements update the belief, the actor recommends the next dose, and the simulator applies the protocol checks before treatment. So the lexicographic part shapes what the agent learned; it is not an approval step at evaluation.

(If asked: the filter's prior is 1,000 candidate profiles, 250 training patients under four neutrophil models; it learns no network weights and never identifies the true parameters. Equations: backups 2, 3, 11 and 12.)

→ Let's see it on a real simulated patient.
-->

---
clicks: 3
section: Example
kicker: Watching the agent adapt
heading: One virtual patient, one course of treatment
badge: actual
badgeText: Actual cached simulation data
source: 'Demo episode cache: P02 · Hansson 2010 · medium noise · seed 0'
---

<TreatmentTimeline />

<!--
⏱ 0:40 · total 7:00 · AKASH

This is a real simulated patient, P02, who turns out to be sensitive to the drug.

[click] The dots are the blood counts the agent actually sees. Before treatment it gives P02 a 45% chance of tolerating full dose; after the first course that drops to 15%, and the dose drops from 93 to 44. After a very low count, it cuts the dose sharply on day 63.

[click] Over the full course: 7.75 severe days, the shaded periods, and the tumor shrank by 63%.

[click] The optimized dosing rule on the same patient: 12 severe days and 72% shrinkage. This shows adaptive dosing, not proof of superiority. One patient is an example; the evidence is the population.

(If asked: on a fixed full dose every visit, P02 would have 41 severe days. All doses here were given as requested.)

→ So what happened across all test patients?
-->

---
clicks: 6
section: Results
kicker: What were our results?
heading: Much less toxicity, lower tumor control
badge: actual
source: 'S22 test cohort 12, medium noise: frozen report tables, via data/research.json'
---

<ResultsStory />

<!--
⏱ 1:30 · total 8:30 · AKASH

Tumor control goes up, and severe-neutropenia days go to the left, where lower is better.

[click] So the top left is where we want to be.

[click] Here's the optimized dosing rule and the standard TD3 agents.

[click] And our lexicographic agents, far to the left.

[click] Finding one: Bayesian LexTD3 had about 53% fewer severe-neutropenia days than the optimized rule, 3.95 versus 8.35 on average.

[click] Finding two: among patients who are susceptible to toxicity, 57% went over our toxicity budget under the rule, versus 14% under our model.

[click] Finding three, the trade-off: our tumor control is lower, 0.251 versus 0.364. The ablation tells us where the gains come from: the lexicographic objective drove the toxicity reduction, and the Bayesian features improved tumor control over plain LexTD3, but that gain is statistically inconclusive once you match toxicity. We compared several baselines with matched-toxicity tests, and superiority over the optimized rule remains unproven.

(If asked: 425 of the 800 test cases are susceptible; cases over budget overall 7.55% vs 30.25%; the full ablation, confidence intervals, rule frontier and the separate benchmark against published methods are in the backups.)

→ What did we learn?
-->

---
clicks: 1
section: Conclusion
kicker: What did we learn?
heading: Conclusion and future work
badge: concept
---

<DemoTransition mode="conclusion" />

<!--
⏱ 0:40 · total 9:10 · AKASH

To sum up: we built a pharmacologically grounded simulator, framed personalized dosing as a partially observable sequential decision problem, developed Bayesian Lexicographic TD3, and saw large reductions in simulated toxicity.

[click] Two open problems remain: tumor control is lower than the optimized rule, and the simulator hasn't been clinically validated. Next, we want to improve tumor control while keeping toxicity low, and eventually calibrate and validate the simulator with clinical data.

→ Let me show you the demo.
-->

---
clicks: 1
section: Demo
kicker: Live demonstration
heading: See the trained agents treat one patient
badge: actual
badgeText: Live demo · real screenshot
---

<DemoTransition mode="demo" />

<!--
⏱ 0:15 + demo 1:15 · total 10:40 · AKASH

[click] Our demo shows one virtual patient treated by three strategies. It replays cached trajectories from our trained policies; nothing runs or retrains in the browser.

→ Open the demo (button or QR) for 60 to 90 seconds: DEMO_GUIDE.md. Then: "Thank you, we're happy to take questions." Backups start at slide 14.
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
clicks: 4
section: Backup
kicker: Backup 2 · Detail
heading: 'Lexicographic optimization: the update rule'
badge: backup
source: 'src/oncorl/v2rl/contrib/anc_first/learner.py (_actor_step) · docs/anc_first_k10_specification.md'
---

<LexGate />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
clicks: 4
section: Backup
kicker: Backup 3 · Detail
heading: 'Bayesian filtering: the particle filter'
badge: backup
source: 'docs/research/bayes_lex_architecture.md · src/oncorl/v2rl/contrib/bayeslex/belief.py'
---

<ParticleFilter />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
clicks: 4
section: Backup
kicker: Backup 4 · Detail
heading: '27 measured + 16 belief features'
badge: backup
source: 'src/oncorl/v2rl/env.py · bayeslex/belief.py · demo episode cache P02 (Hansson 2010, medium noise, seed 0)'
---

<BeliefFeatures />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
clicks: 4
section: Backup
kicker: Backup 5 · Detail
heading: 'TD3 internals'
badge: backup
source: 'Fujimoto, van Hoof & Meger 2018 · configs/v2rl/pilot.yaml · src/oncorl/v2rl/contrib/anc_first/learner.py'
---

<TD3Architecture />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
clicks: 4
section: Backup
kicker: Backup 6 · Detail
heading: 'The decision problem and its three thresholds'
badge: backup
source: 'src/oncorl/v2rl/env.py · configs/v2rl/pilot.yaml'
---

<POMDPFormulation />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
section: Backup
kicker: Backup 7 · Formulation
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
kicker: Backup 8 · Pharmacology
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
kicker: Backup 9 · Simulator and protocol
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
kicker: Backup 10 · Observation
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
kicker: Backup 11 · Particle filter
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
kicker: Backup 12 · Learning rules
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
kicker: Backup 13 · Configuration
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
clicks: 4
section: Backup
kicker: Backup 14 · Detail
heading: 'Experimental methodology'
badge: backup
source: 'docs/research/bayes_lex_specification.md §5-10 (pre-registered at a10a823; freeze manifest f119145)'
---

<Methodology />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
clicks: 4
section: Backup
kicker: Backup 15 · Detail
heading: 'Ablation: Bayesian and lexicographic parts'
badge: backup
source: 'S22 test cohort 12, medium noise: arms_test_medium.csv, contrasts_test_medium.csv, via data/research.json'
---

<Ablation2x2 />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
section: Backup
kicker: Backup 16 · Full results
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
kicker: Backup 17 · Subgroups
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
clicks: 4
section: Backup
kicker: Backup 18 · Detail
heading: 'Separate benchmark against published approaches (S21)'
badge: backup
source: 'S21 held-out cohort 11, medium noise: external_benchmark report tables, via data/research.json'
---

<ExternalBenchmark />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
section: Backup
kicker: Backup 19 · External benchmark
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
kicker: Backup 20 · Inside the agent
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
clicks: 3
section: Backup
kicker: Backup 21 · Detail
heading: 'How we arrived at the final architecture'
badge: backup
source: 'docs/research/index.md (23 studies, S0 to S22) and each study report'
---

<ResearchJourney />

<!--
Backup with its original animation (3 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
section: Backup
kicker: Backup 22 · Research process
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
clicks: 4
section: Backup
kicker: Backup 23 · Detail
heading: 'Limitations and future work in full'
badge: backup
source: 'docs/research/bayes_lex_report.md §10-11 · docs/limitations.md'
---

<LimitationsFuture />

<!--
Backup with its original animation (4 clicks): use it for questions only. Notes from the previous version of the deck: PRESENTER_GUIDE.md and CLASS_QA_GUIDE.md.
-->

---
section: Backup
kicker: Backup 24 · Limitations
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
kicker: Backup 25 · References
heading: Clinical, modeling and method references
badge: backup
---

<References />

<!--
Backup, references.
- The 2.6% figure: Pathak et al. 2015 (breast cancer, febrile-neutropenia hospitalizations, US Nationwide Inpatient Sample 2009 to 2011), verified against the abstract.
- G-CSF: ASCO guideline (Smith et al. 2015) and the bone-pain review (Lambertini et al. 2014). We do not model G-CSF and make no claim about its use.
-->
