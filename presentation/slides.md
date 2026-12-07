---
theme: default
title: 'OncoRL: Learning to Personalize Chemotherapy Dosing'
info: |
  Animated research explainer for the OncoRL showcase. Samer Ahmed and Akashdeep Madhusudhan,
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
duration: 5min
timer: countdown
defaults:
  layout: stage
layout: stage
clicks: 4
section: Patients
kicker: OncoRL | Learning to Personalize Chemotherapy Dosing
heading: Same chemotherapy. Different patients.
badge: concept
footLeft: 'Samer Ahmed and Akashdeep Madhusudhan · Faculty advisor: Prof. Yifan Hu · Khoury College of Computer Sciences, Northeastern University'
---

<PatientComparison />

<!--
⏱ 0:30 · total 0:30 · concept illustration, not measured patients

Our project is called OncoRL, and we're exploring how reinforcement learning can personalize chemotherapy dosing. Specifically, we're looking at a drug called docetaxel and its use in treating metastatic breast cancer.

[click] Imagine two patients receiving the exact same chemotherapy dose.

[click] One responds well and tolerates the treatment.

[click] The other develops severe side effects: their healthy white blood cells, the neutrophils, drop sharply. Notice that their tumor still responds. How the tumor responds and how much toxicity a patient experiences are two different things.

Oncologists follow established treatment protocols, but they have to adjust them based on each patient's blood tests, medical history and response to previous treatment.

[click] That led us to our research question: could we build a single intelligent agent that learns how to adapt chemotherapy dosing across different patients, rather than developing a separate model for every individual?

→ Transition: But why is finding the right dose so difficult?
-->

---
clicks: 4
section: Dilemma
kicker: The dosing dilemma
heading: Too little. Too much. Somewhere in between.
badge: concept
---

<DosingTradeoff />

<!--
⏱ 0:35 · total 1:05 · curves are conceptual, not measured

The difficulty with chemotherapy is that it doesn't exclusively target cancer cells. It also affects healthy cells.

[click] If we give too little, the tumor barely responds. That's insufficient tumor control.

[click] If we give too much, the tumor shrinks, but healthy neutrophils collapse too. That's neutropenia: an abnormally low neutrophil count. Neutrophils fight infection, so severe neutropenia leaves patients vulnerable to potentially life-threatening infections.

[click] So the challenge isn't finding the dose that kills the most cancer cells. It's finding a balance between treating the cancer and protecting the patient. And that balance is different for every patient: for a more sensitive patient, neutrophils fall at much lower doses.

[click] What makes this harder is that a dose's consequences can take days or weeks to appear. Every dose depends on how the patient responded to the last one. It is a sequence of decisions, not a single prediction.

We wanted to investigate whether an agent could learn that balance, but we cannot train an agent by experimenting on real cancer patients.

→ Transition: So our first step was to build a virtual patient.
-->

---
clicks: 4
section: Simulator
kicker: The virtual patient
heading: How do we simulate a patient?
badge: concept
footLeft: 'Research simulation only.'
source: 'Ozawa 2007 (PK) · Friberg 2002, Kloft 2006, Hansson 2010, Ozawa 2007 (neutrophils) · Krishnan 2021 (tumor)'
---

<VirtualPatientSim />

<!--
⏱ 0:40 · total 1:45 · curve shapes are illustrative; the real models are in the footer and backup 2

We built a virtual patient environment using published pharmacokinetic and pharmacodynamic models.

[click] Pharmacokinetics describes what the body does to the drug: how it spreads through the body and how it's eliminated.

[click] Pharmacodynamics describes what the drug does to the body: here, its effect on the tumor, and on healthy neutrophils, which drop after each dose and then recover. The red zone is severe neutropenia.

[click] By varying the biological parameters, we generate many synthetic patients. Same scientific framework, different biology: some process the drug differently, some tumors respond strongly or poorly, and some patients are especially susceptible to neutropenia.

[click] This let our agent experience thousands of simulated treatment episodes without putting a real patient at risk. Each training run is 3,000 episodes, drawn from 1,000 synthetic training patients and four published neutrophil models.

(If asked: thousands of episodes, not thousands of verified unique patients. The combined simulator is numerically verified, not clinically validated.)

→ Transition: Now that we have an environment that simulates how different patients respond to chemotherapy, we need something that can learn how to make dosing decisions within it.
-->

---
clicks: 5
section: Learning
kicker: Reinforcement learning
heading: How does the agent learn?
badge: concept
---

<ReinforcementLearningLoop />

<!--
⏱ 0:35 · total 2:20 · same virtual patient as the previous slide

Reinforcement learning is essentially a way of teaching an agent to make a sequence of decisions by learning from their consequences.

[click] Our agent observes what a clinic could actually measure: blood tests, tumor scans and the doses given so far.

[click] It then chooses a dose. Any level on a continuous scale, not just a few preset options.

[click] The virtual patient responds over the following weeks: the tumor changes, and the neutrophil count dips and recovers.

[click] New observations come back to the agent. Separately, during training, the simulator scores the outcome: tumor control and severe-neutropenia days. That feedback is used only to learn. The agent never sees the patient's true hidden parameters.

[click] Through thousands of simulated treatment episodes, it learns which dosing decisions lead to better outcomes. Unlike a traditional prediction model that estimates the response to a single dose, the agent learns a whole sequence of dosing decisions over an entire course of treatment.

Important: learning happens only in simulation. In the demo the trained policy is frozen. It reads new observations and updates its patient estimates, but it does not retrain on each patient.

→ Transition: Standard reinforcement learning gives us a way to learn dosing strategies. But we wanted our agent to do two more things: understand individual patient sensitivity, and prioritize toxicity when necessary.
-->

---
clicks: 5
section: Method
kicker: Our research contribution
heading: Understanding the patient. Prioritizing toxicity.
badge: mixed
badgeText: Illustration + actual demo data
---

<BayesLex />

<!--
⏱ 0:50 · total 3:10 · left plot is an illustration; right panel shows the agent's actual estimates for demo patient P02

We tried several reinforcement learning architectures before arriving at our final model, Bayesian Lexicographic TD3. Despite the name, there are two simple ideas behind it.

The first is Bayesian inference. [click] When treatment begins, we don't know exactly how this patient will respond. There are many possibilities. On the right are the agent's real estimates for the demo's patient P02: before treatment, it gives a 45% chance that this patient could take full-dose treatment and stay within our budget.

[click] After the first course of blood tests, profiles that don't match the measurements become less plausible. The estimate drops to 15%, and the agent lowers the dose from 93 to 44.

[click] After more doses, blood tests and the first tumor scan, it is under 1%. The agent has learned this patient is very sensitive, and in the simulation P02 really is: 41 severe days on a fixed full-dose schedule. These are probabilities, not certainty. The true parameters stay hidden.

The second idea is lexicographic reinforcement learning. [click] Instead of combining tumor control and toxicity into one fixed weighted score, we train the agent to put toxicity first whenever predicted toxicity exceeds a budget, and to improve tumor control otherwise. This priority shapes training. It is not a hard-coded rule at every visit, and it can't guarantee safety. The 10-day budget is a research choice, not a clinical limit.

[click] Together: observations feed the belief tracker, the belief feeds the learned policy, and the policy proposes a dose, with the standard protocol still holding treatment when the measured count is too low. That's Bayesian Lexicographic TD3. This matters most for patients susceptible to severe neutropenia.

(Details for questions: 27 measured features plus 16 belief features, 43 inputs; 1,000-particle prior. See backup 1.)

→ Transition: So how well did this approach work?
-->

---
clicks: 7
section: Results
kicker: What we achieved
heading: Reducing toxicity without losing sight of tumor control
headingSize: 38
badge: actual
source: 'Frozen S22 and S21 report tables, via data/research.json'
---

<ResultsStory />

<!--
⏱ 1:05 · total 4:15 · every number comes from data/research.json (frozen research tables)

[click] This chart shows our final, held-out test. The vertical axis is tumor control: higher is better. The horizontal axis is severe-neutropenia days: lower is better. Ideally we want to be in the top left.

[click] Here's our optimized dosing rule, a strong tuned benchmark, and standard reinforcement learning agents near it.

[click] And here are our methods, in red, far to the left.

[click] Across 200 virtual patients under four different neutrophil models, Bayesian LexTD3 reduced severe-neutropenia days by about 53% compared with the optimized rule: 3.95 versus 8.35 days. The arrow is honest: tumor control was also lower, 0.25 versus 0.36.

[click] The results were most striking for patients susceptible to neutropenia. Under the optimized rule, about 57% of these simulated cases went over our toxicity budget. Under our model, 14%. Each dot is about one percent of 425 evaluated cases. This is a descriptive subgroup analysis.

[click] We also compared an earlier version of our approach with adaptations of published methods, on a separate cohort. At matched toxicity, it showed higher tumor control than recurrent TD3 and both optimal-control approaches, in an exploratory analysis. The tree-search comparisons were inconclusive or not comparable, and one tree-search variant had less toxicity but almost no tumor control.

[click] So, back to our final model. The gray line shows what tuned dosing rules reach at each toxicity level, and Bayesian LexTD3 sits close to it. We haven't shown that it beats the optimized rule, or LexTD3, at matched toxicity. That is our next challenge: move up, improving tumor control while keeping these toxicity benefits.
-->

---
clicks: 4
section: Demo
kicker: Conclusion
heading: From simulated patients to more personalized treatment
badge: actual
badgeText: Actual results + live demo
---

<DemoTransition />

<!--
⏱ 0:30 · total 4:45 · the demo link opens in a new tab; the deck stays open

OncoRL is a research contribution, not a clinical product.

[click] Our agent adapts dosing using each patient's own observations.

[click] It substantially reduced simulated chemotherapy toxicity: 53% fewer severe-neutropenia days than the optimized rule, especially for patients who struggle to tolerate treatment.

[click] Our next objective is to keep those toxicity benefits while improving tumor control.

There is still a considerable gap between a simulated patient and a real human being. But as physiological models become more accurate, research like this could contribute toward systems that help oncologists make more personalized treatment decisions.

[click] Rather than just showing you numbers, we built an interactive demonstration where you can watch our trained agents treat the exact same virtual patient differently. Let me walk you through it.

→ Open the demo (button or QR). Walkthrough: DEMO_GUIDE.md.
-->

---
section: Backup
kicker: Backup 1 · Technical detail
heading: 'Bayesian LexTD3: the actual architecture'
badge: backup
source: 'docs/research/bayes_lex_architecture.md · src/oncorl/v2rl/contrib/bayeslex · src/oncorl/v2rl/contrib/anc_first/learner.py'
---

<ArchitectureDetail />

<!--
Backup, for technical questions.
- Deployed path: 27 measured features plus 16 belief features (43 inputs) into a deterministic TD3 actor; the protocol hold (measured ANC below 1.5) can still withhold the dose.
- Training only: twin tumor critics (min target), twin toxicity critics (max-of-twins target), and P-hat, the estimate of severe days so far. The gate compares P-hat plus the toxicity critic with the 10-day budget and picks which objective the actor follows in that state.
- The belief uses measured observations and executed doses only, never future observations or hidden parameters (tested). Its prior is 250 training patients × 4 neutrophil models.
- Extra model access: the Bayesian arms use a simulator replica and a population prior. The rule and the base arms do not.
-->

---
section: Backup
kicker: Backup 2 · Technical detail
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
kicker: Backup 3 · Full results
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
- If asked about the matched violation-rate analysis (secondary, unadjusted): Bayesian LexTD3 is above the rule there (+0.078). It is not a confirmatory result.
-->

---
section: Backup
kicker: Backup 4 · Subgroups
heading: Susceptible vs tolerant cases
badge: backup
source: 'results/studies/bayes_lex/report/subgroups_test_medium.csv · docs/research/bayes_lex_report.md §6'
---

<SubgroupDetail />

<!--
Backup, for questions about personalization.
- Susceptible cases (425): Bayesian LexTD3 14.2% over budget vs 56.9% for the rule, 7.10 vs 15.41 severe days, but tumor control 0.11 vs 0.24.
- Tolerant cases (375): nobody goes over budget; the rule gives more drug (766 vs 650 mg/m²) and more tumor control (0.50 vs 0.41).
- Consistent with adaptive dosing; not evidence of better personalization than the rule. Descriptive only.
-->

---
section: Backup
kicker: Backup 5 · Limitations
heading: What we have not solved
badge: backup
---

<Limitations />

<!--
Backup, the honest summary.
- Simulation only; lower absolute tumor control than the rule; Bayesian superiority at matched toxicity unproven.
- The filter's prior is small and has no rejuvenation, so its first-course predictions are at prior level.
- No G-CSF, no alternative drugs, and no demonstrated reduction in infection, hospitalization or mortality.
-->
