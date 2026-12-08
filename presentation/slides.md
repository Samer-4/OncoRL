---
theme: default
title: 'OncoRL: Can reinforcement learning personalize chemotherapy dosing?'
info: |
  Animated research presentation for OncoRL. Samer Ahmed and Akashdeep Madhusudhan,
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
duration: 6min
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
⏱ 0:30 · total 0:30 · title slide

Our project is called OncoRL. We've essentially built a reinforcement learning agent that learns how to optimize chemotherapy dosing.

[click] This is a research project rather than a finished clinical product. We've built upon existing published research to investigate whether we can improve how chemotherapy doses are personalized. Our agent has been evaluated in simulation, but it hasn't been clinically tested on real patients.

→ Transition: To make this problem more manageable, we focused on a specific cancer and chemotherapy drug.
-->

---
clicks: 2
section: Focus
kicker: Our clinical focus
heading: One cancer. One drug.
badge: concept
---

<ClinicalFocus />

<!--
⏱ 0:25 · total 0:55 · illustration

[click] Specifically, we're focusing on HER2-negative metastatic breast cancer [click] and a chemotherapy drug called docetaxel, which is used to treat this type of cancer.

Rather than trying to solve chemotherapy dosing across every cancer and every drug, we narrowed our research to this particular treatment setting.

→ Transition: To understand what we're trying to automate, let's first look at how an oncologist makes a dosing decision.
-->

---
clicks: 3
section: Clinic
kicker: How treatment is personalized today
heading: How is a chemotherapy dose decided?
badge: concept
---

<ClinicalDecision />

<!--
⏱ 0:40 · total 1:35 · illustration of the clinical workflow, not of any specific practice

Typically, an oncologist follows an established treatment protocol, but they also have to consider information specific to each patient, [click] such as blood reports, tumor scans and how the patient responded to previous treatment.

[click] Based on that information, they adjust the treatment when necessary.

[click] The difficulty is that there isn't a one-size-fits-all dosing strategy. Different patients respond differently, and those responses can change throughout treatment.

What we're interested in is whether a single intelligent agent could learn to adapt its dosing decisions across a variety of patients, potentially supporting oncologists in making these personalized decisions.

→ Transition: But what exactly makes choosing the right chemotherapy dose so difficult?
-->

---
clicks: 3
section: Dilemma
kicker: The chemotherapy dosing problem
heading: Too much or too little?
badge: concept
---

<DosingDilemma />

<!--
⏱ 0:45 · total 2:20 · illustration, not measured data

[click] If we administer too much chemotherapy, we can damage healthy cells, including neutrophils, which are responsible for helping our bodies fight infections.

When these cells fall to dangerously low levels, a condition called severe neutropenia, patients become vulnerable to potentially life-threatening infections.

[click] On the other hand, if we administer too little chemotherapy, we may not be controlling the cancer effectively.

[click] What makes this particularly challenging is that the same dose can produce very different outcomes in two different patients.

So we're essentially trying to find a personalized balance between tumor control and treatment toxicity.

→ Transition: Obviously, we can't train an agent by experimenting with chemotherapy doses on real patients. So we first had to build our own virtual patient.
-->

---
clicks: 3
section: Simulator
kicker: Building the simulation environment
heading: How do we simulate a human response?
badge: mixed
badgeText: Illustration + published model equations
footLeft: 'Research simulation only.'
source: 'Published models: Ozawa 2007 · Friberg 2002 · Kloft 2006 · Hansson 2010 · Krishnan 2021'
---

<VirtualPatientPKPD />

<!--
⏱ 0:35 · total 2:55 · curve shapes are illustrative; the equations are the published model structures (full set in backup 7)

[click] We built our simulation environment using differential equations derived from published pharmacokinetic and pharmacodynamic models.

[click] Pharmacokinetics essentially describes what the body does to the drug, including how it moves through the body and is eliminated.

[click] Pharmacodynamics describes what the drug does to the body, which in our case means how it affects the tumor and the patient's neutrophil count.

By combining these models, we created a virtual environment in which we can simulate the consequences of different chemotherapy doses over time.

→ Transition: But simulating just one patient wouldn't solve our problem, because every patient is biologically different.
-->

---
clicks: 3
section: Population
kicker: Creating a virtual patient population
heading: From one patient to many
badge: mixed
badgeText: Illustration + actual training counts
source: 'Counts: cohort ledger and S22 test cohort, via data/research.json'
---

<PatientPopulation />

<!--
⏱ 0:30 · total 3:25 · the figures are illustrative; the counts are real

[click] We then varied the biological parameters within our environment [click] to create a population of simulated patients. Some patients process chemotherapy differently, some have tumors that respond particularly well to the drug, and others are much more susceptible to severe neutropenia.

[click] This allows us to expose our agent to a wide variety of patient responses, rather than training it to optimize treatment for just one individual.

(If asked about scale: 1,000 unique virtual training patients. Each training episode draws one of them and one of the 4 published neutrophil models, so there are 4,000 patient-model combinations. A training run is 3,000 episodes, 5 runs per method. The final test used 200 different patients. Thousands of episodes, not thousands of unique patients.)

→ Transition: Once we had this population of virtual patients, we could finally start teaching our agent how to make dosing decisions.
-->

---
clicks: 3
section: Agent
kicker: How our agent works
heading: Observe. Decide. Learn.
badge: concept
---

<AgentLoop />

<!--
⏱ 0:20 · total 3:45 · illustration

Reinforcement learning is essentially a way of teaching an agent to make decisions by learning from their consequences.

Our agent [click] observes information about a patient, [click] selects a chemotherapy dose [click] and receives feedback from the simulated treatment outcomes. By repeating this process across thousands of simulated treatment episodes, it learns a dosing strategy.

(Learning happens only in simulation. In the demo the trained agent is frozen: it reads new observations but does not retrain on each patient.)
-->

---
clicks: 3
section: Agent
kicker: How our agent works · our contribution
heading: What makes our agent different?
badge: concept
---

<AgentIdeas />

<!--
⏱ 0:35 · total 4:20 · illustration; the agent's real estimates for P02 are in backup 6

We experimented with several different algorithms before arriving at our final proposed architecture, called Bayesian Lexicographic TD3.

There are two main ideas behind it.

[click] First, Bayesian inference allows the agent to update its understanding of an individual patient's sensitivity as more treatment information becomes available.

[click] Second, we train the agent to prioritize reducing toxicity when predicted toxicity becomes excessive, and to focus on improving tumor control otherwise.

[click] This is particularly important for patients who are susceptible to severe neutropenia.

(On screen, the name appears on the last click, after both ideas. The priority shapes how the agent is trained. It is not a hard safety rule at each visit and cannot guarantee safety.)

→ Transition: So what does this actually look like when our agent treats a patient?
-->

---
clicks: 3
section: Example
kicker: Watch the agent make decisions
heading: Learning to adapt treatment
badge: actual
badgeText: Actual cached simulation data
source: 'Demo episode cache: P02 · Hansson 2010 · medium noise · seed 0'
---

<TreatmentTimeline />

<!--
⏱ 0:30 · total 4:50 · real cached course of the demo's default patient; one example, not evidence of overall superiority

[click] Here we're looking at one of our virtual patients going through treatment.

[click] As treatment progresses, the agent receives new observations and adjusts its dosing decisions accordingly.

The objective is to respond to what is happening with this particular patient, rather than following the exact same dosing strategy throughout treatment.

[click] This is one example of how our agent behaves, but to understand whether it actually performs well, we need to look at the results across our entire held-out test population.

(On screen for P02: Bayesian LexTD3 had 7.75 severe days and shrank the tumor by 63%; the optimized rule had 12 severe days and shrank it by 72%.)

→ Transition: So how well did our approach perform across different patients?
-->

---
clicks: 6
section: Results
kicker: Results and research contribution
heading: Less toxicity. Better understanding of the trade-off.
badge: actual
source: 'Frozen S22 and S21 report tables, via data/research.json'
---

<ResultsStory />

<!--
⏱ 1:00 · total 5:50 · every number comes from data/research.json (frozen research tables)

Looking at this graph, the vertical axis represents tumor control, where higher is better, and the horizontal axis represents severe-neutropenia days, where lower is better.

[click] Ideally, we want to move toward this top-left region.

[click] (Optional bridge: "Here is the optimized dosing rule and other reinforcement learning agents, and here are our methods.")

[click] Across our held-out evaluation, our final model reduced severe-neutropenia days by approximately 53% compared with an optimized dosing rule.

[click] What's particularly interesting is that among simulated patients susceptible to neutropenia, approximately 57% of cases exceeded our research toxicity budget under the optimized rule, compared with only 14% under our model.

[click] We also evaluated an earlier version of our approach against adaptations of published methods, with promising exploratory results at matched toxicity.

[click] However, our final model achieved lower overall tumor control than the optimized rule, and superiority at matched toxicity remains unproven.

Our next objective is to improve tumor control while preserving the toxicity benefits we've achieved.

(Numbers if asked: 3.95 vs 8.35 severe days; tumor control 0.25 vs 0.36; 425 susceptible cases; 200 virtual patients × 4 neutrophil models. The subgroup analysis is descriptive. The 10-day budget is a research choice, not a clinical limit.)
-->

---
clicks: 1
section: Demo
kicker: Conclusion and live demonstration
heading: Toward more personalized chemotherapy
badge: actual
badgeText: Live demo · real screenshot
---

<DemoTransition />

<!--
⏱ 0:35 · total 6:25 · the demo link opens in a new tab; the deck stays open

Ultimately, OncoRL is a research contribution rather than a clinical product.

We've demonstrated that reinforcement learning can learn dosing strategies that substantially reduce simulated chemotherapy toxicity, particularly in patients who struggle to tolerate treatment.

There is still a significant gap between simulating a patient and treating a real human being. But as physiological models become more accurate, research like this could contribute toward intelligent systems that support oncologists in making more personalized treatment decisions.

[click] We've also built an interactive demonstration where you can see how our actual trained agents treat the same virtual patient differently.

Let me show you how that works.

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
- The gray line is the rule frontier: what tuned dosing rules reach at each toxicity level. Bayesian LexTD3 sits close to it.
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

---
section: Backup
kicker: Backup 6 · Inside the agent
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
kicker: Backup 7 · Technical detail
heading: The equations behind the virtual patient
badge: backup
source: 'docs/pharmacometric_v2.md §2 · src/oncorl/pmx/pk.py, anc.py, tumor.py'
---

<EquationsDetail />

<!--
Backup, for questions about the mathematics.
- Three published models, coupled through one dose record: PK gives the plasma concentration C, which drives the neutrophil chain; a separate kinetic exposure A drives tumor shrinkage, with a resistance term that weakens later courses.
- Parameter values vary between patients (published between-patient and between-course variability), which is what makes the population.
-->
