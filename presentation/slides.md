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
kicker: The clinical problem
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
kicker: Building the simulation environment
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

[click] These are the model equations; we won't go through each one.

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
kicker: Our reinforcement learning environment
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

(Details if asked: a dose is held if the measured count is below 1.5 or the request is under 5 mg/m²; a dose advances 21 days, a hold 7; severe neutropenia means a count below 0.5; our toxicity budget is 10 severe days.)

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

(If asked: we also tried multi-agent, SAC and other designs over 23 documented studies; see CLASS_QA_GUIDE.md.)

→ Here's how the pieces fit.
-->

---
clicks: 4
section: How it works
kicker: How our agent works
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

(If asked: the filter's prior is 1,000 candidate profiles, 250 training patients under four neutrophil models; it learns no network weights and never identifies the true parameters. Technical answers: CLASS_QA_GUIDE.md.)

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
kicker: Experimental results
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

(If asked: 425 of the 800 test cases are susceptible; cases over budget overall 7.55% vs 30.25%; the full ablation, confidence intervals, rule frontier and the separate benchmark against published methods are in CLASS_QA_GUIDE.md and docs/research/.)

→ What did we learn?
-->

---
clicks: 1
section: Conclusion
kicker: Conclusion and future work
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

→ Open the demo (button or QR) for 60 to 90 seconds: DEMO_GUIDE.md. Then: "Thank you, we're happy to take questions."
-->
