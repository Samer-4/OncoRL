# Presenter guide

For either team member. Your spoken script is the source of truth for the main presentation: every slide shows one
idea, and each animation step appears at the sentence that needs it. This guide repeats the script with the click cues,
gives the timings, and answers likely questions. Every number comes from `data/research.json` (the frozen research
tables and the demo's own cache) and is checked by `npm run verify:data`.

**One-sentence version.** We built virtual patients from published pharmacological models and trained a reinforcement
learning agent that estimates each patient's sensitivity and prioritizes toxicity when necessary; in simulation it had
53% fewer severe-neutropenia days than a strong optimized dosing rule, at the cost of some tumor control.

## Timing

| slide | title | clicks | time | running total |
|---|---|---|---|---|
| 1 | OncoRL (title) | 1 | 0:30 | 0:30 |
| 2 | One cancer. One drug. | 2 | 0:25 | 0:55 |
| 3 | How is a chemotherapy dose decided? | 3 | 0:40 | 1:35 |
| 4 | Too much or too little? | 3 | 0:45 | 2:20 |
| 5 | How do we simulate a human response? | 3 | 0:35 | 2:55 |
| 6 | From one patient to many | 3 | 0:30 | 3:25 |
| 7 | Observe. Decide. Learn. | 3 | 0:20 | 3:45 |
| 8 | What makes our agent different? | 3 | 0:35 | 4:20 |
| 9 | Learning to adapt treatment | 3 | 0:30 | 4:50 |
| 10 | Less toxicity. Better understanding of the trade-off. | 6 | 1:00 | 5:50 |
| 11 | Toward more personalized chemotherapy | 1 | 0:35 | 6:25 |
| demo | live walkthrough ([`DEMO_GUIDE.md`](DEMO_GUIDE.md)) | | about 2:00 | |
| 12 to 18 | backup slides, only for questions | | | |

The times assume about 165 words per minute. The script as written is about 1,040 words, so it runs about 6:15 to
6:45 before the demo; the presenter countdown is set to 6 minutes. **If you need to land closer to 5:00**, these
sentences can go without breaking the story: slide 2 "Rather than trying to solve chemotherapy dosing..."; slide 4
"When these cells fall to dangerously low levels..." (the slide still shows the term); slide 5 "By combining these
models..."; slide 9 "The objective is to respond to what is happening..."; slide 11 "There is still a significant
gap..." (keep it if anyone in the room is clinical). Together that is about 45 seconds.

Presenter view: open `/#/presenter/1`. It shows these notes with the `[click]` cues, the countdown timer and the next
step. Right arrow or Space advances one step; Left goes back one step (the animation plays in reverse).

## Script and cues

`[click]` = press the right arrow. Each reveal is placed at the sentence it supports.

### Slide 1 · OncoRL (0:30)

On screen: the title, your names, Prof. Yifan Hu and Northeastern University, the "Research project | Simulation-based"
label, and the dosing agent connected to a virtual patient.

> Our project is called OncoRL. We've essentially built a reinforcement learning agent that learns how to optimize
> chemotherapy dosing.
>
> `[click]` (a dose travels to the patient; three status marks appear) This is a research project rather than a
> finished clinical product. We've built upon existing published research to investigate whether we can improve how
> chemotherapy doses are personalized. Our agent has been evaluated in simulation, but it hasn't been clinically tested
> on real patients.

Transition: "To make this problem more manageable, we focused on a specific cancer and chemotherapy drug."

### Slide 2 · One cancer. One drug. (0:25)

> `[click]` (the cancer spreads; the label) Specifically, we're focusing on HER2-negative metastatic breast cancer
> `[click]` (the docetaxel infusion connects to the patient) and a chemotherapy drug called docetaxel, which is used to
> treat this type of cancer.
>
> Rather than trying to solve chemotherapy dosing across every cancer and every drug, we narrowed our research to this
> particular treatment setting.

Transition: "To understand what we're trying to automate, let's first look at how an oncologist makes a dosing
decision."

### Slide 3 · How is a chemotherapy dose decided? (0:40)

> Typically, an oncologist follows an established treatment protocol, but they also have to consider information
> specific to each patient, `[click]` (three information cards slide to the oncologist) such as blood reports, tumor
> scans and how the patient responded to previous treatment.
>
> `[click]` (a dose within the protocol goes to the patient; the visit repeats) Based on that information, they adjust
> the treatment when necessary.
>
> `[click]` (many different patients; the question) The difficulty is that there isn't a one-size-fits-all dosing
> strategy. Different patients respond differently, and those responses can change throughout treatment.
>
> What we're interested in is whether a single intelligent agent could learn to adapt its dosing decisions across a
> variety of patients, potentially supporting oncologists in making these personalized decisions.

Transition: "But what exactly makes choosing the right chemotherapy dose so difficult?"

### Slide 4 · Too much or too little? (0:45)

> `[click]` (dose to "more": the tumor shrinks, the neutrophils disappear, "Greater toxicity", then the term) If we
> administer too much chemotherapy, we can damage healthy cells, including neutrophils, which are responsible for
> helping our bodies fight infections.
>
> When these cells fall to dangerously low levels, a condition called severe neutropenia, patients become vulnerable
> to potentially life-threatening infections.
>
> `[click]` (dose to "less": the neutrophils return, the tumor grows) On the other hand, if we administer too little
> chemotherapy, we may not be controlling the cancer effectively.
>
> `[click]` (two patients, the same dose, different results; the tagline) What makes this particularly challenging is
> that the same dose can produce very different outcomes in two different patients.
>
> So we're essentially trying to find a personalized balance between tumor control and treatment toxicity.

Transition: "Obviously, we can't train an agent by experimenting with chemotherapy doses on real patients. So we first
had to build our own virtual patient."

### Slide 5 · How do we simulate a human response? (0:35)

> `[click]` (the three published equations appear along the bottom) We built our simulation environment using
> differential equations derived from published pharmacokinetic and pharmacodynamic models.
>
> `[click]` (docetaxel enters; the drug level rises and falls) Pharmacokinetics essentially describes what the body
> does to the drug, including how it moves through the body and is eliminated.
>
> `[click]` (the drug acts on the tumor and the neutrophils) Pharmacodynamics describes what the drug does to the body,
> which in our case means how it affects the tumor and the patient's neutrophil count.
>
> By combining these models, we created a virtual environment in which we can simulate the consequences of different
> chemotherapy doses over time.

Transition: "But simulating just one patient wouldn't solve our problem, because every patient is biologically
different."

### Slide 6 · From one patient to many (0:30)

> `[click]` (three characteristics vary) We then varied the biological parameters within our environment `[click]`
> (one patient becomes many; three example profiles) to create a population of simulated patients. Some patients
> process chemotherapy differently, some have tumors that respond particularly well to the drug, and others are much
> more susceptible to severe neutropenia.
>
> `[click]` (the message and the counts) This allows us to expose our agent to a wide variety of patient responses,
> rather than training it to optimize treatment for just one individual.

On screen: "1,000 virtual patients for training", each simulated under 4 published neutrophil models, and a further 200
patients for the final test. If asked about scale, see "How many virtual patients?" below.

Transition: "Once we had this population of virtual patients, we could finally start teaching our agent how to make
dosing decisions."

### Slide 7 · Observe. Decide. Learn. (0:20)

> Reinforcement learning is essentially a way of teaching an agent to make decisions by learning from their
> consequences.
>
> Our agent `[click]` (1 · Observe: blood tests, tumor scans, previous doses) observes information about a patient,
> `[click]` (2 · Decide: a dose) selects a chemotherapy dose `[click]` (3 · Learn: the feedback; the loop repeats) and
> receives feedback from the simulated treatment outcomes. By repeating this process across thousands of simulated
> treatment episodes, it learns a dosing strategy.

No transition: continue straight to slide 8.

### Slide 8 · What makes our agent different? (0:35)

> We experimented with several different algorithms before arriving at our final proposed architecture, called
> Bayesian Lexicographic TD3.
>
> There are two main ideas behind it.
>
> `[click]` (1: candidate patients; blood tests arrive; the estimate narrows) First, Bayesian inference allows the agent
> to update its understanding of an individual patient's sensitivity as more treatment information becomes available.
>
> `[click]` (2: predicted toxicity rises above "excessive"; the priority moves to reducing toxicity) Second, we train
> the agent to prioritize reducing toxicity when predicted toxicity becomes excessive, and to focus on improving tumor
> control otherwise.
>
> `[click]` (the name, built from the two ideas) This is particularly important for patients who are susceptible to
> severe neutropenia.

Note on order: as requested, the technical name appears on screen only at the end, after both ideas, but your script
says it first. Both work. If you want the words to match the screen, say "our final proposed architecture" at the start
and "That's Bayesian Lexicographic TD3" at the last click; the words are otherwise unchanged.

Transition: "So what does this actually look like when our agent treats a patient?"

### Slide 9 · Learning to adapt treatment (0:30)

Real cached data: the demo's default patient P02 (Hansson 2010 neutrophil model, noisy measurements, Bayesian LexTD3
seed 0). One illustrative example, not evidence of overall superiority.

> `[click]` (days 0 to 66: doses 93, 44, 77, then 5 after a very low blood count) Here we're looking at one of our
> virtual patients going through treatment.
>
> `[click]` (the rest of the course, to day 189) As treatment progresses, the agent receives new observations and
> adjusts its dosing decisions accordingly.
>
> The objective is to respond to what is happening with this particular patient, rather than following the exact same
> dosing strategy throughout treatment.
>
> `[click]` (the optimized rule's course on the same patient, in gray) This is one example of how our agent behaves,
> but to understand whether it actually performs well, we need to look at the results across our entire held-out test
> population.

On screen for P02: Bayesian LexTD3 had 7.75 severe days and shrank the tumor by 63%; the optimized rule had 12 severe
days and shrank it by 72%. The same trade-off as the population result, in one patient.

Transition: "So how well did our approach perform across different patients?"

### Slide 10 · Less toxicity. Better understanding of the trade-off. (1:00)

> Looking at this graph, the vertical axis represents tumor control, where higher is better, and the horizontal axis
> represents severe-neutropenia days, where lower is better.
>
> `[click]` (the "better" corner) Ideally, we want to move toward this top-left region.
>
> `[click]` (the optimized rule and other RL agents, then our methods; Bayesian LexTD3 is circled) Your script has no
> sentence here; pause for a second, or say "Here is the optimized dosing rule and other reinforcement learning agents,
> and here are our methods."
>
> `[click]` (53%) Across our held-out evaluation, our final model reduced severe-neutropenia days by approximately 53%
> compared with an optimized dosing rule.
>
> `[click]` (57% vs 14%) What's particularly interesting is that among simulated patients susceptible to neutropenia,
> approximately 57% of cases exceeded our research toxicity budget under the optimized rule, compared with only 14%
> under our model.
>
> `[click]` (the earlier study: separate cohort, earlier model, adapted published methods) We also evaluated an earlier
> version of our approach against adaptations of published methods, with promising exploratory results at matched
> toxicity.
>
> `[click]` (back to the final test: the caveats and the next-goal arrow) However, our final model achieved lower
> overall tumor control than the optimized rule, and superiority at matched toxicity remains unproven.
>
> Our next objective is to improve tumor control while preserving the toxicity benefits we've achieved.

Numbers if asked: 3.95 vs 8.35 severe days on average; tumor control 0.25 vs 0.36; 425 susceptible cases; 200 virtual
patients × 4 neutrophil models. The subgroup analysis is descriptive. The 10-day budget is a research choice, not a
clinical limit. The earlier-version comparison (S21) used a separate cohort and is kept visually separate.

### Slide 11 · Toward more personalized chemotherapy (0:35)

> Ultimately, OncoRL is a research contribution rather than a clinical product.
>
> We've demonstrated that reinforcement learning can learn dosing strategies that substantially reduce simulated
> chemotherapy toxicity, particularly in patients who struggle to tolerate treatment.
>
> There is still a significant gap between simulating a patient and treating a real human being. But as physiological
> models become more accurate, research like this could contribute toward intelligent systems that support oncologists
> in making more personalized treatment decisions.
>
> `[click]` (the demo screenshot, link and QR code) We've also built an interactive demonstration where you can see how
> our actual trained agents treat the same virtual patient differently.
>
> Let me show you how that works.

Then open the demo (button or QR code; it opens a new tab) and follow [`DEMO_GUIDE.md`](DEMO_GUIDE.md): default patient
P02, Play, the belief panel, P09, Population Results.

## Backup slides (for questions)

| slide | content |
|---|---|
| 12 · Backup 1 | the actual architecture: 27 + 16 = 43 inputs, belief tracker, TD3 actor, protocol hold; training-only critics and the lexicographic actor update |
| 13 · Backup 2 | the simulator: models, protocol, observations, outcomes, validity |
| 14 · Backup 3 | full S22 results with 95% intervals, the rule frontier and the matched-toxicity contrasts |
| 15 · Backup 4 | susceptible vs tolerant cases |
| 16 · Backup 5 | limitations |
| 17 · Backup 6 | what the agent believed about P02: 45% before treatment, 15% after the first course (dose 93 to 44), under 1% after three courses; 41 severe days on a fixed full-dose schedule |
| 18 · Backup 7 | the full PK, neutrophil and tumor equations |

## The contribution in plain words

1. **A virtual patient built from published models**, so an agent can learn dosing without risk to anyone.
2. **A Bayesian belief tracker** that turns each patient's blood tests and scans into an estimate of how that patient
   responds, updated at every visit from measurements only.
3. **A lexicographic (toxicity-first) training objective**: while learning, the agent reduces predicted toxicity
   whenever it is above the budget and improves tumor control otherwise.
4. **Honest evaluation** on a held-out cohort with a pre-registered analysis: large toxicity reductions, lower tumor
   control, and no confirmed advantage at matched toxicity yet.

## 30-second version

> OncoRL is a research project on chemotherapy dosing for docetaxel in HER2-negative metastatic breast cancer. Too much
> drug wipes out the neutrophils that fight infection; too little leaves the tumor uncontrolled, and the same dose
> affects patients differently. We built virtual patients from published drug models and trained a reinforcement
> learning agent that estimates each patient's sensitivity and prioritizes toxicity when necessary. In simulation it had
> about half the severe-neutropenia days of a strong optimized dosing rule, with less tumor control. The demo shows it
> treating one virtual patient.

## 60-second version

> OncoRL asks whether reinforcement learning can personalize chemotherapy dosing. We focus on one cancer and one drug:
> HER2-negative metastatic breast cancer and docetaxel. An oncologist adjusts the dose from blood tests, scans and the
> response to previous treatment, because too much chemotherapy causes severe neutropenia, too little doesn't control
> the cancer, and the same dose affects patients differently.
>
> We built a virtual patient from published pharmacokinetic and pharmacodynamic models and varied its biology to create
> a population. Our agent observes, decides and learns from simulated outcomes. Our final model, Bayesian
> Lexicographic TD3, adds two ideas: it updates its estimate of each patient's sensitivity as measurements arrive, and
> it is trained to prioritize reducing toxicity whenever predicted toxicity is excessive.
>
> On 200 held-out virtual patients it had 53% fewer severe-neutropenia days than an optimized dosing rule, and among
> susceptible cases 14% went over our research toxicity budget versus 57%. Tumor control was lower, and an advantage at
> matched toxicity is unproven; improving tumor control is our next goal. It's simulation research, not a clinical tool.

## Questions and defensible answers

**Why reinforcement learning instead of supervised learning?**
Dosing is a sequence of decisions whose consequences arrive days later, and each dose changes what happens next.
Supervised learning needs labeled "correct" doses, which don't exist. Reinforcement learning learns a whole policy
from the simulated consequences of its own decisions over a full course of treatment.

**Why not simply reduce chemotherapy doses?**
Lowering doses does reduce toxicity, but it costs tumor control. The real question is how much tumor control you get
at a given level of toxicity. On that measure, a dosing rule tuned to the same toxicity level reaches similar tumor
control in our test (the gray rule frontier in backup 3), so our method's advantage at matched toxicity is not
established. That is exactly what we want to improve next.

**Why use Bayesian inference?**
Each patient's sensitivity is unknown at the start. The tracker keeps a set of plausible patient profiles and
reweights them as measurements arrive, so the policy gets a patient-specific estimate of what the next dose will do.
Its predictions of the next course's lowest neutrophil count improve sharply after the first course (error 1.38 to
0.45 log units). It uses only past measurements and the doses actually given. Backup 6 shows its real estimates for
P02: 45% before treatment, 15% after the first course, under 1% after three.

**Is your model better than conventional dosing rules?**
It had 53% fewer severe-neutropenia days than our optimized rule (3.95 vs 8.35 on average) and fewer simulated cases
over budget (7.6% vs 30.3%), but lower tumor control (0.25 vs 0.36). The pre-registered test of superiority at matched
toxicity was not established. Also, the optimized rule is a strong simulated benchmark, not a measurement of how
oncologists actually dose.

**Is the model clinically usable?**
No. It is simulation research on synthetic patients. It has had extensive simulation-based evaluation, but no clinical
testing. The combined simulator is numerically verified, not clinically validated, and nothing here is a dosing
recommendation.

**What about existing medications for neutropenia?**
Supportive treatments such as G-CSF already exist and are widely used. Our simulator doesn't model them. Adaptive
dosing is a different, potentially complementary part of toxicity management. We have not shown any reduction in
supportive-medication use, infections or hospitalizations.

**Why docetaxel?**
It is a widely used chemotherapy in metastatic breast cancer whose main dose-limiting toxicity is neutropenia, and
published models exist for its pharmacokinetics, its effect on neutrophils (several independent parameter sets) and
lesion-level tumor response. That let us build the simulator from published components. HER2-negative metastatic breast cancer is
the setting the simulator targets; for one of the four neutrophil parameter sets (Hansson 2010) the HER2 status of the
source trial is not reported, which the validation report records.

**Why does a tumor sometimes grow in the demo?**
Some virtual patients have low tumor sensitivity, and the tumor model includes resistance that makes later courses
less effective. The environment only models docetaxel dosing, so the agent cannot switch drugs or add treatments; no
dose adjustment can fix drug resistance.

**What did the Bayesian component actually improve?**
Compared with the same method without it (LexTD3): slightly higher tumor control (0.25 vs 0.22, not significant),
comparable toxicity (a pre-registered criterion that was met), a little more drug for tolerant patients and similar
protection for sensitive ones (14% vs 16% over budget). The pre-registered matched-toxicity gain (+0.014) was
inconclusive. The Bayesian features helped standard TD3 more than they helped LexTD3.

**What is the next step?**
Improve tumor control while keeping the toxicity reduction: a stronger belief tracker (larger prior, rejuvenation),
better use of tolerant patients' headroom, then stronger simulator validation and, eventually, evidence from real
clinical data.

**How many virtual patients?**
Be precise; three different counts are easy to mix up.

- Training: 1,000 unique virtual training patients (cohort ledger, index 0). Each training episode draws one of them
  and one of the 4 published neutrophil models, so there are 4,000 patient-model combinations. A training run is
  3,000 episodes; each method was trained 5 times (seeds). "Thousands of episodes" does not mean thousands of unique
  patients.
- The Bayesian prior: 1,000 candidate profiles, built from 250 training patients × 4 neutrophil models. Not 1,000
  independent patients.
- Final test: 200 different virtual patients × 4 neutrophil models (800 cases), never used in training.

**What are the equations on slide 5?**
The published model structures the simulator implements: a three-compartment drug model (Ozawa 2007), a
neutrophil-maturation chain (Friberg 2002 structure, four published parameter sets) and a lesion-level tumor model
(Krishnan 2021). Backup 7 has the full set.

**Other quick answers**

- *What is TD3?* Twin Delayed Deep Deterministic policy gradient (Fujimoto et al. 2018): an actor-critic algorithm for
  continuous actions such as a dose.
- *Is 10 days a clinical limit?* No. It is a research budget for severe-neutropenia days over 189 days.
- *Does the agent guarantee safety?* No. The toxicity-first priority shapes training only; it is not a hard-coded rule
  at each visit. The protocol's standard hold (no dose if the measured count is below 1.5) still applies.
- *Does the agent learn from each demo patient?* No. Learning happens only in simulation during training. In the demo
  the trained agent is frozen: it reads new observations and updates its estimate of the patient, but does not retrain.
- *Did you beat published methods?* An earlier version of our model, on a separate cohort and in an exploratory
  analysis, had higher tumor control at matched toxicity than recurrent TD3 and two optimal-control methods. The
  published methods were adapted, not exactly reproduced, and the final model was not compared with them.

## Numbers to remember

| claim | value | source |
|---|---|---|
| severe-neutropenia days, Bayesian LexTD3 vs optimized rule | 3.95 vs 8.35 (53% fewer) | S22 `arms_test_medium.csv` |
| tumor control score, Bayesian LexTD3 vs rule | 0.25 vs 0.36 | same |
| over budget, all cases | 7.6% vs 30.3% | same |
| over budget, susceptible cases (425) | 14% vs 57% | S22 `subgroups_test_medium.csv` |
| confirmatory superiority comparisons established | 0 of 4 | S22 `contrasts_test_medium.csv` |
| test cohort | 200 virtual patients × 4 neutrophil models | S22 report |
| training | 1,000 unique virtual training patients; 3,000 episodes per run × 5 seeds | cohort ledger, `training_summary.csv` |
| Bayesian prior | 1,000 profiles = 250 training patients × 4 models | `bayes_lex_architecture.md` |
| slide 9, P02 | 7.75 severe days, tumor shrank 63% (Bayesian LexTD3) vs 12 severe days, 72% (rule) | demo episode cache |

## Never say

- that the model is clinically validated, safe, or ready for patients; or that it is completely untested (it was
  extensively evaluated in simulation);
- that it improved tumor control over the optimized rule, or beat it at matched toxicity;
- that it reduced infections, hospitalizations, mortality, G-CSF use or clinician workload;
- that the 10-day budget is a clinical threshold;
- that the agent retrains on each patient in the demo, or sees the patient's true parameters;
- that the prior's 1,000 profiles, or thousands of training episodes, are that many unique patients;
- that our final model beat the published methods (only the earlier model was compared, on a separate cohort);
- that P02 shows our model is better: it is one illustrative example.
