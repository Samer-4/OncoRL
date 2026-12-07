# Presenter guide

For either team member. The slides tell the story visually; this guide is the spoken script, the click cues, the
timings and the answers to likely questions. Every number here comes from `data/research.json` (the frozen research
tables) and is checked by `npm run verify:data`.

**One-sentence version of the project.** We built virtual patients from published pharmacological models and trained
a reinforcement learning agent that estimates each patient's sensitivity and puts toxicity first; in simulation it cut
severe-neutropenia days by 53% against a strong optimized dosing rule, at the cost of some tumor control.

## Timing (core talk about 4:45)

| slide | title | clicks | time | running total |
|---|---|---|---|---|
| 1 | Same chemotherapy. Different patients. | 4 | 0:30 | 0:30 |
| 2 | Too little. Too much. Somewhere in between. | 4 | 0:35 | 1:05 |
| 3 | How do we simulate a patient? | 4 | 0:40 | 1:45 |
| 4 | How does the agent learn? | 5 | 0:35 | 2:20 |
| 5 | Understanding the patient. Prioritizing toxicity. | 5 | 0:50 | 3:10 |
| 6 | Reducing toxicity without losing sight of tumor control | 7 | 1:05 | 4:15 |
| 7 | From simulated patients to more personalized treatment | 4 | 0:30 | 4:45 |
| demo | live walkthrough ([`DEMO_GUIDE.md`](DEMO_GUIDE.md)) | | about 2:00 | |
| 8 to 12 | backup slides, only for questions | | | |

Presenter view: open `/#/presenter/1`. It shows these notes with the `[click]` cues, a countdown timer (5 minutes) and
the next step. Right arrow or Space advances one step; Left goes back one step (the animation reverses).

## Script and cues

`[click]` = press the right arrow. Speak at the cue, not before: each reveal supports the sentence after it.

### Slide 1 · Same chemotherapy. Different patients. (0:30)

On screen: two virtual patients, each with a tumor (red) and a sample of neutrophils (blue). Concept illustration.

> Our project is called OncoRL, and we're exploring how reinforcement learning can personalize chemotherapy dosing.
> Specifically, we're looking at a drug called docetaxel and its use in treating metastatic breast cancer.
>
> `[click]` Imagine two patients receiving the exact same chemotherapy dose.
>
> `[click]` One responds well and tolerates the treatment.
>
> `[click]` The other develops severe side effects: their healthy white blood cells, the neutrophils, drop sharply.
> Notice that their tumor still responds. How the tumor responds and how much toxicity a patient experiences are two
> different things.
>
> Oncologists follow established treatment protocols, but they have to adjust them based on each patient's blood tests,
> medical history and response to previous treatment.
>
> `[click]` That led us to our research question: could we build a single intelligent agent that learns how to adapt
> chemotherapy dosing across different patients, rather than developing a separate model for every individual?

Transition: *But why is finding the right dose so difficult?*

### Slide 2 · Too little. Too much. Somewhere in between. (0:35)

On screen: one patient's tumor and neutrophils driven by an exposure slider. The curves are conceptual.

> The difficulty with chemotherapy is that it doesn't exclusively target cancer cells. It also affects healthy cells.
>
> `[click]` If we give too little, the tumor barely responds. That's insufficient tumor control.
>
> `[click]` If we give too much, the tumor shrinks, but healthy neutrophils collapse too. That's neutropenia: an
> abnormally low neutrophil count. Neutrophils fight infection, so severe neutropenia leaves patients vulnerable to
> potentially life-threatening infections.
>
> `[click]` So the challenge isn't finding the dose that kills the most cancer cells. It's finding a balance between
> treating the cancer and protecting the patient. And that balance is different for every patient: for a more
> sensitive patient, neutrophils fall at much lower doses.
>
> `[click]` What makes this harder is that a dose's consequences can take days or weeks to appear. Every dose depends
> on how the patient responded to the last one. It is a sequence of decisions, not a single prediction.
>
> We wanted to investigate whether an agent could learn that balance, but we cannot train an agent by experimenting on
> real cancer patients.

Transition: *So our first step was to build a virtual patient.*

### Slide 3 · How do we simulate a patient? (0:40)

On screen: the same patient, then the PK and PD panels, then a population. Curve shapes are illustrative; the real
models are named in the footer (backup 2 has details).

> We built a virtual patient environment using published pharmacokinetic and pharmacodynamic models.
>
> `[click]` Pharmacokinetics describes what the body does to the drug: how it spreads through the body and how it's
> eliminated.
>
> `[click]` Pharmacodynamics describes what the drug does to the body: here, its effect on the tumor, and on healthy
> neutrophils, which drop after each dose and then recover. The red zone is severe neutropenia.
>
> `[click]` By varying the biological parameters, we generate many synthetic patients. Same scientific framework,
> different biology: some process the drug differently, some tumors respond strongly or poorly, and some patients are
> especially susceptible to neutropenia.
>
> `[click]` This let our agent experience thousands of simulated treatment episodes without putting a real patient at
> risk. Each training run is 3,000 episodes, drawn from 1,000 synthetic training patients and four published
> neutrophil models.

Transition: *Now that we have an environment that simulates how different patients respond to chemotherapy, we need
something that can learn how to make dosing decisions within it.*

### Slide 4 · How does the agent learn? (0:35)

On screen: the agent, the same virtual patient, the loop.

> Reinforcement learning is essentially a way of teaching an agent to make a sequence of decisions by learning from
> their consequences.
>
> `[click]` Our agent observes what a clinic could actually measure: blood tests, tumor scans and the doses given so
> far.
>
> `[click]` It then chooses a dose. Any level on a continuous scale, not just a few preset options.
>
> `[click]` The virtual patient responds over the following weeks: the tumor changes, and the neutrophil count dips
> and recovers.
>
> `[click]` New observations come back to the agent. Separately, during training, the simulator scores the outcome:
> tumor control and severe-neutropenia days. That feedback is used only to learn. The agent never sees the patient's
> true hidden parameters.
>
> `[click]` Through thousands of simulated treatment episodes, it learns which dosing decisions lead to better
> outcomes. Unlike a traditional prediction model that estimates the response to a single dose, the agent learns a
> whole sequence of dosing decisions over an entire course of treatment.

If there is time: *Learning happens only in simulation. In the demo the trained policy is frozen: it reads new
observations and updates its patient estimates, but it does not retrain on each patient.*

Transition: *Standard reinforcement learning gives us a way to learn dosing strategies. But we wanted our agent to do
two more things: understand individual patient sensitivity, and prioritize toxicity when necessary.*

### Slide 5 · Understanding the patient. Prioritizing toxicity. (0:50)

On screen: left, an illustration of candidate response profiles; right, the agent's actual cached estimates for the
demo's patient P02 (Bayesian LexTD3, seed 0, Hansson 2010, noisy labs). Then the priority rule, then the pipeline.

> We tried several reinforcement learning architectures before arriving at our final model, Bayesian Lexicographic
> TD3. Despite the name, there are two simple ideas behind it.
>
> The first is Bayesian inference. `[click]` When treatment begins, we don't know exactly how this patient will
> respond. There are many possibilities. On the right are the agent's real estimates for the demo's patient P02:
> before treatment, it gives a 45% chance that this patient could take full-dose treatment and stay within our budget.
>
> `[click]` After the first course of blood tests, profiles that don't match the measurements become less plausible.
> The estimate drops to 15%, and the agent lowers the dose from 93 to 44.
>
> `[click]` After more doses, blood tests and the first tumor scan, it is under 1%. The agent has learned this patient
> is very sensitive, and in the simulation P02 really is: 41 severe days on a fixed full-dose schedule. These are
> probabilities, not certainty. The true parameters stay hidden.
>
> The second idea is lexicographic reinforcement learning. `[click]` Instead of combining tumor control and toxicity
> into one fixed weighted score, we train the agent to put toxicity first whenever predicted toxicity exceeds a budget,
> and to improve tumor control otherwise. This priority shapes training. It is not a hard-coded rule at every visit,
> and it can't guarantee safety. The 10-day budget is a research choice, not a clinical limit.
>
> `[click]` Together: observations feed the belief tracker, the belief feeds the learned policy, and the policy
> proposes a dose, with the standard protocol still holding treatment when the measured count is too low. That's
> Bayesian Lexicographic TD3. This matters most for patients susceptible to severe neutropenia.

Transition: *So how well did this approach work?*

### Slide 6 · Reducing toxicity without losing sight of tumor control (1:05)

On screen: actual S22 results (final held-out test), then the susceptible subgroup, then the separate S21 benchmark,
then back to S22 with the rule frontier.

> `[click]` This chart shows our final, held-out test. The vertical axis is tumor control: higher is better. The
> horizontal axis is severe-neutropenia days: lower is better. Ideally we want to be in the top left.
>
> `[click]` Here's our optimized dosing rule, a strong tuned benchmark, and standard reinforcement learning agents near
> it.
>
> `[click]` And here are our methods, in red, far to the left.
>
> `[click]` Across 200 virtual patients under four different neutrophil models, Bayesian LexTD3 reduced
> severe-neutropenia days by about 53% compared with the optimized rule: 3.95 versus 8.35 days. The arrow is honest:
> tumor control was also lower, 0.25 versus 0.36.
>
> `[click]` The results were most striking for patients susceptible to neutropenia. Under the optimized rule, about
> 57% of these simulated cases went over our toxicity budget. Under our model, 14%. Each dot is about one percent of
> 425 evaluated cases. This is a descriptive subgroup analysis.
>
> `[click]` We also compared an earlier version of our approach with adaptations of published methods, on a separate
> cohort. At matched toxicity, it showed higher tumor control than recurrent TD3 and both optimal-control approaches,
> in an exploratory analysis. The tree-search comparisons were inconclusive or not comparable, and one tree-search
> variant had less toxicity but almost no tumor control.
>
> `[click]` So, back to our final model. The gray line shows what tuned dosing rules reach at each toxicity level, and
> Bayesian LexTD3 sits close to it. We haven't shown that it beats the optimized rule, or LexTD3, at matched toxicity.
> That is our next challenge: move up, improving tumor control while keeping these toxicity benefits.

### Slide 7 · From simulated patients to more personalized treatment (0:30)

> OncoRL is a research contribution, not a clinical product.
>
> `[click]` Our agent adapts dosing using each patient's own observations.
>
> `[click]` It substantially reduced simulated chemotherapy toxicity: 53% fewer severe-neutropenia days than the
> optimized rule, especially for patients who struggle to tolerate treatment.
>
> `[click]` Our next objective is to keep those toxicity benefits while improving tumor control.
>
> There is still a considerable gap between a simulated patient and a real human being. But as physiological models
> become more accurate, research like this could contribute toward systems that help oncologists make more
> personalized treatment decisions.
>
> `[click]` Rather than just showing you numbers, we built an interactive demonstration where you can watch our trained
> agents treat the exact same virtual patient differently. Let me walk you through it.

Then open the demo (button or QR code; it opens a new tab) and follow [`DEMO_GUIDE.md`](DEMO_GUIDE.md):
default patient P02, Play, the belief panel, P09, Population Results.

## The contribution in plain words

1. **A virtual patient built from published models**, so an agent can learn dosing without risk to anyone.
2. **A Bayesian belief tracker** that turns each patient's blood tests and scans into an estimate of how that patient
   responds, updated at every visit from measurements only.
3. **A lexicographic (toxicity-first) training objective**: while learning, the agent reduces predicted toxicity
   whenever it is above the budget and improves tumor control otherwise.
4. **Honest evaluation** on a held-out cohort with a pre-registered analysis: large toxicity reductions, lower tumor
   control, and no confirmed advantage at matched toxicity yet.

## 30-second version

> Two patients can get the same chemotherapy dose and react very differently: one tolerates it, the other's
> infection-fighting neutrophils crash. We built virtual patients from published drug models and trained a
> reinforcement learning agent that estimates each patient's sensitivity from their blood tests and puts toxicity
> first. In simulation it cut severe-neutropenia days by about half compared with a strong optimized dosing rule,
> though with less tumor control. The demo lets you watch it treat one virtual patient.

## 60-second version

> Chemotherapy dosing is a balancing act: too little and the tumor isn't controlled, too much and neutrophils, the
> white blood cells that fight infection, drop to dangerous levels. Patients differ, and a dose's effects appear days
> later, so it's a sequence of decisions.
>
> We built virtual patients for docetaxel in metastatic breast cancer from published pharmacokinetic and
> pharmacodynamic models, and trained a reinforcement learning agent inside that simulator. Our final model, Bayesian
> LexTD3, adds two ideas: a Bayesian tracker that learns how sensitive this particular patient is from their
> measurements, and a training objective that puts toxicity first whenever it's predicted to exceed a budget.
>
> On 200 held-out virtual patients it had 53% fewer severe-neutropenia days than an optimized dosing rule. Among
> patients susceptible to neutropenia, 14% went over our toxicity budget versus 57% with the rule. Tumor control was
> lower, though, and we haven't shown an advantage at matched toxicity. That's our next goal. It's simulation research,
> not a clinical tool.

## Questions and defensible answers

**Why reinforcement learning instead of supervised learning?**
Dosing is a sequence of decisions whose consequences arrive days later, and each dose changes what happens next.
Supervised learning needs labeled "correct" doses, which don't exist. Reinforcement learning learns a whole policy
from the simulated consequences of its own decisions over a full course of treatment.

**Why not simply reduce chemotherapy doses?**
Lowering doses does reduce toxicity, but it costs tumor control. The real question is how much tumor control you get
at a given level of toxicity. On that measure, a dosing rule tuned to the same toxicity level reaches similar tumor
control in our test (the gray line on slide 6), so our method's advantage at matched toxicity is not established.
That is exactly what we want to improve next.

**Why use Bayesian inference?**
Each patient's sensitivity is unknown at the start. The tracker keeps a set of plausible patient profiles and
reweights them as measurements arrive, so the policy gets a patient-specific estimate of what the next dose will do.
Its predictions of the next course's lowest neutrophil count improve sharply after the first course (error 1.38 to
0.45 log units). It uses only past measurements and the doses actually given.

**Is your model better than conventional dosing rules?**
It had 53% fewer severe-neutropenia days than our optimized rule (3.95 vs 8.35 per patient) and fewer patients over
budget (7.6% vs 30.3%), but lower tumor control (0.25 vs 0.36). The pre-registered test of superiority at matched
toxicity was not established. Also, the optimized rule is a strong simulated benchmark, not a measurement of how
oncologists actually dose.

**Is the model clinically usable?**
No. It is simulation research on synthetic patients. The combined simulator is numerically verified, not clinically
validated, and nothing here is a dosing recommendation.

**What about existing medications for neutropenia?**
Supportive treatments such as G-CSF already exist and are widely used. Our simulator doesn't model them. Adaptive
dosing is a different, potentially complementary part of toxicity management. We have not shown any reduction in
supportive-medication use, infections or hospitalizations.

**Why docetaxel?**
It is a widely used chemotherapy in metastatic breast cancer whose main dose-limiting toxicity is neutropenia, and
published models exist for its pharmacokinetics, its effect on neutrophils (several independent parameter sets) and
lesion-level tumor response. That let us build the simulator from published components.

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

**Other quick answers**

- *What is TD3?* Twin Delayed Deep Deterministic policy gradient (Fujimoto et al. 2018): an actor-critic algorithm for
  continuous actions such as a dose.
- *How many patients?* Final test: 200 virtual patients × 4 neutrophil models (800 configurations), 5 training seeds.
  Training: 1,000 synthetic patients. "Thousands of episodes" does not mean thousands of verified unique patients.
- *Is 10 days a clinical limit?* No. It is a research budget for severe-neutropenia days over 189 days.
- *Does the agent guarantee safety?* No. The toxicity-first rule shapes training only; the protocol's standard hold
  (no dose if the measured count is below 1.5) still applies.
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
| training | 3,000 episodes per run × 5 seeds; 1,000 synthetic training patients | `training_summary.csv`, `data.py` |

## Never say

- that the model is clinically validated, safe, or ready for patients;
- that it improved tumor control over the optimized rule, or beat it at matched toxicity;
- that it reduced infections, hospitalizations, mortality or G-CSF use;
- that the 10-day budget is a clinical threshold;
- that the agent retrains on each patient in the demo, or sees the patient's true parameters;
- that our final model beat the published methods (only the earlier model was compared, on a separate cohort).
