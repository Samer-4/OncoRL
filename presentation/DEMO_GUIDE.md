# Live demo walkthrough (after slide 13)

Akash opens the demo from the button or QR code on slide 13. It opens in a new tab, so the deck stays where it is.

- Space (the URL printed on the poster and on slide 13): <https://huggingface.co/spaces/Samer17/OncoRL-Chemotherapy-Dosing>
- Direct app (faster, full window): <https://samer17-oncorl-chemotherapy-dosing.static.hf.space>

**What the demo is.** A static page that replays cached outputs of our trained agents on held-out virtual patients.
Nothing is trained, and no model runs in the browser; the deployed Space is not modified by the presentation. Every
number below was read from the deployed demo's own data (`showcase/data/`) and is checked by `npm run verify:data`.

## The 60 to 90 second path (class presentation)

1. **Default patient P02** (10 s). "This is P02, a virtual patient who is susceptible to neutropenia. The three panels
   are Bayesian LexTD3, LexTD3 without the belief, and the optimized rule, all on the same patient."
2. **Press Play** (30 s). Point at the neutrophil chart once: "the curve is the true simulated count, hidden from the
   agents; the circles are the blood tests they see; red is severe neutropenia; the dashed line at 1.5 is the protocol
   hold." Let it reach day 189 (or press "Skip to day 189"): Bayesian LexTD3 stays within the budget with 7.75 severe
   days and 63% shrinkage; the rule has 12 severe days and 72% shrinkage. "The same trade-off as the population."
3. **Belief panel** (20 s, optional). Open "What has OncoRL learned about this patient?": 45% before treatment, 15%
   after the first course, near zero after the third. "Estimates from measurements only."
4. **Close** (10 s). "One patient shows behavior; the held-out population on slide 11 is the evidence. Thank you."

If time is short, stop after step 2. The sections below are the full walkthrough for longer demos or questions.

## 1. The default patient (P02)

The demo opens on **P02**, Hansson 2010 neutrophil model, noisy measurements, training seed 0. Confirm these settings
in "Advanced research settings" if someone changed them.

Say:

- "P02 was picked by a rule fixed before any strategy was run: the first patient, by draw index, who is susceptible
  to neutropenia under this neutrophil model. No strategy's result was used to choose it."
- "P02's tumor responds strongly to the drug, but P02 is very susceptible to neutropenia: on a fixed full dose every
  visit, the simulation gives 41 severe-neutropenia days, four times our 10-day research budget."
- "This is one illustrative case, not proof that a method is better. The population results are the evidence."

## 2. Three strategies, side by side

The three panels are the defaults:

- **Bayesian LexTD3**: our final method;
- **LexTD3**: the same method without Bayesian patient inference;
- **Optimized dosing rule**: a strong, tuned rule-based benchmark (not learned, and not a record of how every
  oncologist doses).

## 3. Press Play

Point out, once each:

- **Tumor outline**: relative lesion size, the sum of lesion diameters (not volume). The dashed outline is the
  starting size.
- **Neutrophil chart**: the curve is the simulator's true neutrophil count, which the strategies never see. The
  circles are the blood tests a clinic would actually have. The red band is severe neutropenia (below 0.5 × 10⁹/L);
  the dashed line at 1.5 is the protocol threshold: below it at a visit, the dose is withheld.
- **Dose bars**: each administered dose; a cross or diamond marks a hold.
- **Severe-day meter**: cumulative severe-neutropenia days against the 10-day research budget.

Let the course finish (or press "Skip to day 189"). For P02 with seed 0:

| strategy | tumor by day 189 | severe-neutropenia days | total dose (mg/m²) |
|---|---|---|---|
| Bayesian LexTD3 | shrunk by 63% | 7.75 (within budget) | 349 |
| LexTD3 | shrunk by 73% | 10 (at the budget) | 456 |
| Optimized rule | shrunk by 72% | 12 (over budget) | 410 |

Say: "Here our final method kept this sensitive patient within the toxicity budget, but the tumor shrank less. That
is the same trade-off we saw across the whole population."

## 4. Open "What has OncoRL learned about this patient?"

Scrub back to an early day and open the panel. Explain in plain words:

- "Before treatment, the agent's estimate is that P02 has about a 45% chance of tolerating full-dose treatment within
  the budget. After the first course of blood tests it drops to 15%, and after the third course it is near zero."
- The bar chart is the agent's predicted severe days for the next course at four reference doses; the red line is the
  dose it actually gave.
- "How did an earlier prediction turn out?" compares a past prediction with what happened in the simulation.
- "These are estimates from measurements only. The agent never sees the patient's true parameters, and the estimates
  are probabilities, not certainty."

## 5. A challenging patient (P09)

Select **P09**. Its chip shows low tumor response and a red neutropenia marker: P09 is susceptible to neutropenia
under all four neutrophil models.

For P09 with seed 0, the tumor grows under all three strategies:

| strategy | tumor by day 189 | severe-neutropenia days |
|---|---|---|
| Bayesian LexTD3 | grew by 88% | 9 |
| LexTD3 | grew by 96% | 2.5 |
| Optimized rule | grew by 87% | 21.5 (over budget) |

Say:

- "Some simulated tumors respond poorly to this drug however carefully the dose is adjusted."
- "Our environment only models docetaxel dosing. The agent cannot switch drugs or add supportive treatment, so it
  cannot solve drug resistance."
- If asked: LexTD3 has fewer severe days than Bayesian LexTD3 for this patient. Single cases go both ways, which is
  why we report population results.

## 6. Population Results

Switch to the **Population Results** tab:

- "Our methods vs. baselines" is the final S22 study: 200 held-out virtual patients × 4 neutrophil models.
- "Against literature-inspired methods" is the separate S21 study, with our earlier LexTD3 model.

Say: "One patient shows behavior. The held-out population shows performance: across 800 patient and model
configurations, Bayesian LexTD3 had 53% fewer severe-neutropenia days than the optimized rule, with lower tumor
control, and superiority at matched toxicity is not established."

## If something goes wrong

- No internet: the deck still works offline; describe the screenshot on slide 13 instead, and go back to slide 10 (the same patient's real course).
- The demo panels show "unavailable": reset the settings to Hansson 2010, noisy measurements, seed 0.
- The poster QR code and the slide QR code point to the same Space.
