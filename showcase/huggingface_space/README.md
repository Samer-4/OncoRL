---
title: OncoRL Chemotherapy Dosing Race
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
suggested_hardware: cpu-basic
short_description: Three dosing strategies, the same synthetic patients
---

# OncoRL — The Chemotherapy Dosing Race

**Three treatment strategies. The same virtual patients. Different decisions.**

> **Research simulation only.** Synthetic patients and non-clinically-validated integrated models. Not for medical
> decision-making or drug-dosing recommendations.

Three docetaxel dosing strategies treat the same synthetic patients over a 189-day simulated course:

| strategy | what it is |
|---|---|
| **ANC-guided titration rule** | the tuned κ = 10 rule-based benchmark: start at 80 mg/m², lower by 20 mg/m² after any measured ANC < 0.5, never below 25. Not learned. |
| **TD3 — Structured Critic** | single-actor reinforcement learning with the structured dose-effect critic (OncoRL v2, final experiment) |
| **MATD3 — Coordinated Actors** | sequential coordinated MATD3, n = 1. A toxicity actor proposes a dose and an oncology actor adjusts it by up to ±20 mg/m². |

## Two tabs

**Population Overview** (the default) averages every cached episode:
- 12 showcase patients × 4 published ANC models × exact and noisy labs, giving 96 scenarios;
- for the two learned strategies, all 5 training seeds of each scenario.

It shows:
- **Day-189 summary**, with 95% intervals: mean log tumour reduction, mean days of severe neutropenia (DSN), the
  percentage of episodes with a continuous severe-neutropenia run longer than 7 days, and the mean cumulative
  administered dose.
- **Mean trajectories** on one day axis (days 0–189), each with a 95% band: tumour size as a % of the starting size,
  mean ANC with the 0.5 and 1.5 ×10⁹/L reference lines, the % of scenarios in severe neutropenia, and the cumulative
  dose drawn as steps.
- **Show variability**, which adds one faint line per patient.
- A **breakdown** by ANC model, lab condition, tumour-sensitivity group or patient.

**Explore One Patient** is the synchronised race: the three strategies treat one patient on one shared clock.
- **Visible:** the patient selector.
- **Advanced Research Settings:** the ANC model, the lab condition and the training seed.

## How the averages are calculated

1. **Scenarios.** A scenario is one patient × ANC model × lab condition. All three strategies use the same 96.
2. **Training seeds.** TD3 and MATD3 have 5 independently trained policies, so 480 episodes each.
   - The 5 seed episodes of a scenario are averaged first, so every scenario counts once for every strategy.
   - The rule is deterministic, with exactly one cached episode per scenario (96). It is never copied to match the
     seeds.
3. **Average.** The unweighted mean over the 96 scenarios, so every patient, ANC model and lab condition carries
   equal weight.
   - "% of episodes with a run > 7 days" counts episodes: 96 for the rule, 480 for each learned strategy.
4. **Trajectories.** Every episode is cached every 6 hours on the same grid, so means are taken point by point without
   interpolation.
   - Tumour size is normalised to each scenario's own day-0 size before averaging.
   - Mean ANC is an arithmetic mean. It can stay above 0.5 while many scenarios are below it, which is why the
     severe-share chart is shown; that chart's area equals the mean DSN.
   - Cumulative dose uses administered doses only: holds count 0, and MATD3's actor proposals are never averaged. It
     changes only on visit days.
5. **Uncertainty.** A pointwise 95% percentile bootstrap (2,000 replicates, fixed seed). It mirrors the research
   study's hierarchical bootstrap.
   - The 12 patients are resampled with replacement, each carrying all 8 of its scenarios.
   - For TD3 and MATD3, the 5 training seeds are also resampled, independently per strategy.
   - The rule is resampled over patients only.
   - ANC models and lab conditions are fixed design conditions and are not resampled.

The intervals show how much these showcase averages depend on which patients and training runs were included.
- They are **not significance tests**.
- They do not describe the held-out test population.
- The 96 scenarios are repeated views of 12 patients, not 96 independent patients.

`population.py` holds the aggregation, and the app computes it at start-up from the cached episodes. It is checked
against an independently written reference aggregation and against explicit bootstrap resampling in
`tests/test_population.py`.

## Where the numbers come from

Everything displayed is read from `data/demo_data.json.gz`. That file was exported from the OncoRL v2 research code by
deterministic rollouts of the frozen policies in the unchanged pharmacometric simulator. The app never simulates,
trains or invents values. If the file is missing, the app stops with an error explaining how to regenerate it.

- **Patients.** 12 synthetic patients from a dedicated demo cohort (`showcase_demo`, cohort index 10).
  - They were deliberately selected, four per tumour-sensitivity group, by the tumour's response to a fixed 100
    mg/m² reference schedule. No strategy's results were used.
  - The research test cohort was never built or accessed.
- **Policies.**
  - TD3: `results/v2rl/structured_critic/online/td3s_clean_k10/seed_{0-4}/best.pt`.
  - MATD3: `results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10/seed_{0-4}/best.pt`.
  - Rule: `tuned_titrate_k10`.
  - Checkpoint SHA-256 hashes, code hashes and the export timestamp are listed in `data/provenance.json`.
- **Checks.**
  - The exporter first reproduced 120 saved research evaluation episodes exactly.
  - It then checked every exported episode against the simulator's own outcome definitions.
- **Research findings** in "What did the research find?" are read from the saved five-seed research tables
  (validation patients 100–199, 4 ANC models), not typed by hand.

## Run locally

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
pytest -q tests          # data integrity, aggregation and app behaviour
```

## Model sources

The simulator's published pharmacometric models remain the work of their authors. The parameter values come from:
- **Ozawa 2007.** Ozawa K, Minami H, Sato H. *Cancer Sci* 98(12):1985–92. doi:10.1111/j.1349-7006.2007.00615.x.
  Docetaxel pharmacokinetics and a neutrophil model.
- **Friberg 2002.** Friberg LE et al. *J Clin Oncol* 20:4713–21. Neutrophil model.
- **Hansson 2010.** Hansson EK et al. *Cancer Chemother Pharmacol* 65:839–48. Neutrophil model.
- **Kloft 2006.** Kloft C et al. *Clin Cancer Res* 12:5481–90. Neutrophil estimates as reprinted in Netterberg I et
  al. 2017, *Cancer Chemother Pharmacol* 80:343.
- **Krishnan 2021.** Krishnan SM et al. *CPT Pharmacometrics Syst Pharmacol* 10:511–21. Lesion tumour-growth model.

## License

- **Application code** (`app.py`, `population.py`, `assets/`, `tests/`) is released under the MIT License; see
  `LICENSE`.
- **The cached simulation outputs** in `data/` (`demo_data.json.gz`, `provenance.json`) are not covered by the MIT
  License.
  - They are synthetic outputs of the OncoRL research code, for which no licence has been chosen, so no reuse licence
    is granted for them here.
  - They are included so that this demonstration can be viewed, together with their provenance.
- **No real patient data** and **no model checkpoints** are included; `provenance.json` records only the
  checkpoints' SHA-256 hashes.
- Dependencies keep their own licences: Gradio (Apache-2.0), NumPy (BSD-3-Clause), and plotly.js (MIT, bundled with
  Gradio).

## Limitations

- **Synthetic patients.** All patients are synthetic and the integrated models are not clinically validated.
- **Selected showcase set.** The 12 patients are not a performance estimate.
  - The four-per-group design weights the tumour-sensitivity groups equally.
  - Patient-to-patient differences are large compared with the differences between strategies, so the intervals are
    wide.
  - The research numbers are in "What did the research find?".
- **Different averages.** The tumour chart averages percentages, while the summary averages log reductions, the
  research metric. A few near-complete responses dominate the log average, so the two need not agree.
- **Pointwise bands.** The bands are pointwise, not simultaneous.
- **Seeds.** Only five training seeds per learned strategy are available.
- **Hidden true state.** The continuous lines show the simulator's hidden true state, for teaching. The strategies
  only ever see the lab and scan measurements.
- **MATD3 variant.** The MATD3 shown is the established coordinated MATD3, without the structured critic. Its
  structured-critic variant is not displayed.
