---
title: OncoRL Personalized Chemotherapy Dosing
emoji: 🧪
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Bayesian LexTD3 vs. baselines on simulated patients
---

# OncoRL: learning to personalize chemotherapy dosing

**One patient. Different treatment strategies. Watch how their outcomes change.**

> **Research simulation only.** Synthetic patients with HER2-negative metastatic breast cancer, simulated by a
> mechanistic model that is not clinically validated. Not for treatment decisions.

Two patients can receive the same chemotherapy dose and respond very differently. One may tolerate treatment well,
while the other develops dangerously low blood counts. This demo shows how learned dosing policies for single-agent
docetaxel adapt to those differences, and how they compare with a strong optimized dosing rule.

## Two views

- **Patient Explorer.** Choose one of 12 virtual patients and replay 189 simulated days under several strategies
  side by side: tumor size, the simulated neutrophil count, each dose and hold, and the severe-neutropenia days
  against a 10-day research budget. The default comparison is our final method, **Bayesian LexTD3**, against
  **LexTD3** (the same method without Bayesian patient inference) and the **optimized dosing rule**. An expandable
  panel shows what the Bayesian filter estimated about the patient at each visit.
- **Population Results.** The frozen results of two separate held-out studies: S22 (our methods against baselines,
  test cohort 12) and S21 (our earlier LexTD3 against literature-inspired adaptations, cohort 11). They used
  different cohorts and are never combined into one ranking.

## How the data were made

Nothing runs on a server. The page replays cached outputs of the unchanged research simulator:

- the patient trajectories are deterministic rollouts of the frozen research checkpoints (verified by SHA-256
  against the study's pre-registration) on a separate showcase cohort, which was selected before any strategy was
  run and never used for research;
- before export, saved research evaluation episodes were re-run through the same code and reproduced exactly;
- the population numbers are copied from the frozen research tables.

`data/manifest.json` and `data/episodes/*/provenance.json` record the source commit, checkpoints, hashes and
validation checks. `build_manifest.json` lists the SHA-256 of every file in this Space.

## Credits

Samer Ahmed and Akashdeep Madhusudhan, Khoury College of Computer Sciences, Northeastern University. Faculty advisor:
Prof. Yifan Hu.

Research code and reports: <https://github.com/Samer-4/OncoRL/tree/research/bayesian-lexicographic-td3>.

## Licence

The page's code (HTML, CSS, JavaScript) is MIT-licensed (see `LICENSE`). The simulated data are research outputs
and are not relicensed by it. The Atkinson Hyperlegible Next font is distributed under the SIL Open Font License
(`fonts/OFL.txt`).
