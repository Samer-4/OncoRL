# Limitations

OncoRL is a research simulation project. This page collects its limitations in one place. Each item cites the document
with the details.

## 1. Clinical scope

- **No clinical validity.** The v2 simulator combines published population models through integration assumptions that
  have never been validated together. The synthetic patients are not a clinically validated population. Nothing in
  this repository supports clinical decisions or is a dosing recommendation (`docs/pharmacometric_v2.md`).
- **Exploratory dose range.** The continuous 0–100 mg/m² action range is an exploratory simulated range. Doses below
  55 mg/m² lie outside the calibration of every source model (`docs/v2_rl_architecture.md` §0 and §8).
- **Toxicity is a surrogate.** Days of severe neutropenia (ANC < 0.5 ×10⁹/L) is a haematological surrogate only. There
  is no febrile neutropenia, infection, G-CSF use, non-haematological or cumulative toxicity
  (`docs/v2_rl_architecture.md` §8).
- **Research thresholds.** κ = 10 days and the ±20 mg/m² MATD3 adjustment bound are research design choices, not safety
  limits.
- **Tumour endpoint.** The endpoint is the change in the true sum of target-lesion diameters at day 189. There are no
  new-lesion, progression-free-survival or overall-survival models (`docs/pharmacometric_v2.md` §8).

## 2. Simulator (v2, `oncorl.pmx`)

- **Integration assumption.** One dose record drives both Ozawa 2007 plasma PK (which drives the ANC model) and the
  separate Krishnan 2021 K-PD exposure (which drives the tumour). This is PROPOSED and not validated jointly
  (`src/oncorl/pmx/simulator.py`; `docs/guides/architecture.md` §3).
- **No interaction.** Tumour and neutrophil trajectories do not interact. No immune dynamics are modelled.
- **ANC models disagree.** Across the four published ANC parameter sets, the typical cycle-1 nadir ranges from about
  0.23 to 0.93 ×10⁹/L. Results are pooled over the four as a form of model uncertainty (`docs/pharmacometric_v2.md` §8).
- **Partial variability.** Only published inter-individual and inter-occasion variability is sampled. There is no
  parameter uncertainty, no covariates, and no variability in BSA or lesion configuration. The CV→ω conversion is
  inferred for every source except Krishnan.
- **Other model limits:**
  - the Ozawa PK terminal half-life is short (about 17 h versus the label's 116 h);
  - ANC-based holds at q21d are rare and have not been compared with clinical delay rates;
  - the Krishnan model was fitted at a single dose level.
- **Resistance clock.** The Krishnan resistance term decays with time since the *first* dose, so later courses kill
  less tumour. Policies that front-load or stop early may be exploiting this phenomenological property
  (`docs/reward_design_study.md` §0; `docs/v2_rl_pilot_report.md` §3).
- **Implausible growth tail.** The kGROW tail produces biologically implausible growth for a few patients
  (`docs/v2_rl_architecture.md` §8).

## 3. Observation model

- **Noise levels.** Measurement-noise levels are PROPOSED, except the medium scan residual (Krishnan 2021).
- **Untrained missingness inputs.** All reported agents were trained on clean observations. Their missingness
  indicators therefore never received gradient, so medium-noise evaluations are off-distribution
  (`docs/v2_rl_architecture.md` §3b).
- **Sparse labs.** Weekly lab draws miss some true nadirs (23–27% of severe courses), which limits every policy equally
  (`docs/v2_rl_coordinated_matd3_report.md` §6).

## 4. Reinforcement-learning results

- **No learned policy outperformed the tuned ANC-titration rule** at matched toxicity in any study. Several were called
  lower ([`research/index.md`](research/index.md)).
- **No study showed MATD3 outperforming TD3** (S3, S4, S5, S7, S14).
- **Critic learning is the documented bottleneck.** Critics rank dose changes at chance (audit F1). Several critic
  fixes were tested offline and online; only the structured critic improved TD3, and not beyond the rule.
- **Structured-critic gains came with costs:** more prolonged severe neutropenia (14.2% vs 11.0%), about twice the
  simulation, and no benefit for MATD3 (`docs/v2_rl_structured_critic.md`).
- **Further method limits:** the constraint acts on the exploring policy (F5); checkpoint selection uses 25 patients
  (F6); critic targets estimate a smoothed, pessimistic value (F8); features are hand-scaled (F12); float32 tanh
  saturates (F13). See `docs/v2_rl_engineering_audit.md`.
- **v1:** reference-hyperparameter, memoryless TD3 on a qualitative upstream model; no hyperparameter search
  (`docs/v1_ahn_benchmark.md` §7).

## 5. Statistics and study design

- **Exploratory power.** Five training seeds per arm (two in the pilot). The minimum detectable raw tumour-control
  effect is about 0.07. Intervals that include zero are not evidence of equivalence.
- **Interval rules changed over time.** Reports written before the engineering audit used bootstrap-only intervals,
  which were 20–25% narrower than seed-level t intervals. Some of their calls do not survive the later both-intervals
  rule ([`research/errata.md`](research/errata.md) E2, R1).
- **Reused patients.** Validation patients 100–199 informed several studies (audit F7). Patients 25–99 were used in
  earlier work, so they are not untouched. The audit cohort was the single pre-registered, one-shot check.
- **Frontier dependence.** Matched-toxicity comparisons depend on the rule frontier's shape. Pre-audit reports
  extrapolated a straight-line frontier ([`research/errata.md`](research/errata.md) E1).
- **Multiplicity.** Per-ANC-model, subgroup and ablation results are secondary and uncorrected.

## 6. Reproducibility

- **Artifacts are not public.** Trained checkpoints and per-episode evaluation tables (937 files, 1.59 GB) are not in
  git and not publicly hosted. Without them, the reported v2 statistics cannot be recomputed and seven tests fail
  ([`guides/reproducibility.md`](guides/reproducibility.md)).
- **Provenance gaps.** Two analysis scripts were modified after their plans were registered, and their registered bytes
  are not recoverable ([`research/errata.md`](research/errata.md) P1). Pre-registrations record a git commit that does
  not contain the registered v2 code.
- **Platform.** Determinism was verified on one platform (Apple M1, CPU, Python 3.10). Cross-platform bit-for-bit
  equality is not expected.

## 7. Showcase

The Hugging Face showcase replays frozen policies on 12 deliberately selected synthetic patients. Its averages are
illustrations, not performance estimates. The MATD3 it shows is coordinated MATD3 *without* the structured critic
(`showcase/huggingface_space/README.md`, Limitations).
