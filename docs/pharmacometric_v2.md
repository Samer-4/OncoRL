# OncoRL v2: research-only pharmacometric docetaxel simulator

> **Simulation only and not clinically validated.** OncoRL v2 combines published population models
> through integration assumptions that have never been validated jointly. Nothing here supports clinical
> decisions. Numerical results are in `results/pmx_v2/validation_report.md`
> (generate it with `python scripts/pmx_validation_report.py`).

The historical **AhnChemoEnv benchmark is unchanged.** `oncorl.envs`, its tests and the pinned upstream
DTRGym file are not modified. `oncorl.pmx` does not import them, and it never touches NumPy's global RNG,
which the upstream environment relies on. Tests check all three properties.

## 1. Architecture (Architecture A, "pharmacometric core")

```
dose record (mg/m2 x BSA) ─┬─► Ozawa 2007 three-compartment plasma PK ─► C(t), AUC ─► Friberg-type ANC model
                           └─► Krishnan 2021 K-PD amount (bolus) ─► lesion TGI, exp(-lambda t) resistance
```

| Module | Content |
|---|---|
| `oncorl/pmx/provenance.py` | `Param(value, unit, status, source, note)`; statuses `published`, `published-reprint`, `derived`, `inferred`, `proposed` |
| `oncorl/pmx/parameters.py` | all parameter sets with provenance |
| `oncorl/pmx/pk.py` | exact linear PK (matrix exponential), cumulative AUC and eliminated amount |
| `oncorl/pmx/anc.py` | Friberg-type ANC model; integrating-factor + RK4 substep integrator |
| `oncorl/pmx/tumor.py` | Krishnan lesion TGI with K-PD exposure; closed-form solution (RK4 only for verification) |
| `oncorl/pmx/simulator.py` | 6-hour interval core, common dose record, timers, AVADO scan schedule, the 11 signals |
| `oncorl/pmx/cycle.py` | 21-day visit interface: configurable dose levels, ANC-based holds, **no reward** |
| `oncorl/pmx/reference.py` | independent Radau reference solution (verification only) |
| `oncorl/pmx/population.py` | published inter-individual / inter-occasion variability, seeded patient draws, fixed cohorts |

## 2. Equations

**PK** (Ozawa 2007, Table 2; ADVAN11 TRANS4). Units: amounts in mg, time in h, C = A1/V1 in mg/L (unit inferred):

- dA1/dt = R(t) − (k10 + k12 + k13)·A1 + k21·A2 + k31·A3
- dA2/dt = k12·A1 − k21·A2
- dA3/dt = k13·A1 − k31·A3

Rate constants: k10 = CL/V1, k12 = Q2/V1, k21 = Q2/V2, k13 = Q3/V1, k31 = Q3/V3. R(t) is a 1-h zero-order infusion.

**ANC** (Friberg 2002 structure; four published parameter sets):

- dProl/dt = ktr·Prol·(1 − Slope·C)·(Circ0/Circ)^γ − ktr·Prol
- dTr_i/dt = ktr·(Tr_{i−1} − Tr_i) for the three transit compartments
- dCirc/dt = ktr·Tr3 − kcirc·Circ (+ kin·Dex for Ozawa)
- ktr = 4/MTT
- kcirc = ktr, except Hansson 2010, where the circulating half-life is fixed at 7 h
- Initial state: steady state at Circ0

**Tumour** (Krishnan 2021, Table 2 + NONMEM code). Time τ is measured from the first dose:

- dA/dt = −kKPD·A; at each dose A += DOSE·BSA
- dLD_j/dt = kGROW_org·LD_j − kDRUG_org·A·e^(−λτ)·LD_j

## 3. Numerical integration (6-hour interval retained)

- **PK:** exact, via the matrix exponential of the augmented linear system. There is a breakpoint at the end of
  the infusion. Fixed-step RK4 on the PK diverges at 1–6 h steps: the central exit rate is about 7.7 h⁻¹.
- **ANC:** default substep 1 h, refined to 15 min (`post_dose_refinement = 4`) for 48 h after each dose start,
  the drug-exposure phase where most integration error is generated. Prol uses an integrating factor: ∫E dt =
  Slope·ΔAUC exactly, with the feedback averaged over the substep (predictor/corrector; second order). The transit
  compartments, Circ and Dex use RK4. This removes the stiffness caused by E ≈ 57 at Cmax.
  - **Typical-patient tolerance** against Radau (rtol 1e-11): ≤ 1e-3 relative ANC error at every 6-h point,
    nadir ≤ 1e-3, nadir in the same 6-h interval.
  - **Sampled patients:** mixed tolerance |err| ≤ 1e-3·|ANC| + 1e-4 ×10⁹/L. A pure relative criterion is
    meaningless for extreme draws whose ANC approaches 1e-4 ×10⁹/L.
  - Refinement was added in the variability milestone. Without it, the error over sampled patients reached
    2.6e-3 at a 1-h substep.
- **Tumour:** closed-form solution; RK4 converges to it at 4th order (verification only).

## 4. Published vs proposed

**Published** (see `parameters.py` for source and status of every value):

- Ozawa 2007 PK and ANC parameters
- Friberg 2002 docetaxel ANC estimates (thesis reprint)
- Hansson 2010 ANC estimates (manuscript; γ column inferred)
- Kloft 2006 ANC estimates (Netterberg 2017 reprint)
- Krishnan 2021 TGI parameters, structure and organ mapping
- FDA label dose levels 100/75/55 mg/m², the 1500 cells/mm³ hold rule, the 1-h infusion and the q3w schedule
- the AVADO scan schedule
- docetaxel MW 807.9 g/mol

**Proposed by OncoRL v2:**

1. One dose record drives both the plasma PK (infusion) and the Krishnan K-PD (bolus).
2. The Hansson, Friberg and Kloft ANC sets are driven by Ozawa PK instead of the PK they were fitted with
   (Bruno 1996, inaccessible; Kloft's PK not seen).
3. Ozawa PK is used at 100 mg/m² (fitted mostly at 60).
4. The Ozawa Slope unit is L/mg (inferred).
5. Ozawa's dexamethasone input is re-added with every dose (configurable).
6. The resistance clock runs from the first dose, including through holds.
7. Default scenario: BSA 1.64 m² and lesions in liver, lymph node and lung. Ozawa requires an explicit Circ0.
8. Cycle interface: hold re-check after 7 days; horizon 168 days; no reward defined.
9. Signal definitions: `T` = scanned SLD, `dT_dt` from consecutive scans, `B` = plasma concentration (a substitute).

## 5. The 11 candidate signals

| Signal | Status | Definition |
|---|---|---|
| T | valid | SLD (mm) at the most recent scan; not Ahn's normalised T |
| dT/dt | derived | difference between the last two scans per day |
| I | **unavailable** | NaN; no published docetaxel immune model; not invented |
| R | valid | exp(−λ·time since first dose); patient λ is oracle information |
| days since scan | bookkeeping | AVADO schedule |
| ANC | valid | Friberg-type Circ (1e9/L), noise-free, every interval |
| N | **unavailable** | NaN; Ahn's healthy-cell population has no counterpart; marrow progenitors are not relabelled |
| B | **substitute** | plasma docetaxel concentration (mg/L); not Ahn's normalised B |
| cumulative dose | bookkeeping | mg/m² |
| cumulative AUC | derived | mg·h/L, exact |
| days since dose | bookkeeping | NaN before the first dose |

## 6. Assumption and discrepancy register

Every parameter's status (`published`, `published-reprint`, `derived`, `inferred`, `proposed`), source and
note live in `src/oncorl/pmx/parameters.py`. The validation report regenerates the full provenance table
and an inferred/proposed register from that code, so the two cannot drift apart. The items below are
not parameters.

**Integration assumptions (proposed):**

| ID | Assumption |
|---|---|
| A1 | One dose record drives both the plasma PK (1-h zero-order infusion) and the Krishnan K-PD (bolus at infusion start). |
| A2 | The Hansson, Friberg and Kloft ANC sets are driven by Ozawa 2007 PK, not the PK they were fitted with. |
| A3 | Ozawa PK is used at 100 mg/m² (fitted mostly at 60 mg/m²). |
| A4 | Simulation t = 0 is the baseline scan. AVADO scans are scheduled from t = 0 even if the first dose is delayed. The resistance clock starts at the first dose and keeps running through holds. |
| A5 | Doses can start only at 6-h interval boundaries, and the infusion must fit within one interval. |
| A6 | ANC is simulated noise-free and is available at every interval. Scan noise (Krishnan log-scale residual) is optional and off by default. |
| A7 | The reported within-interval peak concentration is sampled at ANC substep nodes and can underestimate the true Cmax. |
| A8 | Ozawa's dexamethasone input is re-added at every dose (configurable). Ozawa requires an explicit Circ0; the report uses 5.0 ×10⁹/L. |
| A9 | Default scenario: BSA 1.64 m²; lesions in liver, lymph node and lung; horizon 168 d; hold re-check after 7 d. |
| A10 | Observation encoding for any future agent: unavailable signals (NaN) are filled with 0.0 and paired with explicit availability flags (`encode_observation`). The raw signal dict is not agent-safe. |
| A11 | Signal definitions: T = scanned SLD; dT/dt between consecutive scans; B = plasma concentration (a substitute). I and N have no counterpart. |

**Source discrepancies and inferences (retained as documented):**

| ID | Item |
|---|---|
| D1 | Ozawa ANC Slope unit not printed; L/mg inferred. Ozawa IP0 printed "(x10^9)", per-litre inferred. |
| D2 | Ozawa MIT: 35.5 h (Table 3) vs 35.9 h (Table 4). AAG normaliser 94 mg/dL in the code vs a Table 1 median of 90. |
| D3 | Ozawa PK implies a terminal half-life of ~17 h, vs the FDA label mean of 116 h (Ozawa sampled only to 24 h). |
| D4 | Hansson γ assigned by column position (header lost in extraction); values come from the manuscript, not the journal version. |
| D5 | Krishnan Table 2 prints kDRUG in week⁻¹; the code makes it mg⁻¹·week⁻¹. The code's $THETA initial estimates differ from the Table 2 finals for λ, kKPD and LD0 (finals used). Baseline IIV: 29% in the text vs 31% in the table. |
| D6 | Kloft 2006 values come from a same-group reprint (Netterberg 2017); Kloft's PK model was not seen. |
| D7 | Friberg 2002 values come from the 2003 thesis reprint; Slope_u (429 µM⁻¹) is undefined there and not used. |

## 7. Simulated patient variability and cohorts

> Synthetic patients are **not** a clinically validated population. Report:
> `python scripts/pmx_population_report.py` → `results/pmx_v2/population/population_report.md`.

**Sampled.** Only published magnitudes, in the published exponential form P_i = P_typ·exp(η_i), η ~ N(0, ω²):

| Block | Random effects | Source of magnitude | ω |
|---|---|---|---|
| PK (Ozawa 2007) | CL 39.9%, V1 26.4% | Table 2 | CV/100 (INFERRED convention) |
| ANC Hansson 2010 | ANC0 33%, MTT 9%, Slope 37%; **IOV** MTT 16%, Slope 19% | manuscript Table 2 | CV/100 (INFERRED) |
| ANC Friberg 2002 | Circ0 42%, MTT 16%, Slope 60% | thesis Table 8 | CV/100 (INFERRED) |
| ANC Kloft 2006 | ANC0 25%, MTT 14%, Slope 36% | Netterberg 2017 Table 1 | CV/100 (INFERRED) |
| ANC Ozawa 2007 | MTT 11.1%, Slope 68.2%, IP0 110% | Table 3 | CV/100 (INFERRED) |
| TGI Krishnan 2021 | kGROW, kDRUG, λ, LD0 (patient), kKPD; LD0 per lesion | supplement $OMEGA (ω² printed) | √ω² (PUBLISHED) |

**Published dependencies preserved:**

- **Krishnan:** one patient η per parameter is shared across organs. LD0 = θ_org·exp(η_patient + κ_lesion), so lesions of one patient are correlated, with r = 0.102/(0.102+0.164) ≈ 0.38 for non-"other" organs.
- **Hansson IOV:** one occasion = one treatment course (Hansson Methods). P_ik = P_typ·exp(η_i + κ_ik), and the
  parameters switch at each dose. The ODE state is continuous across the switch.
- **PK variability:** **not** applied under Hansson, which fitted docetaxel with typical PK, so its Slope
  variability already contains PK variability. It is applied under Friberg (individual concentration profiles,
  thesis), Kloft (individual predicted profiles, Netterberg) and Ozawa (individual PK, inferred from code).
- **No correlations are introduced.** All η are independent, matching the diagonal $OMEGA in the Krishnan and
  Ozawa code; for the reprinted sets independence is INFERRED, since no covariance was reported.

**Fixed (unsupported):**

- γ, circulating half-life, Q2/V2/Q3/V3
- Ozawa baseline ANC (scenario value; no published distribution)
- BSA, lesion configuration, covariates and demographics
- parameter uncertainty (RSE)
- IOV outside Hansson

**Patient variability vs model uncertainty.** A patient is a set of standard-normal deviates z, drawn
independently of the ANC configuration. Under a configuration, η = ω_config·z. The same patient can therefore be
evaluated under all four configurations with common random numbers (PROPOSED evaluation design), and
configuration differences reflect model uncertainty only.

**Reproducibility and cohorts:**

- **Seeding:** each patient's streams come from `SeedSequence(master_seed, spawn_key=(cohort_index, patient_index))`,
  spawned into independent PK, ANC, TGI, IOV and scan-noise `Generator`s. The global NumPy RNG is never used.
- **Cohorts:** `train` (1000), `validation` (200) and `test` (200) are PROPOSED default sizes. IDs look like
  `test-00042`; cohorts never share streams or IDs, and one cohort's size never changes another cohort's patients.

**Invalid and extreme draws:**

- **Invalid:** a non-finite or non-positive parameter, including exp overflow, raises `InvalidDrawError`. Cohort
  building excludes and records such patients; nothing is clipped or resampled.
- **Extreme:** |z| > 3 (PROPOSED reporting threshold) is flagged and kept, counting only slots the
  configuration uses. It can optionally be excluded explicitly.

**Numerical consequence.** Sampled patients can reach far deeper nadirs than the typical patient. A 1-h ANC
substep then exceeded 1e-3 relative error (up to 2.6e-3), so the substep is refined 4× for 48 h after each dose
(§3). Sampled patients are checked with a mixed tolerance (1e-3·|ANC| + 1e-4 ×10⁹/L).

## 8. Known limitations

- **Variability is partial.** Only published IIV/IOV is sampled (§7). Parameter uncertainty, covariates, BSA and
  lesion-configuration variability are not represented. CV→ω conversion is inferred for every source except
  Krishnan.
- **ANC-based holds at q21d are rare.** In these models ANC has recovered, usually above baseline, by day 21. This
  has not been compared with clinical dose-delay rates.
- **No covariates.** AAG and other covariate effects are omitted (Kloft, Ozawa).
- **ANC parameter sets disagree a lot.** The typical cycle-1 nadir ranges from about 0.23 to 0.93 ×10⁹/L across
  the four sets on the same PK.
- **Ozawa PK terminal half-life is short.** It is about 17 h, versus the label's mean of 116 h (sampling only
  to 24 h). AUC is unaffected.
- **Missing biology.** No G-CSF, no non-haematological or cumulative toxicity, no new-lesion or survival
  models, and no immune dynamics.
- **Krishnan's own limits.** The model was fitted at a single dose level, and the authors say it may not
  extrapolate beyond progression.
