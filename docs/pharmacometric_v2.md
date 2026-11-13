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
- **ANC:** default substep 1 h. Prol uses an integrating factor: ∫E dt = Slope·ΔAUC exactly, with the feedback
  averaged over the substep (predictor/corrector). The transit compartments, Circ and Dex use RK4. This removes
  the stiffness caused by E ≈ 57 at Cmax. Tolerance against Radau (rtol 1e-11): ≤ 1e-3 relative ANC error at
  every 6-h point, nadir ≤ 1e-3, nadir in the same 6-h interval.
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

## 7. Known limitations

- **Typical patient only.** IIV/IOV values are documented but not sampled.
- **No covariates.** AAG and other covariate effects are omitted (Kloft, Ozawa).
- **ANC parameter sets disagree a lot.** The typical cycle-1 nadir ranges from about 0.23 to 0.93 ×10⁹/L across
  the four sets on the same PK.
- **Ozawa PK terminal half-life is short.** It is about 17 h, versus the label's mean of 116 h (sampling only
  to 24 h). AUC is unaffected.
- **Missing biology.** No G-CSF, no non-haematological or cumulative toxicity, no new-lesion or survival
  models, and no immune dynamics.
- **Krishnan's own limits.** The model was fitted at a single dose level, and the authors say it may not
  extrapolate beyond progression.
