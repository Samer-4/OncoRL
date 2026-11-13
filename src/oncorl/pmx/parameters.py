"""Parameter sets for the OncoRL v2 pharmacometric simulator, with provenance.

Sources (all read during the research phase; see docs/pharmacometric_v2.md):

* **Ozawa 2007** -- Ozawa K, Minami H, Sato H. Cancer Sci 98(12):1985-92. doi:10.1111/j.1349-7006.2007.00615.x,
  PMC11158302. Three-compartment docetaxel PK (Table 2) and a Friberg-type neutrophil model (Table 3,
  Appendix I NONMEM code). 62 Japanese patients (44 breast cancer), mostly 60 mg/m2 1-h q3w, first course.
* **Friberg 2002** -- Friberg LE et al. J Clin Oncol 20:4713-21 (paywalled). Docetaxel neutrophil estimates
  read in Friberg's 2003 Uppsala thesis, Table 8 (DiVA diva2:162528), which reprints the paper's estimates.
* **Hansson 2010** -- Hansson EK et al. Cancer Chemother Pharmacol 65:839-48. Values read in the thesis
  manuscript version (DiVA diva2:210445, "Paper IV"); the typeset journal version was not accessible.
  244 metastatic breast cancer patients, 100 mg/m2 1-h q3w, multiple cycles.
* **Kloft 2006** -- Kloft C et al. Clin Cancer Res 12:5481-90 (publisher blocked automated access). Docetaxel
  neutrophil estimates read in Netterberg I et al. 2017, Cancer Chemother Pharmacol 80:343, Table 1
  (PMC5532422), which states "These estimates were generated in the analysis by Kloft et al.".
* **Krishnan 2021** -- Krishnan SM et al. CPT Pharmacometrics Syst Pharmacol 10:511-21, PMC8129720. Lesion
  tumour-growth-inhibition model, Table 2 final estimates, and the NONMEM code in supplement s002.
* **FDA label** -- TAXOTERE prescribing information, revised 01/2023 (NDA 020449 s086).
* **PubChem** -- docetaxel CID 148124, C43H53NO14, MW 807.9 g/mol.

Time is in **hours** internally. Rates published per week are converted by dividing by 168 (DERIVED).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from oncorl.pmx.provenance import Param, Status

P, PR, D, INF, PROP = (
    Status.PUBLISHED,
    Status.PUBLISHED_REPRINT,
    Status.DERIVED,
    Status.INFERRED,
    Status.PROPOSED,
)

HOURS_PER_WEEK = 168.0

MW_DOCETAXEL = Param(807.9, "g/mol", P, "PubChem CID 148124 (C43H53NO14)")
#: 1 mg/L of docetaxel expressed in umol/L.
UMOL_PER_L_PER_MG_PER_L = 1000.0 / MW_DOCETAXEL.value


# --------------------------------------------------------------------------------------------------
# Pharmacokinetics: Ozawa 2007, Table 2 (estimate, SE). Three-compartment, zero-order infusion,
# first-order elimination (NONMEM ADVAN11 TRANS4). Concentration = A1 / V1.
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PKParameters:
    name: str
    cl: Param
    v1: Param
    q2: Param
    v2: Param
    q3: Param
    v3: Param
    iiv_cl: Param
    iiv_v1: Param
    residual_prop: Param
    population: str
    notes: tuple[str, ...] = ()


OZAWA_2007_PK = PKParameters(
    name="ozawa_2007",
    cl=Param(35.7, "L/h", P, "Ozawa 2007 Table 2", "SE 1.30"),
    v1=Param(6.94, "L", P, "Ozawa 2007 Table 2", "SE 0.303"),
    q2=Param(5.58, "L/h", P, "Ozawa 2007 Table 2", "SE 0.356"),
    v2=Param(7.39, "L", P, "Ozawa 2007 Table 2", "SE 1.08"),
    q3=Param(12.5, "L/h", P, "Ozawa 2007 Table 2", "SE 1.22"),
    v3=Param(225.0, "L", P, "Ozawa 2007 Table 2", "SE 46.2"),
    iiv_cl=Param(39.9, "CV%", P, "Ozawa 2007 Table 2", "documented only; IIV sampling not implemented"),
    iiv_v1=Param(26.4, "CV%", P, "Ozawa 2007 Table 2", "documented only; IIV sampling not implemented"),
    residual_prop=Param(26.8, "CV%", P, "Ozawa 2007 Table 2", "documented only"),
    population="62 Japanese patients (44 breast cancer); mostly 60 mg/m2, 1-h infusion q3w; first course only",
    notes=(
        "Concentration unit is not printed in Ozawa 2007; with dose in mg and V1 in L, C is in mg/L (INFERRED).",
        "Use at 100 mg/m2 is an extrapolation from ~60 mg/m2 (PROPOSED). FDA label 01/2023 states AUC is dose "
        "proportional from 70 to 115 mg/m2.",
        "Ozawa reports typical CL 35.7 L/h 'similar to (38.5) reported by Bruno et al.' (Bruno 1996 itself unread).",
    ),
)


# --------------------------------------------------------------------------------------------------
# Neutrophil (ANC) model: Friberg-type semi-mechanistic model.
#   dProl/dt = ktr*Prol*(1 - E)*(Circ0/Circ)^gamma - ktr*Prol,   E = Slope * C
#   dTr_i/dt = ktr*(prev - Tr_i), i = 1..3;   dCirc/dt = ktr*Tr3 - kcirc*Circ (+ kin*Dex for Ozawa)
#   ktr = 4 / MTT (MTT = (n+1)/ktr, n = 3 transit compartments)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ANCParameterSet:
    key: str
    label: str
    circ0: Param | None  # baseline ANC (1e9/L); None -> must be supplied by the scenario
    mtt: Param  # hours
    gamma: Param
    slope: Param  # unit is either "1/uM" (per umol/L) or "L/mg" (per mg/L)
    circ_half_life: Param | None  # None -> kcirc = ktr (Friberg 2002 default)
    dex_ip0: Param | None = None  # Ozawa dexamethasone-related input compartment
    dex_mit: Param | None = None
    iiv: tuple[Param, ...] = ()
    fitted_with_pk: str = ""
    pk_pairing: Param = field(default_factory=lambda: Param(0.0, "-", PROP, "OncoRL v2"))
    data: str = ""
    notes: tuple[str, ...] = ()

    def slope_per_mg_per_l(self) -> float:
        """Drug-effect slope expressed per (mg/L) of total plasma docetaxel."""
        if self.slope.unit == "1/uM":
            return self.slope.value * UMOL_PER_L_PER_MG_PER_L
        if self.slope.unit == "L/mg":
            return self.slope.value
        raise ValueError(f"unknown slope unit {self.slope.unit!r}")


FRIBERG_2002 = ANCParameterSet(
    key="friberg_2002",
    label="Friberg 2002 (docetaxel, linear model)",
    circ0=Param(5.05, "1e9/L", PR, "Friberg 2003 thesis Table 8 (reprint of Friberg 2002)", "RSE 1.9%"),
    mtt=Param(88.7, "h", PR, "Friberg 2003 thesis Table 8", "RSE 2.5%"),
    gamma=Param(0.161, "-", PR, "Friberg 2003 thesis Table 8", "RSE 3.7%"),
    slope=Param(8.58, "1/uM", PR, "Friberg 2003 thesis Table 8", "RSE 5.2%; total concentrations in uM"),
    circ_half_life=None,
    iiv=(
        Param(42, "CV%", PR, "thesis Table 8", "IIV Circ0"),
        Param(16, "CV%", PR, "thesis Table 8", "IIV MTT"),
        Param(60, "CV%", PR, "thesis Table 8", "IIV Slope"),
    ),
    fitted_with_pk="Bruno et al. 1996 population PK (parameters not accessible)",
    pk_pairing=Param(0.0, "-", PROP, "OncoRL v2", "Driven here by Ozawa 2007 PK instead of Bruno 1996 PK"),
    data="601 patients, 24 phase II studies, first cycle, 75 or 100 mg/m2",
    notes=(
        "kcirc = ktr: thesis reports no improvement when circulating half-life was estimated separately.",
        "Slope_u = 429 /uM (likely unbound-concentration slope; undefined in the thesis) is not used.",
        "Residual error (additive 1.2e9/L, proportional 27%) not used: ANC is simulated noise-free.",
    ),
)

HANSSON_2010 = ANCParameterSet(
    key="hansson_2010",
    label="Hansson 2010 (docetaxel, metastatic breast cancer)",
    circ0=Param(4.81, "1e9/L", PR, "Hansson 2010 manuscript Table 2", "RSE 2.6%"),
    mtt=Param(94.0, "h", PR, "Hansson 2010 manuscript Table 2", "RSE 1.6%"),
    gamma=Param(
        0.170, "-", INF, "Hansson 2010 manuscript Table 2",
        "RSE 1.8%; gamma column header lost in text extraction, assignment by column position",
    ),
    slope=Param(17.3, "1/uM", PR, "Hansson 2010 manuscript Table 2", "RSE 3.4%; 'Slope 1'; mu sign lost in extraction"),
    circ_half_life=Param(7.0, "h", PR, "Hansson 2010 manuscript Methods", "'fixed to the literature value of 7 hours'"),
    iiv=(
        Param(33, "CV%", PR, "manuscript Table 2", "IIV ANC0"),
        Param(9.0, "CV%", PR, "manuscript Table 2", "IIV MTT"),
        Param(37, "CV%", PR, "manuscript Table 2", "IIV Slope"),
        Param(16, "CV%", PR, "manuscript Table 2", "IOV MTT"),
        Param(19, "CV%", PR, "manuscript Table 2", "IOV Slope"),
    ),
    fitted_with_pk="typical Bruno et al. 1996 population PK parameters (not accessible)",
    pk_pairing=Param(0.0, "-", PROP, "OncoRL v2", "Driven here by Ozawa 2007 PK instead of Bruno 1996 PK"),
    data="244 metastatic breast cancer patients (O'Shaughnessy 2002 docetaxel arm), 100 mg/m2 1-h q3w, multi-cycle",
    notes=(
        "Residual error on Box-Cox (lambda=0.2) scale (not used: ANC is simulated noise-free); manuscript, "
        "not the typeset journal version.",
        "HER2 status of the source trial was not seen.",
    ),
)

KLOFT_2006 = ANCParameterSet(
    key="kloft_2006",
    label="Kloft 2006 (docetaxel)",
    circ0=Param(5.22, "1e9/L", PR, "Netterberg 2017 Table 1 (Kloft 2006 estimates)", "95% CI 4.93-5.51"),
    mtt=Param(84.2, "h", PR, "Netterberg 2017 Table 1", "95% CI 82.7-85.7"),
    gamma=Param(0.145, "-", PR, "Netterberg 2017 Table 1", "95% CI 0.141-0.149"),
    slope=Param(15.6, "1/uM", PR, "Netterberg 2017 Table 1", "'L/umol', 95% CI 15.1-16.2"),
    circ_half_life=None,
    iiv=(
        Param(25, "CV%", PR, "Netterberg 2017 Table 1", "IIV ANC0"),
        Param(14, "CV%", PR, "Netterberg 2017 Table 1", "IIV MTT"),
        Param(36, "CV%", PR, "Netterberg 2017 Table 1", "IIV Slope"),
    ),
    fitted_with_pk="not seen (Kloft 2006 inaccessible)",
    pk_pairing=Param(0.0, "-", PROP, "OncoRL v2", "Driven here by Ozawa 2007 PK; Kloft's PK model not seen"),
    data="docetaxel alone, 1-h infusion of 75 or 100 mg/m2 every 3 weeks (Netterberg 2017 Methods)",
    notes=(
        "Covariates (AAG, sex, performance status, previous chemotherapy) are not implemented: typical values only.",
        "kcirc = ktr assumed (Netterberg describes the Friberg 2002 structure) -- INFERRED.",
        "Netterberg 2017 fixed IIV on gamma to 0; irrelevant here because only typical values are simulated.",
    ),
)

OZAWA_2007 = ANCParameterSet(
    key="ozawa_2007",
    label="Ozawa 2007 (docetaxel, paired with its own PK)",
    circ0=None,  # Ozawa fixed Circ(0) to each patient's observed value; no typical value is published.
    mtt=Param(113.0, "h", P, "Ozawa 2007 Table 3", "SE 4.62"),
    gamma=Param(0.196, "-", P, "Ozawa 2007 Table 3", "SE 0.013"),
    slope=Param(
        17.9, "L/mg", INF, "Ozawa 2007 Table 3", "SE 1.75; unit not printed, L/mg inferred from dose mg / V1 L"
    ),
    circ_half_life=None,
    dex_ip0=Param(5.19, "1e9/L", INF, "Ozawa 2007 Table 3", "printed '(x10^9)'; per-litre inferred"),
    dex_mit=Param(35.5, "h", P, "Ozawa 2007 Table 3", "Table 4 prints 35.9 h for the same model"),
    iiv=(
        Param(11.1, "CV%", P, "Ozawa 2007 Table 3", "IIV MTT"),
        Param(68.2, "CV%", P, "Ozawa 2007 Table 3", "IIV Slope"),
        Param(110, "CV%", P, "Ozawa 2007 Table 3", "IIV IP0"),
    ),
    fitted_with_pk="Ozawa 2007 own three-compartment PK (sequential fit inferred from code)",
    pk_pairing=Param(1.0, "-", P, "Ozawa 2007", "PK and PD from the same publication"),
    data="62 Japanese patients, mostly 60 mg/m2, first course only",
    notes=(
        "Slope covariate (AAG/94)^-1.38 not implemented: typical AAG assumed (factor 1). Discrepancy in the "
        "source: the code normalises AAG by 94 mg/dL, but Table 1 gives a median of 90 mg/dL.",
        "Dexamethasone input: Ozawa initialised Input(0) = IP0 for the single modelled course. Re-adding IP0 at "
        "every dose is a PROPOSED multi-cycle extension (configurable).",
        "Circ0 must be supplied by the scenario (no published typical value).",
    ),
)

ANC_PARAMETER_SETS: dict[str, ANCParameterSet] = {
    s.key: s for s in (HANSSON_2010, FRIBERG_2002, KLOFT_2006, OZAWA_2007)
}


# --------------------------------------------------------------------------------------------------
# Tumour: Krishnan 2021 lesion TGI with K-PD exposure (Table 2 final estimates; structure from the
# supplement NONMEM code):
#   dA_KPD/dt = -kKPD * A_KPD,                      A_KPD += DOSE[mg/m2] * BSA[m2] at each dose (bolus)
#   dLD/dt    = kGROW_org * LD - kDRUG_org * A_KPD * exp(-lambda * t) * LD,   t = time since first dose
# --------------------------------------------------------------------------------------------------
ORGANS: tuple[str, ...] = ("lung", "liver", "breast", "lymph_node", "mediastinum", "soft_tissue", "other")


@dataclass(frozen=True)
class OrganTGI:
    kgrow: Param  # 1/week
    kdrug: Param  # 1/(mg*week)
    ld0: Param  # mm


def _kg(v: float, organ_note: str) -> Param:
    return Param(v, "1/week", P, "Krishnan 2021 Table 2 + supplement code", organ_note)


def _kd(v: float, organ_note: str) -> Param:
    return Param(
        v, "1/(mg*week)", P, "Krishnan 2021 Table 2 + supplement code",
        "Table 2 prints week^-1; the code multiplies by the K-PD amount in mg (F1 = DOSE*BSA). " + organ_note,
    )


def _ld0(v: float, rse: str) -> Param:
    return Param(v, "mm", P, "Krishnan 2021 Table 2", rse)


KRISHNAN_2021_ORGANS: dict[str, OrganTGI] = {
    "lung": OrganTGI(_kg(0.00453, "RSE 37%"), _kd(0.000742, "RSE 27%"), _ld0(19.1, "RSE 14%")),
    "liver": OrganTGI(_kg(0.00917, "RSE 32%"), _kd(0.00123, "RSE 27%"), _ld0(24.2, "RSE 11%")),
    "breast": OrganTGI(_kg(0.00917, "= liver"), _kd(0.00123, "= liver"), _ld0(41.9, "RSE 24%")),
    "lymph_node": OrganTGI(_kg(0.00341, "RSE 37%"), _kd(0.00101, "RSE 28%"), _ld0(20.4, "RSE 11%")),
    "mediastinum": OrganTGI(_kg(0.00341, "= lymph node"), _kd(0.000742, "= lung"), _ld0(23.0, "RSE 25%")),
    "soft_tissue": OrganTGI(_kg(0.00676, "RSE 48%"), _kd(0.00123, "= liver"), _ld0(44.0, "RSE 33%")),
    "other": OrganTGI(_kg(0.00341, "= lymph node"), _kd(0.000742, "= lung"), _ld0(28.8, "RSE 31%")),
}


@dataclass(frozen=True)
class TGIParameters:
    organs: dict[str, OrganTGI]
    lam: Param
    kkpd: Param
    residual_log_sd: Param
    iiv: tuple[Param, ...]
    notes: tuple[str, ...]


KRISHNAN_2021 = TGIParameters(
    organs=KRISHNAN_2021_ORGANS,
    lam=Param(0.126, "1/week", P, "Krishnan 2021 Table 2", "RSE 26%; supplement $THETA initial estimate is 0.0855"),
    kkpd=Param(0.576, "1/week", P, "Krishnan 2021 Table 2", "RSE 34%; supplement $THETA initial estimate is 0.906"),
    residual_log_sd=Param(0.205, "log-scale SD", P, "Krishnan 2021 Table 2", "RUV 20.5%, additive on log(LD)"),
    iiv=(
        Param(1.84, "omega^2", P, "supplement $OMEGA", "kGROW IIV (CV 135%)"),
        Param(0.39, "omega^2", P, "supplement $OMEGA", "lambda IIV (CV 63%)"),
        Param(0.186, "omega^2", P, "supplement $OMEGA", "kDRUG IIV (CV 43%)"),
        Param(0.102, "omega^2", P, "supplement $OMEGA", "LD0 IIV (CV 31%)"),
        Param(0.385, "omega^2", P, "supplement $OMEGA", "kKPD IIV (CV 62%)"),
        Param(0.164, "omega^2", P, "supplement $OMEGA", "inter-lesion LD0 variability (CV 40%)"),
        Param(0.456, "omega^2", P, "supplement $OMEGA", "inter-lesion LD0 variability, 'other' (CV 67%)"),
    ),
    notes=(
        "Fitted on a single dose level (100 mg/m2 q3w, AVADO docetaxel arm); linear dose-effect is an assumption "
        "outside that level.",
        "Authors: the model may not extrapolate beyond progression.",
        "IIV/ILV documented only; sampling not implemented (typical patient).",
        "Discrepancy in the source: the text gives baseline-size IIV as 29% CV, while Table 2 gives 31% "
        "(code omega^2 0.102).",
        "Time zero of the resistance term is the first dose (published code: dose at TIME 0).",
    ),
)

#: AVADO CT schedule (Krishnan 2021 Table 1 footnote): every 9 weeks for the first 36 weeks, then every 12 weeks.
SCAN_SCHEDULE_SOURCE = Param(0.0, "-", P, "Krishnan 2021 Table 1 footnote", "q9w to week 36, then q12w")


# --------------------------------------------------------------------------------------------------
# Treatment rules: FDA TAXOTERE label (01/2023)
# --------------------------------------------------------------------------------------------------
LABEL_DOSE_LEVELS_MG_M2 = (
    Param(100.0, "mg/m2", P, "FDA label 01/2023 s2.1/2.7", "mBC range 60-100 mg/m2 q3w"),
    Param(75.0, "mg/m2", P, "FDA label 01/2023 s2.7", "first reduction from 100"),
    Param(55.0, "mg/m2", P, "FDA label 01/2023 s2.7", "second reduction from 75 (or discontinue)"),
)
LABEL_ANC_HOLD_THRESHOLD = Param(
    1.5, "1e9/L", P, "FDA label 01/2023 boxed warning / s5.3", "do not administer if neutrophils <1500 cells/mm3"
)
INFUSION_HOURS = Param(1.0, "h", P, "FDA label 01/2023 s2.1", "administered intravenously over 1 hour")
CYCLE_DAYS = Param(21.0, "d", P, "FDA label 01/2023 s2.1", "every 3 weeks")

# --------------------------------------------------------------------------------------------------
# Scenario defaults (integration assumptions)
# --------------------------------------------------------------------------------------------------
DEFAULT_BSA_M2 = Param(
    1.64, "m2", D, "Krishnan 2021 text: 100 mg/m2 = '164 mg for a typical woman'",
    "single typical value; no BSA distribution is published in the sources used",
)
DEFAULT_LESIONS = ("liver", "lymph_node", "lung")
DEFAULT_LESIONS_PROVENANCE = Param(
    0.0, "-", PROP, "OncoRL v2",
    "scenario choice: liver (49% of patients) and lymph nodes (46%) were the most frequent sites in Krishnan 2021; "
    "no joint lesion-configuration distribution is published",
)
DEFAULT_HOLD_DAYS = Param(7.0, "d", PROP, "OncoRL v2", "re-check interval after an ANC-based hold")


def per_hour(p: Param) -> float:
    """Convert a per-week rate to per-hour (DERIVED)."""
    if not p.unit.endswith("week"):
        raise ValueError(f"{p.unit!r} is not a per-week unit")
    return p.value / HOURS_PER_WEEK


def ln2_over(half_life_h: float) -> float:
    return math.log(2.0) / half_life_h
