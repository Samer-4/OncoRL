"""Generate the OncoRL v2 pharmacometric-simulator validation report.

    python scripts/pmx_validation_report.py            # writes results/pmx_v2/validation_report.md (+ CSVs)

Every number in the report is computed by this script: numerical verification against an independent Radau
reference, mass balance, convergence, multi-cycle behaviour and parameter-set sensitivity. It also runs the
full pytest suite (original AhnChemoEnv benchmark tests plus the new OncoRL v2 tests) and records each
outcome. Numerical verification is *not* scientific validation; the report keeps the two separate.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    KRISHNAN_2021,
    OZAWA_2007_PK,
    SIGNAL_SPEC,
    CycleConfig,
    KrishnanTGI,
    PharmacometricSimulator,
    SimulatorConfig,
    ThreeCompartmentPK,
    TreatmentCycleInterface,
    encode_observation,
    reference_solution,
)
from oncorl.pmx.pk import IDX_AUC, IDX_ELIM
from oncorl.pmx.provenance import Param

ROOT = Path(__file__).resolve().parents[1]
OZAWA_CIRC0 = 5.0  # scenario assumption for the Ozawa set (no published typical baseline)
SETS = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]


def cfg(key: str, **kw) -> SimulatorConfig:
    return SimulatorConfig(anc_set=key, circ0=OZAWA_CIRC0 if key == "ozawa_2007" else None, **kw)


def md_table(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(format(v, floatfmt) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- checks
def run_pytest() -> tuple[pd.DataFrame, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "--tb=line", "-p", "no:cacheprovider", "tests"],
        cwd=ROOT, capture_output=True, text=True,
    )
    rows = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^(tests/\S+?)::(\S+) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)", line)
        if m:
            rows.append({"file": m.group(1), "test": m.group(2), "outcome": m.group(3)})
    summary = [ln for ln in proc.stdout.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return pd.DataFrame(rows), (summary[-1].strip("= ") if summary else "pytest summary not found")


def pk_checks() -> pd.DataFrame:
    pk = ThreeCompartmentPK()
    amount = 164.0
    x = pk.propagate(pk.initial_state(), 1.0, amount)
    rows, worst_mb, worst_auc = [], 0.0, 0.0
    for _ in range(int(200 * 24 / 6)):
        x = pk.propagate(x, 6.0, 0.0)
        worst_mb = max(worst_mb, abs(pk.amount_in_body(x) + x[IDX_ELIM] - amount) / amount)
        worst_auc = max(worst_auc, abs(x[IDX_ELIM] - pk.cl * x[IDX_AUC]) / max(x[IDX_ELIM], 1e-300))
    t_half = math.log(2) / np.min(np.abs(np.linalg.eigvals(pk.matrix[:3, :3])))
    rows.append({"check": "mass balance: abs(A1+A2+A3+ELIM - dose)/dose (200 d, 6-h grid)", "value": worst_mb,
                 "criterion": "<= 1e-10", "result": "PASS" if worst_mb <= 1e-10 else "FAIL"})
    rows.append({"check": "identity: abs(ELIM - CL*AUC)/ELIM", "value": worst_auc, "criterion": "<= 1e-10",
                 "result": "PASS" if worst_auc <= 1e-10 else "FAIL"})
    rel = abs(x[IDX_AUC] - amount / pk.cl) / (amount / pk.cl)
    rows.append({"check": "AUC(200 d) vs dose/CL", "value": rel, "criterion": "<= 1e-9",
                 "result": "PASS" if rel <= 1e-9 else "FAIL"})
    rows.append({"check": "implied terminal half-life (h) vs FDA label mean 116 h (range of means 92-135)",
                 "value": t_half, "criterion": "scientific consistency", "result": "DISCREPANCY"})
    return pd.DataFrame(rows)


def tumor_checks() -> tuple[pd.DataFrame, float]:
    tgi = KrishnanTGI(("liver", "lymph_node", "lung"))
    hours = 84 * 24.0
    _, exact = tgi.step_exact(164.0, tgi.initial_lesions(), hours, tau0=0.0)
    rows, prev = [], None
    for h in (48.0, 24.0, 12.0, 6.0):
        kpd, ld, t = 164.0, tgi.initial_lesions(), 0.0
        for _ in range(round(hours / h)):
            kpd, ld = tgi.step_rk4(kpd, ld, h, t)
            t += h
        err = float(np.max(np.abs(ld - exact) / exact))
        rows.append({"RK4 step (h)": h, "max rel error vs exact": err,
                     "observed order": math.log2(prev / err) if prev else float("nan")})
        prev = err
    c = SimulatorConfig()
    sim = PharmacometricSimulator(c)
    sld = [sim.sld_true]
    for k in range(4 * 84):
        if k % 84 == 0:
            sim.administer(100.0)
        sld.append(sim.advance().sld_true_mm)
    ref = reference_solution(c, [(i * 504.0, 100.0) for i in range(4)], 4 * 504.0)
    return pd.DataFrame(rows), float(np.max(np.abs(np.array(sld) - ref["sld"]) / ref["sld"]))


def _sim(c: SimulatorConfig, n_cycles=1, days=21):
    sim = PharmacometricSimulator(c)
    out = [sim.anc]
    t0 = time.perf_counter()
    for k in range(n_cycles * days * 4):
        if k % (days * 4) == 0:
            sim.administer(100.0)
        out.append(sim.advance().anc)
    return np.array(out), (time.perf_counter() - t0) / (n_cycles * days * 4) * 1e3


def anc_convergence() -> pd.DataFrame:
    rows = []
    for key in SETS:
        ref = reference_solution(cfg(key), [(0.0, 100.0)], 21 * 24.0)["anc"]
        prev = None
        for h in (6.0, 3.0, 1.0, 0.5, 0.25):
            anc, ms = _sim(cfg(key, anc_substep_hours=h))
            err = float(np.max(np.abs(anc - ref) / ref))
            order = math.log(prev[1] / err, prev[0] / h) if prev else float("nan")
            prev = (h, err)
            rows.append({
                "ANC set": key, "substep (h)": h,
                "max rel err (6-h grid)": err,
                "observed order": order,
                "nadir rel err": float(abs(anc.min() - ref.min()) / ref.min()),
                "nadir interval matches": bool(np.argmin(anc) == np.argmin(ref)),
                "ms / 6-h interval": ms,
            })
    return pd.DataFrame(rows)


def sensitivity() -> pd.DataFrame:
    rows = []
    for key in SETS:
        c = cfg(key)
        ref = reference_solution(c, [(0.0, 100.0)], 21 * 24.0, grid_h=1.0)
        a, t = ref["anc"], ref["time_h"] / 24
        multi, _ = _sim(c, n_cycles=4)
        cyc_nadirs = [multi[i * 84:(i + 1) * 84 + 1].min() for i in range(4)]
        visit_anc = [multi[i * 84] for i in range(1, 4)] + [multi[-1]]
        pset = ANC_PARAMETER_SETS[key]
        rows.append({
            "ANC set": key,
            "baseline (1e9/L)": float(a[0]),
            "cycle-1 nadir (1e9/L)": float(a.min()),
            "nadir day": float(t[np.argmin(a)]),
            "days < 0.5": float((a < 0.5).sum() / 24),
            "days < 1.0": float((a < 1.0).sum() / 24),
            "ANC day 21": float(a[-1]),
            "cycle 1-4 nadirs (6-h grid)": ", ".join(f"{v:.3f}" for v in cyc_nadirs),
            "ANC at day 21/42/63/84": ", ".join(f"{v:.2f}" for v in visit_anc),
            "PK pairing": pset.pk_pairing.status.value,
        })
    return pd.DataFrame(rows)


def hold_scenario() -> pd.DataFrame:
    it = TreatmentCycleInterface(cfg("hansson_2010"), CycleConfig(cycle_days=7.0, horizon_days=56.0))
    it.reset()
    rows, done = [], False
    while not done:
        _, info, done = it.step(0)
        rows.append({"visit day": info["visit_day"], "ANC at visit": info["anc_at_visit"],
                     "dose given (mg/m2)": info["dose_given_mg_m2"], "hold reason": info["hold_reason"] or "-"})
    return pd.DataFrame(rows)


def provenance_table() -> pd.DataFrame:
    rows = []

    def add(group, name, p: Param | None):
        if p is not None:
            rows.append({"group": group, "parameter": name, "value": p.value, "unit": p.unit,
                         "status": p.status.value, "source": p.source, "note": p.note})

    for f in ("cl", "v1", "q2", "v2", "q3", "v3"):
        add("PK (Ozawa 2007)", f, getattr(OZAWA_2007_PK, f))
    for key in SETS:
        s = ANC_PARAMETER_SETS[key]
        for f in ("circ0", "mtt", "gamma", "slope", "circ_half_life", "dex_ip0", "dex_mit"):
            add(f"ANC {key}", f, getattr(s, f))
        add(f"ANC {key}", "PK pairing", s.pk_pairing)
    for organ, o in KRISHNAN_2021.organs.items():
        add("TGI (Krishnan 2021)", f"kGROW {organ}", o.kgrow)
        add("TGI (Krishnan 2021)", f"kDRUG {organ}", o.kdrug)
        add("TGI (Krishnan 2021)", f"LD0 {organ}", o.ld0)
    add("TGI (Krishnan 2021)", "lambda", KRISHNAN_2021.lam)
    add("TGI (Krishnan 2021)", "kKPD", KRISHNAN_2021.kkpd)
    return pd.DataFrame(rows)


def register_table() -> pd.DataFrame:
    """Every value that is not plainly published, plus every set-level note, generated from the code."""
    prov = provenance_table()
    rows = prov[~prov["status"].isin(["published"])][["group", "parameter", "status", "source", "note"]]
    notes = []
    for key in SETS:
        for n in ANC_PARAMETER_SETS[key].notes:
            notes.append({"group": f"ANC {key}", "parameter": "(set note)", "status": "note", "source": "-", "note": n})
    for n in OZAWA_2007_PK.notes:
        notes.append({"group": "PK (Ozawa 2007)", "parameter": "(note)", "status": "note", "source": "-", "note": n})
    for n in KRISHNAN_2021.notes:
        notes.append({"group": "TGI (Krishnan 2021)", "parameter": "(note)", "status": "note", "source": "-",
                      "note": n})
    return pd.concat([rows, pd.DataFrame(notes)], ignore_index=True)


def observation_safety() -> pd.DataFrame:
    rows = []
    for key in SETS:
        it = TreatmentCycleInterface(cfg(key, scan_noise=True, seed=0), CycleConfig(horizon_days=168.0))
        sig, _ = it.reset(seed=0)
        n_obs, n_raw_nan, n_enc_nonfinite, done = 0, 0, 0, False
        while True:
            enc = encode_observation(sig)
            n_obs += 1
            n_raw_nan += int(np.isnan(list(sig.values())).any())
            n_enc_nonfinite += int(not np.isfinite(enc).all())
            if done:
                break
            sig, _, done = it.step(0)
        rows.append({"ANC set": key, "visits": n_obs, "raw signal dicts containing NaN": n_raw_nan,
                     "encoded observations with non-finite values": n_enc_nonfinite,
                     "result": "PASS" if n_enc_nonfinite == 0 else "FAIL"})
    return pd.DataFrame(rows)


def git_modified_tracked() -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    return [ln[3:] for ln in out.splitlines() if ln[:2].strip() and not ln.startswith("??")]


# ----------------------------------------------------------------------------------------------- report
SCIENTIFIC_STATUS = [
    ("Ozawa 2007 PK equations and Table 2 values", "VERIFIED (source text)", "Primary full text and NONMEM code."),
    ("Ozawa PK at 100 mg/m2", "UNVERIFIED (extrapolation)",
     "Fitted mostly at 60 mg/m2. The FDA label states AUC is dose-proportional for 70-115 mg/m2."),
    ("Ozawa PK terminal phase", "DISCREPANCY",
     "Implied terminal half-life ~17 h vs label mean 116 h. Sampling only to 24 h; AUC unaffected."),
    ("Friberg 2002 docetaxel estimates", "VERIFIED (author reprint)",
     "Friberg 2003 thesis Table 8; the typeset JCO article was not accessible."),
    ("Hansson 2010 estimates", "PARTLY VERIFIED",
     "Manuscript version. Gamma column assigned by position (INFERRED). Journal version not seen."),
    ("Kloft 2006 estimates", "VERIFIED (same-group reprint)",
     "Netterberg 2017 Table 1. Original paper and its PK model not seen."),
    ("Ozawa 2007 ANC Slope unit", "UNVERIFIED (inferred L/mg)", "Unit not printed in the paper."),
    ("Pairing Bruno-fitted ANC sets with Ozawa PK", "UNVERIFIED (proposed)",
     "Bruno 1996 PK parameters not accessible. Only Ozawa's ANC set is PK-paired."),
    ("Krishnan 2021 TGI equations and Table 2", "VERIFIED (source text + code)",
     "Final estimates from Table 2 (code $THETA values are initial estimates)."),
    ("Krishnan kDRUG unit", "VERIFIED from code",
     "1/(mg*week) via F1 = DOSE*BSA; the table prints week^-1."),
    ("One dose record drives both K-PD and plasma PK", "UNVERIFIED (proposed)",
     "The two exposure models have never been validated jointly."),
    ("Multi-cycle ANC behaviour", "UNVERIFIED (extrapolation)",
     "Friberg/Kloft/Ozawa were fitted on cycle 1; only Hansson used multiple cycles."),
    ("Dexamethasone input re-added each dose (Ozawa)", "UNVERIFIED (proposed)", "Ozawa modelled one course."),
    ("Resistance clock runs from first dose through holds", "PUBLISHED structure, UNVERIFIED under holds",
     "Krishnan data used regular q3w dosing."),
    ("Typical BSA 1.64 m2, lesion set liver+LN+lung", "PROPOSED scenario", "No published distributions used."),
    ("Inter-individual / inter-occasion variability", "IMPLEMENTED (published magnitudes only)",
     "oncorl.pmx.population; see results/pmx_v2/population/population_report.md. This report covers the "
     "typical patient."),
    ("Immune dynamics (signal I), Ahn healthy cells (signal N)", "NO VALID COUNTERPART", "Reported as NaN, masked."),
    ("ANC measurement error / sampling schedule", "NOT IMPLEMENTED", "ANC noise-free, observed every interval."),
    ("Ozawa AAG normaliser (94 in code vs Table 1 median 90)", "SOURCE DISCREPANCY", "Covariate not implemented."),
    ("Krishnan baseline IIV (29% text vs 31% table)", "SOURCE DISCREPANCY", "IIV not sampled."),
    ("Agent observation encoding (NaN -> 0 + availability flag)", "PROPOSED", "encode_observation; raw dict unsafe."),
    ("Combined model", "NOT CLINICALLY VALIDATED", "Research-only simulator."),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "pmx_v2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tests, summary = run_pytest()
    pk = pk_checks()
    tgi_conv, tgi_ref_err = tumor_checks()
    conv = anc_convergence()
    sens = sensitivity()
    hold = hold_scenario()
    prov = provenance_table()
    register = register_table()
    safety = observation_safety()
    modified = git_modified_tracked()
    for name, df in (("pytest_outcomes", tests), ("pk_checks", pk), ("tumor_convergence", tgi_conv),
                     ("anc_convergence", conv), ("anc_sensitivity", sens), ("hold_scenario", hold),
                     ("parameter_provenance", prov), ("assumption_register", register),
                     ("observation_safety", safety)):
        df.to_csv(out / f"{name}.csv", index=False)

    default = conv[conv["substep (h)"] == 1.0]
    anc_ok = bool((default["max rel err (6-h grid)"] <= 1e-3).all() and (default["nadir rel err"] <= 1e-3).all()
                  and default["nadir interval matches"].all())
    pmx_tests = tests[tests["file"].str.contains("test_pmx_")]
    bench_tests = tests[~tests["file"].str.contains("test_pmx_")]

    def counts(df):
        return ", ".join(f"{k}: {v}" for k, v in df["outcome"].value_counts().items()) if len(df) else "none"

    lines = [
        "# OncoRL v2 pharmacometric simulator: validation report",
        "",
        "> **Research-only simulator. Not clinically validated.** This report separates *numerical "
        "verification* (does the code solve the stated equations accurately?) from *scientific validity* "
        "(are the equations, parameters and couplings right for HER2-negative mBC on docetaxel?). Most "
        "scientific items remain unverified.",
        "",
        f"Generated by `scripts/pmx_validation_report.py` on {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "## 1. Test suite",
        "",
        f"- Overall: **{summary}**",
        f"- Original AhnChemoEnv benchmark tests: {counts(bench_tests)}",
        f"- New OncoRL v2 tests: {counts(pmx_tests)}",
        "- Tracked files modified relative to HEAD at generation time: "
        + (", ".join(f"`{m}`" for m in modified) if modified else "none (all OncoRL v2 files are new)"),
        "",
        md_table(pmx_tests.drop(columns=["file"]).assign(file=pmx_tests["file"].str.replace("tests/", ""))),
        "",
        "## 2. Pharmacokinetics (Ozawa 2007, exact matrix-exponential solution)",
        "",
        md_table(pk, ".3g"),
        "",
        "## 3. Tumour model (Krishnan 2021): numerical convergence",
        "",
        "The production code uses the closed-form solution. RK4 is run only to show convergence to it "
        "(84 days, one 100 mg/m2 dose, 3 lesions).",
        "",
        md_table(tgi_conv, ".3g"),
        "",
        f"Closed-form simulator vs independent Radau reference (4 cycles, 6-h grid): max relative SLD "
        f"error **{tgi_ref_err:.2e}** (criterion <= 1e-8: {'PASS' if tgi_ref_err <= 1e-8 else 'FAIL'}).",
        "",
        "## 4. ANC model: numerical convergence vs Radau reference (rtol 1e-11)",
        "",
        "Single 100 mg/m2 cycle, 21 days, values compared at every 6-hour interval. The default internal "
        "substep is 1 h. Acceptance criteria at the default: max relative error <= 1e-3, nadir relative "
        "error <= 1e-3, and nadir in the same 6-h interval. The substep is refined 4x for 48 h after each dose "
        "(drug-exposure phase); both scale with the listed substep. Convergence criteria (also enforced in "
        "tests/test_pmx_anc.py): the error decreases strictly at every halving, and the observed order is >= 1.8 in "
        "the asymptotic regime (1 h -> 0.5 h -> 0.25 h). The scheme's theoretical order is 2. "
        f"**Result: {'PASS' if anc_ok else 'FAIL'}.**",
        "",
        md_table(conv, ".3g"),
        "",
        "## 5. Sensitivity across published ANC parameter sets",
        "",
        "Typical patient, Ozawa PK, 100 mg/m2 x 1.64 m2 (1-h infusion). The cycle-1 columns come from the "
        f"dense (1-h) reference. Cycles 1-4 are from the simulator at q21d. Ozawa uses Circ0 = {OZAWA_CIRC0} "
        "(scenario assumption).",
        "",
        md_table(sens, ".3g"),
        "",
        "Grade-4 classification of the typical patient changes with the parameter set. This spread is the "
        "dominant scientific uncertainty, and it should be carried as a scenario dimension, not averaged away.",
        "",
        "## 6. Cycle interface: ANC-based hold (label rule, ANC < 1.5e9/L)",
        "",
        "A 7-day cycle (test configuration) places visits near the nadir. Holds are re-checked every 7 days.",
        "",
        md_table(hold, ".3g"),
        "",
        "## 7. Scientific verification status",
        "",
        md_table(pd.DataFrame(SCIENTIFIC_STATUS, columns=["item", "status", "basis"])),
        "",
        "## 8. Candidate signals",
        "",
        md_table(pd.DataFrame([{"signal": s.key, "unit": s.unit, "status": s.status, "definition": s.definition,
                                "note": s.note} for s in SIGNAL_SPEC])),
        "",
        "## 9. Observation safety (no silent NaN to an agent)",
        "",
        "Raw signal dicts contain NaN by design (I and N always; R, dT/dt and days-since-dose until defined). "
        "`encode_observation` replaces NaN with 0.0 and appends availability flags. Below: 168-day runs with scan "
        "noise, all visits.",
        "",
        md_table(safety),
        "",
        "## 10. Inferred, derived and proposed values (generated from code)",
        "",
        md_table(register, ".6g"),
        "",
        "## 11. Parameter provenance (all values)",
        "",
        md_table(prov, ".6g"),
        "",
    ]
    (out / "validation_report.md").write_text("\n".join(lines))
    print(f"wrote {out / 'validation_report.md'}  |  {summary}")


if __name__ == "__main__":
    main()
