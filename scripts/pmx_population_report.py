"""OncoRL v2 simulated-patient-variability report (research only; synthetic patients are NOT a validated population).

    python scripts/pmx_population_report.py      # writes results/pmx_v2/population/population_report.md (+ CSVs)

Builds the fixed train/validation/test cohorts, checks the sampled random effects against the published
magnitudes, and simulates the held-out test cohort under all four ANC configurations with one fixed
reference regimen. The regimen requests 100 mg/m2 at every visit and applies the label hold rule over 8
cycles; it is not a policy recommendation. The report then summarises ANC nadirs, holds and tumour outcomes,
decomposes the spread into patient variability and model-configuration uncertainty, and records every
numerical failure.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from oncorl.pmx import (
    ANC_PARAMETER_SETS,
    KRISHNAN_2021,
    OZAWA_2007_PK,
    CycleConfig,
    PharmacometricSimulator,
    SimulatorConfig,
    TreatmentCycleInterface,
    encode_observation,
    reference_solution,
)
from oncorl.pmx import population as pop
from oncorl.pmx.parameters import DEFAULT_LESIONS, per_hour

ROOT = Path(__file__).resolve().parents[1]
SETS = ["hansson_2010", "friberg_2002", "kloft_2006", "ozawa_2007"]
OZAWA_CIRC0 = 5.0
SEVERE_ANC = 0.5  # FDA label s5.3: "severe neutropenia (<500 cells/mm3)"
HOLD_ANC = 1.5


def md_table(df: pd.DataFrame, fmt: str = ".3g") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(format(v, fmt) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


def q(x, p):
    return float(np.percentile(np.asarray(x, dtype=float), p))


def summary(x) -> str:
    x = np.asarray(x, dtype=float)
    return f"{np.median(x):.3g} [{q(x, 5):.3g}, {q(x, 95):.3g}]"


# ----------------------------------------------------------------------------------------------- sections
def random_effects_table(train: pop.Cohort) -> pd.DataFrame:
    rows = []
    ps = {k: [pop.individualize(d, k, circ0_scenario=OZAWA_CIRC0) for d in train.draws] for k in SETS}

    def add(config, eff: pop.RandomEffect, log_ratio, expected_sd):
        lr = np.asarray(log_ratio)
        rows.append({
            "config": config, "target": eff.target, "level": eff.level, "reported": eff.reported,
            "omega used": eff.omega, "omega status": eff.convention_status.value,
            "expected SD(log)": expected_sd, "sample mean(log)": float(lr.mean()),
            "sample SD(log)": float(lr.std(ddof=1)), "SD ratio": float(lr.std(ddof=1) / expected_sd),
            "KS p": float(stats.kstest(lr / expected_sd, "norm").pvalue), "n": len(lr),
        })

    for k in SETS:
        pset = ANC_PARAMETER_SETS[k]
        re = pop.anc_random_effects(k)
        iov = pop.anc_iov_effects(k)
        sd_mtt = math.hypot(re["mtt"].omega, iov["mtt"].omega) if iov else re["mtt"].omega
        sd_slope = math.hypot(re["slope"].omega, iov["slope"].omega) if iov else re["slope"].omega
        add(k, re["mtt"], [math.log(p.mtt / pset.mtt.value) for p in ps[k]], sd_mtt)
        add(k, re["slope"], [math.log(p.slope_per_mg_l / pset.slope_per_mg_per_l()) for p in ps[k]], sd_slope)
        if "circ0" in re:
            add(k, re["circ0"], [math.log(p.circ0 / pset.circ0.value) for p in ps[k]], re["circ0"].omega)
        if "ip0" in re:
            add(k, re["ip0"], [math.log(p.ip0 / pset.dex_ip0.value) for p in ps[k]], re["ip0"].omega)
        for name, e in iov.items():
            arr = np.log(np.array([getattr(p, f"occasion_{name}") for p in ps[k]]))
            within = arr - arr.mean(axis=1, keepdims=True)
            add(k, e, (within * math.sqrt(arr.shape[1] / (arr.shape[1] - 1))).ravel()[: 64 * 200], e.omega)
    pk = pop.pk_random_effects()
    plist = ps["kloft_2006"]
    add("PK (non-Hansson)", pk["cl"], [math.log(p.pk_cl / OZAWA_2007_PK.cl.value) for p in plist], pk["cl"].omega)
    add("PK (non-Hansson)", pk["v1"], [math.log(p.pk_v1 / OZAWA_2007_PK.v1.value) for p in plist], pk["v1"].omega)
    t = pop.tgi_random_effects()
    o = KRISHNAN_2021.organs
    org0 = DEFAULT_LESIONS[0]
    add("TGI", t["kgrow"], [math.log(p.tgi_kgrow[0] / per_hour(o[org0].kgrow)) for p in plist], t["kgrow"].omega)
    add("TGI", t["kdrug"], [math.log(p.tgi_kdrug[0] / (o[org0].kdrug.value / 168)) for p in plist], t["kdrug"].omega)
    add("TGI", t["lam"], [math.log(p.tgi_lam / per_hour(KRISHNAN_2021.lam)) for p in plist], t["lam"].omega)
    add("TGI", t["kkpd"], [math.log(p.tgi_kkpd / per_hour(KRISHNAN_2021.kkpd)) for p in plist], t["kkpd"].omega)
    sd_ld = math.hypot(t["ld0"].omega, t["ld0_lesion"].omega)
    add("TGI", t["ld0"], [math.log(p.tgi_ld0[0] / o[org0].ld0.value) for p in plist], sd_ld)
    return pd.DataFrame(rows)


FIXED = [
    ("gamma (all configurations)", "no IIV reported (Kloft reprint fixed IIV(gamma)=0)"),
    ("circulating half-life (Hansson)", "fixed in the source (7 h)"),
    ("Q2, V2, Q3, V3 (Ozawa PK)", "no IIV reported"),
    ("PK IIV under Hansson", "Hansson used typical PK; Slope IIV/IOV absorb PK variability (published basis)"),
    ("Ozawa baseline ANC", f"no published value or distribution; scenario {OZAWA_CIRC0} x1e9/L for all patients"),
    ("IOV for Friberg/Kloft/Ozawa", "no docetaxel IOV reported for these analyses"),
    ("BSA", "no distribution in the sources; 1.64 m2 (derived from Krishnan text)"),
    ("Lesion configuration", "no joint distribution published; liver + lymph node + lung for all patients"),
    ("Covariates (AAG, sex, PS, prior chemo, age, hepatic)", "not implemented; no demographic distributions invented"),
    ("Parameter uncertainty (RSE)", "not sampled; typical values are point estimates"),
]


def simulate_patient(d: pop.PatientDraw, key: str, horizon_days=168.0) -> dict:
    p = pop.individualize(d, key, circ0_scenario=OZAWA_CIRC0)
    it = TreatmentCycleInterface(SimulatorConfig(anc_set=key), CycleConfig(horizon_days=horizon_days), patient=p)
    it.reset()
    sld0 = it.sim.sld_true
    traj, visits, failure = [], [], ""
    try:
        done = False
        while not done:
            sig, info, done = it.step(0)
            visits.append(info)
            traj.extend(info["trajectory"])
            if not np.isfinite(encode_observation(sig)).all():
                failure = "non-finite encoded observation"
    except Exception as exc:  # recorded, never hidden
        failure = f"{type(exc).__name__}: {exc}"
    anc = np.array([r["anc"] for r in traj]) if traj else np.array([np.nan])
    t = np.array([r["time_h"] for r in traj]) / 24 if traj else np.array([np.nan])
    if traj and (not np.isfinite(anc).all() or (anc <= 0).any()):
        failure = failure or "non-finite or non-positive ANC"
    c1 = anc[t <= 21.0 + 1e-9]
    scans = it.sim.scans
    sld_126 = next((s.sld_true_mm for s in scans if abs(s.time_h / 24 - 126) < 1e-6), np.nan)
    best = min((s.sld_true_mm for s in scans[1:]), default=np.nan)
    return {
        "patient_id": d.patient_id, "config": key, "failure": failure,
        "n_extreme_slots": len(p.extreme_slots), "extreme_slots": ";".join(p.extreme_slots),
        "anc0": p.circ0,
        "cycle1_nadir": float(c1.min()), "cycle1_nadir_day": float(t[t <= 21.0 + 1e-9][np.argmin(c1)]),
        "cycle1_days_below_0.5": float((c1 < SEVERE_ANC).sum() * 0.25),
        "min_anc_any_cycle": float(anc.min()),
        "doses": sum(not v["held"] for v in visits), "holds": sum(v["held"] for v in visits),
        "cumulative_dose": it.sim.signals()["cumulative_dose"],
        "sld0": sld0, "sld_day126_pct": 100 * (sld_126 / sld0 - 1),
        "sld_end_pct": 100 * (it.sim.sld_true / sld0 - 1),
        "best_scan_pct": 100 * (best / sld0 - 1),
    }


def outcomes_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby("config", sort=False):
        rows.append({
            "config": key,
            "patients": len(g),
            "numerical failures": int((g["failure"] != "").sum()),
            "ANC0 median [5-95%]": summary(g["anc0"]),
            "cycle-1 nadir median [5-95%]": summary(g["cycle1_nadir"]),
            "nadir day median [5-95%]": summary(g["cycle1_nadir_day"]),
            "% nadir < 0.5": 100 * float((g["cycle1_nadir"] < SEVERE_ANC).mean()),
            "% min ANC < 0.1 (any cycle)": 100 * float((g["min_anc_any_cycle"] < 0.1).mean()),
            "% patients with >=1 hold": 100 * float((g["holds"] > 0).mean()),
            "total holds": int(g["holds"].sum()),
            "doses median [5-95%]": summary(g["doses"]),
        })
    return pd.DataFrame(rows)


def tumor_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby("config", sort=False):
        rows.append({
            "config": key,
            "baseline SLD mm median [5-95%]": summary(g["sld0"]),
            "SLD change at day-126 scan % median [5-95%]": summary(g["sld_day126_pct"]),
            "% with >=30% decrease at a scan": 100 * float((g["best_scan_pct"] <= -30).mean()),
            "SLD change day 168 % median [5-95%]": summary(g["sld_end_pct"]),
            "% with SLD above baseline at day 168": 100 * float((g["sld_end_pct"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def variance_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Two-way decomposition of log(cycle-1 nadir), paired patients x configurations (no replication)."""
    piv = df.pivot(index="patient_id", columns="config", values="cycle1_nadir")[SETS]
    y = np.log(piv.to_numpy())
    grand = y.mean()
    ss_cfg = y.shape[0] * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_pat = y.shape[1] * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_tot = ((y - grand) ** 2).sum()
    ss_int = ss_tot - ss_cfg - ss_pat
    col = "share of variance in log nadir"
    return pd.DataFrame([
        {"source": "ANC model configuration (model uncertainty)", col: ss_cfg / ss_tot},
        {"source": "patient (shared deviates across configurations)", col: ss_pat / ss_tot},
        {"source": "patient x configuration interaction", col: ss_int / ss_tot},
    ])


def accuracy_audit(test: pop.Cohort) -> pd.DataFrame:
    def sev(d):
        return max(abs(d.z[s]) for s in ("anc_slope", "pk_v1", "pk_cl", "anc_mtt", "anc_ip0", "anc_circ0"))

    picks = sorted(test.draws, key=sev, reverse=True)[:8]
    rows = []
    for key in SETS:
        worst_rel, worst_mixed, n_fail = 0.0, 0.0, 0
        for d in picks:
            p = pop.individualize(d, key, circ0_scenario=OZAWA_CIRC0)
            cfg = SimulatorConfig(anc_set=key)
            sim = PharmacometricSimulator(cfg, patient=p)
            a = [sim.anc]
            for k in range(2 * 84):
                if k % 84 == 0:
                    sim.administer(100.0)
                a.append(sim.advance().anc)
            ref = reference_solution(cfg, [(0.0, 100.0), (504.0, 100.0)], 2 * 504.0, patient=p)["anc"]
            err = np.abs(np.array(a) - ref)
            worst_rel = max(worst_rel, float(np.max(err / ref)))
            mixed = float(np.max(err / (1e-3 * ref + 1e-4)))
            worst_mixed = max(worst_mixed, mixed)
            n_fail += int(mixed > 1.0)
        rows.append({"config": key, "patients (most extreme |z|)": len(picks), "worst relative error": worst_rel,
                     "worst error / (1e-3*|ANC| + 1e-4)": worst_mixed, "failures": n_fail,
                     "result": "PASS" if n_fail == 0 else "FAIL"})
    return pd.DataFrame(rows)


def dose_dense_stress(test: pop.Cohort, n=200) -> pd.DataFrame:
    rows = []
    for key in SETS:
        holds = []
        for d in test.draws[:n]:
            p = pop.individualize(d, key, circ0_scenario=OZAWA_CIRC0)
            it = TreatmentCycleInterface(
                SimulatorConfig(anc_set=key), CycleConfig(cycle_days=14.0, horizon_days=168.0), patient=p
            )
            it.reset()
            h, done = 0, False
            while not done:
                _, info, done = it.step(0)
                h += info["held"]
            holds.append(h)
        rows.append({"config": key, "patients": len(holds), "% with >=1 hold (14-day cycle)":
                     100 * float(np.mean(np.array(holds) > 0)), "max holds": int(max(holds))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "pmx_v2" / "population"))
    ap.add_argument("--seed", type=int, default=pop.DEFAULT_MASTER_SEED)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cohorts = pop.build_cohorts(args.seed)
    manifest = pd.DataFrame([
        {"patient_id": d.patient_id, "cohort": d.cohort, "master_seed": d.master_seed,
         "spawn_key": f"{d.spawn_key[0]}-{d.spawn_key[1]}", **{k: round(v, 6) for k, v in d.z.items()},
         **{f"z_lesion{j}": round(v, 6) for j, v in enumerate(d.z_lesion[: len(DEFAULT_LESIONS)])},
         "extreme_slots": ";".join(d.extreme_slots()),
         "extreme_iov_first8": ";".join(d.extreme_slots(slots=(), n_lesions=0, n_occasions=pop.FLAG_OCCASIONS))}
        for c in cohorts.values() for d in c.draws
    ])
    manifest.to_csv(out / "cohort_manifest.csv", index=False, float_format="%.6g")
    ids = manifest["patient_id"]
    overlap = sum(len(set(cohorts[a].patient_ids) & set(cohorts[b].patient_ids))
                  for a in cohorts for b in cohorts if a < b)

    re_tab = random_effects_table(cohorts["train"])
    re_tab.to_csv(out / "random_effects_check.csv", index=False, float_format="%.6g")

    test = cohorts["test"]
    indiv = pd.DataFrame(
        [pop.individualize(d, k, circ0_scenario=OZAWA_CIRC0).as_row() for k in SETS for d in test.draws]
    )
    indiv.to_csv(out / "test_cohort_individual_parameters.csv", index=False, float_format="%.6g")
    param_cols = ["pk_cl", "pk_v1", "circ0", "mtt", "slope_per_mg_l", "ip0", "tgi_lam", "tgi_kkpd", "sld0",
                  f"kgrow_{DEFAULT_LESIONS[0]}"]
    dist_rows = []
    for k, g in indiv.groupby("anc_set", sort=False):
        for c in param_cols:
            v = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(v):
                dist_rows.append({"config": k, "parameter": c, "median": float(v.median()), "5%": q(v, 5),
                                  "95%": q(v, 95), "min": float(v.min()), "max": float(v.max())})
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(out / "test_cohort_parameter_distributions.csv", index=False, float_format="%.6g")

    res = pd.DataFrame([simulate_patient(d, k) for k in SETS for d in test.draws])
    res.to_csv(out / "test_cohort_outcomes.csv", index=False, float_format="%.6g")
    outc, tum, vd = outcomes_summary(res), tumor_summary(res), variance_decomposition(res)
    acc = accuracy_audit(test)
    stress = dose_dense_stress(test)
    for name, df in (("outcomes_summary", outc), ("tumor_summary", tum), ("variance_decomposition", vd),
                     ("accuracy_audit", acc), ("dose_dense_stress", stress)):
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    failures = res[res["failure"] != ""]
    kg = res[res["config"] == "kloft_2006"]
    kloft_g4 = 100 * float((kg["cycle1_nadir"] < SEVERE_ANC).mean())
    kloft_01 = 100 * float((kg["cycle1_nadir"] <= 0.1).mean())
    extreme_counts = manifest["extreme_slots"].str.split(";").explode().replace("", np.nan).dropna().value_counts()

    lines = [
        "# OncoRL v2: simulated patient variability report",
        "",
        "> **Synthetic patients, not a clinically validated population.** Variability is sampled only from "
        "published inter-individual (and, for Hansson 2010, inter-occasion) variability magnitudes, in the "
        "published log-normal form, with no invented correlations, covariates or demographics. Outcomes describe "
        "model behaviour under one fixed reference regimen; they are not predictions for real patients.",
        "",
        f"Generated by `scripts/pmx_population_report.py` (master seed {args.seed}) on "
        f"{time.strftime('%Y-%m-%d %H:%M')} in {time.time() - t_start:.0f} s.",
        "",
        "## 1. Cohorts",
        "",
        md_table(pd.DataFrame([{"cohort": n, "patients": len(c.draws), "excluded": len(c.excluded),
                                "first id": c.patient_ids[0], "last id": c.patient_ids[-1],
                                "patients with patient/lesion |z| > 3 (flagged, kept)":
                                    sum(bool(d.extreme_slots()) for d in c.draws),
                                "patients with Hansson occasion |z| > 3 in courses 1-8":
                                    sum(bool(d.extreme_slots(slots=(), n_lesions=0,
                                                             n_occasions=pop.FLAG_OCCASIONS)) for d in c.draws)}
                               for n, c in cohorts.items()])),
        "",
        f"- Unique patient IDs: {ids.nunique()} of {len(ids)}. Cross-cohort ID overlap: {overlap}.",
        "- **Stream separation:** each patient's random streams come from `SeedSequence(master_seed, spawn_key="
        "(cohort_index, patient_index))`, split into independent PK, ANC, TGI, IOV and scan-noise generators. "
        "Cohorts therefore cannot share streams, and changing one cohort's size never changes another cohort.",
        "- **Invalid draws:** non-finite or non-positive parameters are excluded explicitly and listed, never "
        "clipped or resampled. Extreme draws (|z| > 3, a PROPOSED reporting threshold) are kept and flagged. "
        "Only slots in use are flagged: patient-level slots and the 3 lesions; occasion slots are counted for "
        "courses 1-8 only (Hansson). Patient/lesion flags by slot (all cohorts): "
        + (", ".join(f"{k}: {v}" for k, v in extreme_counts.items()) or "none") + ".",
        "",
        "## 2. Sampled random effects vs published variability (train cohort)",
        "",
        "The expected SD on the log scale is omega, or sqrt(omega^2 + pi^2) where Hansson occasion variability "
        "adds to occasion 0. *omega status*: `published` = omega^2 printed in the authors' code (Krishnan); "
        "`inferred` = CV% converted with omega = CV/100 (NONMEM reporting convention).",
        "",
        md_table(re_tab, ".3g"),
        "",
        "## 3. Parameters kept fixed (no supported variability)",
        "",
        md_table(pd.DataFrame(FIXED, columns=["parameter", "reason"])),
        "",
        "## 4. Individual parameter distributions (test cohort)",
        "",
        md_table(dist, ".4g"),
        "",
        "## 5. Outcomes on the held-out test cohort (reference regimen)",
        "",
        "Reference regimen: request 100 mg/m2 at every visit, q21d. Label hold rule: no dose if ANC < "
        f"{HOLD_ANC} x1e9/L, re-check after 7 d. Horizon 168 d (up to 8 cycles). Patients are the same across "
        f"configurations. 'Nadir < {SEVERE_ANC}' uses the label's severe-neutropenia threshold (<500 cells/mm3).",
        "",
        md_table(outc),
        "",
        "**ANC-based holds at q21d are rare in all configurations.** In these models ANC has recovered, usually "
        "above baseline, by day 21. No verified clinical dose-delay rate was available for comparison, so this is "
        "an unvalidated model property. It also limits how much the hold rule constrains a fixed q21d schedule. "
        "The 14-day stress test below shows the rule binding when visits come earlier.",
        "",
        md_table(stress),
        "",
        "### Tumour (Krishnan lesion model, true SLD; no new-lesion model)",
        "",
        "These are descriptive percentages of simulated target-lesion SLD. The >=30% decrease threshold is the "
        "conventional RECIST partial-response cut-off, applied descriptively without new-lesion or "
        "confirmation rules.",
        "",
        md_table(tum),
        "",
        "Tumour outcomes are identical across configurations: the lesion model does not depend on ANC, and holds "
        "were too rare at q21d to change dosing materially in this cohort.",
        "",
        "### Partial consistency check: Netterberg 2017 (same Kloft 2006 parameters)",
        "",
        "Netterberg et al. 2017 simulated the Kloft docetaxel model and reported that 68% of patients had grade-4 "
        "neutropenia and 23% had ANC <= 0.1 x1e9/L on at least one day of the cycle. That was with their own "
        "individual PK, doses of 75 or 100 mg/m2, and IIV on gamma fixed to 0. This simulator's Kloft "
        f"configuration (Ozawa PK, 100 mg/m2, cycle 1): {kloft_g4:.0f}% with nadir < 0.5 and {kloft_01:.0f}% with "
        "nadir <= 0.1. This is the same order of magnitude, under different PK and doses; it is not a validation.",
        "",
        "## 6. Patient variability vs model-configuration uncertainty",
        "",
        "Each test patient is simulated under all four ANC configurations with the same deviates. Below, a "
        "two-way decomposition of log(cycle-1 nadir).",
        "",
        md_table(vd, ".3f"),
        "",
        "## 7. Numerical accuracy and failures",
        "",
        "Accuracy audit: the 8 test patients with the most extreme deviates, 2 cycles, compared against the "
        "independent Radau reference (rtol 1e-11). The criterion is the mixed tolerance |err| <= 1e-3*|ANC| + "
        "1e-4 x1e9/L.",
        "",
        md_table(acc, ".3g"),
        "",
        f"Simulation failures over {len(res)} patient-configuration runs: **{len(failures)}**"
        + ("" if failures.empty else "\n\n" + md_table(failures[["patient_id", "config", "failure"]])) + ".",
        "",
        "## 8. Scientific limitations",
        "",
        "- **Cross-source assumptions.** The four ANC configurations differ structurally (MTT, Slope, kcirc) and "
        "in how they were fitted. Hansson, Friberg and Kloft are driven by Ozawa PK, not the PK they were fitted "
        "with (PROPOSED). Hansson uses typical PK, consistent with its source.",
        "- **CV-to-omega conversion** (CV/100) is INFERRED for every source except Krishnan; an exact-lognormal "
        "alternative is available as an option. Large CVs (Ozawa IP0 110%, Slope 68%; Krishnan kGROW 135%) produce "
        "biologically extreme tails, which are flagged but kept, as published.",
        "- **Independence of random effects** is published for Krishnan and Ozawa (diagonal $OMEGA) and INFERRED for "
        "the reprinted sets, where no covariance was reported.",
        "- **What is not represented:** parameter uncertainty (RSE), covariates, BSA and lesion-configuration "
        "variability, between-cycle variability outside Hansson, new lesions, survival, G-CSF and non-haematological "
        "toxicity.",
        "- **Synthetic patients only;** no comparison with observed patient-level data has been made.",
        "",
    ]
    (out / "population_report.md").write_text("\n".join(lines))
    print(f"wrote {out / 'population_report.md'}  failures={len(failures)}  ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
