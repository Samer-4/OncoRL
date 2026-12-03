#!/usr/bin/env python
"""Population results of the OncoRL showcase, generated from the FROZEN research tables (no simulation).

    python3 showcase/export_population.py            # writes showcase/data/population.json (standard library only)

Two separate held-out studies, never merged into one ranking:

* **S22** (Bayesian LexTD3 study): test cohort ledger index 12, 200 patients x 4 ANC models, medium noise primary.
  Arms, 95% hierarchical-bootstrap intervals, the dense optimized-rule frontier, confirmatory and secondary
  matched-toxicity contrasts, the BLX-LXn toxicity criterion at every noise level, subgroups and the belief's
  nadir-prediction error, all from ``results/studies/bayes_lex/report``.
* **S21** (external literature benchmark): held-out cohort ledger index 11. Most arms on 200 patients x 4 ANC models;
  the two tree-search arms on patients 0-99 only (their rows come from the 100-patient view, exactly as in the S21
  report's comparison table). Matched-toxicity contrasts against the post hoc extended frontier.

Every number is copied from a CSV or JSON cell (no rounding here; the browser formats). The SHA-256 of every source
file is recorded. ``tests`` in ``showcase/tests/test_population_data.py`` re-read the sources and compare.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "showcase" / "data" / "population.json"
S22 = "results/studies/bayes_lex/report"
S21 = "results/studies/external_benchmark/report"
SOURCES = {
    "s22_arms": f"{S22}/arms_test_medium.csv",
    "s22_contrasts": f"{S22}/contrasts_test_medium.csv",
    "s22_toxicity": f"{S22}/toxicity_test_medium.csv",
    "s22_subgroups": f"{S22}/subgroups_test_medium.csv",
    "s22_subgroup_contrasts": f"{S22}/subgroup_contrasts_test_medium.csv",
    "s22_frontier": f"{S22}/frontier_points_test_medium.csv",
    "s22_prediction_error": f"{S22}/prediction_error_test_medium.csv",
    "s22_extras_medium": f"{S22}/extras_test_medium.json",
    "s22_extras_clean": f"{S22}/extras_test_clean.json",
    "s22_extras_low": f"{S22}/extras_test_low.json",
    "s22_extras_high": f"{S22}/extras_test_high.json",
    "s22_contrasts_clean": f"{S22}/contrasts_test_clean.csv",
    "s22_contrasts_low": f"{S22}/contrasts_test_low.csv",
    "s22_contrasts_high": f"{S22}/contrasts_test_high.csv",
    "s22_preregistration": "results/studies/bayes_lex/test/preregistration.json",
    "s21_arms": f"{S21}/arms_heldout_medium.csv",
    "s21_arms_100": f"{S21}/arms_heldout100_medium.csv",
    "s21_contrasts_ext": f"{S21}/contrasts_ext_heldout_medium.csv",
    "s21_contrasts_ext_100": f"{S21}/contrasts_ext_heldout100_medium.csv",
    "s21_contrasts": f"{S21}/contrasts_heldout_medium.csv",
    "s21_contrasts_100": f"{S21}/contrasts_heldout100_medium.csv",
}

S22_ARMS = {  # id, display label, our method?, short description
    "BLX": ("Bayesian LexTD3", True, "Our final method: lexicographic TD3 with Bayesian patient inference."),
    "LXn": ("LexTD3", True, "Our method without Bayesian patient inference."),
    "BTD3": ("Bayesian TD3", False, "Standard TD3 with the same Bayesian patient inference."),
    "TD3n": ("Noise-trained TD3", False, "Standard TD3 trained with noisy measurements."),
    "TD3c": ("Clean-trained TD3", False, "Standard TD3 trained with exact measurements."),
    "RULE": ("Optimized dosing rule", False, "ANC titration rule tuned on training patients. Not learned."),
}
S22_ORDER = ("BLX", "LXn", "BTD3", "TD3n", "TD3c", "RULE")
S21_ARMS = {  # id, label, source view, ours?, citation key
    "LXn": ("LexTD3 (ours, earlier version)", "200", True, None),
    "RTD3": ("Recurrent TD3", "200", False, "kiram2026"),
    "OC_N": ("Nominal optimal control", "200", False, "eastman2021"),
    "OC_NN": ("Nearest-neighbor optimal control", "200", False, "eastman2021"),
    "MCTS_T": ("Bayesian tree search, common objective", "100", False, "maier2021"),
    "MCTS_G": ("Bayesian tree search, published objective", "100", False, "maier2021"),
    "TD3": ("Standard TD3", "200", False, None),
    "RULE": ("Tuned dosing rule", "200", False, None),
}
S21_ORDER = ("LXn", "RTD3", "OC_N", "OC_NN", "MCTS_T", "MCTS_G", "TD3", "RULE")
S21_NOT_SHOWN = ("FF", "ORACLE")


def _sha(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def _rows(key: str) -> list[dict]:
    with open(ROOT / SOURCES[key], newline="") as fh:
        return list(csv.DictReader(fh))


def _num(x: str):
    if x is None or x == "":
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return float(x)
    except ValueError:
        return x


def _row(r: dict, keys) -> dict:
    return {k: _num(r[k]) for k in keys if k in r}


CONTRAST_KEYS = ("contrast", "x", "y", "metric", "point", "boot_lo95", "boot_hi95", "boot_lo_adj", "boot_hi_adj",
                 "boot_lo_eq", "boot_hi_eq", "family_size", "t_lo95", "t_hi95", "t_lo_adj", "t_hi_adj", "t_lo_eq",
                 "t_hi_eq", "decision", "decision_reason", "unadjusted_call", "family", "claim", "subgroup",
                 "both_supported")


def s22() -> dict:
    arms = {r["arm"]: r for r in _rows("s22_arms")}
    out_arms = []
    for a in S22_ORDER:
        r = arms[a]
        lab, ours, desc = S22_ARMS[a]
        out_arms.append({"id": a, "label": lab, "ours": ours, "description": desc, "deterministic": a == "RULE",
                         **_row(r, ("n_seeds", "tc", "tc_lo", "tc_hi", "dsn", "dsn_lo", "dsn_hi", "adj", "adj_lo",
                                    "adj_hi", "supported", "viol_share", "viol_share_lo", "viol_share_hi",
                                    "cum_dose", "cum_dose_lo", "cum_dose_hi"))})
    front = sorted(({"tc": float(r["tc"]), "dsn": float(r["dsn"])} for r in _rows("s22_frontier")),
                   key=lambda p: p["dsn"])
    contrasts = [_row(r, CONTRAST_KEYS) for r in _rows("s22_contrasts")]
    tox = [_row(r, CONTRAST_KEYS) for r in _rows("s22_toxicity")]
    subgroups = [_row(r, ("subgroup", "arm", "n_rows", "tc", "tc_lo", "tc_hi", "dsn", "dsn_lo", "dsn_hi",
                          "viol_share", "viol_share_lo", "viol_share_hi", "cum_dose", "cum_dose_lo", "cum_dose_hi"))
                 for r in _rows("s22_subgroups")]
    sub_contrasts = [_row(r, CONTRAST_KEYS) for r in _rows("s22_subgroup_contrasts")]
    pred = [_row(r, ("arm", "subset", "n", "rmse_ln_nadir", "rmse_lo", "rmse_hi", "mae_severe_days",
                     "bias_ln_nadir")) for r in _rows("s22_prediction_error")]
    by_noise = {}
    for nz in ("medium", "clean", "low", "high"):
        ex = json.loads((ROOT / SOURCES[f"s22_extras_{nz}"]).read_text())
        crit = ex["toxicity_criterion"]["BLX-LXn"]
        rows = _rows("s22_contrasts" if nz == "medium" else f"s22_contrasts_{nz}")
        h1 = next(r for r in rows if r["contrast"] == "BLX-LXn" and r["metric"] == "adj")
        by_noise[nz] = {"blx_lxn_adj": float(h1["point"]), "decision": h1["decision"],
                        "comparable_toxicity": bool(crit["comparable_toxicity"]),
                        "dsn_upper": crit["dsn_upper"], "viol_upper": crit["viol_upper"]}
    reg = json.loads((ROOT / SOURCES["s22_preregistration"]).read_text())
    sens = {r["arm"]: r for r in subgroups if r["subgroup"] == "sensitive"}
    n_sens = int(sens["BLX"]["n_rows"])
    n_tol = int(next(r for r in subgroups if r["subgroup"] == "tolerant" and r["arm"] == "BLX")["n_rows"])
    a = {x["id"]: x for x in out_arms}
    return {
        "study": "S22", "title": "Bayesian LexTD3 study", "report": "docs/research/bayes_lex_report.md",
        "cohort": {"ledger_index": reg["cohort"]["index"], "name": reg["cohort"]["name"],
                   "patients": reg["cohort"]["patients_included"], "anc_models": 4,
                   "configurations": reg["cohort"]["patients_included"] * 4, "seeds": 5,
                   "evaluations_per_learned_strategy": reg["cohort"]["patients_included"] * 4 * 5,
                   "deviate_sha256": reg["cohort"]["sha256_patient_deviates"]},
        "noise": "medium", "interval": "95% hierarchical bootstrap (patients and seeds)",
        "arms": out_arms, "frontier": front,
        "frontier_note": "Held-out results of the optimized titration rules selected on training patients from a dense "
                         "grid of 675 candidates (one rule per toxicity target); straight lines join the points.",
        "contrasts": contrasts, "toxicity": tox, "toxicity_by_noise": by_noise,
        "interaction": json.loads((ROOT / SOURCES["s22_extras_medium"]).read_text())["interaction"],
        "subgroups": subgroups, "subgroup_contrasts": sub_contrasts,
        "subgroup_sizes": {"sensitive": n_sens, "tolerant": n_tol},
        "subgroup_definition": "sensitive: more than 10 severe-neutropenia days under 100 mg/m2 at every visit on "
                               "the same patient, ANC model and noise realisation; tolerant otherwise",
        "prediction_error": pred,
        "prediction_note": "Root-mean-square error of the posterior predictive ln(course nadir) at the administered "
                           "dose, by course. Only episodes that reach a course contribute to it, so later courses "
                           "average over slightly fewer episodes (n).",
        "derived": {  # simple arithmetic on the CSV cells above, for the headline cards (the browser shows them)
            "dsn_reduction_blx_vs_rule": 1.0 - a["BLX"]["dsn"] / a["RULE"]["dsn"],
            "viol_blx": a["BLX"]["viol_share"], "viol_rule": a["RULE"]["viol_share"],
            "viol_sensitive_blx": float(sens["BLX"]["viol_share"]),
            "viol_sensitive_rule": float(sens["RULE"]["viol_share"]),
            "tc_blx": a["BLX"]["tc"], "tc_rule": a["RULE"]["tc"], "tc_lxn": a["LXn"]["tc"]},
    }


def s21() -> dict:
    a200 = {r["arm"]: r for r in _rows("s21_arms")}
    a100 = {r["arm"]: r for r in _rows("s21_arms_100")}
    arms = []
    for a in S21_ORDER:
        lab, view, ours, cite = S21_ARMS[a]
        r = (a200 if view == "200" else a100)[a]
        arms.append({"id": a, "label": lab, "ours": ours, "citation": cite, "patients": int(view),
                     "deterministic": r["n_seeds"] in ("", None) or a in ("RULE", "OC_N", "OC_NN", "MCTS_T", "MCTS_G"),
                     **_row(r, ("n_seeds", "tc", "tc_lo", "tc_hi", "dsn", "dsn_lo", "dsn_hi", "viol_share",
                                "cum_dose", "adj_ext", "adj_ext_lo", "adj_ext_hi", "supported_ext", "frontier_dsn_min",
                                "frontier_dsn_max"))})
    ext = {r["contrast"]: r for r in _rows("s21_contrasts_ext") if r["metric"] == "adj"}
    ext100 = {r["contrast"]: r for r in _rows("s21_contrasts_ext_100") if r["metric"] == "adj"}
    pre = {r["contrast"]: r for r in _rows("s21_contrasts") if r["metric"] == "adj"}
    pre100 = {r["contrast"]: r for r in _rows("s21_contrasts_100") if r["metric"] == "adj"}
    matched = []
    for comp, view in (("RTD3", "200"), ("TD3", "200"), ("OC_N", "200"), ("OC_NN", "200"), ("MCTS_T", "100"),
                       ("RULE", "200"), ("MCTS_G", "100")):
        c = f"LXn-{comp}"
        r = (ext if view == "200" else ext100)[c]
        p = (pre if view == "200" else pre100)[c]
        matched.append({"comparator": comp, "patients": int(view), **_row(r, CONTRAST_KEYS),
                        "preregistered_claim": p["claim"]})
    return {
        "study": "S21", "title": "External literature benchmark", "report": "docs/research/external_benchmark_report.md",
        "cohort": {"ledger_index": 11, "name": "external_benchmark_test", "patients": 200, "anc_models": 4,
                   "tree_search_patients": 100},
        "noise": "medium", "interval": "95% hierarchical bootstrap", "arms": arms,
        "interval_note": "Tumour-control and severe-day intervals are stored for every arm; no interval is stored for "
                         "the share over budget in this study.",
        "not_shown": {a: {"label": a200[a]["name"], "tc": float(a200[a]["tc"]) if a in a200 else None}
                      for a in S21_NOT_SHOWN if a in a200} | {"ORACLE": {"label": a100["ORACLE"]["name"],
                                                                         "tc": float(a100["ORACLE"]["tc"])}},
        "matched_toxicity": matched,
        "matched_note": "Post hoc extended frontier (exploratory): the pre-registered frontier did not reach "
                        "LexTD3's low toxicity, so the pre-registered comparison could not be adjudicated. "
                        "Bonferroni-adjusted bootstrap and seed-level intervals.",
    }


def main() -> None:
    data = {"schema_version": 1,
            "title": "OncoRL population results (frozen research tables; simulation only)",
            "sources": {k: {"path": v, "sha256": _sha(v)} for k, v in SOURCES.items()},
            "s22": s22(), "s21": s21()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, allow_nan=False))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
