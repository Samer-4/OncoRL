"""The canonical statistics reproduce the saved research tables (read-only; nothing is written to results/).

* The one-shot audit cohort (tracked in git, so this runs in a fresh clone): ``contrasts.csv`` and
  ``arms_{clean,medium}.csv`` are reproduced character for character with the registered settings (2000 bootstrap
  replicates, default seed, ``%.5g``), and the canonical numbers equal the frozen module's exactly.
* The bounded and structured study reports (need the gitignored evaluation tables): every arm, contrast and per-seed
  table of all four views is reproduced character for character.
* The pilot paired comparisons (need the gitignored pilot evaluation table) cannot be reproduced exactly, as errata N1
  records. The differences are pinned down here instead of being "fixed".
"""

from __future__ import annotations

import importlib.util
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncorl.v2rl import analysis
from oncorl.v2rl import stats as C

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_cases_saved", ROOT / "tests" / "data" / "stats_cases.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
AUDIT = ROOT / "results" / "v2rl" / "bounded_k10" / "audit_cohort"
VIEWS = (("report", "clean", "best"), ("report", "medium", "best"), ("report", "clean", "last"),
         ("confirm", "clean", "best"))
BOUNDED_EVAL = "results/v2rl/bounded_k10/eval/episodes.csv"
STRUCTURED_EVAL = "results/v2rl/structured_critic/online/eval/episodes.csv"
PILOT_EVAL = "results/v2rl/pilot/eval/episodes.csv"


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.5g")


# ------------------------------------------------------------------------------------------------ audit cohort
@pytest.fixture(scope="module")
def audit():
    reg = json.loads((AUDIT / "preregistration.json").read_text())["analysis"]
    return pd.read_csv(AUDIT / "episodes.csv", low_memory=False), reg["bootstrap_replicates"]


def test_audit_cohort_tables_are_reproduced_exactly(audit):
    ep, n_boot = audit
    assert n_boot == 2000
    contrasts = []
    for noise in ("clean", "medium"):
        p = C.Panel(ep[ep.noise == noise], C.get_design("audit_cohort_k10"))
        contrasts.append(C.contrast_table(p, n_boot).assign(noise=noise))
        assert _csv(C.arm_table(p, n_boot).assign(noise=noise)) == (AUDIT / f"arms_{noise}.csv").read_text()
    assert _csv(pd.concat(contrasts)) == (AUDIT / "contrasts.csv").read_text()


def test_audit_cohort_canonical_equals_the_frozen_module_exactly(audit):
    ep, n_boot = audit
    S = H.load_reference()
    for noise in ("clean", "medium"):
        e = ep[ep.noise == noise]
        ref, can = S.Panel(e), C.Panel(e, C.BOUNDED_K10)
        pd.testing.assert_frame_equal(S.contrast_table(ref, n_boot), C.contrast_table(can, n_boot), check_exact=True)
        pd.testing.assert_frame_equal(S.arm_table(ref, n_boot), C.arm_table(can, n_boot), check_exact=True)


# ------------------------------------------------------------------------------------------------ study reports
def _report_views(ep: pd.DataFrame, design, report: Path, per_seed_name):
    checked = 0
    for source, noise, ckpt in VIEWS:
        e = ep[(ep.source == source) & (ep.noise == noise)]
        p = C.Panel(e, design if ckpt == "best" else design.with_group_suffix("@last"))
        boot = C.bootstrap(p, 2000)
        tag = f"{source}_{noise}_{ckpt}"
        assert _csv(C.arm_table(p, 2000, boot=boot)) == (report / f"arms_{tag}.csv").read_text(), tag
        assert _csv(C.contrast_table(p, 2000, boot=boot)) == (report / f"contrasts_{tag}.csv").read_text(), tag
        name = per_seed_name(tag)
        if name:
            assert _csv(C.per_seed_table(p)) == (report / name).read_text(), tag
            checked += 1
    return checked


@pytest.mark.slow
@pytest.mark.requires_artifacts(BOUNDED_EVAL)
def test_bounded_report_tables_are_reproduced_exactly():
    ep = pd.read_csv(ROOT / BOUNDED_EVAL, low_memory=False)
    n = _report_views(ep, C.BOUNDED_K10, ROOT / "results/v2rl/bounded_k10/report",
                      lambda tag: "per_seed.csv" if tag == "report_clean_best" else None)
    assert n == 1


@pytest.mark.slow
@pytest.mark.requires_artifacts(STRUCTURED_EVAL)
def test_structured_report_tables_are_reproduced_exactly():
    ep = pd.read_csv(ROOT / STRUCTURED_EVAL, low_memory=False)
    n = _report_views(ep, C.STRUCTURED_K10, ROOT / "results/v2rl/structured_critic/online/report",
                      lambda tag: f"per_seed_{tag}.csv")
    assert n == 4


# ------------------------------------------------------------------------------------------------ pilot (errata N1)
@pytest.mark.slow
@pytest.mark.requires_artifacts(PILOT_EVAL)
def test_pilot_paired_comparisons_differences_are_exactly_the_documented_ones():
    ep = pd.read_csv(ROOT / PILOT_EVAL, low_memory=False)
    assert "label_reduction" in set(ep.policy_group) and "fixed_55" in set(ep.policy_group)
    can = C.paired_comparisons(ep, 2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = analysis.paired_comparisons(ep, 2000)
    # 1. On the same table the canonical port equals the historical code, apart from the approved alias.
    pd.testing.assert_frame_equal(can, ref.assign(B=ref.B.replace({"label_reduction": "two_draw_reduction"})),
                                  check_exact=True)
    stored = pd.read_csv(ROOT / "results/v2rl/pilot/eval/paired_comparisons.csv")
    stored = stored.assign(B=stored.B.replace({"label_reduction": "two_draw_reduction"}))
    new = pd.read_csv(io.StringIO(_csv(can)))
    key = ["A", "B", "noise"]
    # 2. The stored table came from older code without fixed_55 rows (errata N1); otherwise the same rows, same order.
    extra = new[~new.set_index(key).index.isin(stored.set_index(key).index)]
    assert set(extra.B) == {"fixed_55"} and len(extra) == 8
    kept = new[new.B != "fixed_55"].reset_index(drop=True)
    assert kept[key].equals(stored[key]) and kept.n.equals(stored.n)
    # 3. The stored table was computed from full-precision episodes before episodes.csv was written with %.6g, so
    #    recomputing from the CSV changes the last printed digit of a few cells (10 of 352 here).
    cols = [c for c in stored.columns if c not in (*key, "n")]
    diff = np.abs(kept[cols].to_numpy(float) - stored[cols].to_numpy(float))
    assert diff.max() <= 2e-5 and int((diff > 0).sum()) == 10
