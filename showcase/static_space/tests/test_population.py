"""Population Overview: aggregates validated against an independently written reference aggregation.

The reference here does not use population.py. It works in plain Python on the raw cached JSON:
- it groups episodes by (patient, ANC model, lab condition);
- it averages the seed episodes of each scenario, then averages the scenarios;
- it rebuilds each trajectory by its own route: severe neutropenia by interval membership, and cumulative dose by
  walking the visits.

The bootstrap is checked against explicit resampling: each replicate is rebuilt by listing the resampled patients and
seeds with their multiplicity, rather than by weight matrices.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import app  # noqa: E402
import population  # noqa: E402

DT = 0.25
T = int(189 / DT) + 1
POLICIES = ("rule", "td3s", "matd3")
SERIES = ("tumour_pct", "anc", "severe_pct", "cum_dose")
METRICS = ("log_reduction", "dsn_days", "prolonged_pct", "total_dose")
CHECK_DAYS = (0.0, 9.5, 30.25, 63.0, 101.75, 150.5, 189.0)  # grid points for the band check


@pytest.fixture(scope="module")
def raw() -> dict:
    with gzip.open(HERE / "data" / "demo_data.json.gz") as fh:
        return json.loads(fh.read())


def ref_series(e: dict) -> dict[str, list[float]]:
    """One episode's four trajectories on the 6-hour grid, computed without population.py."""
    sld0 = e["sld_true"][0]
    iv = e["severe_intervals"]
    severe = []
    for k in range(T):
        t = k * DT  # the 6-hour interval (t - dt, t] is severe if it lies inside a [start, end) severe range
        severe.append(100.0 if any(a + 1e-9 < t <= b + 1e-9 for a, b in iv) else 0.0)
    dose, total, i = [], 0.0, 0
    visits = sorted(e["visits"], key=lambda v: v["day"])
    for k in range(T):
        while i < len(visits) and visits[i]["day"] <= k * DT + 1e-9:
            total += visits[i]["dose"]  # administered dose (0 for any hold)
            i += 1
        dose.append(total)
    return {"tumour_pct": [100.0 * x / sld0 for x in e["sld_true"]], "anc": list(e["anc_true"]),
            "severe_pct": severe, "cum_dose": dose}


def ref_scalars(e: dict) -> dict[str, float]:
    o = e["outcome"]
    return {"log_reduction": o["tumour_control"], "dsn_days": o["dsn_days"],
            "prolonged_pct": 100.0 if o["longest_severe_run_days"] > 7.0 else 0.0,  # from the run length itself
            "total_dose": o["cum_dose"]}  # the environment's full-precision total (visit doses are cached to 3 d.p.)


@pytest.fixture(scope="module")
def ref(raw) -> dict:
    cells = defaultdict(list)
    for key, e in raw["episodes"].items():
        p, anc, noise, pol, _seed = key.split("|")
        cells[(pol, p, anc, noise)].append(e)
    out = {}
    for pol in POLICIES:
        mine = [eps for k, eps in cells.items() if k[0] == pol]
        acc = {n: [0.0] * T for n in SERIES}
        sca = dict.fromkeys(METRICS, 0.0)
        n_eps = n_prol = 0
        for eps in mine:
            w = 1.0 / (len(eps) * len(mine))  # seed episodes averaged within the scenario, scenarios weighted equally
            for e in eps:
                for n, ys in ref_series(e).items():
                    a = acc[n]
                    for k, y in enumerate(ys):
                        a[k] += w * y
                for m, v in ref_scalars(e).items():
                    sca[m] += w * v
                n_eps += 1
                n_prol += e["outcome"]["longest_severe_run_days"] > 7.0
        out[pol] = {"series": acc, "scalars": sca, "n_cells": len(mine), "n_episodes": n_eps, "n_prolonged": n_prol}
    return out


# ------------------------------------------------------------------------------------------------ design and seeds
def test_design_counts_and_seed_structure(raw):
    pop = app.POP
    assert pop.n_patients == 12 and pop.n_scenarios == 96 and len(pop.conditions) == 8
    assert pop.seeds["rule"] == ["-"]
    assert pop.seeds["td3s"] == pop.seeds["matd3"] == ["0", "1", "2", "3", "4"]
    assert (pop.n_episodes("rule"), pop.n_episodes("td3s"), pop.n_episodes("matd3")) == (96, 480, 480)
    per = Counter(tuple(k.split("|")[:4]) for k in raw["episodes"])  # (patient, anc, noise, policy) -> episodes
    assert {v for k, v in per.items() if k[3] == "rule"} == {1}  # the rule is cached once per scenario, never repeated
    assert {v for k, v in per.items() if k[3] != "rule"} == {5}
    assert pop.seed_draws["rule"] is None  # the rule is resampled over patients only
    assert pop.patient_draws.shape == (pop.n_boot, 12) and pop.seed_draws["td3s"].shape == (pop.n_boot, 5)


def test_reference_aggregation_matches(ref):
    pop = app.POP
    for pol in POLICIES:
        assert pop.n_episodes(pol) == ref[pol]["n_episodes"] and pop.n_scenarios == ref[pol]["n_cells"]
        for n in SERIES:
            got, exp = pop.mean[pol][n], ref[pol]["series"][n]
            assert len(got) == len(exp) == T
            worst = max(abs(g - x) / max(1.0, abs(x)) for g, x in zip(got, exp))
            assert worst < 1e-9, (pol, n, worst)
        for m in METRICS:
            assert math.isclose(pop.mean[pol][m], ref[pol]["scalars"][m], rel_tol=1e-12, abs_tol=1e-9), (pol, m)
        assert pop.count(pol) == ref[pol]["n_prolonged"]  # "% of episodes" counts episodes, not distinct patients
        assert math.isclose(pop.mean[pol]["prolonged_pct"], 100 * ref[pol]["n_prolonged"] / ref[pol]["n_episodes"])


def test_trajectories_consistent_with_outcomes(raw):
    pop = app.POP
    for pol in POLICIES:
        m = pop.mean[pol]
        assert m["tumour_pct"][0] == pytest.approx(100.0, abs=1e-12)
        assert m["severe_pct"].sum() * DT / 100 == pytest.approx(m["dsn_days"], abs=1e-9)  # area = mean DSN
        assert m["cum_dose"][-1] == pytest.approx(m["total_dose"], abs=0.01)  # curve sums 3-d.p. visit doses
        d = np.diff(m["cum_dose"])
        assert (d >= -1e-12).all()
        assert all(float(pop.days[j]).is_integer() for j in np.flatnonzero(d > 1e-9) + 1)  # steps only on visit days
        cells = defaultdict(list)  # day-189 tumour % vs the outcome's percent change (3-decimal SLD storage)
        for key, e in raw["episodes"].items():
            p, anc, noise, q, _ = key.split("|")
            if q == pol:
                cells[(p, anc, noise)].append(100 + e["outcome"]["pct_change_d189"])
        exp = statistics.fmean(statistics.fmean(v) for v in cells.values())
        assert m["tumour_pct"][-1] == pytest.approx(exp, abs=0.01)


def test_dose_uses_administered_doses_not_actor_proposals(raw):
    """Cumulative dose = administered doses. MATD3's proposals (and requests during holds) are never averaged."""
    req, given = defaultdict(list), defaultdict(list)
    for key, e in raw["episodes"].items():
        p, anc, noise, pol, _ = key.split("|")
        if pol == "matd3":
            req[(p, anc, noise)].append(sum(v["request"] for v in e["visits"]))
            given[(p, anc, noise)].append(sum(v["dose"] for v in e["visits"]))
    mean_req = statistics.fmean(statistics.fmean(v) for v in req.values())
    mean_given = statistics.fmean(statistics.fmean(v) for v in given.values())
    assert app.POP.mean["matd3"]["total_dose"] == pytest.approx(mean_given, abs=0.01)  # 3-d.p. visit doses
    assert app.POP.mean["matd3"]["cum_dose"][-1] == pytest.approx(mean_given, abs=1e-9)
    assert mean_req - mean_given > 1.0  # requests withheld by mandatory holds exist, and are correctly excluded
    fig = json.loads(app.pop_figure("dose", False).plot)
    final = {t["name"]: t["y"][-1] for t in fig["data"] if t.get("name") in app.SHORT.values()}
    assert final[app.SHORT["matd3"]] == pytest.approx(mean_given, abs=0.01)


# ------------------------------------------------------------------------------------------------ uncertainty
def test_bootstrap_matches_explicit_resampling(raw):
    pop = app.POP
    idx = [round(d / DT) for d in CHECK_DAYS]
    for pol in POLICIES:
        # per (patient, seed): the sum over the 8 conditions, so each replicate can list its resampled rows
        sums = {}
        for p in pop.patients:
            for s in pop.seeds[pol]:
                acc = dict.fromkeys(METRICS, 0.0)
                acc.update({(n, k): 0.0 for n in SERIES for k in idx})
                for anc, noise in pop.conditions:
                    e = raw["episodes"][f"{p}|{anc}|{noise}|{pol}|{s}"]
                    for m, v in ref_scalars(e).items():
                        acc[m] += v
                    ser = ref_series(e)
                    for n in SERIES:
                        for k in idx:
                            acc[(n, k)] += ser[n][k]
                sums[(p, s)] = acc
        reps = defaultdict(list)
        for b in range(pop.n_boot):
            pats = [pop.patients[i] for i in pop.patient_draws[b]]
            draws = pop.seed_draws[pol]
            seeds = pop.seeds[pol] if draws is None else [pop.seeds[pol][j] for j in draws[b]]
            rows = [(p, s) for p in pats for s in seeds]  # with multiplicity
            denom = len(rows) * len(pop.conditions)
            for key in sums[rows[0]]:
                reps[key].append(sum(sums[r][key] for r in rows) / denom)
        for m in METRICS:
            np.testing.assert_allclose(pop.replicates[pol][m], reps[m], rtol=1e-10, atol=1e-9)
            lo, hi = np.percentile(reps[m], [2.5, 97.5])
            assert pop.lo[pol][m] == pytest.approx(lo, abs=1e-9) and pop.hi[pol][m] == pytest.approx(hi, abs=1e-9)
            assert pop.lo[pol][m] <= pop.mean[pol][m] <= pop.hi[pol][m]
        for n in SERIES:
            for k in idx:
                lo, hi = np.percentile(reps[(n, k)], [2.5, 97.5])
                assert pop.lo[pol][n][k] == pytest.approx(lo, abs=1e-9), (pol, n, k)
                assert pop.hi[pol][n][k] == pytest.approx(hi, abs=1e-9), (pol, n, k)


def test_repeated_rule_episodes_add_no_evidence(raw):
    """Copying the deterministic rule's episode under five 'seeds' must not change its average or narrow its interval."""
    dup = {**raw, "episodes": dict(raw["episodes"])}
    for key in [k for k in raw["episodes"] if k.endswith("|rule|-")]:
        e = dup["episodes"].pop(key)
        for s in ("0", "1", "2", "3", "4"):
            dup["episodes"][key[:-1] + s] = e
    pop2 = population.aggregate(dup)
    assert pop2.n_episodes("rule") == 480
    for m in METRICS:
        for attr in ("mean", "lo", "hi"):
            assert getattr(pop2, attr)["rule"][m] == pytest.approx(getattr(app.POP, attr)["rule"][m], abs=1e-9)
            assert getattr(pop2, attr)["td3s"][m] == getattr(app.POP, attr)["td3s"][m]  # other strategies untouched
    for n in SERIES:
        for attr in ("mean", "lo", "hi"):
            np.testing.assert_allclose(getattr(pop2, attr)["rule"][n], getattr(app.POP, attr)["rule"][n], atol=1e-9)
    # what a naive per-episode analysis would wrongly do: the copies shrink its standard error by about sqrt(5)
    x96 = [e["outcome"]["tumour_control"] for k, e in raw["episodes"].items() if k.endswith("|rule|-")]
    se = lambda v: statistics.stdev(v) / math.sqrt(len(v))  # noqa: E731
    assert se(x96 * 5) < 0.5 * se(x96)


def test_unbalanced_design_is_rejected(raw):
    bad = {**raw, "episodes": dict(raw["episodes"])}
    bad["episodes"].pop("P05|kloft_2006|medium|td3s|3")
    with pytest.raises(population.PopulationError):
        population.aggregate(bad, n_boot=10)


def test_breakdown_groups_partition_the_scenarios():
    for by in app.GROUP_BY:
        for m in METRICS:
            for pol in POLICIES:
                g = app.POP.group_means(pol, m, by, app.STRATA)
                assert sum(n for _, n, _ in g) == 96
                assert sum(n * v for _, n, v in g) / 96 == pytest.approx(app.POP.mean[pol][m], abs=1e-9)
        h = app.breakdown_html(by, "dsn_days")
        assert h.count("<tr>") == {"anc": 4, "noise": 2, "sensitivity": 3, "patient": 12}[by] + 1  # + header row
        assert "All patients and conditions" in h


# ------------------------------------------------------------------------------------------------ display
def test_overview_figures_share_one_day_axis():
    shape = {"tumour": "linear", "anc": "linear", "severe": "vh", "dose": "hv"}
    for show in (False, True):
        for k, cfg in app.POP_PANELS.items():
            f = json.loads(app.pop_figure(k, show).plot)
            means = [t for t in f["data"] if t.get("name") in app.SHORT.values()]
            assert [t["name"] for t in means] == [app.SHORT[p] for p in POLICIES]
            for t, p in zip(means, POLICIES):
                assert t["x0"] == 0 and t["dx"] == DT and len(t["y"]) == T  # days 0-189 on the cache grid
                assert t["y"] == [round(float(v), cfg["nd"]) for v in app.POP.mean[p][cfg["series"]]]
                assert t["line"]["shape"] == shape[k]
            bands = [t for t in f["data"] if t.get("fill") == "tonexty"]
            assert len(bands) == 3 and all(len(t["y"]) == T for t in bands)
            faint = [t for t in f["data"] if t.get("name", "").split(" · ")[-1] in app.POP.patients]
            assert len(faint) == (36 if show and k != "severe" else 0)
            assert f["layout"]["xaxis"]["range"] == [-2, 191] and f["layout"]["xaxis"]["tickvals"][-1] == 189
    out = app.pop_plots(True)
    assert len(out) == 4 and all(isinstance(x, app.PlotData) for x in out)


def test_caption_labels_and_language():
    cap = app.pop_caption_html()
    assert "deliberately selected synthetic showcase cohort" in cap and "not the held-out test population" in cap
    assert "not 96 independent" in cap
    texts = [cap, app.takeaway_html(), app.summary_html(), app.method_md(), app.HEADER,
             *(c["caption"] for c in app.POP_PANELS.values()),
             *(app.breakdown_html(b, m) for b in app.GROUP_BY for m in METRICS)]
    for t in texts:
        assert not re.search(r"\bsignificant(ly)?\b|p-value|\bproves?\b|\bsuperior", t, re.I), t[:80]
    assert "not significance tests" in app.summary_html() and "not significance tests" in app.method_md()
    s = app.summary_html()
    for p in POLICIES:  # exact strategy labels and every number shown is the computed one
        assert app.DATA["policies"][p]["label"] in s
        assert app._num(app.POP.mean[p]["log_reduction"], 2) in s
        assert f'{app.POP.count(p)} of {app.POP.n_episodes(p)} episodes' in s
    assert app.DATA["policies"]["matd3"]["label"] == "MATD3 — Coordinated Actors"
    assert app.DATA["policies"]["td3s"]["label"] == "TD3 — Structured Critic"


def test_tabs_and_advanced_settings_layout():
    cfg = app.demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}

    def find(node, pred, path=()):
        c = comps.get(node["id"], {})
        here = path + ((c.get("type"), c.get("props", {}).get("label")),)
        if pred(c):
            yield here
        for ch in node.get("children", []):
            yield from find(ch, pred, here)

    tabs = [p[-1][1] for p in find(cfg["layout"], lambda c: c.get("type") == "tabitem")]
    assert tabs == ["Population Overview", "Explore One Patient"]  # the overview is the first (default) tab
    for label in ("ANC (neutropenia) model", "Lab measurements", "RL training seed (TD3 and MATD3)"):
        [path] = list(find(cfg["layout"], lambda c, lb=label: c.get("props", {}).get("label") == lb))
        assert ("accordion", "Advanced Research Settings") in path and ("tabitem", "Explore One Patient") in path
    [path] = list(find(cfg["layout"], lambda c: c.get("props", {}).get("label") == "Synthetic patient"))
    assert ("accordion", "Advanced Research Settings") not in path
    [path] = list(find(cfg["layout"], lambda c: c.get("props", {}).get("label") == "Show variability"))
    assert ("tabitem", "Population Overview") in path
