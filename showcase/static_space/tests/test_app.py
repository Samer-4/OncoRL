"""App behaviour: synchronised clock, selectors, playback controls, faithful rendering of cached data."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import app  # noqa: E402


def _figs(out):  # render() -> banner, patient, (card html, figure) x 3, rendered day
    return [json.loads(out[i].plot) for i in (3, 5, 7)]


def _htmls(out):
    return [out[i] for i in (2, 4, 6)]


def test_builds_and_has_disclaimer():
    assert isinstance(app.demo, app.gr.Blocks)
    assert app.DISCLAIMER in app.HEADER
    assert "Not for medical decision-making" in app.DISCLAIMER


def test_missing_data_fails_clearly(tmp_path):
    with pytest.raises(app.DemoDataError, match="export_demo_data.py"):
        app.load_data(tmp_path / "missing.json.gz")


def test_render_outputs_and_shared_clock():
    for day in (0, 7, 50, 120, 189):
        out = app.render("P03", "hansson_2010", "clean", "0", day, max(-1, day - 3))
        assert len(out) == 2 + 2 * 3 + 1 and out[-1] == day
        for h in _htmls(out):
            assert f"Day {day} / 189" in h
        for f, p in zip(_figs(out), app.POLICIES):
            now = [s for s in f["layout"]["shapes"] if s.get("yref") == "paper"]
            assert len(now) == 1 and now[0]["x0"] == now[0]["x1"] == day  # current-day marker
            for tr in f["data"]:
                if tr.get("name") in ("severe neutropenia threshold", "mandatory hold threshold"):
                    continue
                assert max(tr["x"]) <= day + 1e-9  # nothing drawn beyond the clock


def test_dose_bars_and_holds_match_events():
    found = {"mandatory_hold": False, "requested_hold": False}
    for key in app.DATA["episodes"]:
        p, anc, noise, pol, seed = key.split("|")
        e = app.episode(p, anc, noise, pol, seed)
        for st in found:
            found[st] |= any(v["status"] == st for v in e.visits)
        f = json.loads(app.figure(e, 189, 180, app.axis_ranges(p, anc, noise, seed if seed != "-" else "0")).plot)
        bars = {tr["name"]: tr for tr in f["data"] if "name" in tr}
        given = [v for v in e.visits if v["status"] == "given"]
        if given:
            assert bars["dose given"]["x"] == [v["day"] for v in given]
            assert bars["dose given"]["y"] == [v["dose"] for v in given]
        mand = [v for v in e.visits if v["status"] == "mandatory_hold"]
        assert ("withheld (mandatory)" in bars) == bool(mand)
        if mand:
            assert bars["withheld (mandatory)"]["x"] == [v["day"] for v in mand]
        req = [v for v in e.visits if v["status"] == "requested_hold"]
        assert ("requested hold (one-week delay)" in bars) == bool(req)
    assert all(found.values()), "the demo set should exercise both hold types"


def test_cumulative_tallies_match_outcomes():
    for key in list(app.DATA["episodes"])[::7]:
        p, anc, noise, pol, seed = key.split("|")
        e = app.episode(p, anc, noise, pol, seed)
        st = e.state(189)
        o = e.outcome
        assert abs(st["dsn_so_far"] - o["dsn_days"]) < 1e-9
        assert abs(st["dose_so_far"] - o["cum_dose"]) < 0.01
        assert st["mandatory_so_far"] == o["forced_holds"] and st["requested_so_far"] == o["requested_holds"]
        mid = e.state(100)
        assert mid["dsn_so_far"] <= st["dsn_so_far"] and mid["dose_so_far"] <= st["dose_so_far"]


def test_final_summary_only_at_day_189():
    e = app.episode("P01", "kloft_2006", "clean", "td3s", "0")
    assert "Day-189 result" not in app.card_html(e, 188, 185)
    h = app.card_html(e, 189, 186)
    assert "Day-189 result" in h and f'{e.outcome["dsn_days"]:.2f}' in h and f'{e.outcome["tumour_control"]:.2f}' in h


def test_selectors_update_every_panel():
    a = app.render("P01", "hansson_2010", "clean", "0", 120, 117)
    for args in (("P02", "hansson_2010", "clean", "0"), ("P01", "friberg_2002", "clean", "0"),
                 ("P01", "hansson_2010", "medium", "0"), ("P01", "hansson_2010", "clean", "3")):
        b = app.render(*args, 120, 117)
        changed = [a[i].plot != b[i].plot for i in (3, 5, 7)]
        if args[3] == "3":  # the rule has no training seed: only the learned panels must change
            assert changed[1] and changed[2]
        else:
            assert all(changed)
        if args[:2] != ("P01", "hansson_2010"):
            assert b[1] != a[1]  # the patient strip follows the patient and ANC model


def test_playback_controls():
    day, timer = app.tick(10, "Normal")
    assert day == 13
    day, timer = app.tick(187, "Fast")
    assert day == 189
    assert app.play(189)[0] == 0.0 and app.play(40)[0] == 40.0
    assert app.restart()[0] == 0.0


def test_matd3_card_shows_both_actors():
    h = app.card_html(app.episode("P02", "hansson_2010", "clean", "matd3", "0"), 30, 27)
    assert "Toxicity actor proposed" in h and "oncology actor adjusted" in h
    assert "Toxicity actor" not in app.card_html(app.episode("P02", "hansson_2010", "clean", "td3s", "0"), 30, 27)


def test_hold_labels():
    for key in app.DATA["episodes"]:
        p, anc, noise, pol, seed = key.split("|")
        e = app.episode(p, anc, noise, pol, seed)
        for v in e.visits:
            h = app.card_html(e, v["day"], v["day"] - 1)
            if v["status"] == "mandatory_hold":
                assert "mandatory hold" in h and re.search(r"pre-dose ANC [0-9.]+ &lt; 1.5", h)
            elif v["status"] == "requested_hold":
                assert "Treatment delayed" in h and "(&lt; 5)" in h
            else:
                assert "Treatment given" in h
        if any(v["status"] == "requested_hold" for v in e.visits) and any(
                v["status"] == "mandatory_hold" for v in e.visits):
            break


def test_findings_text_uses_cached_research_numbers():
    md = app.findings_md()
    c = app.FINDINGS["contrasts"]["A2-A1"]
    assert f'{c["point"]:+.3f}' in md and "no detectable difference" in md
    assert "not a clinical approval" in app.HOW_MD.replace("**", "").replace("\n", " ")
