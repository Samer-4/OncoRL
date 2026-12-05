#!/usr/bin/env python
"""Browser check of the static OncoRL showcase (Playwright driving the installed Google Chrome).

    python3 -m http.server 8766 --bind 127.0.0.1 --directory showcase/static_space
    showcase/.venv/bin/python showcase/dev/static_ui_check.py --url http://127.0.0.1:8766/ --out showcase/dev/screenshots_v2

Each check is printed as PASS/FAIL; the script exits non-zero on any failure. Expected day-189 numbers are computed
here, in Python, from the same data files the page loads (manifest + shards), with the page's display rules.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}", flush=True)


def trim(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def fetch(url: str, gz: bool = False):
    raw = urllib.request.urlopen(url).read()
    return json.loads(gzip.decompress(raw) if gz else raw)


def expected_row(ep: dict) -> list[str]:
    o = ep["outcome"]
    r = (1 + o["pct_change_d189"] / 100) * 100
    rel = "<1%" if r < 0.5 else f"{math.floor(r + 0.5)}%"  # JavaScript Math.round
    return [rel, trim(o["dsn_days"]), trim(o["longest_severe_run_days"]), str(o["n_doses"]),
            str(o["forced_holds"] + o["requested_holds"]), str(math.floor(o["cum_dose"] + 0.5))]


def js_state(pg) -> dict:
    return pg.evaluate("""() => { const e = window.__oncorl && window.__oncorl.explorer; if (!e) return {panels: []};
        return {day: e.day, j: e.j, playing: e.playing,
        patient: e.patient, anc: e.anc, noise: e.noise, seed: e.seed,
        panels: e.panels.map(p => ({pid: p.pid, state: p.state, j: p.m ? p.m.j : null}))}; }""")


def wait_ready(pg, timeout=20.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = js_state(pg)
        if s["panels"] and all(p["state"] in ("ready", "error", "unavailable") for p in s["panels"]) and \
                pg.locator(".panel .tumour-svg, .panel .panel-unavail").count() >= len(s["panels"]):
            return True
        time.sleep(0.1)
    return False


def table_rows(pg) -> list[list[str]]:
    return pg.evaluate("""() => [...document.querySelectorAll('#standings tbody tr')].map(tr =>
        [...tr.querySelectorAll('td')].slice(1).map(td => (td.childNodes[0] ? td.childNodes[0].textContent : '').trim()))""")


def run(url: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    man = fetch(url + "data/manifest.json")
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        # ================================================================== desktop
        ctx = b.new_context(viewport={"width": 1440, "height": 900})
        pg = ctx.new_page()
        errors: list[str] = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(url)
        check("default view is the Patient Explorer", pg.get_attribute("#tab-explorer", "aria-selected") == "true")
        check("panels load", wait_ready(pg))
        s = js_state(pg)
        check("Bayesian LexTD3 is displayed first", s["panels"][0]["pid"] == "blx" and s["panels"][0]["state"] == "ready"
              and pg.locator(".panel.p-blx").count() == 1 and "Bayesian LexTD3" in pg.locator(".panel").first.inner_text())
        check("default comparison is BLX, LexTD3, optimized rule", [q["pid"] for q in s["panels"]] == ["blx", "lxn", "rule_opt"])
        check("default patient follows the manifest rule", s["patient"] == man["default_patient"]["id"],
              f"{s['patient']} ({man['default_patient']['rule'][:60]}...)")
        check("default settings: Hansson 2010, medium noise, seed 0", (s["anc"], s["noise"], s["seed"]) == ("hansson_2010", "medium", "0"))
        chips = pg.locator(".chip .ctum").all_inner_texts()
        check("tumor-response chip labels", set(chips) == {"High tumor response", "Moderate tumor response", "Low tumor response"},
              str(sorted(set(chips))))
        intro = pg.inner_text("#view-explorer .intro") + " " + pg.inner_text(".patients-help")
        check("explorer explanations present", "particularly those susceptible to severe neutropenia" in intro and
              "how well their tumor responds" in intro and "not by starting tumor size" in intro)
        check("neutropenia indicators kept (red and gray)", pg.locator(".chip .ctox.sens").count() + pg.locator(".chip .ctox.tol").count() == 12)
        pg.screenshot(path=str(out / "1_desktop_initial.png"), full_page=True)
        # ---- playback
        pg.click("#btn-play")
        time.sleep(1.5)
        s = js_state(pg)
        check("playback advances", s["playing"] and s["day"] > 8, f"day {s['day']:.1f} after 1.5 s")
        check("all panels on the same simulated day", len({q["j"] for q in s["panels"]}) == 1 and s["panels"][0]["j"] == s["j"])
        pg.click("#btn-play")
        d0 = js_state(pg)["day"]
        time.sleep(0.6)
        s = js_state(pg)
        check("pause holds the day", not s["playing"] and abs(s["day"] - d0) < 1e-9)
        check("button offers Resume when paused mid-course", "Resume" in pg.inner_text("#btn-play"))
        for _ in range(9):
            pg.click("#btn-play")
        assert js_state(pg)["playing"]
        d1 = js_state(pg)["day"]
        time.sleep(1.0)
        rate = js_state(pg)["day"] - d1
        check("rapid play/pause leaves one animation loop", 6.0 < rate < 14.0, f"{rate:.1f} days/s at 1x (expected about 10.5)")
        pg.click('.speed button[data-speed="4"]')
        d1 = js_state(pg)["day"]
        time.sleep(0.8)
        rate4 = (js_state(pg)["day"] - d1) / 0.8
        check("4x speed", 30 < rate4 < 50 or js_state(pg)["day"] >= 189, f"{rate4:.1f} days/s")
        pg.click('.speed button[data-speed="1"]')
        pg.click("#btn-play") if js_state(pg)["playing"] else None
        pg.click("#btn-restart")
        s = js_state(pg)
        check("restart returns to day 0", s["day"] == 0 and not s["playing"] and pg.inner_text("#day-num") == "0")
        pg.fill("#scrubber", "100")
        pg.dispatch_event("#scrubber", "input")
        s = js_state(pg)
        check("scrubber moves every panel", s["j"] == 400 and all(q["j"] == 400 for q in s["panels"]), f"j={s['j']}")
        pg.click("#btn-play")
        time.sleep(0.9)
        pg.click("#btn-play")
        pg.screenshot(path=str(out / "2_desktop_midway.png"), full_page=True)
        # ---- day 189 equals the outcome records
        pg.click("#btn-end")
        time.sleep(0.2)
        s = js_state(pg)
        rows = table_rows(pg)
        ok, det = s["j"] == 756, []
        for i, q in enumerate(s["panels"]):
            seed = s["seed"] if man["policies"][q["pid"]]["seeded"] else "-"
            sh = fetch(url + "data/" + man["policies"][q["pid"]]["shards"][f"{s['anc']}|{s['noise']}"]["file"], gz=True)
            ep = sh["episodes"][f"{s['patient']}|{s['anc']}|{s['noise']}|{q['pid']}|{seed}"]
            exp = expected_row(ep)
            if rows[i] != exp:
                ok = False
                det.append(f"{q['pid']}: table {rows[i]} != outcome {exp}")
            panel = pg.locator(".panel").nth(i)
            meter = panel.locator(".meter-val").inner_text()
            stats = panel.locator(".stats b").all_inner_texts()
            if trim(ep["outcome"]["dsn_days"]) not in meter or stats != [exp[3], exp[4], exp[5]] or \
                    panel.locator(".tumour-read .big").inner_text().split()[0] != exp[0]:
                ok = False
                det.append(f"{q['pid']}: panel {meter} {stats} disagrees with the table")
        check("day 189: table and panels equal the environment outcome records", ok, "; ".join(det))
        pg.screenshot(path=str(out / "3_desktop_final.png"), full_page=True)
        # ---- patient switch
        pg.click('.chip[data-id="P05"]')
        wait_ready(pg)
        s = js_state(pg)
        check("patient switch resets the timeline", s["patient"] == "P05" and s["day"] == 0 and "P05." in pg.inner_text("#patient-desc"))
        # ---- strategy switch keeps the day
        pg.fill("#scrubber", "60")
        pg.dispatch_event("#scrubber", "input")
        pg.locator(".panel").nth(1).locator("select").select_option("td3n")
        wait_ready(pg)
        s = js_state(pg)
        check("strategy switch keeps a synchronized day", s["panels"][1]["pid"] == "td3n" and s["j"] == 240 and
              all(q["j"] == 240 for q in s["panels"]) and "Noise-trained TD3" in pg.locator(".panel").nth(1).inner_text())
        groups = pg.evaluate("[...document.querySelector('.panel select').querySelectorAll('optgroup')].map(g => g.label)")
        check("strategy menu groups", groups == [g for g in ["Our methods", "Baselines", "Literature-inspired adaptations",
                                                             "Earlier research agents"] if g in groups] and len(groups) >= 2, str(groups))
        # ---- add a strategy, then advanced settings
        pg.click("#btn-add")
        wait_ready(pg)
        check("a fourth strategy can be added", len(js_state(pg)["panels"]) == 4)
        pg.click("#settings > summary")
        pg.click('#set-anc button[data-v="friberg_2002"]')
        pg.click('#set-noise button[data-v="clean"]')
        pg.click('#set-seed button[data-v="3"]')
        wait_ready(pg)
        s = js_state(pg)
        subs = pg.evaluate("[...document.querySelectorAll('#standings tbody td:first-child .sub')].map(e => e.textContent)")
        check("advanced settings reload every panel", (s["anc"], s["noise"], s["seed"]) == ("friberg_2002", "clean", "3")
              and s["day"] == 0 and all(q["state"] == "ready" for q in s["panels"]), str(subs))
        check("deterministic rule shows no seed; learned show seed 3", "deterministic" in subs and "seed 3" in subs)
        # ---- Bayesian insight panel
        pg.click("#belief-panel > summary")
        time.sleep(0.4)
        txt = pg.inner_text("#belief-body")
        check("Bayesian insight panel at the first visit", "Visit on day 0" in txt and "Predicted severe days" in txt)
        pg.fill("#scrubber", "100")
        pg.dispatch_event("#scrubber", "input")
        time.sleep(0.3)
        txt = pg.inner_text("#belief-body")
        vday = float(txt.split("Visit on day ")[1].split(".")[0])
        check("belief shows the latest visit on or before the current day (no future data)", vday <= 100, f"visit day {vday}")
        # ---- keyboard: Space toggles playback when focus is not on a control
        pg.evaluate("document.activeElement && document.activeElement.blur()")
        pg.keyboard.press("Space")
        time.sleep(0.3)
        st1 = js_state(pg)["playing"]
        pg.keyboard.press("Space")
        check("Space toggles playback", st1 and not js_state(pg)["playing"])
        # ---- leaving the tab pauses
        pg.click("#btn-play")
        pg.click("#tab-results")
        time.sleep(0.2)
        check("leaving the Patient Explorer pauses playback", not js_state(pg)["playing"])
        # ================================================================== population
        pg.wait_for_selector("#study-body svg .pt", timeout=10000)
        time.sleep(0.6)
        npts = pg.locator(".pop-card").first.locator("svg g.pt[data-id]").count()
        check("S22 scatter shows the six arms", npts == 6, str(npts))
        body = pg.inner_text("#study-body")
        check("sensitive-subgroup finding emphasized", pg.locator(".callout").count() == 1 and
              "susceptible to neutropenia, 14% exceeded the toxicity budget with Bayesian LexTD3, compared with 57%" in pg.inner_text(".callout"))
        check("research takeaway and statistical qualification present", "Our next goal is improving tumor control" in body and
              "superiority at matched toxicity remains unproven" in body)
        nci = pg.locator(".pop-card").first.locator("svg line").count()
        pg.locator(".pop-card").first.locator("label.toggle").nth(0).click()
        time.sleep(0.3)
        check("95% interval toggle draws intervals", pg.locator(".pop-card").first.locator("svg line").count() > nci + 30)
        pg.locator(".pop-card").first.locator("label.toggle").nth(1).click()
        time.sleep(0.3)
        check("rule frontier toggle draws the frontier points", pg.locator(".pop-card").first.locator("svg circle[r='2.6']").count() == 23)
        pg.evaluate("document.querySelector('g.pt[data-id=\"BLX\"]').scrollIntoView({block: 'center'})")
        bb = pg.locator('g.pt[data-id="BLX"] circle[r="15"]').first.bounding_box()
        pg.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
        time.sleep(0.15)
        tip = pg.inner_text("#tooltip") if pg.is_visible("#tooltip") else ""
        check("hover tooltip", "Bayesian LexTD3" in tip and "0.251" in tip and "7.55%" in tip, tip.replace("\n", " | ")[:120])
        pg.mouse.move(5, 5)
        pg.evaluate("document.querySelector('g.pt[data-id=\"RULE\"]').focus()")
        time.sleep(0.15)
        tip = pg.inner_text("#tooltip") if pg.is_visible("#tooltip") else ""
        check("keyboard-focus tooltip", "Optimized dosing rule" in tip and "Deterministic" in tip)
        pg.screenshot(path=str(out / "4_desktop_s22.png"), full_page=True)
        pg.click('.study-switch [data-study="s21"]')
        time.sleep(0.6)
        card = pg.locator(".pop-card").first
        check("S21 view shows eight arms", card.locator("svg g.pt[data-id]").count() == 8)
        check("S21 frontier toggle is disabled", card.locator("label.toggle input").nth(1).is_disabled())
        y0 = pg.evaluate("""() => { const s = document.querySelector('.pop-card svg'); const t = [...s.querySelectorAll('text')].find(t => t.textContent.startsWith('No net change'));
             const g = s.querySelector('g.pt[data-id="MCTS_G"] circle:last-of-type'); return [ +t.getAttribute('y') + 6, +g.getAttribute('cy') ]; }""")
        check("negative tumor control is plotted below zero (not clamped)", y0[1] > y0[0], str(y0))
        check("S21 headline is exploratory and limited", "exploratory" in pg.inner_text("#study-body") and
              "not established" in pg.inner_text("#study-body"))
        pg.screenshot(path=str(out / "5_desktop_s21.png"), full_page=True)
        check("no console errors (desktop)", not errors, "; ".join(errors[:3]))
        ctx.close()
        # ================================================================== failure modes
        ctx = b.new_context(viewport={"width": 1280, "height": 900})
        pg = ctx.new_page()
        pg.route("**/data/episodes/lxn/**", lambda r: r.fulfill(status=404, body="missing"))
        pg.route("**/data/episodes/rule_opt/**", lambda r: r.fulfill(status=200, body=b"\x1f\x8b corrupted"))
        pg.goto(url)
        wait_ready(pg)
        s = js_state(pg)
        texts = pg.locator(".panel").all_inner_texts()
        check("a missing shard shows an explicit message, other panels still render",
              s["panels"][0]["state"] == "ready" and s["panels"][1]["state"] == "error" and "could not be loaded" in texts[1])
        check("a corrupted shard fails the integrity check and is not drawn",
              s["panels"][2]["state"] == "error" and "integrity check" in texts[2] and pg.locator(".panel").nth(2).locator("svg.chart").count() == 0)
        ctx.close()
        ctx = b.new_context(viewport={"width": 1280, "height": 900})
        pg = ctx.new_page()
        perr: list[str] = []
        pg.on("pageerror", lambda e: perr.append(str(e)))
        pg.route("**/data/manifest.json", lambda r: r.fulfill(status=404, body="missing"))
        pg.goto(url)
        time.sleep(1.5)
        st = pg.inner_text("#explorer-status")
        check("without patient data: clear message and no fabricated curves",
              "could not be loaded" in st and pg.locator(".panel svg").count() == 0)
        check("population results work without the patient data", pg.get_attribute("#tab-results", "aria-selected") == "true"
              and pg.locator(".pop-card svg g.pt").count() > 0 and not perr)
        ctx.close()
        # ================================================================== phone
        ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        pg = ctx.new_page()
        errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(url)
        wait_ready(pg)
        dims = pg.evaluate("[innerWidth, document.documentElement.scrollWidth]")
        check("phone: no horizontal page overflow (explorer)", dims[0] == 390 and dims[1] <= 390, str(dims))
        widths = pg.evaluate("[...document.querySelectorAll('.panel')].map(p => Math.round(p.getBoundingClientRect().width))")
        check("phone: panels stack at full width", all(w > 330 for w in widths), str(widths))
        tgt = pg.evaluate("""() => [...document.querySelectorAll('#btn-play, #btn-restart, #btn-end, .speed button, .chip')]
            .map(e => e.getBoundingClientRect()).filter(r => r.width > 0).map(r => Math.min(r.width, r.height))""")
        check("phone: touch targets at least 40 px", min(tgt) >= 40, f"min {min(tgt):.0f}px")
        pg.tap("#btn-play")
        time.sleep(1.2)
        pg.tap("#btn-play")
        pg.screenshot(path=str(out / "6_mobile_explorer.png"), full_page=True)
        pg.tap("#tab-results")
        pg.wait_for_selector("#study-body svg .pt")
        time.sleep(0.6)
        dims = pg.evaluate("[innerWidth, document.documentElement.scrollWidth]")
        check("phone: no horizontal page overflow (results)", dims[1] <= 390, str(dims))
        pg.evaluate("document.querySelector('g.pt[data-id=\"BLX\"]').scrollIntoView({block: 'center'})")
        bb = pg.locator('g.pt[data-id="BLX"] circle[r="15"]').first.bounding_box()
        pg.touchscreen.tap(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
        time.sleep(0.15)
        check("phone: tap shows a tooltip", pg.is_visible("#tooltip") and "Bayesian LexTD3" in pg.inner_text("#tooltip"))
        pg.screenshot(path=str(out / "7_mobile_results.png"), full_page=True)
        check("no console errors (phone)", not errors, "; ".join(errors[:3]))
        ctx.close()
        b.close()
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed; screenshots in {out}")
    (out / "ui_check_results.json").write_text(json.dumps([{"check": n, "pass": ok, "detail": d} for n, ok, d in RESULTS], indent=1))
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8766/")
    ap.add_argument("--out", default="showcase/dev/screenshots_v2")
    a = ap.parse_args()
    run(a.url if a.url.endswith("/") else a.url + "/", Path(a.out))
