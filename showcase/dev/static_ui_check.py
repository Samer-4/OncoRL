#!/usr/bin/env python
"""Browser check of the static showcase page (developer tool; not deployed).

    showcase/.venv/bin/python showcase/dev/static_ui_check.py --url http://127.0.0.1:8766/ --out <dir>

Drives the locally installed Google Chrome through Playwright. Checks:
- **Load:** the page loads the cached data, and the disclaimer is visible.
- **Overview:** it is the default tab. Its four charts carry the pre-rendered figure data. The summary text equals the
  reference app's. The hover shows a "Day N" title. "Show variability" adds and removes the per-patient lines, and the
  breakdown regroups.
- **Race:** playback keeps all three panels on one clock, pause holds it, the day box scrubs, and restart works. The
  patient and Advanced Research Settings selectors re-render every card, and day 189 shows the summaries. Leaving the
  tab pauses playback.
- **Phone:** at 390 px the page lays out at the phone's own width, and everything stacks.
- **Console:** there are no errors.

Exits non-zero on failure.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

from playwright.sync_api import sync_playwright

SHOWCASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHOWCASE / "huggingface_space"))
import app  # noqa: E402  (reference app: the expected texts)

TRACES_OFF = [9, 11, 9, 9]
TRACES_ON = [45, 47, 9, 45]


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, d):
        self.parts.append(d)


def text_of(markup: str) -> str:
    p = _Text()
    p.feed(markup)
    return re.sub(r"\s+", " ", html.unescape("".join(p.parts))).strip()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def days(page) -> list[int]:
    out = []
    for t in page.locator(".oc-day").all_inner_texts():
        m = re.match(r"Day (\d+) / 189", t.strip())
        out.append(int(m.group(1)) if m else -1)
    return out


def wait_for(fn, pred, timeout=10.0):
    t0 = time.time()
    v = fn()
    while time.time() - t0 < timeout and not pred(v):
        time.sleep(0.2)
        v = fn()
    return v


def wait_days(page, pred, timeout=10.0):
    return wait_for(lambda: days(page), lambda d: len(d) == 3 and pred(d), timeout)


def traces(page) -> list[int]:
    return page.evaluate("[...document.querySelectorAll('.oc-pop-plot')].map(e => (e.data || []).length)")


def set_day(page, value: int) -> None:
    box = page.locator("#oc-day-num")
    box.fill(str(value))
    box.press("Enter")


def phone_width(page) -> list[int]:
    return page.evaluate("[window.innerWidth, document.documentElement.scrollWidth]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8766/")
    ap.add_argument("--out", default="showcase/dev/screenshots_static")
    ap.add_argument("--timeout", type=float, default=90.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fails, notes = [], []

    def check(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        t0 = time.time()
        page.goto(a.url, wait_until="domcontentloaded")
        check(app.DISCLAIMER in norm(page.locator(".oc-disclaimer").inner_text()), "disclaimer missing at load")
        page.wait_for_selector("body[data-ready=true]", timeout=a.timeout * 1000)
        notes.append(f"page ready after {time.time() - t0:.1f}s")
        # ---------------------------------------------------------------- overview
        check(page.locator("#tab-overview").get_attribute("aria-selected") == "true", "overview is not the default tab")
        t = wait_for(lambda: traces(page), lambda v: v == TRACES_OFF, 20)
        notes.append(f"overview traces {t}")
        check(t == TRACES_OFF, f"overview charts: {t}")
        spec = json.loads((SHOWCASE / "static_space" / "data" / "overview.json").read_text())
        for i, panel in enumerate(spec["panels"]):  # the drawn data is the pre-rendered reference figure
            ys = page.evaluate(f"[...document.querySelectorAll('.oc-pop-plot')][{i}].data.map(d => d.y)")
            check(ys == [d.get("y") for d in panel["figures"]["off"]["data"]], f"{panel['key']} figure data differ")
        for sel, ref in ((".oc-pop-caption", app.pop_caption_html()), (".oc-pop-takeaway", app.takeaway_html()),
                         (".oc-pop-summary", app.summary_html())):
            got = norm(page.locator(sel).first.text_content())
            check(got == text_of(ref), f"{sel} text differs from the reference app")
        cap = page.locator(".oc-pop-caption").inner_text()
        check("deliberately selected synthetic showcase cohort" in cap and "not the held-out test population" in cap,
              "overview caption wording")
        page.screenshot(path=str(out / "static_desktop_overview.png"), full_page=True)
        plot = page.locator(".oc-pop-plot").first
        plot.scroll_into_view_if_needed()
        box = plot.bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        hover = wait_for(lambda: page.evaluate("(document.querySelector('.oc-pop-plot .hoverlayer') || {}).textContent || ''"),
                         lambda s: "Day" in s, 5)
        notes.append(f"hover: {hover[:110]}")
        check("Day" in hover and all(s in hover for s in ("ANC rule", "TD3", "MATD3")), f"hover: {hover!r}")
        page.locator(".oc-pop-col").first.screenshot(path=str(out / "static_desktop_overview_hover.png"))
        page.mouse.move(5, 5)
        page.locator("#oc-showvar").check()
        t = wait_for(lambda: traces(page), lambda v: v == TRACES_ON, 10)
        notes.append(f"variability on: traces {t}")
        check(t == TRACES_ON, f"variability toggle: {t}")
        page.locator(".oc-pop-grid").screenshot(path=str(out / "static_desktop_overview_variability.png"))
        page.locator("#oc-showvar").uncheck()
        check(wait_for(lambda: traces(page), lambda v: v == TRACES_OFF, 10) == TRACES_OFF, "variability toggle off")
        page.locator("details.oc-acc > summary", has_text="Break the averages down").click()
        page.locator('#oc-groupby input[value="patient"]').check()
        n = wait_for(lambda: page.locator("#oc-breakdown tbody tr").count(), lambda v: v == 13, 5)
        notes.append(f"breakdown by patient: {n} rows")
        check(n == 13, f"breakdown rows {n}")
        page.select_option("#oc-measure", "dsn_days")
        got = norm(page.locator("#oc-breakdown").text_content())
        check(got == text_of(app.breakdown_html("patient", "dsn_days")), "breakdown text differs from the reference app")
        page.locator("#oc-breakdown").screenshot(path=str(out / "static_desktop_overview_breakdown.png"))
        # ---------------------------------------------------------------- explore one patient
        page.locator("#tab-patient").click()
        d0 = wait_days(page, lambda d: d == [0, 0, 0])
        notes.append(f"patient tab initial days {d0}")
        check(d0 == [0, 0, 0], f"patient tab initial render {d0}")
        widths = page.evaluate("[...document.querySelectorAll('.oc-col .oc-plot')].map(e => Math.round(e.getBoundingClientRect().width))")
        notes.append(f"race chart widths {widths}")
        check(len(widths) == 3 and min(widths) > 300, f"race charts not sized: {widths}")
        page.screenshot(path=str(out / "static_desktop_patient_day0.png"), full_page=True)
        page.locator("#oc-play").click()
        d1 = wait_days(page, lambda d: d[0] >= 20 and len(set(d)) == 1, 20)
        notes.append(f"after play {d1}")
        check(d1[0] >= 20 and len(set(d1)) == 1, f"playback {d1}")
        page.locator("#oc-pause").click()
        time.sleep(1.2)
        a1 = days(page)
        time.sleep(1.5)
        a2 = days(page)
        notes.append(f"paused {a1} -> {a2}")
        check(a1 == a2 and len(set(a2)) == 1, f"pause {a1} -> {a2}")
        set_day(page, 100)
        check(wait_days(page, lambda d: d == [100, 100, 100]) == [100, 100, 100], "scrub to 100")
        set_day(page, 189)
        wait_days(page, lambda d: d == [189, 189, 189])
        finals, banner = page.locator(".oc-final").count(), page.locator(".oc-banner-final").count()
        notes.append(f"final summaries {finals}, banner {banner}")
        check(finals == 3 and banner == 1, f"final summary {finals}/{banner}")
        page.screenshot(path=str(out / "static_desktop_patient_day189.png"), full_page=True)
        before = page.locator(".oc-final").all_inner_texts()
        page.select_option("#oc-patient", "P09")
        after = wait_for(lambda: page.locator(".oc-final").all_inner_texts(), lambda v: v != before, 5)
        changed = sum(x != y for x, y in zip(before, after))
        notes.append(f"patient change re-rendered {changed}/3 cards")
        check(changed == 3, f"patient selector {changed}/3")
        page.locator("details.oc-advanced > summary").click()
        page.select_option("#oc-patient", "P07")
        before = page.locator(".oc-final").all_inner_texts()
        page.select_option("#oc-anc", "ozawa_2007")
        strip = wait_for(lambda: page.locator(".oc-patient").inner_text(), lambda s: "Ozawa 2007" in s, 5)
        after = wait_for(lambda: page.locator(".oc-final").all_inner_texts(), lambda v: v != before, 5)
        changed = sum(x != y for x, y in zip(before, after))
        notes.append(f"advanced settings: ANC model change re-rendered {changed}/3 cards")
        check("Ozawa 2007" in strip and changed == 3, f"ANC selector {changed}/3")
        page.select_option("#oc-noise", "medium")
        check("noisy labs" in wait_for(lambda: page.locator(".oc-patient").inner_text(), lambda s: "noisy" in s, 5),
              "lab selector")
        page.select_option("#oc-noise", "clean")
        page.select_option("#oc-seed", "3")
        kind = wait_for(lambda: page.locator(".oc-card-kind").all_inner_texts(), lambda v: "seed 3" in " ".join(v), 5)
        check(sum("seed 3" in k for k in kind) == 2, f"seed selector: {kind}")
        page.select_option("#oc-seed", "0")
        set_day(page, 86)
        wait_days(page, lambda d: d == [86, 86, 86])
        time.sleep(0.4)
        page.screenshot(path=str(out / "static_desktop_patient_P07_ozawa_day86.png"), full_page=True)
        page.locator("#oc-restart").click()
        d3 = wait_days(page, lambda d: 0 < d[0] < 60 and len(set(d)) == 1, 10)
        notes.append(f"restart {d3}")
        check(0 < d3[0] < 60 and len(set(d3)) == 1, f"restart {d3}")
        page.locator("#tab-overview").click()
        time.sleep(2.0)
        page.locator("#tab-patient").click()
        b1 = wait_days(page, lambda d: d[0] > 0)
        time.sleep(1.5)
        b2 = days(page)
        notes.append(f"after leaving the tab {b1} -> {b2}")
        check(b1 == b2, f"playback continued after leaving the tab {b1} -> {b2}")
        # ---------------------------------------------------------------- phone
        m = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
        m.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        m.goto(a.url, wait_until="domcontentloaded")
        m.wait_for_selector("body[data-ready=true]", timeout=a.timeout * 1000)
        wait_for(lambda: traces(m), lambda v: v == TRACES_OFF, 20)
        time.sleep(0.8)
        w = phone_width(m)
        notes.append(f"mobile overview layout/scroll width {w}")
        check(w == [390, 390], f"mobile overview width {w}")
        for sel in (".oc-sum-tile", ".oc-pop-col"):
            lefts = m.evaluate(f"[...document.querySelectorAll('{sel}')].map(e => Math.round(e.getBoundingClientRect().left))")
            check(len(lefts) == 4 and len(set(lefts)) == 1, f"{sel} not stacked: {lefts}")
        m.screenshot(path=str(out / "static_mobile_overview.png"), full_page=True)
        m.screenshot(path=str(out / "static_mobile_overview_top.png"))
        m.locator(".oc-pop-grid").scroll_into_view_if_needed()
        m.screenshot(path=str(out / "static_mobile_overview_charts.png"))
        m.locator("#tab-patient").click()
        wait_days(m, lambda d: d == [0, 0, 0])
        set_day(m, 120)
        wait_days(m, lambda d: d == [120, 120, 120])
        time.sleep(0.5)
        w = phone_width(m)
        notes.append(f"mobile patient tab layout/scroll width {w}")
        check(w == [390, 390], f"mobile patient width {w}")
        cols = m.evaluate("[...document.querySelectorAll('.oc-col')].map(e => Math.round(e.getBoundingClientRect().left))")
        check(len(set(cols)) == 1, f"cards not stacked: {cols}")
        m.screenshot(path=str(out / "static_mobile_patient_day120.png"), full_page=True)
        notes.append(f"console errors: {len(errors)}")
        check(not errors, f"console errors: {errors[:3]}")
        browser.close()
    print("\n".join(notes))
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("STATIC UI CHECK PASSED")


if __name__ == "__main__":
    main()
