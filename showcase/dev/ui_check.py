#!/usr/bin/env python
"""Browser check of the running showcase app (developer tool; not deployed).

    showcase/.venv/bin/python showcase/dev/ui_check.py --url http://127.0.0.1:7861 --out <dir>

Drives the locally installed Google Chrome through Playwright (channel="chrome"; no browser download). Exits non-zero
on any failure.

Population Overview (the default tab):
- the caption and summary appear;
- four charts render, with a "Day N" hover title;
- "Show variability" adds and removes the per-patient lines;
- the breakdown table regroups.

Explore One Patient:
- playback advances all three panels on one clock, pause holds it, the slider scrubs and restart works;
- the patient selector and the Advanced Research Settings re-render every panel;
- the final summary appears on day 189;
- leaving the tab pauses playback.

Also checks the phone layout: the page lays out at the phone's own 390 px width, with no zoom-out, and the tiles,
charts and cards stack. It also checks that the console has no errors. Saves desktop and mobile screenshots.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

TRACES_OFF = [9, 11, 9, 9]  # tumour, ANC (+ 2 thresholds), severe, dose: 3 bands x 2 edges + 3 means
TRACES_ON = [45, 47, 9, 45]  # + 12 patient lines x 3 strategies (none on the severe-share chart)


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


def wait_days(page, pred, timeout=10.0) -> list[int]:
    return wait_for(lambda: days(page), lambda d: len(d) == 3 and pred(d), timeout)


def traces(page) -> list[int]:
    return page.evaluate("[...document.querySelectorAll('.oc-pop-plot .js-plotly-plot')].map(e => (e.data || []).length)")


def phone_width(page) -> list[int]:
    """[layout viewport width, document scroll width]. A mobile browser widens the layout viewport (zooming out) when
    content is wider than the screen, so scrollWidth - innerWidth alone can read 0 on an overflowing page."""
    return page.evaluate("[window.innerWidth, document.documentElement.scrollWidth]")


def set_day(page, value: int) -> None:
    box = page.locator(".oc-day-slider input[type=number]")
    box.fill(str(value))
    box.press("Enter")


def pick(page, label: str, option: str) -> None:
    page.get_by_label(label).click()
    page.get_by_role("option", name=re.compile(option)).click()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7861")
    ap.add_argument("--out", default="showcase/dev/screenshots")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fails, notes = [], []

    def check(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(a.url, wait_until="domcontentloaded")

        # ---------------------------------------------------------------- population overview (default tab)
        t = wait_for(lambda: traces(page), lambda v: v == TRACES_OFF, 30)
        notes.append(f"overview traces {t}")
        check(t == TRACES_OFF, f"overview charts did not render: {t}")
        sel = page.get_by_role("tab", name="Population Overview").get_attribute("aria-selected")
        check(sel == "true", "Population Overview is not the default tab")
        cap = page.locator(".oc-pop-caption").inner_text()
        check("deliberately selected synthetic showcase cohort" in cap and "not the held-out test population" in cap,
              "overview caption missing")
        tiles = page.locator(".oc-sum-tile").count()
        rows = page.locator(".oc-sum-row").count()
        notes.append(f"summary tiles {tiles}, rows {rows}")
        check(tiles == 4 and rows == 12, f"summary has {tiles} tiles / {rows} rows")
        page.screenshot(path=str(out / "desktop_overview.png"), full_page=True)
        plot = page.locator(".oc-pop-plot .js-plotly-plot").first
        plot.scroll_into_view_if_needed()
        box = plot.bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        hover = wait_for(lambda: page.evaluate("document.querySelector('.oc-pop-plot .hoverlayer').textContent"),
                         lambda s: "Day" in s, 5)
        notes.append(f"hover: {hover[:120]}")
        check("Day" in hover and all(s in hover for s in ("ANC rule", "TD3", "MATD3")), f"hover label: {hover!r}")
        page.locator(".oc-pop-col").first.screenshot(path=str(out / "desktop_overview_hover.png"))
        page.mouse.move(5, 5)
        page.get_by_label("Show variability").check()
        t = wait_for(lambda: traces(page), lambda v: v == TRACES_ON, 15)
        notes.append(f"variability on: traces {t}")
        check(t == TRACES_ON, f"variability toggle did not add per-patient lines: {t}")
        time.sleep(0.5)
        page.locator(".oc-pop-grid").screenshot(path=str(out / "desktop_overview_variability.png"))
        page.get_by_label("Show variability").uncheck()
        t = wait_for(lambda: traces(page), lambda v: v == TRACES_OFF, 15)
        check(t == TRACES_OFF, f"variability toggle did not remove the lines: {t}")
        page.get_by_text("Break the averages down by ANC model, lab condition or patient").click()
        page.get_by_label("Patient", exact=True).check()
        n = wait_for(lambda: page.locator(".oc-breakdown tbody tr").count(), lambda v: v == 13, 10)
        notes.append(f"breakdown by patient: {n} rows")
        check(n == 13, f"breakdown by patient shows {n} rows (expected 12 + total)")
        page.locator(".oc-breakdown").screenshot(path=str(out / "desktop_overview_breakdown.png"))

        # ---------------------------------------------------------------- explore one patient
        page.get_by_role("tab", name="Explore One Patient").click()
        d0 = wait_days(page, lambda d: d == [0, 0, 0], 20)
        notes.append(f"patient tab initial days {d0}")
        check(d0 == [0, 0, 0], f"patient tab initial render: {d0}")
        widths = page.evaluate("[...document.querySelectorAll('.oc-col .js-plotly-plot')]"
                               ".map(e => Math.round(e.getBoundingClientRect().width))")
        notes.append(f"race chart widths {widths}")
        check(len(widths) == 3 and min(widths) > 300, f"race charts not sized for the visible tab: {widths}")
        page.screenshot(path=str(out / "desktop_patient_day0.png"), full_page=True)
        page.get_by_role("button", name="▶ Play").click()
        d1 = wait_days(page, lambda d: d[0] >= 20 and len(set(d)) == 1, 20)
        notes.append(f"after play {d1}")
        check(d1[0] >= 20 and len(set(d1)) == 1, f"playback did not advance in sync: {d1}")
        page.get_by_role("button", name="❚❚ Pause").click()
        time.sleep(1.5)
        a1 = days(page)
        time.sleep(1.5)
        a2 = days(page)
        notes.append(f"paused {a1} -> {a2}")
        check(a1 == a2 and len(set(a2)) == 1, f"pause did not hold the clock: {a1} -> {a2}")
        page.screenshot(path=str(out / "desktop_patient_playing.png"), full_page=True)
        set_day(page, 100)
        d2 = wait_days(page, lambda d: d == [100, 100, 100])
        notes.append(f"scrub to 100 {d2}")
        check(d2 == [100, 100, 100], f"scrub failed: {d2}")
        set_day(page, 189)
        wait_days(page, lambda d: d == [189, 189, 189])
        time.sleep(0.5)
        finals, banner = page.locator(".oc-final").count(), page.locator(".oc-banner-final").count()
        notes.append(f"final summaries {finals}, banner {banner}")
        check(finals == 3 and banner == 1, f"final summary missing: {finals} cards, banner {banner}")
        page.screenshot(path=str(out / "desktop_patient_day189.png"), full_page=True)
        before = page.locator(".oc-final").all_inner_texts()
        pick(page, "Synthetic patient", r"^P09")
        after = wait_for(lambda: page.locator(".oc-final").all_inner_texts(), lambda v: v != before, 10)
        changed = sum(x != y for x, y in zip(before, after))
        notes.append(f"patient change re-rendered {changed}/3 cards")
        check(changed == 3, f"patient selector updated {changed}/3 cards")
        page.screenshot(path=str(out / "desktop_patient_P09_day189.png"), full_page=True)
        # advanced research settings: ANC model (and the patient) re-render the race
        page.get_by_text("Advanced Research Settings").click()
        pick(page, "Synthetic patient", r"^P07")
        page.locator(".oc-patient").filter(has_text="P07").first.wait_for(timeout=10000)
        before = page.locator(".oc-final").all_inner_texts()
        pick(page, "ANC (neutropenia) model", "Ozawa 2007")
        strip = wait_for(lambda: page.locator(".oc-patient").inner_text(), lambda s: "Ozawa 2007" in s, 10)
        after = wait_for(lambda: page.locator(".oc-final").all_inner_texts(), lambda v: v != before, 10)
        changed = sum(x != y for x, y in zip(before, after))
        notes.append(f"advanced settings: ANC model change re-rendered {changed}/3 cards")
        check("Ozawa 2007" in strip and changed == 3, f"ANC model selector updated {changed}/3 cards")
        pick(page, "Lab measurements", "Noisy labs")
        strip = wait_for(lambda: page.locator(".oc-patient").inner_text(), lambda s: "noisy labs" in s, 10)
        check("noisy labs" in strip, "lab-condition selector did not update the patient strip")
        pick(page, "Lab measurements", "Exact labs")
        wait_for(lambda: page.locator(".oc-patient").inner_text(), lambda s: "exact labs" in s, 10)
        set_day(page, 86)
        wait_days(page, lambda d: d == [86, 86, 86])
        time.sleep(0.5)
        page.screenshot(path=str(out / "desktop_patient_P07_ozawa_day86.png"), full_page=True)
        # leaving the tab pauses playback
        page.get_by_role("button", name="↺ Restart").click()
        d3 = wait_days(page, lambda d: 0 < d[0] < 60 and len(set(d)) == 1, 10)
        notes.append(f"restart {d3}")
        check(len(set(d3)) == 1 and 0 < d3[0] < 60, f"restart: {d3}")
        page.get_by_role("tab", name="Population Overview").click()
        time.sleep(2.0)
        page.get_by_role("tab", name="Explore One Patient").click()
        b1 = wait_days(page, lambda d: d[0] > 0)
        time.sleep(1.5)
        b2 = days(page)
        notes.append(f"after leaving the tab {b1} -> {b2}")
        check(b1 == b2, f"playback kept running after leaving the tab: {b1} -> {b2}")

        # ---------------------------------------------------------------- phone width
        m = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
        m.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        m.goto(a.url, wait_until="domcontentloaded")
        wait_for(lambda: traces(m), lambda v: v == TRACES_OFF, 30)
        time.sleep(1.0)
        width = phone_width(m)
        notes.append(f"mobile overview layout/scroll width {width} (viewport 390)")
        check(width == [390, 390], f"mobile overview is wider than the phone (layout, scroll): {width}")
        for sel in (".oc-sum-tile", ".oc-pop-col"):
            lefts = m.evaluate(f"[...document.querySelectorAll('{sel}')].map(e => Math.round(e.getBoundingClientRect().left))")
            notes.append(f"mobile {sel} left edges {sorted(set(lefts))} (stacked if one value)")
            check(len(lefts) == 4 and len(set(lefts)) == 1, f"{sel} not stacked on mobile: {lefts}")
        m.screenshot(path=str(out / "mobile_overview.png"), full_page=True)
        m.screenshot(path=str(out / "mobile_overview_top.png"))
        m.locator(".oc-pop-grid").scroll_into_view_if_needed()
        m.screenshot(path=str(out / "mobile_overview_charts.png"))
        m.get_by_role("tab", name="Explore One Patient").click()
        wait_days(m, lambda d: d == [0, 0, 0], 20)
        set_day(m, 120)
        wait_days(m, lambda d: d == [120, 120, 120])
        time.sleep(0.5)
        width = phone_width(m)
        notes.append(f"mobile patient tab layout/scroll width {width} (viewport 390)")
        check(width == [390, 390], f"mobile patient tab is wider than the phone (layout, scroll): {width}")
        cols = m.evaluate("[...document.querySelectorAll('.oc-col')].map(e => Math.round(e.getBoundingClientRect().left))")
        notes.append(f"mobile card left edges {cols} (stacked if equal)")
        check(len(set(cols)) == 1, f"cards not stacked on mobile: {cols}")
        m.screenshot(path=str(out / "mobile_patient_day120.png"), full_page=True)
        notes.append(f"console errors: {len(errors)}")
        check(not errors, f"console errors: {errors[:3]}")
        browser.close()
    print("\n".join(notes))
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("UI CHECK PASSED")


if __name__ == "__main__":
    main()
