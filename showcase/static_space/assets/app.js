/* OncoRL — The Chemotherapy Dosing Race (static build): page controller.
 *
 * - Population Overview: pre-rendered by the Python reference app (data/overview.json); this file only swaps the
 *   figures for "Show variability" and the breakdown tables.
 * - Explore One Patient: race.js computes each frame in the browser from the cached episodes.
 * If a data file is missing or invalid, the page shows an error and never substitutes fabricated traces.
 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const PLOT_CONFIG = { responsive: true, displaylogo: false, displayModeBar: false };
  const st = { day: 0, prev: -1.0, playing: false, timer: null, raf: 0, ready: false };
  let ui, overview, race;

  function fail(msg) {
    const box = $("oc-status");
    box.className = "oc-status-box oc-error";
    box.textContent = msg;
    box.hidden = false;
  }

  async function fetchJSON(url) {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    return res.json();
  }

  async function fetchDemoData(url) {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    let text;
    if (buf[0] === 0x1f && buf[1] === 0x8b) { // gzip bytes (a host may also serve them already decompressed)
      const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
      text = await new Response(stream).text();
    } else {
      text = new TextDecoder().decode(buf);
    }
    const d = JSON.parse(text);
    if (d.schema_version !== 1 || !d.episodes) throw new Error("unsupported demo-data schema (expected schema_version 1)");
    if (d.patients.some((p) => p.patient_id.split("-")[0].includes("test"))) {
      throw new Error("the demo data reference a test-cohort patient; refusing to display it");
    }
    return d;
  }

  // ------------------------------------------------------------------------------------------- tabs
  function selectTab(which) {
    for (const t of ["overview", "patient"]) {
      const on = t === which;
      $(`tab-${t}`).setAttribute("aria-selected", on ? "true" : "false");
      $(`tab-${t}`).tabIndex = on ? 0 : -1;
      $(`panel-${t}`).hidden = !on;
    }
    if (which === "overview") {
      pause(); // no hidden playback behind the overview
      resizePlots(document.querySelectorAll(".oc-pop-plot"));
    } else if (st.ready) {
      renderRace(); // redraw at the visible width
    }
  }

  function resizePlots(nodes) {
    if (!window.Plotly) return;
    for (const n of nodes) if (n.data) window.Plotly.Plots.resize(n);
  }

  // ------------------------------------------------------------------------------------------- overview
  function drawOverview() {
    const on = $("oc-showvar").checked;
    for (const p of overview.panels) {
      const spec = on ? p.figures.on : p.figures.off;
      window.Plotly.react($(`pop-${p.key}`), spec.data, spec.layout, PLOT_CONFIG);
    }
  }

  function drawBreakdown() {
    const by = document.querySelector('#oc-groupby input[name="groupby"]:checked').value;
    $("oc-breakdown").innerHTML = overview.breakdown[by][$("oc-measure").value];
  }

  // ------------------------------------------------------------------------------------------- the race
  function scenarioArgs() {
    return [$("oc-patient").value, $("oc-anc").value, $("oc-noise").value, $("oc-seed").value];
  }

  function renderRace() {
    if ($("panel-patient").hidden) return; // draw only when visible, so the charts get the real width
    const out = race.render(...scenarioArgs(), st.day, st.prev);
    $("oc-banner").innerHTML = out.banner;
    $("oc-patient-strip").innerHTML = out.patient;
    race.policies.forEach((p, i) => {
      $(`card-${p}`).innerHTML = out.cards[i];
      window.Plotly.react($(`fig-${p}`), out.figures[i].data, out.figures[i].layout, PLOT_CONFIG);
    });
    st.prev = out.day; // as the reference app's State: the last rendered day
    $("oc-day").value = String(out.day);
    if (document.activeElement !== $("oc-day-num")) $("oc-day-num").value = String(out.day); // never overwrite typing
  }

  function setDay(day) {
    const d = Math.max(0, Math.min(race.endDay, Math.round(Number(day))));
    if (Number.isNaN(d)) return;
    st.day = d;
    if (!st.raf) {
      st.raf = requestAnimationFrame(() => { st.raf = 0; renderRace(); }); // latest value wins, like always_last
    }
  }

  function speed() {
    const v = document.querySelector('#oc-speed input[name="speed"]:checked').value;
    return ui.constants.speeds[v] ?? 3;
  }

  function tick() {
    const next = Math.min(race.endDay, st.day + speed());
    setDay(next);
    if (next >= race.endDay) pause();
  }

  function play() {
    if (st.day >= race.endDay) setDay(0);
    if (st.timer) return;
    st.playing = true;
    st.timer = setInterval(tick, ui.constants.tick_s * 1000);
  }

  function pause() {
    st.playing = false;
    if (st.timer) clearInterval(st.timer);
    st.timer = null;
  }

  function restart() {
    pause();
    setDay(0);
    play();
  }

  // ------------------------------------------------------------------------------------------- start-up
  async function main() {
    try {
      if (!window.Plotly) throw new Error("the charting library (plotly.js) could not be loaded from cdnjs.cloudflare.com");
      [ui, overview] = await Promise.all([fetchJSON("data/ui.json"), fetchJSON("data/overview.json")]);
      const data = await fetchDemoData("data/demo_data.json.gz");
      race = window.OCRace.create(data, ui);
    } catch (err) {
      fail(`The cached demo data could not be loaded (${err.message}). This page only displays cached simulator ` +
        "outputs and never generates fallback traces. Reload the page; if the problem persists, the Space files " +
        "may be incomplete.");
      return;
    }
    drawOverview();
    $("oc-showvar").addEventListener("change", drawOverview);
    document.querySelectorAll('#oc-groupby input[name="groupby"]').forEach((r) => r.addEventListener("change", drawBreakdown));
    $("oc-measure").addEventListener("change", drawBreakdown);
    for (const t of ["overview", "patient"]) $(`tab-${t}`).addEventListener("click", () => selectTab(t));
    $("tab-overview").addEventListener("keydown", (e) => { if (e.key === "ArrowRight") { selectTab("patient"); $("tab-patient").focus(); } });
    $("tab-patient").addEventListener("keydown", (e) => { if (e.key === "ArrowLeft") { selectTab("overview"); $("tab-overview").focus(); } });
    for (const id of ["oc-patient", "oc-anc", "oc-noise", "oc-seed"]) $(id).addEventListener("change", () => setDay(st.day));
    $("oc-day").addEventListener("input", (e) => setDay(e.target.value));
    $("oc-day-num").addEventListener("change", (e) => setDay(e.target.value));
    $("oc-play").addEventListener("click", play);
    $("oc-pause").addEventListener("click", pause);
    $("oc-restart").addEventListener("click", restart);
    st.ready = true; // the race is drawn when its tab is first shown
    $("oc-status").hidden = true;
    document.body.dataset.ready = "true";
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
