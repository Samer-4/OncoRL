// Patient Explorer: synchronized replay of cached simulator episodes. Nothing here simulates or interpolates:
// every curve, dose and count is read from the exported episode, and day-189 numbers are the environment's
// own outcome record.
import { svg, h, linear, logScale, trim, minus, esc, bindTip, showTip, hideTip, onWidth } from "./util.js";
import { IntegrityError } from "./data.js";

const STEP = 0.25;           // simulator grid (days)
const LAST = 756;            // grid index of day 189
const END = 189;
const DAYS_PER_SEC = 10.5;   // 1x: the 189 days take 18 s
const BUDGET = 10;
const DEFAULT_PANELS = ["blx", "lxn", "rule_opt"];
const MAX_PANELS = 5;
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)");

const RESPONSE = { high: "High", intermediate: "Moderate", low: "Low" }; // reference-schedule tumour-response stratum
const fmtAnc = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x >= 0.1 ? x.toFixed(2) : x.toFixed(3));

// ------------------------------------------------------------------------------------------ episode metrics
/** Everything a panel or the table shows at grid index j; day 189 uses the environment's outcome record. */
export function metrics(ep, j) {
  const t = j * STEP;
  const final = j >= LAST;
  const o = ep.outcome;
  let sev = 0, longest = 0;
  for (const [a, b] of ep.severe_intervals) {
    if (a >= t) break;
    const d = Math.min(b, t) - a;
    sev += d;
    if (d > longest) longest = d;
  }
  const vis = ep.visits.filter((v) => v.day <= t + 1e-9);
  const lastVisitDay = ep.visits[ep.visits.length - 1].day;
  const allIn = t >= lastVisitDay - 1e-9;  // every decision has been made: totals equal the outcome record
  const given = vis.filter((v) => v.status === "given");
  const forced = vis.filter((v) => v.status === "mandatory_hold").length;
  const requested = vis.filter((v) => v.status === "requested_hold").length;
  const rel = final ? 1 + o.pct_change_d189 / 100 : ep.sld_true[j] / ep.sld_true[0];
  return {
    j, t, final, rel,
    sev: final ? o.dsn_days : sev,
    longest: final ? o.longest_severe_run_days : longest,
    nDoses: allIn ? o.n_doses : given.length,
    forced: allIn ? o.forced_holds : forced,
    requested: allIn ? o.requested_holds : requested,
    cum: allIn ? o.cum_dose : given.reduce((s, v) => s + v.dose, 0),
    visit: vis[vis.length - 1] || null,
    next: ep.visits[vis.length] || null,
    ancNow: ep.anc_true[j],
  };
}

export function sizeText(rel) {
  if (rel * 100 < 0.5) return { of: "<1%", chg: "Shrunk by more than 99%" };
  const p = Math.round(rel * 100);
  const c = p - 100;
  return { of: `${p}%`, chg: c < 0 ? `Shrunk by ${-c}%` : c > 0 ? `Grew by ${c}%` : "No net change" };
}

function decisionHTML(m, ep, pol) {
  const v = m.visit;
  if (!v) return "";
  const day = trim(v.day, 2);
  let s;
  if (v.status === "given") {
    s = `<strong>Day ${day}:</strong> ${Math.round(v.dose)} mg/m² administered.`;
    if (v.d_tox !== undefined) {
      s += ` <span class="next">Toxicity actor proposed ${Math.round(v.d_tox)}; oncology actor adjusted by ${minus(Math.round(v.d_adj))}.</span>`;
    }
  } else if (v.status === "mandatory_hold") {
    s = `<strong>Day ${day}:</strong> treatment withheld. Measured neutrophils (${fmtAnc(v.anc_measured)}) were below the protocol threshold of 1.5.`;
  } else {
    s = `<strong>Day ${day}:</strong> treatment withheld. The strategy asked for ${trim(v.request, 1)} mg/m², below the 5 mg/m² minimum dose, which counts as a hold.`;
  }
  const nxt = m.next ? `Next visit: day ${trim(m.next.day, 2)}.` : `No further visits. Outcome assessed on day ${END}.`;
  return `${s}<span class="next">${nxt}</span>`;
}

// ------------------------------------------------------------------------------------------ tumour shape
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function blobPath(seedStr, r0) {
  let seed = 0;
  for (const c of seedStr) seed = (seed * 31 + c.charCodeAt(0)) >>> 0;
  const r = rng(seed);
  const ph = [r() * 6.28, r() * 6.28, r() * 6.28];
  const am = [0.07 + 0.04 * r(), 0.04 + 0.03 * r(), 0.02 + 0.02 * r()];
  const n = 48, pts = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const rr = r0 * (1 + am[0] * Math.sin(3 * a + ph[0]) + am[1] * Math.sin(5 * a + ph[1]) + am[2] * Math.sin(7 * a + ph[2]));
    pts.push([rr * Math.cos(a), rr * Math.sin(a)]);
  }
  let d = `M${pts[0][0].toFixed(2)},${pts[0][1].toFixed(2)}`;
  for (let i = 0; i < n; i++) { // Catmull-Rom to cubic Bezier
    const p0 = pts[(i - 1 + n) % n], p1 = pts[i], p2 = pts[(i + 1) % n], p3 = pts[(i + 2) % n];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += `C${c1[0].toFixed(2)},${c1[1].toFixed(2)} ${c2[0].toFixed(2)},${c2[1].toFixed(2)} ${p2[0].toFixed(2)},${p2[1].toFixed(2)}`;
  }
  return d + "Z";
}
const TUMOUR_R = 30, TUMOUR_MAX = 1.6;

// ------------------------------------------------------------------------------------------ the view
export class Explorer {
  constructor(store, opts) {
    this.store = store;
    this.m = store.m;
    this.onStatus = opts.onStatus;
    const s = this.settingsFromManifest();
    this.anc = s.anc;
    this.noise = s.noise;
    this.seed = "0";
    this.patient = this.m.default_patient.id;
    this.day = 0;
    this.j = 0;
    this.speed = 1;
    this.playing = false;
    this.raf = null;
    this.version = 0;
    this.panels = [];
    this.el = {
      chips: document.getElementById("patient-chips"), desc: document.getElementById("patient-desc"),
      panels: document.getElementById("panels"), play: document.getElementById("btn-play"),
      scrub: document.getElementById("scrubber"), dayNum: document.getElementById("day-num"),
      table: document.getElementById("standings"), add: document.getElementById("btn-add"),
      belief: document.getElementById("belief-panel"), beliefBody: document.getElementById("belief-body"),
      legend: document.getElementById("panel-legend"),
    };
    this.buildChips();
    this.buildSettings();
    this.buildLegend();
    this.bindPlayer();
    for (const pid of DEFAULT_PANELS) this.addPanel(pid, false);
    this.el.add.addEventListener("click", () => this.addPanel(null, true));
    this.el.belief.addEventListener("toggle", () => this.el.belief.open && this.renderBelief(true));
    onWidth(this.el.panels, () => this.layoutAll());
    this.loadAll();
  }

  settingsFromManifest() {
    const ancs = Object.keys(this.m.anc_models), noises = Object.keys(this.m.noise_levels);
    return { anc: ancs.includes("hansson_2010") ? "hansson_2010" : ancs[0], noise: noises.includes("medium") ? "medium" : noises[0] };
  }

  scenarioKey() { return `${this.anc}|${this.noise}`; }

  // -------------------------------------------------------------------------------- patient chips
  buildChips() {
    const c = this.el.chips;
    c.innerHTML = "";
    for (const p of this.m.patients) {
      const b = h("button", { type: "button", class: "chip", role: "radio", "data-id": p.id }, [
        h("span", { class: "cid" }, [h("i", { class: "ctox" }), p.id]),
        h("span", { class: "ctum" }),
      ]);
      b.addEventListener("click", () => this.setPatient(p.id));
      b.addEventListener("keydown", (e) => {
        const ids = this.m.patients.map((q) => q.id);
        const i = ids.indexOf(p.id);
        let k = null;
        if (e.key === "ArrowRight" || e.key === "ArrowDown") k = ids[(i + 1) % ids.length];
        if (e.key === "ArrowLeft" || e.key === "ArrowUp") k = ids[(i - 1 + ids.length) % ids.length];
        if (k) { e.preventDefault(); this.setPatient(k); c.querySelector(`[data-id="${k}"]`).focus(); }
      });
      c.appendChild(b);
    }
    this.updateChips();
  }

  updateChips() {
    for (const b of this.el.chips.children) {
      const p = this.m.patients.find((q) => q.id === b.dataset.id);
      const sc = p.scenarios[this.scenarioKey()];
      const sens = sc && sc.toxicity === "sensitive";
      b.querySelector(".ctox").className = `ctox ${sens ? "sens" : "tol"}`;
      b.querySelector(".ctum").textContent = `${RESPONSE[p.tumour_response]} tumor response`;
      b.setAttribute("aria-checked", String(p.id === this.patient));
      b.tabIndex = p.id === this.patient ? 0 : -1;
      b.setAttribute("aria-label", `${p.id}: ${sens ? "susceptible to neutropenia" : "tolerates treatment better"}, ${RESPONSE[p.tumour_response].toLowerCase()} tumor response`);
    }
    const p = this.m.patients.find((q) => q.id === this.patient);
    const sc = p.scenarios[this.scenarioKey()];
    const sens = sc.toxicity === "sensitive";
    const resp = { high: "strongly", intermediate: "moderately", low: "weakly" }[p.tumour_response];
    const chg = Math.round(sc.ref_pct_change_d189);
    const tum = chg < 0 ? `the tumor shrank by ${-chg}%` : chg > 0 ? `the tumor grew by ${chg}%` : "the tumor size did not change";
    this.el.desc.innerHTML = `<strong>${esc(p.id)}.</strong> ` + (sens
      ? `This virtual patient is particularly susceptible to neutropenia. Under the fixed reference schedule (100 mg/m² at every visit), they experienced ${trim(sc.ref_dsn_days)} severe-neutropenia days, above the 10-day research budget.`
      : `This virtual patient tolerates treatment better. Under the fixed reference schedule (100 mg/m² at every visit), they had ${trim(sc.ref_dsn_days)} severe-neutropenia days, within the 10-day research budget.`)
      + ` Their tumor responds ${resp} to the drug: on that schedule ${tum} by day 189.`;
  }

  setPatient(id) {
    if (id === this.patient) return;
    this.patient = id;
    this.pause();
    this.setDay(0);
    this.updateChips();
    this.loadAll();
  }

  // -------------------------------------------------------------------------------- settings
  buildSettings() {
    const seg = (el, items, cur, onPick, isDisabled) => {
      el.innerHTML = "";
      for (const [val, label] of items) {
        const b = h("button", { type: "button", role: "radio", "aria-checked": String(val === cur), "data-v": val, text: label });
        if (isDisabled && isDisabled(val)) b.disabled = true;
        b.addEventListener("click", () => onPick(val));
        el.appendChild(b);
      }
      el.setAttribute("role", "radiogroup");
    };
    const anyShard = (anc, noise) => Object.values(this.m.policies).some((p) => p.shards[`${anc}|${noise}`]);
    const draw = () => {
      seg(document.getElementById("set-anc"), Object.entries(this.m.anc_models), this.anc, (v) => this.setSetting("anc", v),
        (v) => !anyShard(v, this.noise));
      const nl = { clean: "Exact measurements", medium: "Noisy measurements" };
      seg(document.getElementById("set-noise"), Object.keys(this.m.noise_levels).map((k) => [k, nl[k] || k]), this.noise,
        (v) => this.setSetting("noise", v), (v) => !anyShard(this.anc, v));
      seg(document.getElementById("set-seed"), this.m.seeds.map((s) => [s, `Seed ${s}`]), this.seed, (v) => this.setSetting("seed", v));
      document.getElementById("noise-help").textContent = this.noise === "clean"
        ? "Exact values on the usual schedule: a blood count at each clinic visit and on days 7 and 14 of a course, and periodic scans. The strategies never see the continuous curve."
        : "The primary research setting: lab values and scans carry measurement noise, and some interim blood counts and scans are missing.";
      document.getElementById("settings-hint").textContent =
        `${this.m.anc_models[this.anc]} · ${nl[this.noise] || this.noise} · seed ${this.seed}`;
    };
    this.drawSettings = draw;
    draw();
  }

  setSetting(k, v) {
    if (this[k] === v) return;
    this[k] = v;
    this.pause();
    this.setDay(0);
    this.drawSettings();
    this.updateChips();
    this.refreshSelects();
    this.onStatus("Settings changed. Playback restarted at day 0.");
    this.loadAll();
  }

  // -------------------------------------------------------------------------------- panels
  policyOptions(sel, current) {
    sel.innerHTML = "";
    const cats = this.m.categories;
    for (const [cat, label] of Object.entries(cats)) {
      const og = h("optgroup", { label });
      for (const [pid, p] of Object.entries(this.m.policies)) {
        if (p.category !== cat) continue;
        const ok = this.store.available(pid, this.anc, this.noise, this.seed);
        const o = h("option", { value: pid, text: ok ? p.label : `${p.label} (not available here)` });
        if (!ok) o.disabled = true;
        if (pid === current) o.selected = true;
        og.appendChild(o);
      }
      if (og.children.length) sel.appendChild(og);
    }
    if (current && !this.m.policies[current]) {
      sel.prepend(h("option", { value: current, text: `${current} (unavailable)`, selected: true, disabled: true }));
    }
  }

  refreshSelects() { for (const p of this.panels) this.policyOptions(p.select, p.pid); }

  addPanel(pid, load) {
    if (this.panels.length >= MAX_PANELS) return;
    if (!pid) {
      const shown = new Set(this.panels.map((p) => p.pid));
      pid = Object.keys(this.m.policies).find((k) => !shown.has(k) && this.store.available(k, this.anc, this.noise, this.seed));
      if (!pid) return;
    }
    const panel = { pid, ep: null, state: "loading", id: `pn${Math.random().toString(36).slice(2, 8)}` };
    const select = h("select", { "aria-label": "Strategy" });
    const remove = h("button", { type: "button", class: "panel-remove", "aria-label": "Remove this strategy", html: "&times;" });
    const sub = h("div", { class: "panel-sub" });
    const body = h("div", { class: "panel-body" });
    const el = h("article", { class: "panel" }, [
      h("div", { class: "panel-head" }, [h("div", { class: "sel-wrap" }, [select]), remove, sub]), body]);
    Object.assign(panel, { el, select, remove, sub, body });
    select.addEventListener("change", () => { panel.pid = select.value; this.loadPanel(panel, ++this.version); this.updateHeads(); });
    remove.addEventListener("click", () => this.removePanel(panel));
    this.panels.push(panel);
    this.el.panels.appendChild(el);
    this.policyOptions(select, pid);
    this.updateHeads();
    if (load) this.loadPanel(panel, ++this.version);
  }

  removePanel(panel) {
    if (this.panels.length <= 1) return;
    this.panels = this.panels.filter((p) => p !== panel);
    panel.el.remove();
    this.updateHeads();
    this.layoutAll();
  }

  updateHeads() {
    for (const p of this.panels) {
      const meta = this.m.policies[p.pid];
      p.el.className = `panel p-${p.pid} cat-${meta ? meta.category : "none"}`;
      p.remove.hidden = this.panels.length <= 1;
      p.sub.innerHTML = "";
      if (!meta) { p.sub.append(h("span", { text: "Not in this data release." })); continue; }
      p.sub.append(h("span", { class: p.pid === "blx" ? "badge-ours" : "tag", text: meta.tagline }));
      p.sub.append(h("span", { class: "seedline", text: meta.seeded ? `Training seed ${this.seed}` : "Deterministic, no training seed" }));
    }
    this.el.add.disabled = this.panels.length >= MAX_PANELS;
  }

  async loadAll() {
    const v = ++this.version;
    this.updateHeads();
    await Promise.all(this.panels.map((p) => this.loadPanel(p, v, false)));
    if (v !== this.version) return;
    this.layoutAll();
    if (this.el.belief.open) this.renderBelief(true);
  }

  async loadPanel(panel, v, relayout = true) {
    const pid = panel.pid;
    panel.ep = null;
    if (!this.m.policies[pid]) {
      panel.state = "unavailable";
      panel.message = pid === "blx" ? "Bayesian LexTD3 patient trajectories are unavailable in this data release." : "This strategy is not in this data release.";
    } else if (!this.store.available(pid, this.anc, this.noise, this.seed)) {
      panel.state = "unavailable";
      panel.message = "No cached simulation exists for this strategy under the selected settings.";
    } else {
      panel.state = "loading";
      this.renderPanelBody(panel);
      try {
        const ep = await this.store.episode(pid, this.patient, this.anc, this.noise, this.seed);
        if (panel.pid !== pid) return;
        panel.ep = ep;
        panel.state = "ready";
      } catch (err) {
        console.error("[OncoRL] could not load", pid, err);
        panel.state = "error";
        panel.message = err instanceof IntegrityError
          ? "This strategy is not shown because its data failed an integrity check."
          : (pid === "blx" ? "Bayesian LexTD3 patient trajectories could not be loaded." : "The data for this strategy could not be loaded.") + " Please try reloading the page.";
      }
    }
    if (relayout && v === this.version) this.layoutAll();
    else if (relayout) this.layoutAll();
  }

  /** Shared ANC range over every displayed episode (all panels use one y-axis). */
  ancDomain() {
    let lo = Infinity, hi = 0;
    for (const p of this.panels) {
      if (p.state !== "ready") continue;
      for (const x of p.ep.anc_true) { if (x < lo) lo = x; if (x > hi) hi = x; }
      for (const l of p.ep.labs) if (l[1] !== null) { if (l[1] < lo) lo = l[1]; if (l[1] > hi) hi = l[1]; }
    }
    if (!Number.isFinite(lo)) return [0.05, 10];
    const los = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001];
    const his = [5, 10, 20, 30, 50, 100];
    return [los.find((c) => c <= lo * 0.92) || 0.001, his.find((c) => c >= hi * 1.08) || 100];
  }

  layoutAll() {
    this.domain = this.ancDomain();
    for (const p of this.panels) this.renderPanelBody(p);
    this.renderDay(true);
  }

  renderPanelBody(p) {
    const b = p.body;
    b.innerHTML = "";
    p.parts = null;
    if (p.state === "loading") { b.append(h("div", { class: "panel-unavail", text: "Loading…" })); return; }
    if (p.state !== "ready") { b.append(h("div", { class: `panel-unavail ${p.state === "error" ? "error" : ""}`, text: p.message })); return; }
    const W = Math.max(260, Math.round(b.getBoundingClientRect().width || p.el.getBoundingClientRect().width - 28 || 320));
    const parts = {};
    // tumour
    const tsv = svg("svg", { viewBox: "-56 -56 112 112", class: "tumour-svg", role: "img" });
    const outline = blobPath(this.patient, TUMOUR_R);
    svg("path", { d: outline, fill: "none", stroke: "#8C9196", "stroke-width": 1.4, "stroke-dasharray": "4 3", "vector-effect": "non-scaling-stroke" }, tsv);
    parts.tg = svg("g", {}, tsv);
    svg("path", { d: outline, fill: "var(--tumour-fill)", stroke: "var(--tumour-line)", "stroke-width": 1.6, "vector-effect": "non-scaling-stroke", "fill-opacity": 0.92 }, parts.tg);
    parts.tsv = tsv;
    const big = h("div", { class: "big" }), chg = h("div", { class: "chg" });
    parts.big = big; parts.chg = chg;
    b.append(h("div", { class: "tumour-row" }, [tsv, h("div", { class: "tumour-read" }, [big, chg,
      h("div", { class: "cap", text: "Relative lesion size (sum of diameters)" })])]));
    // ANC chart
    b.append(h("div", { class: "chart-title" }, [h("span", { html: "Neutrophils (×10<sup>9</sup>/L)" }), h("span", { text: "log scale" })]));
    parts.anc = this.buildAnc(p, W);
    b.append(parts.anc.svg);
    b.append(h("div", { class: "chart-title" }, [h("span", { text: "Dose (mg/m²)" })]));
    parts.dose = this.buildDose(p, W);
    b.append(parts.dose.svg);
    parts.decision = h("p", { class: "decision" });
    b.append(parts.decision);
    const segs = [];
    const meter = h("div", { class: "meter", "aria-hidden": "true" }, Array.from({ length: BUDGET }, () => { const bb = h("b"); segs.push(bb); return h("i", {}, [bb]); }));
    parts.segs = segs;
    parts.meterVal = h("span", { class: "meter-val" });
    b.append(h("div", { class: "meter-row" }, [h("span", { class: "meter-label", text: "Severe-neutropenia days (research budget: 10)" }), meter, parts.meterVal]));
    const stat = (label) => { const v = h("b"); return [h("div", {}, [h("span", { text: label }), v]), v]; };
    const [s1, v1] = stat("Doses given"), [s2, v2] = stat("Holds or delays"), [s3, v3] = stat("Total dose, mg/m²");
    parts.vDoses = v1; parts.vHolds = v2; parts.vCum = v3;
    b.append(h("div", { class: "stats" }, [s1, s2, s3]));
    p.parts = parts;
    p.lastJ = -1;
  }

  buildAnc(p, W) {
    const ep = p.ep, H = W < 360 ? 150 : 172, ml = 34, mr = 6, mt = 6, mb = 18;
    const x = linear(0, END, ml, W - mr);
    const [d0, d1] = this.domain;
    const y = logScale(d0, d1, H - mb, mt);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": `Simulated neutrophil count over 189 days, log scale from ${d0} to ${d1}, with the severe threshold 0.5 and the hold threshold 1.5.` });
    svg("rect", { x: ml, y: y(0.5), width: W - ml - mr, height: H - mb - y(0.5), fill: "var(--red-light)" }, s);
    const ax = svg("g", { class: "axis" }, s);
    for (const t of [0.001, 0.01, 0.1, 0.5, 1.5, 10, 100].filter((t) => t >= d0 && t <= d1)) {
      if (t !== 0.5 && t !== 1.5) svg("line", { x1: ml, x2: W - mr, y1: y(t), y2: y(t), class: "gridline" }, ax);
      const tx = svg("text", { x: ml - 5, y: y(t) + 4, "text-anchor": "end" }, ax);
      tx.textContent = String(t);
    }
    for (let d = 0; d <= END; d += 21) svg("line", { x1: x(d), x2: x(d), y1: H - mb, y2: H - mb + 3, stroke: "#C4C7CB" }, ax);
    for (const d of [0, 63, 126, 189]) {
      const tx = svg("text", { x: x(d), y: H - 3, "text-anchor": d === 0 ? "start" : d === 189 ? "end" : "middle" }, ax);
      tx.textContent = d === 0 ? "Day 0" : String(d);
    }
    const sevLab = svg("text", { x: W - mr - 4, y: H - mb - 5, "text-anchor": "end", fill: "var(--red-dark)", "font-size": 10.5, "font-weight": 700 }, s);
    sevLab.textContent = "Severe, below 0.5";
    svg("line", { x1: ml, x2: W - mr, y1: y(1.5), y2: y(1.5), stroke: "#5F5F66", "stroke-width": 1.2, "stroke-dasharray": "5 4" }, s);
    const clipId = `${p.id}-clip`;
    const cp = svg("clipPath", { id: clipId }, svg("defs", {}, s));
    const clipRect = svg("rect", { x: 0, y: 0, width: ml, height: H }, cp);
    const g = svg("g", { "clip-path": `url(#${clipId})` }, s);
    let d = "";
    for (let i = 0; i < ep.anc_true.length; i++) d += `${i ? "L" : "M"}${x(i * STEP).toFixed(1)},${y(ep.anc_true[i]).toFixed(1)}`;
    svg("path", { d, fill: "none", stroke: "var(--ink)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
    const labs = [];
    for (const [day, val] of ep.labs) {
      if (val === null) continue;
      labs.push([day, svg("circle", { cx: x(day), cy: y(val), r: 3.4, fill: "#fff", stroke: "var(--ink)", "stroke-width": 1.5, visibility: "hidden" }, s)]);
    }
    const cur = svg("line", { x1: ml, x2: ml, y1: mt, y2: H - mb, stroke: "var(--text)", "stroke-width": 1 }, s);
    const dot = svg("circle", { r: 4.2, fill: "var(--ink)", stroke: "#fff", "stroke-width": 2 }, s);
    const hit = svg("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      const dd = Math.max(0, Math.min(END, Math.round(x.inv(px) / STEP) * STEP));
      let html;
      if (dd > this.j * STEP + 1e-9) html = `<b>Day ${trim(dd)}</b><br><span class="tt-muted">Not reached yet in the replay.</span>`;
      else {
        const lab = ep.labs.find((l) => Math.abs(l[0] - dd) <= 0.5);
        html = `<b>Day ${trim(dd)}</b><br>True ANC ${fmtAnc(ep.anc_true[Math.round(dd / STEP)])} ×10⁹/L` +
          (lab ? `<br>Measured on day ${lab[0]}: ${lab[1] === null ? "missing" : fmtAnc(lab[1])}` : "");
      }
      showTip(html, e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", hideTip);
    return { svg: s, x, y, clipRect, labs, cur, dot, ml };
  }

  buildDose(p, W) {
    const ep = p.ep, H = 62, ml = 34, mr = 6, mt = 6, mb = 6;
    const x = linear(0, END, ml, W - mr);
    const y = linear(0, 100, H - mb, mt);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Doses administered at each clinic visit, 0 to 100 mg/m²." });
    const ax = svg("g", { class: "axis" }, s);
    for (const t of [0, 50, 100]) {
      svg("line", { x1: ml, x2: W - mr, y1: y(t), y2: y(t), class: "gridline" }, ax);
      const tx = svg("text", { x: ml - 5, y: y(t) + 4, "text-anchor": "end" }, ax);
      tx.textContent = String(t);
    }
    const bw = Math.max(4, Math.min(10, (x(21) - x(0)) * 0.3));
    const marks = [];
    for (const v of ep.visits) {
      const cx = x(v.day);
      let g;
      if (v.status === "given") {
        const top = y(v.dose), r = Math.min(2, (H - mb - top) / 2);
        g = svg("path", { d: `M${cx - bw / 2},${H - mb}V${top + r}Q${cx - bw / 2},${top} ${cx - bw / 2 + r},${top}H${cx + bw / 2 - r}Q${cx + bw / 2},${top} ${cx + bw / 2},${top + r}V${H - mb}Z`, fill: "#5F5F66" }, s);
      } else if (v.status === "mandatory_hold") {
        g = svg("g", { stroke: "var(--red)", "stroke-width": 2.4, "stroke-linecap": "round" }, s);
        svg("line", { x1: cx - 4.5, y1: y(16) - 4.5, x2: cx + 4.5, y2: y(16) + 4.5 }, g);
        svg("line", { x1: cx - 4.5, y1: y(16) + 4.5, x2: cx + 4.5, y2: y(16) - 4.5 }, g);
      } else {
        const cy = y(16);
        g = svg("path", { d: `M${cx},${cy - 6}L${cx + 5},${cy}L${cx},${cy + 6}L${cx - 5},${cy}Z`, fill: "#fff", stroke: "var(--text)", "stroke-width": 1.6 }, s);
      }
      g.setAttribute("visibility", "hidden");
      g.classList.add("pt");
      bindTip(g, () => {
        const st = v.status === "given" ? `${trim(v.dose, 1)} mg/m² administered` : v.status === "mandatory_hold"
          ? `Hold required: measured ANC ${fmtAnc(v.anc_measured)} below 1.5` : `Hold requested: ${trim(v.request, 1)} mg/m² is below the 5 mg/m² minimum`;
        return `<b>Day ${trim(v.day, 2)}</b><br>${st}`;
      });
      marks.push([v.day, g]);
    }
    const cur = svg("line", { x1: ml, x2: ml, y1: mt - 4, y2: H - mb, stroke: "var(--text)", "stroke-width": 1 }, s);
    return { svg: s, x, marks, cur };
  }

  // -------------------------------------------------------------------------------- playback
  bindPlayer() {
    this.el.play.addEventListener("click", () => (this.playing ? this.pause() : this.play()));
    document.getElementById("btn-restart").addEventListener("click", () => { this.pause(); this.setDay(0); });
    document.getElementById("btn-end").addEventListener("click", () => { this.pause(); this.setDay(END); });
    for (const b of document.querySelectorAll(".speed button")) {
      b.addEventListener("click", () => {
        this.speed = Number(b.dataset.speed);
        for (const o of document.querySelectorAll(".speed button")) o.setAttribute("aria-checked", String(o === b));
      });
    }
    const sc = this.el.scrub;
    sc.max = String(END);
    sc.step = "1";
    sc.addEventListener("pointerdown", () => this.pause());
    sc.addEventListener("input", () => { this.pause(); this.setDay(Number(sc.value)); });
    document.addEventListener("keydown", (e) => {
      if (e.key !== " " || e.repeat) return;
      const t = e.target;
      if (t.closest && t.closest("input, select, textarea, button, summary, a, [role=radio], [contenteditable]")) return;
      if (document.getElementById("view-explorer").hidden) return;
      e.preventDefault();
      this.playing ? this.pause() : this.play();
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.pause(); });
  }

  play() {
    if (this.playing) return;
    if (this.j >= LAST) this.setDay(0);
    this.playing = true;
    this.lastTs = null;
    this.acc = 0;
    this.el.play.classList.add("playing");
    this.el.play.setAttribute("aria-label", "Pause");
    this.el.play.querySelector(".btn-play-label").textContent = "Pause";
    if (this.raf !== null) cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame((ts) => this.tick(ts));
  }

  pause() {
    this.playing = false;
    if (this.raf !== null) cancelAnimationFrame(this.raf);
    this.raf = null;
    this.el.play.classList.remove("playing");
    this.el.play.setAttribute("aria-label", this.j >= LAST ? "Replay" : this.j > 0 ? "Resume" : "Play");
    this.el.play.querySelector(".btn-play-label").textContent = this.j >= LAST ? "Replay" : this.j > 0 ? "Resume" : "Play";
  }

  tick(ts) {
    this.raf = null;
    if (!this.playing) return;
    const dt = this.lastTs === null ? 0 : Math.min(0.1, (ts - this.lastTs) / 1000);
    this.lastTs = ts;
    if (REDUCED.matches) { // reduced motion: discrete weekly steps instead of continuous motion
      this.acc += dt;
      if (this.acc >= 0.7 / this.speed) { this.acc = 0; this.setDay(Math.min(END, Math.floor(this.day / 7) * 7 + 7)); }
    } else {
      this.setDay(Math.min(END, this.day + dt * DAYS_PER_SEC * this.speed));
    }
    if (this.day >= END) { this.pause(); return; }
    this.raf = requestAnimationFrame((t) => this.tick(t));
  }

  setDay(day) {
    this.day = Math.max(0, Math.min(END, day));
    const j = Math.min(LAST, Math.floor(this.day / STEP + 1e-9));
    const changed = j !== this.j;
    this.j = j;
    if (changed || day === 0) this.renderDay();
    if (!this.playing) this.pause(); // refresh the button label
  }

  renderDay(force = false) {
    const j = this.j, t = j * STEP;
    const dInt = Math.floor(this.day + 1e-9);
    this.el.dayNum.textContent = String(j >= LAST ? END : dInt);
    this.el.scrub.value = String(j >= LAST ? END : dInt);
    this.el.scrub.setAttribute("aria-valuetext", `Day ${j >= LAST ? END : dInt} of ${END}`);
    for (const p of this.panels) {
      if (!p.parts) continue;
      const P = p.parts, m = metrics(p.ep, j);
      p.m = m;
      const a = P.anc, xx = a.x(t);
      a.clipRect.setAttribute("width", Math.max(0, xx + 1));
      a.cur.setAttribute("x1", xx); a.cur.setAttribute("x2", xx);
      a.dot.setAttribute("cx", xx); a.dot.setAttribute("cy", a.y(p.ep.anc_true[j]));
      for (const [d, c] of a.labs) c.setAttribute("visibility", d <= t + 1e-9 ? "visible" : "hidden");
      const dx = P.dose.x(t);
      P.dose.cur.setAttribute("x1", dx); P.dose.cur.setAttribute("x2", dx);
      for (const [d, g] of P.dose.marks) g.setAttribute("visibility", d <= t + 1e-9 ? "visible" : "hidden");
      const sc = Math.min(TUMOUR_MAX, m.rel);
      P.tg.setAttribute("transform", `scale(${sc.toFixed(4)})`);
      const st = sizeText(m.rel);
      P.big.innerHTML = `${st.of} <small>of starting size</small>`;
      P.chg.textContent = st.chg + (m.rel > TUMOUR_MAX ? " (outline capped at 160%)" : "") + (m.final ? ", day 189" : "");
      P.tsv.setAttribute("aria-label", `Tumor at ${st.of} of its starting size`);
      if (force || !p.lastVisit || p.lastVisit !== m.visit) { P.decision.innerHTML = decisionHTML(m, p.ep, p.pid); p.lastVisit = m.visit; }
      for (let i = 0; i < BUDGET; i++) P.segs[i].style.width = `${Math.max(0, Math.min(1, m.sev - i)) * 100}%`;
      P.meterVal.innerHTML = m.sev > BUDGET ? `<span class="over">${trim(m.sev)} days, over budget</span>` : `${trim(m.sev)} / 10 days`;
      P.vDoses.textContent = String(m.nDoses);
      P.vHolds.textContent = String(m.forced + m.requested);
      P.vCum.textContent = String(Math.round(m.cum));
    }
    this.renderTable();
    if (this.el.belief.open) this.renderBelief(force);
  }

  renderTable() {
    const tb = this.el.table;
    if (!this.tableBuilt) {
      tb.innerHTML = `<thead><tr><th scope="col">Strategy</th><th scope="col">Relative tumor size</th><th scope="col">Severe-neutropenia days</th><th scope="col">Longest severe period (days)</th><th scope="col">Doses given</th><th scope="col">Holds</th><th scope="col">Cumulative dose (mg/m²)</th></tr></thead><tbody></tbody>`;
      this.tableBuilt = true;
    }
    const body = tb.tBodies[0];
    const rows = [];
    for (const p of this.panels) {
      const meta = this.m.policies[p.pid];
      const name = meta ? meta.label : p.pid;
      const sw = p.pid === "blx" ? "var(--red)" : meta && meta.category === "ours" ? "var(--lx)" : "var(--gray)";
      const sub = meta ? (meta.seeded ? `seed ${this.seed}` : "deterministic") : "";
      if (!p.m || p.state !== "ready") {
        rows.push(`<tr><td><span class="swatch" style="background:${sw}"></span>${esc(name)}<span class="sub">${esc(p.message || "loading")}</span></td><td colspan="6"></td></tr>`);
        continue;
      }
      const m = p.m, st = sizeText(m.rel);
      const holds = m.forced + m.requested;
      const hb = holds ? ` <span class="sub">${m.forced} required, ${m.requested} requested</span>` : "";
      rows.push(`<tr class="${m.final ? "final" : ""}"><td><span class="swatch" style="background:${sw}"></span>${esc(name)}<span class="sub">${sub}</span></td>` +
        `<td>${st.of}</td><td>${trim(m.sev)}${m.sev > BUDGET ? ' <span class="warn">over budget</span>' : ""}</td><td>${trim(m.longest)}</td>` +
        `<td>${m.nDoses}</td><td>${holds}${hb}</td><td>${Math.round(m.cum)}</td></tr>`);
    }
    const caption = this.j >= LAST ? "Final outcomes on day 189" : `Status on day ${Math.floor(this.day)}`;
    body.innerHTML = rows.join("");
    tb.setAttribute("aria-label", `Where each strategy stands. ${caption}.`);
  }

  buildLegend() {
    const L = this.el.legend;
    const item = (svgInner, label) => h("span", {}, [h("span", { html: `<svg viewBox="0 0 26 16" aria-hidden="true">${svgInner}</svg>` }), label]);
    L.append(
      item('<path d="M1 11 Q7 2 13 8 T25 6" fill="none" stroke="#2B2B30" stroke-width="2"/>', "Simulated true neutrophil count (hidden from strategies)"),
      item('<circle cx="13" cy="8" r="3.6" fill="#fff" stroke="#2B2B30" stroke-width="1.5"/>', "Measured blood count"),
      item('<rect x="1" y="4" width="24" height="10" fill="#FBE7EA"/>', "Severe neutropenia: true count below 0.5"),
      item('<line x1="1" y1="8" x2="25" y2="8" stroke="#5F5F66" stroke-width="1.4" stroke-dasharray="5 4"/>', "Hold threshold: measured count below 1.5 at a visit"),
      item('<rect x="9" y="2" width="8" height="13" rx="2" fill="#5F5F66"/>', "Dose administered"),
      item('<g stroke="#C8102E" stroke-width="2.4" stroke-linecap="round"><line x1="8.5" y1="3.5" x2="17.5" y2="12.5"/><line x1="8.5" y1="12.5" x2="17.5" y2="3.5"/></g>', "Hold required by protocol"),
      item('<path d="M13 2 L18 8 L13 14 L8 8 Z" fill="#fff" stroke="#1D1D1F" stroke-width="1.6"/>', "Hold requested by the strategy"),
      item('<ellipse cx="13" cy="8" rx="8" ry="6.5" fill="none" stroke="#8C9196" stroke-width="1.4" stroke-dasharray="3 2"/>', "Tumor outline: dashed is the starting size; the outline scales with the sum of lesion diameters, not with volume"),
    );
  }

  // -------------------------------------------------------------------------------- Bayesian insight
  async renderBelief(force = false) {
    const body = this.el.beliefBody;
    const key = `${this.patient}|${this.anc}|${this.noise}|${this.seed}`;
    if (!this.m.policies.blx || !this.store.available("blx", this.anc, this.noise, this.seed)) {
      body.innerHTML = `<p class="note">Bayesian LexTD3 belief data are unavailable for these settings.</p>`;
      return;
    }
    if (this.beliefKey !== key) {
      this.beliefKey = key;
      this.beliefEp = null;
      body.innerHTML = `<p class="note">Loading…</p>`;
      try { this.beliefEp = await this.store.episode("blx", this.patient, this.anc, this.noise, this.seed); }
      catch (e) { console.error(e); body.innerHTML = `<p class="note">The belief data could not be loaded.</p>`; return; }
      if (this.beliefKey !== key) return;
      force = true;
    }
    const ep = this.beliefEp;
    if (!ep) return;
    const t = this.j * STEP;
    const k = ep.visits.reduce((acc, v, i) => (v.day <= t + 1e-9 ? i : acc), 0);
    if (!force && this.beliefVisit === k) return;
    this.beliefVisit = k;
    const v = ep.visits[k];
    const b = v.belief;
    if (!b) { body.innerHTML = `<p class="note">No belief record for this visit.</p>`; return; }
    const labs = ep.labs.filter((l) => l[0] <= v.day + 1e-9 && l[1] !== null).length;
    const scans = ep.scans.filter((s) => s[0] <= v.day + 1e-9 && s[2] !== null).length;
    const decided = v.status === "given" ? `It then gave ${Math.round(v.dose)} mg/m².` : v.status === "mandatory_hold"
      ? "The dose was then withheld by the protocol (measured count below 1.5)." : `It then requested ${trim(v.request, 1)} mg/m², which counts as a hold.`;
    // last fully observed course: its prediction can be compared with what happened
    let check = "";
    for (let i = k - 1; i >= 0; i--) {
      const u = ep.visits[i];
      if (u.pred_exec) {
        const end = ep.visits[i + 1] ? ep.visits[i + 1].day : END;
        if (end <= t + 1e-9) {
          check = `<p class="belief-check"><strong>How did an earlier prediction turn out?</strong> Before the dose on day ${trim(u.day)} (${Math.round(u.dose)} mg/m²), OncoRL predicted the lowest neutrophil count of that course would be about <strong>${fmtAnc(u.pred_exec.nadir)}</strong> and ${trim(u.pred_exec.severe_days, 1)} severe days. In the simulation, the lowest count was <strong>${fmtAnc(u.pred_exec.course_nadir_true)}</strong>, with ${trim(u.severe_days_next, 2)} severe days.</p>`;
        }
        break;
      }
    }
    body.innerHTML = "";
    const grid = h("div", { class: "belief-grid" });
    grid.append(h("div", { class: "belief-head" }, [
      h("p", { html: `<strong>Visit on day ${trim(v.day)}.</strong> Using ${labs} blood count${labs === 1 ? "" : "s"}, ${scans} scan${scans === 1 ? "" : "s"} and the doses given so far. ${decided}` }),
      h("p", { class: "note", text: "OncoRL updates its estimates of patient sensitivity as more treatment observations become available. Each estimate uses only measurements available at that visit." }),
    ]));
    const c1 = h("div", { class: "belief-card" }, [h("h3", { text: "Predicted severe days in the next course" })]);
    c1.append(this.beliefBars(b, v));
    c1.append(h("p", { text: "Posterior means at four reference doses. These are prediction points, not the only doses the policy can choose." }));
    const c2 = h("div", { class: "belief-card" }, [h("h3", { text: "Predicted lowest neutrophil count" })]);
    c2.append(this.beliefNadir(b));
    c2.append(h("p", { text: "Range shown at 100 mg/m² only (±1 posterior sd of the log count), the one dose where the model reports its uncertainty." }));
    const hist = ep.visits.slice(0, k + 1).map((u) => u.belief ? u.belief.sd_ln_nadir_100 : null);
    const c3 = h("div", { class: "belief-card bstat" }, [
      h("div", {}, [h("b", { text: `${trim(b.budget_left, 1)} of 10 days` }), h("span", { text: "Estimated research toxicity budget remaining (posterior mean)" })]),
      h("div", {}, [h("b", { text: `${Math.round(100 * b.p_tolerant)}%` }), h("span", { text: "Estimated chance this patient would stay within the budget at 100 mg/m² every visit" })]),
      h("div", {}, [h("b", { text: hist.length > 1 ? `${fixed2(hist[0])} → ${fixed2(hist[k])}` : fixed2(hist[0]) }), h("span", { text: "Uncertainty about sensitivity (sd of log nadir at 100 mg/m²), first visit to now" })]),
    ]);
    grid.append(c1, c2, c3);
    if (check) grid.insertAdjacentHTML("beforeend", check);
    body.append(grid);
  }

  beliefBars(b, v) {
    const W = 300, H = 156, ml = 30, mr = 8, mt = 10, mb = 40;
    const x = linear(0, 106, ml, W - mr);
    const ymax = Math.max(7, Math.ceil(Math.max(...b.severe_ref) + 0.5));
    const y = linear(0, ymax, H - mb, mt);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": `Predicted severe days in the next course: ${b.ref_doses.map((d, i) => `${d} mg/m² ${trim(b.severe_ref[i], 1)} days`).join(", ")}.` });
    const ax = svg("g", { class: "axis" }, s);
    for (const tt of [0, Math.round(ymax / 2), ymax]) {
      svg("line", { x1: ml, x2: W - mr, y1: y(tt), y2: y(tt), class: "gridline" }, ax);
      svg("text", { x: ml - 5, y: y(tt) + 4, "text-anchor": "end" }, ax).textContent = String(tt);
    }
    b.ref_doses.forEach((d, i) => {
      const val = b.severe_ref[i], top = y(val), bw = 18;
      svg("rect", { x: x(d) - bw / 2, y: Math.min(top, H - mb - 1), width: bw, height: Math.max(1, H - mb - top), rx: 2, fill: "#8C9196" }, s);
      svg("text", { x: x(d), y: Math.min(top, H - mb - 1) - 4, "text-anchor": "middle", "font-size": 11.5, fill: "var(--text)" }, s).textContent = trim(val, 1);
      svg("text", { x: x(d), y: H - mb + 15, "text-anchor": "middle", "font-size": 11.5, fill: "var(--text2)" }, s).textContent = `${d}`;
    });
    if (v.status === "given") {
      const cx = x(v.dose);
      svg("line", { x1: cx, x2: cx, y1: mt, y2: H - mb, stroke: "var(--red)", "stroke-width": 2 }, s);
      const tx = svg("text", { x: Math.min(W - mr - 2, Math.max(ml + 2, cx + 4)), y: mt + 9, "text-anchor": cx > W - 90 ? "end" : "start", "font-size": 11.5, "font-weight": 700, fill: "var(--red-dark)" }, s);
      tx.textContent = `chose ${Math.round(v.dose)}`;
    }
    svg("text", { x: ml + (W - ml - mr) / 2, y: H - 4, "text-anchor": "middle", "font-size": 11, fill: "var(--text2)" }, s).textContent = "Reference dose, mg/m²";
    return s;
  }

  beliefNadir(b) {
    const W = 300, H = 156, ml = 34, mr = 8, mt = 10, mb = 40;
    const x = linear(0, 106, ml, W - mr);
    const sd = b.sd_ln_nadir_100, n100 = b.nadir_ref[3];
    const lo = Math.min(...b.nadir_ref, n100 * Math.exp(-sd)), hi = Math.max(...b.nadir_ref, n100 * Math.exp(sd), 2);
    const d0 = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001].find((c) => c <= lo * 0.9) || 0.001;
    const d1 = [2, 5, 10, 20].find((c) => c >= hi * 1.1) || 20;
    const y = logScale(d0, d1, H - mb, mt);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": `Predicted lowest neutrophil count: ${b.ref_doses.map((d, i) => `${d} mg/m² ${fmtAnc(b.nadir_ref[i])}`).join(", ")}.` });
    svg("rect", { x: ml, y: y(0.5), width: W - ml - mr, height: H - mb - y(0.5), fill: "var(--red-light)" }, s);
    const ax = svg("g", { class: "axis" }, s);
    for (const tt of [0.001, 0.01, 0.1, 0.5, 1.5, 10].filter((q) => q >= d0 && q <= d1)) {
      svg("text", { x: ml - 5, y: y(tt) + 4, "text-anchor": "end" }, ax).textContent = String(tt);
      if (tt === 1.5) svg("line", { x1: ml, x2: W - mr, y1: y(tt), y2: y(tt), stroke: "#5F5F66", "stroke-dasharray": "5 4" }, ax);
      else if (tt !== 0.5) svg("line", { x1: ml, x2: W - mr, y1: y(tt), y2: y(tt), class: "gridline" }, ax);
    }
    const cx = x(100);
    svg("line", { x1: cx, x2: cx, y1: y(n100 * Math.exp(sd)), y2: y(n100 * Math.exp(-sd)), stroke: "#5F5F66", "stroke-width": 2 }, s);
    for (const yy of [y(n100 * Math.exp(sd)), y(n100 * Math.exp(-sd))]) svg("line", { x1: cx - 5, x2: cx + 5, y1: yy, y2: yy, stroke: "#5F5F66", "stroke-width": 2 }, s);
    let d = "";
    b.ref_doses.forEach((dd, i) => { d += `${i ? "L" : "M"}${x(dd)},${y(b.nadir_ref[i])}`; });
    svg("path", { d, fill: "none", stroke: "#8C9196", "stroke-width": 1.5 }, s);
    b.ref_doses.forEach((dd, i) => {
      svg("circle", { cx: x(dd), cy: y(b.nadir_ref[i]), r: 4.5, fill: "var(--ink)", stroke: "#fff", "stroke-width": 2 }, s);
      svg("text", { x: x(dd), y: H - mb + 15, "text-anchor": "middle", "font-size": 11.5, fill: "var(--text2)" }, s).textContent = `${dd}`;
    });
    svg("text", { x: ml + (W - ml - mr) / 2, y: H - 4, "text-anchor": "middle", "font-size": 11, fill: "var(--text2)" }, s).textContent = "Reference dose, mg/m²";
    b.ref_doses.forEach(() => {
    });
    return s;
  }
}

function fixed2(x) { return x === null || x === undefined ? "n/a" : x.toFixed(2); }
