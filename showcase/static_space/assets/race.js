/* OncoRL — The Chemotherapy Dosing Race: "Explore One Patient" (static build).
 *
 * A line-by-line port of the Python reference app (showcase/huggingface_space/app.py):
 *   episode(), Episode.state(), axis_ranges(), figure(), card_html(), banner_html(), patient_html(), render().
 * Pure functions only (no DOM), so the same file runs in the browser and under Node, where
 * showcase/dev/static_equivalence.py checks it against the Python app's output.
 *
 * Every number shown comes from the cached simulator export (data/demo_data.json.gz). Nothing is simulated here.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.OCRace = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------------------------------------- Python-compatible text
  /** Python's format(x, f".{nd}f"): exact decimal value, ties rounded half to even (JS toFixed rounds them up). */
  function pyFixed(x, nd) {
    const neg = x < 0 || Object.is(x, -0);
    const ext = Math.abs(x).toFixed(Math.min(100, nd + 30)); // exact digits for the magnitudes used here
    const dot = ext.indexOf(".");
    const ip = dot < 0 ? ext : ext.slice(0, dot);
    const fp = dot < 0 ? "" : ext.slice(dot + 1);
    let n = BigInt(ip + fp.slice(0, nd));
    const rest = fp.slice(nd);
    if (rest.length) {
      const first = rest.charCodeAt(0) - 48;
      const more = /[1-9]/.test(rest.slice(1));
      if (first > 5 || (first === 5 && (more || n % 2n === 1n))) n += 1n;
    }
    let s = n.toString();
    if (nd > 0) {
      s = s.padStart(nd + 1, "0");
      s = s.slice(0, s.length - nd) + "." + s.slice(s.length - nd);
    }
    return (neg ? "-" : "") + s;
  }

  /** Python's format(x, f"+.{nd}f"). */
  function pySigned(x, nd) {
    const s = pyFixed(x, nd);
    return s.startsWith("-") ? s : "+" + s;
  }

  /** Python's round() to an integer (half to even). */
  function pyRound(x) {
    const r = Math.round(x);
    return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }

  /** Python's html.escape(str(s)) (quote=True). */
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#x27;");
  }

  function fmtMg(x) {
    return Math.abs(x - pyRound(x)) < 0.05 ? pyFixed(x, 0) : pyFixed(x, 1);
  }

  /** Signed percent change; one decimal near -100% so a 99.9% shrinkage is never shown as a complete one. */
  function fmtPct(x) {
    return Math.abs(x) >= 99.5 || Math.abs(x) < 1 ? pySigned(x, 1) + "%" : pySigned(x, 0) + "%";
  }

  function minOf(a) {
    let m = Infinity;
    for (const x of a) if (x < m) m = x;
    return m;
  }

  function maxOf(a) {
    let m = -Infinity;
    for (const x of a) if (x > m) m = x;
    return m;
  }

  // ------------------------------------------------------------------------------------------- the race
  function create(data, ui) {
    const C = ui.constants;
    const POLICIES = C.policies;
    const COLORS = C.colors;
    const { coral: CORAL, ink: INK, muted: MUTED, grid: GRID, card: CARD } = C;
    const END_DAY = C.end_day;
    const DT = Number(data.units.grid_days);
    const KIND = C.kind;
    const ANC_LABEL = C.anc_label;
    const PATIENTS = {};
    for (const p of data.patients) PATIENTS[p.id] = p;
    const cache = new Map();
    const rangeCache = new Map();

    function episode(patient, ancModel, noise, policy, seed) {
      const s = policy === "rule" ? "-" : String(seed);
      const key = `${patient}|${ancModel}|${noise}|${policy}|${s}`;
      if (cache.has(key)) return cache.get(key);
      const e = data.episodes[key];
      if (!e) throw new Error(`no cached episode ${key}`);
      const n = e.anc_true.length;
      const sev = new Array(n - 1).fill(false); // interval k = (k dt, (k+1) dt]
      for (const [a, b] of e.severe_intervals) {
        for (let k = pyRound(a / DT); k < pyRound(b / DT); k++) sev[k] = true;
      }
      const cum = [0.0];
      let acc = 0;
      for (const x of sev) {
        acc += x ? 1 : 0;
        cum.push(acc * DT);
      }
      const ep = { key, policy, seed: s, anc: e.anc_true, sld: e.sld_true, cum_dsn: cum, severe: e.severe_intervals,
        labs: e.labs, scans: e.scans, visits: e.visits, outcome: e.outcome, baseline: e.baseline };
      cache.set(key, ep);
      return ep;
    }

    function jIndex(e, day) {
      return Math.max(0, Math.min(e.anc.length - 1, pyRound(day / DT)));
    }

    /** Everything displayed for this strategy at simulation day ``day`` (events with day <= ``day``). */
    function state(e, day) {
      const vis = e.visits.filter((v) => v.day <= day + 1e-9);
      const last = vis.length ? vis[vis.length - 1] : null;
      const nxt = e.visits.find((v) => v.day > day + 1e-9);
      const j = jIndex(e, day);
      let lastLab = null;
      for (let i = e.labs.length - 1; i >= 0; i--) {
        if (e.labs[i][0] <= day + 1e-9) { lastLab = e.labs[i]; break; }
      }
      const count = (st) => vis.reduce((a, v) => a + (v.status === st ? 1 : 0), 0);
      return { day, visit: last, visit_no: vis.length, next_visit: nxt ? nxt.day : null,
        dose_so_far: vis.reduce((a, v) => a + v.dose, 0), doses_so_far: count("given"),
        mandatory_so_far: count("mandatory_hold"), requested_so_far: count("requested_hold"),
        dsn_so_far: e.cum_dsn[j], anc_now: e.anc[j], tumour_pct_now: 100 * e.sld[j] / e.sld[0], last_lab: lastLab };
    }

    function scenario(patient, ancModel, noise, seed) {
      const out = {};
      for (const p of POLICIES) out[p] = episode(patient, ancModel, noise, p, seed);
      return out;
    }

    /** Shared y ranges for the three cards of one scenario (comparable panel heights). */
    function axisRanges(patient, ancModel, noise, seed) {
      const key = `${patient}|${ancModel}|${noise}|${seed}`;
      if (rangeCache.has(key)) return rangeCache.get(key);
      const eps = Object.values(scenario(patient, ancModel, noise, seed));
      const tum = [];
      for (const e of eps) for (const x of e.sld) tum.push(100 * x / e.sld[0]);
      for (const e of eps) for (const s of e.scans) if (s[2] !== null) tum.push(100 * s[2] / e.sld[0]);
      const lab = [];
      for (const e of eps) for (const x of e.labs) if (x[1] !== null) lab.push(x[1]);
      const anc = [];
      for (const e of eps) for (const x of e.anc) anc.push(x);
      for (const x of lab) anc.push(x);
      const lo = Math.min(minOf(anc) * 0.8, 0.08);
      const hi = Math.max(maxOf(anc) * 1.3, 3.0);
      const r = { tumour: [0.0, Math.max(110.0, maxOf(tum) * 1.08)], anc: [Math.log10(lo), Math.log10(hi)],
        anc_lohi: [lo, hi] };
      rangeCache.set(key, r);
      return r;
    }

    const hover = (fmt, extra) => fmt + `<extra>${extra}</extra>`;

    /** Three stacked panels sharing the simulation clock (0-189 days), drawn up to ``day``. */
    function figure(e, day, prevDay, rng) {
      const color = COLORS[e.policy];
      const j = jIndex(e, day);
      const t = [];
      for (let k = 0; k <= j; k++) t.push(k * DT);
      const data = [];
      // --- tumour (row 1: x / y)
      const tum = e.sld.slice(0, j + 1).map((x) => 100 * x / e.sld[0]);
      data.push({ type: "scatter", mode: "lines", x: t, y: tum, line: { color, width: 2.2 }, xaxis: "x", yaxis: "y",
        name: "simulated tumour size", hovertemplate: hover("Day %{x:.1f}<br>Tumour %{y:.1f}% of baseline", "simulated (true)") });
      const sc = e.scans.filter((s) => s[0] <= day + 1e-9);
      const seen = sc.filter((s) => s[2] !== null);
      if (seen.length) {
        data.push({ type: "scatter", mode: "markers", x: seen.map((s) => s[0]), y: seen.map((s) => 100 * s[2] / e.sld[0]),
          xaxis: "x", yaxis: "y", name: "scan", marker: { size: 10, color: CARD, line: { color: INK, width: 2 } },
          hovertemplate: hover("Scan day %{x:.0f}<br>Measured %{y:.1f}% of baseline", "CT scan") });
      }
      const missing = sc.filter((s) => s[2] === null);
      if (missing.length) {
        data.push({ type: "scatter", mode: "markers", x: missing.map((s) => s[0]), y: missing.map(() => 3.0),
          xaxis: "x", yaxis: "y", name: "missed scan",
          marker: { size: 9, symbol: "x-thin", color: MUTED, line: { color: MUTED, width: 2 } },
          hovertemplate: hover("Scan day %{x:.0f}: missing", "missed scan") });
      }
      data.push({ type: "scatter", mode: "markers", x: [t[t.length - 1]], y: [tum[tum.length - 1]], xaxis: "x", yaxis: "y",
        name: "now", marker: { size: 11, color, line: { color: INK, width: 2 } },
        hovertemplate: hover("Day %{x:.1f}<br>Tumour %{y:.1f}% of baseline", "now (true)") });
      // --- neutrophils (row 2: x2 / y2, log scale); thresholds and severe periods as traces (data units on log axes)
      const [lo] = rng.anc_lohi;
      for (const iv of e.severe) {
        const a = iv[0];
        if (a >= day) break;
        const b = Math.min(iv[1], day);
        data.push({ type: "scatter", mode: "lines", x: [a, b, b, a, a], y: [lo, lo, 0.5, 0.5, lo],
          fill: "toself", fillcolor: "rgba(255,140,122,0.28)", line: { width: 0 },
          xaxis: "x2", yaxis: "y2", hoverinfo: "skip", showlegend: false });
      }
      data.push({ type: "scatter", mode: "lines", x: [0, END_DAY], y: [0.5, 0.5], xaxis: "x2", yaxis: "y2",
        line: { color: CORAL, width: 1.6, dash: "dash" }, name: "severe neutropenia threshold",
        hovertemplate: hover("Severe neutropenia below 0.5 ×10⁹/L", "threshold") });
      data.push({ type: "scatter", mode: "lines", x: [0, END_DAY], y: [1.5, 1.5], xaxis: "x2", yaxis: "y2",
        line: { color: MUTED, width: 1.2, dash: "dot" }, name: "mandatory hold threshold",
        hovertemplate: hover("Dose withheld if the pre-dose count is below 1.5 ×10⁹/L", "hold rule") });
      data.push({ type: "scatter", mode: "lines", x: t, y: e.anc.slice(0, j + 1), xaxis: "x2", yaxis: "y2",
        line: { color, width: 2.0 }, name: "simulated ANC",
        hovertemplate: hover("Day %{x:.2f}<br>ANC %{y:.2f} ×10⁹/L", "simulated (true)") });
      const labs = e.labs.filter((lab) => lab[0] <= day + 1e-9);
      for (const [interim, name, sym] of [[0, "pre-dose lab", "circle"], [1, "interim lab (day 7 / 14)", "circle-open"]]) {
        const pts = labs.filter((lab) => lab[2] === interim && lab[1] !== null);
        if (pts.length) {
          const col = pts.map((p) => (p[1] < 0.5 ? CORAL : INK)); // a severe reading the strategy can see
          data.push({ type: "scatter", mode: "markers", x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
            xaxis: "x2", yaxis: "y2", name,
            marker: { size: interim ? 8 : 9, symbol: sym, color: col, line: { color: col, width: 1.6 } },
            hovertemplate: hover("Lab day %{x:.0f}<br>Measured ANC %{y:.2f} ×10⁹/L", name) });
        }
      }
      const held = e.visits.filter((v) => v.day <= day + 1e-9 && v.status !== "given");
      for (const [st, sym, col, label] of [["mandatory_hold", "x", CORAL, "mandatory hold: pre-dose ANC below 1.5"],
        ["requested_hold", "diamond-open", MUTED, "requested hold (one-week delay)"]]) {
        const pts = held.filter((v) => v.status === st);
        if (pts.length) {
          data.push({ type: "scatter", mode: "markers", x: pts.map((v) => v.day), y: pts.map((v) => v.anc_measured),
            xaxis: "x2", yaxis: "y2", name: label,
            marker: { symbol: sym, size: 15, color: col, line: { color: col, width: 2 } },
            hovertemplate: hover("Day %{x:.0f}<br>Pre-dose ANC %{y:.2f} ×10⁹/L", label) });
        }
      }
      const gone = labs.filter((lab) => lab[1] === null);
      if (gone.length) {
        data.push({ type: "scatter", mode: "markers", x: gone.map((p) => p[0]), y: gone.map(() => lo * 1.25),
          xaxis: "x2", yaxis: "y2", name: "missing lab",
          marker: { size: 8, symbol: "x-thin", color: MUTED, line: { color: MUTED, width: 2 } },
          hovertemplate: hover("Lab day %{x:.0f}: missing (not measured)", "missing lab") });
      }
      // --- doses (row 3: x3 / y3)
      const vis = e.visits.filter((v) => v.day <= day + 1e-9);
      const given = vis.filter((v) => v.status === "given");
      const comp = (v) => ("d_tox" in v
        ? `<br>toxicity actor proposed ${pyFixed(v.d_tox, 1)}<br>oncology actor adjusted ${pySigned(v.d_adj, 1)}` : "");
      if (given.length) {
        data.push({ type: "bar", x: given.map((v) => v.day), y: given.map((v) => v.dose), width: 4.2,
          xaxis: "x3", yaxis: "y3", name: "dose given", marker: { color, line: { color: CARD, width: 1 } },
          customdata: given.map(comp),
          hovertemplate: hover("Day %{x:.0f}<br>Given %{y:.1f} mg/m²%{customdata}", "dose given") });
      }
      const mand = vis.filter((v) => v.status === "mandatory_hold");
      if (mand.length) {
        data.push({ type: "bar", x: mand.map((v) => v.day), y: mand.map((v) => v.request), width: 4.2,
          xaxis: "x3", yaxis: "y3", name: "withheld (mandatory)",
          marker: { color: "rgba(255,140,122,0.10)", line: { color: CORAL, width: 1.6 },
            pattern: { shape: "/", fgcolor: CORAL, size: 6 } },
          customdata: mand.map((v) => [v.anc_measured, comp(v)]),
          hovertemplate: hover("Day %{x:.0f}<br>Requested %{y:.1f} mg/m², WITHHELD<br>pre-dose ANC " +
            "%{customdata[0]:.2f} < 1.5 ×10⁹/L%{customdata[1]}", "mandatory hold") });
        data.push({ type: "scatter", mode: "markers", x: mand.map((v) => v.day), y: mand.map(() => 4),
          xaxis: "x3", yaxis: "y3", name: "mandatory hold", hoverinfo: "skip",
          marker: { symbol: "x", size: 10, color: CORAL, line: { color: CORAL, width: 1 } } });
      }
      const req = vis.filter((v) => v.status === "requested_hold");
      if (req.length) {
        data.push({ type: "scatter", mode: "markers", x: req.map((v) => v.day), y: req.map(() => 4),
          xaxis: "x3", yaxis: "y3", name: "requested hold (one-week delay)",
          marker: { symbol: "diamond-open", size: 10, color: MUTED, line: { color: MUTED, width: 2 } },
          customdata: req.map((v) => [v.request, comp(v)]),
          hovertemplate: hover("Day %{x:.0f}<br>Strategy requested %{customdata[0]:.1f} mg/m² (< 5)" +
            "<br>→ treatment delayed one week%{customdata[1]}", "requested hold") });
      }
      // emphasis: the decision made since the previous frame
      if (prevDay !== null && vis.length) {
        const v = vis[vis.length - 1];
        if (prevDay < v.day && v.day <= day + 1e-9 && day - prevDay <= 14) {
          const y = v.status === "given" ? v.dose : (v.status === "mandatory_hold" ? v.request : 4);
          data.push({ type: "scatter", mode: "markers", x: [v.day], y: [y + 6], xaxis: "x3", yaxis: "y3",
            hoverinfo: "skip", name: "new decision", marker: { symbol: "triangle-down", size: 13, color: INK } });
        }
      }
      const ticks = [];
      for (let k = 0; k <= END_DAY; k += 21) ticks.push(k);
      const ax = { range: [-3, END_DAY + 3], tickvals: ticks, gridcolor: GRID, zeroline: false, showline: false,
        tickfont: { color: MUTED, size: 11 }, fixedrange: true };
      const ay = { gridcolor: GRID, zeroline: false, tickfont: { color: MUTED, size: 11 }, fixedrange: true };
      const layout = {
        height: 576, margin: { l: 52, r: 14, t: 46, b: 40 }, showlegend: false,
        paper_bgcolor: CARD, plot_bgcolor: CARD, font: { color: INK, family: "Inter, system-ui, sans-serif" },
        hovermode: "closest", hoverlabel: { bgcolor: "#13294a", bordercolor: MUTED, font: { color: INK } },
        bargap: 0, barmode: "overlay", dragmode: false,
        xaxis: { ...ax, anchor: "y", showticklabels: false, domain: [0, 1] },
        yaxis: { ...ay, domain: [0.70, 1.0], range: rng.tumour, ticksuffix: "%" },
        xaxis2: { ...ax, anchor: "y2", showticklabels: false, domain: [0, 1], matches: "x" },
        yaxis2: { ...ay, domain: [0.36, 0.62], type: "log", range: rng.anc,
          tickvals: [0.1, 0.2, 0.5, 1, 2, 5, 10], ticktext: ["0.1", "0.2", "0.5", "1", "2", "5", "10"] },
        xaxis3: { ...ax, anchor: "y3", domain: [0, 1], matches: "x",
          title: { text: "day of treatment", font: { color: MUTED, size: 11 }, standoff: 6 } },
        yaxis3: { ...ay, domain: [0.0, 0.26], range: [0, 112], tickvals: [0, 25, 50, 75, 100] },
        shapes: [
          { type: "line", xref: "x", yref: "y", x0: -3, x1: END_DAY + 3, y0: 100, y1: 100,
            line: { color: MUTED, width: 1, dash: "dot" }, layer: "below" },
          { type: "line", xref: "x", yref: "paper", x0: day, x1: day, y0: 0, y1: 1,
            line: { color: INK, width: 1.4 }, layer: "above" },
        ],
        annotations: [
          { text: "<b>Tumour size</b>  % of baseline", xref: "paper", yref: "paper", x: 0, y: 1.0,
            yanchor: "bottom", xanchor: "left", showarrow: false, font: { size: 12, color: INK } },
          { text: "<b>Neutrophils</b>  ×10⁹/L, log", xref: "paper", yref: "paper", x: 0,
            y: 0.625, yanchor: "bottom", xanchor: "left", showarrow: false, font: { size: 12, color: INK } },
          { text: "╌ severe &lt; 0.5", xref: "paper", yref: "paper", x: 1, y: 0.625, yanchor: "bottom",
            xanchor: "right", showarrow: false, font: { size: 10.5, color: CORAL } },
          { text: "<b>Chemotherapy dose</b>  mg/m²", xref: "paper", yref: "paper", x: 0, y: 0.265,
            yanchor: "bottom", xanchor: "left", showarrow: false, font: { size: 12, color: INK } },
          { text: `<b>day ${pyFixed(day, 0)}</b>`, xref: "x", yref: "paper", x: day, y: 1.055, yanchor: "bottom",
            xanchor: day < 20 ? "left" : (day > 169 ? "right" : "center"), showarrow: false,
            font: { size: 11, color: INK }, bgcolor: "#13294a", borderpad: 3 },
        ],
      };
      return { data, layout };
    }

    function cardHtml(e, day, prevDay) {
      const meta = data.policies[e.policy];
      const st = state(e, day);
      const v = st.visit;
      const color = COLORS[e.policy];
      const seed = e.policy === "rule" ? "" : ` · seed ${e.seed}`;
      const fresh = prevDay !== null && v !== null && prevDay < v.day && v.day <= day + 1e-9 && day - prevDay <= 14;
      const parts = [`<div class="oc-card-head" style="--accent:${color}">` +
        `<div class="oc-card-title"><span class="oc-dot"></span>${esc(meta.label)}</div>` +
        `<div class="oc-card-kind">${esc(KIND[e.policy])}${seed}</div></div>`];
      if (v === null) {
        parts.push('<div class="oc-decision"><div class="oc-day">Day 0 / 189</div>' +
          '<div class="oc-muted">Waiting for the first visit…</div></div>');
      } else {
        let status;
        if (v.status === "given") {
          status = `<div class="oc-status oc-given">✓ Treatment given on day ${pyFixed(v.day, 0)}</div>`;
        } else if (v.status === "mandatory_hold") {
          status = `<div class="oc-status oc-mandatory">⚠ Dose withheld on day ${pyFixed(v.day, 0)}: mandatory hold — ` +
            `pre-dose ANC ${pyFixed(v.anc_measured, 2)} &lt; 1.5 ×10⁹/L. Re-check in 7 days.</div>`;
        } else {
          status = `<div class="oc-status oc-requested">⏸ Treatment delayed on day ${pyFixed(v.day, 0)}: the strategy ` +
            `requested ${fmtMg(v.request)} mg/m² (&lt; 5), which counts as a hold. Re-check in 7 days.</div>`;
        }
        let comp = "";
        if ("d_tox" in v) {
          comp = `<div class="oc-comp">Toxicity actor proposed <b>${pyFixed(v.d_tox, 1)}</b> → oncology actor adjusted ` +
            `<b>${pySigned(v.d_adj, 1)}</b> → request <b>${fmtMg(v.request)}</b> mg/m²</div>`;
        }
        const nxt = st.next_visit !== null ? `next visit day ${pyFixed(st.next_visit, 0)}` : "no further visits";
        parts.push(
          `<div class="oc-decision${fresh ? " oc-fresh" : ""}" style="--accent:${color}">` +
          `<div class="oc-day">Day ${pyFixed(day, 0)} / 189 <span class="oc-muted">· visit ${st.visit_no} · ${nxt}</span></div>` +
          `<div class="oc-kv"><div><span>Requested</span><b>${fmtMg(v.request)}<small> mg/m²</small></b></div>` +
          `<div><span>Administered</span><b>${fmtMg(v.dose)}<small> mg/m²</small></b></div></div>` +
          `${status}${comp}</div>`);
      }
      const holds = st.mandatory_so_far + st.requested_so_far;
      parts.push(
        `<div class="oc-tally"><div><span>Dose so far</span><b>${pyFixed(st.dose_so_far, 0)}<small> mg/m²</small></b>` +
        `<small>${st.doses_so_far} dose${st.doses_so_far === 1 ? "" : "s"}</small></div>` +
        `<div><span>Severe neutropenia</span><b class="${st.dsn_so_far > 0 ? "oc-warn" : ""}">` +
        `${pyFixed(st.dsn_so_far, 2)}<small> d</small></b><small>days with ANC &lt; 0.5</small></div>` +
        `<div><span>Holds / delays</span><b>${holds}</b><small>${st.mandatory_so_far} mandatory · ` +
        `${st.requested_so_far} requested</small></div></div>`);
      if (day >= END_DAY - 1e-9) {
        const o = e.outcome;
        const prolonged = o.prolonged_severe > 0.5;
        parts.push(
          `<div class="oc-final" style="--accent:${color}"><div class="oc-final-title">Day-189 result</div>` +
          `<div class="oc-final-grid">` +
          `<span>Tumour change</span><b>${fmtPct(o.pct_change_d189)}</b>` +
          `<span>Log tumour reduction</span><b>${pyFixed(o.tumour_control, 2)}</b>` +
          `<span>Total chemotherapy</span><b>${pyFixed(o.cum_dose, 0)} mg/m² ` +
          `<small>(${o.n_doses} dose${o.n_doses === 1 ? "" : "s"})</small></b>` +
          `<span>Days of severe neutropenia</span><b class="${o.dsn_days > 0 ? "oc-warn" : ""}">` +
          `${pyFixed(o.dsn_days, 2)}</b>` +
          `<span>Holds / delays</span><b>${o.forced_holds + o.requested_holds} ` +
          `<small>(${o.forced_holds} mandatory · ${o.requested_holds} requested)</small></b>` +
          `<span>Severe run &gt; 7 days</span><b class="${prolonged ? "oc-warn" : ""}">` +
          `${prolonged ? "⚠ Yes" : "No"} <small>(longest ${pyFixed(o.longest_severe_run_days, 2)} d)</small></b>` +
          `</div></div>`);
      }
      return parts.join("");
    }

    function bannerHtml(eps, day) {
      if (day < END_DAY - 1e-9) {
        return '<div class="oc-banner">Press <b>▶ Play</b> or drag the day slider. All three strategies share one ' +
          "simulation clock; their visit dates can differ because holds re-schedule the next visit.</div>";
      }
      const ps = Object.keys(eps);
      const o = {};
      for (const p of ps) o[p] = eps[p].outcome;
      const name = {};
      for (const p of ps) name[p] = data.policies[p].short;
      let bestTc = -Infinity;
      for (const p of ps) if (o[p].tumour_control > bestTc) bestTc = o[p].tumour_control; // first maximum, as max()
      const tcW = ps.filter((p) => Math.abs(o[p].tumour_control - bestTc) < 1e-9);
      const lowDsn = minOf(ps.map((p) => o[p].dsn_days));
      const dsnW = ps.filter((p) => Math.abs(o[p].dsn_days - lowDsn) < 1e-9);
      const prol = ps.filter((p) => o[p].prolonged_severe > 0.5).map((p) => name[p]);
      const lead = tcW.map((p) => name[p]).join(" and ");
      const safe = dsnW.length < 3 ? dsnW.map((p) => name[p]).join(" and ") : "all three (tie)";
      let note = "";
      if (!tcW.some((p) => dsnW.includes(p))) {
        note = '<div class="oc-banner-note">Here the strongest tumour response is not the lowest-toxicity outcome.</div>';
      }
      return `<div class="oc-banner oc-banner-final"><div><b>Largest tumour reduction:</b> ${lead} ` +
        `(${fmtPct(o[tcW[0]].pct_change_d189)})</div>` +
        `<div><b>Fewest severe-neutropenia days:</b> ${safe} (${pyFixed(lowDsn, 2)} d)</div>` +
        `<div><b>Severe run longer than 7 days:</b> ${prol.length ? prol.join(", ") : "none"}</div>${note}` +
        '<div class="oc-banner-note">One simulated patient under one ANC model, one lab condition and one ' +
        "training seed. Averages over all 12 showcase patients are in the Population Overview tab; the research " +
        "results are in “What did the research find?”.</div></div>";
    }

    function patientHtml(patient, ancModel, noise) {
      const p = PATIENTS[patient];
      const lab = p.labels[ancModel];
      const b = episode(patient, ancModel, noise, "rule", "-").baseline;
      return `<div class="oc-patient"><div><span>Synthetic patient</span><b>${esc(patient)}</b>` +
        `<small>${esc(p.patient_id)}</small></div>` +
        `<div><span>ANC model</span><b>${esc(ANC_LABEL[ancModel])}</b><small>published neutropenia model · ` +
        `${noise === "clean" ? "exact" : "noisy"} labs</small></div>` +
        `<div><span>Baseline tumour</span><b>${pyFixed(b.sld_scan, 0)} mm</b><small>sum of lesion diameters</small></div>` +
        `<div><span>Baseline ANC</span><b>${pyFixed(b.anc_lab, 2)}</b><small>×10⁹/L</small></div>` +
        '<div class="oc-research"><span>Research labels · simulator-derived · never seen by any strategy</span>' +
        `<b>tumour sensitivity: ${esc(lab.tumour_sensitivity)} · toxicity susceptibility: ` +
        `${esc(lab.toxicity_susceptibility)}</b><small>from a fixed 100 mg/m² reference schedule ` +
        `(DSN ${pyFixed(lab.fixed100_dsn_days, 1)} d, log tumour reduction ${pyFixed(lab.fixed100_tumour_control, 2)})</small>` +
        "</div></div>";
    }

    /** Python render(): banner, patient strip, and (card HTML, figure) for each strategy at one shared day. */
    function render(patient, ancModel, noise, seed, day, prevDay) {
      day = Math.max(0.0, Math.min(END_DAY, Number(day)));
      // at day 0 the first visit is the fresh decision; otherwise emphasise decisions made since the last frame
      const prev = day === 0 ? -1.0 : (prevDay === null || prevDay === undefined || prevDay < 0 ? null : Number(prevDay));
      const eps = scenario(patient, ancModel, noise, String(seed));
      const rng = axisRanges(patient, ancModel, noise, String(seed));
      const out = { banner: bannerHtml(eps, day), patient: patientHtml(patient, ancModel, noise), cards: [], figures: [] };
      for (const p of POLICIES) {
        out.cards.push(cardHtml(eps[p], day, prev));
        out.figures.push(figure(eps[p], day, prev, rng));
      }
      out.day = day;
      return out;
    }

    return { render, episode, state, axisRanges, policies: POLICIES, endDay: END_DAY };
  }

  return { create, pyFixed, pySigned, pyRound, esc };
});
