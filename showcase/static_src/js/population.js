// Population Results: frozen research tables (data/population.json), rendered as responsive SVG.
// S22 and S21 used different held-out cohorts and are never merged into one ranking.
import { svg, h, linear, trim, esc, bindTip, onWidth, signed } from "./util.js";

const C = { blx: "#C8102E", lx: "#D96B7E", gray: "#8C9196", grayDark: "#5F5F66", text: "#1D1D1F", text2: "#5F5F66", grid: "#ECECEF" };
const p3 = (x) => `${trim(100 * x, 3)}%`;
const tc3 = (x) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(3);
const ci = (lo, hi, f) => (lo === null || lo === undefined || hi === null || hi === undefined ? "no interval stored" : `[${f(lo)}, ${f(hi)}]`);

const CITE = {
  kiram2026: "Adapted from Kiram et al. 2026 (arXiv preprint). Not an exact reproduction.",
  eastman2021: "Adapted from Eastman et al. 2021. Not an exact reproduction.",
  maier2021: "Adapted from Maier et al. 2021. Evaluated on a 100-patient subset with a reduced planning budget.",
};

function style(study, a) {
  if (a.id === "BLX") return { fill: C.blx, stroke: "#fff", shape: "circle", r: 7.5, color: C.blx };
  if (a.ours) return { fill: C.lx, stroke: "#fff", shape: "circle", r: 6.5, color: C.lx };
  if (a.id === "RULE") return { fill: C.gray, stroke: "#fff", shape: "square", r: 6, color: C.gray };
  if (study === "s21" && a.citation) return { fill: "#fff", stroke: C.grayDark, shape: "ring", r: 6, color: C.grayDark };
  return { fill: C.gray, stroke: "#fff", shape: "circle", r: 6, color: C.gray };
}

function marker(g, st, x, y) {
  if (st.shape === "square") {
    svg("rect", { x: x - st.r - 2, y: y - st.r - 2, width: 2 * st.r + 4, height: 2 * st.r + 4, rx: 2, fill: "#fff", class: "pt-ring" }, g);
    svg("rect", { x: x - st.r, y: y - st.r, width: 2 * st.r, height: 2 * st.r, rx: 1.5, fill: st.fill }, g);
  } else if (st.shape === "ring") {
    svg("circle", { cx: x, cy: y, r: st.r + 2, fill: "#fff", class: "pt-ring" }, g);
    svg("circle", { cx: x, cy: y, r: st.r, fill: "#fff", stroke: st.stroke, "stroke-width": 2 }, g);
  } else {
    svg("circle", { cx: x, cy: y, r: st.r + 2, fill: "#fff", class: "pt-ring" }, g);
    svg("circle", { cx: x, cy: y, r: st.r, fill: st.fill }, g);
  }
}

function overlap(a, b) { return !(a.x2 < b.x1 || b.x2 < a.x1 || a.y2 < b.y1 || b.y2 < a.y1); }

export class Population {
  constructor(data) {
    this.d = data;
    this.study = "s22";
    this.opts = { ci: false, frontier: false, sgCi: false, subgroup: "sensitive" };
    this.body = document.getElementById("study-body");
    this.ctx = document.getElementById("study-context");
    for (const b of document.querySelectorAll(".study-switch button")) {
      b.addEventListener("click", () => this.setStudy(b.dataset.study));
      b.addEventListener("keydown", (e) => {
        if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
          e.preventDefault();
          const nxt = this.study === "s22" ? "s21" : "s22";
          this.setStudy(nxt);
          document.querySelector(`.study-switch [data-study="${nxt}"]`).focus();
        }
      });
    }
    this.render();
  }

  setStudy(s) {
    if (s === this.study) return;
    this.study = s;
    this.render();
  }

  render() {
    for (const b of document.querySelectorAll(".study-switch button")) {
      const on = b.dataset.study === this.study;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
    }
    this.body.innerHTML = "";
    if (this.ro) this.ro.forEach((r) => r.disconnect());
    this.ro = [];
    if (this.study === "s22") this.renderS22(); else this.renderS21();
  }

  // ------------------------------------------------------------------------------------------ S22
  renderS22() {
    const s = this.d.s22, c = s.cohort;
    this.ctx.innerHTML = `<strong>Study S22.</strong> Held-out test cohort ${c.ledger_index}: ${c.patients} simulated patients × ${c.anc_models} neutrophil models = ${c.configurations} patient-model configurations. ` +
      `Each learned strategy was trained with ${c.seeds} independent seeds and evaluated on every configuration (${c.evaluations_per_learned_strategy.toLocaleString("en-US")} evaluations, not ${c.evaluations_per_learned_strategy.toLocaleString("en-US")} independent patients). ` +
      `Noisy measurements, the primary setting. The optimized rule is deterministic, so it was evaluated once per configuration, not trained five times.`;
    const B = this.body;
    B.append(h("p", { class: "headline", text: "Bayesian inference showed promising gains, but superiority at matched toxicity remains unproven." }));
    const d = s.derived;
    B.append(h("p", { class: "callout", html: `Among simulated cases susceptible to neutropenia, <strong>${Math.round(100 * d.viol_sensitive_blx)}%</strong> exceeded the toxicity budget with Bayesian LexTD3, compared with <strong>${Math.round(100 * d.viol_sensitive_rule)}%</strong> under the optimized dosing rule.` }));
    const grid = h("div", { class: "pop-grid" });
    grid.append(this.scatterCard("s22"), this.barCard("s22"));
    B.append(grid);
    B.append(this.findings(s));
    B.append(h("p", { class: "takeaway", html: "<strong>Research takeaway.</strong> Our approach substantially reduced simulated toxicity, but at the cost of some tumor control. Our next goal is improving tumor control while preserving these toxicity benefits." }));
    B.append(this.subgroupSection(s));
    B.append(this.statsSection(s));
  }

  // ------------------------------------------------------------------------------------------ S21
  renderS21() {
    const s = this.d.s21;
    this.ctx.innerHTML = `<strong>Study S21.</strong> A separate held-out cohort (${s.cohort.ledger_index}): ${s.cohort.patients} simulated patients × ${s.cohort.anc_models} neutrophil models, noisy measurements. ` +
      `The two tree-search methods were evaluated on a ${s.cohort.tree_search_patients}-patient subset with a reduced planning budget. ` +
      `The LexTD3 here is our earlier noise-aware LexTD3, not the final Bayesian LexTD3. The external methods are adaptations of published research, not exact reproductions.`;
    const B = this.body;
    B.append(h("p", { class: "headline", text: "In an exploratory comparison at similar toxicity levels, our earlier LexTD3 model outperformed recurrent TD3 and both adapted optimal-control methods. Its advantage over Bayesian tree search was not established." }));
    B.append(h("p", { class: "note", text: "Separate test cohort. Literature-inspired implementations. Tree search used a smaller test subset and reduced planning budget. These results do not compare our final Bayesian architecture with the external methods." }));
    const grid = h("div", { class: "pop-grid" });
    grid.append(this.scatterCard("s21"), this.barCard("s21"));
    B.append(grid);
    B.append(this.forestSection(s));
    const lx = s.arms.find((a) => a.id === "LXn"), mg = s.arms.find((a) => a.id === "MCTS_G");
    const sec = h("section", { class: "section" }, [h("h2", { text: "Reading these results" })]);
    sec.append(h("ul", { class: "bullets" }, [
      h("li", { text: `Our earlier LexTD3 averaged ${trim(lx.dsn, 2)} severe-neutropenia days per case.` }),
      h("li", { text: "Most literature-inspired methods produced substantially more toxicity, although several also achieved higher absolute tumor control." }),
      h("li", { text: `The published-objective tree search produced less toxicity (${trim(mg.dsn, 2)} days) but almost no mean tumor control (${tc3(mg.tc)}).` }),
      h("li", { text: "The pre-registered matched-toxicity comparison could not be decided, because LexTD3 operated below the lowest toxicity the original rule frontier covered. A post hoc extension of that frontier made the exploratory comparisons above possible." }),
    ]));
    const ns = s.not_shown;
    sec.append(h("p", { class: "note", text: `Not shown in the charts: the feed-forward control arm of recurrent TD3 (tumor control ${tc3(ns.FF.tc)}) and a privileged full-information oracle, which sees the hidden patient and is a reference, not a strategy.` }));
    B.append(sec);
  }

  // ------------------------------------------------------------------------------------------ scatter
  scatterCard(study) {
    const s = this.d[study];
    const card = h("section", { class: "pop-card", "aria-labelledby": `sc-h-${study}` });
    card.append(h("h2", { id: `sc-h-${study}`, text: "Tumor control vs. severe neutropenia" }));
    card.append(h("p", { class: "sub", text: "Each point is one strategy's average over the test cases. Up and to the left is the better trade-off: more tumor shrinkage with fewer severe-neutropenia days." }));
    const tg = h("div", { class: "toggles" });
    const mk = (label, key, disabled, title) => {
      const inp = h("input", { type: "checkbox" });
      inp.checked = !!this.opts[key] && !disabled;
      inp.disabled = !!disabled;
      const lab = h("label", { class: `toggle ${disabled ? "disabled" : ""}`, title: title || null }, [inp, label]);
      inp.addEventListener("change", () => { this.opts[key] = inp.checked; draw(); this.redrawBars && this.redrawBars(); });
      tg.append(lab);
    };
    mk("Show 95% intervals", "ci");
    if (study === "s22") mk("Show optimized rule frontier", "frontier");
    else mk("Show optimized rule frontier", "frontier", true, "The S22 rule frontier belongs to a different cohort and is not reused here.");
    card.append(tg);
    const holder = h("div", { class: "chart-holder" });
    card.append(holder);
    const legend = h("div", { class: "legend" });
    const li = (sv, t) => h("span", {}, [h("span", { html: `<svg viewBox="0 0 26 16" aria-hidden="true">${sv}</svg>` }), t]);
    legend.append(li(`<circle cx="13" cy="8" r="6" fill="${study === "s22" ? C.blx : C.lx}"/>`, study === "s22" ? "Bayesian LexTD3 (ours)" : "LexTD3 (ours, earlier version)"));
    if (study === "s22") legend.append(li(`<circle cx="13" cy="8" r="5.5" fill="${C.lx}"/>`, "LexTD3 (ours, no Bayesian inference)"));
    legend.append(li(`<circle cx="13" cy="8" r="5.5" fill="${C.gray}"/>`, "Learned baselines"));
    legend.append(li(`<rect x="7.5" y="2.5" width="11" height="11" rx="1.5" fill="${C.gray}"/>`, "Rule-based benchmark"));
    if (study === "s21") legend.append(li(`<circle cx="13" cy="8" r="5" fill="#fff" stroke="${C.grayDark}" stroke-width="2"/>`, "Literature-inspired adaptations"));
    if (study === "s22") legend.append(li(`<path d="M1 12 L9 7 L17 5 L25 3" fill="none" stroke="${C.grayDark}" stroke-width="1.6"/>`, "Optimized rule frontier"));
    card.append(legend);
    const note = h("p", { class: "chart-note" });
    card.append(note);
    if (study === "s21") s.arms.find((a) => a.id === "LXn").ours_main = true;
    const draw = () => {
      const W = Math.max(300, Math.round(holder.getBoundingClientRect().width));
      holder.innerHTML = "";
      holder.append(this.scatter(study, W));
      this.labelPlacement(holder.querySelector("svg"));
      const parts = [];
      if (this.opts.ci) parts.push(study === "s22"
        ? "Lines show 95% hierarchical-bootstrap intervals for each mean. They describe uncertainty in each estimate; overlapping or separate intervals are not tests of pairwise differences."
        : "Lines show 95% intervals for each mean. They are not tests of pairwise differences.");
      if (study === "s22" && this.opts.frontier) parts.push("The line shows what optimized conventional dosing rules achieved at different toxicity levels. This helps us compare treatment effectiveness without rewarding an algorithm simply for administering more chemotherapy. Bayesian LexTD3 and LexTD3 lie near the optimized rule frontier; a small distance above it is not proof of superiority.");
      if (study === "s21") parts.push("Tree-search points come from the 100-patient subset, as in the study report.");
      note.textContent = parts.join(" ");
    };
    requestAnimationFrame(draw);
    this.ro.push(onWidth(holder, draw));
    // accessible table view
    const det = h("details", { class: "disclosure" }, [h("summary", {}, [h("span", { text: "Show the numbers as a table" })])]);
    const tw = h("div", { class: "disclosure-body" }, [h("div", { class: "table-wrap" }, [this.armsTable(study)])]);
    det.append(tw);
    card.append(det);
    return card;
  }

  scatter(study, W) {
    const s = this.d[study];
    const H = Math.round(Math.max(330, Math.min(520, W * 0.58)));
    const ml = 58, mr = 18, mt = 14, mb = 54;
    const [x1, y0, y1] = study === "s22" ? [16.5, -0.2, 0.55] : [18.5, -0.25, 0.65];
    const x = linear(0, x1, ml, W - mr), y = linear(y0, y1, H - mb, mt);
    const S = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "group",
      "aria-label": `Scatter plot of mean tumor-control score against mean severe-neutropenia days for ${s.arms.length} strategies. Use Tab to move between points.` });
    const ax = svg("g", { class: "axis" }, S);
    for (let t = 0; t <= x1; t += 2) {
      svg("line", { x1: x(t), x2: x(t), y1: mt, y2: H - mb, class: "gridline" }, ax);
      svg("text", { x: x(t), y: H - mb + 17, "text-anchor": "middle" }, ax).textContent = String(t);
    }
    for (let t = Math.ceil(y0 * 10) / 10; t <= y1 + 1e-9; t += 0.1) {
      const tt = Math.round(t * 10) / 10;
      svg("line", { x1: ml, x2: W - mr, y1: y(tt), y2: y(tt), class: "gridline" }, ax);
      svg("text", { x: ml - 8, y: y(tt) + 4, "text-anchor": "end" }, ax).textContent = tt < 0 ? `−${Math.abs(tt).toFixed(1)}` : tt.toFixed(1);
    }
    svg("line", { x1: ml, x2: W - mr, y1: y(0), y2: y(0), stroke: "#C4C7CB", "stroke-width": 1.2 }, S);
    svg("text", { x: W - mr - 4, y: y(0) - 6, "text-anchor": "end", "font-size": 12, fill: C.text2 }, S).textContent = "No net change in tumor size";
    svg("text", { x: ml + (W - ml - mr) / 2, y: H - 12, "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: C.text }, S).textContent = W < 520 ? "Mean severe-neutropenia days" : "Mean severe-neutropenia days per case (fewer to the left)";
    const yl = svg("text", { x: 0, y: 0, transform: `translate(15 ${mt + (H - mt - mb) / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: C.text }, S);
    yl.textContent = W < 520 ? "Tumor-control score" : "Tumor-control score (higher is more shrinkage)";
    if (study === "s22" && this.opts.frontier) {
      const f = s.frontier;
      let d = "";
      f.forEach((p, i) => { d += `${i ? "L" : "M"}${x(p.dsn).toFixed(1)},${y(p.tc).toFixed(1)}`; });
      svg("path", { d, fill: "none", stroke: C.grayDark, "stroke-width": 1.6, "stroke-linejoin": "round" }, S);
      const fg = svg("g", {}, S);
      f.forEach((p) => {
        const c = svg("circle", { cx: x(p.dsn), cy: y(p.tc), r: 2.6, fill: C.grayDark, class: "pt", tabindex: -1 }, fg);
        bindTip(c, () => `<b>Optimized rule frontier point</b><br>Tumor control ${tc3(p.tc)}<br>Severe days ${trim(p.dsn, 2)}<br><span class="tt-muted">One tuned titration rule, evaluated on the S22 test cohort.</span>`);
      });
      const last = f[f.length - 1];
      svg("text", { x: x(last.dsn) - 4, y: y(last.tc) - 10, "text-anchor": "end", "font-size": 12, fill: C.text2, "data-fixed": "1" }, S).textContent = "Optimized rule frontier";
    }
    const order = [...s.arms].sort((a, b) => (b.id === "BLX") - (a.id === "BLX") || (b.ours - a.ours));
    const pts = svg("g", {}, S);
    for (const a of [...s.arms].reverse()) {
      const st = style(study, a), px = x(a.dsn), py = y(a.tc);
      const g = svg("g", { class: "pt", tabindex: 0, role: "img", "data-id": a.id,
        "aria-label": `${a.label}: tumor control ${tc3(a.tc)}, ${trim(a.dsn, 2)} severe-neutropenia days, ${p3(a.viol_share)} over budget.` }, pts);
      if (this.opts.ci && a.tc_lo !== null && a.tc_lo !== undefined) {
        const col = st.color;
        svg("line", { x1: x(a.dsn_lo), x2: x(a.dsn_hi), y1: py, y2: py, stroke: col, "stroke-width": 1.6, opacity: 0.85 }, g);
        svg("line", { x1: px, x2: px, y1: y(a.tc_lo), y2: y(a.tc_hi), stroke: col, "stroke-width": 1.6, opacity: 0.85 }, g);
        for (const [xa, ya, xb, yb] of [[x(a.dsn_lo), py - 4, x(a.dsn_lo), py + 4], [x(a.dsn_hi), py - 4, x(a.dsn_hi), py + 4],
          [px - 4, y(a.tc_lo), px + 4, y(a.tc_lo)], [px - 4, y(a.tc_hi), px + 4, y(a.tc_hi)]]) {
          svg("line", { x1: xa, x2: xb, y1: ya, y2: yb, stroke: col, "stroke-width": 1.6, opacity: 0.85 }, g);
        }
      }
      svg("circle", { cx: px, cy: py, r: 15, fill: "transparent" }, g);
      marker(g, st, px, py);
      bindTip(g, () => this.armTip(study, a));
    }
    const labels = svg("g", { class: "labels" }, S);
    for (const a of order) {
      const t = svg("text", { "font-size": 13, "font-weight": a.ours ? 700 : 600, fill: C.text, class: "halo", "data-x": x(a.dsn), "data-y": y(a.tc),
        "data-r": style(study, a).r + 3, "aria-hidden": "true" }, labels);
      t.textContent = a.label;
    }
    S.dataset.bounds = JSON.stringify([ml, mt, W - mr, H - mb]);
    return S;
  }

  /** Greedy direct-label placement: try positions around each point, avoid other labels, points and edges. */
  labelPlacement(S) {
    if (!S) return;
    const [bx1, by1, bx2, by2] = JSON.parse(S.dataset.bounds);
    const placed = [];
    const ptBoxes = [...S.querySelectorAll(".labels text")].map((t) => {
      const x = +t.dataset.x, y = +t.dataset.y, r = +t.dataset.r;
      return { x1: x - r, x2: x + r, y1: y - r, y2: y + r };
    });
    const fixed = S.querySelector('text[data-fixed="1"]');
    if (fixed) { const b = fixed.getBBox(); placed.push({ x1: b.x, x2: b.x + b.width, y1: b.y, y2: b.y + b.height }); }
    for (const t of S.querySelectorAll(".labels text")) {
      const x = +t.dataset.x, y = +t.dataset.y, r = +t.dataset.r;
      t.setAttribute("x", 0); t.setAttribute("y", 0);
      const w = t.getComputedTextLength(), hgt = 13;
      const cand = [[r + 4, 4, "start"], [-r - 4, 4, "end"], [0, -r - 6, "middle"], [0, r + 14, "middle"],
        [r + 2, -r - 2, "start"], [r + 2, r + 12, "start"], [-r - 2, -r - 2, "end"], [-r - 2, r + 12, "end"]];
      let best = null, bestScore = Infinity;
      for (const [dx, dy, anc] of cand) {
        const lx = anc === "start" ? x + dx : anc === "end" ? x + dx - w : x - w / 2;
        const box = { x1: lx - 2, x2: lx + w + 2, y1: y + dy - hgt + 2, y2: y + dy + 3 };
        let score = 0;
        if (box.x1 < bx1 - 30 || box.x2 > bx2 + 4 || box.y1 < by1 - 10 || box.y2 > by2) score += 100;
        for (const p of placed) if (overlap(box, p)) score += 10;
        for (const p of ptBoxes) if (overlap(box, p)) score += 6;
        if (score < bestScore) { bestScore = score; best = [dx, dy, anc, box]; }
        if (score === 0) break;
      }
      t.setAttribute("x", x + best[0]); t.setAttribute("y", y + best[1]); t.setAttribute("text-anchor", best[2]);
      placed.push(best[3]);
    }
  }

  armTip(study, a) {
    const s = this.d[study];
    const lines = [`<b>${esc(a.label)}</b>`, `<span class="tt-muted">${study === "s22" ? "Study S22, test cohort 12" : `Study S21, cohort 11${a.patients === 100 ? ", 100-patient subset" : ""}`}</span>`,
      `Tumor control ${tc3(a.tc)} <span class="tt-muted">${ci(a.tc_lo, a.tc_hi, tc3)}</span>`,
      `Severe days ${trim(a.dsn, 2)} <span class="tt-muted">${ci(a.dsn_lo, a.dsn_hi, (v) => trim(v, 2))}</span>`,
      `Over the 10-day budget ${p3(a.viol_share)} <span class="tt-muted">${study === "s22" ? ci(a.viol_share_lo, a.viol_share_hi, p3) : "no interval stored"}</span>`];
    if (study === "s22") lines.push(`Matched-toxicity score ${signed(a.adj, 3)} <span class="tt-muted">vs. the rule frontier</span>`);
    if (a.deterministic) lines.push('<span class="tt-muted">Deterministic: not trained, evaluated once per case.</span>');
    else if (a.n_seeds) lines.push(`<span class="tt-muted">${a.n_seeds} training seeds.</span>`);
    if (a.citation) lines.push(`<span class="tt-muted">${esc(CITE[a.citation])}</span>`);
    if (study === "s21" && a.id === "LXn") lines.push('<span class="tt-muted">Our earlier LexTD3, not the final Bayesian LexTD3.</span>');
    return lines.join("<br>");
  }

  armsTable(study) {
    const s = this.d[study];
    const t = h("table", { class: "data-table compact" });
    const rows = s.arms.map((a) => `<tr><td>${esc(a.label)}${a.patients === 100 ? '<span class="sub">100-patient subset</span>' : ""}</td><td>${tc3(a.tc)}</td><td>${ci(a.tc_lo, a.tc_hi, tc3)}</td><td>${trim(a.dsn, 3)}</td><td>${ci(a.dsn_lo, a.dsn_hi, (v) => trim(v, 2))}</td><td>${p3(a.viol_share)}</td>${study === "s22" ? `<td>${ci(a.viol_share_lo, a.viol_share_hi, p3)}</td>` : ""}</tr>`).join("");
    t.innerHTML = `<thead><tr><th>Strategy</th><th>Tumor control</th><th>95% interval</th><th>Mean severe days</th><th>95% interval</th><th>Over 10-day budget</th>${study === "s22" ? "<th>95% interval</th>" : ""}</tr></thead><tbody>${rows}</tbody>`;
    return t;
  }

  // ------------------------------------------------------------------------------------------ bars
  barCard(study) {
    const s = this.d[study];
    const card = h("section", { class: "pop-card", "aria-labelledby": `bar-h-${study}` });
    card.append(h("h2", { id: `bar-h-${study}`, text: "How often did treatment exceed the toxicity budget?" }));
    card.append(h("p", { class: "sub", text: "Share of simulated cases experiencing more than 10 severe-neutropenia days. A research budget, not a clinical complication rate; staying within it does not make a case clinically safe." }));
    const holder = h("div", { class: "chart-holder" });
    card.append(holder);
    if (study === "s21") card.append(h("p", { class: "chart-note", text: "No intervals are stored for these shares in this study. Tree-search values come from the 100-patient subset." }));
    else card.append(h("p", { class: "chart-note", text: "The “Show 95% intervals” option of the scatter plot also adds intervals here." }));
    const draw = () => {
      const W = Math.max(280, Math.round(holder.getBoundingClientRect().width));
      holder.innerHTML = "";
      holder.append(this.bars(study, W));
    };
    this.redrawBars = draw;
    requestAnimationFrame(draw);
    this.ro.push(onWidth(holder, draw));
    return card;
  }

  bars(study, W) {
    const s = this.d[study];
    const arms = [...s.arms].sort((a, b) => a.viol_share - b.viol_share);
    const row = 38, mt = 8, mb = 34;
    const labW = Math.min(190, Math.round(W * 0.42));
    const H = mt + mb + row * arms.length;
    const x = linear(0, 0.5, labW + 8, W - 64);
    const S = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "group", "aria-label": "Share of cases over the 10-day budget, by strategy, sorted from lowest to highest." });
    const ax = svg("g", { class: "axis" }, S);
    const tstep = x(0.1) - x(0) < 36 ? 0.25 : 0.1;
    for (let t = 0; t <= 0.5 + 1e-9; t += tstep) {
      svg("line", { x1: x(t), x2: x(t), y1: mt, y2: H - mb, class: "gridline" }, ax);
      svg("text", { x: x(t), y: H - mb + 16, "text-anchor": "middle" }, ax).textContent = `${Math.round(t * 100)}%`;
    }
    arms.forEach((a, i) => {
      const cy = mt + row * i + row / 2, st = style(study, a);
      const col = a.id === "BLX" ? C.blx : a.ours ? C.lx : st.shape === "ring" ? "#B3B6BA" : C.gray;
      const name = svg("text", { x: labW, y: cy + 4.5, "text-anchor": "end", "font-size": 13.5, "font-weight": a.ours ? 700 : 400, fill: C.text }, S);
      name.textContent = a.label.length > 34 && W < 520 ? a.label.replace("Bayesian tree search", "Tree search") : a.label;
      const g = svg("g", { class: "pt", tabindex: 0, role: "img", "aria-label": `${a.label}: ${p3(a.viol_share)} of cases over budget` }, S);
      const x0 = x(0), x1 = x(a.viol_share), bh = 20, r = Math.min(4, (x1 - x0) / 2);
      svg("path", { d: `M${x0},${cy - bh / 2}H${x1 - r}Q${x1},${cy - bh / 2} ${x1},${cy - bh / 2 + r}V${cy + bh / 2 - r}Q${x1},${cy + bh / 2} ${x1 - r},${cy + bh / 2}H${x0}Z`, fill: col }, g);
      if (st.shape === "ring") svg("path", { d: `M${x0},${cy - bh / 2}H${x1 - r}Q${x1},${cy - bh / 2} ${x1},${cy - bh / 2 + r}V${cy + bh / 2 - r}Q${x1},${cy + bh / 2} ${x1 - r},${cy + bh / 2}H${x0}`, fill: "none", stroke: C.grayDark, "stroke-width": 1.2 }, g);
      let tx = x1 + 6;
      if (study === "s22" && this.opts.ci && a.viol_share_lo !== undefined) {
        svg("line", { x1: x(a.viol_share_lo), x2: x(a.viol_share_hi), y1: cy, y2: cy, stroke: C.text, "stroke-width": 1.4 }, g);
        for (const v of [a.viol_share_lo, a.viol_share_hi]) svg("line", { x1: x(v), x2: x(v), y1: cy - 5, y2: cy + 5, stroke: C.text, "stroke-width": 1.4 }, g);
        tx = Math.max(tx, x(a.viol_share_hi) + 6);
      }
      svg("text", { x: tx, y: cy + 4.5, "font-size": 13.5, "font-weight": 700, fill: C.text, class: "tabular" }, g).textContent = p3(a.viol_share);
      svg("rect", { x: labW, y: cy - row / 2, width: W - labW, height: row, fill: "transparent" }, g);
      bindTip(g, () => `<b>${esc(a.label)}</b><br>${p3(a.viol_share)} of cases over the 10-day budget` +
        (study === "s22" ? `<br><span class="tt-muted">95% interval ${ci(a.viol_share_lo, a.viol_share_hi, p3)}</span>` : (a.patients === 100 ? '<br><span class="tt-muted">100-patient subset</span>' : "")));
    });
    return S;
  }

  // ------------------------------------------------------------------------------------------ findings
  findings(s) {
    const d = s.derived, a = Object.fromEntries(s.arms.map((x) => [x.id, x]));
    const wrap = h("div", { class: "findings", role: "list" });
    const card = (fig, red, title, text) => h("div", { class: "finding", role: "listitem" }, [h("div", { class: `fig ${red ? "red" : ""}`, text: fig }), h("h3", { text: title }), h("p", { text: text })]);
    wrap.append(
      card(`${Math.round(100 * d.dsn_reduction_blx_vs_rule)}% fewer`, true, "severe-neutropenia days",
        `Bayesian LexTD3 averaged ${trim(a.BLX.dsn, 2)} severe days per case, compared with ${trim(a.RULE.dsn, 2)} for the optimized dosing rule (a descriptive reduction of ${trim(100 * d.dsn_reduction_blx_vs_rule, 1)}%).`),
      card(`${p3(d.viol_blx)} vs. ${p3(d.viol_rule)}`, false, "of all cases exceeded the 10-day budget",
        "Bayesian LexTD3 versus the optimized rule, across every evaluated case."),
      card(`${Math.round(100 * d.viol_sensitive_blx)}% vs. ${Math.round(100 * d.viol_sensitive_rule)}%`, false, "among toxicity-sensitive cases",
        `Share of simulated sensitive cases over the budget: ${trim(100 * d.viol_sensitive_blx, 2)}% with Bayesian LexTD3 versus ${trim(100 * d.viol_sensitive_rule, 2)}% with the optimized rule.`),
      card(`${tc3(d.tc_blx)} vs. ${tc3(d.tc_rule)}`, false, "The trade-off: less tumor control",
        `Bayesian LexTD3 achieved lower absolute tumor control than the optimized rule. Bayesian inference raised the mean score relative to LexTD3 (${tc3(d.tc_lxn)}), but superiority at matched toxicity was not established.`),
    );
    return wrap;
  }

  // ------------------------------------------------------------------------------------------ subgroups
  subgroupSection(s) {
    const sec = h("section", { class: "section", "aria-labelledby": "sg-h" });
    sec.append(h("h2", { id: "sg-h", text: "Patients who are susceptible vs. patients who tolerate treatment" }));
    sec.append(h("p", { class: "sub", text: `The groups are defined in simulation by a fixed reference schedule (100 mg/m² at every visit): susceptible cases had more than 10 severe-neutropenia days under it (${s.subgroup_sizes.sensitive} of ${s.subgroup_sizes.sensitive + s.subgroup_sizes.tolerant} patient-model configurations); tolerant cases stayed within the budget (${s.subgroup_sizes.tolerant}). These are simulation-defined groups, not clinical diagnoses.` }));
    const sw = h("div", { class: "seg sg-switch", role: "radiogroup", "aria-label": "Patient group" });
    const body = h("div");
    const ciT = h("label", { class: "toggle" }, [h("input", { type: "checkbox" }), "Show 95% intervals"]);
    const draw = () => {
      sw.innerHTML = "";
      for (const [k, lab] of [["sensitive", `Susceptible to neutropenia (${s.subgroup_sizes.sensitive})`], ["tolerant", `Tolerates treatment better (${s.subgroup_sizes.tolerant})`]]) {
        const b = h("button", { type: "button", role: "radio", "aria-checked": String(this.opts.subgroup === k), text: lab });
        b.addEventListener("click", () => { this.opts.subgroup = k; draw(); });
        sw.append(b);
      }
      body.innerHTML = "";
      const g = this.opts.subgroup;
      const rows = s.subgroups.filter((r) => r.subgroup === g);
      const order = ["BLX", "LXn", "BTD3", "TD3n", "TD3c", "RULE"];
      rows.sort((a, b) => order.indexOf(a.arm) - order.indexOf(b.arm));
      const label = Object.fromEntries(s.arms.map((a) => [a.id, a]));
      const metricsDef = [["tc", "Tumor control", tc3, null], ["dsn", "Mean severe-neutropenia days", (v) => trim(v, 2), null],
        g === "sensitive" ? ["viol_share", "Share over the 10-day budget", (v) => `${trim(100 * v, 1)}%`, 1] : ["cum_dose", "Cumulative dose, mg/m²", (v) => String(Math.round(v)), null]];
      const mult = h("div", { class: "multiples" });
      for (const [key, title, f] of metricsDef) {
        const box = h("div", {}, [h("h3", { text: title })]);
        const holder = h("div");
        box.append(holder);
        mult.append(box);
        const render = () => {
          const W = Math.max(240, Math.round(holder.getBoundingClientRect().width));
          holder.innerHTML = "";
          holder.append(this.smallBars(rows, key, f, label, W, ciT.querySelector("input").checked));
        };
        requestAnimationFrame(render);
        this.ro.push(onWidth(holder, render));
      }
      body.append(mult);
      const sens = (id) => rows.find((r) => r.arm === id);
      if (g === "sensitive") {
        body.append(h("p", { class: "chart-note", text: `For susceptible cases, our architecture made more conservative decisions: ${trim(100 * sens("BLX").viol_share, 1)}% of Bayesian LexTD3 cases exceeded the budget, against ${trim(100 * sens("RULE").viol_share, 1)}% for the optimized rule, at the cost of lower tumor control (${tc3(sens("BLX").tc)} vs. ${tc3(sens("RULE").tc)}).` }));
      } else {
        body.append(h("p", { class: "chart-note", text: `For tolerant cases, the optimized rule remains competitive: it gave more chemotherapy (${Math.round(sens("RULE").cum_dose)} vs. ${Math.round(sens("BLX").cum_dose)} mg/m²) and achieved greater tumor control (${tc3(sens("RULE").tc)} vs. ${tc3(sens("BLX").tc)}). Bayesian inference moved LexTD3 toward more treatment for these patients, but only slightly.` }));
      }
      body.append(h("p", { class: "chart-note", text: "These subgroup results are descriptive. They do not establish statistically superior personalization." }));
    };
    ciT.querySelector("input").addEventListener("change", draw);
    sec.append(h("div", { class: "toggles" }, [sw, ciT]), body);
    draw();
    return sec;
  }

  smallBars(rows, key, f, label, W, showCi) {
    const row = 30, mt = 4, mb = 22, labW = Math.min(150, Math.round(W * 0.42));
    const H = mt + mb + row * rows.length;
    const vals = rows.flatMap((r) => [r[key], showCi ? r[`${key}_hi`] : r[key]]);
    const lows = rows.flatMap((r) => [r[key], showCi ? r[`${key}_lo`] : r[key]]);
    const vmax = Math.max(...vals) * 1.05, vmin = Math.min(0, ...lows);
    const x = linear(vmin, vmax, labW + 8, W - 56);
    const S = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": rows.map((r) => `${label[r.arm].label} ${f(r[key])}`).join(", ") });
    svg("line", { x1: x(0), x2: x(0), y1: mt, y2: H - mb, stroke: "#C4C7CB" }, S);
    rows.forEach((r, i) => {
      const cy = mt + row * i + row / 2, a = label[r.arm];
      const col = r.arm === "BLX" ? C.blx : a.ours ? C.lx : C.gray;
      svg("text", { x: labW, y: cy + 4.5, "text-anchor": "end", "font-size": 13, "font-weight": a.ours ? 700 : 400, fill: C.text }, S).textContent = a.label;
      const x0 = x(0), x1 = x(r[key]), bh = 16;
      svg("rect", { x: Math.min(x0, x1), y: cy - bh / 2, width: Math.max(1, Math.abs(x1 - x0)), height: bh, rx: 3, fill: col }, S);
      let tx = Math.max(x0, x1) + 6;
      if (showCi) {
        const lo = r[`${key}_lo`], hi = r[`${key}_hi`];
        svg("line", { x1: x(lo), x2: x(hi), y1: cy, y2: cy, stroke: C.text, "stroke-width": 1.3 }, S);
        tx = Math.max(tx, x(hi) + 6);
      }
      svg("text", { x: tx, y: cy + 4.5, "font-size": 12.5, "font-weight": 700, fill: C.text }, S).textContent = f(r[key]);
    });
    return S;
  }

  // ------------------------------------------------------------------------------------------ statistics
  statsSection(s) {
    const sec = h("section", { class: "section", "aria-labelledby": "st-h" });
    sec.append(h("h2", { id: "st-h", text: "What the statistics say" }));
    const conf = s.contrasts.filter((c) => c.metric === "adj" && c.family === "confirmatory");
    const sec2 = s.contrasts.filter((c) => c.metric === "adj" && c.family === "secondary");
    const byC = Object.fromEntries(s.contrasts.filter((c) => c.metric === "adj").map((c) => [c.contrast, c]));
    const tn = s.toxicity_by_noise;
    const met = Object.entries(tn).filter(([, v]) => v.comparable_toxicity).map(([k]) => k);
    const notMet = Object.entries(tn).filter(([, v]) => !v.comparable_toxicity).map(([k]) => k);
    sec.append(h("ul", { class: "bullets" }, [
      h("li", { text: `The primary endpoint compares tumor control at matched toxicity: a strategy's tumor control minus what the optimized rule frontier achieved at the same mean severe-neutropenia days. None of the ${conf.length} pre-registered confirmatory superiority hypotheses was established.` }),
      h("li", { text: `In secondary comparisons, both Bayesian LexTD3 (${signed(byC["BLX-TD3n"].point, 3)}) and LexTD3 (${signed(byC["LXn-TD3n"].point, 3)}) were superior to noise-trained standard TD3 at matched toxicity.` }),
      h("li", { text: `LexTD3 was formally equivalent to the optimized rules within the pre-specified ±0.05 matched-toxicity margin (${signed(byC["LXn-RULE"].point, 3)}).` }),
      h("li", { text: `The comparable-toxicity criterion for Bayesian LexTD3 versus LexTD3 was met with ${met.map(noiseName).join(" and ")} measurement noise, but not with ${notMet.map(noiseName).join(" or ")} noise.` }),
    ]));
    const det = h("details", { class: "disclosure" }, [h("summary", {}, [h("span", { text: "Research details" }), h("span", { class: "sum-hint", text: "confirmatory tests, secondary contrasts, prediction error, definitions" })])]);
    const body = h("div", { class: "disclosure-body" });
    const g = h("div", { class: "details-grid" });
    const name = (id) => (s.arms.find((a) => a.id === id) || { label: id }).label;
    const ctable = (rows, title, note) => {
      const t = h("table", { class: "data-table compact" });
      t.innerHTML = `<thead><tr><th>Comparison</th><th>Adjusted tumor-control difference</th><th>Bootstrap interval</th><th>Seed-level interval</th><th>Decision</th></tr></thead><tbody>` +
        rows.map((c) => {
          const conf = c.family === "confirmatory";
          const [bl, bh, tl, th] = conf ? [c.boot_lo_adj, c.boot_hi_adj, c.t_lo_adj, c.t_hi_adj] : [c.boot_lo95, c.boot_hi95, c.t_lo95, c.t_hi95];
          return `<tr><td>${esc(name(c.x))} vs. ${esc(name(c.y))}</td><td>${signed(c.point, 3)}</td><td>${ci(bl, bh, (v) => signed(v, 3))}</td><td>${ci(tl, th, (v) => signed(v, 3))}</td><td class="call">${esc(cap(c.decision))}</td></tr>`;
        }).join("") + "</tbody>";
      return h("div", {}, [h("h3", { text: title }), h("div", { class: "table-wrap" }, [t]), h("p", { class: "chart-note", text: note })]);
    };
    g.append(ctable(conf, "Pre-registered confirmatory comparisons", "Bonferroni-adjusted (4 tests) 95% intervals. A call needs both the bootstrap and the seed-level interval to exclude zero."));
    g.append(ctable(sec2, "Secondary comparisons", "Unadjusted 95% intervals; secondary, not confirmatory. Equivalence means both equivalence intervals lie within ±0.05."));
    const nt = h("table", { class: "data-table compact" });
    nt.innerHTML = `<thead><tr><th>Measurement noise</th><th>Bayesian LexTD3 vs. LexTD3, adjusted</th><th>Decision</th><th>Comparable toxicity</th></tr></thead><tbody>` +
      ["medium", "clean", "low", "high"].map((k) => `<tr><td>${noiseName(k)}${k === "medium" ? '<span class="sub">primary</span>' : ""}</td><td>${signed(tn[k].blx_lxn_adj, 3)}</td><td class="call">${cap(tn[k].decision)}</td><td>${tn[k].comparable_toxicity ? "Met" : "Not met"}<span class="sub">severe-days upper bound ${signed(tn[k].dsn_upper, 2)} (margin +1.0)</span></td></tr>`).join("") + "</tbody>";
    g.append(h("div", {}, [h("h3", { text: "Bayesian LexTD3 vs. LexTD3 at each noise level" }), h("div", { class: "table-wrap" }, [nt]),
      h("p", { class: "chart-note", text: "Each noise level has its own rule frontier. Only medium noise is the primary, pre-registered setting." })]));
    const pe = h("div", {}, [h("h3", { text: "Does the Bayesian filter learn about each patient?" })]);
    const holder = h("div");
    pe.append(holder, h("p", { class: "chart-note", text: `${s.prediction_note} Better prediction within the simulation does not by itself show better clinical outcomes or statistically superior dosing.` }));
    g.append(pe);
    const defs = h("dl", { class: "defs" });
    for (const [t, d] of DEFS) defs.append(h("dt", { text: t }), h("dd", { text: d }));
    g.append(h("div", {}, [h("h3", { text: "Definitions" }), defs]));
    body.append(g);
    det.append(body);
    det.addEventListener("toggle", () => {
      if (!det.open || holder.firstChild) return;
      const render = () => { const W = Math.max(280, Math.round(holder.getBoundingClientRect().width)); holder.innerHTML = ""; holder.append(this.predChart(s, W)); };
      requestAnimationFrame(render);
      this.ro.push(onWidth(holder, render));
    });
    sec.append(det);
    return sec;
  }

  predChart(s, W) {
    const rows = s.prediction_error.filter((r) => r.subset.startsWith("course "));
    const courses = [...new Set(rows.map((r) => +r.subset.split(" ")[1]))];
    const H = 240, ml = 44, mr = 12, mt = 12, mb = 40;
    const x = linear(0.5, Math.max(...courses) + 0.5, ml, W - mr);
    const ymax = Math.ceil(Math.max(...rows.map((r) => r.rmse_hi)) * 5) / 5;
    const y = linear(0, ymax, H - mb, mt);
    const S = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": "Prediction error of the lowest neutrophil count by treatment course: " + rows.filter((r) => r.arm === "BLX").map((r) => `${r.subset} ${r.rmse_ln_nadir.toFixed(2)}`).join(", ") });
    const ax = svg("g", { class: "axis" }, S);
    for (let t = 0; t <= ymax + 1e-9; t += 0.4) {
      svg("line", { x1: ml, x2: W - mr, y1: y(t), y2: y(t), class: "gridline" }, ax);
      svg("text", { x: ml - 6, y: y(t) + 4, "text-anchor": "end" }, ax).textContent = t.toFixed(1);
    }
    for (const c of courses) svg("text", { x: x(c), y: H - mb + 16, "text-anchor": "middle" }, ax).textContent = String(c);
    svg("text", { x: ml + (W - ml - mr) / 2, y: H - 6, "text-anchor": "middle", "font-size": 12.5, fill: C.text2 }, S).textContent = "Treatment course (only the courses reported in the study)";
    const yl = svg("text", { transform: `translate(12 ${mt + (H - mt - mb) / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 12.5, fill: C.text2 }, S);
    yl.textContent = "Error (RMSE, log nadir)";
    for (const [arm, col, off, lab] of [["BLX", C.blx, -0.13, "Bayesian LexTD3"], ["BTD3", C.gray, 0.13, "Bayesian TD3"]]) {
      for (const r of rows.filter((q) => q.arm === arm)) {
        const c = +r.subset.split(" ")[1], cx = x(c + off);
        const g = svg("g", { class: "pt", tabindex: 0, role: "img", "aria-label": `${lab}, ${r.subset}: ${r.rmse_ln_nadir.toFixed(3)}` }, S);
        svg("line", { x1: cx, x2: cx, y1: y(r.rmse_lo), y2: y(r.rmse_hi), stroke: col, "stroke-width": 1.6 }, g);
        svg("circle", { cx, cy: y(r.rmse_ln_nadir), r: 6, fill: "#fff" }, g);
        svg("circle", { cx, cy: y(r.rmse_ln_nadir), r: 4.5, fill: col }, g);
        svg("circle", { cx, cy: y(r.rmse_ln_nadir), r: 12, fill: "transparent" }, g);
        bindTip(g, () => `<b>${lab}, ${esc(r.subset)}</b><br>RMSE ${r.rmse_ln_nadir.toFixed(3)} <span class="tt-muted">[${r.rmse_lo.toFixed(3)}, ${r.rmse_hi.toFixed(3)}]</span><br><span class="tt-muted">${r.n.toLocaleString("en-US")} predictions</span>`);
      }
    }
    const lg = svg("g", {}, S);
    [["Bayesian LexTD3", C.blx], ["Bayesian TD3", C.gray]].forEach(([t, col], i) => {
      svg("circle", { cx: W - mr - 130, cy: mt + 8 + i * 18, r: 4.5, fill: col }, lg);
      svg("text", { x: W - mr - 120, y: mt + 12 + i * 18, "font-size": 12.5, fill: C.text }, lg).textContent = t;
    });
    return S;
  }

  // ------------------------------------------------------------------------------------------ S21 forest
  forestSection(s) {
    const sec = h("section", { class: "section", "aria-labelledby": "fo-h" });
    sec.append(h("h2", { id: "fo-h", text: "LexTD3's advantage at similar toxicity" }));
    sec.append(h("p", { class: "sub", text: "Tumor control minus what tuned dosing rules achieved at the same mean severe-neutropenia days, compared with each method's own score. Positive values favor LexTD3. Exploratory analysis with a post hoc extended rule frontier; Bonferroni-adjusted 95% bootstrap intervals." }));
    const holder = h("div");
    sec.append(holder);
    sec.append(h("p", { class: "chart-note", text: s.matched_note + " A call of superior needed both the bootstrap and the seed-level adjusted interval to exclude zero." }));
    const name = Object.fromEntries(s.arms.map((a) => [a.id, a.label]));
    const draw = () => {
      const W = Math.max(300, Math.round(holder.getBoundingClientRect().width));
      const rows = s.matched_toxicity;
      const row = 40, mt = 8, mb = 36, labW = Math.min(260, Math.round(W * 0.38)), callW = W < 560 ? 0 : 230;
      const H = mt + mb + row * rows.length;
      const x = linear(-0.05, 0.25, labW + 10, W - callW - 16);
      const S = svg("svg", { viewBox: `0 0 ${W} ${H + (callW ? 0 : 0)}`, class: "chart", role: "group", "aria-label": "Matched-toxicity advantage of LexTD3 over each comparator." });
      const ax = svg("g", { class: "axis" }, S);
      for (let t = -0.05; t <= 0.25 + 1e-9; t += 0.05) {
        const tt = Math.round(t * 100) / 100;
        svg("line", { x1: x(tt), x2: x(tt), y1: mt, y2: H - mb, class: "gridline" }, ax);
        svg("text", { x: x(tt), y: H - mb + 16, "text-anchor": "middle" }, ax).textContent = tt === 0 ? "0" : signed(tt, 2);
      }
      svg("line", { x1: x(0), x2: x(0), y1: mt, y2: H - mb, stroke: C.grayDark, "stroke-width": 1.2 }, S);
      rows.forEach((r, i) => {
        const cy = mt + row * i + row / 2;
        const withheld = String(r.claim).startsWith("withheld");
        svg("text", { x: labW, y: cy + 4.5, "text-anchor": "end", "font-size": 13.5, fill: C.text }, S).textContent = `vs. ${name[r.comparator]}`;
        const g = svg("g", { class: "pt", tabindex: 0, role: "img",
          "aria-label": withheld ? `vs. ${name[r.comparator]}: not compared, outside the supported toxicity range` : `vs. ${name[r.comparator]}: ${signed(r.point, 3)}, ${r.decision}` }, S);
        let call;
        if (withheld) {
          svg("text", { x: x(0) + 8, y: cy + 4.5, "font-size": 13, fill: C.text2, "font-style": "italic", class: "halo" }, g).textContent = "Not compared: outside the supported toxicity range";
          call = "Withheld";
        } else {
          svg("line", { x1: x(r.boot_lo_adj), x2: x(r.boot_hi_adj), y1: cy, y2: cy, stroke: C.text, "stroke-width": 1.6 }, g);
          svg("circle", { cx: x(r.point), cy, r: 6.5, fill: "#fff" }, g);
          svg("circle", { cx: x(r.point), cy, r: 5, fill: r.decision === "superior" ? C.lx : "#fff", stroke: r.decision === "superior" ? C.lx : C.grayDark, "stroke-width": 2 }, g);
          call = r.decision === "superior" ? "Superior (exploratory)" : "Inconclusive";
        }
        svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, fill: "transparent" }, g);
        if (callW) svg("text", { x: W - callW, y: cy + 4.5, "font-size": 13.5, "font-weight": 700, fill: C.text }, S).textContent = withheld ? call : `${signed(r.point, 3)}  ${call}`;
        bindTip(g, () => withheld
          ? `<b>vs. ${esc(name[r.comparator])}</b><br>This method operated outside the extended frontier's supported toxicity range, so no matched-toxicity comparison is made.`
          : `<b>vs. ${esc(name[r.comparator])}</b><br>LexTD3 advantage ${signed(r.point, 3)}<br>Bootstrap ${ci(r.boot_lo_adj, r.boot_hi_adj, (v) => signed(v, 3))}<br>Seed-level ${ci(r.t_lo_adj, r.t_hi_adj, (v) => signed(v, 3))}<br>${esc(call)}${r.patients === 100 ? '<br><span class="tt-muted">100-patient subset</span>' : ""}`);
      });
      holder.innerHTML = "";
      holder.append(S);
    };
    requestAnimationFrame(draw);
    this.ro.push(onWidth(holder, draw));
    return sec;
  }
}

function noiseName(k) { return { medium: "medium", clean: "no (exact)", low: "low", high: "high" }[k] || k; }
function cap(s) { s = String(s || ""); return s.charAt(0).toUpperCase() + s.slice(1); }

const DEFS = [
  ["Tumor-control score", "TC = −ln(final SLD / initial SLD), where SLD is the sum of lesion diameters on day 189. Higher is better; zero means no net change and negative means net growth. It is not a survival probability or a percentage."],
  ["Severe-neutropenia days", "Cumulative simulated days with a true neutrophil count below 0.5 × 10⁹/L, counted in 6-hour steps over 189 days."],
  ["Research toxicity budget", "Ten cumulative severe-neutropenia days over the 189-day simulation. Exceeding it counts as a budget violation. It is a research budget, not an established clinical threshold."],
  ["Protocol hold", "Treatment is withheld when the measured pre-dose neutrophil count is below 1.5 × 10⁹/L. The next visit is seven days later; otherwise each administered dose starts a 21-day course. A request below 5 mg/m² also counts as a hold."],
  ["Matched-toxicity tumor control", "A strategy's tumor control minus the optimized rule frontier's tumor control at the same mean severe-neutropenia days. It rewards effectiveness at a given toxicity rather than simply giving more chemotherapy."],
  ["Seeds and cases", "Learned strategies were trained five times. Their results average every seed over every test case, so the evaluations are repeated over the same patients, not independent patients."],
];
