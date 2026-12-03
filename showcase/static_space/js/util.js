// Small shared helpers: SVG construction, scales, formatting, tooltip. No dependencies.
export const SVGNS = "http://www.w3.org/2000/svg";

export function svg(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export function h(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of [].concat(children)) if (c !== null && c !== undefined) e.append(c);
  return e;
}

export const linear = (d0, d1, r0, r1) => {
  const f = (x) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
  f.inv = (y) => d0 + ((y - r0) / (r1 - r0)) * (d1 - d0);
  return f;
};

export const logScale = (d0, d1, r0, r1) => {
  const l0 = Math.log(d0), l1 = Math.log(d1);
  const f = (x) => r0 + ((Math.log(Math.max(x, d0 * 1e-3)) - l0) / (l1 - l0)) * (r1 - r0);
  f.inv = (y) => Math.exp(l0 + ((y - r0) / (r1 - r0)) * (l1 - l0));
  return f;
};

/** Trim a number to at most `d` decimals without trailing zeros (3.75, 4.5, 12). */
export function trim(x, d = 2) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "n/a";
  const s = x.toFixed(d);
  return s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s;
}

export const pct = (x, d = 1) => `${trim(100 * x, d)}%`;
export const fixed = (x, d) => (x === null || x === undefined || !Number.isFinite(x) ? "n/a" : x.toFixed(d));
export const minus = (s) => String(s).replace(/^-/, "−");
export const signed = (x, d = 3) => {
  const zero = Number(Math.abs(x).toFixed(d)) === 0; // values that round to 0 carry no sign
  return (zero ? "" : x > 0 ? "+" : "−") + Math.abs(x).toFixed(d);
};

// ------------------------------------------------------------------------------------------ tooltip
let tipEl = null;
export function tooltip() {
  if (!tipEl) tipEl = document.getElementById("tooltip");
  return tipEl;
}
export function showTip(html, x, y) {
  const t = tooltip();
  t.innerHTML = html;
  t.hidden = false;
  const r = t.getBoundingClientRect();
  const vw = document.documentElement.clientWidth, vh = window.innerHeight;
  let left = x + 14, top = y + 14;
  if (left + r.width > vw - 8) left = Math.max(8, x - r.width - 14);
  if (top + r.height > vh - 8) top = Math.max(8, y - r.height - 14);
  t.style.left = `${left}px`;
  t.style.top = `${top}px`;
}
export function hideTip() { if (tooltip()) tooltip().hidden = true; }

/** Hover, keyboard focus and tap all show the same tooltip for an SVG mark. */
export function bindTip(el, htmlFn) {
  el.addEventListener("pointerenter", (e) => showTip(htmlFn(), e.clientX, e.clientY));
  el.addEventListener("pointermove", (e) => showTip(htmlFn(), e.clientX, e.clientY));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", () => {
    const r = el.getBoundingClientRect();
    showTip(htmlFn(), r.left + r.width / 2, r.top + r.height / 2);
  });
  el.addEventListener("blur", hideTip);
  el.addEventListener("click", (e) => { e.stopPropagation(); showTip(htmlFn(), e.clientX, e.clientY); });
}
document.addEventListener("click", hideTip);
document.addEventListener("scroll", hideTip, { passive: true });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/** Observe an element's content width; call fn(width) when it changes by at least 2 px. */
export function onWidth(el, fn) {
  let last = -1;
  const ro = new ResizeObserver((entries) => {
    const w = Math.round(entries[0].contentRect.width);
    if (w > 0 && Math.abs(w - last) >= 2) { last = w; fn(w); }
  });
  ro.observe(el);
  return ro;
}
