// Chart helpers shared by the results slides.
export interface Pt { x: number; y: number }

/** Clip a polyline (data units) to the box [x0, x1] x [y0, y1]; returns the visible runs. */
export function clipPolyline(pts: Pt[], x0: number, x1: number, y0: number, y1: number): Pt[][] {
  const runs: Pt[][] = []
  let cur: Pt[] = []
  const inside = (p: Pt) => p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i]; const b = pts[i + 1]
    // Liang-Barsky
    let t0 = 0; let t1 = 1
    const dx = b.x - a.x; const dy = b.y - a.y
    const p = [-dx, dx, -dy, dy]
    const q = [a.x - x0, x1 - a.x, a.y - y0, y1 - a.y]
    let ok = true
    for (let k = 0; k < 4; k++) {
      if (p[k] === 0) { if (q[k] < 0) { ok = false; break } continue }
      const r = q[k] / p[k]
      if (p[k] < 0) { if (r > t1) { ok = false; break } if (r > t0) t0 = r }
      else { if (r < t0) { ok = false; break } if (r < t1) t1 = r }
    }
    if (!ok) { if (cur.length) { runs.push(cur); cur = [] } continue }
    const s = { x: a.x + t0 * dx, y: a.y + t0 * dy }
    const e = { x: a.x + t1 * dx, y: a.y + t1 * dy }
    if (!cur.length) cur.push(s)
    cur.push(e)
    if (!inside(b)) { runs.push(cur); cur = [] }
  }
  if (cur.length) runs.push(cur)
  return runs
}

export function ticks(lo: number, hi: number, step: number): number[] {
  const out: number[] = []
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(6)))
  return out
}
