// Geometry helpers for the illustrations and charts. Deterministic: the same input always draws the same shape.

export const linear = (d0: number, d1: number, r0: number, r1: number) => {
  const f = (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0)
  f.inv = (y: number) => d0 + ((y - r0) / (r1 - r0)) * (d1 - d0)
  return f
}

/** Small deterministic PRNG (LCG) so illustrations are identical on every load. */
export function rng(seed: number) {
  let s = seed >>> 0
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296)
}

/** Smooth closed path through points (Catmull-Rom converted to cubic Bezier). */
export function closedSmooth(pts: [number, number][]): string {
  const n = pts.length
  let d = `M${pts[0][0].toFixed(2)},${pts[0][1].toFixed(2)}`
  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n]; const p1 = pts[i]; const p2 = pts[(i + 1) % n]; const p3 = pts[(i + 2) % n]
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6]
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6]
    d += `C${c1[0].toFixed(2)},${c1[1].toFixed(2)} ${c2[0].toFixed(2)},${c2[1].toFixed(2)} ${p2[0].toFixed(2)},${p2[1].toFixed(2)}`
  }
  return `${d}Z`
}

/** Open smooth path through points. */
export function smooth(pts: [number, number][]): string {
  const n = pts.length
  let d = `M${pts[0][0].toFixed(2)},${pts[0][1].toFixed(2)}`
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)]; const p1 = pts[i]; const p2 = pts[i + 1]; const p3 = pts[Math.min(n - 1, i + 2)]
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6]
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6]
    d += `C${c1[0].toFixed(2)},${c1[1].toFixed(2)} ${c2[0].toFixed(2)},${c2[1].toFixed(2)} ${p2[0].toFixed(2)},${p2[1].toFixed(2)}`
  }
  return d
}

/** Irregular tumour outline of radius about r, centred on (0, 0). */
export function blobPath(r: number, seed = 7, lumps = 9): string {
  const rand = rng(seed)
  const pts: [number, number][] = []
  for (let i = 0; i < lumps; i++) {
    const a = (i / lumps) * Math.PI * 2
    const k = 0.84 + rand() * 0.3
    pts.push([Math.cos(a) * r * k, Math.sin(a) * r * k])
  }
  return closedSmooth(pts)
}

/** Polyline path for sampled function values. */
export function linePath(xs: number[], ys: number[]): string {
  return xs.map((x, i) => `${i ? 'L' : 'M'}${x.toFixed(2)},${ys[i].toFixed(2)}`).join('')
}

export const range = (n: number) => Array.from({ length: n }, (_, i) => i)
export const logistic = (x: number, mid: number, w: number) => 1 / (1 + Math.exp((x - mid) / w))
