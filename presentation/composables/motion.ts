import { gsap } from 'gsap'

/**
 * Move a small marker along an SVG path inside a step timeline, starting at numeric time `at` (seconds).
 * The marker's position is a pure function of the tween's progress, so seeking to any label is exact, and the marker is
 * visible only while it travels (a seek to a label never leaves it on screen). Hide markers in `init` with opacity 0.
 */
export function along(tl: gsap.core.Timeline, el: Element, path: SVGPathElement, at: number, dur = 0.9, ease = 'power1.inOut') {
  const L = path.getTotalLength()
  const pr = { p: 0 }
  const place = () => { const pt = path.getPointAtLength(pr.p * L); gsap.set(el, { x: pt.x, y: pt.y }) }
  tl.fromTo(pr, { p: 0 }, { p: 1, duration: dur, ease, immediateRender: false, onUpdate: place, onStart: place }, at + 0.01)
  tl.fromTo(el, { opacity: 0 }, { opacity: 1, duration: 0.08, immediateRender: false }, at + 0.01)
  tl.to(el, { opacity: 0, duration: 0.15 }, at + dur - 0.1)
}

/** Label time as a number, for offsets (never concatenate label strings such as `s1+=0.2` with more offsets). */
export const T = (tl: gsap.core.Timeline, label: string, off = 0) => tl.labels[label] + off
