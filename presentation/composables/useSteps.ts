import { useSlideContext } from '@slidev/client'
import { gsap } from 'gsap'
import { MotionPathPlugin } from 'gsap/MotionPathPlugin'
import { onBeforeUnmount, onMounted, watch } from 'vue'
import type { Ref } from 'vue'

gsap.registerPlugin(MotionPathPlugin)

/**
 * Bind a paused GSAP timeline to Slidev's click counter, so every animation is a pure function of the click state.
 *
 * `build(tl, q)` receives a paused timeline with the label `s0` at time 0. It adds the tweens of click 1, calls
 * `tl.addLabel('s1')`, adds the tweens of click 2, calls `tl.addLabel('s2')`, and so on. The slide frontmatter
 * `clicks:` must equal the number of labels after `s0` (checked in development).
 *
 *   - one click forward plays that step at its natural speed;
 *   - one click back plays it in reverse, capped so going back stays quick;
 *   - any jump (arriving from the next slide, overview, goto, presenter preview, export, reload with ?clicks=n,
 *     reduced-motion preference) seeks straight to the end state without animating.
 *
 * Rules that keep this deterministic: set initial states in `init` with gsap.set; use only .to/.fromTo/.set in the
 * timeline; measure layout before building, never inside tween callbacks. Everything is created in a gsap.context
 * scoped to `root` and reverted on unmount.
 */
export function useSteps(
  root: Ref<Element | null | undefined>,
  build: (tl: gsap.core.Timeline, q: (sel: string) => Element[]) => void,
  opts: { init?: (q: (sel: string) => Element[]) => void; reverseCap?: number } = {},
) {
  const { $clicks, $renderContext, $page, $nav, $frontmatter } = useSlideContext()
  let tl: gsap.core.Timeline | null = null
  let ctx: gsap.Context | null = null
  let tween: gsap.core.Tween | null = null
  let steps = 0
  let stop: (() => void) | null = null
  const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

  const live = () =>
    ($renderContext.value === 'slide' || $renderContext.value === 'presenter')
    && $page.value === $nav.value.currentSlideNo

  function go(n: number, animate: boolean) {
    if (!tl)
      return
    tween?.kill()
    tween = null
    const to = tl.labels[`s${Math.max(0, Math.min(n, steps))}`]
    if (!animate || reduce) {
      tl.pause()
      tl.seek(to, false)
      return
    }
    const from = tl.time()
    const dist = Math.abs(to - from)
    if (dist < 1e-4)
      return
    // window.__oncorlAnimating counts running step animations (the automated check waits for it to reach 0)
    const w = typeof window !== 'undefined' ? (window as any) : {}
    w.__oncorlAnimating = (w.__oncorlAnimating || 0) + 1
    let done = false
    const finish = () => { if (!done) { done = true; w.__oncorlAnimating = Math.max(0, (w.__oncorlAnimating || 1) - 1) } }
    tween = tl.tweenTo(to, { duration: to < from ? Math.min(dist, opts.reverseCap ?? 0.7) : dist, ease: 'none', onComplete: finish, onInterrupt: finish })
  }

  onMounted(async () => {
    if (typeof document !== 'undefined' && document.fonts?.ready)
      await document.fonts.ready
    const el = root.value
    if (!el)
      return
    const q = (sel: string) => Array.from(el.querySelectorAll(sel))
    ctx = gsap.context(() => {
      opts.init?.(q)
      tl = gsap.timeline({ paused: true, defaults: { duration: 0.6, ease: 'power2.inOut' } })
      tl.addLabel('s0', 0)
      build(tl, q)
    }, el)
    steps = Object.keys(tl!.labels).filter(k => /^s\d+$/.test(k)).length - 1
    const declared = Number($frontmatter.value?.clicks ?? -1)
    if (import.meta.env.DEV && declared >= 0 && declared !== steps)
      console.warn(`[useSteps] slide ${$page.value}: frontmatter clicks ${declared} but timeline has ${steps} steps`)
    if (typeof window !== 'undefined') {
      const w = window as any
      w.__oncorlSteps = w.__oncorlSteps || {}
      w.__oncorlSteps[$page.value] = steps
    }
    go($clicks.value, false)
    stop = watch($clicks, (n, o) => go(n, live() && Math.abs(n - (o ?? 0)) === 1))
  })

  onBeforeUnmount(() => {
    stop?.()
    tween?.kill()
    ctx?.revert()
  })
}
