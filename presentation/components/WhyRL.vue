<script setup lang="ts">
// Slide 4: why sequential decision-making (CONCEPTUAL illustration: two hypothetical dosing courses drawn from a toy
// model chosen only to show the shape of the argument; not simulator output, not data).
// Click 1: course A, an aggressive start: fast early shrinkage, a deep neutrophil dip, a hold and lower later doses.
// Click 2: course B, a moderate start: slower at first, no hold, ahead by the end. Click 3: what this means for RL.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linear } from '../utils/geom'

const root = ref<HTMLElement>()
const ph = reactive({ a: 0, b: 0 })
const END = 189
const X = linear(0, END, 124, 724)
const DOSE = { base: 104, h: 64 }
const tY = linear(0.35, 1.05, 286, 150)
const aY = linear(0, 3.4, 420, 326)
// toy courses (illustrative only)
const A = [[0, 100], [28, 70], [56, 70], [84, 60], [105, 60], [126, 60], [147, 60]] as const
const B = Array.from({ length: 8 }, (_, i) => [21 * i, 72] as const)
const HOLD_A = 21
const bump = (t: number) => (t <= 0 ? 0 : (t / 8) * Math.exp(1 - t / 8))
const anc = (t: number, ds: readonly (readonly [number, number])[]) => Math.max(0.12, ds.reduce((v, [td, d]) => v * (1 - (d / 100) ** 1.6 * bump(t - td)), 3.0))
function tumor(ds: readonly (readonly [number, number])[]) {
  let s = 1; let e = 0
  const dd = new Map(ds.map(([t, d]) => [t, d]))
  const out: number[] = []
  for (let t = 0; t <= END; t++) {
    e += (dd.get(t) ?? 0) / 100
    out.push(s)
    s *= Math.exp(0.005 - 0.12 * e * Math.exp(-0.008 * t))
    e *= Math.exp(-0.25)
  }
  return out
}
const TA = tumor(A); const TB = tumor(B)
const days = Array.from({ length: END + 1 }, (_, t) => t)
const path = (f: (t: number) => number, upTo: number) => days.filter(t => t <= upTo).map((t, i) => `${i ? 'L' : 'M'}${X(t).toFixed(1)},${f(t).toFixed(1)}`).join('')
const tumA = computed(() => path(t => tY(TA[t]), ph.a))
const tumB = computed(() => path(t => tY(TB[t]), ph.b))
const ancA = computed(() => path(t => aY(anc(t, A)), ph.a))
const ancB = computed(() => path(t => aY(anc(t, B)), ph.b))
const grow = (d: number, p: number) => Math.max(0, Math.min(1, (p - d) / 2))

useSteps(root, (tl, q) => {
  tl.to(q('.leg-a'), { opacity: 1, duration: 0.3 }, 's0')
  tl.to(ph, { a: END, duration: 2.8, ease: 'none' }, T(tl, 's0', 0.2))
  tl.to(q('.ann-a'), { opacity: 1, duration: 0.35, stagger: 0.5 }, T(tl, 's0', 0.7))
  tl.addLabel('s1')
  tl.to(q('.leg-b'), { opacity: 1, duration: 0.3 }, 's1')
  tl.to(ph, { b: END, duration: 2.8, ease: 'none' }, T(tl, 's1', 0.2))
  tl.to(q('.ann-b'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.6 }, T(tl, 's1', 1.0))
  tl.addLabel('s2')
  tl.to(q('.msg'), { opacity: 1, y: 0, duration: 0.5 }, 's2')
  tl.to(q('.why li'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, T(tl, 's2', 0.4))
  tl.to(q('.cav'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 1.5))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.leg-a, .leg-b, .ann-a, .cav'), { opacity: 0 })
    gsap.set(q('.ann-b, .msg, .why li'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-why">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- lanes -->
      <text :x="X(0)" y="20" font-size="18" font-weight="700" :fill="C.gold">Dose given</text>
      <line :x1="X(0)" :x2="X(END)" :y1="DOSE.base" :y2="DOSE.base" :stroke="C.ink2" stroke-width="1.5" />
      <text :x="X(0)" y="142" font-size="18" font-weight="700" :fill="C.red">Tumor size</text>
      <line :x1="X(0)" :x2="X(END)" :y1="tY(1)" :y2="tY(1)" :stroke="C.grayLight" stroke-width="2" stroke-dasharray="5 5" />
      <text :x="X(END)" :y="tY(1) - 6" text-anchor="end" font-size="13">starting size</text>
      <text :x="X(0)" y="316" font-size="18" font-weight="700" :fill="C.blue">Neutrophils</text>
      <rect :x="X(0)" :y="aY(0.5)" :width="X(END) - X(0)" :height="aY(0) - aY(0.5)" :fill="C.redLight" />
      <text :x="X(END) - 4" :y="aY(0) - 4" text-anchor="end" font-size="13" font-weight="700" :fill="C.redDark">severe</text>
      <line :x1="X(0)" :x2="X(END)" :y1="aY(0)" :y2="aY(0)" :stroke="C.ink2" stroke-width="1.5" />
      <g v-for="d in [0, 21, 42, 63, 84, 105, 126, 147, 168, 189]" :key="d">
        <line :x1="X(d)" :x2="X(d)" :y1="aY(0)" :y2="aY(0) + 5" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="X(d)" :y="aY(0) + 22" text-anchor="middle" font-size="13" class="num">{{ d }}</text>
      </g>
      <text :x="X(END)" :y="aY(0) + 42" text-anchor="end" font-size="14">treatment day</text>

      <!-- legend -->
      <g class="leg-a"><rect x="470" y="8" width="16" height="16" rx="3" :fill="C.ink" /><text x="494" y="22" font-size="16" font-weight="700" class="t-ink">A · aggressive start</text></g>
      <g class="leg-b"><rect x="470" y="32" width="16" height="16" rx="3" :fill="C.gold" /><text x="494" y="46" font-size="16" font-weight="700" :fill="C.gold">B · moderate start</text></g>

      <!-- course B (drawn underneath) -->
      <rect v-for="[d, v] in B" :key="`b${d}`" :x="X(d) + 1" :y="DOSE.base - DOSE.h * v / 100 * grow(d, ph.b)" width="11" :height="DOSE.h * v / 100 * grow(d, ph.b)" rx="2" :fill="C.gold" />
      <path :d="tumB" fill="none" :stroke="C.gold" stroke-width="4" stroke-linejoin="round" />
      <path :d="ancB" fill="none" :stroke="C.gold" stroke-width="3" stroke-linejoin="round" />
      <!-- course A -->
      <rect v-for="[d, v] in A" :key="`a${d}`" :x="X(d) - 12" :y="DOSE.base - DOSE.h * v / 100 * grow(d, ph.a)" width="11" :height="DOSE.h * v / 100 * grow(d, ph.a)" rx="2" :fill="C.ink" />
      <path :d="tumA" fill="none" :stroke="C.ink" stroke-width="4" stroke-linejoin="round" />
      <path :d="ancA" fill="none" :stroke="C.ink" stroke-width="3" stroke-linejoin="round" />

      <!-- annotations of course A (click 1) -->
      <g class="ann-a">
        <text :x="X(9) + 8" :y="aY(0.3) + 2" font-size="15" font-weight="700" :fill="C.redDark" class="halo">deep dip: severe neutropenia</text>
      </g>
      <g class="ann-a">
        <path :d="`M${X(HOLD_A) - 7},${DOSE.base - 16} l14,14 M${X(HOLD_A) + 7},${DOSE.base - 16} l-14,14`" :stroke="C.ink" stroke-width="3" stroke-linecap="round" />
        <text :x="X(HOLD_A) + 12" :y="DOSE.base + 16" font-size="13.5" font-weight="700" class="t-ink halo">hold: count still low on day 21</text>
      </g>
      <!-- the comparison (click 2) -->
      <g class="ann-b">
        <line :x1="X(21)" :x2="X(21)" :y1="tY(TA[21])" :y2="tY(TB[21])" :stroke="C.ink2" stroke-width="2" />
        <text :x="X(21) + 8" :y="tY(TB[21]) + 22" font-size="14" font-weight="700" class="t-ink halo">day 21: A ahead</text>
      </g>
      <g class="ann-b">
        <line :x1="X(END)" :x2="X(END)" :y1="tY(TA[END])" :y2="tY(TB[END])" :stroke="C.gold" stroke-width="3" />
        <text :x="X(END) - 8" :y="tY(TB[END]) + 22" text-anchor="end" font-size="14" font-weight="700" :fill="C.gold" class="halo">day 189: B ahead</text>
      </g>
    </svg>

    <div class="msg">The best immediate decision is not always the best long-term decision.</div>
    <ul class="why">
      <li><b>Sequential:</b> each dose changes the state the next decision faces</li>
      <li><b>Delayed:</b> neutrophils fall days later; the tumor responds over months</li>
      <li><b>No labels:</b> nobody observes the optimal dose to imitate</li>
      <li><b>So:</b> explore strategies in simulation and optimize the long-term outcome of the whole course</li>
    </ul>
    <div class="cav">Supervised learning would need labels of the optimal dose sequence. Fixed or rule-based dosing follows preset adjustments. RL is not inherently better; it fits the sequential structure.</div>
  </div>
</template>

<style scoped>
.s-why { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.msg { position: absolute; left: 790px; top: 6px; width: 434px; font-size: 28px; line-height: 1.18; font-weight: 700; color: var(--red); }
.why { position: absolute; left: 790px; top: 150px; width: 434px; margin: 0; padding: 0; list-style: none; }
.why li { font-size: 19px; line-height: 1.3; color: var(--ink); border-left: 4px solid var(--gray-light); padding: 2px 0 2px 12px; margin-bottom: 14px; }
.why li:last-child { border-color: var(--red); }
.why b { color: var(--ink); }
.cav { position: absolute; left: 790px; top: 448px; width: 434px; font-size: 15.5px; line-height: 1.35; color: var(--ink2); }
</style>
