<script setup lang="ts">
// Slide 8: the two ideas behind our final agent, then its name (illustration; the actual belief values for the demo
// patient and the training objective are in backup slides).
// Click 1: TD3 as the foundation. Click 2: Bayesian filtering for the hidden biology (candidate patients reweighted).
// Click 3: lexicographic training for the competing goals. When predicted toxicity is excessive, priority moves to toxicity.
// Click 4: the name, built from the two ideas.
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { blobPath, range } from '../utils/geom'
import AgentFigure from './shared/AgentFigure.vue'
import Icons from './shared/Icons.vue'
import MiniPatient from './shared/MiniPatient.vue'

const root = ref<HTMLElement>()
const W = reactive<Record<string, number>>({ w0: 1, w1: 1, w2: 1, w3: 1, w4: 1, w5: 1, w6: 1, lvl: 0.3, done: 0 })
const w = (j: number) => W[`w${j}`]
// candidate patients from less to more sensitive to the drug's effect on neutrophils (more neutrophils lost)
const CANDS = range(7).map(j => ({ x: 120 + j * 72, cells: range(4).map(c => c < 4 - Math.round(j * 0.55)), seed: 4 + j * 5 }))
const UPDATES = [
  [0.35, 0.5, 0.7, 0.9, 1, 1, 0.95],
  [0.08, 0.15, 0.3, 0.55, 0.85, 1, 0.9],
  [0.02, 0.04, 0.08, 0.2, 0.55, 1, 0.75],
]
const BAR = { y: 352, h: 46 }
const G = { x0: 700, x1: 1188, y: 352, budget: 0.62 }

useSteps(root, (tl, q) => {
  // click 1: TD3 as the foundation
  tl.to(q('.td3'), { opacity: 1, x: 0, duration: 0.5 }, 's0')
  tl.to(q('.ag-glow'), { opacity: 1, duration: 0.3, yoyo: true, repeat: 1 }, T(tl, 's0', 0.3))
  tl.addLabel('s1')
  // click 2: hidden patient biology -> Bayesian filtering
  tl.to(q('.ph-1'), { opacity: 0, duration: 0.3 }, 's1')
  tl.to(q('.pn-1'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.cand'), { opacity: 1, y: 0, duration: 0.35, stagger: 0.06 }, T(tl, 's1', 0.3))
  UPDATES.forEach((u, k) => {
    const at = T(tl, 's1', 1.1 + k * 0.85)
    tl.to(q(`.bt-${k}`), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.3, ease: 'back.out(2)' }, at)
    tl.to(W, { ...Object.fromEntries(u.map((v, j) => [`w${j}`, v])), duration: 0.55, ease: 'power2.inOut' }, at + 0.25)
  })
  tl.to(q('.est'), { opacity: 1, duration: 0.4 }, T(tl, 's1', 3.6))
  tl.to(W, { done: 1, duration: 0.3 }, T(tl, 's1', 3.6))
  tl.addLabel('s2')
  // click 3: competing objectives -> lexicographic training
  tl.to(q('.ph-2'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.pn-2'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(W, { lvl: 0.86, duration: 1.4, ease: 'power1.inOut' }, T(tl, 's2', 0.7))
  const flip = T(tl, 's2', 0.7 + 1.4 * 0.55)
  tl.to(q('.ob-t rect'), { attr: { stroke: C.grayLight, 'stroke-width': 2.5 }, duration: 0.3 }, flip)
  tl.to(q('.ob-t .ob-txt'), { opacity: 0.45, duration: 0.3 }, flip)
  tl.to(q('.ob-x rect'), { attr: { stroke: C.red, 'stroke-width': 4, fill: C.redLight }, duration: 0.3 }, flip)
  tl.to(q('.pill'), { x: 270, duration: 0.45, ease: 'power2.inOut' }, flip)
  tl.to(q('.cap-2'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 2.3))
  tl.addLabel('s3')
  // click 4: the name
  tl.to(q('.word'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.3, ease: 'power3.out' }, 's3')
  tl.to(q('.ag-glow'), { opacity: 1, duration: 0.3, yoyo: true, repeat: 1 }, T(tl, 's3', 1.0))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.pn-1, .pn-2, .est, .cap-2'), { opacity: 0 })
    gsap.set(q('.cand'), { opacity: 0, y: 8 })
    gsap.set(q('.bt'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.pill'), { x: 0 })
    gsap.set(q('.word'), { opacity: 0, y: 12 })
    gsap.set(q('.td3'), { opacity: 0, x: -12 })
  },
})
</script>

<template>
  <div ref="root" class="s08">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <AgentFigure :x="640" :y="78" :s="0.6" />
      <path d="M590,124 Q470,140 336,160 M690,124 Q810,140 944,160" fill="none" :stroke="C.grayLight" stroke-width="3" />

      <!-- placeholders (before the clicks) -->
      <g v-for="k in [1, 2]" :key="`ph${k}`" :class="`ph-${k}`">
        <rect :x="k === 1 ? 56 : 664" y="160" width="560" height="280" rx="20" fill="#fff" :stroke="C.grayLight" stroke-width="2.5" stroke-dasharray="8 7" />
        <text :x="k === 1 ? 336 : 944" y="326" text-anchor="middle" font-size="84" font-weight="700" :fill="C.grayLight">{{ k }}</text>
      </g>

      <!-- ============ idea 1: Bayesian inference ============ -->
      <g class="pn-1">
        <rect x="56" y="160" width="560" height="280" rx="20" fill="#fff" :stroke="C.red" stroke-width="2.5" />
        <text x="84" y="200" font-size="24" font-weight="700" :fill="C.red">Hidden biology → Bayesian filtering</text>
        <line x1="96" x2="576" :y1="BAR.y + 4" :y2="BAR.y + 4" :stroke="C.ink2" stroke-width="2" />
        <text x="96" :y="BAR.y + 28" font-size="16">less sensitive</text>
        <text x="576" :y="BAR.y + 28" font-size="16" text-anchor="end">more sensitive</text>
        <text x="84" y="420" font-size="17" class="t-ink">new blood tests</text>
        <g v-for="k in 3" :key="`bt${k}`" :class="`bt bt-${k - 1}`"><Icons kind="blood" :x="230 + (k - 1) * 34" :y="414" :s="0.62" /></g>
        <g class="est"><text x="596" y="420" font-size="18" font-weight="700" text-anchor="end" :fill="C.red">→ updated estimate</text></g>
      </g>
      <g v-for="(c, j) in CANDS" :key="`c${j}`" class="cand">
        <g :opacity="0.18 + 0.82 * w(j)">
          <MiniPatient :x="c.x" :y="226" :s="0.8" :cells="c.cells" :seed="c.seed" />
        </g>
        <rect :x="c.x - 15" :y="BAR.y - BAR.h * w(j)" width="30" :height="Math.max(1, BAR.h * w(j))" rx="4" :fill="W.done > 0.5 && w(j) >= 0.75 ? C.red : C.gray" />
      </g>

      <!-- ============ idea 2: lexicographic priority ============ -->
      <g class="pn-2">
        <rect x="664" y="160" width="560" height="280" rx="20" fill="#fff" :stroke="C.red" stroke-width="2.5" />
        <text x="692" y="200" font-size="24" font-weight="700" :fill="C.red">Competing goals → Lexicographic training</text>
        <g class="ob-t">
          <rect x="684" y="226" width="254" height="68" rx="16" fill="#fff" :stroke="C.ink" stroke-width="3" />
          <g class="ob-txt">
            <g transform="translate(716,260)"><path :d="blobPath(14, 5)" :fill="C.red" /></g>
            <text x="742" y="267" font-size="21" font-weight="700" class="t-ink">Control the tumor</text>
          </g>
        </g>
        <g class="ob-x">
          <rect x="954" y="226" width="254" height="68" rx="16" fill="#fff" :stroke="C.grayLight" stroke-width="2.5" />
          <Icons kind="shield" :x="990" :y="260" :s="0.72" />
          <text x="1018" y="267" font-size="21" font-weight="700" class="t-ink">Reduce toxicity</text>
        </g>
        <g class="pill">
          <rect x="848" y="212" width="80" height="26" rx="13" :fill="C.red" />
          <text x="888" y="230" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">PRIORITY</text>
        </g>
        <text :x="G.x0" :y="G.y - 18" font-size="17" class="t-ink">Predicted toxicity</text>
        <text :x="G.x1" :y="G.y - 18" font-size="17" text-anchor="end" :fill="C.redDark" font-weight="700">excessive</text>
        <rect :x="G.x0" :y="G.y" :width="G.x1 - G.x0" height="18" rx="9" :fill="C.grayLight" />
        <rect :x="G.x0 + (G.x1 - G.x0) * G.budget" :y="G.y" :width="(G.x1 - G.x0) * (1 - G.budget)" height="18" rx="0" :fill="C.redLight" />
        <rect :x="G.x0" :y="G.y + 3" :width="(G.x1 - G.x0) * W.lvl" height="12" rx="6" :fill="W.lvl > G.budget ? C.red : C.ink2" />
        <line :x1="G.x0 + (G.x1 - G.x0) * G.budget" :x2="G.x0 + (G.x1 - G.x0) * G.budget" :y1="G.y - 6" :y2="G.y + 24" :stroke="C.red" stroke-width="3" />
        <g class="cap-2"><text x="692" y="420" font-size="18">Shapes training only; not a safety rule at evaluation</text></g>
      </g>
    </svg>

    <div class="td3">
      <div class="td3-t">Foundation: TD3</div>
      <div class="td3-s">continuous dose · off-policy actor-critic for continuous control · learns long-term value</div>
    </div>
    <div class="name">
      <div class="word"><b>Bayesian</b><span>understands the patient</span></div>
      <div class="word"><b>Lexicographic</b><span>prioritizes toxicity</span></div>
      <div class="word"><b>TD3</b><span>the learning method</span></div>
    </div>
  </div>
</template>

<style scoped>
.s08 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.td3 { position: absolute; left: 720px; top: 30px; width: 504px; }
.td3-t { font-size: 26px; font-weight: 700; color: var(--ink); }
.td3-s { font-size: 17px; line-height: 1.3; color: var(--ink2); margin-top: 2px; }
.name { position: absolute; left: 0; right: 0; top: 456px; display: flex; justify-content: center; gap: 26px; }
.word { display: flex; flex-direction: column; align-items: center; }
.word b { font-size: 46px; line-height: 1.05; font-weight: 700; color: var(--red); }
.word span { font-size: 17px; color: var(--ink2); margin-top: 4px; }
</style>
