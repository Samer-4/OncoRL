<script setup lang="ts">
// Slide 7: reinforcement learning as one loop (illustration).
// Click 1: observe (blood tests, tumor scans, previous doses flow from the patient to the agent).
// Click 2: decide (the agent chooses a dose). Click 3: learn (the patient responds; feedback from the simulated
// outcome improves the agent during training; the loop repeats over thousands of simulated episodes).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import AgentFigure from './shared/AgentFigure.vue'
import Arrow from './shared/Arrow.vue'
import Icons from './shared/Icons.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const A = { x: 250, y: 252 }
const P = { x: 1030, y: 82, s: 0.88 }
const DECIDE = 'M352,196 Q640,30 924,196'
const OBSERVE = 'M924,326 Q640,486 352,306'
const OBS = [
  { kind: 'blood', text: 'blood counts' },
  { kind: 'scan', text: 'tumor scans' },
  { kind: 'doses', text: 'dose history, timing' },
] as const

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  const obs = one('.a-obs .ar') as SVGPathElement
  const dec = one('.a-dec .ar') as SVGPathElement
  // click 1: observe
  tl.to(q('.a-obs'), { opacity: 1, duration: 0.4 }, 's0')
  q('.tok').forEach((p, i) => along(tl, p, obs, T(tl, 's0', 0.3 + i * 0.3), 1.0))
  tl.to(q('.obs-lab'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's0', 0.5))
  tl.to(q('.obs-ic'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.35, stagger: 0.3 }, T(tl, 's0', 1.0))
  tl.to(q('.ag-glow'), { opacity: 1, duration: 0.25, yoyo: true, repeat: 1 }, T(tl, 's0', 1.6))
  tl.addLabel('s1')
  // click 2: decide
  tl.to(q('.a-dec'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.dec-lab'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's1', 0.2))
  q('.pk-dose').forEach((p, i) => along(tl, p, dec, T(tl, 's1', 0.5 + i * 0.18), 0.9))
  tl.to(q('.pf-haze'), { opacity: 0.14, duration: 0.5 }, T(tl, 's1', 1.3))
  tl.addLabel('s2')
  // click 3: learn
  tl.to(one('.pf-tumor-shape'), { scale: 0.72, transformOrigin: '50% 50%', duration: 1.0 }, 's2')
  tl.to(q('.pf-cell[data-i="2"] .pf-live, .pf-cell[data-i="9"] .pf-live'), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4, stagger: 0.15 }, T(tl, 's2', 0.2))
  tl.to(q('.pf-haze'), { opacity: 0, duration: 0.6 }, T(tl, 's2', 0.4))
  tl.to(q('.a-learn .ar-line'), { strokeDashoffset: 0, duration: 0.7, ease: 'power2.inOut' }, T(tl, 's2', 0.7))
  tl.to(q('.a-learn .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's2', 1.35))
  tl.to(q('.learn-lab'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's2', 0.8))
  tl.to(q('.ag-glow'), { opacity: 1, duration: 0.3, yoyo: true, repeat: 1 }, T(tl, 's2', 1.4))
  for (let k = 0; k < 3; k++) {
    along(tl, q('.loop-d')[0], dec, T(tl, 's2', 2.0 + k * 0.75), 0.4)
    along(tl, q('.loop-o')[0], obs, T(tl, 's2', 2.37 + k * 0.75), 0.4)
  }
  tl.to(q('.repeat'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's2', 2.2))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.a-obs, .a-dec, .tok, .pk-dose, .loop-d, .loop-o, .a-learn .ar-head'), { opacity: 0 })
    gsap.set(q('.obs-lab, .dec-lab, .learn-lab, .repeat'), { opacity: 0, y: 10 })
    gsap.set(q('.obs-ic'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
    gsap.set(q('.a-learn .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s07">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <AgentFigure :x="A.x" :y="A.y" :s="1.1" label="Dosing agent" />
      <PatientFigure :x="P.x" :y="P.y" :s="P.s" :seed="7" label="Environment" sub="simulated patient" />

      <!-- 1 observe: bottom arc, patient to agent -->
      <g class="a-obs">
        <path class="ar" :d="OBSERVE" fill="none" :stroke="C.ink2" stroke-width="4" stroke-linecap="round" />
        <path d="M342,300 l17,1 l-8,14 Z" :fill="C.ink2" />
      </g>
      <g class="obs-lab">
        <text x="640" y="444" text-anchor="middle" font-size="27" font-weight="700" class="t-ink">1 · Observation</text>
      </g>
      <g v-for="(o, i) in OBS" :key="o.kind" :transform="`translate(${500 + i * 140},492)`"><g class="obs-ic">
        <Icons :kind="o.kind" :s="0.72" />
        <text x="0" y="46" text-anchor="middle" font-size="17">{{ o.text }}</text>
      </g></g>
      <g v-for="(o, i) in OBS" :key="`t${o.kind}`" class="tok"><circle r="13" fill="#fff" :stroke="C.ink" stroke-width="2.5" /><circle r="5" :fill="[C.red, C.ink2, C.gold][i]" /></g>

      <!-- 2 decide: top arc, agent to patient -->
      <g class="a-dec">
        <path class="ar" :d="DECIDE" fill="none" :stroke="C.gold" stroke-width="5" stroke-linecap="round" />
        <path d="M934,204 l-18,-2 l9,-15 Z" :fill="C.gold" />
      </g>
      <g class="dec-lab">
        <text x="640" y="40" text-anchor="middle" font-size="27" font-weight="700" class="t-ink">2 · Action</text>
        <text x="640" y="70" text-anchor="middle" font-size="20">a continuous chemotherapy dose</text>
      </g>
      <circle v-for="i in 3" :key="`d${i}`" class="pk-dose" r="9" :fill="C.gold" />

      <!-- 3 learn: feedback through the middle -->
      <g class="a-learn"><Arrow :x1="880" :y1="262" :x2="372" :y2="262" :color="C.red" :width="4" :head="17" :drawable="true" /></g>
      <g class="learn-lab">
        <text x="626" y="222" text-anchor="middle" font-size="27" font-weight="700" :fill="C.red">3 · Feedback</text>
        <text x="626" y="300" text-anchor="middle" font-size="20" class="t-ink">tumor control and toxicity</text>
        <text x="626" y="326" text-anchor="middle" font-size="20" class="t-ink">from the simulated response</text>
      </g>
      <circle class="loop-d" r="8" :fill="C.gold" />
      <g class="loop-o"><circle r="9" fill="#fff" :stroke="C.ink" stroke-width="2.5" /></g>
    </svg>
    <div class="repeat"><b>Partially observable:</b> the agent never sees the patient's true biology. One decision per visit over a 189-day course.</div>
  </div>
</template>

<style scoped>
.s07 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.repeat { position: absolute; left: 40px; top: 404px; width: 400px; text-align: center; font-size: 19px; line-height: 1.3; color: var(--ink); }
.repeat b { color: var(--red); }
</style>
