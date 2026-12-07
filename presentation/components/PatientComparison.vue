<script setup lang="ts">
// Slide 1: two patients, the same dose, different outcomes. Conceptual illustration, not measured results.
// Click 1: the same dose flows into both patients. Click 2: Patient A's tumour shrinks, neutrophils mostly kept.
// Click 3: Patient B loses most neutrophils (tumour responds too). Click 4: the research question.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import PatientFigure from './shared/PatientFigure.vue'
import IVBag from './shared/IVBag.vue'

const root = ref<HTMLElement>()
const A = { x: 300, y: 92 }
const B = { x: 980, y: 92 }
// cells lost (indices into the 12-cell capsule), chosen to look scattered
const LOST_A = [3, 10]
const LOST_B = [0, 1, 2, 4, 5, 6, 7, 8, 9, 11]

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // ---- click 1: same dose, both patients at once
  tl.to(q('.same-dose'), { opacity: 1, y: 0, duration: 0.45, ease: 'power2.out' }, 's0')
  for (const side of ['a', 'b']) {
    const tube = one(`.p-${side} .iv-tube`)
    q(`.p-${side} .drug-p`).forEach((p, i) => {
      tl.set(p, { opacity: 1 }, `s0+=${0.25 + i * 0.12}`)
      tl.to(p, { motionPath: { path: tube as SVGPathElement, align: tube as SVGPathElement, alignOrigin: [0.5, 0.5] }, duration: 1.0, ease: 'power1.in' }, `s0+=${0.25 + i * 0.12}`)
      tl.to(p, { opacity: 0, duration: 0.2 }, `s0+=${1.15 + i * 0.12}`)
    })
    tl.to(q(`.p-${side} .pf-haze`), { opacity: 0.09, duration: 0.8 }, 's0+=1.0')
  }
  tl.addLabel('s1')
  // ---- click 2: Patient A responds and tolerates
  tl.to(one('.p-a .pf-tumor-shape'), { scale: 0.42, transformOrigin: '50% 50%', duration: 1.1, ease: 'power2.inOut' }, 's1')
  tl.to(one('.p-a .m-tumor'), { attr: { width: 230 * 0.42 }, duration: 1.1 }, 's1')
  LOST_A.forEach((i, k) => tl.to(one(`.p-a .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, transformOrigin: '50% 50%', opacity: 0, duration: 0.5 }, `s1+=${0.3 + k * 0.15}`))
  tl.to(one('.p-a .m-cells'), { attr: { width: 230 * (10 / 12) }, duration: 0.8 }, 's1+=0.3')
  tl.to(q('.p-a .pf-haze'), { opacity: 0, duration: 0.8 }, 's1')
  tl.to(q('.out-a'), { opacity: 1, y: 0, duration: 0.5, ease: 'power2.out' }, 's1+=0.8')
  tl.addLabel('s2')
  // ---- click 3: Patient B, tumour responds but neutrophils collapse
  tl.to(one('.p-b .pf-tumor-shape'), { scale: 0.62, transformOrigin: '50% 50%', duration: 1.1 }, 's2')
  tl.to(one('.p-b .m-tumor'), { attr: { width: 230 * 0.62 }, duration: 1.1 }, 's2')
  LOST_B.forEach((i, k) => tl.to(one(`.p-b .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, transformOrigin: '50% 50%', opacity: 0, duration: 0.45 }, `s2+=${0.2 + k * 0.07}`))
  tl.to(one('.p-b .m-cells'), { attr: { width: 230 * (2 / 12) }, duration: 1.0 }, 's2+=0.2')
  tl.to(q('.p-b .pf-capsule'), { attr: { stroke: C.red }, duration: 0.6 }, 's2+=0.6')
  tl.to(q('.p-b .pf-capsule'), { attr: { fill: C.redLight }, duration: 0.6 }, 's2+=0.6')
  tl.to(q('.p-b .pf-haze'), { opacity: 0, duration: 0.8 }, 's2')
  tl.to(q('.out-b'), { opacity: 1, y: 0, duration: 0.5, ease: 'power2.out' }, 's2+=0.9')
  tl.addLabel('s3')
  // ---- click 4: the research question
  tl.to(q('.same-dose'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.question'), { opacity: 1, y: 0, duration: 0.7, ease: 'power3.out' }, 's3+=0.1')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.same-dose'), { opacity: 0, y: -10 })
    gsap.set(q('.out-a, .out-b'), { opacity: 0, y: 10 })
    gsap.set(q('.question'), { opacity: 0, y: 16 })
  },
})
</script>

<template>
  <div ref="root" class="s1">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- "Same dose" tag between the bags -->
      <g class="same-dose">
        <rect x="560" y="2" width="160" height="40" rx="20" :fill="C.goldLight" :stroke="C.gold" stroke-width="2" />
        <text x="640" y="29" text-anchor="middle" font-size="21" font-weight="700" :fill="C.ink">Same dose</text>
      </g>

      <g v-for="(P, k) in [A, B]" :key="k" :class="k ? 'p-b' : 'p-a'">
        <IVBag :x="k ? P.x + 150 : P.x - 150" :y="34" :tx="k ? P.x + 88 : P.x - 88" :ty="P.y + 120" :bend="40" />
        <PatientFigure :x="P.x" :y="P.y" :s="0.95" :seed="k ? 11 : 7" />
        <text :x="P.x" :y="P.y - 52" text-anchor="middle" font-size="27" font-weight="700" class="t-ink">Patient {{ k ? 'B' : 'A' }}</text>
        <!-- two meters: tumour size and neutrophils -->
        <g :transform="`translate(${P.x - 150},${P.y + 342})`">
          <text x="0" y="17" font-size="18" class="t-ink">Tumor size</text>
          <rect x="120" y="2" width="230" height="18" rx="9" :fill="C.grayLight" />
          <rect class="m-tumor" x="120" y="2" width="230" height="18" rx="9" :fill="C.red" />
          <text x="0" y="51" font-size="18" class="t-ink">Neutrophils</text>
          <rect x="120" y="36" width="230" height="18" rx="9" :fill="C.grayLight" />
          <rect class="m-cells" x="120" y="36" width="230" height="18" rx="9" :fill="C.blue" />
        </g>
      </g>
    </svg>

    <div class="out out-a"><b>Responds well.</b><br>Tolerates treatment.</div>
    <div class="out out-b"><b>Responds differently.</b><br>Experiences greater toxicity.</div>

    <div class="question">
      <div class="q-k">Our research question</div>
      <div class="q-t">Can one intelligent dosing policy adapt to different patients?</div>
    </div>
  </div>
</template>

<style scoped>
.s1 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.out {
  position: absolute; top: 494px; width: 460px; text-align: center; font-size: 22px; line-height: 1.25; color: var(--ink);
}
.out-a { left: 70px; }
.out-b { left: 750px; }
.question {
  position: absolute; left: 470px; top: 150px; width: 340px; text-align: center;
}
.q-k { font-size: 15px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--red); margin-bottom: 10px; }
.q-t { font-size: 34px; line-height: 1.18; font-weight: 700; color: var(--ink); }
</style>
