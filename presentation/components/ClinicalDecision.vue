<script setup lang="ts">
// Slide 3: how a dose is decided today (illustration). Click 1: blood tests, tumor scans and the response to previous
// treatment flow to the oncologist. Click 2: a dose adjusted within the protocol; the visit repeats.
// Click 3: many different patients, and the question.
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import AgentFigure from './shared/AgentFigure.vue'
import ClinicianFigure from './shared/ClinicianFigure.vue'
import Icons from './shared/Icons.vue'
import MiniPatient from './shared/MiniPatient.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const st = reactive({ knob: 0.5, visit: 1 })
const INFO = [
  { kind: 'blood', text: 'Blood tests' },
  { kind: 'scan', text: 'Tumor scans' },
  { kind: 'history', text: 'Previous treatment response' },
] as const
const CARD = { x: 438, y0: 196, dy: 76, w: 404, h: 60 }
const DOSE = 'M332,168 Q640,22 948,168'
const TRACK = { x0: 566, x1: 714, y: 95 }
const MANY = [
  { x: 950, y: 64, t: 0.55, cells: [true, true, true, true], seed: 3 },
  { x: 1060, y: 64, t: 1.35, cells: [true, false, true, false], seed: 8 },
  { x: 1170, y: 64, t: 0.9, cells: [false, false, true, false], seed: 13 },
  { x: 1005, y: 222, t: 1.15, cells: [true, true, false, true], seed: 18 },
  { x: 1115, y: 222, t: 0.65, cells: [false, true, false, false], seed: 23 },
]

useSteps(root, (tl, q) => {
  // click 1: information flows from the patient to the oncologist
  q('.card').forEach((el, i) => tl.fromTo(el, { opacity: 0, x: 160 }, { opacity: 1, x: 0, duration: 0.7, ease: 'power2.out', immediateRender: false }, T(tl, 's0', i * 0.35)))
  tl.to(q('.to-onc'), { opacity: 1, duration: 0.4 }, T(tl, 's0', 1.0))
  tl.addLabel('s1')
  // click 2: a dose within the protocol, delivered; the visit repeats
  tl.to(q('.decide'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(st, { knob: 0.72, duration: 0.6, ease: 'power2.inOut' }, T(tl, 's1', 0.3))
  const dose = q('.dose-arc')[0] as SVGPathElement
  q('.pk-dose').forEach((p, i) => along(tl, p, dose, T(tl, 's1', 0.8 + i * 0.18), 0.8))
  tl.to(q('.repeat'), { opacity: 1, duration: 0.4 }, T(tl, 's1', 1.6))
  tl.to(q('.cyc'), { rotation: 360, svgOrigin: '0 0', duration: 1.0, ease: 'power1.inOut' }, T(tl, 's1', 1.7))
  tl.to(st, { visit: 3, duration: 1.0, ease: 'none' }, T(tl, 's1', 1.7))
  tl.to(st, { knob: 0.55, duration: 0.5, ease: 'power2.inOut' }, T(tl, 's1', 1.9))
  tl.to(q('.card'), { opacity: 0.55, duration: 0.25, yoyo: true, repeat: 1 }, T(tl, 's1', 1.9))
  tl.addLabel('s2')
  // click 3: many different patients; the question
  tl.to(q('.single, .card, .to-onc, .decide, .repeat'), { opacity: 0, duration: 0.45 }, 's2')
  q('.mini').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 40', duration: 0.4, ease: 'back.out(1.6)' }, T(tl, 's2', 0.4 + i * 0.12)))
  tl.to(q('.many-lab'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 1.0))
  tl.to(q('.question'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, T(tl, 's2', 1.5))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.card'), { opacity: 0, x: 160 })
    gsap.set(q('.to-onc, .decide, .repeat, .pk-dose, .many-lab'), { opacity: 0 })
    gsap.set(q('.mini'), { opacity: 0, scale: 0.5, svgOrigin: '0 40' })
    gsap.set(q('.question'), { opacity: 0, y: 14 })
  },
})
</script>

<template>
  <div ref="root" class="s03">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <ClinicianFigure :x="196" :y="70" :s="0.92" label="Oncologist" />

      <g class="single">
        <PatientFigure :x="1084" :y="70" :s="0.92" :seed="7" label="Patient" />
      </g>
      <g v-for="(m, i) in MANY" :key="i"><MiniPatient :x="m.x" :y="m.y" :s="1.35" :tumor="m.t" :cells="m.cells" :seed="m.seed" /></g>
      <g class="many-lab">
        <text x="1084" y="402" text-anchor="middle" font-size="22" font-weight="700" :fill="C.ink">Different patients,</text>
        <text x="1084" y="430" text-anchor="middle" font-size="22" font-weight="700" :fill="C.ink">different responses</text>
      </g>

      <!-- click 1: information -->
      <g v-for="(c, i) in INFO" :key="c.kind" :transform="`translate(${CARD.x},${CARD.y0 + i * CARD.dy})`"><g class="card">
        <rect x="0" y="0" :width="CARD.w" :height="CARD.h" rx="14" fill="#fff" :stroke="C.grayLight" stroke-width="2.5" />
        <Icons :kind="c.kind" :x="36" :y="30" :s="0.8" />
        <text x="72" y="38" font-size="23" font-weight="700" class="t-ink">{{ c.text }}</text>
      </g></g>
      <g class="to-onc">
        <path :d="`M${CARD.x - 14},${CARD.y0 + CARD.dy + 30} H332`" :stroke="C.ink2" stroke-width="3.5" />
        <path :d="`M318,${CARD.y0 + CARD.dy + 30} l16,-9 v18 Z`" :fill="C.ink2" />
        <path :d="`M${CARD.x - 14},${CARD.y0 + 30} V${CARD.y0 + 2 * CARD.dy + 30}`" :stroke="C.ink2" stroke-width="3.5" stroke-linecap="round" />
      </g>

      <!-- click 2: the decision -->
      <g class="decide">
        <path class="dose-arc" :d="DOSE" fill="none" :stroke="C.gold" stroke-width="4" stroke-linecap="round" />
        <path d="M958,176 l-18,-1 l9,-15 Z" :fill="C.gold" />
        <rect :x="TRACK.x0 - 40" :y="TRACK.y - 64" :width="TRACK.x1 - TRACK.x0 + 80" height="40" rx="20" fill="#fff" />
        <text x="640" y="56" text-anchor="middle" font-size="22" font-weight="700" :fill="C.ink">Dose adjusted within the protocol</text>
        <line :x1="TRACK.x0" :x2="TRACK.x1" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.goldLight" stroke-width="12" stroke-linecap="round" />
        <circle :cx="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.knob" :cy="TRACK.y" r="13" :fill="C.gold" stroke="#fff" stroke-width="4" />
      </g>
      <circle v-for="i in 3" :key="`d${i}`" class="pk-dose" r="8" :fill="C.gold" />
      <g class="repeat" transform="translate(640,470)">
        <g class="cyc"><Icons kind="cycle" :s="0.95" /></g>
        <text x="36" y="8" font-size="22" font-weight="700" class="t-ink">Repeated every few weeks</text>
        <text x="36" y="34" font-size="18">Visit {{ Math.round(st.visit) }}</text>
      </g>
    </svg>

    <div class="question">
      <svg width="120" height="92" viewBox="-60 -46 120 92"><AgentFigure :s="0.6" /></svg>
      <div class="q-t">Can one intelligent agent adapt to many different patients?</div>
      <div class="q-s">Potentially supporting oncologists in making personalized decisions</div>
    </div>
  </div>
</template>

<style scoped>
.s03 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.question { position: absolute; left: 400px; top: 96px; width: 480px; text-align: center; }
.question svg { display: block; margin: 0 auto 10px; overflow: visible; }
.q-t { font-size: 38px; line-height: 1.15; font-weight: 700; color: var(--red); }
.q-s { font-size: 19px; color: var(--ink2); margin-top: 14px; }
</style>
