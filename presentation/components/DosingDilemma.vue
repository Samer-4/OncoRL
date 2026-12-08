<script setup lang="ts">
// Slide 4: the dosing dilemma (illustration, not measured data).
// Click 1: too much. The tumor shrinks, the neutrophils disappear; greater toxicity; then the word severe neutropenia.
// Click 2: too little. Neutrophils are preserved, the tumor keeps growing; insufficient tumor control.
// Click 3: the same dose in two patients gives different results; treat the cancer, protect the patient.
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range } from '../utils/geom'
import IVBag from './shared/IVBag.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const st = reactive({ dose: 0.5 })
const ONE = { x: 330, y: 64, s: 1.12 }
const TRACK = { x0: 700, x1: 1180, y: 74 }
const MW = 330 // meter width
// neutrophils lost (indices into the 12-cell capsule), in a scattered order
const LOST_HIGH = [0, 7, 3, 10, 5, 8, 1, 11, 4, 9]
const LOST_A = [3, 10]
const LOST_B = [0, 1, 2, 4, 5, 6, 7, 8, 9, 11]
const TWO = [{ k: 'pa', x: 300, label: 'Patient A' }, { k: 'pb', x: 980, label: 'Patient B' }]
const BAG2 = { x: 640, y: 20 }

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // ---- click 1: too much
  tl.to(st, { dose: 0.95, duration: 0.9, ease: 'power2.inOut' }, 's0')
  const tube = one('.sc1 .iv-tube') as SVGPathElement
  q('.sc1 .drug-p').forEach((p, i) => along(tl, p, tube, T(tl, 's0', 0.3 + i * 0.1), 0.8, 'power1.in'))
  tl.to(q('.sc1 .pf-haze'), { opacity: 0.08, duration: 0.6 }, T(tl, 's0', 0.9))
  tl.to(one('.sc1 .pf-tumor-shape'), { scale: 0.45, transformOrigin: '50% 50%', duration: 1.1 }, T(tl, 's0', 1.0))
  tl.to(one('.m-tumor'), { attr: { width: MW * 0.3 }, duration: 1.1 }, T(tl, 's0', 1.0))
  LOST_HIGH.forEach((i, k) => tl.to(one(`.sc1 .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's0', 1.2 + k * 0.08)))
  tl.to(one('.m-cells'), { attr: { width: MW * (2 / 12) }, duration: 1.0 }, T(tl, 's0', 1.2))
  tl.to(q('.sc1 .pf-capsule'), { attr: { stroke: C.red, fill: C.redLight }, duration: 0.5 }, T(tl, 's0', 1.8))
  tl.to(q('.v-much'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's0', 1.9))
  tl.to(q('.defn'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's0', 2.6))
  tl.addLabel('s1')
  // ---- click 2: too little
  tl.to(q('.v-much, .defn'), { opacity: 0, duration: 0.3 }, 's1')
  tl.to(st, { dose: 0.1, duration: 0.9, ease: 'power2.inOut' }, T(tl, 's1', 0.1))
  tl.to(q('.sc1 .pf-haze'), { opacity: 0.03, duration: 0.6 }, T(tl, 's1', 0.3))
  tl.to(q('.sc1 .pf-live'), { scale: 1, opacity: 1, transformOrigin: '50% 50%', duration: 0.5, stagger: 0.04 }, T(tl, 's1', 0.5))
  tl.to(q('.sc1 .pf-capsule'), { attr: { stroke: C.blueLine, fill: C.blueLight }, duration: 0.5 }, T(tl, 's1', 0.5))
  tl.to(one('.m-cells'), { attr: { width: MW }, duration: 0.9 }, T(tl, 's1', 0.5))
  tl.to(one('.sc1 .pf-tumor-shape'), { scale: 1.5, duration: 1.3 }, T(tl, 's1', 0.7))
  tl.to(one('.m-tumor'), { attr: { width: MW }, duration: 1.3 }, T(tl, 's1', 0.7))
  tl.to(q('.v-little'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's1', 1.6))
  tl.addLabel('s2')
  // ---- click 3: same dose, different patients
  tl.to(q('.sc1, .side1, .v-little'), { opacity: 0, duration: 0.4 }, 's2')
  tl.to(q('.sc2'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 0.35))
  for (const k of ['pa', 'pb']) {
    const tb = one(`.sc2 .t-${k}`) as SVGPathElement
    q(`.sc2 .p-${k}`).forEach((p, i) => along(tl, p, tb, T(tl, 's2', 0.7 + i * 0.12), 0.9, 'power1.in'))
  }
  tl.to(one('.pa .pf-tumor-shape'), { scale: 0.5, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's2', 1.6))
  tl.to(one('.pb .pf-tumor-shape'), { scale: 0.6, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's2', 1.6))
  LOST_A.forEach((i, k) => tl.to(one(`.pa .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's2', 1.8 + k * 0.15)))
  LOST_B.forEach((i, k) => tl.to(one(`.pb .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's2', 1.8 + k * 0.06)))
  tl.to(q('.pb .pf-capsule'), { attr: { stroke: C.red, fill: C.redLight }, duration: 0.5 }, T(tl, 's2', 2.3))
  tl.to(q('.out'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, T(tl, 's2', 2.4))
  tl.to(q('.tagline'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, T(tl, 's2', 3.3))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.drug-p, .sc2, .p-pa, .p-pb'), { opacity: 0 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.v-much, .v-little, .defn, .out'), { opacity: 0, y: 10 })
    gsap.set(q('.tagline'), { opacity: 0, y: 14 })
  },
})
</script>

<template>
  <div ref="root" class="s04">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- ============ scene 1: one patient, the dose control ============ -->
      <g class="sc1">
        <IVBag :x="96" :y="26" :tx="ONE.x - 112 * ONE.s + 4" :ty="ONE.y + 196 * ONE.s" :n="8" :bend="20" />
        <PatientFigure :x="ONE.x" :y="ONE.y" :s="ONE.s" :seed="7" :tumor-r="32" />
      </g>
      <g class="side1">
        <text :x="TRACK.x0" :y="TRACK.y - 34" font-size="21" font-weight="700" class="t-ink">Chemotherapy dose</text>
        <line :x1="TRACK.x0" :x2="TRACK.x1" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.grayLight" stroke-width="12" stroke-linecap="round" />
        <line :x1="TRACK.x0" :x2="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.gold" stroke-width="12" stroke-linecap="round" />
        <circle :cx="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :cy="TRACK.y" r="16" :fill="C.gold" stroke="#fff" stroke-width="4" />
        <text :x="TRACK.x0" :y="TRACK.y + 36" font-size="17">less</text>
        <text :x="TRACK.x1" :y="TRACK.y + 36" font-size="17" text-anchor="end">more</text>
        <g :transform="`translate(${TRACK.x0},${TRACK.y + 76})`">
          <text x="0" y="19" font-size="20" class="t-ink">Tumor size</text>
          <rect x="140" y="2" :width="MW" height="20" rx="10" :fill="C.grayLight" />
          <rect class="m-tumor" x="140" y="2" :width="MW * 0.7" height="20" rx="10" :fill="C.red" />
          <text x="0" y="57" font-size="20" class="t-ink">Neutrophils</text>
          <rect x="140" y="40" :width="MW" height="20" rx="10" :fill="C.grayLight" />
          <rect class="m-cells" x="140" y="40" :width="MW" height="20" rx="10" :fill="C.blue" />
        </g>
      </g>

      <!-- ============ scene 2: same dose, two patients ============ -->
      <g class="sc2">
        <path v-for="p in TWO" :key="`t${p.k}`" :class="`t-${p.k}`" :d="`M${BAG2.x},${BAG2.y + 96} Q${(BAG2.x + p.x) / 2},${BAG2.y + 110} ${p.x + (p.x < BAG2.x ? 1 : -1) * 98},${BAG2.y + 190}`"
              fill="none" :stroke="C.skinLine" stroke-width="4" stroke-linecap="round" />
        <g :transform="`translate(${BAG2.x},${BAG2.y})`">
          <rect x="-4" y="-14" width="8" height="12" rx="2" :fill="C.skinLine" />
          <rect x="-30" y="-4" width="60" height="78" rx="12" fill="#fff" :stroke="C.gold" stroke-width="2.5" />
          <rect x="-25" y="22" width="50" height="47" rx="8" :fill="C.goldLight" />
          <rect x="-7" y="74" width="14" height="22" rx="4" fill="#fff" :stroke="C.skinLine" stroke-width="2" />
          <rect x="46" y="16" width="144" height="38" rx="19" :fill="C.goldLight" :stroke="C.gold" stroke-width="2" />
          <text x="118" y="42" text-anchor="middle" font-size="20" font-weight="700" :fill="C.ink">Same dose</text>
        </g>
        <g v-for="p in TWO" :key="p.k" :class="p.k">
          <PatientFigure :x="p.x" :y="92" :s="0.86" :seed="p.k === 'pa' ? 7 : 11" :tumor-r="30" :label="p.label" />
        </g>
        <circle v-for="i in range(6)" :key="`a${i}`" class="p-pa" r="6" :fill="C.gold" />
        <circle v-for="i in range(6)" :key="`b${i}`" class="p-pb" r="6" :fill="C.gold" />
      </g>
    </svg>

    <!-- verdicts (scene 1) -->
    <div class="verdict v-much">
      <div class="v-k red">Too much</div>
      <div class="v-t">Greater toxicity</div>
    </div>
    <div class="defn">
      <div class="d-t">Severe neutropenia</div>
      <div class="d-s">Too few neutrophils, the white blood cells that help fight infection</div>
    </div>
    <div class="verdict v-little">
      <div class="v-k ink2">Too little</div>
      <div class="v-t">Insufficient tumor control</div>
    </div>

    <!-- outcomes (scene 2) -->
    <div class="out" style="left: 80px;">Tolerates the dose</div>
    <div class="out red" style="left: 760px;">Severe neutropenia</div>
    <div class="tagline">Treat the cancer. Protect the patient.</div>
  </div>
</template>

<style scoped>
.s04 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.verdict { position: absolute; left: 700px; top: 250px; width: 520px; }
.v-k { font-size: 20px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
.v-t { font-size: 46px; line-height: 1.08; font-weight: 700; color: var(--ink); margin-top: 6px; }
.defn { position: absolute; left: 700px; top: 386px; width: 520px; border-left: 5px solid var(--red); padding: 4px 0 4px 18px; }
.d-t { font-size: 30px; font-weight: 700; color: var(--red-dark); }
.d-s { font-size: 21px; line-height: 1.3; color: var(--ink); margin-top: 4px; }
.out { position: absolute; top: 458px; width: 440px; text-align: center; font-size: 24px; font-weight: 700; color: var(--ink); }
.tagline { position: absolute; left: 0; right: 0; top: 500px; text-align: center; font-size: 34px; font-weight: 700; color: var(--red); }
</style>
