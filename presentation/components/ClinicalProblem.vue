<script setup lang="ts">
// Slides 2 and 3 (illustration). part="problem": the clinical setting and how oncologists dose today (start), then the
// two competing risks (click 1). part="objective": the same dose in two patients (click 1), then our objective
// (click 2).
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range } from '../utils/geom'
import ClinicianFigure from './shared/ClinicianFigure.vue'
import IVBag from './shared/IVBag.vue'
import PatientFigure from './shared/PatientFigure.vue'

const props = withDefaults(defineProps<{ part?: 'problem' | 'objective' }>(), { part: 'problem' })
const root = ref<HTMLElement>()
const st = reactive({ dose: 0.5 })
const CHIPS = ['Blood tests', 'Tumor scans', 'Response to earlier doses']
const TRACK = { x0: 600, x1: 1180, y: 345 }
const BAG = { x: 640, y: 28 }
const PTS = [{ k: 'pa', x: 330, label: 'Patient A' }, { k: 'pb', x: 950, label: 'Patient B' }]
const PY = 100
const PS = 0.82
const tube = (x: number) => `M${BAG.x},${BAG.y + 96} Q${(BAG.x + x) / 2},${BAG.y + 110} ${x + (x < BAG.x ? 1 : -1) * 112 * PS * 0.85},${PY + 190 * PS}`
const LOST_A = [3, 10]
const LOST_B = [0, 1, 2, 4, 5, 6, 7, 8, 9, 11]

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  if (props.part === 'problem') {
    // click 1: too little vs too much
    tl.to(q('.dial'), { opacity: 1, duration: 0.4 }, 's0')
    tl.to(st, { dose: 0.06, duration: 0.7, ease: 'power2.inOut' }, T(tl, 's0', 0.3))
    tl.to(q('.end-lo'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's0', 0.8))
    tl.to(st, { dose: 0.94, duration: 0.9, ease: 'power2.inOut' }, T(tl, 's0', 1.3))
    tl.to(q('.end-hi'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's0', 2.0))
    tl.to(st, { dose: 0.55, duration: 0.6, ease: 'power2.inOut' }, T(tl, 's0', 2.5))
    tl.addLabel('s1')
    return
  }
  // click 1: same dose, two patients
  for (const p of PTS) {
    const tb = one(`.t-${p.k}`) as SVGPathElement
    q(`.p-${p.k}`).forEach((el, i) => along(tl, el, tb, T(tl, 's0', 0.2 + i * 0.12), 0.9, 'power1.in'))
  }
  tl.to(one('.pa .pf-tumor-shape'), { scale: 0.55, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's0', 1.1))
  tl.to(one('.pb .pf-tumor-shape'), { scale: 0.6, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's0', 1.1))
  LOST_A.forEach((i, k) => tl.to(one(`.pa .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's0', 1.3 + k * 0.15)))
  LOST_B.forEach((i, k) => tl.to(one(`.pb .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's0', 1.3 + k * 0.06)))
  tl.to(q('.pb .pf-capsule'), { attr: { stroke: C.red, fill: C.redLight }, duration: 0.5 }, T(tl, 's0', 1.8))
  tl.to(q('.out'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, T(tl, 's0', 1.9))
  tl.addLabel('s1')
  // click 2: the objective
  tl.to(q('.goal'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, 's1')
  tl.addLabel('s2')
}, {
  init: (q) => {
    gsap.set(q('.dial, .p-pa, .p-pb'), { opacity: 0 })
    gsap.set(q('.end-lo, .end-hi, .out, .goal'), { opacity: 0, y: 10 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s-problem">
    <!-- ======================= slide 2: the problem ======================= -->
    <template v-if="part === 'problem'">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <IVBag :x="96" :y="40" :tx="320 - 112 * 0.95 + 4" :ty="60 + 196 * 0.95" :n="0" :bend="20" />
        <PatientFigure :x="320" :y="60" :s="0.95" :seed="7" :tumor-r="26" />
        <ClinicianFigure :x="610" :y="60" :s="0.55" />
        <g v-for="(c, i) in CHIPS" :key="c" :transform="`translate(690,${70 + i * 46})`">
          <rect x="0" y="0" width="300" height="36" rx="18" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
          <circle cx="20" cy="18" r="6" :fill="C.red" />
          <text x="36" y="25" font-size="19" class="t-ink">{{ c }}</text>
        </g>
        <g class="dial">
          <text :x="TRACK.x0" :y="TRACK.y - 28" font-size="21" font-weight="700" class="t-ink">Chemotherapy dose</text>
          <line :x1="TRACK.x0" :x2="TRACK.x1" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.grayLight" stroke-width="14" stroke-linecap="round" />
          <line :x1="TRACK.x0" :x2="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.gold" stroke-width="14" stroke-linecap="round" />
          <circle :cx="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :cy="TRACK.y" r="17" :fill="C.gold" stroke="#fff" stroke-width="4" />
        </g>
        <g class="end-lo">
          <text :x="TRACK.x0" :y="TRACK.y + 50" font-size="24" font-weight="700" :fill="C.ink2">Too little</text>
          <text :x="TRACK.x0" :y="TRACK.y + 78" font-size="19" class="t-ink">the tumor is not controlled</text>
        </g>
        <g class="end-hi">
          <text :x="TRACK.x1" :y="TRACK.y + 50" text-anchor="end" font-size="24" font-weight="700" :fill="C.red">Too much</text>
          <text :x="TRACK.x1" :y="TRACK.y + 78" text-anchor="end" font-size="19" class="t-ink">severe neutropenia:</text>
          <text :x="TRACK.x1" :y="TRACK.y + 102" text-anchor="end" font-size="19" class="t-ink">higher infection risk</text>
        </g>
      </svg>
      <div class="setting">
        <div class="set-t">HER2-negative metastatic breast cancer</div>
        <div class="set-s">treated with <b>docetaxel</b> chemotherapy</div>
      </div>
      <div class="onc">Oncologists adjust each dose using</div>
    </template>

    <!-- ======================= slide 3: the objective ======================= -->
    <template v-else>
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <path v-for="p in PTS" :key="`t${p.k}`" :class="`t-${p.k}`" :d="tube(p.x)" fill="none" :stroke="C.skinLine" stroke-width="4" stroke-linecap="round" />
        <g :transform="`translate(${BAG.x},${BAG.y})`">
          <rect x="-4" y="-14" width="8" height="12" rx="2" :fill="C.skinLine" />
          <rect x="-30" y="-4" width="60" height="78" rx="12" fill="#fff" :stroke="C.gold" stroke-width="2.5" />
          <rect x="-25" y="22" width="50" height="47" rx="8" :fill="C.goldLight" />
          <rect x="-7" y="74" width="14" height="22" rx="4" fill="#fff" :stroke="C.skinLine" stroke-width="2" />
          <rect x="46" y="16" width="150" height="40" rx="20" :fill="C.goldLight" :stroke="C.gold" stroke-width="2" />
          <text x="121" y="43" text-anchor="middle" font-size="21" font-weight="700" :fill="C.ink">Same dose</text>
        </g>
        <g v-for="p in PTS" :key="p.k" :class="p.k">
          <PatientFigure :x="p.x" :y="PY" :s="PS" :seed="p.k === 'pa' ? 7 : 11" :tumor-r="30" :label="p.label" />
        </g>
        <circle v-for="i in range(6)" :key="`a${i}`" class="p-pa" r="6" :fill="C.gold" />
        <circle v-for="i in range(6)" :key="`b${i}`" class="p-pb" r="6" :fill="C.gold" />
      </svg>
      <div class="out" :style="{ left: `${PTS[0].x - 220}px` }">Tolerates treatment</div>
      <div class="out red" :style="{ left: `${PTS[1].x - 220}px` }">Severe toxicity</div>
      <div class="goal">
        <b>Our objective:</b> learn a <span class="red">personalized dosing policy</span> that balances tumor control and toxicity across different patients.
      </div>
    </template>
  </div>
</template>

<style scoped>
.s-problem { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.setting { position: absolute; left: 56px; top: 450px; width: 520px; }
.set-t { font-size: 27px; line-height: 1.15; font-weight: 700; color: var(--ink); }
.set-s { font-size: 21px; color: var(--ink2); margin-top: 4px; }
.set-s b { color: #7A5E33; }
.onc { position: absolute; left: 690px; top: 20px; font-size: 21px; font-weight: 700; color: var(--ink); }
.out { position: absolute; top: 426px; width: 440px; text-align: center; font-size: 26px; font-weight: 700; color: var(--ink); }
.goal { position: absolute; left: 120px; right: 120px; top: 476px; text-align: center; font-size: 25px; line-height: 1.25; color: var(--ink); }
</style>
