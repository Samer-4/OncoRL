<script setup lang="ts">
// Slide 3: the clinical dosing problem (illustration; one published statistic, verified against the abstract of
// Pathak et al. 2015, Support Care Cancer 23:615-7). Start: oncologists already personalize treatment.
// Click 1: too little vs too much. Click 2: the same dose in two patients gives different responses.
// Click 3: severe vs febrile neutropenia, and the published mortality statistic for febrile neutropenia admissions.
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range } from '../utils/geom'
import ClinicianFigure from './shared/ClinicianFigure.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const st = reactive({ dose: 0.5 })
const CHIPS = ['Treatment protocol', 'Blood counts', 'Tumor scans', 'Response to earlier courses', 'Clinical judgment']
const TRACK = { x0: 590, x1: 1150, y: 52 }
const BAG = { x: 870, y: 120 }
const PTS = [{ k: 'pa', x: 690, label: 'Patient A' }, { k: 'pb', x: 1050, label: 'Patient B' }]
const PY = 196
const PS = 0.56
const tube = (x: number) => `M${BAG.x},${BAG.y + 96} Q${(BAG.x + x) / 2},${BAG.y + 104} ${x + (x < BAG.x ? 1 : -1) * 112 * PS * 0.85},${PY + 190 * PS}`
const LOST_A = [3, 10]
const LOST_B = [0, 1, 2, 4, 5, 6, 7, 8, 9, 11]

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // click 1: too little vs too much
  tl.to(q('.dial'), { opacity: 1, duration: 0.4 }, 's0')
  tl.to(st, { dose: 0.06, duration: 0.7, ease: 'power2.inOut' }, T(tl, 's0', 0.3))
  tl.to(q('.end-lo'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's0', 0.8))
  tl.to(st, { dose: 0.94, duration: 0.9, ease: 'power2.inOut' }, T(tl, 's0', 1.3))
  tl.to(q('.end-hi'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's0', 2.0))
  tl.to(st, { dose: 0.55, duration: 0.6, ease: 'power2.inOut' }, T(tl, 's0', 2.5))
  tl.addLabel('s1')
  // click 2: same dose, two patients
  tl.to(q('.two'), { opacity: 1, duration: 0.45 }, 's1')
  for (const p of PTS) {
    const tb = one(`.t-${p.k}`) as SVGPathElement
    q(`.p-${p.k}`).forEach((el, i) => along(tl, el, tb, T(tl, 's1', 0.5 + i * 0.12), 0.9, 'power1.in'))
  }
  tl.to(one('.pa .pf-tumor-shape'), { scale: 0.55, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's1', 1.4))
  tl.to(one('.pb .pf-tumor-shape'), { scale: 0.6, transformOrigin: '50% 50%', duration: 1.0 }, T(tl, 's1', 1.4))
  LOST_A.forEach((i, k) => tl.to(one(`.pa .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's1', 1.6 + k * 0.15)))
  LOST_B.forEach((i, k) => tl.to(one(`.pb .pf-cell[data-i="${i}"] .pf-live`), { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's1', 1.6 + k * 0.06)))
  tl.to(q('.pb .pf-capsule'), { attr: { stroke: C.red, fill: C.redLight }, duration: 0.5 }, T(tl, 's1', 2.1))
  tl.to(q('.out'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, T(tl, 's1', 2.2))
  tl.addLabel('s2')
  // click 3: definitions and the published statistic
  tl.to(q('.defs > div'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.3 }, 's2')
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.dial, .two, .p-pa, .p-pb'), { opacity: 0 })
    gsap.set(q('.end-lo, .end-hi, .out, .defs > div'), { opacity: 0, y: 10 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s-problem">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- start: personalization already happens -->
      <ClinicianFigure :x="128" :y="44" :s="0.6" label="Oncologist" />
      <text x="232" y="34" font-size="19" font-weight="700" class="t-ink">Dosing is already personalized</text>
      <g v-for="(c, i) in CHIPS" :key="c" :transform="`translate(232,${52 + i * 44})`">
        <rect x="0" y="0" width="244" height="34" rx="17" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
        <circle cx="18" cy="17" r="5" :fill="C.red" />
        <text x="32" y="23" font-size="16" class="t-ink">{{ c }}</text>
      </g>

      <!-- click 1: the dose dial -->
      <g class="dial">
        <text :x="TRACK.x0" :y="TRACK.y - 26" font-size="19" font-weight="700" class="t-ink">Chemotherapy dose</text>
        <line :x1="TRACK.x0" :x2="TRACK.x1" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.grayLight" stroke-width="12" stroke-linecap="round" />
        <line :x1="TRACK.x0" :x2="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :y1="TRACK.y" :y2="TRACK.y" :stroke="C.gold" stroke-width="12" stroke-linecap="round" />
        <circle :cx="TRACK.x0 + (TRACK.x1 - TRACK.x0) * st.dose" :cy="TRACK.y" r="15" :fill="C.gold" stroke="#fff" stroke-width="4" />
      </g>
      <g class="end-lo">
        <text :x="TRACK.x0" :y="TRACK.y + 40" font-size="18" font-weight="700" :fill="C.ink2">Too little</text>
        <text :x="TRACK.x0" :y="TRACK.y + 62" font-size="16" class="t-ink">tumor not controlled</text>
      </g>
      <g class="end-hi">
        <text :x="TRACK.x1" :y="TRACK.y + 40" text-anchor="end" font-size="18" font-weight="700" :fill="C.red">Too much</text>
        <text :x="TRACK.x1" :y="TRACK.y + 62" text-anchor="end" font-size="16" class="t-ink">neutrophils suppressed</text>
      </g>

      <!-- click 2: same dose, two patients -->
      <g class="two">
        <path v-for="p in PTS" :key="`t${p.k}`" :class="`t-${p.k}`" :d="tube(p.x)" fill="none" :stroke="C.skinLine" stroke-width="3.5" stroke-linecap="round" />
        <g :transform="`translate(${BAG.x},${BAG.y})`">
          <rect x="-4" y="-14" width="8" height="12" rx="2" :fill="C.skinLine" />
          <rect x="-30" y="-4" width="60" height="78" rx="12" fill="#fff" :stroke="C.gold" stroke-width="2.5" />
          <rect x="-25" y="22" width="50" height="47" rx="8" :fill="C.goldLight" />
          <rect x="-7" y="74" width="14" height="22" rx="4" fill="#fff" :stroke="C.skinLine" stroke-width="2" />
          <rect x="44" y="18" width="128" height="34" rx="17" :fill="C.goldLight" :stroke="C.gold" stroke-width="2" />
          <text x="108" y="41" text-anchor="middle" font-size="18" font-weight="700" :fill="C.ink">Same dose</text>
        </g>
        <g v-for="p in PTS" :key="p.k" :class="p.k">
          <PatientFigure :x="p.x" :y="PY" :s="PS" :seed="p.k === 'pa' ? 7 : 11" :tumor-r="30" :label="p.label" />
        </g>
        <circle v-for="i in range(6)" :key="`a${i}`" class="p-pa" r="5.5" :fill="C.gold" />
        <circle v-for="i in range(6)" :key="`b${i}`" class="p-pb" r="5.5" :fill="C.gold" />
      </g>
      <text class="out t-ink" :x="PTS[0].x" y="436" text-anchor="middle" font-size="19" font-weight="700">tolerates the dose</text>
      <text class="out" :x="PTS[1].x" y="436" text-anchor="middle" font-size="19" font-weight="700" :fill="C.red">severe neutropenia</text>
    </svg>

    <!-- click 3: two different events, and why they matter -->
    <div class="defs">
      <div class="d d-sev">
        <div class="d-t red">Severe neutropenia</div>
        <div class="d-s">ANC below 0.5 × 10⁹/L (CTCAE grade 4). <b>Our toxicity metric.</b></div>
      </div>
      <div class="d d-feb">
        <div class="d-t">Febrile neutropenia</div>
        <div class="d-s">Low neutrophils <b>with fever</b>: a medical emergency. Not modeled in our simulator.</div>
      </div>
      <div class="d d-stat">
        <div class="d-big red num">2.6%</div>
        <div class="d-s">in-hospital mortality among US breast-cancer hospitalizations for febrile neutropenia, 2009 to 2011 <span class="cite">(Pathak et al. 2015)</span></div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.s-problem { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.defs { position: absolute; left: 56px; right: 56px; top: 456px; display: grid; grid-template-columns: 1fr 1fr 1.25fr; gap: 26px; }
.d { border-left: 4px solid var(--gray-light); padding-left: 12px; }
.d-sev { border-color: var(--red); }
.d-feb { border-color: var(--ink2); }
.d-stat { border-color: var(--red); display: flex; gap: 12px; align-items: center; }
.d-t { font-size: 19px; font-weight: 700; color: var(--ink); }
.d-s { font-size: 15px; line-height: 1.3; color: var(--ink2); margin-top: 2px; }
.d-s b { color: var(--ink); }
.d-big { font-size: 40px; line-height: 1; font-weight: 700; flex: none; }
.cite { white-space: nowrap; color: var(--ink); }
</style>
