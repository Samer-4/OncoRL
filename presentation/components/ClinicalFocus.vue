<script setup lang="ts">
// Slide 2: one cancer, one drug (illustration). The shared neutral patient silhouette with a primary tumor in the upper
// chest. Click 1: the cancer has spread to other sites (metastatic); the disease label.
// Click 2: docetaxel, given by infusion, connected to the patient. Click 3: why one drug and one setting.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range } from '../utils/geom'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const P = { x: 330, y: 58, s: 1.08 }
const TUMOR = { x: -50, y: 152 }
// distant sites (stylized): lung, liver, bone
const METS = [{ x: 58, y: 116 }, { x: 40, y: 206 }, { x: -66, y: 240 }]
const spread = (m: { x: number; y: number }) => `M${TUMOR.x},${TUMOR.y} Q${(TUMOR.x + m.x) / 2 + (m.y > TUMOR.y ? 24 : 0)},${(TUMOR.y + m.y) / 2 - (m.y > TUMOR.y ? 0 : 26)} ${m.x},${m.y}`
const BAG = { x: 940, y: 78, s: 2.1 }
const outlet = { x: BAG.x, y: BAG.y + 96 * BAG.s }
const TUBE = `M${outlet.x},${outlet.y} C${outlet.x},${outlet.y + 70} 660,${P.y + 236 * P.s} ${P.x + 112 * P.s},${P.y + 210 * P.s}`

useSteps(root, (tl, q) => {
  // click 1: the cancer has spread
  tl.to(q('.spread'), { strokeDashoffset: 0, duration: 0.7, stagger: 0.15, ease: 'power1.inOut' }, 's0')
  tl.to(q('.met'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.35, stagger: 0.15, ease: 'back.out(2)' }, T(tl, 's0', 0.55))
  tl.to(q('.lab-cancer'), { opacity: 1, y: 0, duration: 0.5, ease: 'power2.out' }, T(tl, 's0', 0.8))
  tl.addLabel('s1')
  // click 2: the drug and the connection
  tl.to(q('.drug'), { opacity: 1, duration: 0.5 }, 's1')
  tl.to(q('.tube'), { strokeDashoffset: 0, duration: 0.9, ease: 'power1.inOut' }, T(tl, 's1', 0.3))
  const tube = q('.tube')[0] as SVGPathElement
  q('.drug-p').forEach((p, i) => along(tl, p, tube, T(tl, 's1', 1.0 + i * 0.16), 1.0, 'power1.in'))
  tl.to(q('.pf-haze'), { opacity: 0.07, duration: 0.6 }, T(tl, 's1', 1.6))
  tl.to(q('.lab-drug'), { opacity: 1, y: 0, duration: 0.5, ease: 'power2.out' }, T(tl, 's1', 0.5))
  tl.addLabel('s2')
  // click 3: why one drug and one setting
  tl.to(q('.why'), { opacity: 1, y: 0, duration: 0.5, ease: 'power2.out' }, 's2')
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.spread, .tube'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.met'), { opacity: 0, scale: 0.2, transformOrigin: '50% 50%' })
    gsap.set(q('.lab-cancer, .lab-drug, .why'), { opacity: 0, y: 12 })
    gsap.set(q('.drug, .drug-p'), { opacity: 0 })
  },
})
</script>

<template>
  <div ref="root" class="s02">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- the patient: the same neutral silhouette as every other slide, primary tumor in the upper chest -->
      <PatientFigure :x="P.x" :y="P.y" :s="P.s" :seed="7" :tumor-r="20" :tumor-x="TUMOR.x" :tumor-y="TUMOR.y" :capsule="false" />
      <g :transform="`translate(${P.x},${P.y}) scale(${P.s})`">
        <path v-for="(m, i) in METS" :key="`s${i}`" class="spread" :d="spread(m)" pathLength="1" fill="none" :stroke="C.red" stroke-width="2" stroke-opacity="0.55" />
        <circle v-for="(m, i) in METS" :key="`m${i}`" class="met" :cx="m.x" :cy="m.y" r="8" :fill="C.red" :stroke="C.redDark" stroke-width="2" />
      </g>

      <!-- the drug: docetaxel infusion -->
      <path class="tube" :d="TUBE" pathLength="1" fill="none" :stroke="C.gold" stroke-width="5" />
      <g>
        <line :x1="BAG.x" :x2="BAG.x" y1="6" :y2="BAG.y - 30" :stroke="C.skinLine" stroke-width="5" stroke-linecap="round" />
        <path :d="`M${BAG.x - 26},6 h52`" :stroke="C.skinLine" stroke-width="5" stroke-linecap="round" />
        <g :transform="`translate(${BAG.x},${BAG.y}) scale(${BAG.s})`">
          <rect x="-4" y="-14" width="8" height="12" rx="2" :fill="C.skinLine" />
          <rect x="-30" y="-4" width="60" height="78" rx="12" fill="#fff" :stroke="C.gold" stroke-width="2.5" />
          <rect x="-25" y="22" width="50" height="47" rx="8" :fill="C.goldLight" />
          <g class="drug"><rect x="-25" y="22" width="50" height="47" rx="8" :fill="C.gold" opacity="0.35" /></g>
          <rect x="-7" y="74" width="14" height="22" rx="4" fill="#fff" :stroke="C.skinLine" stroke-width="2" />
        </g>
      </g>
      <circle v-for="i in range(6)" :key="i" class="drug-p" r="7" :fill="C.gold" />
    </svg>

    <div class="lab lab-cancer" :style="{ left: `${P.x - 260}px` }">
      <div class="lab-t">HER2-negative<br>metastatic breast cancer</div>
      <div class="lab-s">Breast cancer that has spread to other parts of the body</div>
    </div>
    <div class="lab lab-drug" :style="{ left: `${BAG.x - 260}px` }">
      <div class="lab-t gold">Docetaxel</div>
      <div class="lab-s">A chemotherapy drug, given as an intravenous infusion</div>
    </div>
    <div class="why">
      <b>Why so narrow?</b> Published models describe docetaxel's pharmacokinetics, its effect on neutrophils and
      lesion-level tumor response, so every part of our simulator rests on the literature.
    </div>
  </div>
</template>

<style scoped>
.s02 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.lab { position: absolute; top: 432px; width: 520px; text-align: center; }
.lab-drug { top: 360px; }
.lab-t { font-size: 32px; line-height: 1.12; font-weight: 700; color: var(--ink); }
.lab-t.gold { font-size: 44px; color: #7A5E33; }
.lab-s { font-size: 19px; color: var(--ink2); margin-top: 8px; }
.why { position: absolute; left: 700px; top: 470px; width: 524px; font-size: 16.5px; line-height: 1.35; color: var(--ink); border-left: 4px solid var(--gold); padding-left: 12px; }
.why b { color: #7A5E33; }
</style>
