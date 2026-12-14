<script setup lang="ts">
// Slide 5: how the simulator works. Curves are illustrative shapes; the three equations are the published model
// structures the simulator implements (docs/pharmacometric_v2.md §2: Ozawa 2007 PK, Friberg 2002 ANC, Krishnan 2021).
// Click 1: the differential equations. Click 2: PK, docetaxel enters and its concentration changes over time.
// Click 3: PD, the drug acts on the tumor and on the neutrophils. Click 4: coupling the models is our assumption.
import { ref } from 'vue'
import { gsap } from 'gsap'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linePath, linear, range } from '../utils/geom'
import Arrow from './shared/Arrow.vue'
import IVBag from './shared/IVBag.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html' })
const EQ = [
  { cls: 'eq-pk', what: 'Drug in the body · Ozawa 2007', alt: 'dA1/dt = R(t) - (k10 + k12 + k13) A1 + k21 A2 + k31 A3',
    html: tex(String.raw`\frac{dA_1}{dt} = R(t) - (k_{10}+k_{12}+k_{13})\,A_1 + k_{21}A_2 + k_{31}A_3`) },
  { cls: 'eq-pd', what: 'Neutrophils · Friberg 2002', alt: 'dProl/dt = ktr Prol (1 - Slope C) (Circ0/Circ)^gamma - ktr Prol',
    html: tex(String.raw`\frac{d\,\mathrm{Prol}}{dt} = k_{tr}\,\mathrm{Prol}\,(1-\mathrm{Slope}\cdot C)\Big(\frac{\mathrm{Circ}_0}{\mathrm{Circ}}\Big)^{\gamma} - k_{tr}\,\mathrm{Prol}`) },
  { cls: 'eq-pd', what: 'Tumor · Krishnan 2021', alt: 'dLD/dt = kgrow LD - kdrug A exp(-lambda tau) LD',
    html: tex(String.raw`\frac{d\,\mathrm{LD}}{dt} = k_{grow}\,\mathrm{LD} - k_{drug}\,A\,e^{-\lambda\tau}\,\mathrm{LD}`) },
]

const P = { x: 640, y: 58, s: 1.0 }
const ts = range(91).map(i => i / 90)
// PK: concentration after a 1-hour infusion, multi-exponential decline (illustrative shape)
const PK = { x0: 90, x1: 420, y0: 372, y1: 176 }
const pkX = linear(0, 1, PK.x0, PK.x1); const pkY = linear(0, 1, PK.y0, PK.y1)
const conc = (t: number) => Math.min(1, t / 0.03) * (0.7 * Math.exp(-26 * Math.max(0, t - 0.03)) + 0.2 * Math.exp(-4.5 * Math.max(0, t - 0.03)) + 0.1 * Math.exp(-0.7 * Math.max(0, t - 0.03)))
const pkPath = linePath(ts.map(pkX), ts.map(t => pkY(conc(t))))
// PD: tumor size and neutrophil count over a few treatment courses (illustrative shapes)
const TU = { x0: 880, x1: 1220, y0: 232, y1: 150 }
const tuX = linear(0, 1, TU.x0, TU.x1); const tuY = linear(0.4, 1.05, TU.y0, TU.y1)
const tuPath = linePath(ts.map(tuX), ts.map(t => tuY(1 - 0.5 * (1 - Math.exp(-t / 0.3)))))
const NE = { x0: 880, x1: 1220, y0: 400, y1: 300 }
const neX = linear(0, 1, NE.x0, NE.x1); const neY = linear(0, 1.1, NE.y0, NE.y1)
const anc = (t: number) => { let v = 1; for (let k = 0; k < 3; k++) v -= 0.82 * Math.exp(-(((t - k / 3 - 0.12) / 0.05) ** 2) / 2); return Math.max(0.05, v) }
const nePath = linePath(ts.map(neX), ts.map(t => neY(anc(t))))
const SEVERE = 0.25
const LOST = [1, 4, 8, 10]

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // click 1: the equations
  tl.to(q('.eq'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.2 }, 's0')
  tl.addLabel('s1')
  // click 2: PK
  const tube = one('.iv-tube') as SVGPathElement
  q('.drug-p').forEach((p, i) => along(tl, p, tube, T(tl, 's1', i * 0.1), 0.8, 'power1.in'))
  tl.to(q('.pf-haze'), { opacity: 0.22, duration: 0.5 }, T(tl, 's1', 0.7))
  tl.to(q('.pf-haze'), { opacity: 0.07, duration: 1.4, ease: 'power2.out' }, T(tl, 's1', 1.2))
  tl.to(q('.pk-head'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's1', 0.3))
  tl.to(q('.pk-axes, .a-pk'), { opacity: 1, duration: 0.4 }, T(tl, 's1', 0.6))
  tl.to(q('.pk-line'), { strokeDashoffset: 0, duration: 1.6, ease: 'power2.out' }, T(tl, 's1', 0.8))
  tl.to(q('.pk-note'), { opacity: 1, duration: 0.4, stagger: 0.5 }, T(tl, 's1', 1.2))
  tl.to(q('.eq-pk'), { color: C.ink, duration: 0.4 }, T(tl, 's1', 0.8))
  tl.addLabel('s2')
  // click 3: PD
  tl.to(q('.pd-head'), { opacity: 1, y: 0, duration: 0.45 }, 's2')
  tl.to(q('.a-pd .ar-line'), { strokeDashoffset: 0, duration: 0.5, stagger: 0.2 }, T(tl, 's2', 0.3))
  tl.to(q('.a-pd .ar-head'), { opacity: 1, duration: 0.15, stagger: 0.2 }, T(tl, 's2', 0.75))
  tl.to(q('.pd-axes'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 0.5))
  tl.to(q('.pd-line'), { strokeDashoffset: 0, duration: 1.5, ease: 'none' }, T(tl, 's2', 0.8))
  tl.to(one('.pf-tumor-shape'), { scale: 0.7, transformOrigin: '50% 50%', duration: 1.4 }, T(tl, 's2', 0.8))
  LOST.forEach((i, k) => {
    const el = one(`.pf-cell[data-i="${i}"] .pf-live`)
    tl.to(el, { scale: 0, opacity: 0, transformOrigin: '50% 50%', duration: 0.35 }, T(tl, 's2', 0.9 + k * 0.08))
    tl.to(el, { scale: 1, opacity: 1, duration: 0.45 }, T(tl, 's2', 1.8 + k * 0.08))
  })
  tl.to(q('.eq-pd'), { color: C.ink, duration: 0.4, stagger: 0.15 }, T(tl, 's2', 0.8))
  tl.to(q('.pf-haze'), { opacity: 0, duration: 0.8 }, T(tl, 's2', 1.6))
  tl.to(q('.res-note'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 2.0))
  tl.addLabel('s3')
  // click 4: coupling the published models is our assumption
  tl.to(q('.pf-label'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.coupling'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's3', 0.2))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.eq'), { opacity: 0, y: 8, color: C.gray })
    gsap.set(q('.drug-p, .pk-axes, .pk-note, .pd-axes, .a-pk, .a-pd .ar-head, .res-note'), { opacity: 0 })
    gsap.set(q('.coupling'), { opacity: 0, y: 8 })
    gsap.set(q('.pk-head, .pd-head'), { opacity: 0, y: 10 })
    gsap.set(q('.pk-line, .pd-line, .a-pd .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s05">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <IVBag :x="470" :y="20" :tx="P.x - 110" :ty="P.y + 196" :n="8" :bend="12" />
      <PatientFigure :x="P.x" :y="P.y" :s="P.s" :seed="7" :tumor-x="44" label="Virtual patient" />

      <!-- PK -->
      <g class="pk-axes">
        <line :x1="PK.x0" :x2="PK.x1 + 10" :y1="PK.y0" :y2="PK.y0" :stroke="C.ink2" stroke-width="2" />
        <path :d="`M${PK.x1 + 18},${PK.y0} l-11,-6 v12 Z`" :fill="C.ink2" />
        <line :x1="PK.x0" :x2="PK.x0" :y1="PK.y0" :y2="PK.y1 - 8" :stroke="C.ink2" stroke-width="2" />
        <text :x="PK.x1" :y="PK.y0 + 26" text-anchor="end" font-size="17">time</text>
        <text :x="PK.x0 + 10" :y="PK.y1 - 12" font-size="17" class="t-ink">drug in the blood</text>
      </g>
      <path class="pk-line" :d="pkPath" pathLength="1" fill="none" :stroke="C.gold" stroke-width="5" />
      <text class="pk-note t-ink" :x="pkX(0.06) + 10" :y="pkY(0.55)" font-size="17">spreads through the body</text>
      <text class="pk-note t-ink" :x="pkX(0.5)" :y="pkY(0.2)" font-size="17">is eliminated</text>
      <g class="a-pk"><Arrow :x1="P.x - 118" :y1="P.y + 236" :x2="PK.x1 + 22" :y2="PK.y1 + 40" :bend="-18" :color="C.gold" :width="3" :dashed="true" /></g>

      <!-- PD -->
      <g class="a-pd">
        <Arrow :x1="P.x + 70" :y1="P.y + 120" :x2="TU.x0 - 14" :y2="TU.y1 + 30" :bend="-18" :color="C.red" :width="3.5" :drawable="true" />
        <Arrow :x1="P.x + 96" :y1="P.y + 250" :x2="NE.x0 - 14" :y2="NE.y1 + 40" :bend="10" :color="C.blue" :width="3.5" :drawable="true" />
      </g>
      <g class="pd-axes">
        <text :x="TU.x0" :y="TU.y1 - 14" font-size="19" font-weight="700" :fill="C.red">Tumor response · Krishnan 2021</text>
        <line :x1="TU.x0" :x2="TU.x1" :y1="tuY(1)" :y2="tuY(1)" :stroke="C.grayLight" stroke-width="2" stroke-dasharray="5 5" />
        <line :x1="TU.x0" :x2="TU.x1" :y1="TU.y0" :y2="TU.y0" :stroke="C.ink2" stroke-width="2" />
        <text :x="NE.x0" :y="NE.y1 - 14" font-size="19" font-weight="700" :fill="C.blue">Neutrophils · Friberg-type, 4 sets</text>
        <rect :x="NE.x0" :y="neY(SEVERE)" :width="NE.x1 - NE.x0" :height="NE.y0 - neY(SEVERE)" :fill="C.redLight" />
        <text :x="NE.x0" :y="NE.y0 + 24" font-size="16" font-weight="700" :fill="C.redDark">severe neutropenia</text>
        <line :x1="NE.x0" :x2="NE.x1" :y1="NE.y0" :y2="NE.y0" :stroke="C.ink2" stroke-width="2" />
        <text :x="NE.x1" :y="NE.y0 + 24" text-anchor="end" font-size="17">time</text>
      </g>
      <path class="pd-line" :d="tuPath" pathLength="1" fill="none" :stroke="C.red" stroke-width="5" />
      <text class="res-note t-ink" :x="TU.x1" :y="tuY(0.52) + 22" text-anchor="end" font-size="14">resistance: later courses act less</text>
      <path class="pd-line" :d="nePath" pathLength="1" fill="none" :stroke="C.blue" stroke-width="5" />
    </svg>

    <div class="head pk-head" style="left: 70px;">
      <div class="h-k gold">PK <span>Ozawa 2007</span></div>
      <div class="h-t">Distribution and elimination of the drug</div>
    </div>
    <div class="head pd-head" style="left: 880px;">
      <div class="h-k red">PD <span>two processes</span></div>
      <div class="h-t">Neutrophil depletion and recovery; tumor response</div>
    </div>
    <div class="coupling">One dose record drives all three models. <b>Coupling them is our modeling assumption:</b> numerically verified, not clinically validated.</div>

    <div class="eqs">
      <div v-for="(e, i) in EQ" :key="i" class="eq" :class="e.cls" role="img" :aria-label="e.alt">
        <div class="eq-m" v-html="e.html" />
        <div class="eq-w">{{ e.what }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.s05 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.head { position: absolute; top: 4px; width: 360px; }
.h-k { font-size: 44px; line-height: 1; font-weight: 700; }
.h-k span { font-size: 17px; font-weight: 700; color: var(--ink2); letter-spacing: 0.02em; margin-left: 6px; }
.coupling { position: absolute; left: 426px; top: 402px; width: 428px; text-align: center; font-size: 15.5px; line-height: 1.32; color: var(--ink2); }
.coupling b { color: var(--red-dark); }
.h-k.gold { color: #7A5E33; }
.h-t { font-size: 23px; line-height: 1.2; font-weight: 700; color: var(--ink); margin-top: 6px; }
.eqs { position: absolute; left: 56px; right: 56px; top: 470px; display: flex; justify-content: space-between; gap: 18px; border-top: 2px solid var(--gray-light); padding-top: 10px; }
.eq { color: var(--gray); }
.eq-m { font-size: 15.5px; white-space: nowrap; }
.eq-w { font-size: 14px; margin-top: 2px; color: var(--ink2); }
</style>
