<script setup lang="ts">
// Slide 2: the dosing dilemma. A dose slider drives one patient's tumour and neutrophils through conceptual
// dose-response curves (illustrations, not measured data). Click 1: too little. Click 2: too much, neutropenia defined.
// Click 3: the balance, with curves; the balance point differs between patients. Click 4: dosing is sequential.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { blobPath, linePath, linear, logistic, range, rng } from '../utils/geom'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()
const st = reactive({ dose: 0 })

// conceptual curves on exposure in [0, 1]
const tumor = (x: number) => 0.18 + 0.82 * logistic(x, 0.42, 0.1)
const neut = (x: number) => 0.08 + 0.92 * logistic(x, 0.74, 0.06)
const neutSens = (x: number) => 0.08 + 0.92 * logistic(x, 0.5, 0.06)
const BAND = [0.49, 0.66]

// plot geometry
const X = linear(0, 1, 650, 1210)
const Y = linear(0, 1, 290, 70)
const xs = range(81).map(i => i / 80)
const pTumor = linePath(xs.map(X), xs.map(x => Y(tumor(x))))
const pNeut = linePath(xs.map(X), xs.map(x => Y(neut(x))))
const pSens = linePath(xs.map(X), xs.map(x => Y(neutSens(x))))

// scene: one tumour and 20 neutrophils, lost in a fixed scattered order
const blob = blobPath(78, 5, 10)
const rand = rng(42)
const CELLS = range(20).map(i => ({ x: 310 + (i % 5) * 42 + (Math.floor(i / 5) % 2) * 10, y: 92 + Math.floor(i / 5) * 42, rank: 0 }))
const order = range(20).map(i => ({ i, k: rand() })).sort((a, b) => a.k - b.k)
order.forEach((o, r) => { CELLS[o.i].rank = r })
const alive = computed(() => {
  const n = 20 * neut(st.dose)
  return CELLS.map(c => Math.max(0, Math.min(1, n - (19 - c.rank))))
})
const tumorScale = computed(() => tumor(st.dose))

// treatment timeline (click 4): three courses, illustrative doses
const COURSES = [{ d: 1.0 }, { d: 0.62 }, { d: 0.8 }]
const TL = { x0: 400, w: 272, y: 500 }
const ancPath = (k: number, d: number) => {
  const pts = range(41).map((i) => {
    const t = i / 40
    const dip = d * 0.75 * Math.exp(-((t - 0.38) ** 2) / (2 * 0.12 ** 2))
    return [TL.x0 + k * TL.w + 30 + t * (TL.w - 60), TL.y - 6 - 46 * (1 - dip)] as [number, number]
  })
  return pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('')
}

useSteps(root, (tl, q) => {
  // click 1: too little
  tl.to(st, { dose: 0.15, duration: 1.0, ease: 'power2.inOut' }, 's0')
  tl.to(q('.z-low'), { opacity: 1, duration: 0.5 }, 's0+=0.6')
  tl.to(q('.cap-before'), { opacity: 0, duration: 0.3 }, 's0')
  tl.addLabel('s1')
  // click 2: too much
  tl.to(st, { dose: 0.9, duration: 1.4, ease: 'power2.inOut' }, 's1')
  tl.to(q('.z-high'), { opacity: 1, duration: 0.5 }, 's1+=1.0')
  tl.to(q('.defn'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=1.2')
  tl.addLabel('s2')
  // click 3: the balance, with conceptual curves
  tl.to(st, { dose: 0.575, duration: 1.0, ease: 'power2.inOut' }, 's2')
  tl.to(q('.curve'), { strokeDashoffset: 0, duration: 1.1, ease: 'power1.inOut', stagger: 0.15 }, 's2+=0.2')
  tl.to(q('.curve-lab, .concept-tag'), { opacity: 1, duration: 0.4 }, 's2+=1.0')
  tl.to(q('.z-bal'), { opacity: 1, duration: 0.5 }, 's2+=0.9')
  tl.to(q('.balance-head'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=1.1')
  tl.to(q('.sens'), { opacity: 1, duration: 0.6 }, 's2+=1.5')
  tl.addLabel('s3')
  // click 4: a sequence of decisions
  tl.to(q('.seq-head'), { opacity: 1, duration: 0.4 }, 's3')
  COURSES.forEach((_, k) => {
    const at = tl.labels.s3 + 0.25 + k * 0.75 // numeric positions (never concatenate label strings)
    tl.to(q(`.c${k} .dose-bar`), { scaleY: 1, transformOrigin: '50% 100%', duration: 0.35, ease: 'power2.out' }, at)
    tl.to(q(`.c${k} .anc`), { strokeDashoffset: 0, duration: 0.6, ease: 'none' }, at + 0.2)
    tl.to(q(`.c${k} .lab`), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.25 }, at + 0.75)
    if (k < 2)
      tl.to(q(`.c${k} .next`), { opacity: 1, duration: 0.25 }, at + 0.85)
  })
  tl.to(q('.seq-cap'), { opacity: 1, duration: 0.4 }, 's3+=2.4')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.z-low, .z-high, .z-bal, .curve-lab, .concept-tag, .sens, .seq-head, .seq-cap, .next'), { opacity: 0 })
    gsap.set(q('.defn, .balance-head'), { opacity: 0, y: 10 })
    gsap.set(q('.curve'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.dose-bar'), { scaleY: 0, transformOrigin: '50% 100%' })
    gsap.set(q('.anc'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.lab'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s2">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- ============ left: inside one patient ============ -->
      <text x="60" y="34" font-size="17" font-weight="700" letter-spacing="1.5" class="t-ink">INSIDE ONE PATIENT</text>
      <g :transform="`translate(170,168) scale(${tumorScale})`">
        <path :d="blob" :fill="C.red" :stroke="C.redDark" stroke-width="3" />
      </g>
      <rect x="290" y="64" width="232" height="190" rx="34" :fill="C.blueLight" :stroke="C.blueLine" stroke-width="2" />
      <g v-for="(c, i) in CELLS" :key="i" :transform="`translate(${c.x},${c.y})`">
        <circle r="13" fill="none" :stroke="C.blueLine" stroke-width="1.8" stroke-dasharray="3 3" />
        <g :transform="`scale(${0.25 + 0.75 * alive[i]})`" :opacity="alive[i]">
          <circle r="13" :fill="C.blue" />
          <circle cx="-5" cy="2" r="3.3" fill="#fff" opacity="0.85" />
          <circle cx="0" cy="-4" r="3.3" fill="#fff" opacity="0.85" />
          <circle cx="5" cy="2" r="3.3" fill="#fff" opacity="0.85" />
        </g>
      </g>
      <text x="170" y="290" text-anchor="middle" font-size="20" class="t-ink">Tumor</text>
      <text x="406" y="290" text-anchor="middle" font-size="20" class="t-ink">Neutrophils</text>
      <text class="cap-before" x="290" y="326" text-anchor="middle" font-size="18">Before treatment</text>

      <!-- ============ right: exposure axis, zones, curves ============ -->
      <g class="z-bal">
        <rect :x="X(BAND[0])" y="56" :width="X(BAND[1]) - X(BAND[0])" height="234" :fill="C.goldLight" />
      </g>
      <g class="z-low"><rect :x="X(0)" y="56" :width="X(0.3) - X(0)" height="234" fill="#F6F6F7" /></g>
      <g class="z-high"><rect :x="X(0.78)" y="56" :width="X(1) - X(0.78)" height="234" :fill="C.redLight" /></g>

      <g class="sens">
        <path :d="pSens" fill="none" :stroke="C.blueLine" stroke-width="3" stroke-dasharray="7 6" />
        <text :x="X(0.36)" :y="Y(0.42)" text-anchor="end" font-size="16" :fill="C.blue">More sensitive patient:</text>
        <text :x="X(0.36)" :y="Y(0.42) + 20" text-anchor="end" font-size="16" :fill="C.blue">neutrophils fall at lower doses</text>
      </g>
      <path class="curve" :d="pTumor" pathLength="1" fill="none" :stroke="C.red" stroke-width="4.5" />
      <path class="curve" :d="pNeut" pathLength="1" fill="none" :stroke="C.blue" stroke-width="4.5" />
      <g class="curve-lab">
        <text class="halo" :x="X(0.2)" :y="Y(tumor(0.2)) + 30" font-size="18" :fill="C.red" font-weight="700">Tumor</text>
        <text class="halo" :x="X(0.64)" :y="Y(neut(0.64)) - 14" font-size="18" :fill="C.blue" font-weight="700" text-anchor="middle">Neutrophils</text>
      </g>
      <text class="concept-tag" :x="X(1)" y="48" text-anchor="end" font-size="14" font-style="italic">Conceptual curves, not measured data</text>

      <!-- axis and knob -->
      <line :x1="X(0)" :x2="X(1) + 16" y1="290" y2="290" :stroke="C.ink2" stroke-width="2.5" />
      <path :d="`M${X(1) + 24},290 l-12,-6 v12 Z`" :fill="C.ink2" />
      <text :x="X(0)" y="316" font-size="17">Lower</text>
      <text :x="X(1)" y="316" font-size="17" text-anchor="end">Higher</text>
      <text :x="(X(0) + X(1)) / 2" y="316" font-size="18" text-anchor="middle" class="t-ink" font-weight="700">Chemotherapy exposure</text>
      <line :x1="X(st.dose)" :x2="X(st.dose)" y1="64" y2="290" :stroke="C.gold" stroke-width="2" stroke-dasharray="4 4" />
      <circle :cx="X(st.dose)" cy="290" r="13" :fill="C.gold" stroke="#fff" stroke-width="4" />

      <g class="z-low">
        <text :x="(X(0) + X(0.3)) / 2" y="356" text-anchor="middle" font-size="21" font-weight="700" class="t-ink">Too little</text>
        <text :x="(X(0) + X(0.3)) / 2" y="380" text-anchor="middle" font-size="17">Insufficient tumor control</text>
      </g>
      <g class="z-bal">
        <text :x="(X(BAND[0]) + X(BAND[1])) / 2" y="356" text-anchor="middle" font-size="21" font-weight="700" :fill="C.gold">Balanced</text>
      </g>
      <g class="z-high">
        <text :x="(X(0.78) + X(1)) / 2" y="356" text-anchor="middle" font-size="21" font-weight="700" :fill="C.redDark">Too much</text>
        <text :x="(X(0.78) + X(1)) / 2" y="380" text-anchor="middle" font-size="17">Greater treatment toxicity</text>
      </g>

      <!-- ============ bottom: sequential decisions (click 4) ============ -->
      <g class="seq-head">
        <line x1="60" y1="430" x2="1220" y2="430" :stroke="C.grayLight" stroke-width="2" />
        <text x="60" y="462" font-size="17" font-weight="700" letter-spacing="1.5" class="t-ink">ONE DECISION AT A TIME</text>
      </g>
      <g v-for="(c, k) in COURSES" :key="k" :class="`c${k}`">
        <rect class="dose-bar" :x="TL.x0 + k * TL.w + 6" :y="TL.y + 44 - 50 * c.d" width="20" :height="50 * c.d" rx="3" :fill="C.gold" />
        <path class="anc" :d="ancPath(k, c.d)" pathLength="1" fill="none" :stroke="C.blue" stroke-width="3" />
        <g class="lab"><circle :cx="TL.x0 + k * TL.w + TL.w - 30" :cy="TL.y - 52" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" /></g>
        <g v-if="k < 2" class="next">
          <Arrow :x1="TL.x0 + k * TL.w + TL.w - 24" :y1="TL.y - 42" :x2="TL.x0 + (k + 1) * TL.w + 16" :y2="TL.y + 38 - 50 * COURSES[k + 1].d" :bend="-26" :width="2.5" :head="10" />
        </g>
        <g v-if="k === 0" class="lab">
          <text :x="TL.x0 + 32" :y="TL.y + 42" font-size="14" :fill="C.gold">dose</text>
          <text :x="TL.x0 + TL.w * 0.45" :y="TL.y + 22" text-anchor="middle" font-size="14" :fill="C.blue">neutrophils</text>
          <text :x="TL.x0 + TL.w - 30" :y="TL.y - 64" text-anchor="middle" font-size="14">blood test</text>
        </g>
      </g>
      <g class="seq-head">
        <text x="60" y="492" font-size="20" class="t-ink" font-weight="700">Dose → response → next dose</text>
      </g>
    </svg>

    <div class="defn">
      <b>Neutropenia</b> = an abnormally low neutrophil count. Neutrophils are white blood cells that help fight infection.
    </div>
    <div class="balance-head">Control the tumor. Protect the patient.</div>
    <div class="seq-cap">Each dose depends on how the patient responded to the last one.</div>
  </div>
</template>

<style scoped>
.s2 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.defn {
  position: absolute; left: 56px; top: 344px; width: 470px; font-size: 19px; line-height: 1.35; color: var(--ink);
  border-left: 4px solid var(--red); padding: 4px 0 4px 14px;
}
.balance-head { position: absolute; left: 650px; top: 6px; width: 560px; font-size: 26px; font-weight: 700; color: var(--ink); }
.seq-cap { position: absolute; left: 60px; top: 502px; width: 310px; font-size: 16px; line-height: 1.3; color: var(--ink2); }
</style>
