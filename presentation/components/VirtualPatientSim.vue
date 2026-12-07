<script setup lang="ts">
// Slide 3: how the simulator works (conceptual curves; the real models are listed in the footer and in backup 2).
// Click 1: pharmacokinetics. Click 2: pharmacodynamics, tumour and neutrophils. Click 3: one patient becomes many,
// with different parameters. Click 4: thousands of simulated treatment episodes (counts from data/research.json).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { blobPath, linePath, linear, range, rng } from '../utils/geom'
import { TRAIN, int } from '../data'
import PatientFigure from './shared/PatientFigure.vue'
import IVBag from './shared/IVBag.vue'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()
const N = 90
const ts = range(N + 1).map(i => i / N)

// ---- PK panel: concentration after a 1-hour infusion, multi-exponential decline (illustrative shape)
const PK = { x0: 384, x1: 700, y0: 232, y1: 112 }
const pkX = linear(0, 1, PK.x0, PK.x1); const pkY = linear(0, 1, PK.y0, PK.y1)
const conc = (t: number, k = 1) => {
  const tt = Math.max(0, t - 0.03)
  const rise = Math.min(1, t / 0.03)
  return rise * (0.7 * Math.exp(-26 * k * tt) + 0.2 * Math.exp(-4.5 * k * tt) + 0.1 * Math.exp(-0.7 * k * tt))
}
const pkMain = linePath(ts.map(pkX), ts.map(t => pkY(conc(t))))
const pkFam = [0.6, 0.8, 1.3, 1.7].map(k => linePath(ts.map(pkX), ts.map(t => pkY(conc(t, k) * (0.85 + 0.25 * (k - 1))))))

// ---- tumour panel: relative lesion diameter over the treatment period
const TU = { x0: 824, x1: 1210, y0: 216, y1: 86 }
const tuX = linear(0, 1, TU.x0, TU.x1); const tuY = linear(0.35, 1.25, TU.y0, TU.y1)
const lesion = (t: number, a: number, r: number) => 1 - a * (1 - Math.exp(-t / 0.22)) + r * Math.max(0, t - 0.5) ** 1.6
const tuMain = linePath(ts.map(tuX), ts.map(t => tuY(lesion(t, 0.42, 0.35))))
const tuFam = [[0.15, 0.7], [0.28, 0.25], [0.55, 0.05], [0.08, 1.1]].map(([a, r]) => linePath(ts.map(tuX), ts.map(t => tuY(lesion(t, a, r)))))

// ---- neutrophil panel: dips after each dose and recovery, four courses
const NE = { x0: 824, x1: 1210, y0: 424, y1: 312 }
const neX = linear(0, 1, NE.x0, NE.x1); const neY = linear(0, 1.1, NE.y0, NE.y1)
const anc = (t: number, d: number) => {
  let v = 1
  for (let k = 0; k < 4; k++) v -= d * Math.exp(-(((t - k / 4 - 0.1) / 0.04) ** 2) / 2)
  return Math.max(0.04, v)
}
const SEVERE = 0.25
const neMain = linePath(ts.map(neX), ts.map(t => neY(anc(t, 0.8))))
const neFam = [0.35, 0.55, 0.92, 0.97].map(d => linePath(ts.map(neX), ts.map(t => neY(anc(t, d)))))

// ---- population: 12 mini patients with different tumour sizes and neutrophil reserves
const rand = rng(9)
const POP = range(12).map(i => ({
  x: 52 + (i % 4) * 74,
  y: 66 + Math.floor(i / 4) * 122,
  t: 0.55 + rand() * 0.9,
  cells: range(4).map(() => rand() > 0.28),
  seed: 3 + i * 5,
}))
const MINI_BODY = 'M -30,46 C -30,28 -20,17 -8,16 L 8,16 C 20,17 30,28 30,46 L 30,78 Q 30,86 22,86 L -22,86 Q -30,86 -30,78 Z'

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // click 1: PK
  const tube = one('.iv-tube') as SVGPathElement
  q('.drug-p').forEach((p, i) => {
    tl.set(p, { opacity: 1 }, `s0+=${i * 0.1}`)
    tl.to(p, { motionPath: { path: tube, align: tube, alignOrigin: [0.5, 0.5] }, duration: 0.8, ease: 'power1.in' }, `s0+=${i * 0.1}`)
    tl.to(p, { opacity: 0, duration: 0.15 }, `s0+=${0.75 + i * 0.1}`)
  })
  tl.to(q('.a-pk .ar-line'), { strokeDashoffset: 0, duration: 0.5 }, 's0+=0.6')
  tl.to(q('.a-pk .ar-head'), { opacity: 1, duration: 0.2 }, 's0+=1.0')
  tl.to(q('.pk-panel'), { opacity: 1, duration: 0.5 }, 's0+=0.8')
  tl.to(q('.pk-main'), { strokeDashoffset: 0, duration: 1.0, ease: 'power1.out' }, 's0+=1.1')
  tl.to(q('.pk-note'), { opacity: 1, duration: 0.4, stagger: 0.3 }, 's0+=1.6')
  tl.addLabel('s1')
  // click 2: PD, tumour and neutrophils
  tl.to(q('.a-pd .ar-line'), { strokeDashoffset: 0, duration: 0.5, stagger: 0.1 }, 's1')
  tl.to(q('.a-pd .ar-head'), { opacity: 1, duration: 0.2 }, 's1+=0.45')
  tl.to(q('.pd-title, .tu-panel, .ne-panel'), { opacity: 1, duration: 0.5 }, 's1+=0.3')
  tl.to(q('.tu-main, .ne-main'), { strokeDashoffset: 0, duration: 1.3, ease: 'none' }, 's1+=0.6')
  tl.addLabel('s2')
  // click 3: biological variability, one patient becomes many
  tl.to(q('.one-patient'), { opacity: 0, scale: 0.6, transformOrigin: '50% 40%', duration: 0.6 }, 's2')
  tl.to(q('.mini'), { opacity: 1, scale: 1, svgOrigin: '0 40', duration: 0.4, stagger: 0.05, ease: 'back.out(1.6)' }, 's2+=0.35')
  tl.to(q('.fam'), { opacity: 1, duration: 0.7, stagger: 0.04 }, 's2+=0.6')
  tl.to(q('.chip'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.18 }, 's2+=0.9')
  tl.addLabel('s3')
  // click 4: the research environment
  tl.to(q('.episodes'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, 's3')
  tl.to(q('.fact'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.12 }, 's3+=0.3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.a-pk .ar-line, .a-pd .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.a-pk .ar-head, .a-pd .ar-head, .pk-panel, .pk-note, .pd-title, .tu-panel, .ne-panel, .fam'), { opacity: 0 })
    gsap.set(q('.pk-main, .tu-main, .ne-main'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.mini'), { opacity: 0, scale: 0.5, svgOrigin: '0 40' })
    gsap.set(q('.chip, .fact'), { opacity: 0, y: 8 })
    gsap.set(q('.episodes'), { opacity: 0, y: 14 })
  },
})
</script>

<template>
  <div ref="root" class="s3">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- one virtual patient -->
      <g class="one-patient">
        <IVBag :x="52" :y="22" :tx="104" :ty="200" :n="7" :bend="30" />
        <PatientFigure :x="178" :y="104" :s="0.8" :seed="7" label="Virtual patient" />
      </g>
      <!-- many virtual patients -->
      <g v-for="(p, i) in POP" :key="i" :transform="`translate(${p.x},${p.y})`"><g class="mini">
        <path :d="MINI_BODY" :fill="C.skin" :stroke="C.skinLine" stroke-width="1.6" />
        <circle cx="0" cy="0" r="12" :fill="C.skin" :stroke="C.skinLine" stroke-width="1.6" />
        <g :transform="`translate(-11,34) scale(${p.t})`"><path :d="blobPath(7, p.seed)" :fill="C.red" /></g>
        <circle v-for="(c, k) in p.cells" :key="k" :cx="-14 + k * 9.5" cy="66" r="4" :fill="c ? C.blue : 'none'" :stroke="C.blueLine" stroke-width="1.2" :stroke-dasharray="c ? undefined : '2 2'" />
      </g></g>

      <Arrow class="a-pk" :x1="300" :y1="190" :x2="350" :y2="160" :bend="-10" :drawable="true" />

      <!-- PK -->
      <g class="pk-panel">
        <rect x="350" y="28" width="372" height="236" rx="16" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
        <text x="372" y="62" font-size="23" font-weight="700" class="t-ink">Pharmacokinetics (PK)</text>
        <text x="372" y="88" font-size="17">What the body does to the drug</text>
        <line :x1="PK.x0" :x2="PK.x1" :y1="PK.y0" :y2="PK.y0" :stroke="C.ink2" stroke-width="1.5" />
        <line :x1="PK.x0" :x2="PK.x0" :y1="PK.y0" :y2="PK.y1 - 6" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="PK.x1" :y="PK.y0 + 22" text-anchor="end" font-size="14">time after dose</text>
        <text :x="PK.x0 + 6" :y="PK.y1 - 8" font-size="14">drug in blood</text>
      </g>
      <path v-for="(d, i) in pkFam" :key="`pk${i}`" class="fam" :d="d" fill="none" :stroke="C.gold" stroke-width="1.6" opacity="0" stroke-opacity="0.45" />
      <path class="pk-main" :d="pkMain" pathLength="1" fill="none" :stroke="C.gold" stroke-width="4" />
      <g class="pk-note">
        <text :x="pkX(0.07) + 8" :y="pkY(0.62)" font-size="15" class="t-ink">distribution</text>
      </g>
      <g class="pk-note">
        <text :x="pkX(0.52)" :y="pkY(0.2)" font-size="15" class="t-ink">elimination</text>
      </g>

      <!-- PD split -->
      <g class="a-pd">
        <Arrow :x1="722" :y1="130" :x2="806" :y2="122" :bend="-14" :drawable="true" />
        <Arrow :x1="722" :y1="190" :x2="806" :y2="352" :bend="26" :drawable="true" />
      </g>
      <g class="pd-title">
        <text x="810" y="14" font-size="23" font-weight="700" class="t-ink">Pharmacodynamics (PD)</text>
        <text x="810" y="38" font-size="17">What the drug does to the body</text>
      </g>
      <g class="tu-panel">
        <rect x="806" y="50" width="436" height="196" rx="16" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
        <text x="824" y="78" font-size="19" font-weight="700" :fill="C.red">Tumor response</text>
        <line :x1="TU.x0" :x2="TU.x1" :y1="TU.y0" :y2="TU.y0" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="TU.x1" :y="TU.y0 + 20" text-anchor="end" font-size="14">treatment days</text>
        <text :x="TU.x0" :y="TU.y0 + 20" font-size="14">lesion size (relative)</text>
        <line :x1="TU.x0" :x2="TU.x1" :y1="tuY(1)" :y2="tuY(1)" :stroke="C.grayLight" stroke-width="1.5" stroke-dasharray="4 4" />
      </g>
      <path v-for="(d, i) in tuFam" :key="`tu${i}`" class="fam" :d="d" fill="none" :stroke="C.red" stroke-width="1.6" opacity="0" stroke-opacity="0.35" />
      <path class="tu-main" :d="tuMain" pathLength="1" fill="none" :stroke="C.red" stroke-width="4" />

      <g class="ne-panel">
        <rect x="806" y="260" width="436" height="194" rx="16" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
        <text x="824" y="288" font-size="19" font-weight="700" :fill="C.blue">Neutrophil response</text>
        <rect :x="NE.x0" :y="neY(SEVERE)" :width="NE.x1 - NE.x0" :height="NE.y0 - neY(SEVERE)" :fill="C.redLight" />
        <text :x="NE.x1 - 4" :y="NE.y0 - 6" text-anchor="end" font-size="13" :fill="C.redDark" font-weight="700">severe neutropenia</text>
        <line :x1="NE.x0" :x2="NE.x1" :y1="NE.y0" :y2="NE.y0" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="NE.x1" :y="NE.y0 + 20" text-anchor="end" font-size="14">treatment days</text>
        <text :x="NE.x0" :y="NE.y0 + 20" font-size="14">neutrophil count</text>
      </g>
      <path v-for="(d, i) in neFam" :key="`ne${i}`" class="fam" :d="d" fill="none" :stroke="C.blue" stroke-width="1.6" opacity="0" stroke-opacity="0.35" />
      <path class="ne-main" :d="neMain" pathLength="1" fill="none" :stroke="C.blue" stroke-width="4" />
    </svg>

    <!-- variability chips (click 3) -->
    <div class="chip c-gold" style="left: 590px; top: 104px;">Drug processing</div>
    <div class="chip c-red" style="left: 1010px; top: 62px;">Tumor sensitivity</div>
    <div class="chip c-blue" style="left: 1010px; top: 272px;">Neutropenia susceptibility</div>

    <!-- research environment (click 4) -->
    <div class="episodes">
      <div class="ep-big">Thousands of simulated treatment episodes</div>
      <div class="ep-sub">Published physiological models with varying patient parameters</div>
    </div>
    <div class="facts">
      <div class="fact"><b class="num">{{ int(TRAIN.training_patients) }}</b> synthetic training patients</div>
      <div class="fact"><b class="num">{{ TRAIN.anc_models }}</b> published neutrophil models</div>
      <div class="fact"><b class="num">{{ int(TRAIN.episodes_per_run) }}</b> episodes per training run</div>
    </div>
  </div>
</template>

<style scoped>
.s3 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.chip {
  position: absolute; font-size: 15px; font-weight: 700; padding: 4px 11px; border-radius: 14px; white-space: nowrap; z-index: 1;
}
.c-gold { background: var(--gold-light); color: #7A5E33; }
.c-red { background: var(--red-light); color: var(--red-dark); }
.c-blue { background: var(--blue-light); color: #2B5A8A; }
.episodes { position: absolute; left: 56px; top: 468px; width: 660px; }
.ep-big { font-size: 31px; font-weight: 700; color: var(--ink); line-height: 1.1; }
.ep-sub { font-size: 18px; color: var(--ink2); margin-top: 6px; }
.facts { position: absolute; left: 806px; top: 466px; width: 436px; display: flex; flex-direction: column; gap: 0; }
.fact { font-size: 17px; line-height: 1.32; color: var(--ink2); }
.fact b { color: var(--ink); font-size: 18px; margin-right: 6px; }
</style>
