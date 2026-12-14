<script setup lang="ts">
// Slide 11: the actual policy input. 27 measured features (env.py) + 16 belief features (bayeslex/belief.py FEATURES),
// both parsed into data/research.json method.features. The chart is REAL cached data: the belief the agent computed for
// the demo patient P02 (Bayesian LexTD3 seed 0, Hansson 2010, medium noise): the posterior geometric-mean next-course
// nadir at the four reference doses (exp of 3 x the feature), on days 0, 21 and 63.
// Click 1: the 27 measured features. Click 2: the 16 belief features by group. Click 3: P02's dose-response belief.
// Click 4: concatenation into the 43-dimensional actor input.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linear, range } from '../utils/geom'
import { DEMO, METHOD, TRAIN } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()
const FE = METHOD.features
const NB = FE.shared.length + FE.oncology.length + FE.toxicity.length
const NBEL = FE.belief.length
const SW = 23
const BAR = { x: 56, y: 30, h: 30 }
const sx = (i: number) => BAR.x + i * SW
const BASE_GROUPS = [
  { n: FE.shared.length, t: 'treatment record', from: 0 },
  { n: FE.oncology.length, t: 'tumor scans', from: FE.shared.length },
  { n: FE.toxicity.length, t: 'neutrophil counts', from: FE.shared.length + FE.oncology.length },
]
const refs = METHOD.filter.ref_doses.join(' / ')
// the eight belief groups, in FEATURES order (counts checked against method.features.belief below)
const BEL = [
  { n: 4, prefix: 'bel_lognadir_d', t: `Predicted next-course nadir at ${refs} mg/m²`, k: 'mean ln ANC ÷ 3' },
  { n: 4, prefix: 'bel_sev_d', t: 'Predicted severe days at the same four doses', k: '÷ 7' },
  { n: 1, prefix: 'bel_sd_lognadir', t: 'Uncertainty: sd of ln nadir at 100 mg/m²', k: '÷ 3' },
  { n: 2, prefix: 'bel_sens', t: 'Sensitivity: mean and sd of first-course ln nadir', k: '÷ 3' },
  { n: 1, prefix: 'bel_p_tolerant', t: `P(tolerates 100 mg/m² every visit within ${METHOD.lex.budget_days} days)`, k: 'probability' },
  { n: 1, prefix: 'bel_tumour_resp', t: 'Expected tumor control under that schedule', k: 'unscaled' },
  { n: 2, prefix: '', t: 'Accrued severe days and remaining budget', k: `÷ ${METHOD.lex.budget_days}` },
  { n: 1, prefix: 'bel_ess', t: 'Effective particle diversity', k: `÷ ${TRAIN.prior_particles.toLocaleString('en-US')}` },
]
if (BEL.reduce((a, g) => a + g.n, 0) !== NBEL) throw new Error('belief groups do not cover the 16 features')

// P02's real belief (chart)
const EX = DEMO.belief_example
const DAYS = [0, 21, 63]
const VIS = DAYS.map(d => EX.visits.find((v: any) => Math.abs(v.day - d) < 1e-9))
const COL = [C.gray, C.ink, C.red]
const CH = { x0: 716, x1: 1150, y0: 404, y1: 128 }
const X = linear(25, 100, CH.x0 + 24, CH.x1 - 24)
const LY = linear(Math.log(0.03), Math.log(4), CH.y0, CH.y1)
const Y = (v: number) => LY(Math.log(v))
const line = (v: any) => v.ref_doses.map((d: number, i: number) => `${i ? 'L' : 'M'}${X(d).toFixed(1)},${Y(v.nadir_ref[i]).toFixed(1)}`).join('')
const pText = (p: number) => (p * 100 < 0.5 ? '<1%' : `${Math.round(p * 100)}%`)
const YT = [0.05, 0.1, 0.5, 1, 2]

useSteps(root, (tl, q) => {
  // click 1: the 27 measured features
  tl.to(q('.slot-b'), { opacity: 1, duration: 0.2, stagger: 0.02 }, 's0')
  tl.to(q('.lab-b, .grp-b'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.1 }, T(tl, 's0', 0.5))
  tl.addLabel('s1')
  // click 2: the 16 belief features
  tl.to(q('.slot-r'), { opacity: 1, duration: 0.2, stagger: 0.03 }, 's1')
  tl.to(q('.lab-r'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's1', 0.4))
  tl.to(q('.bel-row'), { opacity: 1, x: 0, duration: 0.35, stagger: 0.1 }, T(tl, 's1', 0.5))
  tl.addLabel('s2')
  // click 3: P02's dose-response belief
  tl.to(q('.ch-ax'), { opacity: 1, duration: 0.4 }, 's2')
  q('.ch-line').forEach((el, i) => tl.to(el, { opacity: 1, duration: 0.45 }, T(tl, 's2', 0.3 + i * 0.6)))
  tl.to(q('.probe'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's2', 2.0))
  tl.addLabel('s3')
  // click 4: concatenation into the actor input
  tl.to(q('.cat'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.cat .ar-line'), { strokeDashoffset: 0, duration: 0.5 }, T(tl, 's3', 0.2))
  tl.to(q('.cat .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's3', 0.65))
  tl.to(q('.actor-tag'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.4, ease: 'back.out(2)' }, T(tl, 's3', 0.7))
  tl.to(q('.causal'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's3', 1.0))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.slot-b, .slot-r, .ch-ax, .ch-line, .cat, .cat .ar-head'), { opacity: 0 })
    gsap.set(q('.lab-b, .lab-r, .grp-b, .probe, .causal'), { opacity: 0, y: 8 })
    gsap.set(q('.bel-row'), { opacity: 0, x: -14 })
    gsap.set(q('.actor-tag'), { opacity: 0, scale: 0.6, transformOrigin: '50% 50%' })
    gsap.set(q('.cat .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
  },
})
</script>

<template>
  <div ref="root" class="s-feat">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- the 43-slot input vector -->
      <rect v-for="i in range(NB + NBEL)" :key="`e${i}`" :x="sx(i)" :y="BAR.y" :width="SW - 3" :height="BAR.h" rx="3" fill="none" :stroke="C.grayLight" stroke-width="1.5" />
      <rect v-for="i in range(NB)" :key="`b${i}`" class="slot-b" :x="sx(i)" :y="BAR.y" :width="SW - 3" :height="BAR.h" rx="3" :fill="C.gray" />
      <rect v-for="i in range(NBEL)" :key="`r${i}`" class="slot-r" :x="sx(NB + i)" :y="BAR.y" :width="SW - 3" :height="BAR.h" rx="3" :fill="C.red" />
      <g class="lab-b"><text :x="sx(0)" :y="BAR.y - 10" font-size="17" font-weight="700" class="t-ink">{{ NB }} measured features</text></g>
      <g class="lab-r"><text :x="sx(NB)" :y="BAR.y - 10" font-size="17" font-weight="700" :fill="C.red">{{ NBEL }} Bayesian belief features</text></g>
      <g v-for="g in BASE_GROUPS" :key="g.t" class="grp-b">
        <line :x1="sx(g.from)" :x2="sx(g.from + g.n) - 3" :y1="BAR.y + BAR.h + 8" :y2="BAR.y + BAR.h + 8" :stroke="C.ink2" stroke-width="2" />
        <text :x="(sx(g.from) + sx(g.from + g.n) - 3) / 2" :y="BAR.y + BAR.h + 26" text-anchor="middle" font-size="14" class="t-ink">{{ g.n }} {{ g.t }}</text>
      </g>
      <g class="cat">
        <Arrow :x1="sx(NB + NBEL) + 4" :y1="BAR.y + BAR.h / 2" :x2="sx(NB + NBEL) + 46" :y2="BAR.y + BAR.h / 2" :color="C.ink" :width="3" :drawable="true" />
      </g>
      <g class="actor-tag">
        <rect :x="sx(NB + NBEL) + 52" :y="BAR.y - 6" width="124" height="42" rx="10" fill="#fff" :stroke="C.red" stroke-width="2.5" />
        <text :x="sx(NB + NBEL) + 114" :y="BAR.y + 12" text-anchor="middle" font-size="15" font-weight="700" :fill="C.redDark">{{ NB + NBEL }} inputs</text>
        <text :x="sx(NB + NBEL) + 114" :y="BAR.y + 29" text-anchor="middle" font-size="13" class="t-ink">TD3 actor</text>
      </g>

      <!-- P02's real belief: predicted next-course nadir vs reference dose -->
      <g class="ch-ax">
        <text :x="CH.x0" :y="CH.y1 - 22" font-size="17" font-weight="700" class="t-ink">Patient P02: predicted next-course nadir</text>
        <rect :x="CH.x0" :y="Y(0.5)" :width="CH.x1 - CH.x0" :height="CH.y0 - Y(0.5)" :fill="C.redLight" />
        <text :x="CH.x1 - 6" :y="CH.y0 - 8" text-anchor="end" font-size="13" font-weight="700" :fill="C.redDark">severe (below 0.5)</text>
        <line :x1="CH.x0" :x2="CH.x1" :y1="CH.y0" :y2="CH.y0" :stroke="C.ink2" stroke-width="2" />
        <line :x1="CH.x0" :x2="CH.x0" :y1="CH.y0" :y2="CH.y1" :stroke="C.ink2" stroke-width="2" />
        <g v-for="t in YT" :key="`y${t}`">
          <line :x1="CH.x0 - 5" :x2="CH.x0" :y1="Y(t)" :y2="Y(t)" :stroke="C.ink2" stroke-width="1.5" />
          <text :x="CH.x0 - 9" :y="Y(t) + 5" text-anchor="end" font-size="13" class="num">{{ t }}</text>
        </g>
        <text :x="CH.x0 - 40" :y="(CH.y0 + CH.y1) / 2" text-anchor="middle" font-size="13" :transform="`rotate(-90 ${CH.x0 - 40} ${(CH.y0 + CH.y1) / 2})`">ANC, 10⁹/L (log scale)</text>
        <g v-for="d in METHOD.filter.ref_doses" :key="`x${d}`">
          <text :x="X(d)" :y="CH.y0 + 20" text-anchor="middle" font-size="14" class="num">{{ d }}</text>
        </g>
        <text :x="CH.x1" :y="CH.y0 + 40" text-anchor="end" font-size="14">reference dose, mg/m²</text>
      </g>
      <g v-for="(v, k) in VIS" :key="`l${k}`" class="ch-line">
        <path :d="line(v)" fill="none" :stroke="COL[k]" stroke-width="3.5" />
        <circle v-for="(d, i) in v.ref_doses" :key="i" :cx="X(d)" :cy="Y(v.nadir_ref[i])" r="5" :fill="COL[k]" stroke="#fff" stroke-width="1.5" />
        <g :transform="`translate(${CH.x1 - 214},${CH.y1 + 6 + k * 24})`">
          <line x1="0" x2="22" y1="-5" y2="-5" :stroke="COL[k]" stroke-width="3.5" />
          <text x="30" y="0" font-size="14.5" font-weight="700" :fill="COL[k]">day {{ v.day }}</text>
          <text x="86" y="0" font-size="14" class="t-ink">P(tolerant) {{ pText(v.p_tolerant) }}, dose {{ Math.round(v.dose) }}</text>
        </g>
      </g>
    </svg>

    <div class="bel">
      <div v-for="g in BEL" :key="g.t" class="bel-row">
        <span class="sq"><i v-for="i in range(g.n)" :key="i" /></span>
        <span class="t">{{ g.t }}</span>
        <span class="k">{{ g.k }}</span>
      </div>
    </div>
    <div class="probe">Real cached belief. The four doses probe the posterior; the actor can request any dose from 0 to {{ METHOD.env.max_dose }}.</div>
    <div class="causal">Computed after each visit's measurements and before the action, from measured data and executed doses only.</div>
  </div>
</template>

<style scoped>
.s-feat { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.bel { position: absolute; left: 56px; top: 116px; width: 600px; display: flex; flex-direction: column; gap: 9px; }
.bel-row { display: flex; align-items: baseline; gap: 10px; }
.sq { display: inline-flex; gap: 3px; width: 70px; flex: none; }
.sq i { display: inline-block; width: 13px; height: 13px; border-radius: 2px; background: var(--red); }
.t { font-size: 16.5px; color: var(--ink); }
.k { font-size: 13px; color: var(--ink2); margin-left: auto; white-space: nowrap; }
.probe { position: absolute; left: 716px; top: 452px; width: 508px; font-size: 14.5px; line-height: 1.32; color: var(--ink2); }
.causal { position: absolute; left: 56px; top: 474px; width: 600px; font-size: 15px; line-height: 1.32; color: var(--ink); border-left: 4px solid var(--red); padding-left: 10px; }
</style>
